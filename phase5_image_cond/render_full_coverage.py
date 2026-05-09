"""
Render all 100 trained shape-SIRENs from 64 Fibonacci-sphere views.

Output: /workspace/hypernet/phase5_results/multiview/obj_NNNN_view_KK.png
        /workspace/hypernet/phase5_results/multiview/views.json   (camera meta)

Run on the box that has the trained anchors + per-object shape SIRENs:
    python render_full_coverage.py
"""
import os, sys, json, time
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, "/workspace/hypernet")

import numpy as np
import torch
from PIL import Image

from phase1_pershape.siren_sdf import make_shape_siren, unflatten_to_state_dict
from phase1_pershape.step_30_verify_reconstruction import (
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.configs import SHAPES_DIR
import phase5_image_cond.step_10_render_canonical as r_mod


# -------- Fibonacci sphere -> (azimuth, elevation) in degrees --------
def fibonacci_views(n_views: int):
    """
    Uniform points on the unit sphere (golden-angle / Fibonacci lattice).
    Returns list of (az_deg, el_deg) where:
        az in [0, 360), el in [-90, 90].
    """
    out = []
    for i in range(n_views):
        # offset by 0.5 so we don't sit exactly on the poles
        y = 1.0 - (i + 0.5) * (2.0 / n_views)        # y in (-1, 1)
        r = np.sqrt(max(0.0, 1.0 - y * y))
        # golden-angle azimuth
        theta = np.pi * (1.0 + 5.0 ** 0.5) * i        # radians
        az = (np.degrees(theta) % 360.0)
        el = np.degrees(np.arcsin(y))
        out.append((float(az), float(el)))
    return out


# -------- main --------
def main():
    N_VIEWS = 64
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_DIR = "/workspace/hypernet/phase5_results/multiview"
    GRID_RES = 128                       # marching cubes grid resolution
    os.makedirs(OUT_DIR, exist_ok=True)

    views = fibonacci_views(N_VIEWS)

    # save camera meta once for the whole dataset
    with open(os.path.join(OUT_DIR, "views.json"), "w") as f:
        json.dump(
            {
                "n_views": N_VIEWS,
                "scheme": "fibonacci_sphere",
                "distance": 2.5,
                "views": [{"idx": i, "az_deg": a, "el_deg": e} for i, (a, e) in enumerate(views)],
            },
            f, indent=2,
        )
    print(f"[setup] {N_VIEWS} views written to views.json")

    # find all per-object shape-SIREN weight blobs
    shape_files = sorted(SHAPES_DIR.glob("obj_*_shape.pt"))
    print(f"[setup] found {len(shape_files)} shape SIRENs in {SHAPES_DIR}")

    template = make_shape_siren(DEVICE)
    orig_make_pose = r_mod.make_camera_pose

    t_start = time.time()
    for obj_idx, shape_path in enumerate(shape_files):
        obj_id = shape_path.stem.replace("_shape", "")   # e.g. "obj_0007"

        # load weights -> template -> SDF grid -> mesh (once per object)
        blob = torch.load(shape_path, map_location=DEVICE, weights_only=False)
        sd = unflatten_to_state_dict(blob["weights"].to(DEVICE), template.state_dict())
        template.load_state_dict(sd)
        template.eval()

        with torch.no_grad():
            sdf_grid = query_grid_sdf(template, GRID_RES, DEVICE)
        verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)

        if len(verts) == 0:
            print(f"[skip] {obj_id}: empty mesh from marching cubes")
            continue

        # render every view
        for v_idx, (az, el) in enumerate(views):
            # closure-bind az/el so each call uses these specific angles
            def _patched_pose(distance=2.5, elevation_deg=el, azimuth_deg=az,
                              _a=az, _e=el):
                return orig_make_pose(distance, _e, _a)
            r_mod.make_camera_pose = _patched_pose

            img = r_mod.render_mesh(verts, faces)
            out_path = os.path.join(OUT_DIR, f"{obj_id}_view_{v_idx:02d}.png")
            Image.fromarray(img).save(out_path)

        elapsed = time.time() - t_start
        avg = elapsed / (obj_idx + 1)
        eta = avg * (len(shape_files) - obj_idx - 1)
        print(f"[{obj_idx+1:3d}/{len(shape_files)}] {obj_id}  "
              f"({N_VIEWS} views)  elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m")

    r_mod.make_camera_pose = orig_make_pose
    print(f"[done] total {(time.time()-t_start)/60:.1f} min  -> {OUT_DIR}")


if __name__ == "__main__":
    main()
