"""Stage 2a: render watertight meshes for obj_ids that don't yet have multiview.

Reads manifest.json to map obj_idx -> uid -> /workspace/dataset/watertight/{uid}.obj.
For each obj_idx that has a watertight mesh but lacks all 64 multiview PNGs,
renders the 64 Fibonacci views matching phase5 conventions (same camera,
lighting, material, normalization).

Output: /workspace/hypernet/phase5_results/multiview/obj_NNNN_view_KK.png

Run (in a tmux session, parallel with phase11 retrain):
    cd /workspace/hypernet
    python -m phase12_image_to_latent.render_missing_shapes
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh
from PIL import Image

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse phase5 render machinery
from phase5_image_cond.step_10_render_canonical import (
    render_mesh as render_mesh_internal,
)
import phase5_image_cond.step_10_render_canonical as _render_mod


MANIFEST_PATH = Path("/workspace/dataset/manifest.json")
WATERTIGHT_DIR = Path("/workspace/dataset/watertight")
SDF_SAMPLES_DIR = Path("/workspace/dataset/sdf_samples")
MULTIVIEW_DIR = PROJECT_ROOT / "phase5_results" / "multiview"
N_VIEWS = 64


def fibonacci_views(n_views: int):
    out = []
    for i in range(n_views):
        y = 1.0 - (i + 0.5) * (2.0 / n_views)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * i
        az = (np.degrees(theta) % 360.0)
        el = np.degrees(np.arcsin(y))
        out.append((float(az), float(el)))
    return out


def render_one_view(verts, faces, az_deg, el_deg, out_path):
    """Render with patched camera pose (matches phase5 style exactly)."""
    orig_make_pose = _render_mod.make_camera_pose

    def _patched_pose(distance=2.5, elevation_deg=el_deg, azimuth_deg=az_deg,
                      _a=az_deg, _e=el_deg):
        return orig_make_pose(distance, _e, _a)

    _render_mod.make_camera_pose = _patched_pose
    try:
        img = render_mesh_internal(verts, faces)
    finally:
        _render_mod.make_camera_pose = orig_make_pose
    Image.fromarray(img).save(out_path)


def has_all_views(obj_id: int) -> bool:
    return all(
        (MULTIVIEW_DIR / f"obj_{obj_id:04d}_view_{v:02d}.png").exists()
        for v in range(N_VIEWS)
    )


def load_obj_mesh(uid: str):
    p = WATERTIGHT_DIR / f"{uid}.obj"
    if not p.exists():
        return None
    m = trimesh.load(p, process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate([g for g in m.geometry.values()])
    return np.asarray(m.vertices, dtype=np.float32), \
           np.asarray(m.faces, dtype=np.int64)


def main():
    MULTIVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # ---- load manifest, build obj_idx -> uid map ----
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    idx_to_uid = {}
    for uid, entry in manifest.items():
        oi = entry.get("obj_idx")
        if oi is None:
            continue
        if entry.get("status_watertight") != "done":
            continue
        idx_to_uid[oi] = uid

    print(f"[render] manifest has {len(idx_to_uid)} watertight-ready shapes")

    # ---- check which obj_ids already have all 64 views ----
    sdf_obj_ids = sorted(
        int(p.stem.split("_")[1]) for p in SDF_SAMPLES_DIR.glob("obj_*.npz")
    )
    print(f"[render] {len(sdf_obj_ids)} shapes have SDF samples")

    todo = []
    skipped_have = 0
    skipped_no_mesh = 0
    for oi in sdf_obj_ids:
        if has_all_views(oi):
            skipped_have += 1
            continue
        if oi not in idx_to_uid:
            skipped_no_mesh += 1
            continue
        todo.append(oi)

    print(f"[render] {skipped_have} already rendered, "
          f"{skipped_no_mesh} have no watertight mesh, "
          f"{len(todo)} to render")

    if not todo:
        print(f"[render] nothing to do")
        return

    # ---- save views.json (idempotent) ----
    views_meta_path = MULTIVIEW_DIR / "views.json"
    if not views_meta_path.exists():
        views = fibonacci_views(N_VIEWS)
        with open(views_meta_path, "w") as f:
            json.dump({
                "n_views": N_VIEWS,
                "scheme": "fibonacci_sphere",
                "distance": 2.5,
                "views": [
                    {"idx": i, "az_deg": a, "el_deg": e}
                    for i, (a, e) in enumerate(views)
                ],
            }, f, indent=2)

    views = fibonacci_views(N_VIEWS)
    t0 = time.time()
    n_done = 0
    n_failed = 0

    for i, obj_id in enumerate(todo):
        uid = idx_to_uid[obj_id]
        try:
            mesh = load_obj_mesh(uid)
            if mesh is None:
                print(f"[skip] obj_{obj_id:04d}: missing {uid}.obj")
                n_failed += 1
                continue
            verts, faces = mesh
            if len(verts) < 4 or len(faces) < 4:
                print(f"[skip] obj_{obj_id:04d}: degenerate mesh")
                n_failed += 1
                continue

            for v_idx, (az, el) in enumerate(views):
                out_path = MULTIVIEW_DIR / f"obj_{obj_id:04d}_view_{v_idx:02d}.png"
                if out_path.exists():
                    continue
                render_one_view(verts, faces, az, el, out_path)
            n_done += 1
        except Exception as e:
            print(f"[error] obj_{obj_id:04d}: {e}")
            n_failed += 1
            continue

        if (i + 1) % 5 == 0 or i == len(todo) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(todo) - i - 1) / rate
            print(f"[{i+1:4d}/{len(todo)}] obj_{obj_id:04d}  "
                  f"({uid[:8]}, {manifest[uid].get('lvis_category', '?')})  "
                  f"elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m  "
                  f"rate={rate:.2f}/s")

    print(f"\n[render] DONE. {n_done} rendered, {n_failed} failed, "
          f"total time {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
