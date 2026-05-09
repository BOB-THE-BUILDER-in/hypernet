"""
Phase 5 helper: render a specific obj_id from a chosen azimuth angle.

Reuses the exact same rendering pipeline as step_10_render_canonical so the
images look identical in style — only the camera azimuth changes.

Run:
    cd /workspace/hypernet
    python -m phase5_image_cond.render_alt_view --obj_id 119 --azimuth 0
    python -m phase5_image_cond.render_alt_view --obj_id 119 --azimuth 90
    python -m phase5_image_cond.render_alt_view --obj_id 119 --azimuth 180
    python -m phase5_image_cond.render_alt_view --obj_id 119 --azimuth 270
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase1_pershape.siren_sdf import (  # noqa: E402
    make_shape_siren, unflatten_to_state_dict,
)
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.configs import SHAPES_DIR  # noqa: E402

# Import the working pieces from the canonical renderer
from phase5_image_cond.step_10_render_canonical import (  # noqa: E402
    normalize_mesh, make_camera_pose, IMG_RES,
)


def render_mesh_at_angle(verts: np.ndarray, faces: np.ndarray,
                         azimuth_deg: float = 45.0,
                         elevation_deg: float = 25.0) -> np.ndarray:
    """Same renderer as step_10, but with configurable azimuth/elevation."""
    import pyrender, trimesh

    verts_n = normalize_mesh(verts)
    mesh = trimesh.Trimesh(vertices=verts_n, faces=faces, process=True)

    pose = make_camera_pose(distance=2.5,
                            elevation_deg=elevation_deg,
                            azimuth_deg=azimuth_deg)

    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 1.0],
        ambient_light=[0.2, 0.2, 0.2],
    )

    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.7, 0.7, 0.75, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.4,
    )
    pyr_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
    scene.add(pyr_mesh)

    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(40.0))
    scene.add(camera, pose=pose)

    # Headlight follows camera
    headlight = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0)
    scene.add(headlight, pose=pose)

    # Rim light from above-left, also rotates with azimuth
    rim_pose = make_camera_pose(distance=2.5, elevation_deg=elevation_deg + 35,
                                azimuth_deg=azimuth_deg - 75)
    rim_light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
    scene.add(rim_light, pose=rim_pose)

    r = pyrender.OffscreenRenderer(IMG_RES, IMG_RES)
    color, _depth = r.render(scene)
    r.delete()
    return color


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_id", type=int, required=True)
    parser.add_argument("--azimuth", type=float, default=45.0)
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--out_dir", type=str,
                        default="/workspace/hypernet/phase5_results/altview")
    args = parser.parse_args()

    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load shape SIREN -> mesh
    template = make_shape_siren(device)
    shape_path = SHAPES_DIR / f"obj_{args.obj_id:04d}_shape.pt"
    if not shape_path.exists():
        raise SystemExit(f"shape not found: {shape_path}")
    blob = torch.load(shape_path, map_location=device, weights_only=False)
    sd = unflatten_to_state_dict(blob["weights"].to(device), template.state_dict())
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, 128, device)
    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        raise SystemExit("marching cubes failed")

    img = render_mesh_at_angle(verts, faces,
                               azimuth_deg=args.azimuth,
                               elevation_deg=args.elevation)
    out_path = out_dir / f"obj_{args.obj_id:04d}_az{int(args.azimuth):03d}_el{int(args.elevation):02d}.png"
    Image.fromarray(img).save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
