"""
Phase 5 step 10: render each per-shape SIREN from a single canonical view.

Fixes vs v2:
  - Compute vertex normals (process=True in trimesh.Trimesh)
  - Normalize mesh to unit bounding sphere first
  - Use known-working pyrender material setup
  - Camera at fixed distance 2.5 (now reliable since mesh is normalized)

Run:
    cd /workspace/hypernet
    python -m phase5_image_cond.step_10_render_canonical
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


PHASE5_DIR = PROJECT_ROOT / "phase5_results"
RENDERS_DIR = PHASE5_DIR / "renders"
IMG_RES = 224


def list_available_obj_ids(max_id: int = 1000) -> list[int]:
    found = []
    for o in range(max_id):
        if (SHAPES_DIR / f"obj_{o:04d}_shape.pt").exists():
            found.append(o)
    return found


def normalize_mesh(verts: np.ndarray) -> np.ndarray:
    """Center at origin, scale so bounding sphere has radius 1."""
    v = verts - verts.mean(axis=0)
    r = np.linalg.norm(v, axis=1).max()
    if r > 1e-8:
        v = v / r
    return v


def make_camera_pose(distance: float = 2.5,
                     elevation_deg: float = 25.0,
                     azimuth_deg: float = 45.0) -> np.ndarray:
    el = np.deg2rad(elevation_deg)
    az = np.deg2rad(azimuth_deg)
    eye = np.array([
        distance * np.cos(el) * np.sin(az),
        distance * np.sin(el),
        distance * np.cos(el) * np.cos(az),
    ], dtype=np.float32)
    target = np.zeros(3, dtype=np.float32)
    up = np.array([0, 1, 0], dtype=np.float32)

    f = target - eye
    f /= np.linalg.norm(f)
    r_axis = np.cross(f, up)
    r_axis /= np.linalg.norm(r_axis)
    u = np.cross(r_axis, f)

    M = np.eye(4, dtype=np.float32)
    M[:3, 0] = r_axis
    M[:3, 1] = u
    M[:3, 2] = -f
    M[:3, 3] = eye
    return M


def render_mesh(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    import pyrender, trimesh

    verts_n = normalize_mesh(verts)
    # process=True => trimesh computes vertex normals + welds duplicate verts
    mesh = trimesh.Trimesh(vertices=verts_n, faces=faces, process=True)

    pose = make_camera_pose()

    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 1.0],
        ambient_light=[0.2, 0.2, 0.2],
    )

    # Material that responds clearly to directional light
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.7, 0.7, 0.75, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.4,
    )
    pyr_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
    scene.add(pyr_mesh)

    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(40.0))
    scene.add(camera, pose=pose)

    # key light: bright headlight
    headlight = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0)
    scene.add(headlight, pose=pose)

    # rim light from above-left
    rim_pose = make_camera_pose(distance=2.5, elevation_deg=60, azimuth_deg=-30)
    rim_light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
    scene.add(rim_light, pose=rim_pose)

    r = pyrender.OffscreenRenderer(IMG_RES, IMG_RES)
    color, _depth = r.render(scene)
    r.delete()
    return color


def main():
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    obj_ids = list_available_obj_ids()
    print(f"[render] {len(obj_ids)} shapes to render")

    template = make_shape_siren(device)
    t0 = time.time()
    n_failed = 0
    for i, obj_id in enumerate(obj_ids):
        out_path = RENDERS_DIR / f"obj_{obj_id:04d}.png"
        if out_path.exists():
            continue

        blob = torch.load(SHAPES_DIR / f"obj_{obj_id:04d}_shape.pt",
                          map_location=device, weights_only=False)
        sd = unflatten_to_state_dict(blob["weights"].to(device), template.state_dict())
        template.load_state_dict(sd)
        template.eval()

        sdf_grid = query_grid_sdf(template, 128, device)
        verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
        if verts is None or len(verts) < 100:
            print(f"  obj_{obj_id:04d}: marching cubes failed/too small")
            n_failed += 1
            continue

        try:
            img = render_mesh(verts, faces)
        except Exception as e:
            print(f"  obj_{obj_id:04d}: render failed: {e}")
            n_failed += 1
            continue

        from PIL import Image
        Image.fromarray(img).save(out_path)
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(obj_ids) - i - 1)
            print(f"  rendered {i+1}/{len(obj_ids)}  {elapsed:.0f}s  eta {eta:.0f}s")

    print(f"[render] done. {n_failed} failures.")
    print(f"[render] saved to {RENDERS_DIR}")


if __name__ == "__main__":
    main()
