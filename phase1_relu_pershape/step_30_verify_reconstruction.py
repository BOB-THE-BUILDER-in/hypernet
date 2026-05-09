"""Verify a trained ReLU+PE per-shape decoder by extracting its mesh.

Run:
    cd /workspace/hypernet
    python -m phase1_relu_pershape.step_30_verify_reconstruction --obj 119 --res 192
    python -m phase1_relu_pershape.step_30_verify_reconstruction --obj 0 50 100 150 198
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .configs import DECODERS_DIR, RECON_DIR
from .relu_sdf import make_relu_sdf, unflatten_to_state_dict


@torch.no_grad()
def query_grid_sdf(model, res: int, device: str) -> np.ndarray:
    grid_1d = torch.linspace(-1.0, 1.0, res, device=device)
    xs, ys, zs = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = torch.stack([xs, ys, zs], dim=-1).reshape(-1, 3)
    chunk = 65536
    sdf_vals = []
    for i in range(0, pts.shape[0], chunk):
        sdf_vals.append(model(pts[i:i+chunk]).cpu())
    return torch.cat(sdf_vals).reshape(res, res, res).numpy()


def marching_cubes_sdf(sdf: np.ndarray, level: float = 0.0):
    from skimage import measure
    if sdf.min() > level or sdf.max() < level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    res = sdf.shape[0]
    spacing = 2.0 / (res - 1)
    verts, faces, _, _ = measure.marching_cubes(sdf, level=level,
                                                 spacing=(spacing,)*3)
    verts -= 1.0
    return verts, faces


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def reconstruct_one(obj_id: int, res: int, device: str):
    blob = torch.load(DECODERS_DIR / f"obj_{obj_id:04d}_relu.pt",
                      map_location=device, weights_only=False)
    template = make_relu_sdf(device)
    sd = unflatten_to_state_dict(blob["weights"].to(device), template.state_dict())
    template.load_state_dict(sd)
    template.eval()

    sdf = query_grid_sdf(template, res, device)
    verts, faces = marching_cubes_sdf(sdf, level=0.0)
    if len(verts) == 0:
        print(f"  obj {obj_id}: marching cubes failed (sdf range "
              f"[{sdf.min():.4f}, {sdf.max():.4f}])")
        return
    RECON_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RECON_DIR / f"obj_{obj_id:04d}_relu_recon.obj"
    write_obj(out_path, verts, faces)
    print(f"  obj {obj_id}: verts={len(verts):,}  faces={len(faces):,}  "
          f"sdf range [{sdf.min():.4f}, {sdf.max():.4f}]  -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, nargs="+", default=[119])
    parser.add_argument("--res", type=int, default=192)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for o in args.obj:
        reconstruct_one(o, args.res, device)


if __name__ == "__main__":
    main()
