"""Verify trained DeepSDF: reconstruct selected shapes via marching cubes.

For each requested obj_id (must be one of the trained shapes):
  1. Look up its trained latent code.
  2. Query the shared decoder on a 3D grid.
  3. Marching cubes -> mesh.
  4. Save .obj.

Run:
    cd /workspace/hypernet
    python -m phase11_deepsdf.step_20_verify --obj 0 1 2 3 4 5
    python -m phase11_deepsdf.step_20_verify --all   # reconstruct every trained shape
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .configs import CFG, DECODER_CKPT_PATH, LATENTS_PATH, RECON_DIR
from .deepsdf_decoder import make_decoder


@torch.no_grad()
def query_grid_sdf(decoder, latent, res: int, device: str) -> np.ndarray:
    grid_1d = torch.linspace(-1.0, 1.0, res, device=device)
    xs, ys, zs = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = torch.stack([xs, ys, zs], dim=-1).reshape(-1, 3)
    chunk = 65536
    out = []
    for i in range(0, pts.shape[0], chunk):
        chunk_pts = pts[i:i+chunk].unsqueeze(0)            # (1, n, 3)
        sdf = decoder(latent.unsqueeze(0), chunk_pts)[0]   # (n,)
        out.append(sdf.cpu())
    return torch.cat(out).reshape(res, res, res).numpy()


def marching_cubes_sdf(sdf, level: float = 0.0):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, nargs="+", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--res", type=int, default=192)
    args = parser.parse_args()

    device = CFG.device
    RECON_DIR.mkdir(parents=True, exist_ok=True)

    # load decoder
    blob = torch.load(DECODER_CKPT_PATH, map_location=device, weights_only=False)
    decoder = make_decoder(device)
    decoder.load_state_dict(blob["state_dict"])
    decoder.eval()
    trained_obj_ids = blob["obj_ids"]

    # load latents
    lat_blob = torch.load(LATENTS_PATH, map_location=device, weights_only=False)
    codes = lat_blob["codes"].to(device)                   # (n_shapes, latent_dim)

    # which shapes to reconstruct
    if args.all:
        target_ids = trained_obj_ids
    elif args.obj:
        target_ids = args.obj
    else:
        target_ids = trained_obj_ids[:5]
        print(f"[verify] no shapes specified; reconstructing first 5 trained: {target_ids}")

    for obj_id in target_ids:
        if obj_id not in trained_obj_ids:
            print(f"[skip] obj_{obj_id:04d} not in trained set")
            continue
        idx = trained_obj_ids.index(obj_id)
        latent = codes[idx]

        sdf = query_grid_sdf(decoder, latent, args.res, device)
        verts, faces = marching_cubes_sdf(sdf, level=0.0)
        if len(verts) == 0:
            print(f"  obj {obj_id}: marching cubes failed (sdf range "
                  f"[{sdf.min():.4f}, {sdf.max():.4f}])")
            continue
        out_path = RECON_DIR / f"obj_{obj_id:04d}_recon.obj"
        write_obj(out_path, verts, faces)
        print(f"  obj {obj_id}: verts={len(verts):,}  "
              f"sdf range [{sdf.min():.4f}, {sdf.max():.4f}]  "
              f"||z||={latent.norm():.3f}  -> {out_path}")


if __name__ == "__main__":
    main()
