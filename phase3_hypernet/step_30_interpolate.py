"""
Phase 3 step 30: interpolate between two trained latents, decode each to a mesh.

Tests whether the latent space is smooth: the 5 intermediate meshes
between known shapes should be plausible transitional forms, not degenerate.

Run:
    cd /workspace/hypernet
    python -m phase3_hypernet.step_30_interpolate --obj_a 0 --obj_b 100
    python -m phase3_hypernet.step_30_interpolate --obj_a 50 --obj_b 198 --n_steps 7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .configs import CFG, ANCHOR_PATH, HYPERNET_CKPT_PATH, PHASE3_DIR
from .hypernet import Hypernet, LatentBank

sys.path.insert(0, "/workspace/hypernet")
from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)


def load_hypernet(device: str):
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    param_shapes = {k: torch.Size(v) for k, v in blob["param_shapes"].items()}
    hyp = Hypernet(
        latent_dim=cfg["latent_dim"],
        param_shapes=param_shapes,
        trunk_hidden=cfg["trunk_hidden"],
        trunk_layers=cfg["trunk_layers"],
        head_hidden=cfg["head_hidden"],
        head_layers=cfg["head_layers"],
        head_final_init_scale=cfg["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob["hypernet_state"])
    hyp.eval()

    n_shapes = len(blob["obj_ids"])
    latents = LatentBank(n_shapes, cfg["latent_dim"]).to(device)
    latents.load_state_dict(blob["latents"])

    print(f"[interp] loaded hypernet @ step {blob['step']}, ema={blob['loss_ema']:.4e}")
    return hyp, latents, blob["obj_ids"]


def decode_z_to_mesh(z: torch.Tensor, hyp, anchor_state: dict, device: str,
                     out_path: Path, mc_resolution: int = 192):
    """z: (latent_dim,). Build SIREN, run marching cubes, save."""
    template = make_shape_siren(device)
    with torch.no_grad():
        deltas = hyp(z.unsqueeze(0))                # dict of (1, *shape)
    sd = {k: v + deltas[k][0] for k, v in anchor_state.items()}
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, mc_resolution, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")

    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print(f"  marching cubes failed for {out_path.name}")
        return None

    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"  saved -> {out_path.name}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        print("  trimesh not available")
    return verts.shape[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_a", type=int, required=True)
    parser.add_argument("--obj_b", type=int, required=True)
    parser.add_argument("--n_steps", type=int, default=5,
                        help="number of interpolation points including endpoints (default 5)")
    parser.add_argument("--mode", choices=["linear", "slerp"], default="linear",
                        help="linear interpolation or spherical (slerp)")
    args = parser.parse_args()

    device = CFG.device
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    hyp, latents, obj_ids = load_hypernet(device)
    if args.obj_a not in obj_ids or args.obj_b not in obj_ids:
        raise SystemExit(f"obj_a={args.obj_a} or obj_b={args.obj_b} not in training set")

    idx_a = obj_ids.index(args.obj_a)
    idx_b = obj_ids.index(args.obj_b)
    z_a = latents.z[idx_a].detach()
    z_b = latents.z[idx_b].detach()

    print(f"[interp] obj_{args.obj_a:04d} -> obj_{args.obj_b:04d}, "
          f"{args.n_steps} steps, {args.mode}")
    print(f"[interp]   ||z_a||={z_a.norm().item():.3f}  "
          f"||z_b||={z_b.norm().item():.3f}  "
          f"||z_a - z_b||={(z_a - z_b).norm().item():.3f}")
    cos_ab = (z_a * z_b).sum() / (z_a.norm() * z_b.norm() + 1e-8)
    print(f"[interp]   cos(z_a, z_b) = {cos_ab.item():.4f}")

    out_dir = PHASE3_DIR / "interpolations" / f"{args.obj_a:04d}_to_{args.obj_b:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_steps):
        t = i / (args.n_steps - 1)         # 0.0 ... 1.0
        if args.mode == "linear":
            z = (1 - t) * z_a + t * z_b
        else:  # slerp
            theta = torch.acos(cos_ab.clamp(-0.9999, 0.9999))
            sin_theta = torch.sin(theta)
            if sin_theta.abs() < 1e-6:
                z = (1 - t) * z_a + t * z_b
            else:
                w_a = torch.sin((1 - t) * theta) / sin_theta
                w_b = torch.sin(t * theta) / sin_theta
                z = w_a * z_a + w_b * z_b

        out_path = out_dir / f"step_{i}_t{t:.2f}.obj"
        print(f"\n[interp] t={t:.2f} (||z||={z.norm().item():.3f})")
        decode_z_to_mesh(z, hyp, anchor_state, device, out_path)


if __name__ == "__main__":
    main()
