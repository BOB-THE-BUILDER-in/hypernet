"""
Phase 3 step 40: convex-combination sampler.

Generates novel shapes by computing weighted blends of trained latents:
  z_new = sum_i w_i * z_i,  where w in simplex (Dirichlet sample)

Two sampling modes:
  --mode dirichlet : sample from Dirichlet(alpha) over all 199 latents
  --mode pair      : sample 2 random latents, blend at random t in [0.2, 0.8]

The Dirichlet alpha controls concentration:
  alpha=0.1 -> sparse (mostly 1-2 active shapes)
  alpha=1.0 -> uniform (uniform mixture, ~roughly equal weights)
  alpha=5.0 -> dense (all 199 shapes contribute roughly equally)

For "novel but recognizable" shapes, low-alpha Dirichlet (e.g. 0.3) tends
to work well — it picks 2-5 dominant shapes to blend.

Run:
    cd /workspace/hypernet
    python -m phase3_hypernet.step_40_blend
    python -m phase3_hypernet.step_40_blend --n_samples 8 --mode dirichlet --alpha 0.3
    python -m phase3_hypernet.step_40_blend --n_samples 8 --mode pair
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
        latent_dim=cfg["latent_dim"], param_shapes=param_shapes,
        trunk_hidden=cfg["trunk_hidden"], trunk_layers=cfg["trunk_layers"],
        head_hidden=cfg["head_hidden"], head_layers=cfg["head_layers"],
        head_final_init_scale=cfg["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob["hypernet_state"])
    hyp.eval()

    n_shapes = len(blob["obj_ids"])
    latents = LatentBank(n_shapes, cfg["latent_dim"]).to(device)
    latents.load_state_dict(blob["latents"])

    print(f"[blend] loaded hypernet @ step {blob['step']}, "
          f"ema={blob['loss_ema']:.4e}, jitter_sigma={blob.get('jitter_sigma', 0)}")
    return hyp, latents, blob["obj_ids"]


def decode_z_to_mesh(z: torch.Tensor, hyp, anchor_state: dict, device: str,
                     out_path: Path, mc_resolution: int = 192):
    template = make_shape_siren(device)
    with torch.no_grad():
        deltas = hyp(z.unsqueeze(0))
    sd = {k: v + deltas[k][0] for k, v in anchor_state.items()}
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, mc_resolution, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")

    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print("  marching cubes failed")
        return None

    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"  saved -> {out_path.name}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        print("  trimesh not available")


def sample_dirichlet_blend(train_z: torch.Tensor, alpha: float, device: str
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample weights w ~ Dirichlet(alpha), return z = sum_i w_i * z_i and weights."""
    n = train_z.shape[0]
    alphas = torch.full((n,), alpha, device=device)
    w = torch.distributions.Dirichlet(alphas).sample()
    z = (w.unsqueeze(-1) * train_z).sum(dim=0)
    return z, w


def sample_pair_blend(train_z: torch.Tensor, device: str,
                      t_min: float = 0.2, t_max: float = 0.8
                      ) -> tuple[torch.Tensor, int, int, float]:
    n = train_z.shape[0]
    a, b = torch.randperm(n, device=device)[:2].tolist()
    t = float(t_min + (t_max - t_min) * torch.rand(1, device=device).item())
    z = (1 - t) * train_z[a] + t * train_z[b]
    return z, a, b, t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--mode", choices=["dirichlet", "pair"], default="dirichlet")
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Dirichlet concentration. <1 = sparse (few dominant), >1 = dense")
    parser.add_argument("--mc_resolution", type=int, default=192)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    device = CFG.device
    if args.seed is not None:
        torch.manual_seed(args.seed)

    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    hyp, latents, obj_ids = load_hypernet(device)
    train_z = latents.z.detach()                       # (n_shapes, latent_dim)
    n_shapes = train_z.shape[0]

    out_dir = PHASE3_DIR / "blends"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[blend] generating {args.n_samples} samples, mode={args.mode}")
    if args.mode == "dirichlet":
        print(f"[blend] Dirichlet alpha={args.alpha}")

    for i in range(args.n_samples):
        if args.mode == "dirichlet":
            z, w = sample_dirichlet_blend(train_z, args.alpha, device)
            # report top-5 contributing shapes
            top5 = w.argsort(descending=True)[:5]
            top5_strs = [f"obj_{obj_ids[idx.item()]:04d}({w[idx].item():.2f})"
                         for idx in top5]
            print(f"\n[blend] sample {i}: top5={', '.join(top5_strs)}, "
                  f"||z||={z.norm().item():.3f}")
            out_path = out_dir / f"dirichlet_a{args.alpha}_sample_{i:02d}.obj"
        else:  # pair
            z, a, b, t = sample_pair_blend(train_z, device)
            print(f"\n[blend] sample {i}: obj_{obj_ids[a]:04d} -> obj_{obj_ids[b]:04d}, "
                  f"t={t:.2f}, ||z||={z.norm().item():.3f}")
            out_path = out_dir / f"pair_{obj_ids[a]:04d}_{obj_ids[b]:04d}_t{t:.2f}.obj"

        decode_z_to_mesh(z, hyp, anchor_state, device, out_path, args.mc_resolution)


if __name__ == "__main__":
    main()
