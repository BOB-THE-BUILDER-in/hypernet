"""
Phase 4 step 20: sample from latent diffusion, decode through hypernet, build meshes.

Run:
    cd /workspace/hypernet
    python -m phase4_latent_diffusion.step_20_sample
    python -m phase4_latent_diffusion.step_20_sample --n_samples 8 --num_inference_steps 100
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/workspace/hypernet")
from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.hypernet import Hypernet  # noqa: E402
from phase3_hypernet.configs import (  # noqa: E402
    ANCHOR_PATH, HYPERNET_CKPT_PATH,
)
from phase4_latent_diffusion.step_10_train import (  # noqa: E402
    LatentDiffusionMLP, cosine_alpha_bar,
    PHASE4_DIR, DIFFUSION_CKPT_PATH, LATENT_STATS_PATH,
)


SAMPLES_DIR = PHASE4_DIR / "samples"


def load_diffusion_model(device: str):
    blob = torch.load(DIFFUSION_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    model = LatentDiffusionMLP(
        latent_dim=cfg["latent_dim"], hidden=cfg["hidden"],
        n_layers=cfg["n_layers"], t_emb_dim=cfg["t_emb_dim"],
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    print(f"[sample] diffusion @ step {blob['step']}, ema={blob['loss_ema']:.5f}")
    return model, blob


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
    print(f"[sample] hypernet @ step {blob['step']}, ema={blob['loss_ema']:.4e}")
    return hyp


@torch.no_grad()
def ddim_sample(model, n_samples: int, latent_dim: int, T: int,
                num_inference_steps: int, device: str) -> torch.Tensor:
    alpha_bar = cosine_alpha_bar(T).to(device)
    step_indices = torch.linspace(T - 1, 0, num_inference_steps + 1,
                                  dtype=torch.long, device=device)
    x = torch.randn(n_samples, latent_dim, device=device)

    for i in range(num_inference_steps):
        t_now = step_indices[i].item()
        t_next = step_indices[i + 1].item()
        t_b = torch.full((n_samples,), t_now, device=device, dtype=torch.long)
        t_norm = t_b.float() / max(T - 1, 1)

        x_0_pred = model(x, t_norm)

        a_now = alpha_bar[t_now]
        a_next = alpha_bar[t_next]
        eps = (x - a_now.sqrt() * x_0_pred) / (1 - a_now).sqrt().clamp(min=1e-6)
        x = a_next.sqrt() * x_0_pred + (1 - a_next).sqrt() * eps

    return x


def decode_latent_to_mesh(z: torch.Tensor, hyp, anchor_state: dict,
                          out_path: Path, device: str, mc_resolution: int = 192):
    template = make_shape_siren(device)
    deltas = hyp(z.unsqueeze(0))
    sd = {k: v + deltas[k][0] for k, v in anchor_state.items()}
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, mc_resolution, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")

    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print(f"  marching cubes failed for {out_path.name}")
        return

    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"  saved -> {out_path.name}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        print("  trimesh not available")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=100)
    parser.add_argument("--mc_resolution", type=int, default=192)
    args = parser.parse_args()

    device = "cuda"
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # load everything
    diff_model, diff_blob = load_diffusion_model(device)
    hyp = load_hypernet(device)

    stats = torch.load(LATENT_STATS_PATH, map_location=device, weights_only=False)
    mean = stats["mean"].to(device)
    std = stats["std"].to(device)
    latent_dim = stats["latent_dim"]

    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    T = diff_blob["diffusion"]["T"]

    # sample
    print(f"\n[sample] DDIM sampling {args.n_samples} latents "
          f"({args.num_inference_steps} steps over T={T})")
    t0 = time.time()
    z_norm = ddim_sample(diff_model, args.n_samples, latent_dim,
                         T, args.num_inference_steps, device)
    print(f"[sample] sampled in {time.time()-t0:.2f}s")

    # denormalize
    z = z_norm * std + mean
    print(f"[sample] sampled latent ||z|| stats: "
          f"min={z.norm(dim=-1).min().item():.3f}, "
          f"mean={z.norm(dim=-1).mean().item():.3f}, "
          f"max={z.norm(dim=-1).max().item():.3f}")

    # decode each
    for i in range(args.n_samples):
        print(f"\n[sample] decoding sample {i}")
        out_path = SAMPLES_DIR / f"sample_{i:02d}.obj"
        decode_latent_to_mesh(z[i], hyp, anchor_state, out_path, device,
                              args.mc_resolution)


if __name__ == "__main__":
    main()
