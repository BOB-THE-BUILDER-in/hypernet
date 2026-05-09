"""
Phase 4 (Path A) step 30: sample new latents, decode through VAE -> hypernet -> SIREN -> mesh.

Pipeline:
  1. DDIM sample in 64-dim VAE space
  2. Denormalize -> VAE space (mu)
  3. VAE decoder -> 256-dim hypernet latent
  4. Hypernet -> SIREN delta
  5. Anchor + delta -> SIREN
  6. Marching cubes -> mesh

Run:
    cd /workspace/hypernet
    python -m phase4_vae_diffusion.step_30_sample
    python -m phase4_vae_diffusion.step_30_sample --n_samples 8 --num_inference_steps 100
    python -m phase4_vae_diffusion.step_30_sample --diagnose_nearest
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.hypernet import Hypernet  # noqa: E402
from phase3_hypernet.configs import ANCHOR_PATH, HYPERNET_CKPT_PATH  # noqa: E402

from phase4_vae_diffusion.step_10_train_vae import LatentVAE  # noqa: E402
from phase4_vae_diffusion.step_20_train_diffusion import (  # noqa: E402
    LatentDiffusionMLP, cosine_alpha_bar,
    PHASE4_VAE_DIR, VAE_CKPT_PATH, DIFFUSION_CKPT_PATH, LATENT_STATS_PATH,
)


SAMPLES_DIR = PHASE4_VAE_DIR / "samples"


def load_all(device: str):
    # diffusion
    blob_d = torch.load(DIFFUSION_CKPT_PATH, map_location=device, weights_only=False)
    cfg_d = blob_d["config"]
    diff = LatentDiffusionMLP(
        latent_dim=cfg_d["latent_dim"], hidden=cfg_d["hidden"],
        n_layers=cfg_d["n_layers"], t_emb_dim=cfg_d["t_emb_dim"],
    ).to(device)
    diff.load_state_dict(blob_d["state_dict"])
    diff.eval()
    print(f"[sample] diffusion @ step {blob_d['step']}, ema={blob_d['loss_ema']:.5f}")

    # vae
    blob_v = torch.load(VAE_CKPT_PATH, map_location=device, weights_only=False)
    cfg_v = blob_v["config"]
    vae = LatentVAE(in_dim=cfg_v["in_dim"], vae_dim=cfg_v["vae_dim"],
                    hidden=cfg_v["hidden"]).to(device)
    vae.load_state_dict(blob_v["state_dict"])
    vae.eval()
    print(f"[sample] vae @ step {blob_v['step']}, recon_ema={blob_v['recon_ema']:.4e}, "
          f"kl_ema={blob_v['kl_ema']:.3f}")

    # hypernet
    blob_h = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    cfg_h = blob_h["config"]
    param_shapes = {k: torch.Size(v) for k, v in blob_h["param_shapes"].items()}
    hyp = Hypernet(
        latent_dim=cfg_h["latent_dim"], param_shapes=param_shapes,
        trunk_hidden=cfg_h["trunk_hidden"], trunk_layers=cfg_h["trunk_layers"],
        head_hidden=cfg_h["head_hidden"], head_layers=cfg_h["head_layers"],
        head_final_init_scale=cfg_h["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob_h["hypernet_state"])
    hyp.eval()
    print(f"[sample] hypernet @ step {blob_h['step']}, ema={blob_h['loss_ema']:.4e}")

    return diff, vae, hyp, blob_d, blob_h


@torch.no_grad()
def ddim_sample(model, n: int, latent_dim: int, T: int, n_steps: int, device: str):
    alpha_bar = cosine_alpha_bar(T).to(device)
    step_idx = torch.linspace(T - 1, 0, n_steps + 1, dtype=torch.long, device=device)
    x = torch.randn(n, latent_dim, device=device)
    for i in range(n_steps):
        t_now = step_idx[i].item()
        t_next = step_idx[i + 1].item()
        t_b = torch.full((n,), t_now, device=device, dtype=torch.long)
        t_norm = t_b.float() / max(T - 1, 1)
        x_0_pred = model(x, t_norm)
        a_now = alpha_bar[t_now]
        a_next = alpha_bar[t_next]
        eps = (x - a_now.sqrt() * x_0_pred) / (1 - a_now).sqrt().clamp(min=1e-6)
        x = a_next.sqrt() * x_0_pred + (1 - a_next).sqrt() * eps
    return x


def decode_latent_to_mesh(z_hyp: torch.Tensor, hyp, anchor_state: dict,
                          out_path: Path, device: str, mc_resolution: int = 192):
    template = make_shape_siren(device)
    deltas = hyp(z_hyp.unsqueeze(0))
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
    parser.add_argument("--diagnose_nearest", action="store_true",
                        help="report nearest training-latent cos_sim for each sample")
    args = parser.parse_args()

    device = "cuda"
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    diff, vae, hyp, blob_d, blob_h = load_all(device)

    # latent stats
    stats = torch.load(LATENT_STATS_PATH, map_location=device, weights_only=False)
    mean = stats["mean"].to(device)
    std = stats["std"].to(device)
    vae_dim = stats["vae_dim"]

    # anchor for SIREN
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    T = blob_d["diffusion"]["T"]

    # 1. sample in VAE space
    print(f"\n[sample] DDIM sampling {args.n_samples} VAE-latents "
          f"({args.num_inference_steps} steps over T={T})")
    t0 = time.time()
    z_vae_norm = ddim_sample(diff, args.n_samples, vae_dim, T,
                             args.num_inference_steps, device)
    print(f"[sample] sampled in {time.time()-t0:.2f}s")

    # 2. denormalize
    z_vae = z_vae_norm * std + mean
    print(f"[sample] z_vae stats: ||z|| mean={z_vae.norm(dim=-1).mean().item():.3f}, "
          f"per-dim mean={z_vae.mean().item():.4f}")

    # 3. VAE decode to hypernet space
    with torch.no_grad():
        z_hyp = vae.decode(z_vae)
    print(f"[sample] z_hyp stats: ||z|| mean={z_hyp.norm(dim=-1).mean().item():.3f}, "
          f"per-dim std={z_hyp.std().item():.4f}")

    # diagnostic: nearest training latent
    if args.diagnose_nearest:
        train_z = blob_h["latents"]["z"].to(device)         # (199, 256)
        train_obj_ids = blob_h["obj_ids"]
        print(f"\n[diag] nearest-neighbor cos_sim:")
        for i in range(args.n_samples):
            z = z_hyp[i:i+1]
            cos_sims = (train_z @ z.T).squeeze() / (train_z.norm(dim=-1) * z.norm() + 1e-8)
            top3 = cos_sims.argsort(descending=True)[:3]
            print(f"  sample_{i:02d}:")
            for k, idx in enumerate(top3):
                ii = idx.item()
                print(f"    #{k+1}: obj_{train_obj_ids[ii]:04d}  cos={cos_sims[ii].item():.3f}  "
                      f"L2={(train_z[ii] - z[0]).norm().item():.3f}")

    # 4. decode each
    for i in range(args.n_samples):
        print(f"\n[sample] decoding sample {i}")
        out_path = SAMPLES_DIR / f"sample_{i:02d}.obj"
        decode_latent_to_mesh(z_hyp[i], hyp, anchor_state, out_path, device,
                              args.mc_resolution)


if __name__ == "__main__":
    main()
