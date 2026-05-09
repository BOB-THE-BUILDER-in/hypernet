"""
Phase 4 (Path A) step 20: train diffusion on VAE-encoded latents.

Run:
    cd /workspace/hypernet
    python -m phase4_vae_diffusion.step_20_train_diffusion
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path("/workspace/hypernet")
HYPERNET_CKPT_PATH = PROJECT_ROOT / "phase3_results" / "hypernet.pt"
PHASE4_VAE_DIR = PROJECT_ROOT / "phase4_vae_results"
VAE_CKPT_PATH = PHASE4_VAE_DIR / "vae.pt"
DIFFUSION_CKPT_PATH = PHASE4_VAE_DIR / "diffusion.pt"
LATENT_STATS_PATH = PHASE4_VAE_DIR / "latent_stats.pt"


# Reuse the same MLP arch from phase4_latent_diffusion
def sinusoidal_time_embedding(t, dim, max_period=10000.0):
    t_scaled = t.float() * 100.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t_scaled[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class LatentDiffusionMLP(nn.Module):
    def __init__(self, latent_dim=64, hidden=384, n_layers=6, t_emb_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.t_proj = nn.Sequential(
            nn.Linear(t_emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )
        self.t_emb_dim = t_emb_dim
        self.in_proj = nn.Linear(latent_dim, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden) for _ in range(n_layers)])
        self.out_proj = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t):
        t_emb = sinusoidal_time_embedding(t, self.t_emb_dim)
        c = self.t_proj(t_emb)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(h)


class ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.lin1 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.film = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        scale, shift = self.film(c).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1 + scale) + shift
        h = F.silu(self.lin1(h))
        h = self.norm2(h)
        h = self.lin2(h)
        return x + h


def cosine_alpha_bar(num_steps, s=0.008):
    t = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
    f = f / f[0]
    return f[1:].clamp(min=1e-6, max=0.9999).float()


def main():
    device = "cuda"
    sys.path.insert(0, str(PROJECT_ROOT))
    from phase4_vae_diffusion.step_10_train_vae import LatentVAE

    if not VAE_CKPT_PATH.exists():
        raise SystemExit(f"vae ckpt missing at {VAE_CKPT_PATH} — run step_10 first")

    torch.manual_seed(0)
    np.random.seed(0)

    # ---- load hypernet latents and encode through VAE ----
    blob_h = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    latent_z = blob_h["latents"]["z"].to(device)        # (n_shapes, 256)

    blob_v = torch.load(VAE_CKPT_PATH, map_location=device, weights_only=False)
    cfg_v = blob_v["config"]
    vae = LatentVAE(in_dim=cfg_v["in_dim"], vae_dim=cfg_v["vae_dim"],
                    hidden=cfg_v["hidden"]).to(device)
    vae.load_state_dict(blob_v["state_dict"])
    vae.eval()
    vae_dim = cfg_v["vae_dim"]
    print(f"[diff] loaded VAE (vae_dim={vae_dim})")

    with torch.no_grad():
        mu, log_sigma = vae.encode(latent_z)
    z_vae = mu                                           # use deterministic mean codes
    n_shapes = z_vae.shape[0]
    print(f"[diff] encoded {n_shapes} hypernet latents -> VAE space")
    print(f"[diff] vae mu stats: per-dim mean={mu.mean().item():.4f}, "
          f"std={mu.std().item():.4f}, ||mu|| mean={mu.norm(dim=-1).mean().item():.3f}")

    # standardize VAE codes (should already be ~N(0,I) but normalize for safety)
    mean = z_vae.mean(dim=0, keepdim=True)
    std = z_vae.std(dim=0, keepdim=True).clamp(min=1e-6)
    z_norm = (z_vae - mean) / std
    torch.save(dict(mean=mean.cpu(), std=std.cpu(), vae_dim=vae_dim,
                    n_shapes=n_shapes), LATENT_STATS_PATH)
    print(f"[diff] normalized: per-dim std={z_norm.std().item():.4f}")

    # ---- model ----
    model = LatentDiffusionMLP(latent_dim=vae_dim, hidden=384, n_layers=6, t_emb_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[diff] params: {n_params:,} ({n_params/1e6:.2f}M)")

    # ---- diffusion ----
    T = 500
    alpha_bar = cosine_alpha_bar(T).to(device)

    batch_size = 64
    steps = 30_000
    lr = 1e-3
    log_every = 500

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))

    print(f"[diff] training {steps} steps batch={batch_size} lr={lr}")
    t0 = time.time()
    loss_ema = None
    for step in range(steps):
        idx = torch.randint(0, n_shapes, (batch_size,), device=device)
        x_0 = z_norm[idx]
        t = torch.randint(0, T, (batch_size,), device=device)
        a = alpha_bar[t].unsqueeze(-1)
        noise = torch.randn_like(x_0)
        x_t = a.sqrt() * x_0 + (1 - a).sqrt() * noise
        t_norm = t.float() / max(T - 1, 1)

        x_0_pred = model(x_t, t_norm)
        loss = F.mse_loss(x_0_pred, x_0)

        progress = step / steps
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_val = float(loss.item())
        loss_ema = loss_val if loss_ema is None else 0.999 * loss_ema + 0.001 * loss_val
        if (step + 1) % log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (steps - step - 1)
            print(f"  step {step+1:>5d}/{steps}  loss={loss_val:.5f}  ema={loss_ema:.5f}  "
                  f"lr={lr*lr_scale:.2e}  {elapsed:.0f}s  eta {eta:.0f}s")

    torch.save(dict(
        state_dict=model.state_dict(),
        step=steps, loss_ema=loss_ema,
        config=dict(latent_dim=vae_dim, hidden=384, n_layers=6, t_emb_dim=128),
        diffusion=dict(T=T, schedule="cosine", prediction_target="x_0"),
    ), DIFFUSION_CKPT_PATH)
    total = time.time() - t0
    print(f"[diff] done in {total:.0f}s ({total/60:.1f} min). EMA: {loss_ema:.5f}")
    print(f"[diff] saved -> {DIFFUSION_CKPT_PATH}")


if __name__ == "__main__":
    main()
