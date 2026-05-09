"""
Phase 4 step 10: train DDPM on the 199 hypernet latents.

Tiny MLP-based diffusion model. Operates on 256-dim latent vectors, not weights.
T=500 cosine schedule, predict x_0, MSE loss.

Run:
    cd /workspace/hypernet
    python -m phase4_latent_diffusion.step_10_train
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


# ---- paths ----
PROJECT_ROOT = Path("/workspace/hypernet")
HYPERNET_CKPT_PATH = PROJECT_ROOT / "phase3_results" / "hypernet.pt"
PHASE4_DIR = PROJECT_ROOT / "phase4_results"
DIFFUSION_CKPT_PATH = PHASE4_DIR / "latent_diffusion.pt"
LATENT_STATS_PATH = PHASE4_DIR / "latent_stats.pt"


# ---- model: simple MLP with sinusoidal time embedding ----

def sinusoidal_time_embedding(t: torch.Tensor, dim: int,
                              max_period: float = 10000.0) -> torch.Tensor:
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
    """Simple residual MLP for latent diffusion.

    Input: x (B, latent_dim) and t in [0,1] (B,)
    Output: predicted x_0 (B, latent_dim)
    """
    def __init__(self, latent_dim: int = 256, hidden: int = 512,
                 n_layers: int = 6, t_emb_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = hidden

        self.t_proj = nn.Sequential(
            nn.Linear(t_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.t_emb_dim = t_emb_dim

        self.in_proj = nn.Linear(latent_dim, hidden)

        # residual blocks: each is FiLM-modulated by time embedding
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden) for _ in range(n_layers)
        ])

        self.out_proj = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_time_embedding(t, self.t_emb_dim)
        c = self.t_proj(t_emb)                            # (B, hidden)

        h = self.in_proj(x)                                # (B, hidden)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(h)


class ResidualBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.lin1 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.film = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # FiLM modulation from time embedding
        scale, shift = self.film(c).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1 + scale) + shift
        h = F.silu(self.lin1(h))
        h = self.norm2(h)
        h = self.lin2(h)
        return x + h


# ---- diffusion ----

def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
    f = f / f[0]
    alpha_bar = f[1:]
    return alpha_bar.clamp(min=1e-6, max=0.9999).float()


# ---- main ----

def main():
    device = "cuda"
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    np.random.seed(0)

    # ---- load latents from trained hypernet ----
    if not HYPERNET_CKPT_PATH.exists():
        raise SystemExit(f"hypernet ckpt missing at {HYPERNET_CKPT_PATH}")
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    latent_z = blob["latents"]["z"].to(device)            # (n_shapes, latent_dim)
    latent_dim = latent_z.shape[1]
    n_shapes = latent_z.shape[0]
    print(f"[diff] loaded {n_shapes} latents of dim {latent_dim}")
    print(f"[diff] latent stats: ||z|| mean={latent_z.norm(dim=-1).mean().item():.3f}, "
          f"per-dim mean={latent_z.mean().item():.4f}, "
          f"per-dim std={latent_z.std().item():.4f}")

    # normalize: per-dim standardize
    mean = latent_z.mean(dim=0, keepdim=True)
    std = latent_z.std(dim=0, keepdim=True).clamp(min=1e-6)
    z_norm = (latent_z - mean) / std
    print(f"[diff] normalized: per-dim std={z_norm.std().item():.4f}, "
          f"||z_norm|| mean={z_norm.norm(dim=-1).mean().item():.3f}")

    torch.save(dict(mean=mean.cpu(), std=std.cpu(),
                    latent_dim=latent_dim, n_shapes=n_shapes),
               LATENT_STATS_PATH)

    # ---- model ----
    model = LatentDiffusionMLP(
        latent_dim=latent_dim, hidden=512, n_layers=6, t_emb_dim=128,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[diff] MLP diffusion params: {n_params:,} ({n_params/1e6:.2f}M)")

    # ---- diffusion schedule ----
    T = 500
    alpha_bar = cosine_alpha_bar(T).to(device)
    print(f"[diff] cosine schedule T={T}")

    # ---- training ----
    batch_size = 64
    steps = 30_000
    lr = 1e-3
    log_every = 500

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))

    print(f"[diff] training {steps} steps, batch={batch_size}, lr={lr}")
    t0 = time.time()
    loss_ema = None

    for step in range(steps):
        idx = torch.randint(0, n_shapes, (batch_size,), device=device)
        x_0 = z_norm[idx]                                  # (B, latent_dim)

        t = torch.randint(0, T, (batch_size,), device=device)
        a = alpha_bar[t].unsqueeze(-1)
        noise = torch.randn_like(x_0)
        x_t = a.sqrt() * x_0 + (1 - a).sqrt() * noise
        t_norm = t.float() / max(T - 1, 1)

        x_0_pred = model(x_t, t_norm)
        loss = F.mse_loss(x_0_pred, x_0)

        # cosine LR with floor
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
            print(f"  step {step+1:>6d}/{steps}  loss={loss_val:.5f}  ema={loss_ema:.5f}  "
                  f"lr={lr*lr_scale:.2e}  {elapsed:.0f}s  eta {eta:.0f}s")

    torch.save(dict(
        state_dict=model.state_dict(),
        step=steps,
        loss_ema=loss_ema,
        config=dict(latent_dim=latent_dim, hidden=512, n_layers=6, t_emb_dim=128),
        diffusion=dict(T=T, schedule="cosine", prediction_target="x_0"),
    ), DIFFUSION_CKPT_PATH)
    total = time.time() - t0
    print(f"[diff] done in {total:.0f}s ({total/60:.1f} min). Final EMA: {loss_ema:.5f}")
    print(f"[diff] saved -> {DIFFUSION_CKPT_PATH}")


if __name__ == "__main__":
    main()
