"""
Phase 4 (Path A) step 10: train VAE on the 199 hypernet latents.

VAE compresses 256-dim hypernet latents to 64-dim VAE latents, with KL loss
pushing the VAE latents toward N(0,I). This gives diffusion a smooth,
compact, normally-distributed space to operate in.

Run:
    cd /workspace/hypernet
    python -m phase4_vae_diffusion.step_10_train_vae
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


# --- VAE ---

class LatentVAE(nn.Module):
    """Encoder and decoder for compressing hypernet latents."""
    def __init__(self, in_dim: int = 256, vae_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.in_dim = in_dim
        self.vae_dim = vae_dim

        # encoder: in_dim -> hidden -> hidden -> 2*vae_dim (mu, log_sigma)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * vae_dim),
        )

        # decoder: vae_dim -> hidden -> hidden -> in_dim
        self.decoder = nn.Sequential(
            nn.Linear(vae_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, in_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, in_dim) -> (mu, log_sigma) each (B, vae_dim)."""
        h = self.encoder(x)
        mu, log_sigma = h.chunk(2, dim=-1)
        # clamp log_sigma for numerical stability
        log_sigma = log_sigma.clamp(min=-10.0, max=2.0)
        return mu, log_sigma

    def reparameterize(self, mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mu)
        return mu + (0.5 * log_sigma).exp() * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_sigma = self.encode(x)
        z = self.reparameterize(mu, log_sigma)
        x_recon = self.decode(z)
        return x_recon, mu, log_sigma


def kl_divergence(mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, sigma^2) || N(0, I)). Returns scalar mean KL per dim."""
    return 0.5 * (mu ** 2 + log_sigma.exp() - 1.0 - log_sigma).mean()


def main():
    device = "cuda"
    PHASE4_VAE_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    np.random.seed(0)

    # ---- load hypernet latents ----
    if not HYPERNET_CKPT_PATH.exists():
        raise SystemExit(f"hypernet ckpt missing at {HYPERNET_CKPT_PATH}")
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    latent_z = blob["latents"]["z"].to(device)            # (n_shapes, 256)
    n_shapes = latent_z.shape[0]
    in_dim = latent_z.shape[1]
    print(f"[vae] loaded {n_shapes} latents of dim {in_dim}")
    print(f"[vae] latent stats: ||z|| mean={latent_z.norm(dim=-1).mean().item():.3f}, "
          f"per-dim std={latent_z.std().item():.4f}")

    # ---- model ----
    vae_dim = 64
    vae = LatentVAE(in_dim=in_dim, vae_dim=vae_dim, hidden=256).to(device)
    n_params = sum(p.numel() for p in vae.parameters())
    print(f"[vae] params: {n_params:,} ({n_params/1e6:.2f}M)  vae_dim={vae_dim}")

    # ---- training ----
    batch_size = 64
    steps = 20_000
    lr = 1e-3
    log_every = 500
    # KL weight schedule: warm up from 0 to 1.0 over first 3000 steps
    # (free-bits style — let recon loss settle before pushing KL)
    kl_warmup = 3000
    kl_weight_max = 1e-2          # KL weight is small — let recon dominate
    log_every = 500

    opt = torch.optim.AdamW(vae.parameters(), lr=lr, betas=(0.9, 0.95))

    print(f"[vae] training {steps} steps, batch={batch_size}, lr={lr}, "
          f"kl_weight={kl_weight_max} (warmup {kl_warmup})")
    t0 = time.time()
    recon_ema = None
    kl_ema = None

    for step in range(steps):
        idx = torch.randint(0, n_shapes, (batch_size,), device=device)
        x = latent_z[idx]

        x_recon, mu, log_sigma = vae(x)
        recon_loss = F.mse_loss(x_recon, x)
        kl = kl_divergence(mu, log_sigma)

        kl_w = kl_weight_max * min(1.0, step / kl_warmup)
        loss = recon_loss + kl_w * kl

        # cosine LR with floor
        progress = step / steps
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()

        recon_val = float(recon_loss.item())
        kl_val = float(kl.item())
        recon_ema = recon_val if recon_ema is None else 0.999 * recon_ema + 0.001 * recon_val
        kl_ema = kl_val if kl_ema is None else 0.999 * kl_ema + 0.001 * kl_val

        if (step + 1) % log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (steps - step - 1)
            print(f"  step {step+1:>5d}/{steps}  "
                  f"recon={recon_val:.5e}  recon_ema={recon_ema:.5e}  "
                  f"kl={kl_val:.4f}  kl_ema={kl_ema:.4f}  "
                  f"kl_w={kl_w:.5f}  {elapsed:.0f}s  eta {eta:.0f}s")

    torch.save(dict(
        state_dict=vae.state_dict(),
        step=steps,
        recon_ema=recon_ema,
        kl_ema=kl_ema,
        config=dict(in_dim=in_dim, vae_dim=vae_dim, hidden=256),
    ), VAE_CKPT_PATH)
    total = time.time() - t0
    print(f"[vae] done in {total:.0f}s ({total/60:.1f} min). "
          f"recon_ema={recon_ema:.5e}, kl_ema={kl_ema:.4f}")
    print(f"[vae] saved -> {VAE_CKPT_PATH}")


if __name__ == "__main__":
    main()
