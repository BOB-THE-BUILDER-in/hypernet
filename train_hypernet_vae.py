#!/usr/bin/env python3
"""
VAE-style hypernet over 100 h=90 shape SIRENs.

Same architecture as train_hypernet_over_shapes.py but with KL regularization
on the latent codes. Each shape gets (mu_i, log_sigma_i) as learnable params
instead of a free z_i. At each step:

    z = mu + sigma * eps,   eps ~ N(0, I)
    pred = H(z)
    loss = MSE(pred, target) + beta * KL(N(mu, sigma^2) || N(0, I))

The KL term forces all (mu_i, sigma_i) toward N(0, I), which:
  - packs codes in a structured ball
  - forces local smoothness (each step samples z near mu_i, hypernet must
    decode all of them coherently)
  - makes random z ~ N(0, I) at test time produce valid shapes

Beta is the main knob. Too low: no structure. Too high: codes collapse,
reconstruction fails.

Inputs:
  data/shape_sirens_h90/obj_NN.pt    targets

Outputs (data/hypernet_vae/):
  hypernet.pt        trained hypernet
  latent_codes.pt    (mu, log_sigma) per shape, plus mu as the "code"
  metrics.txt        loss curve + reconstruction + KL components

Usage:
  python train_hypernet_vae.py
  python train_hypernet_vae.py --beta 1e-3 --steps 30000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (same as non-VAE version)
# ─────────────────────────────────────────────────────────────────────────────

def load_shape_targets(directory, n=100):
    state_dicts = []
    ids = []
    for i in range(n):
        path = directory / f"obj_{i:02d}.pt"
        if not path.exists():
            print(f"  WARNING missing {path}")
            continue
        sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        state_dicts.append(sd)
        ids.append(i)

    if not state_dicts:
        raise RuntimeError(f"no shape SIRENs found in {directory}")

    template = state_dicts[0]
    param_keys = list(template.keys())
    param_shapes = [template[k].shape for k in param_keys]
    param_sizes = [int(np.prod(s)) for s in param_shapes]

    target_groups = []
    for k in param_keys:
        stacked = torch.stack([sd[k].flatten() for sd in state_dicts], dim=0)
        target_groups.append(stacked)

    return target_groups, param_keys, param_shapes, param_sizes, ids


# ─────────────────────────────────────────────────────────────────────────────
# Hypernet (identical to non-VAE)
# ─────────────────────────────────────────────────────────────────────────────

class HypernetHead(nn.Module):
    def __init__(self, latent_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, z):
        return self.net(z)


class HypernetOverShapes(nn.Module):
    def __init__(self, latent_dim, hidden, param_sizes):
        super().__init__()
        self.heads = nn.ModuleList([
            HypernetHead(latent_dim, hidden, sz) for sz in param_sizes
        ])
        self.param_sizes = param_sizes

    def forward(self, z):
        return [head(z) for head in self.heads]


# ─────────────────────────────────────────────────────────────────────────────
# Training (VAE)
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load targets
    print(f"\n[load] shape SIRENs from {args.shape_dir}")
    target_groups, param_keys, param_shapes, param_sizes, ids = load_shape_targets(
        Path(args.shape_dir), args.n_shapes
    )
    n = len(ids)
    total_dim = sum(param_sizes)
    print(f"  loaded {n} shapes, total dim per shape: {total_dim:,}")

    target_groups = [g.to(device) for g in target_groups]
    group_means = [g.mean(0, keepdim=True) for g in target_groups]
    group_stds = [g.std(0, keepdim=True).clamp_min(1e-8) for g in target_groups]
    target_groups_n = [
        (g - m) / s for g, m, s in zip(target_groups, group_means, group_stds)
    ]

    # 2. VAE-style latent: each shape has (mu, log_sigma) as learnable params
    # Initialize mu small (so KL is small at start), log_sigma near zero (sigma~1)
    mu = nn.Parameter(torch.randn(n, args.latent_dim, device=device) * 0.01)
    log_sigma = nn.Parameter(torch.zeros(n, args.latent_dim, device=device))

    # 3. Hypernet
    H = HypernetOverShapes(args.latent_dim, args.head_hidden, param_sizes).to(device)
    n_h_params = sum(p.numel() for p in H.parameters())
    print(f"\n[model] hypernet H: {n_h_params:,} params")
    print(f"        mu:        {mu.numel():,} params  ({n} × {args.latent_dim})")
    print(f"        log_sigma: {log_sigma.numel():,} params")
    print(f"        beta (KL weight): {args.beta:.1e}")

    # 4. Optimizer — separate LR for codes vs hypernet
    opt = torch.optim.Adam([
        {"params": H.parameters(), "lr": args.lr_h, "name": "H"},
        {"params": [mu],           "lr": args.lr_z, "name": "mu"},
        {"params": [log_sigma],    "lr": args.lr_z, "name": "log_sigma"},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # 5. Training
    print(f"\n[train] {args.steps} steps, full-batch ({n} shapes)")
    metrics = ["step  lr_h_     loss      recon     kl        beta_kl   ||mu||avg ||sigma||avg"]
    t0 = time.time()

    # Warmup beta: ramp from 0 to args.beta over first warmup_steps
    warmup_steps = max(args.steps // 10, 200)
    for step in range(args.steps):
        H.train()

        # Reparameterize: z = mu + sigma * eps
        sigma = torch.exp(log_sigma)
        eps = torch.randn_like(mu)
        z = mu + sigma * eps  # [n, latent_dim]

        # Forward
        preds_n = H(z)
        recon = sum(F.mse_loss(p, t) for p, t in zip(preds_n, target_groups_n))
        recon = recon / len(preds_n)

        # KL(N(mu, sigma^2) || N(0, I)) per dim, summed over dims, mean over shapes
        kl_per_shape = -0.5 * (1 + 2 * log_sigma - mu.pow(2) - sigma.pow(2)).sum(dim=1)
        kl = kl_per_shape.mean()

        # Beta warmup
        beta_eff = args.beta * min(1.0, step / warmup_steps)
        loss = recon + beta_eff * kl

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 200 == 0 or step == args.steps - 1:
            with torch.no_grad():
                mu_norm = mu.norm(dim=1).mean().item()
                sigma_norm = sigma.norm(dim=1).mean().item()

            line = (f"{step:5d}  {opt.param_groups[0]['lr']:.2e}  "
                    f"{loss.item():.4e}  {recon.item():.4e}  "
                    f"{kl.item():.4e}  {beta_eff:.2e}  "
                    f"{mu_norm:.3f}     {sigma_norm:.3f}  "
                    f"({time.time()-t0:.1f}s)")
            print("  " + line)
            metrics.append(line)

    # 6. Save outputs
    torch.save({
        "state_dict": H.state_dict(),
        "param_keys": param_keys,
        "param_shapes": param_shapes,
        "param_sizes": param_sizes,
        "latent_dim": args.latent_dim,
        "head_hidden": args.head_hidden,
        "group_means": [m.cpu() for m in group_means],
        "group_stds": [s.cpu() for s in group_stds],
        "beta": args.beta,
    }, out_dir / "hypernet.pt")

    # Save (mu, log_sigma); also save mu under "z" key for compatibility with
    # diagnose_latent_space.py and interpolate_codes.py
    torch.save({
        "mu": mu.detach().cpu(),
        "log_sigma": log_sigma.detach().cpu(),
        "z": mu.detach().cpu(),   # use mu as the canonical "code" for downstream
        "ids": ids,
    }, out_dir / "latent_codes.pt")

    # Final per-shape MSE (deterministic, using mu only — no sampling noise)
    H.eval()
    metrics.append("")
    metrics.append("Per-shape final raw-weight MSE (using mu, no sampling):")
    with torch.no_grad():
        preds_n = H(mu)
        for i, sid in enumerate(ids):
            err = 0.0
            for pn, m, s, gt in zip(preds_n, group_means, group_stds, target_groups):
                p_raw = pn[i:i+1] * s + m
                err += F.mse_loss(p_raw, gt[i:i+1]).item()
            err /= len(preds_n)
            metrics.append(f"  obj_{sid:02d}  {err:.6e}")

    (out_dir / "metrics.txt").write_text("\n".join(metrics) + "\n")
    print(f"\nOutputs in: {out_dir.resolve()}")
    print(f"  hypernet.pt       (~{n_h_params/1e6:.1f}M params)")
    print(f"  latent_codes.pt   ({n}×{args.latent_dim}, mu+log_sigma)")
    print(f"  metrics.txt       loss curve + per-shape MSE")
    print(f"\nNext: rerun diagnostics on this latent space:")
    print(f"  python diagnose_latent_space.py")
    print(f"  (point HYPERNET_PATH/CODES_PATH at data/hypernet_vae/)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape-dir", default="data/shape_sirens_h90")
    p.add_argument("--n-shapes", type=int, default=100)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--head-hidden", type=int, default=256)
    p.add_argument("--steps", type=int, default=30000,
                   help="VAE typically needs more steps than non-VAE")
    p.add_argument("--lr-h", type=float, default=1e-4)
    p.add_argument("--lr-z", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=1e-3,
                   help="KL weight; balance of reconstruction vs structure. "
                        "Higher = more structured but worse reconstruction.")
    p.add_argument("--out-dir", default="data/hypernet_vae")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
