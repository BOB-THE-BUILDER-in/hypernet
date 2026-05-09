#!/usr/bin/env python3
"""
Single hypernet over 100 h=90 shape SIRENs.

Architecture (per-layer head, the one that worked at 1e-10 precision):

    z_i (128-dim, learnable)
         │
         ▼
    ┌────hypernet H────┐
    │  head 1 → W0     │
    │  head 2 → b0     │
    │  head 3 → W1     │
    │  head 4 → b1     │
    │  ...             │
    │  head 8 → W_out  │
    └──────────────────┘
         │
         ▼
    flatten → match θ_i (25K-dim h=90 SIREN weights)

Each head is a tiny MLP (128 → 256 → 256 → param_group_size) with small-init
final layer to keep predictions stable through SIREN's sin(ω₀·Wx).

Loss = MSE(H(z_i), θ_i) summed over all 100 shapes. Both H and {z_i} updated
jointly. After training, the dataset is represented by:
  - 1 trained hypernet H (~few M params)
  - 100 latent codes z_i (128 dims each)

Total compressed representation: 100 × 128 = 12,800 numbers vs.
100 × 25,021 = 2.5M numbers in the per-shape SIREN representation.
~200× smaller. And the latent space is structured (you can interpolate).

Inputs:
  data/shape_sirens_h90/obj_NN.pt    targets

Outputs (data/hypernet_over_shapes/):
  hypernet.pt        trained hypernet weights + per-group dims
  latent_codes.pt    100 × 128-dim latent codes
  metrics.txt        loss curve + per-shape final MSE
  predicted/obj_NN_pred.npy   each shape's predicted weight vector

Usage:
  python train_hypernet_over_shapes.py
  python train_hypernet_over_shapes.py --steps 20000 --latent-dim 128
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
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_shape_targets(directory, n=100):
    """Load 100 shape SIRENs as (state_dicts, ids).
    Also returns the per-parameter-group shapes for hypernet head sizing."""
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

    # Use first shape's structure for head sizing
    template = state_dicts[0]
    param_keys = list(template.keys())
    param_shapes = [template[k].shape for k in param_keys]
    param_sizes = [int(np.prod(s)) for s in param_shapes]

    # Stack each parameter group into [N, group_size] tensors
    target_groups = []
    for k in param_keys:
        stacked = torch.stack([sd[k].flatten() for sd in state_dicts], dim=0)
        target_groups.append(stacked)

    return target_groups, param_keys, param_shapes, param_sizes, ids


# ─────────────────────────────────────────────────────────────────────────────
# Hypernet with per-layer heads
# ─────────────────────────────────────────────────────────────────────────────

class HypernetHead(nn.Module):
    """One MLP head producing one parameter group of the target SIREN.
    Final layer is small-init so predictions stay near zero initially."""

    def __init__(self, latent_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        # Small-init final layer — critical for SIREN-target stability
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, z):
        return self.net(z)


class HypernetOverShapes(nn.Module):
    """Stack of per-group heads. H(z) → list of [batch, group_size] tensors."""

    def __init__(self, latent_dim, hidden, param_sizes):
        super().__init__()
        self.heads = nn.ModuleList([
            HypernetHead(latent_dim, hidden, sz) for sz in param_sizes
        ])
        self.param_sizes = param_sizes

    def forward(self, z):
        """z: [N, latent_dim]  →  list of [N, group_size]"""
        return [head(z) for head in self.heads]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predicted").mkdir(exist_ok=True)

    # 1. Load targets
    print(f"\n[load] shape SIRENs from {args.shape_dir}")
    target_groups, param_keys, param_shapes, param_sizes, ids = load_shape_targets(
        Path(args.shape_dir), args.n_shapes
    )
    n = len(ids)
    total_dim = sum(param_sizes)
    print(f"  loaded {n} shapes, total dim per shape: {total_dim:,}")
    print(f"  parameter groups ({len(param_keys)}):")
    for k, s, sz in zip(param_keys, param_shapes, param_sizes):
        print(f"    {k:30s}  shape={tuple(s)}  size={sz:,}")

    # Move targets to device
    target_groups = [g.to(device) for g in target_groups]

    # Per-group standardization (each group has different scale)
    group_means = [g.mean(0, keepdim=True) for g in target_groups]
    group_stds = [g.std(0, keepdim=True).clamp_min(1e-8) for g in target_groups]
    target_groups_n = [
        (g - m) / s for g, m, s in zip(target_groups, group_means, group_stds)
    ]

    # 2. Initialize latent codes (small Gaussian)
    z = nn.Parameter(torch.randn(n, args.latent_dim, device=device) * 0.01)

    # 3. Build hypernet
    H = HypernetOverShapes(args.latent_dim, args.head_hidden, param_sizes).to(device)
    n_h_params = sum(p.numel() for p in H.parameters())
    n_z_params = z.numel()
    print(f"\n[model] hypernet H: {n_h_params:,} params  "
          f"(per-head hidden={args.head_hidden})")
    print(f"        latent codes z: {n_z_params:,} params  "
          f"({n} × {args.latent_dim})")

    # 4. Optimizer — separate LR for codes vs hypernet
    opt = torch.optim.Adam([
        {"params": H.parameters(), "lr": args.lr_h, "name": "H"},
        {"params": [z],            "lr": args.lr_z, "name": "z"},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # 5. Training loop — full batch (all 100 shapes per step)
    print(f"\n[train] {args.steps} steps, full-batch ({n} shapes)")
    metrics = ["step  lr_h_     lr_z_     loss_n      loss_raw"]
    t0 = time.time()
    best_loss = float("inf")
    for step in range(args.steps):
        H.train()
        preds_n = H(z)  # list of [N, group_size]

        # Per-group MSE on standardized targets, summed
        loss = sum(F.mse_loss(p, t) for p, t in zip(preds_n, target_groups_n))
        loss = loss / len(preds_n)  # average across groups

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 200 == 0 or step == args.steps - 1:
            with torch.no_grad():
                # Compute raw-weight MSE for interpretability
                raw_err = 0.0
                for pn, m, s, gt in zip(preds_n, group_means, group_stds, target_groups):
                    p_raw = pn * s + m
                    raw_err += F.mse_loss(p_raw, gt).item()
                raw_err /= len(preds_n)

            line = (f"{step:5d}  "
                    f"{opt.param_groups[0]['lr']:.2e}  "
                    f"{opt.param_groups[1]['lr']:.2e}  "
                    f"{loss.item():.6e}  {raw_err:.6e}  "
                    f"({time.time()-t0:.1f}s)")
            print("  " + line)
            metrics.append(line)
            if loss.item() < best_loss:
                best_loss = loss.item()

    print(f"\n[done] best normalized loss: {best_loss:.6e}")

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
    }, out_dir / "hypernet.pt")

    torch.save({
        "z": z.detach().cpu(),
        "ids": ids,
    }, out_dir / "latent_codes.pt")

    # Per-shape predictions (denormalized, full weight vector)
    H.eval()
    with torch.no_grad():
        preds_n = H(z)
        for i, sid in enumerate(ids):
            full_vec = []
            for pn, m, s in zip(preds_n, group_means, group_stds):
                p_raw = pn[i:i+1] * s + m   # [1, group_size]
                full_vec.append(p_raw[0].cpu().numpy())
            full_vec = np.concatenate(full_vec)
            np.save(out_dir / "predicted" / f"obj_{sid:02d}_pred.npy", full_vec)

    # Per-shape final MSE
    metrics.append("")
    metrics.append("Per-shape final raw-weight MSE:")
    with torch.no_grad():
        preds_n = H(z)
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
    print(f"  latent_codes.pt   ({n}×{args.latent_dim})")
    print(f"  predicted/        100 predicted weight vectors")
    print(f"  metrics.txt       loss curve + per-shape MSE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape-dir", default="data/shape_sirens_h90")
    p.add_argument("--n-shapes", type=int, default=100)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--head-hidden", type=int, default=256)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr-h", type=float, default=1e-4,
                   help="learning rate for hypernet H")
    p.add_argument("--lr-z", type=float, default=1e-3,
                   help="learning rate for latent codes z (typically 10× lr_h)")
    p.add_argument("--out-dir", default="data/hypernet_over_shapes")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
