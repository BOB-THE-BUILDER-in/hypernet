#!/usr/bin/env python3
"""
Direct hypernet → h=90 shape-SIREN mapper.

The thesis: shrinking shape-SIREN from 264K to 25K params (h=90) should make
direct weight-space prediction tractable without an AE. Previous result with
264K targets at N=100 was MSE 0.246; with AE-rescue it dropped to 1.4e-5 in
latent space. This experiment: can we hit usable MSE on raw 25K weights?

Inputs:
  data/hypernets/obj_NN.pt           17.9M-dim hypernet weight vectors (existing)
  data/shape_sirens_h90/obj_NN.pt    25K-dim h=90 shape SIRENs (just retrained)

Pipeline:
  1. Load all 100 hypernet state_dicts, flatten each to a vector
  2. Load all 100 h=90 shape SIREN state_dicts, flatten each
  3. Standardize both (zero mean, unit std per-dim)
  4. Train MLP: 17.9M → 4096 → 1024 → 25021
  5. Hold out a few shapes for OOD eval
  6. Track in-distribution and held-out MSE
  7. Save mapper + normalization stats

Key knobs:
  --val-ids:   shape ids reserved for held-out eval (default: '95,96,97,98,99')
  --steps:     training steps (default 5000)
  --lr:        learning rate (default 5e-5)
  --hidden:    mapper hidden width (default 4096; comma-separated for multi-layer)

Outputs (data/mapper_h90_direct/):
  mapper.pt           trained MLP state_dict + arch info
  norm_stats.pt       mean/std for input and output
  metrics.txt         per-step loss, in-dist vs OOD MSE
  predictions/        per-shape predicted weight vectors (numpy .npy)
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

def flatten_state_dict(sd):
    """Concatenate all tensors in a state_dict into a single 1D tensor."""
    return torch.cat([v.flatten() for v in sd.values()])


def load_weight_vectors(directory, n=100, prefix="obj_", suffix=".pt"):
    """Load N state_dicts from `directory/{prefix}NN{suffix}` and flatten each.
    
    Handles both bare state_dicts and {'state_dict': ...} wrappers."""
    vectors = []
    ids = []
    for i in range(n):
        path = directory / f"{prefix}{i:02d}{suffix}"
        if not path.exists():
            print(f"  WARNING: missing {path}, skipping")
            continue
        ckpt = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
        vec = flatten_state_dict(sd)
        vectors.append(vec)
        ids.append(i)
    if not vectors:
        raise RuntimeError(f"no checkpoints found under {directory}")
    return torch.stack(vectors), ids


# ─────────────────────────────────────────────────────────────────────────────
# Mapper architecture
# ─────────────────────────────────────────────────────────────────────────────

class DirectMapper(nn.Module):
    """MLP from flattened hypernet weights to flattened shape-SIREN weights."""

    def __init__(self, in_dim, out_dim, hidden_dims=(4096, 1024)):
        super().__init__()
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)
        # Small-init final layer — reduces SIREN-sensitivity issues
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)

    # Load weights (kept on CPU; too big for GPU)
    print(f"\n[load] hypernets from {args.hypernet_dir}")
    X_all, hyp_ids = load_weight_vectors(Path(args.hypernet_dir), args.n_shapes)
    print(f"  loaded {len(hyp_ids)} hypernets, dim={X_all.shape[1]:,}")

    print(f"\n[load] h=90 shape SIRENs from {args.shape_dir}")
    Y_all, shape_ids = load_weight_vectors(Path(args.shape_dir), args.n_shapes)
    print(f"  loaded {len(shape_ids)} shape SIRENs, dim={Y_all.shape[1]:,}")

    # Verify alignment
    if hyp_ids != shape_ids:
        common = sorted(set(hyp_ids) & set(shape_ids))
        print(f"  alignment mismatch; using {len(common)} common ids")
        keep_h = [hyp_ids.index(i) for i in common]
        keep_s = [shape_ids.index(i) for i in common]
        X_all = X_all[keep_h]
        Y_all = Y_all[keep_s]
        all_ids = common
    else:
        all_ids = hyp_ids

    n_total = len(all_ids)

    # Train / OOD split (still on CPU)
    val_ids = [int(x) for x in args.val_ids.split(",")] if args.val_ids else []
    val_idx = [i for i, sid in enumerate(all_ids) if sid in val_ids]
    train_idx = [i for i in range(n_total) if i not in val_idx]
    print(f"\n[split] train: {len(train_idx)} shapes, held-out: {len(val_idx)} shapes "
          f"({val_ids})")

    X_tr = X_all[train_idx]   # CPU
    Y_tr = Y_all[train_idx]   # CPU

    # Standardize using train stats only (compute on CPU)
    x_mean = X_tr.mean(0, keepdim=True)
    x_std = X_tr.std(0, keepdim=True).clamp_min(1e-8)
    y_mean = Y_tr.mean(0, keepdim=True)
    y_std = Y_tr.std(0, keepdim=True).clamp_min(1e-8)

    # Pre-normalize on CPU (in-place to save memory)
    X_tr.sub_(x_mean).div_(x_std)
    Y_tr.sub_(y_mean).div_(y_std)

    if val_idx:
        X_val_cpu = (X_all[val_idx] - x_mean) / x_std
        Y_val_cpu = (Y_all[val_idx] - y_mean) / y_std
        # Y for raw-MSE eval (denormalized)
        Y_val_raw_cpu = Y_all[val_idx]

    torch.save({"x_mean": x_mean, "x_std": x_std,
                "y_mean": y_mean, "y_std": y_std,
                "in_dim": X_all.shape[1], "out_dim": Y_all.shape[1],
                "train_ids": [all_ids[i] for i in train_idx],
                "val_ids": [all_ids[i] for i in val_idx]},
               out_dir / "norm_stats.pt")

    # Build mapper (lives on GPU)
    hidden_dims = [int(x) for x in args.hidden.split(",")]
    mapper = DirectMapper(X_all.shape[1], Y_all.shape[1], hidden_dims).to(device)
    n_params = sum(p.numel() for p in mapper.parameters())
    print(f"\n[model] DirectMapper {X_all.shape[1]:,} → {hidden_dims} → "
          f"{Y_all.shape[1]:,}  ({n_params:,} params)")

    opt = torch.optim.Adam(mapper.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # Mini-batch training: ship one batch to GPU at a time
    n_train = len(train_idx)
    batch_size = min(args.batch_size, n_train)
    print(f"\n[train] {args.steps} steps, batch_size={batch_size} on {n_train} pairs")
    print(f"        (data stays on CPU; only batch goes to GPU per step)")

    metrics_lines = ["step  lr_       train_mse_n  val_mse_n  val_mse_raw"]
    t0 = time.time()
    for step in range(args.steps):
        mapper.train()
        # Sample batch indices, move only that batch to GPU
        idx = torch.randperm(n_train)[:batch_size]
        x_batch = X_tr[idx].to(device, non_blocking=True)
        y_batch = Y_tr[idx].to(device, non_blocking=True)
        pred_n = mapper(x_batch)
        loss = F.mse_loss(pred_n, y_batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        del x_batch, y_batch, pred_n

        if step % 200 == 0 or step == args.steps - 1:
            mapper.eval()
            with torch.no_grad():
                if val_idx:
                    # Eval val one shape at a time to keep memory low
                    val_n_errs = []
                    val_raw_errs = []
                    for vi in range(len(val_idx)):
                        xv = X_val_cpu[vi:vi+1].to(device)
                        yv = Y_val_cpu[vi:vi+1].to(device)
                        yv_raw = Y_val_raw_cpu[vi:vi+1].to(device)
                        pv = mapper(xv)
                        val_n_errs.append(F.mse_loss(pv, yv).item())
                        pv_raw = pv * y_std.to(device) + y_mean.to(device)
                        val_raw_errs.append(F.mse_loss(pv_raw, yv_raw).item())
                        del xv, yv, yv_raw, pv, pv_raw
                    val_mse_n = float(np.mean(val_n_errs))
                    val_mse_raw = float(np.mean(val_raw_errs))
                else:
                    val_mse_n = float("nan")
                    val_mse_raw = float("nan")
            line = (f"{step:5d}  {opt.param_groups[0]['lr']:.2e}  "
                    f"{loss.item():.6e}  {val_mse_n:.6e}  {val_mse_raw:.6e}  "
                    f"({time.time()-t0:.1f}s)")
            print("  " + line)
            metrics_lines.append(line)
            torch.cuda.empty_cache()

    # Save model
    torch.save({
        "state_dict": mapper.state_dict(),
        "in_dim": X_all.shape[1],
        "out_dim": Y_all.shape[1],
        "hidden_dims": hidden_dims,
    }, out_dir / "mapper.pt")

    # Save predictions for all shapes (one at a time, denormalized)
    mapper.eval()
    metrics_lines.append("")
    metrics_lines.append("Per-shape final MSE (raw weight space):")
    val_idx_set = set(val_idx)
    with torch.no_grad():
        for idx, sid in enumerate(all_ids):
            x_one = X_all[idx:idx+1].to(device)
            x_one_n = (x_one - x_mean.to(device)) / x_std.to(device)
            pred_n = mapper(x_one_n)
            pred_raw = pred_n * y_std.to(device) + y_mean.to(device)
            np.save(out_dir / "predictions" / f"obj_{sid:02d}_pred.npy",
                    pred_raw[0].cpu().numpy())

            tag = "VAL" if idx in val_idx_set else "tr "
            err = F.mse_loss(pred_raw[0], Y_all[idx].to(device)).item()
            metrics_lines.append(f"  obj_{sid:02d}  [{tag}]  {err:.6e}")
            del x_one, x_one_n, pred_n, pred_raw

    (out_dir / "metrics.txt").write_text("\n".join(metrics_lines) + "\n")
    print(f"\n[done] outputs in {out_dir.resolve()}")
    print(f"  mapper:        {out_dir/'mapper.pt'}")
    print(f"  norm stats:    {out_dir/'norm_stats.pt'}")
    print(f"  predictions:   {out_dir/'predictions'}/  ({len(all_ids)} files)")
    print(f"  metrics:       {out_dir/'metrics.txt'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hypernet-dir", default="data/hypernets")
    p.add_argument("--shape-dir", default="data/shape_sirens_h90")
    p.add_argument("--n-shapes", type=int, default=100)
    p.add_argument("--val-ids", default="95,96,97,98,99",
                   help="comma-separated shape ids to hold out for OOD eval")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=8,
                   help="mini-batch size; smaller = less GPU memory")
    p.add_argument("--hidden", default="2048,512",
                   help="comma-separated mapper hidden widths")
    p.add_argument("--out-dir", default="data/mapper_h90_direct")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()