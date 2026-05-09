#!/usr/bin/env python3
"""
Retrain all 100 shape-SIRENs at h=90 (25K params) on the existing watertight
meshes, warm-started from a fresh h=90 anchor.

Pipeline:
  1. Train h=90 anchor SIREN on a unit sphere (~200K steps quick)
  2. For each of 100 watertight meshes:
     - Warm-start from anchor
     - Sample SDF (cached per shape)
     - Train 1000 steps with locked settings (clamp, cosine LR, multi-scale noise)
     - Save state_dict to data/shape_sirens_h90/obj_NN.pt

Run on Vast.ai (CUDA expected).

Inputs assumed at:
  data/watertight/obj_NN.obj   (100 meshes; should already be on Vast or pulled
                                from tier_data.tar.gz)

Outputs:
  data/checkpoints/anchor_shape_siren_h90.pt
  data/shape_sirens_h90/obj_NN.pt    (1..100)
  data/sdf_cache_h90/obj_NN.npz      (sdf samples, cached so reruns are fast)
  data/shape_sirens_h90/_summary.txt (final losses, training time per shape)

Locked settings (matching memory edit Apr 30):
  hidden_layers=3, hidden=90, omega_0=30, sdf_clamp=0.1
  lr 1e-4 cosine -> 0, mini-batch 16384, multi-scale noise 0.005/0.02/0.1
  pysdf for fast SDF, SIREN-init final linear

Usage:
  python retrain_shape_sirens_h90.py
  python retrain_shape_sirens_h90.py --shape-glob 'data/watertight/obj_*.obj'
  python retrain_shape_sirens_h90.py --skip-anchor  # if anchor already trained
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Config (locked Apr 30)
# ─────────────────────────────────────────────────────────────────────────────

HIDDEN = 90
HIDDEN_LAYERS = 3
W0 = 30.0
SDF_CLAMP = 0.1
BATCH_SIZE = 16384

ANCHOR_STEPS = 2000
ANCHOR_LR = 1e-4

SHAPE_STEPS = 8000          # match Mac sweep budget; 1000 was too short for h=90
SHAPE_LR = 1e-4

N_SURFACE = 50000
N_SPACE = 25000


# ─────────────────────────────────────────────────────────────────────────────
# SIREN
# ─────────────────────────────────────────────────────────────────────────────

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                bound = math.sqrt(6 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN_SDF(nn.Module):
    def __init__(self, hidden_features=HIDDEN, hidden_layers=HIDDEN_LAYERS, omega_0=W0):
        super().__init__()
        layers = [SirenLayer(3, hidden_features, omega_0, is_first=True)]
        for _ in range(hidden_layers):
            layers.append(SirenLayer(hidden_features, hidden_features, omega_0))
        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(hidden_features, 1)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden_features) / omega_0
            self.final.weight.uniform_(-bound, bound)

    def forward(self, coords):
        return self.final(self.net(coords))


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ─────────────────────────────────────────────────────────────────────────────
# Anchor: train on unit sphere
# ─────────────────────────────────────────────────────────────────────────────

def train_anchor(out_path, device):
    print(f"[anchor] training h=90 anchor on unit sphere ({ANCHOR_STEPS} steps)")
    model = SIREN_SDF().to(device)
    print(f"[anchor] params: {count_params(model):,}")

    opt = torch.optim.Adam(model.parameters(), lr=ANCHOR_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ANCHOR_STEPS)

    t0 = time.time()
    for step in range(ANCHOR_STEPS):
        pts = torch.empty(BATCH_SIZE, 3, device=device).uniform_(-1.0, 1.0)
        target = (pts.norm(dim=-1, keepdim=True) - 0.6).clamp(-SDF_CLAMP, SDF_CLAMP)
        pred = model(pts)
        loss = F.l1_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == ANCHOR_STEPS - 1:
            print(f"  step {step:5d}  loss {loss.item():.6f}  ({time.time()-t0:.1f}s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "hidden": HIDDEN, "hidden_layers": HIDDEN_LAYERS, "w0": W0},
               out_path)
    print(f"[anchor] saved to {out_path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# SDF sampling per shape
# ─────────────────────────────────────────────────────────────────────────────

def sample_sdf(mesh_path, cache_path):
    if cache_path.exists():
        d = np.load(cache_path)
        return d["points"], d["sdf"]

    import trimesh
    from pysdf import SDF

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)

    # Normalize to [-1, 1] cube
    v = mesh.vertices.copy()
    center = (v.max(0) + v.min(0)) / 2
    v = v - center
    scale = np.abs(v).max()
    v = v / (scale * 1.1)
    mesh = trimesh.Trimesh(vertices=v, faces=mesh.faces, process=False)

    surf, _ = trimesh.sample.sample_surface(mesh, N_SURFACE)
    surf = surf.astype(np.float32)
    n_small = surf + np.random.randn(*surf.shape).astype(np.float32) * 0.005
    n_med   = surf + np.random.randn(*surf.shape).astype(np.float32) * 0.02
    n_large = surf + np.random.randn(*surf.shape).astype(np.float32) * 0.1
    uni = np.random.uniform(-1, 1, (N_SPACE, 3)).astype(np.float32)
    pts = np.concatenate([surf, n_small, n_med, n_large, uni], axis=0)

    sdf_fn = SDF(mesh.vertices, mesh.faces)
    # pysdf: positive inside; standard SDF: positive outside
    sdf = -sdf_fn(pts).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, points=pts, sdf=sdf)
    return pts, sdf


# ─────────────────────────────────────────────────────────────────────────────
# Per-shape fine-tune
# ─────────────────────────────────────────────────────────────────────────────

def train_one_shape(mesh_path, anchor_state, sdf_cache_path, out_path, device, verbose=False):
    points, sdf = sample_sdf(mesh_path, sdf_cache_path)

    model = SIREN_SDF().to(device)
    model.load_state_dict(anchor_state)  # warm-start

    opt = torch.optim.Adam(model.parameters(), lr=SHAPE_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SHAPE_STEPS)

    pts = torch.from_numpy(points).to(device)
    sdf_t = torch.from_numpy(sdf).unsqueeze(-1).to(device)
    sdf_clamped = torch.clamp(sdf_t, -SDF_CLAMP, SDF_CLAMP)
    n = len(pts)

    losses = []
    t0 = time.time()
    for step in range(SHAPE_STEPS):
        idx = torch.randint(0, n, (BATCH_SIZE,), device=device)
        pred = model(pts[idx])
        # Don't clamp prediction — kills gradients when pred is outside ±clamp.
        # Only the target is clamped (already done above).
        loss = F.l1_loss(pred, sdf_clamped[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if verbose and (step % 500 == 0 or step == SHAPE_STEPS - 1):
            print(f"    step {step:4d}  loss {loss.item():.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    return float(np.mean(losses[-50:])), time.time() - t0


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-dir", default="data/watertight")
    parser.add_argument("--shape-glob", default="obj_*.obj")
    parser.add_argument("--out-dir", default="data/shape_sirens_h90")
    parser.add_argument("--anchor-path", default="data/checkpoints/anchor_shape_siren_h90.pt")
    parser.add_argument("--sdf-cache-dir", default="data/sdf_cache_h90")
    parser.add_argument("--skip-anchor", action="store_true",
                        help="reuse existing anchor at --anchor-path")
    parser.add_argument("--limit", type=int, default=None,
                        help="only train this many shapes (for testing)")
    parser.add_argument("--verbose-first", action="store_true",
                        help="print per-step loss for the first shape")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    mesh_dir = Path(args.mesh_dir)
    out_dir = Path(args.out_dir)
    sdf_dir = Path(args.sdf_cache_dir)
    anchor_path = Path(args.anchor_path)

    # 1. Anchor
    if args.skip_anchor and anchor_path.exists():
        print(f"[anchor] reusing existing: {anchor_path}")
        ckpt = torch.load(anchor_path, map_location=device)
        anchor_state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    else:
        anchor_model = train_anchor(anchor_path, device)
        anchor_state = anchor_model.state_dict()

    # 2. Per-shape training
    mesh_paths = sorted(mesh_dir.glob(args.shape_glob))
    if args.limit:
        mesh_paths = mesh_paths[:args.limit]
    if not mesh_paths:
        print(f"ERROR: no meshes found in {mesh_dir} matching {args.shape_glob}")
        return
    print(f"\n[shapes] {len(mesh_paths)} meshes to fit")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    summary.append(f"h=90 shape SIREN retrain — {len(mesh_paths)} shapes")
    summary.append(f"hidden={HIDDEN}, layers={HIDDEN_LAYERS}, w0={W0}, "
                   f"clamp={SDF_CLAMP}, steps={SHAPE_STEPS}, lr={SHAPE_LR}")
    summary.append(f"params per SIREN: {count_params(SIREN_SDF()):,}")
    summary.append("")
    summary.append(f"{'shape':>15} {'final_loss':>12} {'time_s':>8}")
    summary.append("-" * 40)

    t_total = time.time()
    for i, mesh_path in enumerate(mesh_paths):
        name = mesh_path.stem
        out_pt = out_dir / f"{name}.pt"
        sdf_cache = sdf_dir / f"{name}.npz"

        if out_pt.exists():
            print(f"[{i+1}/{len(mesh_paths)}] {name}: already trained, skipping")
            continue

        verbose = args.verbose_first and i == 0
        print(f"[{i+1}/{len(mesh_paths)}] {name}: training")
        try:
            final_loss, dt = train_one_shape(
                mesh_path, anchor_state, sdf_cache, out_pt, device, verbose=verbose
            )
            print(f"          final loss {final_loss:.6f}, {dt:.1f}s")
            summary.append(f"{name:>15} {final_loss:>12.6f} {dt:>8.1f}")
        except Exception as e:
            print(f"          FAILED: {e}")
            summary.append(f"{name:>15}  FAILED: {e}")

    summary.append("")
    summary.append(f"total time: {(time.time()-t_total)/60:.1f} min")
    summary_text = "\n".join(summary)
    print("\n" + summary_text)
    (out_dir / "_summary.txt").write_text(summary_text + "\n")
    print(f"\nAll outputs in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()