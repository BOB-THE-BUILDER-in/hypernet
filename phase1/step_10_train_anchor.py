"""
Phase 1 step 10: Train the neutral anchor patch-SIREN.

Trains on a SYNTHETIC planar SDF inside [-1, 1]^3. The plane passes through
the origin with normal (1, 0, 0): SDF(x, y, z) = clamp(x, -0.1, 0.1).

Why a synthetic anchor and not a real patch? Phase 0 Diagnostic 2 used
obj_00's specific patch as the anchor, which biased fine-tuned weights toward
"obj_00-shaped" geometry. For Phase 1 we want a neutral starting point so all
512 cells across all 10 shapes start from the same generic surface
representation. A planar SDF is the simplest non-trivial geometry — the
anchor learns "what a flat surface looks like in this representation," which
generalizes to any patch.

The choice of normal direction is arbitrary; (1,0,0) is convenient. The
fine-tuning step from this anchor will rotate/curve the learned function
into whatever the actual patch geometry requires.

Run from project root:
    cd /workspace/hypernet
    python -m phase1.10_train_anchor
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, ANCHOR_PATH, PHASE1_DIR
from .patch_fit_utils import make_patch_siren


def make_synthetic_planar_data(n_samples: int, seed: int):
    """Sample (points in [-1,1]^3, sdf = clamp(x, -0.1, 0.1))."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n_samples, 3)).astype(np.float32)
    sdf = pts[:, 0].copy()  # SDF for plane x=0 is just x
    sdf = np.clip(sdf, -0.1, 0.1).astype(np.float32)
    return pts, sdf


def main():
    cfg_a = CFG.anchor
    cfg_p = CFG.patch_siren
    device = CFG.device
    PHASE1_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg_a.seed)
    np.random.seed(cfg_a.seed)

    print(f"[anchor] generating {cfg_a.n_samples} synthetic planar samples")
    pts, sdf = make_synthetic_planar_data(cfg_a.n_samples, cfg_a.seed)

    print(f"[anchor] building SIREN_SDF "
          f"(hf={cfg_p.hidden_features}, hl={cfg_p.hidden_layers}, "
          f"omega_0={cfg_p.omega_0})")
    model = make_patch_siren(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[anchor] params: {n_params}")

    pts_t = torch.from_numpy(pts).to(device)
    sdf_t = torch.from_numpy(sdf).to(device).unsqueeze(-1)
    n = pts_t.shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=cfg_a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg_a.steps)

    print(f"[anchor] training {cfg_a.steps} steps on plane x=0")
    t0 = time.time()
    for step in range(cfg_a.steps):
        idx = torch.randint(0, n, (min(cfg_a.batch_size, n),), device=device)
        x = pts_t[idx]
        if step % 3 == 0:
            x = x + torch.randn_like(x) * 0.005
        elif step % 3 == 1:
            x = x + torch.randn_like(x) * 0.02
        y = sdf_t[idx]
        pred = torch.clamp(model(x), -cfg_a.sdf_clamp, cfg_a.sdf_clamp)
        loss = F.l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(f"  step {step+1:>5d}  loss={loss.item():.6f}")
    dt = time.time() - t0

    with torch.no_grad():
        pred = torch.clamp(model(pts_t), -cfg_a.sdf_clamp, cfg_a.sdf_clamp)
        target = torch.clamp(sdf_t, -cfg_a.sdf_clamp, cfg_a.sdf_clamp)
        mse = float(((pred - target) ** 2).mean().item())
    print(f"[anchor] done in {dt:.1f}s  final mse={mse:.2e}")

    torch.save({
        "state_dict": model.state_dict(),
        "config": dict(
            hidden_features=cfg_p.hidden_features,
            hidden_layers=cfg_p.hidden_layers,
            omega_0=cfg_p.omega_0,
        ),
        "anchor_mse": mse,
        "anchor_kind": "synthetic_plane_x0",
    }, ANCHOR_PATH)
    print(f"[anchor] saved -> {ANCHOR_PATH}")


if __name__ == "__main__":
    main()
