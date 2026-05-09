"""
Step 10: train an anchor SIREN at h=90 on a synthetic planar SDF.

This anchor serves as the warm-start for all per-shape SIRENs. Because every
per-shape SIREN starts from the same point in weight space and only moves a
short distance during fine-tuning, neurons stay in roughly the same order
across shapes (no permutation drift) — this makes weight-space distances
meaningful for downstream weight-space generation.

Run from project root:
    cd /workspace/hypernet
    python -m phase1_pershape.step_10_train_anchor
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, ANCHOR_PATH, PERSHAPE_DIR
from .siren_sdf import make_shape_siren


def main():
    cfg = CFG
    device = cfg.device
    PERSHAPE_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.fit.seed)
    np.random.seed(cfg.fit.seed)

    # synthetic planar SDF: distance to plane x=0 inside [-1, 1]^3
    n = cfg.anchor.n_synthetic_samples
    print(f"[anchor] generating {n} synthetic planar samples")
    pts = torch.rand(n, 3, device=device) * 2 - 1
    sdf = pts[:, 0]                                          # signed distance to x=0

    # build SIREN at h=90
    print(f"[anchor] building SIREN_SDF "
          f"(hf={cfg.siren.hidden_features}, hl={cfg.siren.hidden_layers}, "
          f"omega_0={cfg.siren.omega_0})")
    model = make_shape_siren(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[anchor] params: {n_params}")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.anchor.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.anchor.steps)

    print(f"[anchor] training {cfg.anchor.steps} steps on plane x=0")
    t0 = time.time()
    for step in range(cfg.anchor.steps):
        idx = torch.randint(0, n, (cfg.fit.batch_size_pts,), device=device)
        x = pts[idx]
        y = sdf[idx].unsqueeze(-1)
        y_clamped = torch.clamp(y, -cfg.fit.sdf_clamp, cfg.fit.sdf_clamp)
        pred = torch.clamp(model(x), -cfg.fit.sdf_clamp, cfg.fit.sdf_clamp)
        loss = F.l1_loss(pred, y_clamped)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % cfg.anchor.log_every == 0:
            print(f"  step {step+1:>5d}  loss={loss.item():.6f}")

    # final MSE for reporting (in clamp space, full pass)
    with torch.no_grad():
        pred = torch.clamp(model(pts), -cfg.fit.sdf_clamp, cfg.fit.sdf_clamp)
        y_clamped = torch.clamp(sdf.unsqueeze(-1), -cfg.fit.sdf_clamp, cfg.fit.sdf_clamp)
        final_mse = float(((pred - y_clamped) ** 2).mean().item())

    dt = time.time() - t0
    print(f"[anchor] done in {dt:.1f}s  final mse={final_mse:.2e}")

    torch.save(dict(
        state_dict=model.state_dict(),
        anchor_mse=final_mse,
        config=dict(
            in_features=cfg.siren.in_features,
            hidden_features=cfg.siren.hidden_features,
            hidden_layers=cfg.siren.hidden_layers,
            omega_0=cfg.siren.omega_0,
        ),
    ), ANCHOR_PATH)
    print(f"[anchor] saved -> {ANCHOR_PATH}")


if __name__ == "__main__":
    main()
