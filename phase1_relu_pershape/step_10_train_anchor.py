"""Train the anchor ReLU+PE decoder on a REAL shape (HyperDiffusion-style).

HyperDiffusion's recipe:
  "we use an arbitrary optimized MLP to initialize the rest of the MLP
   optimization. ... with a consistent initialization the MLP weights stay
   relatively close to each other."

Translation: pick one shape from the dataset, fully overfit an MLP to it,
then warm-start every other shape's MLP from those weights.

Why a real shape, not a synthetic plane: the synthetic plane y=0 is too
trivial — the network can fit it with the first PE band alone, and ReLU+PE
specialization gets stuck in that "axis-aligned constant" regime when warm-
started from a plane anchor. A real shape's overfitted weights distribute
non-trivial work across all layers and frequencies, giving subsequent shapes
a meaningful starting point to specialize from.

We use obj_0000 by default. Any single shape works; the choice is arbitrary.

Run:
    cd /workspace/hypernet
    python -m phase1_relu_pershape.step_10_train_anchor
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, RESULTS_DIR, ANCHOR_PATH, SDF_SAMPLES_DIR
from .relu_sdf import make_relu_sdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor_obj", type=int, default=0,
                        help="which obj_NNNN.npz to overfit as the anchor")
    parser.add_argument("--n_epochs", type=int, default=500,
                        help="500 = strong overfitting, what we want for an anchor")
    args = parser.parse_args()

    cfg = CFG
    device = cfg.device
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # --- load the anchor shape's SDF samples ---
    npz_path = SDF_SAMPLES_DIR / f"obj_{args.anchor_obj:04d}.npz"
    if not npz_path.exists():
        raise SystemExit(f"missing anchor data: {npz_path}")
    data = np.load(npz_path)
    points = torch.from_numpy(data["points"]).float().to(device)
    sdf = torch.from_numpy(data["sdf"]).float().to(device)
    n_total = points.shape[0]
    print(f"[anchor] using obj_{args.anchor_obj:04d}: {n_total:,} samples")

    # --- model ---
    model = make_relu_sdf(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[anchor] ReLU+PE params: {n_params:,}")

    # --- optim: same recipe as the per-shape fitting, just longer ---
    opt = torch.optim.Adam(model.parameters(), lr=cfg.anchor.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.n_epochs, eta_min=0.0
    )

    bs = cfg.anchor.batch_size_pts
    sdf_clamp = cfg.anchor.sdf_clamp

    t0 = time.time()
    for epoch in range(args.n_epochs):
        perm = torch.randperm(n_total, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n_total, bs):
            idx = perm[i:i+bs]
            x = points[idx]
            gt = sdf[idx].clamp(-sdf_clamp, sdf_clamp)

            pred = model(x).clamp(-sdf_clamp, sdf_clamp)
            loss = F.l1_loss(pred, gt)

            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            n_batches += 1
        sched.step()

        if epoch % 50 == 0 or epoch == args.n_epochs - 1:
            print(f"[anchor] epoch {epoch:4d}/{args.n_epochs}  "
                  f"loss={epoch_loss/n_batches:.5f}")

    elapsed = time.time() - t0
    torch.save({
        "state_dict": model.state_dict(),
        "n_params": n_params,
        "n_epochs": args.n_epochs,
        "anchor_obj": args.anchor_obj,
        "anchor_kind": "real_shape",
    }, ANCHOR_PATH)
    print(f"[anchor] done in {elapsed:.1f}s — saved to {ANCHOR_PATH}")
    print(f"[anchor] kind: real_shape (obj_{args.anchor_obj:04d})")


if __name__ == "__main__":
    main()