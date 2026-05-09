"""Fit one ReLU+PE MLP per shape, batched B at a time, warm-started from anchor.

Mirrors phase1_pershape.step_20_fit_all_shapes but uses ReLU+PE.

Run:
    cd /workspace/hypernet
    python -m phase1_relu_pershape.step_20_fit_all_shapes
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .configs import (
    CFG, SDF_SAMPLES_DIR, DECODERS_DIR, ANCHOR_PATH,
)
from .relu_sdf import (
    BatchedReLU_SDF, make_relu_sdf, flatten_state_dict,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def list_available_obj_ids(max_id: int = 1000) -> list[int]:
    found = []
    for o in range(max_id):
        if (SDF_SAMPLES_DIR / f"obj_{o:04d}.npz").exists():
            found.append(o)
    return found


def load_shape_samples(obj_id: int):
    npz = np.load(SDF_SAMPLES_DIR / f"obj_{obj_id:04d}.npz")
    return torch.from_numpy(npz["points"]).float(), torch.from_numpy(npz["sdf"]).float()


# ---------------------------------------------------------------------------
# Batched fitting of one group of B shapes
# ---------------------------------------------------------------------------

def fit_batch(obj_ids: list[int], anchor_sd, device: str, cfg) -> list[dict]:
    """Train B independent ReLU+PE MLPs simultaneously on B shapes.

    Returns one entry per shape: {'obj_id', 'state_dict', 'final_loss'}.
    """
    B = len(obj_ids)

    # ---- load all B SDF datasets, stacked
    pts_list, sdf_list = [], []
    for o in obj_ids:
        p, s = load_shape_samples(o)
        pts_list.append(p)
        sdf_list.append(s)
    # Pad/truncate to common N (npz files all have ~200K, but be safe)
    n_min = min(p.shape[0] for p in pts_list)
    pts = torch.stack([p[:n_min] for p in pts_list], dim=0).to(device)   # (B, N, 3)
    sdf = torch.stack([s[:n_min] for s in sdf_list], dim=0).to(device)   # (B, N)

    # ---- build batched model, warm-start from anchor
    model = BatchedReLU_SDF(batch=B).to(device)
    model.load_anchor_state(anchor_sd)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.n_epochs, eta_min=0.0
    )

    n_total = pts.shape[1]
    bs = cfg.train.batch_size_pts
    sdf_clamp = cfg.train.sdf_clamp
    noise_scales = cfg.train.noise_scales

    losses_per_shape = [0.0] * B
    t0 = time.time()

    for epoch in range(cfg.train.n_epochs):
        # same point indices across the batch keeps things simple; each shape
        # uses its own SDF values for those indices
        perm = torch.randperm(n_total, device=device)
        epoch_losses = [0.0] * B
        n_batches = 0

        for i in range(0, n_total, bs):
            idx = perm[i:i+bs]
            x = pts[:, idx, :]                           # (B, bs, 3)
            gt = sdf[:, idx].clamp(-sdf_clamp, sdf_clamp)  # (B, bs)

            # multi-scale near-surface noise (matches phase1_pershape)
            noise_sigma = noise_scales[torch.randint(0, len(noise_scales), (1,)).item()]
            x_noisy = x + torch.randn_like(x) * noise_sigma

            pred = model(x_noisy).clamp(-sdf_clamp, sdf_clamp)  # (B, bs)
            # per-shape L1, then mean across batch (same gradient magnitude per shape)
            per_shape_loss = (pred - gt).abs().mean(dim=1)       # (B,)
            loss = per_shape_loss.mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

            for k in range(B):
                epoch_losses[k] += per_shape_loss[k].item()
            n_batches += 1
        sched.step()

        for k in range(B):
            losses_per_shape[k] = epoch_losses[k] / n_batches

        if epoch % cfg.train.log_every_epochs == 0 or epoch == cfg.train.n_epochs - 1:
            avg = sum(losses_per_shape) / B
            print(f"  epoch {epoch:3d}/{cfg.train.n_epochs}  "
                  f"avg_loss={avg:.5f}  "
                  f"per_shape={[f'{l:.5f}' for l in losses_per_shape]}")

    elapsed = time.time() - t0
    avg = sum(losses_per_shape) / B
    print(f"  group done in {elapsed:.1f}s  avg_loss={avg:.5f}")

    out = []
    for k, obj_id in enumerate(obj_ids):
        out.append({
            "obj_id": obj_id,
            "state_dict": model.state_dict_for_idx(k),
            "final_loss": float(losses_per_shape[k]),
        })
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = CFG
    device = cfg.device
    DECODERS_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.train.seed)

    if not ANCHOR_PATH.exists():
        raise SystemExit(
            f"missing anchor at {ANCHOR_PATH}. "
            f"Run: python -m phase1_relu_pershape.step_10_train_anchor"
        )
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_sd = anchor_blob["state_dict"]
    print(f"[fit] loaded anchor with {anchor_blob['n_params']:,} params")

    obj_ids = list_available_obj_ids()
    if cfg.train.n_objects > 0:
        obj_ids = obj_ids[:cfg.train.n_objects]
    print(f"[fit] will fit {len(obj_ids)} shapes  (B={cfg.train.batch_shapes})")

    # detect how many we already have, to support resuming
    done = set()
    for o in obj_ids:
        if (DECODERS_DIR / f"obj_{o:04d}_relu.pt").exists():
            done.add(o)
    todo = [o for o in obj_ids if o not in done]
    print(f"[fit] {len(done)} already done, {len(todo)} to fit")

    t_total = time.time()
    B = cfg.train.batch_shapes
    for i in range(0, len(todo), B):
        group = todo[i:i+B]
        print(f"\n[fit] group {i//B + 1}/{(len(todo)+B-1)//B}  "
              f"obj_ids={group}")
        results = fit_batch(group, anchor_sd, device, cfg)
        for r in results:
            out_path = DECODERS_DIR / f"obj_{r['obj_id']:04d}_relu.pt"
            torch.save({
                "state_dict": r["state_dict"],
                "weights": flatten_state_dict(r["state_dict"]),
                "obj_id": r["obj_id"],
                "final_loss": r["final_loss"],
            }, out_path)
            print(f"  saved {out_path}  loss={r['final_loss']:.5f}")

    elapsed = time.time() - t_total
    print(f"\n[fit] all done in {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
