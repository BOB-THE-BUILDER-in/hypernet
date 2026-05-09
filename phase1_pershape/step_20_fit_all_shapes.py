"""
Step 20: fit per-shape SIRENs across the dataset.

For each shape (obj_NNNN.npz from dataset):
  1. Load 200K SDF samples
  2. Per-shape normalize so surface fits target_half_extent
  3. Fit a SIREN (h=90, hl=3, omega_0=30) warm-started from the anchor
  4. Save flat weights + transform to obj_NNNN_shape.pt

Uses BATCHED fitting via phase1.batched_siren.BatchedSirenSDF — fits B=4 shapes
simultaneously to amortize GPU launch overhead. The existing batched code is
parameterized by hidden_features so it works at h=90 unchanged.

Run from project root:
    cd /workspace/hypernet
    python -m phase1_pershape.step_20_fit_all_shapes
    python -m phase1_pershape.step_20_fit_all_shapes --start 0 --end 10
    python -m phase1_pershape.step_20_fit_all_shapes --skip_existing
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .configs import CFG, ANCHOR_PATH, SHAPES_DIR, SDF_SAMPLES_DIR
from .siren_sdf import make_shape_siren, flatten_state_dict

# Reuse batched SIREN fitter from phase1 (works for any hidden_features)
sys.path.insert(0, "/workspace/hypernet")
from phase1.batched_siren import fit_patches_batched  # noqa: E402


# --------------------------------------------------------------- io & normalize

def load_obj_samples(obj_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Load points (N, 3) and sdf (N,) from /workspace/hypernet/data/sdf_samples/."""
    path = SDF_SAMPLES_DIR / f"obj_{obj_id:04d}.npz"
    data = np.load(path)
    return data["points"].astype(np.float32), data["sdf"].astype(np.float32)


def normalize_to_unit(points: np.ndarray, sdf: np.ndarray,
                      target_half_extent: float = 0.95
                      ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Center and rescale so the surface roughly fits [-target, target]^3.

    Returns (points_normalized, sdf_normalized, transform_metadata).
    To recover original coords: x_orig = x_norm / scale + center
    """
    surface_mask = np.abs(sdf) < 0.02
    if surface_mask.sum() == 0:
        center = points.mean(axis=0)
        scale = 1.0
    else:
        surface_pts = points[surface_mask]
        center = surface_pts.mean(axis=0)
        max_extent = np.abs(surface_pts - center).max() + 1e-6
        scale = target_half_extent / max_extent
    points_n = (points - center) * scale
    sdf_n = sdf * scale
    return points_n.astype(np.float32), sdf_n.astype(np.float32), dict(
        center=center.tolist(), scale=float(scale))


# --------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None,
                        help="exclusive; default = CFG.fit.n_objects")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--batch_size_shapes", type=int, default=None,
                        help="override CFG.fit.batch_size_shapes (default 4)")
    args = parser.parse_args()

    cfg = CFG
    device = cfg.device
    SHAPES_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.fit.seed)
    np.random.seed(cfg.fit.seed)

    if not ANCHOR_PATH.exists():
        raise SystemExit(f"Anchor missing at {ANCHOR_PATH}. "
                         f"Run phase1_pershape.step_10_train_anchor first.")

    blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = blob["state_dict"]
    print(f"[fit] anchor loaded, mse={blob['anchor_mse']:.2e}")

    # template SIREN to know flat dim and structure
    template = make_shape_siren(device)
    template.load_state_dict(anchor_state)
    anchor_flat = flatten_state_dict(template.state_dict())
    n_params = anchor_flat.numel()
    print(f"[fit] per-shape SIREN params: {n_params}")

    end = args.end if args.end is not None else cfg.fit.n_objects
    n_total = end - args.start
    B = args.batch_size_shapes if args.batch_size_shapes is not None \
        else cfg.fit.batch_size_shapes
    print(f"[fit] processing obj_{args.start:04d}..obj_{end-1:04d}  "
          f"batched B={B} shapes/group")

    # precompute steps per shape
    epochs = cfg.fit.epochs
    bsp = cfg.fit.batch_size_pts

    t_total = time.time()
    n_processed = 0
    n_skipped = 0
    n_missing = 0

    # iterate in groups of B
    o = args.start
    while o < end:
        # collect a group of up to B shapes that exist on disk and aren't skipped
        group_ids = []
        group_pts = []
        group_sdfs = []
        group_transforms = []
        while len(group_ids) < B and o < end:
            out_path = SHAPES_DIR / f"obj_{o:04d}_shape.pt"
            if args.skip_existing and out_path.exists():
                n_skipped += 1
                o += 1
                continue
            sdf_path = SDF_SAMPLES_DIR / f"obj_{o:04d}.npz"
            if not sdf_path.exists():
                n_missing += 1
                o += 1
                continue
            # load and normalize
            pts, sdf = load_obj_samples(o)
            pts_n, sdf_n, transform = normalize_to_unit(
                pts, sdf, cfg.fit.target_half_extent)
            group_ids.append(o)
            group_pts.append(pts_n)
            group_sdfs.append(sdf_n)
            group_transforms.append(transform)
            o += 1

        if not group_ids:
            continue

        # epochs * batches_per_epoch -> total gradient steps
        n_pts = group_pts[0].shape[0]
        steps_per_epoch = max(1, n_pts // bsp)
        total_steps = epochs * steps_per_epoch

        t0 = time.time()
        flat_weights, mses = fit_patches_batched(
            pts_per_patch=group_pts,
            sdf_per_patch=group_sdfs,
            anchor_state=anchor_state,
            device=device,
            steps=total_steps,
            lr=cfg.fit.finetune_lr,
            batch_size_pts=bsp,
            sdf_clamp=cfg.fit.sdf_clamp,
            omega_0=cfg.siren.omega_0,
            hidden_features=cfg.siren.hidden_features,
            hidden_layers=cfg.siren.hidden_layers,
        )
        dt = time.time() - t0

        # save each shape
        for i, oid in enumerate(group_ids):
            out_path = SHAPES_DIR / f"obj_{oid:04d}_shape.pt"
            torch.save(dict(
                weights=flat_weights[i],          # (n_params,) flat tensor
                fit_mse=mses[i],
                transform=group_transforms[i],
                obj_id=oid,
                config=dict(
                    in_features=cfg.siren.in_features,
                    hidden_features=cfg.siren.hidden_features,
                    hidden_layers=cfg.siren.hidden_layers,
                    omega_0=cfg.siren.omega_0,
                    epochs=epochs,
                    batch_size_pts=bsp,
                    finetune_lr=cfg.fit.finetune_lr,
                    sdf_clamp=cfg.fit.sdf_clamp,
                ),
            ), out_path)
            n_processed += 1

        # log
        avg_mse = float(np.mean(mses))
        max_mse = float(np.max(mses))
        per_shape_dt = dt / len(group_ids)
        elapsed = time.time() - t_total
        n_done = n_processed
        n_left = n_total - n_done - n_skipped - n_missing
        rate = n_done / max(elapsed, 1e-3)
        eta = n_left / max(rate, 1e-3)
        print(f"[fit] {n_done}/{n_total}  "
              f"obj_{group_ids[0]:04d}..obj_{group_ids[-1]:04d} "
              f"({len(group_ids)} shapes in {dt:.1f}s = {per_shape_dt:.1f}s/shape) "
              f"  mse_avg={avg_mse:.2e} max={max_mse:.2e}  eta {eta:.0f}s")

    total_dt = time.time() - t_total
    print(f"\n[fit] done in {total_dt:.0f}s ({total_dt/60:.1f} min). "
          f"processed={n_processed} skipped={n_skipped} missing={n_missing}")


if __name__ == "__main__":
    main()
