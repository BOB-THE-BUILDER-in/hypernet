"""
Phase 1 step 20 (BATCHED): Fit all patch-SIRENs across all shapes.

Identical output format to the sequential version, but uses the batched
fitting kernel (fit_patches_batched) to fit B=32 patches simultaneously.

Per-shape pipeline (unchanged logic):
  1. Load SDF samples (works with both old data/sdf_samples/ and new
     /workspace/dataset/sdf_samples/).
  2. Per-shape normalize so surface fills [-1, 1]^3.
  3. For each cell, decide active/empty via is_active_patch.
  4. Group active cells into batches, fit B at a time.
  5. Empty cells get the anchor flat as placeholder.
  6. Save the (512, 3329) tensor + metadata to disk.

Output per shape: phase1_results/patch_grids/obj_NNNN_grid.pt with the same
keys the existing reconstruction code expects:
    weights, is_empty, fit_mse, point_counts, near_counts, transform,
    anchor_mse, config

Run from project root:
    cd /workspace/hypernet
    python -m phase1.step_20_fit_all_patches
    python -m phase1.step_20_fit_all_patches --batch_size 32 --start 0 --end 100
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .configs import CFG, ANCHOR_PATH, GRIDS_DIR
from .patch_fit_utils import (
    all_cells, extract_patch, load_obj_samples,
    make_patch_siren, normalize_to_unit, flatten_state_dict, is_active_patch,
)
from .batched_siren import fit_patches_batched


def fit_one_shape_batched(obj_id: int, anchor_state: dict,
                          anchor_flat: torch.Tensor, device: str,
                          batch_size: int) -> dict:
    """Fit all active patches for one shape, B at a time."""
    cfg = CFG.fit
    cfg_p = CFG.patch_siren
    print(f"\n[fit] obj_{obj_id:04d}")

    points, sdf = load_obj_samples(obj_id)
    pts_n, sdf_n, transform = normalize_to_unit(
        points, sdf, target_half_extent=cfg.target_half_extent)
    print(f"[fit]   normalized: surface centered at {transform['center']}, "
          f"scale={transform['scale']:.3f}")

    cells = all_cells()
    n_cells = len(cells)
    n_params = anchor_flat.numel()

    weights = torch.zeros(n_cells, n_params, dtype=torch.float32)
    is_empty = torch.zeros(n_cells, dtype=torch.bool)
    fit_mses = torch.full((n_cells,), float("nan"))
    point_counts = torch.zeros(n_cells, dtype=torch.int32)
    near_counts = torch.zeros(n_cells, dtype=torch.int32)

    # ---- pass 1: identify active cells, extract their patches ----
    t0 = time.time()
    active_indices: list[int] = []
    active_pts: list[np.ndarray] = []
    active_sdfs: list[np.ndarray] = []

    for idx, ijk in enumerate(cells):
        pts_l, sdf_l = extract_patch(pts_n, sdf_n, *ijk,
                                     pad_world=cfg.pad_world)
        point_counts[idx] = len(pts_l)
        n_near = int((np.abs(sdf_l) < cfg.near_surface_thresh).sum()) \
                  if len(sdf_l) > 0 else 0
        near_counts[idx] = n_near
        active = is_active_patch(
            sdf_l,
            near_thresh=cfg.near_surface_thresh,
            min_near=cfg.min_near_surface_points,
            min_total=cfg.min_total_points,
        )
        if active:
            active_indices.append(idx)
            active_pts.append(pts_l)
            active_sdfs.append(sdf_l)
        else:
            weights[idx] = anchor_flat
            is_empty[idx] = True

    n_active = len(active_indices)
    n_empty = int(is_empty.sum().item())
    extract_dt = time.time() - t0
    print(f"[fit]   extracted {n_active} active, {n_empty} empty in {extract_dt:.1f}s")

    if n_active == 0:
        print(f"[fit]   WARNING: no active cells for obj_{obj_id:04d}, "
              f"all 512 will be anchor placeholders")
        return dict(
            weights=weights, is_empty=is_empty,
            fit_mse=fit_mses, point_counts=point_counts,
            near_counts=near_counts, transform=transform,
        )

    # ---- pass 2: batched fitting ----
    print(f"[fit]   batched fitting {n_active} active patches "
          f"(B={batch_size}, steps={cfg.finetune_steps})")

    t0 = time.time()
    n_fit = 0
    for b_start in range(0, n_active, batch_size):
        b_end = min(b_start + batch_size, n_active)
        batch_pts = active_pts[b_start:b_end]
        batch_sdfs = active_sdfs[b_start:b_end]
        batch_idx = active_indices[b_start:b_end]

        flat_weights, mses = fit_patches_batched(
            pts_per_patch=batch_pts,
            sdf_per_patch=batch_sdfs,
            anchor_state=anchor_state,
            device=device,
            steps=cfg.finetune_steps,
            lr=cfg.finetune_lr,
            batch_size_pts=cfg.batch_size,
            sdf_clamp=cfg.sdf_clamp,
            omega_0=cfg_p.omega_0,
            hidden_features=cfg_p.hidden_features,
            hidden_layers=cfg_p.hidden_layers,
        )

        for j, cell_idx in enumerate(batch_idx):
            weights[cell_idx] = flat_weights[j]
            fit_mses[cell_idx] = mses[j]

        n_fit += len(batch_idx)
        elapsed = time.time() - t0
        rate = n_fit / elapsed
        eta = (n_active - n_fit) / rate if rate > 0 else 0
        print(f"[fit]   batch {b_start // batch_size + 1}: "
              f"{n_fit}/{n_active} fit, "
              f"{rate * batch_size:.1f} patches/s effective, eta {eta:.0f}s")

    fit_dt = time.time() - t0
    total_dt = extract_dt + fit_dt
    print(f"[fit]   {n_active} active fit, {n_empty} empty placeholder, "
          f"total {total_dt:.1f}s ({n_active / max(fit_dt, 1e-3):.2f} fits/s)")
    active_mses = fit_mses[~torch.isnan(fit_mses)]
    print(f"[fit]   active fit MSE — median {active_mses.median():.2e}, "
          f"mean {active_mses.mean():.2e}, max {active_mses.max():.2e}")

    return dict(
        weights=weights,
        is_empty=is_empty,
        fit_mse=fit_mses,
        point_counts=point_counts,
        near_counts=near_counts,
        transform=transform,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Patches per batched-fit call (32 is a good default; "
                             "drop to 16 if VRAM is tight)")
    parser.add_argument("--start", type=int, default=0,
                        help="First obj_id to process (inclusive)")
    parser.add_argument("--end", type=int, default=None,
                        help="Last obj_id to process (exclusive); "
                             "default: CFG.fit.n_objects")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip shapes whose grid file already exists")
    args = parser.parse_args()

    cfg = CFG.fit
    device = CFG.device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)

    if not ANCHOR_PATH.exists():
        raise SystemExit(f"Anchor not found at {ANCHOR_PATH}. "
                         f"Run phase1.step_10_train_anchor first.")

    print(f"[fit] loading anchor from {ANCHOR_PATH}")
    blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = blob["state_dict"]
    print(f"[fit] anchor mse={blob.get('anchor_mse'):.2e}")

    ref = make_patch_siren(device)
    ref.load_state_dict(anchor_state)
    anchor_flat = flatten_state_dict(ref.state_dict())
    n_params = anchor_flat.numel()
    print(f"[fit] patch-SIREN params: {n_params}")
    print(f"[fit] batched fitting with B={args.batch_size}")

    end = args.end if args.end is not None else cfg.n_objects
    print(f"[fit] processing obj_{args.start:04d}..obj_{end-1:04d}")

    t_total = time.time()
    n_processed = 0
    n_skipped = 0
    n_missing = 0
    for o in range(args.start, end):
        out_path = GRIDS_DIR / f"obj_{o:04d}_grid.pt"
        if args.skip_existing and out_path.exists():
            print(f"[fit] obj_{o:04d}: exists, skipping")
            n_skipped += 1
            continue
        try:
            result = fit_one_shape_batched(
                o, anchor_state, anchor_flat, device, args.batch_size,
            )
        except FileNotFoundError as e:
            print(f"[fit] obj_{o:04d}: SDF sample missing, skipping ({e})")
            n_missing += 1
            continue
        result["anchor_mse"] = blob.get("anchor_mse")
        result["config"] = blob["config"]
        torch.save(result, out_path)
        print(f"[fit]   saved -> {out_path}")
        n_processed += 1

    total = time.time() - t_total
    print(f"\n[fit] done in {total:.0f}s ({total/60:.1f} min). "
          f"processed={n_processed} skipped={n_skipped}")
    print(f"[fit] grids in {GRIDS_DIR}")


if __name__ == "__main__":
    main()
