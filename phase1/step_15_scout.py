"""
Phase 1 step 15: Active-cell scout.

Before committing to the full fit run, scan each shape's normalized SDF
samples and report how many of 512 cells qualify as 'active' (contain enough
near-surface points). Total active cells = total fits. Multiply by per-fit
time to get a real ETA.

Run from project root:
    cd /workspace/hypernet
    python -m phase1.step_15_scout
"""
from __future__ import annotations

import numpy as np

from .configs import CFG
from .patch_fit_utils import (
    all_cells, extract_patch, load_obj_samples, normalize_to_unit,
    is_active_patch,
)


def main():
    cfg = CFG.fit
    cells = all_cells()
    grand_active = 0

    print(f"[scout] config: near_thresh={cfg.near_surface_thresh}  "
          f"min_near={cfg.min_near_surface_points}  "
          f"min_total={cfg.min_total_points}  "
          f"pad_world={cfg.pad_world}")
    print(f"[scout] grid size: {len(cells)} cells per shape")
    print()

    for o in range(cfg.n_objects):
        points, sdf = load_obj_samples(o)
        pts_n, sdf_n, _ = normalize_to_unit(
            points, sdf, target_half_extent=cfg.target_half_extent)
        active = 0
        empty = 0
        near_total = 0
        for ijk in cells:
            _, sdf_l = extract_patch(pts_n, sdf_n, *ijk, pad_world=cfg.pad_world)
            if is_active_patch(sdf_l,
                               near_thresh=cfg.near_surface_thresh,
                               min_near=cfg.min_near_surface_points,
                               min_total=cfg.min_total_points):
                active += 1
                near_total += int((np.abs(sdf_l) < cfg.near_surface_thresh).sum())
            else:
                empty += 1
        grand_active += active
        print(f"  obj_{o:02d}  active={active:>3d}  empty={empty:>3d}  "
              f"avg near-pts/active={near_total / max(active, 1):.0f}")

    print()
    print(f"[scout] TOTAL active patches across {cfg.n_objects} shapes: {grand_active}")
    print(f"[scout] @ ~1.5 fits/s (300 steps): ETA {grand_active / 1.5 / 60:.1f} min")
    print(f"[scout] @ ~0.7 fits/s (500 steps): ETA {grand_active / 0.7 / 60:.1f} min")


if __name__ == "__main__":
    main()