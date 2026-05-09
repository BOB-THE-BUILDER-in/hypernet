"""
Phase 2 step 10: compute per-dimension normalization statistics.

CRITICAL: stats are computed on ACTIVE patches only. Including empty patches
biases the stats toward the anchor (75% of tokens are empty/anchor-like),
which compresses the active distribution and creates a bimodal z-distribution
where the model's easy-win is to predict empty everywhere. Active-only stats
give active patches z ~ N(0,1), and empty patches naturally sit at small z
values since they're close to anchor.

Run from project root:
    cd /workspace/hypernet
    python -m phase2.step_10_compute_norm_stats

If TrainCfg.n_objects == -1 (default for the new pipeline), auto-discovers
all available grids on disk. Otherwise uses the configured count.
Missing grid files (e.g. shapes that failed Phase 1) are skipped gracefully.
"""
from __future__ import annotations

import torch

from .configs import CFG, NORM_STATS_PATH, PHASE2_DIR
from .dataset import load_grid, list_available_obj_ids


def main():
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)

    cfg_n = CFG.train.n_objects
    if cfg_n == -1:
        obj_ids = list_available_obj_ids()
        print(f"[norm] auto-discovered {len(obj_ids)} grids on disk")
    else:
        obj_ids = list(range(cfg_n))
        print(f"[norm] using configured n_objects={cfg_n}")

    print(f"[norm] loading grids from {len(obj_ids)} candidate shapes "
          f"(active patches only)")
    active_parts = []
    all_parts = []
    is_empty_parts = []
    n_active_total = 0
    n_total = 0
    n_skipped = 0
    for o in obj_ids:
        try:
            g = load_grid(o)
        except FileNotFoundError:
            n_skipped += 1
            continue
        w = g["weights"]                                 # (512, TOKEN_DIM)
        is_empty = g["is_empty"]
        active_parts.append(w[~is_empty])
        all_parts.append(w)
        is_empty_parts.append(is_empty)
        n_active_total += int((~is_empty).sum().item())
        n_total += w.shape[0]

    if n_skipped:
        print(f"[norm] skipped {n_skipped} missing grids")
    n_obj = len(active_parts)
    if n_obj == 0:
        raise SystemExit("[norm] ERROR: no grids loaded, aborting.")

    active = torch.cat(active_parts, dim=0)              # (sum_active, TOKEN_DIM)
    print(f"[norm] {n_obj} grids loaded, "
          f"{n_active_total} active patches, {n_total} total")

    mean = active.mean(dim=0)                            # (TOKEN_DIM,)
    std = active.std(dim=0)                              # (TOKEN_DIM,)
    std_safe = std.clone()
    std_safe[std_safe < 1e-8] = 1.0
    n_collapsed = int((std < 1e-8).sum().item())
    if n_collapsed:
        print(f"[norm] WARNING: {n_collapsed}/{len(std)} dims have ~zero std; "
              f"using std=1.0 for those")

    print(f"[norm] mean abs: {mean.abs().mean():.4e}  range "
          f"[{mean.min():.4e}, {mean.max():.4e}]")
    print(f"[norm] std mean: {std.mean():.4e}  range "
          f"[{std.min():.4e}, {std.max():.4e}]")

    # diagnostic: what z-values do active and empty patches end up at?
    all_w = torch.cat(all_parts, dim=0)
    is_empty_all = torch.cat(is_empty_parts, dim=0)
    z = (all_w - mean) / std_safe
    z_active = z[~is_empty_all]
    z_empty = z[is_empty_all]
    print(f"[norm] active z: mean={z_active.mean():.3f}, std={z_active.std():.3f}, "
          f"max abs={z_active.abs().max():.2f}")
    print(f"[norm] empty z:  mean={z_empty.mean():.3f}, std={z_empty.std():.3f}, "
          f"max abs={z_empty.abs().max():.2f}")

    torch.save(dict(
        mean=mean, std=std_safe,
        std_raw=std,
        n_objects=n_obj, n_active_patches=n_active_total,
        n_total_patches=n_total,
        token_dim=int(active.shape[1]),
        norm_basis="active_only",
        obj_ids=obj_ids,
    ), NORM_STATS_PATH)
    print(f"[norm] saved -> {NORM_STATS_PATH}")


if __name__ == "__main__":
    main()
