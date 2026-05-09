"""
Phase 2 step 10: compute per-dimension normalization statistics.

For per-shape SIRENs, every shape contributes one 25021-dim flat weight
vector. No active/empty distinction. Just compute mean and std per
dimension across the dataset.

Run:
    cd /workspace/hypernet
    python -m phase2.step_10_compute_norm_stats
"""
from __future__ import annotations

import torch

from .configs import CFG, NORM_STATS_PATH, PHASE2_DIR
from .dataset import load_shape, list_available_obj_ids


def main():
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)

    cfg_n = CFG.train.n_objects
    if cfg_n == -1:
        obj_ids = list_available_obj_ids()
        print(f"[norm] auto-discovered {len(obj_ids)} shapes on disk")
    else:
        obj_ids = list(range(cfg_n))
        print(f"[norm] using configured n_objects={cfg_n}")

    flats = []
    n_skipped = 0
    for o in obj_ids:
        try:
            blob = load_shape(o)
        except FileNotFoundError:
            n_skipped += 1
            continue
        flats.append(blob["weights"])
    if n_skipped:
        print(f"[norm] skipped {n_skipped} missing shapes")
    if not flats:
        raise SystemExit("[norm] no shapes loaded")

    W = torch.stack(flats, dim=0)   # (n_shapes, SHAPE_PARAMS_RAW)
    print(f"[norm] {W.shape[0]} shapes loaded, weight dim {W.shape[1]}")

    mean = W.mean(dim=0)
    std = W.std(dim=0)
    std_safe = std.clone()
    std_safe[std_safe < 1e-8] = 1.0
    n_collapsed = int((std < 1e-8).sum().item())
    if n_collapsed:
        print(f"[norm] WARNING: {n_collapsed}/{len(std)} dims have ~zero std; using 1.0 for those")

    print(f"[norm] mean abs: {mean.abs().mean():.4e}  range [{mean.min():.4e}, {mean.max():.4e}]")
    print(f"[norm] std mean: {std.mean():.4e}  range [{std.min():.4e}, {std.max():.4e}]")

    z = (W - mean) / std_safe
    print(f"[norm] z stats: mean={z.mean():.3f}, std={z.std():.3f}, "
          f"max abs={z.abs().max():.2f}")

    torch.save(dict(
        mean=mean, std=std_safe,
        std_raw=std,
        n_objects=W.shape[0],
        weight_dim=int(W.shape[1]),
        obj_ids=obj_ids,
    ), NORM_STATS_PATH)
    print(f"[norm] saved -> {NORM_STATS_PATH}")


if __name__ == "__main__":
    main()
