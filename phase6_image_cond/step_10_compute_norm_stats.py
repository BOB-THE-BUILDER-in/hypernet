"""Compute per-dim mean/std of the ReLU+PE weight vectors.

The DiT trains on standardized weights. This script collects all
DECODER_PARAMS_RAW dims across the available decoders and saves the
running statistics.

IMPORTANT — std flooring:
Some weight dimensions barely change across decoders (deep-layer biases,
frozen-by-anchor weights, etc.). If their std is near zero, normalizing by
it produces values of order 1e6+ for tiny per-shape variations — effectively
noise, which destroys DiT training.

Fix: clamp std at 1e-4. Below that, the dimension is treated as a constant
in normalized space; the DiT learns to output ~0 there and the mean adds
the constant back at decode time.

Run:
    cd /workspace/hypernet
    python -m phase6_image_cond.step_10_compute_norm_stats
"""
from __future__ import annotations

import time

import torch

from .configs import CFG, DECODERS_DIR, NORM_STATS_PATH, PHASE6_DIR, DECODER_PARAMS_RAW


STD_FLOOR = 1e-4


def main():
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DECODERS_DIR.glob("obj_*_relu.pt"))
    print(f"[stats] found {len(files)} decoders")
    if len(files) == 0:
        raise SystemExit("no decoders found at " + str(DECODERS_DIR))

    all_w = []
    t0 = time.time()
    for i, f in enumerate(files):
        blob = torch.load(f, map_location="cpu", weights_only=False)
        w = blob["weights"]
        if w.numel() != DECODER_PARAMS_RAW:
            raise SystemExit(
                f"{f.name} has {w.numel()} params; expected {DECODER_PARAMS_RAW}"
            )
        all_w.append(w.float())
        if (i + 1) % 100 == 0:
            print(f"[stats] loaded {i+1}/{len(files)}")
    W = torch.stack(all_w, dim=0)        # (N, DECODER_PARAMS_RAW)
    print(f"[stats] stacked: {tuple(W.shape)}  in {time.time()-t0:.1f}s")

    mean = W.mean(dim=0)                 # (DECODER_PARAMS_RAW,)
    std_raw = W.std(dim=0)
    n_clamped = int((std_raw < STD_FLOOR).sum().item())
    print(f"[stats] mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"[stats] raw std range: [{std_raw.min():.6e}, {std_raw.max():.6e}]")
    print(f"[stats] dims with std < {STD_FLOOR}: {n_clamped}/{DECODER_PARAMS_RAW} "
          f"({100*n_clamped/DECODER_PARAMS_RAW:.1f}%) — clamped to floor")

    std = std_raw.clamp_min(STD_FLOOR)
    print(f"[stats] floored std range: [{std.min():.6e}, {std.max():.6e}]")

    torch.save({
        "mean": mean,
        "std": std,
        "std_raw": std_raw,
        "std_floor": STD_FLOOR,
        "n_clamped": n_clamped,
        "n_decoders": len(files),
        "decoder_params": DECODER_PARAMS_RAW,
    }, NORM_STATS_PATH)
    print(f"[stats] saved -> {NORM_STATS_PATH}")


if __name__ == "__main__":
    main()