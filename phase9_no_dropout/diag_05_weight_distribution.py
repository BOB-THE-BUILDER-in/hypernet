"""Diagnostic: how concentrated are the 199 training weight vectors?

Hypothesis: warm-start anchor produces 199 weight vectors that are nearly
identical to each other. The DiT learns "predict the anchor" perfectly
because per-shape corrections are tiny relative to the shared anchor.

Run:
    cd /workspace/hypernet
    python -m phase9_no_dropout.diag_05_weight_distribution
"""
from __future__ import annotations

import torch

from .configs import DECODERS_DIR, DECODER_PARAMS_RAW


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(DECODERS_DIR.glob("obj_*_relu.pt"))
    print(f"[diag5] loading {len(files)} weight vectors")
    all_w = []
    for f in files:
        b = torch.load(f, map_location=device, weights_only=False)
        all_w.append(b["weights"].float())
    W = torch.stack(all_w, dim=0)                          # (N, 54785)
    N = W.shape[0]

    # ---- norm distribution ----
    norms = W.norm(dim=-1)
    print(f"\n[norms] mean={norms.mean():.3f}  std={norms.std():.4f}  "
          f"std/mean={float(norms.std()/norms.mean()):.4f}")
    print(f"[norms] min={norms.min():.3f}  max={norms.max():.3f}")

    # ---- pairwise cosine similarity ----
    Wn = W / norms.unsqueeze(-1)
    cos_matrix = Wn @ Wn.T                                  # (N, N)
    # exclude diagonal
    cos_matrix.fill_diagonal_(float("nan"))
    finite = cos_matrix[~torch.isnan(cos_matrix)]
    print(f"\n[pairwise cos] mean={finite.mean():.6f}")
    print(f"[pairwise cos] min={finite.min():.6f}  max={finite.max():.6f}")
    print(f"[pairwise cos] std={finite.std():.6f}")

    # ---- distance from mean ----
    W_mean = W.mean(dim=0)                                  # (54785,)
    dist_from_mean = (W - W_mean).norm(dim=-1)
    print(f"\n[dist from mean] mean={dist_from_mean.mean():.4f}")
    print(f"[dist from mean] std={dist_from_mean.std():.4f}")
    print(f"[dist from mean] vs ||w|| (~13.39):  "
          f"ratio={float(dist_from_mean.mean()/norms.mean()):.4f}")
    print(f"  -> on average, each shape is "
          f"{float(dist_from_mean.mean()/norms.mean())*100:.1f}% of its norm "
          f"away from the population mean.")

    # ---- check: where does W_mean point? ----
    cos_to_mean = (Wn @ (W_mean / W_mean.norm())).cpu()
    print(f"\n[cos to mean] mean={cos_to_mean.mean():.6f}")
    print(f"[cos to mean] min={cos_to_mean.min():.6f}  max={cos_to_mean.max():.6f}")

    # ---- the 3 attractor shapes from diag_01 ----
    file_obj_ids = [int(f.stem.split("_")[1]) for f in files]
    attractor_ids = [54, 55, 172]
    print(f"\n[attractor analysis] obj_0054, 0055, 0172:")
    for aid in attractor_ids:
        if aid in file_obj_ids:
            ai = file_obj_ids.index(aid)
            cos_a_to_mean = float(cos_to_mean[ai])
            dist_a = float(dist_from_mean[ai])
            print(f"  obj_{aid:04d}:  cos_to_mean={cos_a_to_mean:.6f}  "
                  f"dist_from_mean={dist_a:.4f}")

    # ---- per-dim variance breakdown ----
    per_dim_std = W.std(dim=0)
    cumulative_std = per_dim_std.sort(descending=True).values.cumsum(0)
    total_std_sq = (per_dim_std ** 2).sum()
    print(f"\n[per-dim variance] dimensions in std-descending order:")
    for cutoff in [10, 100, 1000, 5000, 10000, 25000, 50000]:
        if cutoff < W.shape[1]:
            captured = float((per_dim_std.sort(descending=True).values[:cutoff] ** 2).sum() / total_std_sq)
            print(f"  top {cutoff:5d} dims explain {captured*100:.1f}% of variance")

    # ---- key headline number ----
    print(f"\n{'='*60}")
    print(f"  HEADLINE: how concentrated is the training distribution?")
    print(f"{'='*60}")
    print(f"  Pairwise cos between training shapes: {finite.mean():.4f}")
    print(f"  (1.0 = identical, 0.0 = orthogonal)")
    if finite.mean() > 0.99:
        print(f"  >>> EXTREME: all training weights are essentially the same")
        print(f"      vector with tiny perturbations. Warm-start anchor")
        print(f"      dominates per-shape variation. This is why DiT")
        print(f"      collapses to predicting the anchor.")
    elif finite.mean() > 0.95:
        print(f"  >>> VERY HIGH: warm-start dominates. Per-shape signal is")
        print(f"      weak relative to shared anchor.")
    elif finite.mean() > 0.8:
        print(f"  >>> HIGH: shapes share a lot of structure. Could be")
        print(f"      problematic if the model can't pick up the variation.")
    else:
        print(f"  >>> moderate: shapes have meaningful diversity.")


if __name__ == "__main__":
    main()
