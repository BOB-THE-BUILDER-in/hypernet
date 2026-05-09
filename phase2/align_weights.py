"""
Phase 1.5: align fitted patch-SIREN weights to the anchor's permutation orbit.

WHY:
  After 800 fine-tune steps, each patch SIREN's hidden neurons drift to its
  own permutation order even though all started from the same anchor. A
  shape's cell can be functionally identical to another shape's cell yet have
  weights in totally different orderings. This destroys weight-space distance
  and prevents transformers from learning a smooth manifold.

WHAT:
  For each active cell's SIREN:
    1. Sample a fixed grid of query points in [-1,1]^3.
    2. Compute the anchor's hidden-layer activations at those points.
    3. Compute the target SIREN's hidden-layer activations at those points.
    4. For each hidden layer (sequentially), find the permutation that best
       aligns target activations to anchor via Hungarian algorithm on
       correlation matrix.
    5. Apply the permutation to the SIREN's weights.
    6. Verify that the SIREN's output function is preserved (within floating
       point).

  Empty cells stay as-is (they ARE the anchor; no drift).

OUTPUT:
  /workspace/hypernet/phase1_results/patch_grids_aligned/obj_NNNN_grid.pt
  Same format as Phase 1 output but with aligned weights.

USAGE:
    cd /workspace/hypernet
    python -m phase1_5_align.align_weights
    python -m phase1_5_align.align_weights --start 0 --end 100
    python -m phase1_5_align.align_weights --skip_existing
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from phase1.configs import CFG as PHASE1_CFG, ANCHOR_PATH, GRIDS_DIR
from phase1.patch_fit_utils import (
    make_patch_siren, flatten_state_dict, unflatten_to_state_dict,
)


# Output directory for aligned grids.
ALIGNED_GRIDS_DIR = GRIDS_DIR.parent / "patch_grids_aligned"


# ---------- query grid for activation matching ----------

def make_query_points(n: int = 1024, device: str = "cuda") -> torch.Tensor:
    """Fixed grid of query points in [-1, 1]^3 for activation comparison."""
    g = torch.Generator(device=device).manual_seed(0)
    pts = torch.rand(n, 3, generator=g, device=device) * 2 - 1
    return pts


# ---------- forward through SIREN, returning per-layer activations ----------

@torch.no_grad()
def siren_hidden_activations(state_dict: dict, x: torch.Tensor,
                             omega_0: float = 30.0) -> list[torch.Tensor]:
    """Run a SIREN given by its state_dict on points x, return list of
    hidden-layer activations AFTER sin.

    State dict keys: net.0.linear.weight/bias, net.1..., net.2..., net.3...,
                     final.weight/bias

    Returns list of 4 tensors, each (N, 32) — the activations after sin at
    each of the 4 hidden layers.
    """
    h = x
    activations = []
    # 4 hidden layers (net.0 .. net.3), each followed by sin
    for li in range(4):
        w = state_dict[f"net.{li}.linear.weight"]   # (out, in)
        b = state_dict[f"net.{li}.linear.bias"]     # (out,)
        h = h @ w.t() + b
        h = torch.sin(omega_0 * h)
        activations.append(h.clone())
    return activations


@torch.no_grad()
def siren_output(state_dict: dict, x: torch.Tensor,
                 omega_0: float = 30.0) -> torch.Tensor:
    """Full forward pass through SIREN. Returns (N, 1) output."""
    h = x
    for li in range(4):
        w = state_dict[f"net.{li}.linear.weight"]
        b = state_dict[f"net.{li}.linear.bias"]
        h = h @ w.t() + b
        h = torch.sin(omega_0 * h)
    # final layer (no sin, no omega_0)
    w_f = state_dict["final.weight"]
    b_f = state_dict["final.bias"]
    return h @ w_f.t() + b_f


# ---------- the actual alignment ----------

def find_permutation(act_target: torch.Tensor, act_ref: torch.Tensor) -> np.ndarray:
    """Find permutation π such that target neurons match reference neurons.

    Both inputs are (N, 32). For each pair (i, j) compute correlation between
    target neuron i and ref neuron j. Hungarian to maximize sum of correlations.

    Returns: numpy array of length 32 such that perm[j] = i means
             target neuron i should be moved to position j.
             So new_target[:, j] = target[:, perm[j]] for all j.
             Equivalently: row j of permuted weight = row perm[j] of original.
    """
    # center each neuron
    t = act_target - act_target.mean(dim=0, keepdim=True)
    r = act_ref - act_ref.mean(dim=0, keepdim=True)
    # standardize
    t_std = t.std(dim=0, keepdim=True).clamp(min=1e-8)
    r_std = r.std(dim=0, keepdim=True).clamp(min=1e-8)
    t = t / t_std
    r = r / r_std
    # correlation matrix: corr[i, j] = correlation(target[:, i], ref[:, j])
    corr = (t.t() @ r) / t.shape[0]
    # Hungarian MINIMIZES cost; we want to MAXIMIZE correlation, so negate.
    cost = -corr.cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    # row_ind[k] = target neuron, col_ind[k] = ref position
    # We want perm[ref_pos] = target_neuron, so:
    perm = np.zeros(act_target.shape[1], dtype=np.int64)
    for ti, rj in zip(row_ind, col_ind):
        perm[rj] = ti
    return perm


def apply_permutation_to_layer(state_dict: dict, layer_idx: int,
                               perm: np.ndarray):
    """Apply permutation π to the OUTPUT of net.{layer_idx}.

    This means:
      - Permute rows of net.{layer_idx}.linear.weight and .bias  (so that
        the i-th output neuron after permutation = the perm[i]-th original).
      - Permute columns of the next layer's weight matrix to match.

    layer_idx in {0, 1, 2, 3}. The "next layer" is net.{layer_idx+1} for
    layer_idx 0..2, or "final" for layer_idx 3.

    Modifies state_dict IN PLACE.
    """
    perm_t = torch.from_numpy(perm).long().to(state_dict[f"net.{layer_idx}.linear.weight"].device)

    # 1. permute rows of this layer's weight and bias
    w_key = f"net.{layer_idx}.linear.weight"
    b_key = f"net.{layer_idx}.linear.bias"
    state_dict[w_key] = state_dict[w_key][perm_t, :]
    state_dict[b_key] = state_dict[b_key][perm_t]

    # 2. permute columns of the next layer's weight
    if layer_idx < 3:
        next_w_key = f"net.{layer_idx + 1}.linear.weight"
    else:
        next_w_key = "final.weight"
    state_dict[next_w_key] = state_dict[next_w_key][:, perm_t]


def align_one_siren(state_dict: dict, anchor_state: dict,
                    query_points: torch.Tensor,
                    omega_0: float = 30.0,
                    verify_tol: float = 1e-4) -> tuple[dict, dict]:
    """Align a single SIREN's weights to the anchor's permutation orbit.

    Returns (aligned_state_dict, info_dict). The state_dict is modified in
    place (also returned). info contains:
      - 'output_l1_before_after': L1 norm of (f_aligned - f_original).
        Should be ~0 (function is preserved).
      - 'output_diff_to_anchor_before': L1 distance to anchor's output.
      - 'output_diff_to_anchor_after': same, after alignment. Should be unchanged.
      - 'corr_total_before': sum of best-correlation diagonals before alignment
      - 'corr_total_after':  same, after alignment. Should INCREASE.
    """
    info = {}
    # snapshot before
    out_before = siren_output(state_dict, query_points, omega_0)

    # Compute anchor activations once
    act_ref_all = siren_hidden_activations(anchor_state, query_points, omega_0)

    # Compute target activations layer by layer, aligning sequentially
    # After aligning layer ℓ, we recompute the target's activations from layer 0
    # so layer ℓ+1's matching uses the already-aligned earlier weights.
    corr_before = 0.0
    corr_after = 0.0
    for li in range(4):
        # current target activations (from current state_dict, which may have
        # already been permuted at layers < li)
        act_target_all = siren_hidden_activations(state_dict, query_points, omega_0)

        # measure correlation BEFORE permutation at this layer
        if li == 0:
            corr_before += diagonal_corr(act_target_all[li], act_ref_all[li])
        # find permutation for layer li
        perm = find_permutation(act_target_all[li], act_ref_all[li])
        # apply
        apply_permutation_to_layer(state_dict, li, perm)
        # measure correlation AFTER permutation (recompute since we've changed)
        act_target_after = siren_hidden_activations(state_dict, query_points, omega_0)
        if li == 0:
            corr_after += diagonal_corr(act_target_after[li], act_ref_all[li])

    # snapshot after
    out_after = siren_output(state_dict, query_points, omega_0)

    info["output_l1_before_after"] = float((out_before - out_after).abs().mean().item())
    info["corr_diag_layer0_before"] = corr_before
    info["corr_diag_layer0_after"] = corr_after
    return state_dict, info


def diagonal_corr(act_target: torch.Tensor, act_ref: torch.Tensor) -> float:
    """Mean diagonal correlation: corr(target[:,i], ref[:,i]) averaged over i."""
    t = act_target - act_target.mean(dim=0, keepdim=True)
    r = act_ref - act_ref.mean(dim=0, keepdim=True)
    t = t / t.std(dim=0, keepdim=True).clamp(min=1e-8)
    r = r / r.std(dim=0, keepdim=True).clamp(min=1e-8)
    diag = (t * r).mean(dim=0)
    return float(diag.mean().item())


# ---------- per-shape driver ----------

def align_one_shape(grid_path: Path, anchor_state: dict,
                    anchor_flat: torch.Tensor,
                    device: str,
                    omega_0: float = 30.0) -> tuple[dict, dict]:
    """Align all active cells of one shape's grid to the anchor.

    Returns (new_grid_data, stats).

    new_grid_data has same keys as the input grid_data, with weights replaced
    by aligned versions for active cells. Empty cells unchanged.
    """
    grid = torch.load(grid_path, map_location=device, weights_only=False)
    weights = grid["weights"]                        # (512, 3329)
    is_empty = grid["is_empty"]                      # (512,)
    n_active = int((~is_empty).sum().item())

    # query points for activation matching
    qp = make_query_points(n=1024, device=device)

    # Reference (anchor) state dict on device, just to be safe
    anchor_sd = {k: v.to(device) for k, v in anchor_state.items()}

    # Build a "ref" state_dict template for unflatten
    ref_for_unflatten = make_patch_siren(device)
    ref_for_unflatten.load_state_dict(anchor_sd)

    aligned_weights = weights.clone()
    diag_corr_before = []
    diag_corr_after = []
    output_l1_diffs = []

    for cell_idx in range(weights.shape[0]):
        if is_empty[cell_idx]:
            continue
        # Reconstruct a state_dict from the flat weight vector
        flat = weights[cell_idx].to(device)
        cell_sd = unflatten_to_state_dict(flat, ref_for_unflatten.state_dict())

        # Align
        cell_sd, info = align_one_siren(cell_sd, anchor_sd, qp, omega_0)

        # Re-flatten and store
        new_flat = flatten_state_dict(cell_sd).cpu()
        aligned_weights[cell_idx] = new_flat

        diag_corr_before.append(info["corr_diag_layer0_before"])
        diag_corr_after.append(info["corr_diag_layer0_after"])
        output_l1_diffs.append(info["output_l1_before_after"])

    new_grid = dict(grid)
    new_grid["weights"] = aligned_weights
    new_grid["aligned"] = True

    stats = dict(
        n_active=n_active,
        diag_corr_before_mean=float(np.mean(diag_corr_before)) if diag_corr_before else 0.0,
        diag_corr_after_mean=float(np.mean(diag_corr_after)) if diag_corr_after else 0.0,
        output_l1_diff_mean=float(np.mean(output_l1_diffs)) if output_l1_diffs else 0.0,
        output_l1_diff_max=float(np.max(output_l1_diffs)) if output_l1_diffs else 0.0,
    )
    return new_grid, stats


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None,
                        help="exclusive; default = scan all available")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    device = "cuda"
    omega_0 = PHASE1_CFG.patch_siren.omega_0

    # load anchor
    print(f"[align] loading anchor from {ANCHOR_PATH}")
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = anchor_blob["state_dict"]

    # discover shapes
    if args.end is None:
        # scan
        ids = []
        for o in range(1000):
            if (GRIDS_DIR / f"obj_{o:04d}_grid.pt").exists():
                ids.append(o)
        args.end = max(ids) + 1 if ids else 0
        print(f"[align] auto-discovered {len(ids)} grids on disk; "
              f"processing range {args.start}..{args.end - 1}")

    ALIGNED_GRIDS_DIR.mkdir(parents=True, exist_ok=True)

    t_total = time.time()
    n_done = 0
    n_skip = 0
    n_missing = 0
    for o in range(args.start, args.end):
        in_path = GRIDS_DIR / f"obj_{o:04d}_grid.pt"
        out_path = ALIGNED_GRIDS_DIR / f"obj_{o:04d}_grid.pt"
        if not in_path.exists():
            n_missing += 1
            continue
        if args.skip_existing and out_path.exists():
            n_skip += 1
            continue

        t0 = time.time()
        new_grid, stats = align_one_shape(in_path, anchor_state, None, device, omega_0)
        torch.save(new_grid, out_path)
        dt = time.time() - t0
        print(f"[align] obj_{o:04d}: active={stats['n_active']} "
              f"corr_before={stats['diag_corr_before_mean']:+.3f} "
              f"corr_after={stats['diag_corr_after_mean']:+.3f} "
              f"out_diff_max={stats['output_l1_diff_max']:.2e} "
              f"  {dt:.1f}s")
        if stats["output_l1_diff_max"] > 1e-3:
            print(f"  WARNING: alignment changed output by {stats['output_l1_diff_max']:.4f}; "
                  f"function should be preserved exactly. Bug in permutation logic?")
        n_done += 1

    total_dt = time.time() - t_total
    print(f"\n[align] done. processed={n_done} skipped={n_skip} missing={n_missing} "
          f"in {total_dt:.0f}s ({total_dt/60:.1f} min)")
    print(f"[align] aligned grids -> {ALIGNED_GRIDS_DIR}")


if __name__ == "__main__":
    main()
