"""
Phase 2 diagnostic — what is the trained DiT actually predicting?

Loss alone doesn't tell us WHY it plateaus. This script feeds the model
specific inputs and inspects its output to disambiguate failure modes.

Tests:
  1. Predict-zero baseline: ||v_pred|| vs ||v_target|| at random t.
     If v_pred ≈ 0, the model gave up.

  2. Time sensitivity: same x, different t. Output should change.
     If not, time conditioning is broken (AdaLN gates collapsed).

  3. Shape sensitivity: same t, different shapes. Outputs should differ.
     If not, the model collapsed to predicting the mean.

  4. Predict-input check: cosine sim between v_pred and -x_t.
     If high, model learned the trivial v = -x_t / t mapping.

  5. Reconstruction check: feed pure noise (t=0), integrate to t=1,
     measure how close output is to dataset mean / closest training shape /
     pure noise.

Usage:
    cd /workspace/hypernet
    python -m phase2.step_99_diagnose --checkpoint dit_chunked.pt
    python -m phase2.step_99_diagnose --checkpoint dit.pt   # for option A
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .configs import (
    CFG, NORM_STATS_PATH, PHASE2_DIR,
    N_TOKENS, CHUNK_DIM, N_CELLS, TOKEN_DIM_RAW,
)
from .dataset import GridDataset, load_norm_stats, list_available_obj_ids
from .dit import GridDiT


def load_checkpoint(ckpt_name: str, device: str) -> tuple[GridDiT, dict]:
    """Load a phase2 checkpoint by relative filename in PHASE2_DIR."""
    path = PHASE2_DIR / ckpt_name
    if not path.exists():
        raise SystemExit(f"Checkpoint not found: {path}")
    print(f"[diag] loading {path}")
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = blob["config"]
    print(f"[diag] checkpoint config: {cfg}")
    print(f"[diag] checkpoint step: {blob['step']}, loss_ema: {blob.get('loss_ema'):.5f}")

    # Heuristically determine whether this is the chunked or option A model
    # based on n_chunks. Chunked: 8. Option A: 1.
    n_chunks_ckpt = cfg["n_chunks"]
    print(f"[diag] checkpoint n_chunks: {n_chunks_ckpt} "
          f"({'chunked' if n_chunks_ckpt > 1 else 'option A'})")

    model = GridDiT(
        token_in_dim=cfg["token_in_dim"],
        n_cells=cfg["n_cells"],
        n_chunks=cfg["n_chunks"],
        grid_res=cfg["grid_res"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        mlp_ratio=cfg["mlp_ratio"],
    ).to(device)

    # The current dit.py is the OPTION A version which expects n_chunks=1
    # via an assert. If the checkpoint is chunked (n_chunks=8), the GridDiT
    # init will fail. Catch this and tell the user.
    try:
        model.load_state_dict(blob["state_dict"])
    except Exception as e:
        raise SystemExit(
            f"\n[diag] ERROR: cannot load state dict.\n"
            f"This is probably because the current dit.py is the Option A "
            f"version (n_chunks=1) but the checkpoint is chunked (n_chunks={n_chunks_ckpt}).\n"
            f"To diagnose the chunked checkpoint you need the chunked dit.py.\n"
            f"Restore it from git, or run this diagnostic on dit.pt (Option A) instead.\n"
            f"Original error: {e}"
        )
    model.eval()
    return model, cfg


@torch.no_grad()
def diag_predict_zero(model: GridDiT, x_data: torch.Tensor, device: str):
    """Test 1: is the model predicting v ≈ 0?

    Sample random t, compute v_target and v_pred, compare norms.
    If ||v_pred|| << ||v_target||, the model is predicting zero.
    """
    print("\n=== Test 1: predict-zero baseline ===")
    B = min(8, x_data.shape[0])
    x = x_data[:B]                                              # (B, N, D)
    noise = torch.randn_like(x)
    t = torch.rand(B, device=device)
    t_view = t.view(B, 1, 1)
    x_t = (1 - t_view) * noise + t_view * x
    v_target = x - noise
    v_pred = model(x_t, t)

    norm_target = v_target.norm(dim=(-1, -2)).mean().item()
    norm_pred = v_pred.norm(dim=(-1, -2)).mean().item()
    norm_xt = x_t.norm(dim=(-1, -2)).mean().item()
    err = (v_pred - v_target).norm(dim=(-1, -2)).mean().item()
    print(f"  ||v_target|| (mean over batch): {norm_target:.3f}")
    print(f"  ||v_pred||                  : {norm_pred:.3f}")
    print(f"  ||x_t||                     : {norm_xt:.3f}")
    print(f"  ratio ||v_pred|| / ||v_target||: {norm_pred / max(norm_target, 1e-6):.3f}")
    print(f"  ||v_pred - v_target||         : {err:.3f}")
    if norm_pred / max(norm_target, 1e-6) < 0.1:
        print("  >>> VERDICT: model is predicting near-zero (Failure A)")
    elif norm_pred / max(norm_target, 1e-6) < 0.5:
        print("  >>> VERDICT: model output is suppressed but non-trivial")
    else:
        print("  >>> VERDICT: model output magnitude is reasonable; not predict-zero")


@torch.no_grad()
def diag_time_sensitivity(model: GridDiT, x_data: torch.Tensor, device: str):
    """Test 2: does the output depend on t?

    Same x_t, vary t from 0.01 to 0.99. If v_pred is the same, the time
    conditioning is broken (AdaLN modulation collapsed).
    """
    print("\n=== Test 2: time sensitivity ===")
    B = 1
    x = x_data[:B]
    noise = torch.randn_like(x)
    t_view = torch.tensor([[[0.5]]], device=device)
    x_t_fixed = (1 - t_view) * noise + t_view * x

    ts = torch.linspace(0.05, 0.95, 5, device=device)
    preds = []
    for t in ts:
        t_b = t.unsqueeze(0)
        v_pred = model(x_t_fixed, t_b)
        preds.append(v_pred)
    preds = torch.stack(preds, dim=0)   # (5, 1, N, D)

    # pairwise cosine sim between predictions at different t's
    ref = preds[0].flatten()
    for i, t in enumerate(ts.tolist()):
        cur = preds[i].flatten()
        cos = torch.dot(ref, cur) / (ref.norm() * cur.norm() + 1e-8)
        diff = (preds[i] - preds[0]).norm().item()
        print(f"  t={t:.2f}: cos_sim_to_t={ts[0].item():.2f} = {cos.item():.4f}, "
              f"||v_pred(t) - v_pred(t_0)|| = {diff:.4f}")
    if (preds[1:] - preds[0]).norm() < 0.01:
        print("  >>> VERDICT: outputs nearly identical across t — TIME CONDITIONING BROKEN")
    elif preds[-1] - preds[0] is None:
        pass
    else:
        cos_endpoints = torch.dot(preds[0].flatten(), preds[-1].flatten()) / (
            preds[0].flatten().norm() * preds[-1].flatten().norm() + 1e-8)
        if cos_endpoints > 0.95:
            print(f"  >>> VERDICT: outputs very similar across t (cos={cos_endpoints:.3f}) — "
                  f"weak time conditioning")
        else:
            print(f"  >>> VERDICT: outputs vary with t (endpoint cos={cos_endpoints:.3f}) — time conditioning works")


@torch.no_grad()
def diag_shape_sensitivity(model: GridDiT, x_data: torch.Tensor, device: str):
    """Test 3: does the output depend on the input shape?

    Same t, same noise pattern (shifted), different shapes.
    If outputs are nearly identical, model collapsed to mean prediction.
    """
    print("\n=== Test 3: shape sensitivity ===")
    if x_data.shape[0] < 4:
        print("  not enough shapes for this test, skipping")
        return
    B = 4
    x = x_data[:B]
    # use the SAME noise so any output difference is due to x
    g = torch.Generator(device=device).manual_seed(0)
    noise = torch.randn(x.shape, device=device, generator=g)
    t = torch.full((B,), 0.5, device=device)
    t_view = t.view(B, 1, 1)
    x_t = (1 - t_view) * noise + t_view * x
    v_pred = model(x_t, t)            # (B, N, D)

    # pairwise cosine similarities between samples in the batch
    flat = v_pred.flatten(start_dim=1)   # (B, N*D)
    norms = flat.norm(dim=-1)
    cos_matrix = (flat @ flat.T) / (norms.unsqueeze(0) * norms.unsqueeze(1) + 1e-8)
    print(f"  cosine sim matrix between {B} different shapes' v_pred:")
    for i in range(B):
        row = " ".join(f"{cos_matrix[i, j].item():+.3f}" for j in range(B))
        print(f"    {row}")
    off_diag = cos_matrix - torch.eye(B, device=device)
    avg_off = off_diag.sum() / (B * (B - 1))
    print(f"  avg off-diagonal cos sim: {avg_off.item():.4f}")
    if avg_off.item() > 0.99:
        print("  >>> VERDICT: outputs nearly identical across shapes — MODE COLLAPSE TO MEAN")
    elif avg_off.item() > 0.9:
        print("  >>> VERDICT: outputs very similar across shapes — partial mode collapse")
    else:
        print("  >>> VERDICT: outputs differ across shapes — no obvious mode collapse")


@torch.no_grad()
def diag_predict_input(model: GridDiT, x_data: torch.Tensor, device: str):
    """Test 4: is v_pred just a linear function of x_t?

    Specifically check cosine sim between v_pred and -x_t (the lazy fit).
    Also check vs +x_t in case sign is flipped.
    """
    print("\n=== Test 4: predict-input check ===")
    B = min(8, x_data.shape[0])
    x = x_data[:B]
    noise = torch.randn_like(x)
    t = torch.rand(B, device=device)
    t_view = t.view(B, 1, 1)
    x_t = (1 - t_view) * noise + t_view * x
    v_pred = model(x_t, t)

    f_pred = v_pred.flatten(start_dim=1)
    f_xt = x_t.flatten(start_dim=1)
    norms_p = f_pred.norm(dim=-1)
    norms_x = f_xt.norm(dim=-1)

    cos_neg_xt = -(f_pred * f_xt).sum(dim=-1) / (norms_p * norms_x + 1e-8)
    cos_pos_xt = (f_pred * f_xt).sum(dim=-1) / (norms_p * norms_x + 1e-8)

    print(f"  cos_sim(v_pred, -x_t) per-sample: {cos_neg_xt.tolist()}")
    print(f"  mean cos_sim(v_pred, -x_t): {cos_neg_xt.mean().item():.4f}")
    print(f"  mean cos_sim(v_pred, +x_t): {cos_pos_xt.mean().item():.4f}")
    if cos_neg_xt.mean().item() > 0.7:
        print("  >>> VERDICT: v_pred ≈ -x_t — model learned trivial 'flip-sign' mapping")
    elif cos_pos_xt.mean().item() > 0.7:
        print("  >>> VERDICT: v_pred ≈ +x_t — strange but model is just copying input")
    else:
        print("  >>> VERDICT: v_pred is not a trivial linear function of x_t")


@torch.no_grad()
def diag_integration(model: GridDiT, x_data: torch.Tensor,
                     mean: torch.Tensor, std: torch.Tensor, device: str):
    """Test 5: integrate from noise to data, measure where you end up.

    Compare the integrated result to:
      - pure noise (did nothing change?)
      - mean of training data (collapse target)
      - nearest training shape (memorization)
    """
    print("\n=== Test 5: noise → data integration ===")
    B = 2
    g = torch.Generator(device=device).manual_seed(42)
    noise = torch.randn(B, *x_data.shape[1:], device=device, generator=g)
    n_steps = CFG.flow.n_inference_steps
    dt = 1.0 / n_steps
    x = noise.clone()
    for i in range(n_steps):
        t = torch.full((B,), (i + 0.5) * dt, device=device)
        v = model(x, t)
        x = x + dt * v

    # measure compositional things
    x_norm = x.norm(dim=(-1, -2))
    noise_norm = noise.norm(dim=(-1, -2))
    print(f"  ||noise|| (start): {noise_norm.tolist()}")
    print(f"  ||x_final||     : {x_norm.tolist()}")
    print(f"  ||x_final - noise||: {(x - noise).norm(dim=(-1, -2)).tolist()}")
    if (x - noise).norm(dim=(-1, -2)).mean() < 0.5 * noise_norm.mean():
        print("  >>> integration barely moved input — flow field is near-zero")

    # compare to training data mean
    data_mean = x_data.mean(dim=0, keepdim=True)
    dist_to_mean = (x - data_mean).norm(dim=(-1, -2))
    print(f"  ||x_final - data_mean||: {dist_to_mean.tolist()}")

    # compare to nearest training shape
    for b in range(B):
        diffs = (x_data - x[b:b + 1]).flatten(start_dim=1).norm(dim=-1)
        nearest_idx = diffs.argmin().item()
        nearest_dist = diffs.min().item()
        print(f"  sample {b}: nearest training shape idx={nearest_idx}, "
              f"dist={nearest_dist:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="dit.pt",
                        help="checkpoint filename in phase2_results/ "
                             "(e.g., dit.pt, dit_chunked.pt)")
    args = parser.parse_args()

    device = CFG.device
    torch.manual_seed(0)

    # load checkpoint
    model, ckpt_cfg = load_checkpoint(args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[diag] model params: {n_params/1e6:.1f}M")

    # load dataset using the same tokenization as the checkpoint
    # (this means CHUNK_DIM, N_TOKENS in our configs.py must match the checkpoint)
    if ckpt_cfg["n_chunks"] != CFG.dit.n_chunks:
        print(f"\n[diag] WARNING: checkpoint has n_chunks={ckpt_cfg['n_chunks']} but "
              f"current configs.py has n_chunks={CFG.dit.n_chunks}.")
        print(f"[diag] Dataset loading uses CURRENT configs (matches the checkpoint's "
              f"input shape via dataset chunking). If this fails, you need to switch "
              f"configs.py to match the checkpoint.")

    print("\n[diag] loading dataset...")
    mean, std = load_norm_stats()
    obj_ids = list_available_obj_ids()
    obj_ids = obj_ids[:32]   # a subset is enough for diagnostics
    ds = GridDataset(obj_ids, mean, std)
    if len(ds) == 0:
        raise SystemExit("[diag] no grids loaded")
    x_data = torch.stack([ds[i]["x"] for i in range(len(ds))], dim=0).to(device)
    print(f"[diag] x_data: {tuple(x_data.shape)}")

    # run diagnostics
    diag_predict_zero(model, x_data, device)
    diag_time_sensitivity(model, x_data, device)
    diag_shape_sensitivity(model, x_data, device)
    diag_predict_input(model, x_data, device)
    diag_integration(model, x_data, mean, std, device)

    print("\n[diag] all tests done.")


if __name__ == "__main__":
    main()
