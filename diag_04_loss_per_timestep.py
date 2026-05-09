"""Diagnostic 4: per-timestep loss profile of the trained DiT.

Why: the training loss EMA is a single number, averaged over t in [0, T-1].
This hides whether the loss is uniform or spiky in t. For x_0 prediction:
  - low t  (small noise): predicting x_0 when input is almost clean is easy
  - high t (large noise): predicting x_0 from pure noise is hard
  An x_0-prediction model often has higher loss at high t because the target
  is hard to recover. eps-prediction is the opposite — predicting eps when
  the input is mostly eps is easy, but predicting eps when the input is
  mostly x_0 is hard.
  If our loss is spiky at high-t, switching to eps may help.

We evaluate on a held-out set of (image, view, weights) pairs (using all 199
training shapes; same data the DiT trained on, but we can still bin by t to
see the shape of the loss curve).

Run:
    cd /workspace/hypernet
    python -m phase7_multiview_cond.diag_04_loss_per_timestep
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .configs import (
    CFG, DIT_CKPT_PATH, NORM_STATS_PATH, DINO_FEATURES_PATH,
    DECODERS_DIR, PHASE7_DIR,
)
from .dataset import flat_to_tokens
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose, load_view_poses


def main():
    device = CFG.device
    PHASE7_DIR.mkdir(parents=True, exist_ok=True)

    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    cfg_dict = blob["config"]
    class _C: pass
    cfg = _C(); cfg.dit = _C()
    for k, v in cfg_dict.items():
        setattr(cfg.dit, k, v)
    model = build_dit(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    print(f"[diag4] DiT @ step={blob['step']}  ema={blob['loss_ema']:.5f}")

    sched = DiffusionSchedule(
        num_train_timesteps=blob["diffusion_config"]["num_train_timesteps"],
        schedule=blob["diffusion_config"]["schedule"],
        device=device,
    )
    T = sched.T

    norm = torch.load(NORM_STATS_PATH, map_location=device, weights_only=False)
    mean = norm["mean"].to(device)
    std = norm["std"].to(device)

    cache = torch.load(DINO_FEATURES_PATH, map_location=device, weights_only=False)
    feats_all = cache["features"].to(device)               # (N, V, 768)
    obj_ids = cache["obj_ids"]
    n_views = cache["n_views"]
    poses_all = load_view_poses().to(device)               # (V, 2)

    # load all training weights & standardize
    print(f"[diag4] loading {len(obj_ids)} weight vectors...")
    all_w = []
    for o in obj_ids:
        b = torch.load(DECODERS_DIR / f"obj_{o:04d}_relu.pt",
                        map_location=device, weights_only=False)
        all_w.append(b["weights"].float().to(device))
    W = torch.stack(all_w, dim=0)
    W_norm = (W - mean) / std

    # ---- timestep bins to evaluate ----
    # 10 evenly-spaced timesteps in [0, T-1]
    t_bins = list(range(0, T, max(1, T // 10)))
    print(f"[diag4] evaluating at timesteps: {t_bins}\n")

    # ---- evaluation: many random (obj, view) pairs at each t ----
    # to measure stable per-t loss, sample N independent (obj, view) for each t
    N_PER_T = 256

    print(f"  {'t':>5s}  {'alpha_bar':>10s}  {'mse(x0)':>10s}  {'mse(eps_implied)':>16s}")
    print(f"  " + "-" * 50)

    rows = []
    with torch.no_grad():
        for t in t_bins:
            # sample N pairs
            obj_idxs = torch.randint(0, len(obj_ids), (N_PER_T,), device=device)
            view_idxs = torch.randint(0, n_views, (N_PER_T,), device=device)

            x0_norm = W_norm[obj_idxs]                      # (N, 54785)
            x0_tok = flat_to_tokens(x0_norm)                # (N, n_tokens, token_dim)

            t_b = torch.full((N_PER_T,), t, dtype=torch.long, device=device)
            noise = torch.randn_like(x0_tok)
            xt_tok = sched.q_sample(x0_tok, t_b, noise)

            # build view tokens (single view conditioning)
            feats = feats_all[obj_idxs, view_idxs]           # (N, 768)
            poses = poses_all[view_idxs]                     # (N, 2)
            pose_emb = encode_pose(poses[..., 0], poses[..., 1])  # (N, 64)
            view_tokens = model.make_view_tokens(
                feats.unsqueeze(1), pose_emb.unsqueeze(1),
            )                                                 # (N, 1, d_model)
            view_mask = torch.ones(N_PER_T, 1, dtype=torch.bool, device=device)

            x0_pred_tok = model(xt_tok, t_b, view_tokens, view_mask)

            # x0-loss (what we actually trained on)
            mse_x0 = float(F.mse_loss(x0_pred_tok, x0_tok))

            # implied eps under the same model: derive eps_pred from x0_pred
            # x_t = sqrt(a) x0 + sqrt(1-a) eps  =>  eps = (x_t - sqrt(a) x0) / sqrt(1-a)
            a = sched.alpha_bar[t]
            eps_pred = (xt_tok - a.sqrt() * x0_pred_tok) / (1 - a).sqrt().clamp_min(1e-8)
            mse_eps = float(F.mse_loss(eps_pred, noise))

            print(f"  {t:>5d}  {float(a):>10.4f}  {mse_x0:>10.5f}  {mse_eps:>16.5f}")
            rows.append((t, float(a), mse_x0, mse_eps))

    print()
    # interpretation
    losses = [r[2] for r in rows]
    print(f"[diag4] x0-loss across t:")
    print(f"  min: {min(losses):.5f}   max: {max(losses):.5f}")
    print(f"  ratio (max/min): {max(losses)/max(min(losses), 1e-9):.2f}x")
    if max(losses) / max(min(losses), 1e-9) > 3:
        print(f"  -> highly non-uniform across t — likely a target-mismatch issue")
        # find which end is worse
        early = sum(losses[:len(losses)//2]) / (len(losses)//2)
        late = sum(losses[len(losses)//2:]) / (len(losses)-len(losses)//2)
        if late > early * 1.5:
            print(f"  -> loss is larger at HIGH t (late timesteps, more noise).")
            print(f"     This is the classic x0-prediction failure: hard to recover")
            print(f"     x0 from near-pure-noise. eps-prediction would likely improve")
            print(f"     this regime substantially.")
        elif early > late * 1.5:
            print(f"  -> loss is larger at LOW t (early timesteps, less noise).")
            print(f"     The model cannot fine-tune near-clean predictions.")
            print(f"     Suggests the target manifold has structure DiT can't fit.")
    else:
        print(f"  -> roughly uniform — switching prediction target unlikely to help much.")
    print()
    print(f"[diag4] eps-loss (implied from x0 model):")
    eps_losses = [r[3] for r in rows]
    print(f"  min: {min(eps_losses):.5f}   max: {max(eps_losses):.5f}")
    print(f"  -> if eps-loss were the training objective, this is what we'd see")
    print(f"     if we just reinterpreted the x0-trained outputs.")


if __name__ == "__main__":
    main()
