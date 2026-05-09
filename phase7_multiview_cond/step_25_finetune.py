"""Phase7 finetune: resume from current checkpoint with 10x lower LR.

Why: training plateaued around EMA=0.20 with cosine LR decaying slowly. Manual
LR drop should let the optimizer settle into a sharper minimum.

Loads from DIT_CKPT_PATH, runs FT_STEPS more steps with peak LR = lr / 10.
Saves back to DIT_CKPT_PATH (overwrites) — but also keeps a sidecar copy of
the pre-finetune state at DIT_CKPT_PATH.with_suffix('.pre_ft.pt') so you can
revert if finetune makes things worse.

Run:
    cd /workspace/hypernet
    # First, stop the running step_20_train (Ctrl+C in its terminal)
    python -m phase7_multiview_cond.step_25_finetune
"""
from __future__ import annotations

import math
import shutil
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .configs import CFG, NORM_STATS_PATH, DIT_CKPT_PATH, PHASE7_DIR
from .dataset import Phase7Dataset, collate_pad_views, flat_to_tokens
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose


# ---- finetune-specific overrides ----
FT_STEPS = 5_000
FT_LR_FACTOR = 0.1                     # peak LR = base / 10
FT_WARMUP = 200                        # short warmup since we already converged-ish


def lr_schedule(step: int, warmup: int, total: int, peak_lr: float) -> float:
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


def main():
    cfg = CFG
    device = cfg.device

    if not DIT_CKPT_PATH.exists():
        raise SystemExit(f"missing checkpoint at {DIT_CKPT_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.train.seed + 1)

    # ---- backup pre-finetune checkpoint so we can compare / revert ----
    backup = DIT_CKPT_PATH.with_suffix(".pre_ft.pt")
    if not backup.exists():
        shutil.copy(DIT_CKPT_PATH, backup)
        print(f"[ft] backed up pre-finetune checkpoint to {backup}")
    else:
        print(f"[ft] backup already exists at {backup} (not overwriting)")

    # ---- model ----
    model = build_dit(cfg).to(device)
    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    print(f"[ft] resumed from step {blob['step']}, ema={blob['loss_ema']:.5f}")

    # ---- diffusion ----
    sched = DiffusionSchedule(
        num_train_timesteps=cfg.diffusion.num_train_timesteps,
        schedule=cfg.diffusion.schedule, device=device,
    )

    # ---- dataset (same as base) ----
    dataset = Phase7Dataset(
        length=FT_STEPS * cfg.train.batch_size,
        K_min=cfg.train.K_min, K_max=cfg.train.K_max,
    )
    loader = DataLoader(
        dataset, batch_size=cfg.train.batch_size,
        shuffle=False, num_workers=2, pin_memory=True, drop_last=True,
        collate_fn=partial(collate_pad_views, K_max=cfg.train.K_max),
    )

    # ---- optimizer with reduced LR ----
    peak_lr = cfg.train.lr * FT_LR_FACTOR
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr,
                             weight_decay=cfg.train.weight_decay,
                             betas=(0.9, 0.95))
    print(f"[ft] peak LR = {peak_lr:.2e}  steps = {FT_STEPS}  "
          f"warmup = {FT_WARMUP}")

    # ---- training loop ----
    cfg_drop = cfg.train.cfg_dropout_p
    pose_drop = cfg.train.pose_dropout_p
    K_max = cfg.train.K_max
    bf16 = (device == "cuda")
    scaler_dtype = torch.bfloat16 if bf16 else torch.float32

    step = 0
    loss_ema = blob["loss_ema"]
    t0 = time.time()

    for batch in loader:
        if step >= FT_STEPS:
            break
        weights_norm = batch["weights_norm"].to(device, non_blocking=True)
        view_feats   = batch["view_feats"].to(device, non_blocking=True)
        view_poses   = batch["view_poses"].to(device, non_blocking=True)
        view_mask    = batch["view_mask"].to(device, non_blocking=True)
        B = weights_norm.shape[0]

        x0 = flat_to_tokens(weights_norm)
        az = view_poses[..., 0]
        el = view_poses[..., 1]
        pose_emb = encode_pose(az, el)

        if pose_drop > 0:
            pose_drop_mask = (torch.rand(B, device=device) < pose_drop)
            if pose_drop_mask.any():
                null = model.null_pose.expand(B, K_max, -1)
                pose_emb = torch.where(
                    pose_drop_mask.view(B, 1, 1), null, pose_emb
                )

        view_tokens = model.make_view_tokens(view_feats, pose_emb)

        if cfg_drop > 0:
            cfg_mask = (torch.rand(B, device=device) < cfg_drop)
            if cfg_mask.any():
                vm = view_mask.clone()
                vm[cfg_mask] = False
                view_mask = vm

        t = torch.randint(0, sched.T, (B,), device=device)
        noise = torch.randn_like(x0)
        x_t = sched.q_sample(x0, t, noise)

        lr_now = lr_schedule(step, FT_WARMUP, FT_STEPS, peak_lr)
        set_lr(opt, lr_now)

        with torch.autocast(device_type="cuda" if bf16 else "cpu",
                            dtype=scaler_dtype, enabled=bf16):
            x0_pred = model(x_t, t, view_tokens, view_mask)
            loss = F.mse_loss(x0_pred, x0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()

        v = loss.item()
        loss_ema = 0.95 * loss_ema + 0.05 * v

        if step % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / max(1, step + 1) * (FT_STEPS - step - 1)
            print(f"[ft] step {step:5d}/{FT_STEPS}  "
                  f"loss={v:.5f}  ema={loss_ema:.5f}  "
                  f"lr={lr_now:.2e}  elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m")
        step += 1

    # ---- save (overwrites DIT_CKPT_PATH) ----
    torch.save({
        "state_dict": model.state_dict(),
        "step": blob["step"] + step,
        "loss_ema": loss_ema,
        "config": blob["config"],
        "diffusion_config": blob["diffusion_config"],
        "K_max": blob.get("K_max", 8),
        "finetuned_from_step": blob["step"],
        "finetune_lr": peak_lr,
    }, DIT_CKPT_PATH)
    print(f"[ft] done. ema={loss_ema:.5f}  -> {DIT_CKPT_PATH}")
    print(f"[ft] pre-finetune backup at: {backup}")


if __name__ == "__main__":
    main()
