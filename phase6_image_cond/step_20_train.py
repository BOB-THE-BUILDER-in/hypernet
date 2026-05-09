"""Phase 6 step 20: train image-conditioned DDPM DiT.

Loss: MSE between predicted x_0 and ground-truth x_0.
Conditioning: DINOv2 image features, with classifier-free guidance dropout.

Run:
    cd /workspace/hypernet
    python -m phase6_image_cond.step_20_train
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .configs import CFG, NORM_STATS_PATH, DIT_CKPT_PATH, PHASE6_DIR
from .dataset import Phase6Dataset, flat_to_tokens, load_norm_stats
from .dit import build_dit
from .diffusion import DiffusionSchedule


def lr_schedule(step: int, warmup: int, total: int, peak_lr: float) -> float:
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


def main():
    cfg = CFG
    device = cfg.device
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.train.seed)

    if not NORM_STATS_PATH.exists():
        raise SystemExit(f"missing norm stats at {NORM_STATS_PATH}. "
                         f"Run phase6_image_cond.step_10_compute_norm_stats first.")

    # dataset / loader
    dataset = Phase6Dataset(length=cfg.train.steps * cfg.train.batch_size,
                            normalize_weights=True)
    loader = DataLoader(
        dataset, batch_size=cfg.train.batch_size,
        shuffle=False, num_workers=2, pin_memory=True, drop_last=True,
    )

    # model
    model = build_dit(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] DiT params: {n_params:,}")

    # diffusion schedule
    sched = DiffusionSchedule(
        num_train_timesteps=cfg.diffusion.num_train_timesteps,
        schedule=cfg.diffusion.schedule,
        device=device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                             weight_decay=cfg.train.weight_decay,
                             betas=(0.9, 0.95))

    step = 0
    loss_ema = 1.0
    t0 = time.time()
    grad_clip = cfg.train.grad_clip
    cfg_drop = cfg.train.cfg_dropout_p
    bf16 = (device == "cuda")
    scaler_dtype = torch.bfloat16 if bf16 else torch.float32

    print(f"[train] starting {cfg.train.steps} steps, "
          f"batch={cfg.train.batch_size}, lr={cfg.train.lr}, "
          f"cfg_dropout_p={cfg_drop}")

    for batch in loader:
        if step >= cfg.train.steps:
            break

        weights_norm = batch["weights_norm"].to(device, non_blocking=True)  # (B, 54785)
        image_feat   = batch["image_feat"].to(device, non_blocking=True)    # (B, 768)
        B = weights_norm.shape[0]

        # tokenize
        x0 = flat_to_tokens(weights_norm)              # (B, N_TOKENS, TOKEN_DIM)

        # CFG dropout: replace cond with zero vector for some samples
        if cfg_drop > 0:
            mask = (torch.rand(B, device=device) < cfg_drop).float().unsqueeze(-1)
            image_feat = image_feat * (1 - mask)        # zero where mask=1

        # sample timestep, noise
        t = torch.randint(0, sched.T, (B,), device=device)
        noise = torch.randn_like(x0)
        x_t = sched.q_sample(x0, t, noise)

        # learn rate schedule
        lr_now = lr_schedule(step, cfg.train.warmup_steps,
                             cfg.train.steps, cfg.train.lr)
        set_lr(opt, lr_now)

        # forward + loss (predict x_0)
        with torch.autocast(device_type="cuda" if bf16 else "cpu",
                            dtype=scaler_dtype, enabled=bf16):
            x0_pred = model(x_t, t, image_feat)
            loss = F.mse_loss(x0_pred, x0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        loss_v = loss.item()
        loss_ema = 0.95 * loss_ema + 0.05 * loss_v if step > 0 else loss_v

        if step % cfg.train.log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / max(1, step + 1) * (cfg.train.steps - step - 1)
            print(f"[train] step {step:6d}/{cfg.train.steps}  "
                  f"loss={loss_v:.5f}  ema={loss_ema:.5f}  "
                  f"lr={lr_now:.2e}  "
                  f"elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m")

        if step > 0 and step % cfg.train.save_every == 0:
            torch.save({
                "state_dict": model.state_dict(),
                "step": step,
                "loss_ema": loss_ema,
                "config": {
                    "token_in_dim": cfg.dit.token_in_dim,
                    "n_tokens": cfg.dit.n_tokens,
                    "image_feature_dim": cfg.dit.image_feature_dim,
                    "d_model": cfg.dit.d_model,
                    "n_layers": cfg.dit.n_layers,
                    "n_heads": cfg.dit.n_heads,
                    "mlp_ratio": cfg.dit.mlp_ratio,
                    "dropout": cfg.dit.dropout,
                },
                "diffusion_config": {
                    "num_train_timesteps": cfg.diffusion.num_train_timesteps,
                    "schedule": cfg.diffusion.schedule,
                    "prediction_target": cfg.diffusion.prediction_target,
                },
            }, DIT_CKPT_PATH)
            print(f"[train] saved checkpoint @ step {step}")

        step += 1

    # final save
    torch.save({
        "state_dict": model.state_dict(),
        "step": step,
        "loss_ema": loss_ema,
        "config": {
            "token_in_dim": cfg.dit.token_in_dim,
            "n_tokens": cfg.dit.n_tokens,
            "image_feature_dim": cfg.dit.image_feature_dim,
            "d_model": cfg.dit.d_model,
            "n_layers": cfg.dit.n_layers,
            "n_heads": cfg.dit.n_heads,
            "mlp_ratio": cfg.dit.mlp_ratio,
            "dropout": cfg.dit.dropout,
        },
        "diffusion_config": {
            "num_train_timesteps": cfg.diffusion.num_train_timesteps,
            "schedule": cfg.diffusion.schedule,
            "prediction_target": cfg.diffusion.prediction_target,
        },
    }, DIT_CKPT_PATH)
    print(f"[train] done. final loss_ema={loss_ema:.5f}  -> {DIT_CKPT_PATH}")


if __name__ == "__main__":
    main()
