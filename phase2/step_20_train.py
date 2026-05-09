"""
Phase 2 step 20: train DDPM DiT with Gemini-suggested fixes.

Changes from prior version:
  1. Predicts noise (eps) instead of x_0 by default. eps has cleaner per-step
     gradients on the high-frequency components — addresses long-tail plateau.
  2. LR cosine decays to 30% of peak (was 10%). Late training keeps making
     real updates instead of crawling.
  3. Loss EMA uses 0.999 (was 0.99). Reflects late-training improvements
     more responsively in the printed value.
  4. Total steps 30K (was 10K). Diffusion models gain a lot in 10K-30K range.

Run:
    cd /workspace/hypernet
    python -m phase2.step_20_train
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, NORM_STATS_PATH, DIT_CKPT_PATH, PHASE2_DIR
from .dataset import ShapeDataset, load_norm_stats, list_available_obj_ids
from .dit import ShapeDiT
from .diffusion import DiffusionSchedule


def lr_schedule(step: int, warmup: int, total: int,
                peak_lr: float, floor_frac: float) -> float:
    """Cosine schedule from peak_lr down to floor_frac * peak_lr."""
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (floor_frac + (1 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


def main():
    cfg = CFG
    device = cfg.device
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if not NORM_STATS_PATH.exists():
        raise SystemExit(f"Norm stats missing at {NORM_STATS_PATH}.")

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    print(f"[train] loading shapes and norm stats")
    mean, std = load_norm_stats()
    cfg_n = cfg.train.n_objects
    obj_ids = None if cfg_n == -1 else list(range(cfg_n))
    ds = ShapeDataset(obj_ids, mean, std)
    print(f"[train] dataset: {len(ds)} shapes, "
          f"each ({ds.cache[0][0].shape[0]}, {ds.cache[0][0].shape[1]})")

    all_x_gpu = torch.stack([ds[i]["x"] for i in range(len(ds))], dim=0).to(device)
    print(f"[train] dataset on device: {tuple(all_x_gpu.shape)} {all_x_gpu.dtype}")

    schedule = DiffusionSchedule(cfg.diffusion.num_train_timesteps, device)
    pred_target = cfg.diffusion.prediction_target
    print(f"[train] diffusion: T={cfg.diffusion.num_train_timesteps} cosine, "
          f"predicting {pred_target}")

    print(f"[train] building DiT (d_model={cfg.dit.d_model}, "
          f"layers={cfg.dit.n_layers}, heads={cfg.dit.n_heads}, "
          f"tokens={cfg.dit.n_tokens}, token_dim={cfg.dit.token_in_dim})")
    model = ShapeDiT(
        token_in_dim=cfg.dit.token_in_dim,
        n_tokens=cfg.dit.n_tokens,
        d_model=cfg.dit.d_model,
        n_layers=cfg.dit.n_layers,
        n_heads=cfg.dit.n_heads,
        mlp_ratio=cfg.dit.mlp_ratio,
        dropout=cfg.dit.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] DiT params: {n_params:,} ({n_params/1e6:.1f}M)")

    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay,
                            betas=(0.9, 0.95))

    use_amp = True
    amp_dtype = torch.bfloat16
    print(f"[train] training {cfg.train.steps} steps batch={cfg.train.batch_size} "
          f"amp={use_amp}({amp_dtype}) "
          f"lr_floor_frac={cfg.train.lr_floor_frac} ema_decay={cfg.train.ema_decay}")

    t0 = time.time()
    loss_ema = None
    ema_decay = cfg.train.ema_decay
    for step in range(cfg.train.steps):
        idx = torch.randint(0, len(ds), (cfg.train.batch_size,), device=device)
        x_0 = all_x_gpu[idx]                                       # (B, 8, 3128)

        B = x_0.shape[0]
        t = torch.randint(0, schedule.T, (B,), device=device)
        x_t, noise = schedule.q_sample(x_0, t)
        t_norm = schedule.t_to_normalized(t)

        # determine target based on prediction_target
        if pred_target == "eps":
            target = noise
        elif pred_target == "x_0":
            target = x_0
        else:
            raise ValueError(f"unknown prediction_target: {pred_target}")

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                pred = model(x_t, t_norm)
                loss = F.mse_loss(pred, target)
        else:
            pred = model(x_t, t_norm)
            loss = F.mse_loss(pred, target)

        lr = lr_schedule(step, cfg.train.warmup_steps, cfg.train.steps,
                         cfg.train.lr, cfg.train.lr_floor_frac)
        set_lr(opt, lr)
        opt.zero_grad()
        loss.backward()
        if cfg.train.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()

        loss_val = float(loss.item())
        loss_ema = loss_val if loss_ema is None \
            else ema_decay * loss_ema + (1 - ema_decay) * loss_val
        if (step + 1) % cfg.train.log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (cfg.train.steps - step - 1)
            print(f"  step {step+1:>6d}/{cfg.train.steps}  "
                  f"loss={loss_val:.5f}  ema={loss_ema:.5f}  "
                  f"lr={lr:.2e}  {elapsed:.0f}s elapsed  eta {eta:.0f}s")

        if (step + 1) % cfg.train.save_every == 0:
            torch.save(dict(
                state_dict=model.state_dict(),
                step=step + 1,
                loss_ema=loss_ema,
                config=dict(
                    d_model=cfg.dit.d_model, n_layers=cfg.dit.n_layers,
                    n_heads=cfg.dit.n_heads, token_in_dim=cfg.dit.token_in_dim,
                    n_tokens=cfg.dit.n_tokens, mlp_ratio=cfg.dit.mlp_ratio,
                ),
                diffusion_config=dict(
                    num_train_timesteps=cfg.diffusion.num_train_timesteps,
                    schedule=cfg.diffusion.schedule,
                    prediction_target=pred_target,
                ),
            ), DIT_CKPT_PATH)
            print(f"  [ckpt] saved at step {step+1} -> {DIT_CKPT_PATH}")

    torch.save(dict(
        state_dict=model.state_dict(),
        step=cfg.train.steps,
        loss_ema=loss_ema,
        config=dict(
            d_model=cfg.dit.d_model, n_layers=cfg.dit.n_layers,
            n_heads=cfg.dit.n_heads, token_in_dim=cfg.dit.token_in_dim,
            n_tokens=cfg.dit.n_tokens, mlp_ratio=cfg.dit.mlp_ratio,
        ),
        diffusion_config=dict(
            num_train_timesteps=cfg.diffusion.num_train_timesteps,
            schedule=cfg.diffusion.schedule,
            prediction_target=pred_target,
        ),
    ), DIT_CKPT_PATH)
    total = time.time() - t0
    print(f"[train] done in {total:.0f}s ({total/60:.1f} min). "
          f"Final loss EMA: {loss_ema:.5f}")
    print(f"[train] saved -> {DIT_CKPT_PATH}")


if __name__ == "__main__":
    main()
