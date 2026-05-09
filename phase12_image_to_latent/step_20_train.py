"""Phase 12 trainer: image-conditioned DiT predicts 64-dim latent.

x_0 prediction objective. Variable K in [1, 8] views per sample.
After training, latents come out STANDARDIZED (zero-mean unit-variance
across the training set). Inference de-standardizes before passing to
the phase11 decoder.

Run:
    cd /workspace/hypernet
    python -m phase12_image_to_latent.step_20_train
"""
from __future__ import annotations

import math
import time
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .configs import (
    CFG, PHASE12_DIR, DIT_CKPT_PATH, LATENT_STATS_PATH,
)
from .dataset import Phase12Dataset, collate_pad_views
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose


def lr_schedule(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def save_ckpt(path, cfg, model, step, loss_ema):
    torch.save({
        "state_dict": model.state_dict(),
        "step": step,
        "loss_ema": loss_ema,
        "config": {
            "latent_dim": cfg.dit.latent_dim,
            "d_model": cfg.dit.d_model,
            "n_layers": cfg.dit.n_layers,
            "n_heads": cfg.dit.n_heads,
            "mlp_ratio": cfg.dit.mlp_ratio,
            "dropout": cfg.dit.dropout,
            "image_feature_dim": cfg.dit.image_feature_dim,
            "pose_embed_dim": cfg.dit.pose_embed_dim,
        },
        "diffusion_config": {
            "num_train_timesteps": cfg.diffusion.num_train_timesteps,
            "schedule": cfg.diffusion.schedule,
            "prediction_target": cfg.diffusion.prediction_target,
        },
        "K_max": cfg.train.K_max,
    }, path)


def main():
    cfg = CFG
    device = cfg.device
    PHASE12_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.train.seed)

    # ---- dataset (also computes & saves latent stats first time) ----
    dataset = Phase12Dataset(
        length=cfg.train.steps * cfg.train.batch_size,
        K_min=cfg.train.K_min, K_max=cfg.train.K_max,
        stats_save_path=LATENT_STATS_PATH,
    )
    loader = DataLoader(
        dataset, batch_size=cfg.train.batch_size,
        shuffle=False, num_workers=2, pin_memory=True, drop_last=True,
        collate_fn=partial(collate_pad_views, K_max=cfg.train.K_max),
    )

    model = build_dit(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] DiT params: {n_params:,}")

    sched = DiffusionSchedule(
        num_train_timesteps=cfg.diffusion.num_train_timesteps,
        schedule=cfg.diffusion.schedule, device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                             weight_decay=cfg.train.weight_decay,
                             betas=(0.9, 0.95))

    cfg_drop = cfg.train.cfg_dropout_p
    pose_drop = cfg.train.pose_dropout_p
    K_max = cfg.train.K_max
    bf16 = (device == "cuda")
    scaler_dtype = torch.bfloat16 if bf16 else torch.float32

    step = 0
    loss_ema = 1.0
    t0 = time.time()

    print(f"[train] {cfg.train.steps} steps, batch={cfg.train.batch_size}, "
          f"K=[{cfg.train.K_min},{cfg.train.K_max}]")
    print(f"[train] cfg_drop={cfg_drop}, pose_drop={pose_drop}")

    for batch in loader:
        if step >= cfg.train.steps:
            break
        latent_norm = batch["latent_norm"].to(device, non_blocking=True)
        view_feats  = batch["view_feats"].to(device, non_blocking=True)
        view_poses  = batch["view_poses"].to(device, non_blocking=True)
        view_mask   = batch["view_mask"].to(device, non_blocking=True)
        B = latent_norm.shape[0]

        x0 = latent_norm                                        # (B, latent_dim)

        az = view_poses[..., 0]
        el = view_poses[..., 1]
        pose_emb = encode_pose(az, el)

        if pose_drop > 0:
            pdmask = (torch.rand(B, device=device) < pose_drop)
            if pdmask.any():
                null = model.null_pose.expand(B, K_max, -1)
                pose_emb = torch.where(pdmask.view(B, 1, 1), null, pose_emb)

        view_tokens = model.make_view_tokens(view_feats, pose_emb)

        if cfg_drop > 0:
            cmask = (torch.rand(B, device=device) < cfg_drop)
            if cmask.any():
                vm = view_mask.clone()
                vm[cmask] = False
                view_mask = vm

        t = torch.randint(0, sched.T, (B,), device=device)
        noise = torch.randn_like(x0)
        x_t = sched.q_sample(x0, t, noise)

        lr_now = lr_schedule(step, cfg.train.warmup_steps,
                             cfg.train.steps, cfg.train.lr)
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
        loss_ema = 0.95 * loss_ema + 0.05 * v if step > 0 else v

        if step % cfg.train.log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / max(1, step + 1) * (cfg.train.steps - step - 1)
            print(f"[train] step {step:6d}/{cfg.train.steps}  "
                  f"loss={v:.6f}  ema={loss_ema:.6f}  "
                  f"lr={lr_now:.2e}  elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m")

        if step > 0 and step % cfg.train.save_every == 0:
            save_ckpt(DIT_CKPT_PATH, cfg, model, step, loss_ema)
            print(f"[train] saved checkpoint @ step {step}")

        step += 1

    save_ckpt(DIT_CKPT_PATH, cfg, model, step, loss_ema)
    print(f"[train] done. ema={loss_ema:.6f}  -> {DIT_CKPT_PATH}")


if __name__ == "__main__":
    main()
