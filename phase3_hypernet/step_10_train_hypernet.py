"""
Phase 3 step 10: train hypernet + per-shape latents WITH INPUT JITTER.

Change from previous version: each training step adds Gaussian noise
to the latent before passing through hypernet. This forces the hypernet
to be smooth in a neighborhood around each training latent, creating
valid regions for downstream diffusion to sample from.

  z_i_jittered = z_i + epsilon, epsilon ~ N(0, sigma^2 I)
  loss = MSE(H(z_i_jittered), target_delta_i)

Key parameter: cfg.train.latent_jitter_sigma. 0.05 is a starting point.
Too large -> hypernet can't memorize; too small -> no smoothing effect.

Run:
    cd /workspace/hypernet
    python -m phase3_hypernet.step_10_train_hypernet
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, ANCHOR_PATH, SHAPES_DIR, HYPERNET_CKPT_PATH, PHASE3_DIR
from .hypernet import Hypernet, LatentBank

sys.path.insert(0, "/workspace/hypernet")
from phase1_pershape.siren_sdf import (  # noqa: E402
    make_shape_siren, unflatten_to_state_dict,
)


def list_available_obj_ids(max_id: int = 1000) -> list[int]:
    found = []
    for o in range(max_id):
        if (SHAPES_DIR / f"obj_{o:04d}_shape.pt").exists():
            found.append(o)
    return found


def load_shape_state_dict(obj_id: int, anchor_template: dict, device: str) -> dict:
    blob = torch.load(SHAPES_DIR / f"obj_{obj_id:04d}_shape.pt",
                      map_location=device, weights_only=False)
    return unflatten_to_state_dict(blob["weights"].to(device), anchor_template)


def lr_schedule(step: int, warmup: int, total: int,
                peak_lr: float, floor_frac: float = 0.1) -> float:
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (floor_frac + (1 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def main():
    cfg = CFG
    device = cfg.device
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    if not ANCHOR_PATH.exists():
        raise SystemExit(f"Anchor missing at {ANCHOR_PATH}.")
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}
    print(f"[hyper] loaded anchor (mse={anchor_blob['anchor_mse']:.2e})")

    obj_ids = list_available_obj_ids()
    if cfg.train.n_objects != -1:
        obj_ids = obj_ids[:cfg.train.n_objects]
    n_shapes = len(obj_ids)
    print(f"[hyper] {n_shapes} shapes available")

    print(f"[hyper] computing per-shape weight deltas vs anchor")
    targets = {k: [] for k in anchor_state}
    for o in obj_ids:
        sd = load_shape_state_dict(o, anchor_state, device)
        for k in anchor_state:
            targets[k].append(sd[k] - anchor_state[k])
    targets = {k: torch.stack(v, dim=0) for k, v in targets.items()}
    for k, v in targets.items():
        print(f"  {k}: shape {tuple(v.shape)}, "
              f"|delta| mean={v.abs().mean().item():.2e} max={v.abs().max().item():.2e}")

    param_shapes = {k: v.shape[1:] for k, v in targets.items()}
    hyp = Hypernet(
        latent_dim=cfg.hypernet.latent_dim,
        param_shapes=param_shapes,
        trunk_hidden=cfg.hypernet.trunk_hidden,
        trunk_layers=cfg.hypernet.trunk_layers,
        head_hidden=cfg.hypernet.head_hidden,
        head_layers=cfg.hypernet.head_layers,
        head_final_init_scale=cfg.hypernet.head_final_init_scale,
    ).to(device)
    n_hyp_params = hyp.n_params()
    print(f"[hyper] hypernet params: {n_hyp_params:,} ({n_hyp_params/1e6:.1f}M)")

    latents = LatentBank(n_shapes, cfg.hypernet.latent_dim).to(device)
    print(f"[hyper] latent bank: {n_shapes} x {cfg.hypernet.latent_dim}")

    opt = torch.optim.AdamW([
        {"params": hyp.parameters(), "lr": cfg.train.lr_hypernet, "name": "hyp"},
        {"params": latents.parameters(), "lr": cfg.train.lr_latents, "name": "lat"},
    ], betas=(0.9, 0.95), weight_decay=cfg.train.weight_decay)

    jitter_sigma = getattr(cfg.train, "latent_jitter_sigma", 0.05)
    print(f"[hyper] training {cfg.train.steps} steps, batch={cfg.train.batch_size}, "
          f"lr_hyp={cfg.train.lr_hypernet}, lr_lat={cfg.train.lr_latents}, "
          f"jitter_sigma={jitter_sigma}")

    use_amp = False
    amp_dtype = torch.bfloat16

    t0 = time.time()
    loss_ema = None
    ema_decay = cfg.train.ema_decay

    for step in range(cfg.train.steps):
        idx = torch.randint(0, n_shapes, (cfg.train.batch_size,), device=device)
        z = latents(idx)                                         # (B, latent_dim)

        # === INPUT JITTER === Add Gaussian noise to latents before hypernet
        # Forces hypernet to decode H(z + epsilon) ≈ H(z), creating smooth
        # neighborhoods around each training latent.
        if jitter_sigma > 0:
            z_jittered = z + torch.randn_like(z) * jitter_sigma
        else:
            z_jittered = z

        tgt = {k: v[idx] for k, v in targets.items()}

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                pred = hyp(z_jittered)
                loss = sum(F.mse_loss(pred[k], tgt[k]) for k in tgt) / len(tgt)
        else:
            pred = hyp(z_jittered)
            loss = sum(F.mse_loss(pred[k], tgt[k]) for k in tgt) / len(tgt)

        lr_hyp = lr_schedule(step, cfg.train.warmup_steps, cfg.train.steps,
                             cfg.train.lr_hypernet, cfg.train.lr_floor_frac)
        lr_lat = lr_schedule(step, cfg.train.warmup_steps, cfg.train.steps,
                             cfg.train.lr_latents, cfg.train.lr_floor_frac)
        for g in opt.param_groups:
            if g["name"] == "hyp":
                g["lr"] = lr_hyp
            elif g["name"] == "lat":
                g["lr"] = lr_lat

        opt.zero_grad()
        loss.backward()
        if cfg.train.grad_clip:
            torch.nn.utils.clip_grad_norm_(
                list(hyp.parameters()) + list(latents.parameters()),
                cfg.train.grad_clip,
            )
        opt.step()

        recon_val = float(loss.item())
        loss_ema = recon_val if loss_ema is None \
            else ema_decay * loss_ema + (1 - ema_decay) * recon_val

        if (step + 1) % cfg.train.log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (cfg.train.steps - step - 1)
            print(f"  step {step+1:>6d}/{cfg.train.steps}  "
                  f"recon={recon_val:.6e}  ema={loss_ema:.6e}  "
                  f"lr_hyp={lr_hyp:.2e}  {elapsed:.0f}s  eta {eta:.0f}s")

        if (step + 1) % cfg.train.save_every == 0:
            torch.save(dict(
                hypernet_state=hyp.state_dict(),
                latents=latents.state_dict(),
                obj_ids=obj_ids,
                step=step + 1,
                loss_ema=loss_ema,
                jitter_sigma=jitter_sigma,
                config=dict(
                    latent_dim=cfg.hypernet.latent_dim,
                    trunk_hidden=cfg.hypernet.trunk_hidden,
                    trunk_layers=cfg.hypernet.trunk_layers,
                    head_hidden=cfg.hypernet.head_hidden,
                    head_layers=cfg.hypernet.head_layers,
                    head_final_init_scale=cfg.hypernet.head_final_init_scale,
                ),
                param_shapes={k: list(v) for k, v in param_shapes.items()},
            ), HYPERNET_CKPT_PATH)
            print(f"  [ckpt] saved at step {step+1} -> {HYPERNET_CKPT_PATH}")

    torch.save(dict(
        hypernet_state=hyp.state_dict(),
        latents=latents.state_dict(),
        obj_ids=obj_ids,
        step=cfg.train.steps,
        loss_ema=loss_ema,
        jitter_sigma=jitter_sigma,
        config=dict(
            latent_dim=cfg.hypernet.latent_dim,
            trunk_hidden=cfg.hypernet.trunk_hidden,
            trunk_layers=cfg.hypernet.trunk_layers,
            head_hidden=cfg.hypernet.head_hidden,
            head_layers=cfg.hypernet.head_layers,
            head_final_init_scale=cfg.hypernet.head_final_init_scale,
        ),
        param_shapes={k: list(v) for k, v in param_shapes.items()},
    ), HYPERNET_CKPT_PATH)
    total = time.time() - t0
    print(f"[hyper] done in {total:.0f}s ({total/60:.1f} min). EMA: {loss_ema:.6e}")
    print(f"[hyper] saved -> {HYPERNET_CKPT_PATH}")


if __name__ == "__main__":
    main()
