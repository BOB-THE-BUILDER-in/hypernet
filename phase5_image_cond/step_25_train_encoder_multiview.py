"""
Phase 5 step 25: train encoder on MULTIVIEW images for view-invariance.

Same architecture as step_20 (DINOv2-small frozen + projection MLP), but training
now sees all 64 views per shape. The encoder must output the same z_i regardless
of which view it sees -> learns view-invariant shape representation.

Loss: MSE(encoder(image_v_of_i), z_i)  for random (i, v) pairs

Run:
    cd /workspace/hypernet
    python -m phase5_image_cond.step_25_train_encoder_multiview
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase3_hypernet.configs import HYPERNET_CKPT_PATH  # noqa: E402
from phase5_image_cond.step_20_train_encoder import ImageEncoder  # noqa: E402

PHASE5_DIR = PROJECT_ROOT / "phase5_results"
MULTIVIEW_DIR = PHASE5_DIR / "multiview"
ENCODER_MV_CKPT_PATH = PHASE5_DIR / "encoder_multiview.pt"

N_VIEWS = 64
IMG_RES = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image_as_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((IMG_RES, IMG_RES))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).float()


def load_all_images(obj_ids: list[int], device: str
                    ) -> tuple[torch.Tensor, list[int], list[int]]:
    """Load every (obj_id, view_idx) image. Returns:
       - images: (N, 3, 224, 224) float32 on CPU (will move batches to GPU)
       - obj_idx_for_each: per-image index into obj_ids list
       - view_idx_for_each: per-image view number
    """
    images, obj_idx_list, view_idx_list = [], [], []
    n_missing = 0
    for i, obj_id in enumerate(obj_ids):
        for v in range(N_VIEWS):
            p = MULTIVIEW_DIR / f"obj_{obj_id:04d}_view_{v:02d}.png"
            if not p.exists():
                n_missing += 1
                continue
            images.append(load_image_as_tensor(p))
            obj_idx_list.append(i)
            view_idx_list.append(v)
    images = torch.stack(images, dim=0)
    print(f"[mv-enc] loaded {images.shape[0]} images "
          f"({n_missing} missing) shape {tuple(images.shape)}")
    return images, obj_idx_list, view_idx_list


def main():
    device = "cuda"
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    # ---- load latents ----
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    z_train = blob["latents"]["z"].to(device)
    obj_ids = blob["obj_ids"]
    print(f"[mv-enc] loaded {len(obj_ids)} latents of dim {z_train.shape[1]}")
    print(f"[mv-enc] target z stats: ||z|| mean={z_train.norm(dim=-1).mean().item():.3f}, "
          f"per-dim std={z_train.std().item():.4f}")

    # ---- load all images ----
    print(f"[mv-enc] scanning {MULTIVIEW_DIR}")
    images, obj_idx_list, view_idx_list = load_all_images(obj_ids, device)
    n_total = images.shape[0]
    obj_idx_tensor = torch.tensor(obj_idx_list, dtype=torch.long, device=device)

    # keep images on CPU; move batches to GPU at sampling time to save VRAM
    images_cpu = images.contiguous()
    print(f"[mv-enc] images stored on CPU: {images_cpu.element_size() * images_cpu.numel() / 1e9:.2f} GB")

    # ---- model ----
    encoder = ImageEncoder(latent_dim=z_train.shape[1]).to(device)
    n_params_train = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    n_params_total = sum(p.numel() for p in encoder.parameters())
    print(f"[mv-enc] params trainable: {n_params_train:,} / total {n_params_total:,}")

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, encoder.parameters()),
                            lr=1e-3, betas=(0.9, 0.95))

    # ---- training ----
    batch_size = 32
    steps = 15_000          # 64x more data than canonical, run 3x more steps
    log_every = 200
    base_lr = 1e-3

    print(f"[mv-enc] training {steps} steps, batch={batch_size}, lr={base_lr}")
    t0 = time.time()
    loss_ema = None

    for step in range(steps):
        sample = torch.randint(0, n_total, (batch_size,), device=device)
        x = images_cpu[sample.cpu()].to(device, non_blocking=True)
        z_tgt = z_train[obj_idx_tensor[sample]]

        z_pred = encoder(x)
        loss = F.mse_loss(z_pred, z_tgt)

        progress = step / steps
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = base_lr * lr_scale

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

        loss_val = float(loss.item())
        loss_ema = loss_val if loss_ema is None else 0.999 * loss_ema + 0.001 * loss_val
        if (step + 1) % log_every == 0:
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (steps - step - 1)
            print(f"  step {step+1:>5d}/{steps}  loss={loss_val:.4f}  ema={loss_ema:.4f}  "
                  f"lr={base_lr*lr_scale:.2e}  {elapsed:.0f}s  eta {eta:.0f}s")

    torch.save(dict(
        state_dict=encoder.state_dict(),
        step=steps,
        loss_ema=loss_ema,
        valid_obj_ids=obj_ids,
        config=dict(latent_dim=z_train.shape[1], backbone="dinov2_vits14"),
        training=dict(mode="multiview", n_views=N_VIEWS, n_images=n_total),
    ), ENCODER_MV_CKPT_PATH)
    total = time.time() - t0
    print(f"[mv-enc] done in {total:.0f}s ({total/60:.1f} min). EMA: {loss_ema:.4f}")
    print(f"[mv-enc] saved -> {ENCODER_MV_CKPT_PATH}")


if __name__ == "__main__":
    main()
