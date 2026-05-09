"""
Phase 5 step 20: train image encoder -> hypernet latent.

Architecture:
  image (224x224x3) -> DINOv2-small (frozen) -> 384-dim features
                                                       -> projection MLP
                                                       -> z (256-dim)

Loss: MSE between predicted z and the corresponding trained latent z_i
from the hypernet's LatentBank.

Run:
    cd /workspace/hypernet
    python -m phase5_image_cond.step_20_train_encoder
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase3_hypernet.configs import HYPERNET_CKPT_PATH  # noqa: E402

PHASE5_DIR = PROJECT_ROOT / "phase5_results"
RENDERS_DIR = PHASE5_DIR / "renders"
ENCODER_CKPT_PATH = PHASE5_DIR / "encoder.pt"


class ImageEncoder(nn.Module):
    """DINOv2-small (frozen) + small MLP projection to 256-dim hypernet latent."""
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        # load DINOv2 small; weights frozen
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # DINOv2-small CLS token is 384-dim
        self.proj = nn.Sequential(
            nn.Linear(384, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) normalized to ImageNet stats."""
        with torch.no_grad():
            feat = self.backbone(x)              # (B, 384) CLS token
        return self.proj(feat)                   # (B, latent_dim)


def load_latents(device: str) -> tuple[torch.Tensor, list[int]]:
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    z = blob["latents"]["z"].to(device)
    obj_ids = blob["obj_ids"]
    return z, obj_ids


def load_image_as_tensor(path: Path) -> torch.Tensor:
    """Load PNG, normalize to ImageNet stats, return (3, 224, 224)."""
    img = Image.open(path).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).float()


def main():
    device = "cuda"
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    # load latents
    z_train, obj_ids = load_latents(device)
    print(f"[enc] loaded {len(obj_ids)} latents of dim {z_train.shape[1]}")

    # load images
    images = []
    valid_obj_ids = []
    valid_z = []
    for i, obj_id in enumerate(obj_ids):
        img_path = RENDERS_DIR / f"obj_{obj_id:04d}.png"
        if not img_path.exists():
            continue
        img = load_image_as_tensor(img_path)
        images.append(img)
        valid_obj_ids.append(obj_id)
        valid_z.append(z_train[i])
    images = torch.stack(images, dim=0).to(device)        # (N, 3, 224, 224)
    z_target = torch.stack(valid_z, dim=0).to(device)     # (N, 256)
    n = images.shape[0]
    print(f"[enc] {n} images loaded, shape {tuple(images.shape)}")
    print(f"[enc] target z stats: ||z|| mean={z_target.norm(dim=-1).mean().item():.3f}, "
          f"per-dim std={z_target.std().item():.4f}")

    # encoder
    encoder = ImageEncoder(latent_dim=z_target.shape[1]).to(device)
    n_params_train = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    n_params_total = sum(p.numel() for p in encoder.parameters())
    print(f"[enc] params trainable: {n_params_train:,} / total {n_params_total:,}")

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, encoder.parameters()),
                            lr=1e-3, betas=(0.9, 0.95))

    # train
    batch_size = 32
    steps = 5000
    log_every = 100

    print(f"[enc] training {steps} steps, batch={batch_size}")
    t0 = time.time()
    loss_ema = None

    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=device)
        x = images[idx]
        z_tgt = z_target[idx]

        z_pred = encoder(x)
        loss = F.mse_loss(z_pred, z_tgt)

        # cosine LR with floor 10%
        progress = step / steps
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = 1e-3 * lr_scale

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
                  f"{elapsed:.0f}s  eta {eta:.0f}s")

    # save
    torch.save(dict(
        state_dict=encoder.state_dict(),
        step=steps,
        loss_ema=loss_ema,
        valid_obj_ids=valid_obj_ids,
        config=dict(latent_dim=z_target.shape[1], backbone="dinov2_vits14"),
    ), ENCODER_CKPT_PATH)
    total = time.time() - t0
    print(f"[enc] done in {total:.0f}s. EMA loss: {loss_ema:.4f}")
    print(f"[enc] saved -> {ENCODER_CKPT_PATH}")


if __name__ == "__main__":
    main()
