"""Pre-extract DINOv2 features for every multiview image.

Runs DINOv2-base /14 on each obj_NNNN_view_KK.png in phase5_results/multiview/
and stores them in one tensor for fast access during training.

Output:
    phase6_results/dino_features.pt
    {
        'features': float32 tensor (N_obj, N_views, 768),
        'obj_ids':  int list of length N_obj  (which obj_id each row maps to),
        'n_views':  int,
        'model':    'dinov2_vitb14',
    }

Run:
    cd /workspace/hypernet
    python -m phase6_image_cond.step_05_extract_dino_features
"""
from __future__ import annotations

import time
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .configs import (
    CFG, DECODERS_DIR, MULTIVIEW_DIR, DINO_FEATURES_PATH, PHASE6_DIR,
    DINO_MODEL, IMAGE_FEATURE_DIM, IMAGE_RESOLUTION,
)


def load_dinov2(device: str):
    """Load DINOv2 ViT-B/14 with weights from torch hub. Frozen, eval mode."""
    model = torch.hub.load("facebookresearch/dinov2", DINO_MODEL)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def make_transform():
    # DINOv2 uses ImageNet-normalized 224x224 input
    return transforms.Compose([
        transforms.Resize(IMAGE_RESOLUTION,
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(IMAGE_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])


def list_decoder_obj_ids() -> list[int]:
    out = []
    for f in sorted(DECODERS_DIR.glob("obj_*_relu.pt")):
        # filename like obj_0119_relu.pt
        stem = f.stem  # obj_0119_relu
        obj_id = int(stem.split("_")[1])
        out.append(obj_id)
    return out


def find_views(obj_id: int) -> list:
    """Return sorted list of (view_idx, path) for an object's renders."""
    pattern = f"obj_{obj_id:04d}_view_*.png"
    files = sorted(MULTIVIEW_DIR.glob(pattern))
    out = []
    for f in files:
        # filename: obj_NNNN_view_KK.png
        view_idx = int(f.stem.split("_view_")[1])
        out.append((view_idx, f))
    return out


def main():
    device = CFG.device
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- check views.json from the multiview render to get expected n_views
    views_meta_path = MULTIVIEW_DIR / "views.json"
    if views_meta_path.exists():
        with open(views_meta_path) as f:
            views_meta = json.load(f)
        n_views_expected = views_meta["n_views"]
    else:
        n_views_expected = 64
        print(f"[warn] no views.json — assuming n_views={n_views_expected}")
    print(f"[setup] expecting {n_views_expected} views per object")

    # ---- which objects have both decoders AND renders
    decoder_ids = set(list_decoder_obj_ids())
    print(f"[setup] {len(decoder_ids)} decoders found")

    valid_ids = []
    for obj_id in sorted(decoder_ids):
        views = find_views(obj_id)
        if len(views) == n_views_expected:
            valid_ids.append(obj_id)
        elif len(views) > 0:
            print(f"[skip] obj_{obj_id:04d}: {len(views)}/{n_views_expected} views")
    print(f"[setup] {len(valid_ids)} objects have decoder + complete views")

    if len(valid_ids) == 0:
        raise SystemExit("no objects have both decoder and views — check paths")

    # ---- DINOv2 + transforms
    dino = load_dinov2(device)
    tfm = make_transform()
    print(f"[setup] {DINO_MODEL} loaded")

    # ---- extract
    n_obj = len(valid_ids)
    features = torch.empty(n_obj, n_views_expected, IMAGE_FEATURE_DIM,
                           dtype=torch.float32)

    t0 = time.time()
    BATCH = 32       # DINOv2-base on a 5060Ti with 224x224 inputs handles this
    pending_imgs = []
    pending_keys = []   # list of (obj_idx, view_idx)

    def flush():
        if not pending_imgs:
            return
        batch = torch.stack(pending_imgs, dim=0).to(device)
        with torch.no_grad():
            out = dino(batch)                 # DINOv2 returns CLS token: (B, 768)
        out = out.float().cpu()
        for (oi, vi), feat in zip(pending_keys, out):
            features[oi, vi] = feat
        pending_imgs.clear()
        pending_keys.clear()

    for obj_idx, obj_id in enumerate(valid_ids):
        views = find_views(obj_id)
        for view_idx, view_path in views:
            img = Image.open(view_path).convert("RGB")
            pending_imgs.append(tfm(img))
            pending_keys.append((obj_idx, view_idx))
            if len(pending_imgs) >= BATCH:
                flush()
        if (obj_idx + 1) % 25 == 0 or obj_idx == n_obj - 1:
            elapsed = time.time() - t0
            eta = elapsed / (obj_idx + 1) * (n_obj - obj_idx - 1)
            print(f"[{obj_idx+1:4d}/{n_obj}] obj_{obj_id:04d}  "
                  f"elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m")
    flush()

    # ---- save
    blob = {
        "features": features,
        "obj_ids": valid_ids,
        "n_views": n_views_expected,
        "model": DINO_MODEL,
        "feature_dim": IMAGE_FEATURE_DIM,
    }
    torch.save(blob, DINO_FEATURES_PATH)
    print(f"[done] saved to {DINO_FEATURES_PATH}  "
          f"shape={tuple(features.shape)}  total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
