"""Camera-pose utilities (same as phase7)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .configs import POSE_EMBED_DIM, MULTIVIEW_DIR


def _bands_for_dim(dim: int) -> int:
    assert dim % 4 == 0, f"POSE_EMBED_DIM={dim} must be divisible by 4"
    return dim // 4


def encode_pose(az_deg: torch.Tensor, el_deg: torch.Tensor) -> torch.Tensor:
    L = _bands_for_dim(POSE_EMBED_DIM)
    az = az_deg.float() * math.pi / 180.0
    el = el_deg.float() * math.pi / 180.0
    freqs = (2.0 ** torch.arange(L, device=az.device).float())
    az_args = az.unsqueeze(-1) * freqs
    az_emb = torch.cat([az_args.sin(), az_args.cos()], dim=-1)
    el_args = el.unsqueeze(-1) * freqs
    el_emb = torch.cat([el_args.sin(), el_args.cos()], dim=-1)
    return torch.cat([az_emb, el_emb], dim=-1)


def load_view_poses() -> torch.Tensor:
    meta_path = Path(MULTIVIEW_DIR) / "views.json"
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}.")
    with open(meta_path) as f:
        meta = json.load(f)
    views = meta["views"]
    arr = torch.tensor(
        [[v["az_deg"], v["el_deg"]] for v in sorted(views, key=lambda x: x["idx"])],
        dtype=torch.float32,
    )
    return arr
