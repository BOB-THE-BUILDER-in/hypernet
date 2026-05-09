"""Camera-pose utilities for phase7.

Pose embedding scheme
---------------------
Each pose is (azimuth_deg, elevation_deg). We encode it as a sinusoidal
embedding on the angles (similar to NeRF positional encoding but on angle
rather than coordinate):

    az_rad = az_deg * pi / 180     in [-pi, pi]
    el_rad = el_deg * pi / 180     in [-pi/2, pi/2]

    embed = [
        sin(2^0 * az), cos(2^0 * az), sin(2^1 * az), cos(2^1 * az),  ...,
        sin(2^0 * el), cos(2^0 * el), sin(2^1 * el), cos(2^1 * el),  ...
    ]

With L frequency bands per angle, output dim = 4 * L.
We pick L so 4*L == POSE_EMBED_DIM (configured in configs.py).

Drop pose
---------
For "image only, no camera info" mode, we use a learnable null-pose
embedding (a zero vector here; the learnable variant lives in the DiT).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .configs import POSE_EMBED_DIM, MULTIVIEW_DIR


def _bands_for_dim(dim: int) -> int:
    """Pick L such that 4*L == dim.  POSE_EMBED_DIM=64 -> L=16."""
    assert dim % 4 == 0, f"POSE_EMBED_DIM={dim} must be divisible by 4"
    return dim // 4


def encode_pose(az_deg: torch.Tensor, el_deg: torch.Tensor) -> torch.Tensor:
    """Encode (az, el) -> sinusoidal embedding of shape (..., POSE_EMBED_DIM).

    az_deg, el_deg: any matching shape, float tensors in degrees.
    """
    L = _bands_for_dim(POSE_EMBED_DIM)
    az = az_deg.float() * math.pi / 180.0     # -pi..pi
    el = el_deg.float() * math.pi / 180.0     # -pi/2..pi/2

    # frequencies 2^0 ... 2^(L-1)
    freqs = (2.0 ** torch.arange(L, device=az.device).float())

    # az encoding
    az_args = az.unsqueeze(-1) * freqs               # (..., L)
    az_emb = torch.cat([az_args.sin(), az_args.cos()], dim=-1)  # (..., 2L)

    # el encoding
    el_args = el.unsqueeze(-1) * freqs
    el_emb = torch.cat([el_args.sin(), el_args.cos()], dim=-1)  # (..., 2L)

    return torch.cat([az_emb, el_emb], dim=-1)       # (..., 4L) = (..., POSE_EMBED_DIM)


def load_view_poses() -> torch.Tensor:
    """Read views.json and return a (n_views, 2) tensor of [az, el] in degrees."""
    meta_path = Path(MULTIVIEW_DIR) / "views.json"
    if not meta_path.exists():
        raise SystemExit(
            f"missing {meta_path}. Re-run the multiview render or supply "
            f"views.json with per-index (az_deg, el_deg)."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    views = meta["views"]
    arr = torch.tensor(
        [[v["az_deg"], v["el_deg"]] for v in sorted(views, key=lambda x: x["idx"])],
        dtype=torch.float32,
    )
    return arr      # (n_views, 2)
