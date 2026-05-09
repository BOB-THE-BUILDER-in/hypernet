"""
Phase 2 dataset for per-shape SIRENs.

Each shape is one flat 25021-dim weight vector. We pad to 25024 and reshape
to 8 tokens of 3128 dim each.

No active/empty mask — every shape is fully fit (no placeholder cells).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .configs import (
    SHAPES_DIR, NORM_STATS_PATH,
    SHAPE_PARAMS_RAW, N_TOKENS, TOKEN_DIM, PADDED_DIM,
)


def load_shape(obj_id: int) -> dict:
    """Load a per-shape SIREN's blob from disk."""
    path = SHAPES_DIR / f"obj_{obj_id:04d}_shape.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def list_available_obj_ids(max_id: int = 1000) -> list[int]:
    found = []
    for o in range(max_id):
        if (SHAPES_DIR / f"obj_{o:04d}_shape.pt").exists():
            found.append(o)
    return found


def load_norm_stats() -> tuple[torch.Tensor, torch.Tensor]:
    """Load (mean, std), each shape (SHAPE_PARAMS_RAW,)."""
    blob = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=False)
    return blob["mean"], blob["std"]


def normalize(weights: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
              ) -> torch.Tensor:
    """(..., SHAPE_PARAMS_RAW) -> standardized."""
    return (weights - mean) / std


def denormalize(z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
                ) -> torch.Tensor:
    return z * std + mean


def flat_to_tokens(w: torch.Tensor) -> torch.Tensor:
    """(..., SHAPE_PARAMS_RAW) -> (..., N_TOKENS, TOKEN_DIM).

    Pad with zeros from SHAPE_PARAMS_RAW (25021) to PADDED_DIM (25024), then
    reshape to (N_TOKENS, TOKEN_DIM) = (8, 3128).
    """
    pad_amount = PADDED_DIM - SHAPE_PARAMS_RAW          # 3
    w_padded = F.pad(w, (0, pad_amount))
    leading = w.shape[:-1]
    return w_padded.reshape(*leading, N_TOKENS, TOKEN_DIM)


def tokens_to_flat(c: torch.Tensor) -> torch.Tensor:
    """(..., N_TOKENS, TOKEN_DIM) -> (..., SHAPE_PARAMS_RAW).

    Reshape to (PADDED_DIM,), then strip the 3 padding zeros.
    """
    leading = c.shape[:-2]
    flat_padded = c.reshape(*leading, PADDED_DIM)
    return flat_padded[..., :SHAPE_PARAMS_RAW]


class ShapeDataset(Dataset):
    """Returns one shape per item, standardized and tokenized.

    Item:
      x:      Tensor (N_TOKENS, TOKEN_DIM)
      obj_id: int
    """
    def __init__(self, obj_ids: list[int] | None,
                 mean: torch.Tensor, std: torch.Tensor):
        if obj_ids is None:
            obj_ids = list_available_obj_ids()
        self.obj_ids = obj_ids
        self.mean = mean
        self.std = std
        self.cache = []
        n_skipped = 0
        for o in obj_ids:
            try:
                blob = load_shape(o)
            except FileNotFoundError:
                n_skipped += 1
                continue
            w = blob["weights"]                                  # (25021,)
            w_norm = normalize(w, mean, std)                     # (25021,)
            x = flat_to_tokens(w_norm)                           # (8, 3128)
            self.cache.append((x, o))
        if n_skipped:
            print(f"[dataset] WARNING: {n_skipped} requested shapes missing on disk")
        print(f"[dataset] loaded {len(self.cache)} shapes")

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx: int):
        x, obj_id = self.cache[idx]
        return dict(x=x, obj_id=obj_id)
