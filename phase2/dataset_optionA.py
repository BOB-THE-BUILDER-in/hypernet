"""
Phase 2 dataset.

Loads phase1 patch grids, normalizes each (raw) weight dimension to z-score
using global mean/std across the dataset's ACTIVE patches, then reshapes
each grid for transformer ingestion.

OPTION A: one token per cell, no chunking.
  raw weights:        (N_CELLS, TOKEN_DIM_RAW) = (512, 3329)
  reshape (no-op):    (N_CELLS * 1, TOKEN_DIM_RAW) = (512, 3329)

The weights_to_chunks / chunks_to_weights helpers are kept as identity-shaped
no-ops so the rest of the pipeline (step_30_sample) doesn't need changes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .configs import (
    GRIDS_DIR, NORM_STATS_PATH,
    N_CELLS, TOKEN_DIM_RAW, PADDED_TOKEN_DIM, N_CHUNKS, CHUNK_DIM, N_TOKENS,
)


def load_grid(obj_id: int) -> dict:
    path = GRIDS_DIR / f"obj_{obj_id:04d}_grid.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def list_available_obj_ids(max_id: int = 1000) -> list[int]:
    """Scan GRIDS_DIR for obj_NNNN_grid.pt files and return the IDs found."""
    found = []
    for o in range(max_id):
        if (GRIDS_DIR / f"obj_{o:04d}_grid.pt").exists():
            found.append(o)
    return found


def load_norm_stats() -> tuple[torch.Tensor, torch.Tensor]:
    """Load (mean, std), each shape (TOKEN_DIM_RAW,)."""
    blob = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=False)
    return blob["mean"], blob["std"]


def normalize(weights: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
              ) -> torch.Tensor:
    return (weights - mean) / std


def denormalize(z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
                ) -> torch.Tensor:
    return z * std + mean


def weights_to_chunks(w: torch.Tensor) -> torch.Tensor:
    """(..., N_CELLS, TOKEN_DIM_RAW) -> (..., N_TOKENS, CHUNK_DIM).

    With N_CHUNKS=1: this is identity (N_TOKENS=N_CELLS, CHUNK_DIM=TOKEN_DIM_RAW).
    """
    if N_CHUNKS == 1:
        return w
    pad_amount = PADDED_TOKEN_DIM - TOKEN_DIM_RAW
    w_padded = F.pad(w, (0, pad_amount))
    leading = w.shape[:-2]
    return w_padded.reshape(*leading, N_TOKENS, CHUNK_DIM)


def chunks_to_weights(c: torch.Tensor) -> torch.Tensor:
    """(..., N_TOKENS, CHUNK_DIM) -> (..., N_CELLS, TOKEN_DIM_RAW).

    With N_CHUNKS=1: this is identity.
    """
    if N_CHUNKS == 1:
        return c
    leading = c.shape[:-2]
    w_padded = c.reshape(*leading, N_CELLS, PADDED_TOKEN_DIM)
    return w_padded[..., :TOKEN_DIM_RAW]


class GridDataset(Dataset):
    """Returns one full grid per item, already standardized AND in token form.

    Args:
      obj_ids: explicit list of obj_ids to load. If None, auto-discover from disk.
      mean, std: normalization stats (loaded from norm_stats.pt)

    Item:
      x:        Tensor (N_TOKENS, CHUNK_DIM)  standardized weights, in token shape
      is_empty: Tensor (N_CELLS,)             cell-level empty mask
      obj_id:   int                           which shape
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
                g = load_grid(o)
            except FileNotFoundError:
                n_skipped += 1
                continue
            w_norm = normalize(g["weights"], mean, std)        # (512, 3329)
            x_tokens = weights_to_chunks(w_norm)               # (512, 3329) when N_CHUNKS=1
            self.cache.append((x_tokens, g["is_empty"], o))
        if n_skipped:
            print(f"[dataset] WARNING: {n_skipped} requested grids missing on disk, skipped")
        print(f"[dataset] loaded {len(self.cache)} grids")

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx: int):
        x, is_empty, obj_id = self.cache[idx]
        return dict(x=x, is_empty=is_empty, obj_id=obj_id)
