"""Dataset for phase6 image-conditioned weight-space DDPM.

Each sample is:
    (image_feature_768d, weight_vector_54785d, obj_id, view_idx)

The image feature comes from the pre-extracted DINOv2 cache.
The weight vector comes from the per-shape decoder file.

Random (obj, view) sampling per step. Both 'obj' and 'view' are uniform.

Provides:
    Phase6Dataset       PyTorch Dataset
    flat_to_tokens      (..., 54785) -> (..., N_TOKENS, TOKEN_DIM) (zero-pad)
    tokens_to_flat      inverse, drops padding
    normalize / denormalize  apply per-dim mean/std
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .configs import (
    DECODERS_DIR, DINO_FEATURES_PATH, NORM_STATS_PATH,
    DECODER_PARAMS_RAW, N_TOKENS, TOKEN_DIM, PADDED_DIM,
)


def load_norm_stats() -> tuple[torch.Tensor, torch.Tensor]:
    blob = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=False)
    return blob["mean"], blob["std"]


def load_decoder_weights(obj_id: int) -> torch.Tensor:
    """Return the flat (DECODER_PARAMS_RAW,) weight vector for one shape."""
    blob = torch.load(DECODERS_DIR / f"obj_{obj_id:04d}_relu.pt",
                      map_location="cpu", weights_only=False)
    return blob["weights"].float()


def flat_to_tokens(w: torch.Tensor) -> torch.Tensor:
    """(..., DECODER_PARAMS_RAW) -> (..., N_TOKENS, TOKEN_DIM).

    Pad with zeros from DECODER_PARAMS_RAW to PADDED_DIM, then reshape.
    """
    *batch_shape, n = w.shape
    assert n == DECODER_PARAMS_RAW, f"expected {DECODER_PARAMS_RAW}, got {n}"
    pad = PADDED_DIM - DECODER_PARAMS_RAW
    if pad > 0:
        w = F.pad(w, (0, pad))
    return w.reshape(*batch_shape, N_TOKENS, TOKEN_DIM)


def tokens_to_flat(t: torch.Tensor) -> torch.Tensor:
    """(..., N_TOKENS, TOKEN_DIM) -> (..., DECODER_PARAMS_RAW). Drops padding."""
    *batch_shape, ntok, tdim = t.shape
    assert ntok == N_TOKENS and tdim == TOKEN_DIM
    flat = t.reshape(*batch_shape, PADDED_DIM)
    return flat[..., :DECODER_PARAMS_RAW]


def normalize(weights: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
              ) -> torch.Tensor:
    return (weights - mean) / std


def denormalize(z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
                ) -> torch.Tensor:
    return z * std + mean


class Phase6Dataset(Dataset):
    """One epoch = one pass over all (obj, view) pairs in random order.

    But for diffusion training we typically just pick random (obj, view)
    per step. Set length to a generous value; the trainer iterates
    independently anyway.
    """

    def __init__(self, length: int = 100_000, normalize_weights: bool = True):
        # Load the DINOv2 feature cache
        cache = torch.load(DINO_FEATURES_PATH, map_location="cpu",
                           weights_only=False)
        self.features = cache["features"]               # (N_obj, N_views, 768)
        self.obj_ids = cache["obj_ids"]                 # list[int]
        self.n_views = cache["n_views"]
        self.n_obj = self.features.shape[0]
        print(f"[dataset] {self.n_obj} objects x {self.n_views} views = "
              f"{self.n_obj * self.n_views:,} pairs")

        # Pre-load all weight vectors into memory (cheap: 976 * 54785 * 4 = 214 MB)
        ws = []
        for obj_id in self.obj_ids:
            ws.append(load_decoder_weights(obj_id))
        self.weights = torch.stack(ws, dim=0)            # (N_obj, DECODER_PARAMS_RAW)
        print(f"[dataset] weights stacked: {tuple(self.weights.shape)}")

        # Normalization
        self.normalize_weights = normalize_weights
        if normalize_weights:
            mean, std = load_norm_stats()
            self.mean = mean
            self.std = std
            self.weights_norm = (self.weights - mean) / std
        else:
            self.mean = None
            self.std = None
            self.weights_norm = self.weights

        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # ignore idx, sample uniformly
        oi = torch.randint(0, self.n_obj, (1,)).item()
        vi = torch.randint(0, self.n_views, (1,)).item()
        return {
            "weights_norm": self.weights_norm[oi].clone(),     # (54785,)
            "image_feat": self.features[oi, vi].clone(),        # (768,)
            "obj_id": self.obj_ids[oi],
            "view_idx": vi,
        }
