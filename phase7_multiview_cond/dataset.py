"""Phase7 dataset: returns (weights, K_views_features, K_poses) per sample.

K varies per sample: each __getitem__ samples K uniformly in [K_min, K_max],
then picks K view indices uniformly out of n_views available for that object.

Collate pads to K_max with zeros and returns a mask.

Provides helpers:
    flat_to_tokens, tokens_to_flat       same as phase6
    Phase7Dataset                        Dataset
    collate_pad_views                    DataLoader collate_fn
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .configs import (
    DECODERS_DIR, DINO_FEATURES_PATH, NORM_STATS_PATH,
    DECODER_PARAMS_RAW, N_TOKENS, TOKEN_DIM, PADDED_DIM,
    IMAGE_FEATURE_DIM,
)
from .poses import load_view_poses


def load_norm_stats() -> tuple[torch.Tensor, torch.Tensor]:
    blob = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=False)
    return blob["mean"], blob["std"]


def load_decoder_weights(obj_id: int) -> torch.Tensor:
    blob = torch.load(DECODERS_DIR / f"obj_{obj_id:04d}_relu.pt",
                      map_location="cpu", weights_only=False)
    return blob["weights"].float()


def flat_to_tokens(w: torch.Tensor) -> torch.Tensor:
    *batch_shape, n = w.shape
    assert n == DECODER_PARAMS_RAW
    pad = PADDED_DIM - DECODER_PARAMS_RAW
    if pad > 0:
        w = F.pad(w, (0, pad))
    return w.reshape(*batch_shape, N_TOKENS, TOKEN_DIM)


def tokens_to_flat(t: torch.Tensor) -> torch.Tensor:
    *batch_shape, ntok, tdim = t.shape
    assert ntok == N_TOKENS and tdim == TOKEN_DIM
    flat = t.reshape(*batch_shape, PADDED_DIM)
    return flat[..., :DECODER_PARAMS_RAW]


class Phase7Dataset(Dataset):
    def __init__(self, length: int, K_min: int, K_max: int):
        cache = torch.load(DINO_FEATURES_PATH, map_location="cpu",
                           weights_only=False)
        self.features = cache["features"]                       # (N_obj, V, 768)
        self.obj_ids = cache["obj_ids"]
        self.n_views = cache["n_views"]
        self.n_obj = self.features.shape[0]

        # camera pose for each view index - shared across objects
        self.view_poses = load_view_poses()                     # (n_views, 2)
        if self.view_poses.shape[0] < self.n_views:
            raise SystemExit(
                f"views.json has {self.view_poses.shape[0]} poses but "
                f"DINO cache expects {self.n_views} views"
            )

        # weights
        ws = [load_decoder_weights(o) for o in self.obj_ids]
        self.weights = torch.stack(ws, dim=0)                   # (N_obj, 54785)

        mean, std = load_norm_stats()
        self.weights_norm = (self.weights - mean) / std

        self.K_min = K_min
        self.K_max = K_max
        self.length = length

        print(f"[dataset] {self.n_obj} objects x {self.n_views} views, "
              f"K=[{K_min},{K_max}]  weights={tuple(self.weights.shape)}")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        oi = torch.randint(0, self.n_obj, (1,)).item()
        K = torch.randint(self.K_min, self.K_max + 1, (1,)).item()
        # sample K distinct view indices without replacement
        view_idxs = torch.randperm(self.n_views)[:K]

        feats = self.features[oi, view_idxs]                    # (K, 768)
        poses = self.view_poses[view_idxs]                       # (K, 2)

        return {
            "weights_norm": self.weights_norm[oi].clone(),       # (54785,)
            "view_feats":   feats,                                # (K, 768)
            "view_poses":   poses,                                # (K, 2)
            "K":            K,
            "obj_id":       self.obj_ids[oi],
        }


def collate_pad_views(batch: list, K_max: int):
    """Pad each sample's K views to K_max, return mask."""
    B = len(batch)
    weights = torch.stack([b["weights_norm"] for b in batch], dim=0)
    feats   = torch.zeros(B, K_max, IMAGE_FEATURE_DIM, dtype=torch.float32)
    poses   = torch.zeros(B, K_max, 2, dtype=torch.float32)
    mask    = torch.zeros(B, K_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        K = b["K"]
        feats[i, :K] = b["view_feats"]
        poses[i, :K] = b["view_poses"]
        mask[i, :K]  = True
    return {
        "weights_norm": weights,
        "view_feats":   feats,
        "view_poses":   poses,
        "view_mask":    mask,
    }
