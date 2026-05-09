"""Phase8 dataset: SAME as phase7 but no per-dim standardization.

Hypothesis from diag_01: standardization is causing mode collapse. Per-dim
mean was a "safe answer" the model converged to regardless of conditioning,
because shape-distinguishing dims got normalized down to the same scale as
boring dims, and 124 near-constant dims were being amplified up to unit
scale (which trains the model to output zeros there).

Fix: train on raw weights. ReLU+PE weights already share scale (~13 L2 norm)
because all shapes warm-start from the same anchor.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .configs import (
    DECODERS_DIR, DINO_FEATURES_PATH,
    DECODER_PARAMS_RAW, N_TOKENS, TOKEN_DIM, PADDED_DIM,
    IMAGE_FEATURE_DIM,
)
from .poses import load_view_poses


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


class Phase8Dataset(Dataset):
    """Same as Phase7Dataset but yields RAW weight vectors (no normalization)."""

    def __init__(self, length: int, K_min: int, K_max: int):
        cache = torch.load(DINO_FEATURES_PATH, map_location="cpu",
                           weights_only=False)
        self.features = cache["features"]
        self.obj_ids = cache["obj_ids"]
        self.n_views = cache["n_views"]
        self.n_obj = self.features.shape[0]

        self.view_poses = load_view_poses()
        if self.view_poses.shape[0] < self.n_views:
            raise SystemExit(
                f"views.json has {self.view_poses.shape[0]} poses but "
                f"DINO cache expects {self.n_views} views"
            )

        ws = [load_decoder_weights(o) for o in self.obj_ids]
        self.weights = torch.stack(ws, dim=0)        # (N_obj, 54785)  RAW

        # report some scale stats so we can sanity check
        norms = self.weights.norm(dim=-1)
        print(f"[dataset] {self.n_obj} objects x {self.n_views} views, "
              f"K=[{K_min},{K_max}]")
        print(f"[dataset] raw weight norms: mean={norms.mean():.3f} "
              f"std={norms.std():.4f} min={norms.min():.3f} max={norms.max():.3f}")
        print(f"[dataset] raw weight per-dim std range: "
              f"[{self.weights.std(dim=0).min():.6e}, "
              f"{self.weights.std(dim=0).max():.6e}]")

        self.K_min = K_min
        self.K_max = K_max
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        oi = torch.randint(0, self.n_obj, (1,)).item()
        K = torch.randint(self.K_min, self.K_max + 1, (1,)).item()
        view_idxs = torch.randperm(self.n_views)[:K]

        feats = self.features[oi, view_idxs]
        poses = self.view_poses[view_idxs]

        return {
            "weights_raw": self.weights[oi].clone(),     # (54785,)  RAW
            "view_feats":  feats,
            "view_poses":  poses,
            "K":           K,
            "obj_id":      self.obj_ids[oi],
        }


def collate_pad_views(batch: list, K_max: int):
    B = len(batch)
    weights = torch.stack([b["weights_raw"] for b in batch], dim=0)
    feats   = torch.zeros(B, K_max, IMAGE_FEATURE_DIM, dtype=torch.float32)
    poses   = torch.zeros(B, K_max, 2, dtype=torch.float32)
    mask    = torch.zeros(B, K_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        K = b["K"]
        feats[i, :K] = b["view_feats"]
        poses[i, :K] = b["view_poses"]
        mask[i, :K]  = True
    return {
        "weights_raw": weights,
        "view_feats":  feats,
        "view_poses":  poses,
        "view_mask":   mask,
    }
