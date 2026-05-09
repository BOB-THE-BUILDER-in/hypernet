"""Dataset for phase12 image-to-latent.

Joins:
  - phase11 latents (one per trained shape, 64-dim each)
  - phase6 DINOv2 features (per (obj_id, view_idx), 768-dim each)
  - phase5 view poses (one per view_idx)

Filters to shapes that have BOTH a latent AND multi-view features.
Standardizes latents to zero-mean unit-variance.

Yields per __getitem__:
  - latent_norm: (latent_dim,)        standardized target
  - view_feats: (K, 768)              K randomly sampled views' DINOv2 features
  - view_poses: (K, 2)                same K views' (az, el)
  - K: int                            number of views

K is sampled uniformly in [K_min, K_max].
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .configs import (
    LATENTS_PATH, DINO_FEATURES_PATH, LATENT_STATS_PATH,
    LATENT_DIM, IMAGE_FEATURE_DIM,
)
from .poses import load_view_poses


def compute_latent_stats(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = latents.mean(dim=0)
    std = latents.std(dim=0).clamp_min(1e-4)
    return mean, std


def load_latent_stats() -> tuple[torch.Tensor, torch.Tensor]:
    blob = torch.load(LATENT_STATS_PATH, map_location="cpu", weights_only=False)
    return blob["mean"], blob["std"]


class Phase12Dataset(Dataset):
    def __init__(self, length: int, K_min: int, K_max: int,
                 stats_save_path=None):
        # ---- latents ----
        lat_blob = torch.load(LATENTS_PATH, map_location="cpu", weights_only=False)
        latents_raw = lat_blob["codes"]                    # (n_trained, latent_dim)
        trained_obj_ids = lat_blob["obj_ids"]
        n_trained = latents_raw.shape[0]
        if latents_raw.shape[1] != LATENT_DIM:
            raise SystemExit(
                f"latent dim mismatch: latents are {latents_raw.shape[1]}, "
                f"phase12 expects {LATENT_DIM}"
            )
        print(f"[dataset] loaded {n_trained} latents, dim={LATENT_DIM}")

        # ---- DINOv2 features ----
        dino_blob = torch.load(DINO_FEATURES_PATH, map_location="cpu",
                                weights_only=False)
        feats_raw = dino_blob["features"]                  # (N_dino, V, 768)
        dino_obj_ids = dino_blob["obj_ids"]
        n_views = dino_blob["n_views"]
        print(f"[dataset] DINOv2 cache has {len(dino_obj_ids)} objs, "
              f"{n_views} views each")

        # ---- intersect ----
        # we need shapes that have BOTH a phase11 latent AND DINOv2 features
        common_ids = sorted(set(trained_obj_ids) & set(dino_obj_ids))
        if len(common_ids) == 0:
            raise SystemExit(
                "no overlap between phase11 latents and phase6 DINOv2 cache"
            )
        print(f"[dataset] {len(common_ids)} shapes have both latent + multiview")

        # filter both to common ids, in matching order
        # build the (latent, features) pair table
        latents_aligned = []
        feats_aligned = []
        for obj_id in common_ids:
            li = trained_obj_ids.index(obj_id)
            di = dino_obj_ids.index(obj_id)
            latents_aligned.append(latents_raw[li])
            feats_aligned.append(feats_raw[di])
        latents = torch.stack(latents_aligned, dim=0)        # (n, latent_dim)
        features = torch.stack(feats_aligned, dim=0)         # (n, V, 768)

        self.n_obj = len(common_ids)
        self.obj_ids = common_ids
        self.n_views = n_views

        # ---- standardize latents ----
        mean, std = compute_latent_stats(latents)
        self.latent_mean = mean
        self.latent_std = std
        self.latents_norm = (latents - mean) / std
        print(f"[dataset] latent stats: ||raw||={latents.norm(dim=-1).mean():.3f}, "
              f"after norm ||z||={self.latents_norm.norm(dim=-1).mean():.3f}")
        print(f"[dataset] per-dim std range: "
              f"[{std.min():.4f}, {std.max():.4f}]")

        if stats_save_path is not None:
            torch.save({
                "mean": mean,
                "std": std,
                "obj_ids": common_ids,
            }, stats_save_path)
            print(f"[dataset] saved latent stats -> {stats_save_path}")

        self.features = features
        self.view_poses = load_view_poses()
        if self.view_poses.shape[0] < n_views:
            raise SystemExit(
                f"views.json has {self.view_poses.shape[0]} entries, "
                f"need {n_views}"
            )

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
            "latent_norm": self.latents_norm[oi].clone(),       # (latent_dim,)
            "view_feats":  feats,                                # (K, 768)
            "view_poses":  poses,                                # (K, 2)
            "K":           K,
            "obj_id":      self.obj_ids[oi],
        }


def collate_pad_views(batch: list, K_max: int):
    B = len(batch)
    latent = torch.stack([b["latent_norm"] for b in batch], dim=0)
    feats   = torch.zeros(B, K_max, IMAGE_FEATURE_DIM, dtype=torch.float32)
    poses   = torch.zeros(B, K_max, 2, dtype=torch.float32)
    mask    = torch.zeros(B, K_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        K = b["K"]
        feats[i, :K] = b["view_feats"]
        poses[i, :K] = b["view_poses"]
        mask[i, :K]  = True
    return {
        "latent_norm": latent,
        "view_feats":  feats,
        "view_poses":  poses,
        "view_mask":   mask,
    }
