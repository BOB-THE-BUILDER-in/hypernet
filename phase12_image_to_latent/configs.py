"""Phase 12: image-conditioned DiT predicting 64-dim DeepSDF latents.

Inputs:
  - phase11_results/shape_latents.pt          (20+ trained latents, 64-dim each)
  - phase11_results/shared_decoder.pt         (shared SDF decoder)
  - phase6_results/dino_features.pt           (DINOv2 CLS per (obj, view))
  - phase5_results/multiview/views.json       (camera poses)

Output:
  - phase12_results/dit.pt                    (DiT trained to predict 64-dim z)

The pipeline at inference becomes:
  image(s) + camera(s) -> DiT (DDIM denoise) -> 64-dim latent z
  -> decoder(z, query_points) -> SDF
  -> marching cubes -> mesh

This DiT is much smaller than phase 7's. The target is 64 dims instead of
54,792. Conditioning is the same multi-view cross-attention as phase 7.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

# Inputs from prior phases
PHASE11_DIR = PROJECT_ROOT / "phase11_results"
DECODER_CKPT_PATH = PHASE11_DIR / "shared_decoder.pt"
LATENTS_PATH = PHASE11_DIR / "shape_latents.pt"

PHASE6_DIR = PROJECT_ROOT / "phase6_results"
DINO_FEATURES_PATH = PHASE6_DIR / "dino_features.pt"

MULTIVIEW_DIR = PROJECT_ROOT / "phase5_results" / "multiview"

# Outputs
PHASE12_DIR = PROJECT_ROOT / "phase12_results"
DIT_CKPT_PATH = PHASE12_DIR / "dit.pt"
LATENT_STATS_PATH = PHASE12_DIR / "latent_stats.pt"
SAMPLES_DIR = PHASE12_DIR / "samples"


# ---- target ----
LATENT_DIM = 64                        # must match phase11

# ---- DINOv2 ----
DINO_MODEL = "dinov2_vitb14"
IMAGE_FEATURE_DIM = 768
IMAGE_RESOLUTION = 224

# ---- pose embedding ----
POSE_EMBED_DIM = 64


@dataclass
class DiTCfg:
    # Much smaller than phase7 since target is 64-dim, not 54,792-dim.
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    image_feature_dim: int = IMAGE_FEATURE_DIM
    pose_embed_dim: int = POSE_EMBED_DIM
    latent_dim: int = LATENT_DIM


@dataclass
class DiffusionCfg:
    num_train_timesteps: int = 500
    num_inference_steps: int = 50
    schedule: str = "cosine"
    prediction_target: str = "x_0"


@dataclass
class TrainCfg:
    batch_size: int = 32
    steps: int = 15_000
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 300
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 2500
    seed: int = 42

    K_min: int = 1
    K_max: int = 8

    # No CFG dropout — phase 9 confirmed it wasn't the cause of collapse.
    # No pose dropout — keep all conditioning.
    cfg_dropout_p: float = 0.0
    pose_dropout_p: float = 0.0


@dataclass
class SampleCfg:
    n_inference_steps: int = 50
    mc_resolution: int = 192
    sdf_clamp: float = 0.1
    cfg_guidance_scale: float = 1.0


@dataclass
class Phase12Cfg:
    dit: DiTCfg = field(default_factory=DiTCfg)
    diffusion: DiffusionCfg = field(default_factory=DiffusionCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    device: str = "cuda"


CFG = Phase12Cfg()
