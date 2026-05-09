"""Phase 7: multi-view + camera-pose conditioned weight-space DDPM.

What's new vs phase6:
  - Conditioning is a SEQUENCE of views, not a single image feature.
  - Each view is annotated with its camera pose (azimuth, elevation).
  - At training, K (number of views per step) is sampled in [1, K_train_max]
    so the model can handle any K at inference.
  - Cross-attention from the weight-token sequence to the view-token sequence
    in every DiT block.

What stays the same:
  - 54,785-dim ReLU+PE weight vectors.
  - 8 tokens of 6849 dim each.
  - DDPM cosine schedule, T=500, x_0 prediction, DDIM sampling.
  - DINOv2 base /14 image features (extracted in phase6 already, reused here).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

# inputs (reuse phase6 outputs)
DECODERS_DIR = PROJECT_ROOT / "phase1_relu_pershape_results" / "relu_decoders"
ANCHOR_PATH = PROJECT_ROOT / "phase1_relu_pershape_results" / "anchor_relu.pt"
MULTIVIEW_DIR = PROJECT_ROOT / "phase5_results" / "multiview"

# reuse the DINOv2 features extracted in phase6 - no need to re-extract
PHASE6_DIR = PROJECT_ROOT / "phase6_results"
DINO_FEATURES_PATH = PHASE6_DIR / "dino_features.pt"
NORM_STATS_PATH = PHASE6_DIR / "norm_stats.pt"

# phase 7 outputs
PHASE7_DIR = PROJECT_ROOT / "phase7_results"
DIT_CKPT_PATH = PHASE7_DIR / "dit.pt"
SAMPLES_DIR = PHASE7_DIR / "samples"


# ---- weight tokenization (matches phase6) ----
DECODER_PARAMS_RAW = 54_785
N_TOKENS = 8
TOKEN_DIM = math.ceil(DECODER_PARAMS_RAW / N_TOKENS)      # 6849
PADDED_DIM = N_TOKENS * TOKEN_DIM                         # 54_792
assert PADDED_DIM >= DECODER_PARAMS_RAW

# ---- DINOv2 (cached from phase6) ----
DINO_MODEL = "dinov2_vitb14"
IMAGE_FEATURE_DIM = 768
IMAGE_RESOLUTION = 224

# ---- camera-pose embedding ----
# 2 floats (az, el) -> sinusoidal embed of POSE_EMBED_DIM
POSE_EMBED_DIM = 64


@dataclass
class DiTCfg:
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    token_in_dim: int = TOKEN_DIM
    n_tokens: int = N_TOKENS
    image_feature_dim: int = IMAGE_FEATURE_DIM
    pose_embed_dim: int = POSE_EMBED_DIM


@dataclass
class DiffusionCfg:
    num_train_timesteps: int = 500
    num_inference_steps: int = 50
    schedule: str = "cosine"
    prediction_target: str = "x_0"


@dataclass
class TrainCfg:
    batch_size: int = 16
    steps: int = 40_000
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 5000
    seed: int = 42

    # multi-view sampling: each step picks K views uniformly in [K_min, K_max]
    K_min: int = 1
    K_max: int = 8

    # classifier-free guidance dropout — drop ALL views (uncond), or drop pose
    # info only (image-only conditioning). Independent draws per sample.
    cfg_dropout_p: float = 0.10              # drop all views
    pose_dropout_p: float = 0.20             # drop pose annotation, keep images


@dataclass
class SampleCfg:
    n_samples: int = 4
    mc_resolution: int = 192
    sdf_clamp: float = 0.1
    cfg_guidance_scale: float = 1.5


@dataclass
class Phase7Cfg:
    dit: DiTCfg = field(default_factory=DiTCfg)
    diffusion: DiffusionCfg = field(default_factory=DiffusionCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    device: str = "cuda"


CFG = Phase7Cfg()
