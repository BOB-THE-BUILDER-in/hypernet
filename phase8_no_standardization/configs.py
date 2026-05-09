"""Phase 8: same architecture as phase7, but training on RAW weights.

Hypothesis: per-dim standardization caused mode collapse in phase7. This
phase tests whether removing the standardization fixes the issue.

Reuses:
  - phase1_relu_pershape decoders (raw weight vectors)
  - phase6 multiview render & DINOv2 cache
  - phase5 views.json camera meta

NOT reused (different): the DiT trains on raw weights, so the inference
script needs to skip denormalization.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

DECODERS_DIR = PROJECT_ROOT / "phase1_relu_pershape_results" / "relu_decoders"
ANCHOR_PATH = PROJECT_ROOT / "phase1_relu_pershape_results" / "anchor_relu.pt"
MULTIVIEW_DIR = PROJECT_ROOT / "phase5_results" / "multiview"

PHASE6_DIR = PROJECT_ROOT / "phase6_results"
DINO_FEATURES_PATH = PHASE6_DIR / "dino_features.pt"

PHASE8_DIR = PROJECT_ROOT / "phase8_results"
DIT_CKPT_PATH = PHASE8_DIR / "dit.pt"
PROBE_CKPT_PATH = PHASE8_DIR / "dit_probe.pt"          # early-stopping diag
SAMPLES_DIR = PHASE8_DIR / "samples"


# ---- weight tokenization (same as phase6/7) ----
DECODER_PARAMS_RAW = 54_785
N_TOKENS = 8
TOKEN_DIM = math.ceil(DECODER_PARAMS_RAW / N_TOKENS)
PADDED_DIM = N_TOKENS * TOKEN_DIM
assert PADDED_DIM >= DECODER_PARAMS_RAW

# ---- DINOv2 ----
DINO_MODEL = "dinov2_vitb14"
IMAGE_FEATURE_DIM = 768
IMAGE_RESOLUTION = 224

# ---- pose embedding ----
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
    steps: int = 30_000
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 5000
    seed: int = 42

    K_min: int = 1
    K_max: int = 8

    cfg_dropout_p: float = 0.10
    pose_dropout_p: float = 0.20

    # ---- early-stopping probe ----
    probe_at_step: int = 5_000        # save a probe checkpoint at this step
    # then run diag_01 against it manually to see if mode-collapse is gone


@dataclass
class SampleCfg:
    n_samples: int = 4
    mc_resolution: int = 192
    sdf_clamp: float = 0.1
    cfg_guidance_scale: float = 1.5


@dataclass
class Phase8Cfg:
    dit: DiTCfg = field(default_factory=DiTCfg)
    diffusion: DiffusionCfg = field(default_factory=DiffusionCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    device: str = "cuda"


CFG = Phase8Cfg()
