"""Phase 6: image-conditioned weight-space DDPM on ReLU+PE decoders.

Inputs:
  - 976 trained ReLU+PE decoders at phase1_relu_pershape_results/relu_decoders/
    Each is a 54,785-dim flat weight vector.
  - 12,736 multiview renders at phase5_results/multiview/  (199 objects ×
    64 views; the dataset auto-discovers what overlaps with the decoder set).
  - DINOv2-base /14 image features (extracted once via step_05).

Output:
  - DiT that, given a DINOv2 image feature, denoises Gaussian noise into a
    54,785-dim ReLU+PE weight vector. Loaded into the architecture, marching-
    cubed, gives a 3D mesh.

Architecture (mirrors phase2 but with image conditioning):
  - 8 tokens of 6,849 dim each, padded from 54,785 -> 54,792 (7 padding zeros).
  - DiT-style transformer, AdaLN-Zero modulation conditioned on
    (timestep_embedding + image_feature_projection).
  - DDPM cosine schedule, T=500, x_0 prediction, same as phase2.
  - DDIM sampler with N steps for inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math


PROJECT_ROOT = Path("/workspace/hypernet")

# inputs
DECODERS_DIR = PROJECT_ROOT / "phase1_relu_pershape_results" / "relu_decoders"
ANCHOR_PATH = PROJECT_ROOT / "phase1_relu_pershape_results" / "anchor_relu.pt"
MULTIVIEW_DIR = PROJECT_ROOT / "phase5_results" / "multiview"

# outputs
PHASE6_DIR = PROJECT_ROOT / "phase6_results"
DINO_FEATURES_PATH = PHASE6_DIR / "dino_features.pt"
NORM_STATS_PATH = PHASE6_DIR / "norm_stats.pt"
DIT_CKPT_PATH = PHASE6_DIR / "dit.pt"
SAMPLES_DIR = PHASE6_DIR / "samples"


# ---- decoder weight-vector dim (must match phase1_relu_pershape) ----
DECODER_PARAMS_RAW = 54_785

# ---- tokenization: 8 tokens, ceil(54785/8) = 6849 dim each, pad with 7 zeros
N_TOKENS = 8
TOKEN_DIM = math.ceil(DECODER_PARAMS_RAW / N_TOKENS)      # 6849
PADDED_DIM = N_TOKENS * TOKEN_DIM                         # 54792
assert PADDED_DIM >= DECODER_PARAMS_RAW, (
    f"PADDED_DIM={PADDED_DIM} < DECODER_PARAMS_RAW={DECODER_PARAMS_RAW}"
)


# ---- DINOv2 image feature dim ----
DINO_MODEL = "dinov2_vitb14"                 # base /14, 768-dim CLS
IMAGE_FEATURE_DIM = 768
IMAGE_RESOLUTION = 224                       # DINOv2 input size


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


@dataclass
class DiffusionCfg:
    """DDPM + DDIM, matching HyperDiffusion / phase2."""
    num_train_timesteps: int = 500
    num_inference_steps: int = 50
    schedule: str = "cosine"
    prediction_target: str = "x_0"


@dataclass
class TrainCfg:
    n_objects: int = -1                      # -1 = auto-discover
    batch_size: int = 16
    steps: int = 30_000                      # more than phase2 because more data
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 5000
    seed: int = 42
    # classifier-free guidance: drop image conditioning with this prob during
    # training so we can guide at inference. 0.0 = always conditioned.
    cfg_dropout_p: float = 0.1


@dataclass
class SampleCfg:
    n_samples: int = 4
    mc_resolution: int = 192
    sdf_clamp: float = 0.1
    cfg_guidance_scale: float = 1.5          # 1.0 = no guidance, larger = stronger


@dataclass
class Phase6Cfg:
    dit: DiTCfg = field(default_factory=DiTCfg)
    diffusion: DiffusionCfg = field(default_factory=DiffusionCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    device: str = "cuda"


CFG = Phase6Cfg()