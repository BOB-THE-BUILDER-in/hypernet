"""Phase 11: DeepSDF-style shared decoder + per-shape latent codes.

Architecture:
  - One shared decoder MLP, ReLU + PE.
  - One learnable 64-dim latent per shape, trained jointly with the decoder.
  - Forward: f_shared(concat(latent, PE(xyz))) -> SDF
  - Each shape is identified by which row of the latent table it points to.

Compared to phase1 per-shape decoders:
  - Per-shape variation now lives in 64-dim latent space (instead of 54,785-dim
    weight space). Shapes are forced to differ at the level of the design.
  - One trained set of decoder weights for all shapes (not 199 separate copies).
  - Downstream DiT will eventually predict 64-dim latents — much more
    tractable than predicting 54,785 weights.

Pilot mode:
  Set N_PILOT_SHAPES to a small number (e.g. 10-20) for fast initial
  validation. Once satisfied, set to -1 to use all available shapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

# Reuse the SDF samples at the canonical path
SDF_SAMPLES_DIR = PROJECT_ROOT / "data" / "sdf_samples"
# Mirror also exists at /workspace/dataset/sdf_samples — use whichever has
# data; the script auto-detects.

PHASE11_DIR = PROJECT_ROOT / "phase11_results"
DECODER_CKPT_PATH = PHASE11_DIR / "shared_decoder.pt"
LATENTS_PATH = PHASE11_DIR / "shape_latents.pt"
RECON_DIR = PHASE11_DIR / "reconstructions"


# ---- shared decoder architecture ----
LATENT_DIM = 64
NUM_FREQUENCIES = 6                          # PE bands
PE_OUT_DIM = 3 + 6 * NUM_FREQUENCIES          # 39
DECODER_HIDDEN = 512
DECODER_N_HIDDEN_LAYERS = 8
DECODER_INPUT_DIM = LATENT_DIM + PE_OUT_DIM   # 64 + 39 = 103


@dataclass
class TrainCfg:
    n_pilot_shapes: int = -1                  # set to -1 for all available
    n_epochs: int = 1500
    batch_size_pts: int = 8192               # points per shape per step
    n_shapes_per_step: int = 4                # shapes processed each step
    lr_decoder: float = 5e-4
    lr_latent: float = 1e-3                   # latents typically need higher LR
    weight_decay: float = 0.0
    warmup_steps: int = 500
    sdf_clamp: float = 0.1
    latent_init_std: float = 0.01             # latents start near zero
    latent_l2_weight: float = 1e-5            # regularizer to keep latents tight
    seed: int = 42
    log_every_epochs: int = 100


@dataclass
class Phase11Cfg:
    train: TrainCfg = field(default_factory=TrainCfg)
    device: str = "cuda"


CFG = Phase11Cfg()
