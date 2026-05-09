"""Per-shape ReLU+PE MLP fitting configuration.

Same role as phase1_pershape (one decoder per shape, warm-started from an
anchor) but with ReLU+PositionalEncoding architecture instead of SIREN.

Why ReLU+PE: weight perturbation benchmark on obj_0119 showed SIREN's
sin(omega_0 * Wx) amplifies weight errors catastrophically. At rel_sigma=0.17
the SIREN SDF turns into noise (vertex count explodes from 26K to 500K, surface
err 0.04 -> 0.46). ReLU+PE degrades smoothly: at the same noise level it's
still 23K verts and err 0.0096. ~50x more robust to weight perturbation.

For weight-space diffusion this matters more than peak fit fidelity.

Architecture (matched param count to existing 25K SIREN scale, but slightly
larger because ReLU+PE needs more capacity for similar fit quality):
  hidden=128, n_hidden_layers=3, num_frequencies=6
  PE input dim = 3 + 6*6 = 39
  Params: 39*128+128 + 3*(128*128+128) + 128+1 = 5,120 + 49,536 + 129 = 54,785
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

# input data — same as phase1_pershape
SDF_SAMPLES_DIR = PROJECT_ROOT / "data" / "sdf_samples"

# outputs
RESULTS_DIR = PROJECT_ROOT / "phase1_relu_pershape_results"
DECODERS_DIR = RESULTS_DIR / "relu_decoders"
ANCHOR_PATH = RESULTS_DIR / "anchor_relu.pt"
RECON_DIR = RESULTS_DIR / "reconstructions"


# ---- ReLU+PE architecture (must match across all shapes) ----
HIDDEN = 128
N_HIDDEN_LAYERS = 3
NUM_FREQUENCIES = 6
PE_OUT_DIM = 3 + 6 * NUM_FREQUENCIES   # 39

# 5,120 + 49,536 + 129 = 54,785
DECODER_PARAMS_RAW = (
    PE_OUT_DIM * HIDDEN + HIDDEN
    + N_HIDDEN_LAYERS * (HIDDEN * HIDDEN + HIDDEN)
    + HIDDEN + 1
)


@dataclass
class TrainCfg:
    n_objects: int = -1            # -1 = auto-discover all available npz files
    n_epochs: int = 200
    batch_size_pts: int = 16384
    lr: float = 1e-4               # cosine to 0
    weight_decay: float = 0.0
    sdf_clamp: float = 0.1
    # multi-scale near-surface noise (matches the SIREN spec for fairness)
    noise_scales: tuple = (0.0,)
    # batched fitting: how many shapes to train simultaneously
    batch_shapes: int = 4
    seed: int = 42
    log_every_epochs: int = 20


@dataclass
class AnchorCfg:
    # The anchor is fit to a synthetic plane SDF, same as phase1_pershape.
    n_samples: int = 200_000
    n_epochs: int = 400
    batch_size_pts: int = 16384
    lr: float = 1e-4
    sdf_clamp: float = 0.1


@dataclass
class Phase1ReLUCfg:
    train: TrainCfg = field(default_factory=TrainCfg)
    anchor: AnchorCfg = field(default_factory=AnchorCfg)
    device: str = "cuda"


CFG = Phase1ReLUCfg()
