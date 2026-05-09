"""Phase 10: weight-space autoencoder, latent_dim=256.

Bumped from 128 -> 256 because at 128:
  - obj_0000 marching cubes failed (SDF had no zero crossing after AE)
  - obj_0100 collapsed to a blob (lost topology)
The reconstruction MSE numbers looked good (cos~0.99) but ReLU+PE is
highly sensitive to which dimensions take the error. Larger latent gives
the AE more headroom to preserve shape-critical info per shape.

Run:
    cd /workspace/hypernet
    python -m phase10_weight_autoencoder.step_10_train_ae
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

DECODERS_DIR = PROJECT_ROOT / "phase1_relu_pershape_results" / "relu_decoders"
PHASE10_DIR = PROJECT_ROOT / "phase10_results"
AE_CKPT_PATH = PHASE10_DIR / "ae.pt"
LATENTS_PATH = PHASE10_DIR / "latents.pt"


DECODER_PARAMS_RAW = 54_785


@dataclass
class AECfg:
    weight_dim: int = DECODER_PARAMS_RAW
    latent_dim: int = 256                # was 128
    hidden: int = 1024
    n_hidden: int = 3


@dataclass
class AETrainCfg:
    n_epochs: int = 2000
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup: int = 100
    log_every: int = 50
    seed: int = 42


@dataclass
class Phase10Cfg:
    ae: AECfg = field(default_factory=AECfg)
    train: AETrainCfg = field(default_factory=AETrainCfg)
    device: str = "cuda"


CFG = Phase10Cfg()
