"""Phase 10: weight-space autoencoder.

Goal: compress the 199 ReLU+PE weight vectors into a low-dim latent space
that the DiT can predict tractably. Then phase11 trains the DiT on
predict-latent-from-image instead of predict-54785-weights-from-image.

Why: diag_05 showed pairwise cos = 0.96 across 199 shapes, with per-shape
variation smeared across ~50,000 dimensions. DiT can't learn that signal
with 199 examples. The AE concentrates the signal: 50,000 dims * 0.001
variance becomes 64 dims * ~0.5 variance. Conditioning becomes much
easier.

Architecture: simple MLP autoencoder (no convolutions, no transformer).
We have 976 weight vectors total but only 199 are paired with images,
so we train the AE on ALL 976 to maximize the prior, then later use only
the 199 paired ones for DiT training.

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
    latent_dim: int = 256                # latent bottleneck
    hidden: int = 1024                   # encoder/decoder hidden dim
    n_hidden: int = 3                    # blocks of (Linear -> ReLU)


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
