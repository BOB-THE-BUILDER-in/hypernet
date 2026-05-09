"""Phase 3 hypernet configuration with input jitter."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")

PERSHAPE_DIR = PROJECT_ROOT / "phase1_pershape_results"
SHAPES_DIR = PERSHAPE_DIR / "shape_sirens"
ANCHOR_PATH = PERSHAPE_DIR / "anchor_shape.pt"

PHASE3_DIR = PROJECT_ROOT / "phase3_results"
HYPERNET_CKPT_PATH = PHASE3_DIR / "hypernet.pt"


@dataclass
class HypernetCfg:
    latent_dim: int = 256
    trunk_hidden: int = 1024
    trunk_layers: int = 3
    head_hidden: int = 512
    head_layers: int = 3
    head_final_init_scale: float = 1e-1


@dataclass
class TrainCfg:
    n_objects: int = -1                # all 199
    batch_size: int = 16
    steps: int = 400_000
    lr_hypernet: float = 5e-4
    lr_latents: float = 1e-3
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 2000
    save_every: int = 50000
    seed: int = 42
    lr_floor_frac: float = 0.3
    ema_decay: float = 0.999
    latent_l2_weight: float = 0.0
    # NEW: jitter Gaussian noise added to latents during training
    # forces hypernet to be smooth in neighborhood around each z_i
    latent_jitter_sigma: float = 0.05


@dataclass
class Phase3Cfg:
    hypernet: HypernetCfg = field(default_factory=HypernetCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    device: str = "cuda"


CFG = Phase3Cfg()
