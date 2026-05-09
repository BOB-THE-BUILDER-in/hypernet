"""Phase 3 hypernet configuration."""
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
    latent_dim: int = 128
    trunk_hidden: int = 512
    trunk_layers: int = 3
    head_hidden: int = 256
    head_layers: int = 3
    # bumped from 1e-3 to 1e-1 — heads start with non-trivial scale,
    # don't have to grow from near-zero before gradients become useful
    head_final_init_scale: float = 1e-1


@dataclass
class TrainCfg:
    n_objects: int = -1
    batch_size: int = 16
    steps: int = 20_000
    # bumped from 1e-4 to 5e-4 — 5x more aggressive on the 9M-param hypernet
    lr_hypernet: float = 5e-4
    lr_latents: float = 1e-3
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 200
    save_every: int = 5000
    seed: int = 42
    # bumped from 0.1 to 0.3 — late training keeps moving
    lr_floor_frac: float = 0.3
    ema_decay: float = 0.999


@dataclass
class Phase3Cfg:
    hypernet: HypernetCfg = field(default_factory=HypernetCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    device: str = "cuda"


CFG = Phase3Cfg()
