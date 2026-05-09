"""Phase 2 configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")
PHASE1_DIR = PROJECT_ROOT / "phase1_results"
GRIDS_DIR = PHASE1_DIR / "patch_grids"
ANCHOR_PATH = PHASE1_DIR / "anchor_patch.pt"

PHASE2_DIR = PROJECT_ROOT / "phase2_results"
NORM_STATS_PATH = PHASE2_DIR / "norm_stats.pt"
DIT_CKPT_PATH = PHASE2_DIR / "dit.pt"
SAMPLES_DIR = PHASE2_DIR / "samples"


# ---- shape grid layout (must match phase1) ----
GRID_RES = 8
N_CELLS = GRID_RES ** 3                # 512
TOKEN_DIM_RAW = 3329                   # patch-SIREN flat weights (hf=32, hl=3)

# ---- Option A: one token per cell. NO CHUNKING. ----
# Each token = one cell's full flattened SIREN weights.
# Tradeoff vs chunking:
#   - 8x fewer tokens (512 vs 4096) → 64x cheaper attention, faster training
#   - 8x larger token dim (3329 vs 417) → bigger input projection
#   - Tokens have semantic identity ("this cell's SIREN") → easier for attention
N_CHUNKS = 1
CHUNK_DIM = TOKEN_DIM_RAW              # 3329 (full cell weights)
PADDED_TOKEN_DIM = TOKEN_DIM_RAW       # no padding needed
N_TOKENS = N_CELLS                     # 512


@dataclass
class DiTCfg:
    """DiT for unconditional generation on per-cell tokens.

    Each shape becomes 512 tokens of dim 3329 (one full SIREN per token).
    d_model bumped to 768 to give the input projection more capacity:
    3329 -> 768 retains 23% of input dim, vs the current 417 -> 384 (92%).
    Compression matters less when tokens have semantic identity.
    """
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 12              # 768 / 64 = 12 heads of dim 64
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    # token dimensions (no chunking)
    token_in_dim: int = TOKEN_DIM_RAW       # 3329
    n_tokens: int = N_TOKENS                # 512
    n_cells: int = N_CELLS                  # 512
    n_chunks: int = N_CHUNKS                # 1
    grid_res: int = GRID_RES                # 8


@dataclass
class FlowCfg:
    """Rectified flow training config.

    Forward: x_t = (1-t) * noise + t * data, t in [0,1]
    Target:  v   = data - noise
    Predict: v_pred = model(x_t, t, ...)
    Loss:    MSE(v_pred, v)

    Inference: integrate dx/dt = v_pred from t=0 (noise) to t=1 (data),
    typically with simple Euler in N steps.
    """
    n_inference_steps: int = 16


@dataclass
class TrainCfg:
    n_objects: int = -1            # -1 = auto-discover from grids on disk
    batch_size: int = 4            # batches OF SHAPES; 4 shapes/step
    steps: int = 10_000
    lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 200
    grad_clip: float = 1.0
    log_every: int = 100
    save_every: int = 2000
    seed: int = 42


@dataclass
class SampleCfg:
    n_samples: int = 4
    mc_resolution: int = 192
    sdf_clamp: float = 0.1


@dataclass
class Phase2Cfg:
    dit: DiTCfg = field(default_factory=DiTCfg)
    flow: FlowCfg = field(default_factory=FlowCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    device: str = "cuda"


CFG = Phase2Cfg()
