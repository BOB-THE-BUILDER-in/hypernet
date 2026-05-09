"""Per-shape SIREN fitting configuration.

Architecture matches the locked Phase 1 patch-SIREN spec (h=90, hl=3, omega_0=30)
but applied to whole shapes instead of cells. Each shape becomes one ~25K-param
SIREN that maps xyz -> SDF.

This is the HyperDiffusion-equivalent representation, but with SIREN instead
of ReLU+PE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")
PHASE1_DIR = PROJECT_ROOT / "phase1_results"

# we share the SDF samples directory used by the per-cell phase1
SDF_SAMPLES_DIR = PROJECT_ROOT / "data" / "sdf_samples"

# new outputs for per-shape SIRENs
PERSHAPE_DIR = PROJECT_ROOT / "phase1_pershape_results"
ANCHOR_PATH = PERSHAPE_DIR / "anchor_shape.pt"
SHAPES_DIR = PERSHAPE_DIR / "shape_sirens"
RECON_DIR = PERSHAPE_DIR / "reconstructions"


@dataclass
class ShapeSirenCfg:
    """Locked spec from earlier hypernet pipeline experiments."""
    in_features: int = 3
    hidden_features: int = 90
    hidden_layers: int = 3
    omega_0: float = 30.0


@dataclass
class FitCfg:
    """Per-shape fitting hyperparameters."""
    n_objects: int = 200             # subset for fast iteration
    epochs: int = 200                # passes through SDF samples
    batch_size_pts: int = 16384      # points per training step
    finetune_lr: float = 1e-4        # cosine decay to 0
    sdf_clamp: float = 0.1
    target_half_extent: float = 0.95 # rescale shape so surface fits [-0.95, 0.95]^3
    seed: int = 42

    # batched fitting: fit B shapes simultaneously
    batch_size_shapes: int = 4

    # multi-scale gaussian noise on input points (cycle every 3 steps)
    noise_std_small: float = 0.005
    noise_std_med: float = 0.02
    noise_std_large: float = 0.1


@dataclass
class AnchorCfg:
    """Anchor SIREN training config — synthetic planar SDF."""
    n_synthetic_samples: int = 20_000
    steps: int = 3000
    lr: float = 1e-4
    log_every: int = 500


@dataclass
class ReconCfg:
    """Reconstruction (single-MLP marching cubes) config."""
    mc_resolution: int = 192
    sdf_clamp: float = 0.1


@dataclass
class PerShapeCfg:
    siren: ShapeSirenCfg = field(default_factory=ShapeSirenCfg)
    fit: FitCfg = field(default_factory=FitCfg)
    anchor: AnchorCfg = field(default_factory=AnchorCfg)
    recon: ReconCfg = field(default_factory=ReconCfg)
    device: str = "cuda"


CFG = PerShapeCfg()
