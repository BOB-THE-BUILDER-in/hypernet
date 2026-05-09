"""Phase 1 configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")
SDF_SAMPLES_DIR = PROJECT_ROOT / "data" / "sdf_samples"
WATERTIGHT_DIR = PROJECT_ROOT / "data" / "watertight"
PHASE1_DIR = PROJECT_ROOT / "phase1_results"
ANCHOR_PATH = PHASE1_DIR / "anchor_patch.pt"
GRIDS_DIR = PHASE1_DIR / "patch_grids"
RECON_DIR = PHASE1_DIR / "reconstructions"


# ---- patch grid (matches Phase 0 conventions) ----
GRID_RES = 8
WORLD_MIN = -1.0
WORLD_MAX = 1.0
CELL_EDGE = (WORLD_MAX - WORLD_MIN) / GRID_RES  # 0.25


@dataclass
class PatchSirenCfg:
    """Patch-SIREN config — bumped to hf=32 from Phase 0 hf=24 to reduce
    per-patch SDF oscillation. With omega_0=30 SIREN, low capacity produces
    high-frequency wiggle in the output that creates marching-cubes foam."""
    in_features: int = 3
    hidden_features: int = 32
    hidden_layers: int = 3
    omega_0: float = 30.0


@dataclass
class AnchorCfg:
    """Train one neutral anchor on a synthetic patch (planar SDF)."""
    n_samples: int = 20000
    steps: int = 3000
    lr: float = 1e-4
    batch_size: int = 4096
    sdf_clamp: float = 0.1
    seed: int = 42


@dataclass
class FitCfg:
    """Per-patch fine-tuning from anchor."""
    n_objects: int = 976                      # obj_00..obj_09
    finetune_steps: int = 800                # bumped from 300 — patches need more
                                             # convergence for smooth (not oscillating) SDF
    finetune_lr: float = 1e-4                # bumped from 5e-5 with longer schedule
    batch_size: int = 4096
    sdf_clamp: float = 0.1
    # active patch criterion (replaces raw min_points_to_fit):
    # a cell is "active" only if it contains enough NEAR-SURFACE points to
    # learn meaningful local geometry. Cells with mostly uniform-noise far
    # from any surface get marked inactive (anchor weights as placeholder).
    near_surface_thresh: float = 0.02        # |sdf| < this counts as near-surface
    min_near_surface_points: int = 30        # need this many for "active"
    min_total_points: int = 50               # AND total points >= this
    # per-shape renormalization: re-center to surface centroid, rescale so max
    # half-extent = 0.95 (small margin inside [-1,1])
    target_half_extent: float = 0.95
    # PATCH OVERLAP for boundary consistency.
    # Each patch trains on points up to pad_world outside its cell, so
    # neighboring patches converge to the same SDF in the overlap region.
    # At reconstruction time, points within pad_world of a boundary are
    # evaluated by multiple patches and blended (partition of unity).
    # Cell edge = 0.25; pad_world = 0.05 means 20% overlap each side.
    pad_world: float = 0.05
    seed: int = 42


@dataclass
class ReconCfg:
    """Reconstruction verification."""
    mc_resolution: int = 192                 # marching cubes grid; 192³ for speed
    eval_n_points: int = 100000              # GT comparison points
    sdf_clamp: float = 0.1


@dataclass
class Phase1Cfg:
    patch_siren: PatchSirenCfg = field(default_factory=PatchSirenCfg)
    anchor: AnchorCfg = field(default_factory=AnchorCfg)
    fit: FitCfg = field(default_factory=FitCfg)
    recon: ReconCfg = field(default_factory=ReconCfg)
    device: str = "cuda"


CFG = Phase1Cfg()
