"""Phase 0 configuration. All hyperparameters in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path("/workspace/hypernet")
SDF_SAMPLES_DIR = PROJECT_ROOT / "data" / "sdf_samples"
RESULTS_DIR = PROJECT_ROOT / "phase0_results"


@dataclass
class CapacityCfg:
    """Diagnostic 1: per-patch capacity sweep.

    Sweep includes h=90 (your locked full-shape recipe) as a SANITY CHECK
    upper bound — if even h=90 can't fit one patch, something is wrong with
    the patch decomposition itself, not the SIREN.

    Lower end (h=16, h=24) is where the actual answer is expected to live:
    a patch covers 1/512 of [-1,1]^3 with much simpler local geometry than
    a full shape, so the right per-patch capacity is much smaller than the
    full-shape recipe.
    """
    obj_id: int = 0                          # which object to use for capacity test
    n_patches_per_class: int = 3             # 3 surface + 3 interior + 3 empty

    # SIREN_SDF arg names: hidden_features, hidden_layers, omega_0
    sweep_hidden_features: tuple = (16, 24, 32, 48, 64, 90)
    sweep_hidden_layers: tuple = (3,)        # match locked recipe (hidden_layers=3)
    omega_0: float = 30.0

    steps: int = 2000
    batch_size: int = 4096
    lr: float = 1e-4

    # Pass criterion: at least one config achieves
    #   mse < pass_mse with params < max_params on a surface patch.
    # If only larger configs pass, we still accept but flag — the smallest
    # passing is the recommendation for Diagnostic 2.
    pass_mse: float = 1e-3
    max_params: int = 5000   # generous; smallest passer is what gets picked
    seed: int = 42


@dataclass
class CoherenceCfg:
    """Diagnostic 2: weight-space coherence across objects."""
    n_objects: int = 10                      # use all 10
    cell_index: tuple = (4, 4, 4)            # likely-surface central cell
    fallback_cells: tuple = (
        (3, 4, 4), (4, 3, 4), (4, 4, 3),
        (5, 4, 4), (4, 5, 4), (4, 4, 5),
        (3, 3, 4), (3, 4, 3), (4, 3, 3),
    )
    # patch-MLP config — defaults are conservative; overwrite via Diagnostic 1 winner
    hidden_features: int = 32
    hidden_layers: int = 3
    omega_0: float = 30.0

    # anchor training
    anchor_steps: int = 3000
    anchor_obj: int = 0
    anchor_lr: float = 1e-4

    # per-object fine-tune
    finetune_steps: int = 500
    finetune_lr: float = 5e-5
    batch_size: int = 4096

    # geometric distance metric: 'sdf_l1' compares SDF values at shared query points
    geom_metric: str = "sdf_l1"
    n_geom_query: int = 20000
    pass_correlation: float = 0.5
    seed: int = 42


@dataclass
class Phase0Cfg:
    capacity: CapacityCfg = field(default_factory=CapacityCfg)
    coherence: CoherenceCfg = field(default_factory=CoherenceCfg)
    device: str = "cuda"


CFG = Phase0Cfg()
