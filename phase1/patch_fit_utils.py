"""
Phase 1 patch fitting utilities.

Three responsibilities:
  1. Per-shape normalization: rescale each shape's SDF samples so its surface
     fills [-1, 1]^3 with margin. Without this, shapes that sit far from the
     origin produce mostly-empty patches.
  2. Patch extraction: same logic as Phase 0 patch_utils, plus per-shape norm.
  3. fit_one_patch: takes (points, sdf), an initial state_dict (anchor),
     fine-tunes a SIREN_SDF, returns flattened weights + final MSE.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# import SIREN_SDF from phase0 (we keep it as the canonical class)
_PHASE0 = Path(__file__).resolve().parents[1] / "phase0"
if str(_PHASE0) not in sys.path:
    sys.path.insert(0, str(_PHASE0))
from siren_sdf import SIREN_SDF  # noqa: E402

from .configs import (  # noqa: E402
    GRID_RES, WORLD_MIN, WORLD_MAX, CELL_EDGE, CFG,
)


# ---------------------------------------------------------------- normalization

def normalize_to_unit(points: np.ndarray, sdf: np.ndarray,
                     target_half_extent: float = 0.95
                     ) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Per-shape renormalization based on the surface (where |sdf| is smallest).

    Strategy:
      1. Identify "near-surface" points (|sdf| < threshold).
      2. Center: subtract surface centroid from all points.
      3. Scale: divide everything by max coordinate magnitude / target_half_extent
         so the surface fits in [-target_half_extent, target_half_extent]^3.
      4. SDF values get scaled by the same factor (since SDF is in world units).

    Returns (points_norm, sdf_norm, transform_dict). transform_dict stores
    center and scale so we can map back to the original frame for reconstruction.
    """
    near_mask = np.abs(sdf) < 0.02
    if near_mask.sum() < 100:
        # fall back to all points
        near_mask = np.ones_like(sdf, dtype=bool)
    surface_pts = points[near_mask]
    center = surface_pts.mean(axis=0).astype(np.float32)
    pts_centered = points - center
    # scale so surface points fit in [-target, target]^3
    surface_centered = surface_pts - center
    max_extent = float(np.abs(surface_centered).max() + 1e-8)
    scale = target_half_extent / max_extent
    pts_norm = pts_centered * scale
    sdf_norm = sdf * scale
    transform = dict(center=center.tolist(), scale=float(scale))
    return pts_norm.astype(np.float32), sdf_norm.astype(np.float32), transform


# ---------------------------------------------------------------- patch utils

def cell_bounds(i: int, j: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([
        WORLD_MIN + i * CELL_EDGE,
        WORLD_MIN + j * CELL_EDGE,
        WORLD_MIN + k * CELL_EDGE,
    ], dtype=np.float32)
    return lo, lo + CELL_EDGE


def world_to_local(points: np.ndarray, i: int, j: int, k: int) -> np.ndarray:
    lo, hi = cell_bounds(i, j, k)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return ((points - center) / half).astype(np.float32)


def extract_patch(points: np.ndarray, sdf: np.ndarray,
                  i: int, j: int, k: int,
                  pad_world: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract (points_local, sdf) for patch (i, j, k).

    pad_world > 0 includes points up to that distance OUTSIDE the cell, so
    neighboring patches see overlapping training data. Padded points map to
    local coords slightly outside [-1, 1] — SIREN handles this fine since
    sin activations are well-defined everywhere.
    """
    lo, hi = cell_bounds(i, j, k)
    if pad_world > 0:
        lo = lo - pad_world
        hi = hi + pad_world
    mask = np.all((points >= lo) & (points < hi), axis=-1)
    pts = points[mask]
    sdfv = sdf[mask]
    if len(pts) == 0:
        return pts.astype(np.float32), sdfv.astype(np.float32)
    return world_to_local(pts, i, j, k), sdfv.astype(np.float32)


def is_active_patch(sdf_vals: np.ndarray, near_thresh: float = 0.02,
                    min_near: int = 30, min_total: int = 50) -> bool:
    """A cell is 'active' if it contains real surface geometry, not just
    uniform-noise far from any surface.

    Criteria:
      - At least min_total points in the cell, AND
      - At least min_near of those have |sdf| < near_thresh (i.e. close to
        the surface).

    Empty cells (uniform points all far from surface) and sparse cells get
    marked inactive, replaced with the anchor weights as a placeholder.
    """
    if len(sdf_vals) < min_total:
        return False
    n_near = int((np.abs(sdf_vals) < near_thresh).sum())
    return n_near >= min_near


def all_cells() -> list[tuple[int, int, int]]:
    return [(i, j, k) for i in range(GRID_RES)
            for j in range(GRID_RES) for k in range(GRID_RES)]


# ---------------------------------------------------------------- model utils

def make_patch_siren(device: str) -> SIREN_SDF:
    cfg = CFG.patch_siren
    return SIREN_SDF(
        in_features=cfg.in_features,
        hidden_features=cfg.hidden_features,
        hidden_layers=cfg.hidden_layers,
        omega_0=cfg.omega_0,
    ).to(device)


def flatten_state_dict(state_dict) -> torch.Tensor:
    """Concatenate all parameters into a single 1D tensor (CPU)."""
    parts = [p.detach().cpu().reshape(-1) for p in state_dict.values()]
    return torch.cat(parts)


def unflatten_to_state_dict(flat: torch.Tensor, ref_model: SIREN_SDF):
    """Inverse of flatten_state_dict — uses ref_model to know shapes."""
    out = {}
    cursor = 0
    for name, p in ref_model.state_dict().items():
        n = p.numel()
        out[name] = flat[cursor:cursor + n].view_as(p)
        cursor += n
    return out


# ---------------------------------------------------------------- fitting

def fit_one_patch(pts_local: np.ndarray, sdf_vals: np.ndarray,
                  anchor_state: dict, device: str,
                  steps: int, lr: float, batch_size: int,
                  sdf_clamp: float = 0.1) -> tuple[torch.Tensor, float]:
    """
    Fine-tune one patch-SIREN starting from anchor_state.
    Returns (flat_weights_cpu, final_mse).

    Uses the locked recipe: L1 loss, multi-scale noise, cosine LR, SDF clamp.
    """
    model = make_patch_siren(device)
    model.load_state_dict(anchor_state)

    pts_t = torch.from_numpy(pts_local).to(device)
    sdf_t = torch.from_numpy(sdf_vals).to(device).unsqueeze(-1)
    sdf_t_c = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
    n = pts_t.shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        x = pts_t[idx]
        if step % 3 == 0:
            x = x + torch.randn_like(x) * 0.005
        elif step % 3 == 1:
            x = x + torch.randn_like(x) * 0.02
        y = sdf_t_c[idx]
        pred = torch.clamp(model(x), -sdf_clamp, sdf_clamp)
        loss = F.l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        pred = torch.clamp(model(pts_t), -sdf_clamp, sdf_clamp)
        target = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
        mse = float(((pred - target) ** 2).mean().item())

    flat = flatten_state_dict(model.state_dict())
    return flat, mse


# ---------------------------------------------------------------- io

def load_obj_samples(obj_id: int) -> tuple[np.ndarray, np.ndarray]:
    from .configs import SDF_SAMPLES_DIR
    path = SDF_SAMPLES_DIR / f"obj_{obj_id:04d}.npz"
    data = np.load(path)
    return data["points"].astype(np.float32), data["sdf"].astype(np.float32)
