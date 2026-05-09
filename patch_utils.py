"""
Phase 0 patch utilities.

The shape lives in [-1, 1]^3 (matches your data/sdf_samples/obj_NN.npz convention).
We divide it into a GRID_RES^3 uniform grid. Each cell has:
  - integer index (i, j, k) with i, j, k in [0, GRID_RES)
  - center in world coordinates
  - bounding box in world coordinates

For Phase 0 we use GRID_RES = 8 -> 512 cells, edge length = 2 / 8 = 0.25.

For per-patch fitting we extract points whose world coords fall inside the
cell's bounding box, then map them to LOCAL coords in [-1, 1]^3 (so each tiny
patch-MLP sees the same input range regardless of where the patch sits in
world space). SDF values are NOT remapped — they stay in world units.

Why local coords: with shared input range we can warm-start one anchor
patch-MLP and have its weights mean roughly the same thing across all 512
cells. World-coord input would mean each patch-MLP has to learn what its own
chunk of space looks like, which defeats the purpose of warm-starting.
"""
from __future__ import annotations

import numpy as np
import torch


GRID_RES = 8
WORLD_MIN = -1.0
WORLD_MAX = 1.0
CELL_EDGE = (WORLD_MAX - WORLD_MIN) / GRID_RES  # 0.25 for GRID_RES=8


def cell_bounds(i: int, j: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) world-coord bounds of cell (i, j, k), each shape (3,)."""
    lo = np.array([
        WORLD_MIN + i * CELL_EDGE,
        WORLD_MIN + j * CELL_EDGE,
        WORLD_MIN + k * CELL_EDGE,
    ], dtype=np.float32)
    hi = lo + CELL_EDGE
    return lo, hi


def cell_center(i: int, j: int, k: int) -> np.ndarray:
    lo, hi = cell_bounds(i, j, k)
    return 0.5 * (lo + hi)


def points_in_cell(points: np.ndarray, i: int, j: int, k: int) -> np.ndarray:
    """Boolean mask: which points (N, 3) fall inside cell (i, j, k)."""
    lo, hi = cell_bounds(i, j, k)
    return np.all((points >= lo) & (points < hi), axis=-1)


def world_to_local(points: np.ndarray, i: int, j: int, k: int) -> np.ndarray:
    """Map points inside cell (i,j,k) from world to local coords in [-1, 1]^3."""
    lo, hi = cell_bounds(i, j, k)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return (points - center) / half  # in [-1, 1] if point was inside cell


def extract_patch(points: np.ndarray, sdf: np.ndarray,
                  i: int, j: int, k: int,
                  pad_world: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract (points_local, sdf) for patch (i, j, k).
    pad_world > 0 includes points slightly outside the cell (useful for
    boundary-consistency experiments later; Phase 0 default is 0).

    Returns local-coord points in [-1-pad', 1+pad']^3 and SDF in original units.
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
    pts_local = world_to_local(pts, i, j, k)
    return pts_local.astype(np.float32), sdfv.astype(np.float32)


def patch_summary(points: np.ndarray, sdf: np.ndarray) -> dict:
    """Summary stats for a patch's SDF samples; helps classify patches."""
    if len(points) == 0:
        return dict(n=0, frac_inside=0.0, frac_near=0.0,
                    sdf_min=0.0, sdf_max=0.0, sdf_abs_mean=0.0)
    n = len(points)
    inside = (sdf < 0).sum()
    near = (np.abs(sdf) < 0.02).sum()  # within 2% of normalized world
    return dict(
        n=int(n),
        frac_inside=float(inside) / n,
        frac_near=float(near) / n,
        sdf_min=float(sdf.min()),
        sdf_max=float(sdf.max()),
        sdf_abs_mean=float(np.abs(sdf).mean()),
    )


def classify_patch(summary: dict, near_thresh: float = 0.05) -> str:
    """Rough classification for picking diverse diagnostic patches."""
    if summary["n"] < 50:
        return "empty"
    if summary["frac_near"] > near_thresh:
        return "surface"
    if summary["frac_inside"] > 0.9:
        return "interior"
    return "exterior"


def all_cell_indices() -> list[tuple[int, int, int]]:
    out = []
    for i in range(GRID_RES):
        for j in range(GRID_RES):
            for k in range(GRID_RES):
                out.append((i, j, k))
    return out


def to_torch(arr: np.ndarray, device: str = "cuda") -> torch.Tensor:
    return torch.from_numpy(arr).to(device)
