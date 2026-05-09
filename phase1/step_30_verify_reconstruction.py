"""
Phase 1 step 30: Verify reconstruction quality.

For each shape:
  1. Load its patch grid.
  2. Build a 192³ query grid in [-1, 1]^3 (the post-normalization frame).
  3. For each query point, find which cell it's in, look up that cell's
     patch-SIREN weights, evaluate locally → SDF value.
  4. Run marching cubes on the resulting 192³ SDF volume → mesh.
  5. Compare to ground truth: sample N points, evaluate predicted SDF vs.
     true SDF (after applying the same normalization), report L1 error.

This tells us whether the per-patch decomposition itself is sound. If the
reconstructed mesh is broken (cracks, missing surface, wrong topology),
there's no point training a transformer on the patch grids.

Run from project root:
    cd /workspace/hypernet
    python -m phase1.30_verify_reconstruction

Optional flag: --obj N to verify a single object instead of all 10.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .configs import (
    CFG, GRIDS_DIR, RECON_DIR, GRID_RES, WORLD_MIN, WORLD_MAX, CELL_EDGE,
)
from .patch_fit_utils import (
    make_patch_siren, unflatten_to_state_dict, normalize_to_unit,
    load_obj_samples,
)


@torch.no_grad()
def _compute_empty_cell_signs(grid_data: dict, device: str,
                               sdf_clamp: float = 0.1) -> torch.Tensor:
    """For each empty cell, decide whether it's INTERIOR (predict -clamp)
    or EXTERIOR (predict +clamp) based on its nearest active neighbors.

    Method: for each empty cell, look at active cells within a small radius
    and query their SIREN at this cell's center. If the average prediction
    is negative, this empty cell is interior; if positive, exterior.

    Returns a (n_cells,) tensor of signs (+1 for exterior, -1 for interior,
    0 if no active neighbors found — defaults to exterior).
    """
    weights_tensor = grid_data["weights"].to(device)
    is_empty = grid_data["is_empty"]
    n_cells = GRID_RES ** 3
    signs = torch.ones(n_cells, dtype=torch.float32)  # default exterior

    half_edge = 0.5 * CELL_EDGE
    ref_model = make_patch_siren(device)

    active_indices = (~is_empty).nonzero(as_tuple=True)[0].tolist()
    if not active_indices:
        return signs

    # Pre-compute active cell centers
    active_centers = {}
    for ai in active_indices:
        ci = ai // (GRID_RES * GRID_RES)
        cj = (ai // GRID_RES) % GRID_RES
        ck = ai % GRID_RES
        active_centers[ai] = np.array([
            WORLD_MIN + ci * CELL_EDGE + half_edge,
            WORLD_MIN + cj * CELL_EDGE + half_edge,
            WORLD_MIN + ck * CELL_EDGE + half_edge,
        ], dtype=np.float32)

    for c_idx in range(n_cells):
        if not is_empty[c_idx]:
            continue
        ci = c_idx // (GRID_RES * GRID_RES)
        cj = (c_idx // GRID_RES) % GRID_RES
        ck = c_idx % GRID_RES
        my_center = np.array([
            WORLD_MIN + ci * CELL_EDGE + half_edge,
            WORLD_MIN + cj * CELL_EDGE + half_edge,
            WORLD_MIN + ck * CELL_EDGE + half_edge,
        ], dtype=np.float32)

        # Find k nearest active cells
        dists = []
        for ai in active_indices:
            d = float(np.linalg.norm(active_centers[ai] - my_center))
            dists.append((d, ai))
        dists.sort()
        k = min(3, len(dists))
        nearest = dists[:k]
        if nearest[0][0] > CELL_EDGE * 3:
            # too far from any active cell — definitely exterior
            signs[c_idx] = 1.0
            continue

        # Query each nearest active patch at MY center, in their local coords
        votes = []
        for d, ai in nearest:
            local_pt = (my_center - active_centers[ai]) / half_edge
            local_t = torch.from_numpy(local_pt).to(device).unsqueeze(0)
            flat = weights_tensor[ai]
            sd = unflatten_to_state_dict(flat, ref_model)
            ref_model.load_state_dict(sd)
            ref_model.eval()
            pred = float(torch.clamp(ref_model(local_t).squeeze(),
                                     -sdf_clamp, sdf_clamp).item())
            votes.append(pred)
        avg = float(np.mean(votes))
        signs[c_idx] = 1.0 if avg >= 0 else -1.0
    return signs


@torch.no_grad()
def evaluate_grid_sdf(grid_data: dict, query_pts: torch.Tensor,
                      device: str, sdf_clamp: float = 0.1,
                      pad_world: float = 0.05,
                      empty_signs: torch.Tensor = None) -> torch.Tensor:
    """
    Per-axis smooth tent partition-of-unity blending. Empty cells contribute
    +clamp (exterior) or -clamp (interior) based on empty_signs, which must
    be precomputed via _compute_empty_cell_signs.

    Inside a cell (no pad overlap): pure single-patch evaluation (weight=1).
    In pad/overlap region: smooth blend between 2/4/8 neighbors.
    """
    weights_tensor = grid_data["weights"].to(device)
    is_empty = grid_data["is_empty"].to(device)
    if empty_signs is None:
        empty_signs = torch.ones(GRID_RES ** 3)
    empty_signs = empty_signs.to(device)
    n_query = query_pts.shape[0]

    half_edge = 0.5 * CELL_EDGE
    pad = float(pad_world)

    weighted_sum = torch.zeros(n_query, device=device, dtype=torch.float32)
    weight_sum = torch.zeros(n_query, device=device, dtype=torch.float32)

    ref_model = make_patch_siren(device)

    n_cells_total = GRID_RES ** 3
    for c_idx in range(n_cells_total):
        ci = c_idx // (GRID_RES * GRID_RES)
        cj = (c_idx // GRID_RES) % GRID_RES
        ck = c_idx % GRID_RES
        cell_lo = torch.tensor([
            WORLD_MIN + ci * CELL_EDGE,
            WORLD_MIN + cj * CELL_EDGE,
            WORLD_MIN + ck * CELL_EDGE,
        ], device=device, dtype=torch.float32)
        center = cell_lo + half_edge

        diff = (query_pts - center).abs()
        over = (diff - half_edge).clamp(min=0.0)
        if pad > 0:
            t = (over / pad).clamp(min=0.0, max=1.0)
            w_axis = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
        else:
            w_axis = (over <= 0).float()
        w = w_axis[:, 0] * w_axis[:, 1] * w_axis[:, 2]
        candidate_mask = w > 0
        n_cand = int(candidate_mask.sum().item())
        if n_cand == 0:
            continue

        cand_pts = query_pts[candidate_mask]
        local = (cand_pts - center) / half_edge

        if is_empty[c_idx].item():
            # interior empty: -clamp; exterior empty: +clamp
            sign = float(empty_signs[c_idx].item())
            pred = torch.full((n_cand,), sign * sdf_clamp,
                              device=device, dtype=torch.float32)
        else:
            flat = weights_tensor[c_idx]
            sd = unflatten_to_state_dict(flat, ref_model)
            ref_model.load_state_dict(sd)
            ref_model.eval()
            pred = torch.clamp(ref_model(local).squeeze(-1), -sdf_clamp, sdf_clamp)

        wc = w[candidate_mask]
        weighted_sum[candidate_mask] += pred * wc
        weight_sum[candidate_mask] += wc

    out = torch.where(
        weight_sum > 1e-6,
        weighted_sum / weight_sum.clamp(min=1e-6),
        torch.full_like(weighted_sum, sdf_clamp),
    )
    return out


def marching_cubes_from_grid(grid_data: dict, resolution: int,
                             device: str, sdf_clamp: float = 0.1,
                             pad_world: float = 0.05,
                             empty_signs: torch.Tensor = None):
    """Run marching cubes on a (resolution, resolution, resolution) SDF volume
    extracted from the patch grid."""
    from skimage.measure import marching_cubes
    lin = np.linspace(WORLD_MIN, WORLD_MAX, resolution, dtype=np.float32)
    xx, yy, zz = np.meshgrid(lin, lin, lin, indexing="ij")
    grid_pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    grid_t = torch.from_numpy(grid_pts).to(device)

    chunk = 2 ** 18
    sdf_vals = []
    for i in range(0, grid_t.shape[0], chunk):
        sdf_vals.append(evaluate_grid_sdf(
            grid_data, grid_t[i:i + chunk],
            device, sdf_clamp, pad_world, empty_signs).cpu())
    sdf_vol = torch.cat(sdf_vals).numpy().reshape(resolution, resolution, resolution)

    try:
        verts, faces, normals, _ = marching_cubes(
            sdf_vol, level=0.0,
            spacing=(2.0 / resolution, 2.0 / resolution, 2.0 / resolution),
        )
        verts = verts + WORLD_MIN
        return verts, faces, normals, sdf_vol
    except Exception as e:
        print(f"[recon] marching cubes failed: {e}")
        return None, None, None, sdf_vol


def evaluate_against_gt(grid_data: dict, obj_id: int, n_eval: int,
                        device: str, sdf_clamp: float = 0.1,
                        pad_world: float = 0.05,
                        empty_signs: torch.Tensor = None) -> dict:
    points, sdf_gt = load_obj_samples(obj_id)
    transform = grid_data["transform"]
    center = np.array(transform["center"], dtype=np.float32)
    scale = float(transform["scale"])
    pts_n = (points - center) * scale
    sdf_n = sdf_gt * scale

    if pts_n.shape[0] > n_eval:
        idx = np.random.default_rng(0).choice(pts_n.shape[0], n_eval, replace=False)
        pts_n = pts_n[idx]
        sdf_n = sdf_n[idx]

    inside = np.all((pts_n >= WORLD_MIN) & (pts_n < WORLD_MAX), axis=-1)
    pts_n = pts_n[inside]
    sdf_n = sdf_n[inside]

    pts_t = torch.from_numpy(pts_n).to(device)
    pred = evaluate_grid_sdf(grid_data, pts_t, device, sdf_clamp,
                             pad_world, empty_signs).cpu().numpy()
    gt_clamped = np.clip(sdf_n, -sdf_clamp, sdf_clamp)
    l1 = float(np.abs(pred - gt_clamped).mean())
    surface_mask = np.abs(gt_clamped) < 0.02
    l1_surface = float(np.abs(pred[surface_mask] - gt_clamped[surface_mask]).mean()) \
                  if surface_mask.sum() > 0 else float("nan")
    return dict(l1_all=l1, l1_surface=l1_surface,
                n_eval_points=int(len(pts_n)),
                n_surface_points=int(surface_mask.sum()))


def reconstruct_one(obj_id: int, device: str) -> dict:
    cfg_r = CFG.recon
    cfg_f = CFG.fit
    print(f"\n[recon] obj_{obj_id:02d}")
    grid_path = GRIDS_DIR / f"obj_{obj_id:04d}_grid.pt"
    if not grid_path.exists():
        raise SystemExit(f"Grid missing: {grid_path}")

    grid = torch.load(grid_path, map_location="cpu", weights_only=False)
    n_active = (~grid["is_empty"]).sum().item()
    print(f"[recon]   active patches: {n_active} / 512")

    # Compute empty-cell signs (interior vs exterior) once
    print(f"[recon]   computing empty-cell interior/exterior signs ...")
    empty_signs = _compute_empty_cell_signs(grid, device, cfg_r.sdf_clamp)
    n_int = int((empty_signs < 0).sum().item())
    n_ext = int((empty_signs > 0).sum().item())
    print(f"[recon]   empty cells: {n_int} interior, {n_ext} exterior")

    # marching cubes
    t0 = time.time()
    print(f"[recon]   marching cubes at {cfg_r.mc_resolution}^3 "
          f"(pad_world={cfg_f.pad_world}) ...")
    verts, faces, normals, sdf_vol = marching_cubes_from_grid(
        grid, cfg_r.mc_resolution, device, cfg_r.sdf_clamp,
        cfg_f.pad_world, empty_signs)
    dt_mc = time.time() - t0

    n_v = 0 if verts is None else len(verts)
    n_f = 0 if faces is None else len(faces)
    print(f"[recon]   verts={n_v:,} faces={n_f:,}  ({dt_mc:.1f}s)")

    if verts is not None:
        try:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces,
                                   vertex_normals=normals, process=False)
            out = RECON_DIR / f"obj_{obj_id:04d}_recon.obj"
            mesh.export(str(out))
            print(f"[recon]   saved mesh -> {out}")
        except ImportError:
            print("[recon]   trimesh not available, skipping mesh export")

    print("[recon]   evaluating SDF L1 vs ground truth ...")
    metrics = evaluate_against_gt(grid, obj_id, cfg_r.eval_n_points,
                                   device, cfg_r.sdf_clamp,
                                   cfg_f.pad_world, empty_signs)
    metrics["n_active_patches"] = int(n_active)
    metrics["n_verts"] = int(n_v)
    metrics["n_faces"] = int(n_f)
    metrics["mc_resolution"] = cfg_r.mc_resolution
    metrics["pad_world"] = cfg_f.pad_world
    metrics["n_interior_empty"] = n_int
    metrics["n_exterior_empty"] = n_ext
    print(f"[recon]   l1_all={metrics['l1_all']:.4f}  "
          f"l1_surface={metrics['l1_surface']:.4f}  "
          f"(n_surface={metrics['n_surface_points']})")

    out_json = RECON_DIR / f"obj_{obj_id:04d}_metrics.json"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, default=-1,
                        help="single object id; -1 means all 10")
    args = parser.parse_args()

    RECON_DIR.mkdir(parents=True, exist_ok=True)
    device = CFG.device

    obj_ids = [args.obj] if args.obj >= 0 else list(range(CFG.fit.n_objects))
    all_metrics = {}
    t0 = time.time()
    for o in obj_ids:
        all_metrics[f"obj_{o:02d}"] = reconstruct_one(o, device)
    print(f"\n[recon] all done in {time.time() - t0:.0f}s")

    # summary
    print("\n[recon] === summary ===")
    for k, m in all_metrics.items():
        print(f"  {k}: l1_all={m['l1_all']:.4f}  l1_surface={m['l1_surface']:.4f}  "
              f"verts={m['n_verts']:,}  active={m['n_active_patches']}/512")

    if args.obj < 0:
        with open(RECON_DIR / "summary.json", "w") as f:
            json.dump(all_metrics, f, indent=2)


if __name__ == "__main__":
    main()