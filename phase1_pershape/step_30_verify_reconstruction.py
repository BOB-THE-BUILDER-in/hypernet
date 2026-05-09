"""
Step 30: verify per-shape SIREN reconstruction.

For a fitted shape SIREN:
  1. Load the flat weights, build a SIREN, load weights
  2. Query the SIREN on a 192^3 voxel grid in [-1, 1]^3
  3. Marching cubes -> mesh
  4. Save mesh (in normalized frame; can be transformed back via stored transform)
  5. Report SDF L1 error vs ground truth SDF samples (on near-surface points)

Run from project root:
    cd /workspace/hypernet
    python -m phase1_pershape.step_30_verify_reconstruction --obj 0
    python -m phase1_pershape.step_30_verify_reconstruction --obj 0 --obj 1 --obj 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .configs import CFG, SHAPES_DIR, RECON_DIR, SDF_SAMPLES_DIR
from .siren_sdf import make_shape_siren, unflatten_to_state_dict


def load_shape_siren(obj_id: int, device: str):
    path = SHAPES_DIR / f"obj_{obj_id:04d}_shape.pt"
    if not path.exists():
        raise SystemExit(f"missing shape SIREN: {path}")
    blob = torch.load(path, map_location=device, weights_only=False)
    model = make_shape_siren(device)
    sd = unflatten_to_state_dict(blob["weights"], model.state_dict())
    model.load_state_dict(sd)
    model.eval()
    return model, blob


@torch.no_grad()
def query_grid_sdf(model, resolution: int, device: str,
                   batch: int = 65536) -> torch.Tensor:
    """Evaluate the SIREN on a resolution^3 voxel grid in [-1, 1]^3.

    Returns sdf grid of shape (resolution, resolution, resolution).
    """
    coords = torch.linspace(-1, 1, resolution, device=device)
    grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), dim=-1)
    pts = grid.reshape(-1, 3)
    out = torch.empty(pts.shape[0], device=device)
    for i in range(0, pts.shape[0], batch):
        chunk = pts[i:i + batch]
        s = model(chunk).squeeze(-1)
        out[i:i + batch] = s
    return out.reshape(resolution, resolution, resolution)


def marching_cubes_sdf(sdf_grid: torch.Tensor, level: float = 0.0
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Run marching cubes on a (R, R, R) SDF grid in [-1, 1]^3.

    Returns (verts in [-1, 1]^3, faces).
    """
    from skimage.measure import marching_cubes
    sdf = sdf_grid.detach().cpu().numpy()
    R = sdf.shape[0]
    try:
        verts_idx, faces, _, _ = marching_cubes(sdf, level=level)
    except (ValueError, RuntimeError) as e:
        print(f"  marching cubes failed: {e}")
        return None, None
    # voxel index space -> [-1, 1]^3
    verts = verts_idx / (R - 1) * 2.0 - 1.0
    return verts.astype(np.float32), faces.astype(np.int64)


@torch.no_grad()
def evaluate_sdf_l1(model, obj_id: int, device: str) -> tuple[float, float, int]:
    """Compare SIREN's SDF predictions to ground-truth SDF samples.

    Loads the original SDF samples, normalizes the same way fitting did, and
    measures L1 error overall and on near-surface points.

    Returns (l1_all, l1_surface, n_surface).
    """
    from .step_20_fit_all_shapes import normalize_to_unit, load_obj_samples
    pts, sdf = load_obj_samples(obj_id)
    pts_n, sdf_n, _ = normalize_to_unit(pts, sdf, CFG.fit.target_half_extent)
    pts_t = torch.from_numpy(pts_n).to(device)
    sdf_t = torch.from_numpy(sdf_n).to(device)

    sdf_clamp = CFG.fit.sdf_clamp
    sdf_t_c = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
    pred = torch.clamp(model(pts_t).squeeze(-1), -sdf_clamp, sdf_clamp)
    l1_all = float((pred - sdf_t_c).abs().mean().item())

    surface_mask = sdf_t.abs() < 0.02
    n_surface = int(surface_mask.sum().item())
    l1_surface = float((pred[surface_mask] - sdf_t_c[surface_mask]).abs().mean().item()) \
        if n_surface > 0 else float("nan")

    return l1_all, l1_surface, n_surface


def reconstruct_one(obj_id: int, device: str) -> dict:
    print(f"\n[recon] obj_{obj_id:04d}")
    model, blob = load_shape_siren(obj_id, device)
    print(f"[recon]   fit_mse={blob['fit_mse']:.2e}  transform={blob['transform']}")

    t0 = time.time()
    sdf_grid = query_grid_sdf(model, CFG.recon.mc_resolution, device)
    dt_query = time.time() - t0
    print(f"[recon]   queried {CFG.recon.mc_resolution}^3 grid in {dt_query:.1f}s, "
          f"sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")

    t0 = time.time()
    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    dt_mc = time.time() - t0
    if verts is None:
        return dict(obj_id=obj_id, success=False)
    print(f"[recon]   marching cubes: {len(verts)} verts, {len(faces)} faces "
          f"in {dt_mc:.1f}s")

    out_path = RECON_DIR / f"obj_{obj_id:04d}_recon.obj"
    RECON_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"[recon]   saved -> {out_path}")
    except ImportError:
        print(f"[recon]   trimesh not available, skipping save")

    l1_all, l1_surface, n_surf = evaluate_sdf_l1(model, obj_id, device)
    print(f"[recon]   l1_all={l1_all:.4f}  l1_surface={l1_surface:.4f}  "
          f"(n_surface={n_surf})")

    return dict(
        obj_id=obj_id, success=True,
        verts=len(verts), faces=len(faces),
        l1_all=l1_all, l1_surface=l1_surface,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, action="append", required=True,
                        help="obj_id to reconstruct (can repeat)")
    args = parser.parse_args()

    device = CFG.device
    results = []
    for o in args.obj:
        try:
            r = reconstruct_one(o, device)
            results.append(r)
        except SystemExit as e:
            print(e)
            continue

    print("\n[recon] === summary ===")
    for r in results:
        if r.get("success"):
            print(f"  obj_{r['obj_id']:04d}: l1_all={r['l1_all']:.4f}  "
                  f"l1_surface={r['l1_surface']:.4f}  verts={r['verts']:,}")
        else:
            print(f"  obj_{r['obj_id']:04d}: FAILED")


if __name__ == "__main__":
    main()
