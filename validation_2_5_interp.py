"""
Validation 2.5: Interpolate between code grids from validation 2.

Loads val2_run.pt, picks 3 shape pairs, interpolates their 4x4x4x64 code grids
at t = 0, 0.25, 0.5, 0.75, 1.0 using slerp, decodes each interpolated grid
through the shared SIREN, extracts meshes via marching cubes.

If interpolation produces coherent intermediate shapes, the manifold is dense
enough for a generator. If midpoints fall apart, we need more shapes first.

Run: python validation_2_5_interp.py
Outputs: data/val2/interp/{pair_name}/t_NN.obj  -- 5 meshes per pair
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- Config --------------------
WORKSPACE = Path("/workspace/hypernet")
VAL2_RUN = WORKSPACE / "data" / "val2" / "val2_run.pt"
OUT_DIR = WORKSPACE / "data" / "val2" / "interp"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID_RES = 4
CODE_DIM = 64
HIDDEN = 90
HIDDEN_LAYERS = 3
OMEGA_0 = 30.0
SDF_CLAMP = 0.1
MC_RES = 192

# Three pairs to interpolate (very different / similar mix)
PAIRS = [
    (0, 3, "can_to_pendant"),     # solid bulk vs thin lattice
    (0, 5, "can_to_house"),       # cylindrical vs architectural
    (6, 7, "figure_to_figure"),   # two organic shapes (likely closer manifold neighbors)
]
T_STEPS = [0.0, 0.25, 0.5, 0.75, 1.0]

# -------------------- SIREN (must match val2 architecture exactly) --------------------
class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
            else:
                bound = math.sqrt(6.0 / in_f) / omega_0
                self.linear.weight.uniform_(-bound, bound)
    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class SharedSIREN(nn.Module):
    def __init__(self, code_dim=CODE_DIM, hidden=HIDDEN, n_layers=HIDDEN_LAYERS, omega_0=OMEGA_0):
        super().__init__()
        in_dim = code_dim + 3
        layers = [SineLayer(in_dim, hidden, is_first=True, omega_0=omega_0)]
        for _ in range(n_layers - 1):
            layers.append(SineLayer(hidden, hidden, is_first=False, omega_0=omega_0))
        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden) / omega_0
            self.final.weight.uniform_(-bound, bound)
            self.final.bias.zero_()
    def forward(self, code, local_xyz):
        x = torch.cat([code, local_xyz], dim=-1)
        return self.final(self.net(x)).squeeze(-1)

# -------------------- Trilinear blending (same as v3/val2) --------------------
def world_to_chunks_blend(p_world, grid_res=GRID_RES):
    device = p_world.device
    G = grid_res
    p01 = (p_world + 1.0) * 0.5
    q = p01 * G - 0.5
    q_floor = torch.floor(q)
    t = q - q_floor
    offsets = torch.tensor([
        [0,0,0],[1,0,0],[0,1,0],[1,1,0],
        [0,0,1],[1,0,1],[0,1,1],[1,1,1],
    ], device=device, dtype=torch.long)
    corner_xyz = q_floor.long().unsqueeze(1) + offsets.unsqueeze(0)
    corner_xyz = corner_xyz.clamp(0, G - 1)
    chunk_idx = (corner_xyz[..., 0] * G * G + corner_xyz[..., 1] * G + corner_xyz[..., 2])
    o = offsets.float().unsqueeze(0)
    tt = t.unsqueeze(1)
    w_per_axis = tt * o + (1.0 - tt) * (1.0 - o)
    weights = w_per_axis.prod(dim=-1)
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    chunk_center01 = (corner_xyz.float() + 0.5) / G
    half_chunk = 1.0 / (2 * G)
    p01_exp = p01.unsqueeze(1)
    local_xyz = (p01_exp - chunk_center01) / half_chunk
    return chunk_idx, local_xyz, weights


def blended_forward(siren, codes_for_shape, p_world):
    chunk_idx, local_xyz, weights = world_to_chunks_blend(p_world)
    N = p_world.shape[0]
    flat_codes = codes_for_shape[chunk_idx.reshape(-1)]
    flat_local = local_xyz.reshape(-1, 3)
    flat_pred = siren(flat_codes, flat_local)
    pred_per_corner = flat_pred.reshape(N, 8)
    return (pred_per_corner * weights).sum(dim=1)

# -------------------- Slerp --------------------
def slerp_codes(c_a, c_b, t):
    """Spherical interpolation between two code tensors of identical shape.
    Performed per-vector to preserve direction structure.
    Falls back to lerp when codes are nearly parallel.
    c_a, c_b: (n_chunks, code_dim)
    """
    # Per-code-vector slerp
    a_n = F.normalize(c_a, dim=-1)
    b_n = F.normalize(c_b, dim=-1)
    dot = (a_n * b_n).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    eps = 1e-6
    # Where omega is tiny, lerp
    near_parallel = sin_omega.abs() < eps
    # Slerp (preserve magnitudes by interpolating norms separately)
    norm_a = c_a.norm(dim=-1, keepdim=True)
    norm_b = c_b.norm(dim=-1, keepdim=True)
    interp_norm = (1 - t) * norm_a + t * norm_b
    factor_a = torch.sin((1 - t) * omega) / (sin_omega + eps)
    factor_b = torch.sin(t * omega) / (sin_omega + eps)
    direction = factor_a * a_n + factor_b * b_n
    direction = F.normalize(direction, dim=-1)
    out = direction * interp_norm
    # Fallback to lerp where parallel
    lerp = (1 - t) * c_a + t * c_b
    out = torch.where(near_parallel, lerp, out)
    return out

# -------------------- Mesh extraction --------------------
@torch.no_grad()
def extract_mesh(siren, codes_one_shape, save_path, label="", res=MC_RES):
    from skimage import measure
    import trimesh
    device = next(siren.parameters()).device
    lin = torch.linspace(-1, 1, res, device=device)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    p_world = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    bs = 65536
    preds = []
    for i in range(0, p_world.shape[0], bs):
        preds.append(blended_forward(siren, codes_one_shape, p_world[i:i+bs])
                     .clamp(-SDF_CLAMP, SDF_CLAMP))
    sdf_grid = torch.cat(preds).reshape(res, res, res).cpu().numpy()
    mn, mx = sdf_grid.min(), sdf_grid.max()
    if mn >= 0 or mx <= 0:
        print(f"[{label}] no zero crossing (range [{mn:.3f},{mx:.3f}])  -- empty mesh")
        return 0
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf_grid, level=0.0)
        verts = verts / (res - 1) * 2.0 - 1.0
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        mesh.export(str(save_path))
        print(f"[{label}] saved {save_path.name}  ({len(verts)}v {len(faces)}f)  sdf range [{mn:.3f},{mx:.3f}]")
        return len(verts)
    except Exception as e:
        print(f"[{label}] marching cubes failed: {e}")
        return 0

# -------------------- Main --------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Validation 2.5: Interpolation between trained code grids")
    print("=" * 60)

    print(f"\n[load] {VAL2_RUN}")
    assert VAL2_RUN.exists(), f"missing: {VAL2_RUN}"
    ckpt = torch.load(VAL2_RUN, map_location=DEVICE, weights_only=False)
    codes = ckpt["codes"].to(DEVICE)
    print(f"[load] codes shape: {tuple(codes.shape)}")
    print(f"[load] codes dtype: {codes.dtype}  device: {codes.device}")

    siren = SharedSIREN().to(DEVICE)
    siren.load_state_dict(ckpt["siren_state"])
    siren.eval()
    print(f"[load] SIREN loaded ({sum(p.numel() for p in siren.parameters())} params)")

    for shape_a, shape_b, name in PAIRS:
        print(f"\n{'='*60}")
        print(f"PAIR: {name}  (obj_{shape_a:02d} -> obj_{shape_b:02d})")
        print(f"{'='*60}")
        pair_dir = OUT_DIR / name
        pair_dir.mkdir(exist_ok=True)
        c_a = codes[shape_a]   # (n_chunks, code_dim)
        c_b = codes[shape_b]
        # Quick stats on the two endpoints
        print(f"  obj_{shape_a:02d} mean code norm: {c_a.norm(dim=-1).mean().item():.4f}")
        print(f"  obj_{shape_b:02d} mean code norm: {c_b.norm(dim=-1).mean().item():.4f}")
        # Distance between corresponding chunks (chunk i in shape A vs chunk i in shape B)
        d_per_chunk = (c_a - c_b).norm(dim=-1)
        print(f"  per-chunk distance A->B:  mean {d_per_chunk.mean().item():.4f}  "
              f"max {d_per_chunk.max().item():.4f}")

        for t in T_STEPS:
            t_tensor = torch.tensor(t, device=DEVICE)
            interp = slerp_codes(c_a, c_b, t_tensor)
            tag = f"t_{int(t*100):03d}"
            save_path = pair_dir / f"{tag}.obj"
            extract_mesh(siren, interp, save_path, label=f"{name}/{tag}")

    print(f"\n[done] all interpolation meshes in {OUT_DIR}/")
    print("\nWhat to look for:")
    print("  - Smooth morphing along t = 0 -> 1: manifold is dense enough for generation")
    print("  - Mushy/fragmented at t = 0.5: manifold has gaps, need more shapes")
    print("  - Endpoints (t=0, t=1) should match the per-shape recons from val2")


if __name__ == "__main__":
    main()
