"""
Validation 1 (v3): Chunked SIREN with OVERLAPPING chunks + trilinear blending.

Same architecture as v2 (shared SIREN + per-chunk codes), but every query point
gets predictions from its 8 nearest chunks blended by trilinear weights.
This eliminates the chunk-boundary seams visible in v2 reconstructions.

What changes vs v2:
- world_to_chunks_blend(p): returns (8 chunk_idx, 8 local_xyz, 8 weights) per point
- Forward pass evaluates SIREN 8 times per point and blends predictions
- Training is ~3x slower per step but every boundary point trains all 8 nearby
  chunks to agree, removing seams by construction

Run: python validation_1_real_v3.py
Outputs: data/val1_real_v3/ with checkpoint, mesh, code analysis.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- Config --------------------
WORKSPACE = Path("/workspace/hypernet")
SDF_SAMPLES_PATH = WORKSPACE / "data" / "sdf_samples" / "obj_00.npz"
OUT_DIR = WORKSPACE / "data" / "val1_real_v3"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID_RES = 4
CODE_DIM = 64
HIDDEN = 90
HIDDEN_LAYERS = 3
OMEGA_0 = 30.0
SDF_CLAMP = 0.1
N_SAMPLES_PER_STEP = 16384
LR = 1e-4
CODE_LR_MULT = 10.0
N_STEPS = 8000
CODE_REG = 1e-4
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)

# -------------------- SIREN (unchanged from v2) --------------------
class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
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

# -------------------- Trilinear chunk blending --------------------
# Chunk centers live at positions (i+0.5)/G for i in 0..G-1 in [0,1] coords.
# For any query point in [0,1], find the 8 surrounding chunk centers and
# compute trilinear weights.
def world_to_chunks_blend(p_world, grid_res=GRID_RES):
    """For each query point, return:
       chunk_indices: (N, 8) int64
       local_xyzs:    (N, 8, 3) float (each in [-1, 1] relative to that chunk)
       weights:       (N, 8) float, summing to 1 along dim=1
    """
    N = p_world.shape[0]
    device = p_world.device
    G = grid_res

    # Map [-1, 1] -> [0, 1]
    p01 = (p_world + 1.0) * 0.5  # (N, 3)

    # Continuous chunk-center coordinates.
    # Chunk i has center at (i + 0.5) / G in [0,1].
    # So in "chunk-center space", q = p01 * G - 0.5 puts chunk centers at integer positions.
    q = p01 * G - 0.5            # (N, 3)
    q_floor = torch.floor(q)     # (N, 3)
    t = q - q_floor              # (N, 3) in [0, 1] -- trilinear interp params

    # 8 corner offsets: (0|1, 0|1, 0|1)
    offsets = torch.tensor([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], device=device, dtype=torch.long)  # (8, 3)

    # Per-corner chunk indices (N, 8, 3), clamped to valid range
    corner_xyz = q_floor.long().unsqueeze(1) + offsets.unsqueeze(0)  # (N, 8, 3)
    corner_xyz = corner_xyz.clamp(0, G - 1)

    # Flat chunk index per corner
    chunk_idx = (corner_xyz[..., 0] * G * G
                 + corner_xyz[..., 1] * G
                 + corner_xyz[..., 2])  # (N, 8)

    # Trilinear weights: along each axis, weight is (1 - t) for offset 0, t for offset 1
    # We need w(o) = prod over axes of [(1-t) if o_axis==0 else t]
    # Build by indexing offsets:
    o = offsets.float().unsqueeze(0)  # (1, 8, 3)
    tt = t.unsqueeze(1)               # (N, 1, 3)
    w_per_axis = tt * o + (1.0 - tt) * (1.0 - o)  # (N, 8, 3)
    weights = w_per_axis.prod(dim=-1)             # (N, 8)
    # Numerical safety: re-normalize (clamping above could change the sum slightly
    # at domain boundaries where corner_xyz was clamped)
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

    # Local xyz inside each contributing chunk:
    # The actual (clamped) corner chunk has center at (corner_xyz + 0.5) / G in [0,1].
    # Local coord = (p01 - center) / (1/(2G))  -> in [-1, 1] when within chunk volume.
    chunk_center01 = (corner_xyz.float() + 0.5) / G   # (N, 8, 3) in [0,1]
    half_chunk = 1.0 / (2 * G)                          # half chunk width in [0,1]
    p01_exp = p01.unsqueeze(1)                          # (N, 1, 3)
    local_xyz = (p01_exp - chunk_center01) / half_chunk # (N, 8, 3) in [-1, 1] for inside-chunk
    # Note: local_xyz can exceed [-1, 1] for points far from a chunk's center
    # (which is the "overlap" -- the chunk is being asked about a point outside its
    # nominal volume). The SIREN handles this fine; weights make these contributions small.

    return chunk_idx, local_xyz, weights


def blended_forward(siren, codes, p_world):
    """Evaluate SDF at p_world by blending 8 neighboring chunks' predictions."""
    chunk_idx, local_xyz, weights = world_to_chunks_blend(p_world)  # (N,8), (N,8,3), (N,8)
    N = p_world.shape[0]
    # Flatten to a single SIREN forward pass over N*8 inputs
    flat_codes = codes[chunk_idx.reshape(-1)]              # (N*8, code_dim)
    flat_local = local_xyz.reshape(-1, 3)                  # (N*8, 3)
    flat_pred = siren(flat_codes, flat_local)              # (N*8,)
    pred_per_corner = flat_pred.reshape(N, 8)              # (N, 8)
    blended = (pred_per_corner * weights).sum(dim=1)       # (N,)
    return blended

# -------------------- Data (same as v2) --------------------
def load_data():
    print(f"[data] loading {SDF_SAMPLES_PATH}")
    assert SDF_SAMPLES_PATH.exists(), f"missing: {SDF_SAMPLES_PATH}"
    data = np.load(SDF_SAMPLES_PATH)
    pts = torch.from_numpy(data["points"]).float()
    sdf = torch.from_numpy(data["sdf"]).float()
    print(f"[data] points: {pts.shape}  sdf range: [{sdf.min():.4f}, {sdf.max():.4f}]")
    print(f"[data] coord range: x=[{pts[:,0].min():.3f},{pts[:,0].max():.3f}]  "
          f"y=[{pts[:,1].min():.3f},{pts[:,1].max():.3f}]  "
          f"z=[{pts[:,2].min():.3f},{pts[:,2].max():.3f}]")
    pts = torch.clamp(pts, -1.0, 1.0)
    return pts, sdf

# -------------------- Training --------------------
def train(pts, sdf):
    device = torch.device(DEVICE)
    print(f"[train] device: {device}")

    pts = pts.to(device)
    sdf = sdf.to(device)
    sdf = sdf.clamp(-SDF_CLAMP, SDF_CLAMP)
    n_total = pts.shape[0]

    n_chunks = GRID_RES ** 3

    # Hard-assignment chunk indexing for the surface-vs-empty diagnostic only
    p01 = (pts + 1.0) * 0.5
    hard_xyz = torch.clamp((p01 * GRID_RES).floor().long(), 0, GRID_RES - 1)
    hard_idx = (hard_xyz[:, 0] * GRID_RES * GRID_RES
                + hard_xyz[:, 1] * GRID_RES
                + hard_xyz[:, 2])
    near_surface = sdf.abs() < 0.02
    chunk_has_surface = torch.zeros(n_chunks, dtype=torch.bool, device=device)
    chunk_has_surface[hard_idx[near_surface].unique()] = True
    print(f"[train] chunks with surface: {chunk_has_surface.sum().item()}/{n_chunks}")

    codes = nn.Parameter(torch.randn(n_chunks, CODE_DIM, device=device) * 0.01)
    siren = SharedSIREN().to(device)

    opt = torch.optim.Adam(
        [{"params": siren.parameters(), "lr": LR},
         {"params": [codes], "lr": LR * CODE_LR_MULT}],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS, eta_min=0)

    losses = []
    t0 = time.time()
    for step in range(N_STEPS):
        idx = torch.randint(0, n_total, (N_SAMPLES_PER_STEP,), device=device)
        p_batch = pts[idx]
        sdf_gt = sdf[idx]

        sdf_pred = blended_forward(siren, codes, p_batch).clamp(-SDF_CLAMP, SDF_CLAMP)

        recon = F.l1_loss(sdf_pred, sdf_gt)
        reg = CODE_REG * (codes ** 2).mean()
        loss = recon + reg

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        losses.append(loss.item())
        if step % 500 == 0 or step == N_STEPS - 1:
            elapsed = time.time() - t0
            print(f"step {step:5d}/{N_STEPS}  loss {loss.item():.5f}  "
                  f"recon {recon.item():.5f}  reg {reg.item():.6f}  "
                  f"({elapsed:.1f}s)")

    return siren, codes, losses, chunk_has_surface

# -------------------- Eval --------------------
@torch.no_grad()
def evaluate(siren, codes, pts, sdf):
    device = next(siren.parameters()).device
    pts = pts.to(device)
    sdf = sdf.to(device).clamp(-SDF_CLAMP, SDF_CLAMP)
    bs = 32768  # smaller because each point now does 8 SIREN evals
    preds = []
    for i in range(0, pts.shape[0], bs):
        p = pts[i:i+bs]
        preds.append(blended_forward(siren, codes, p).clamp(-SDF_CLAMP, SDF_CLAMP))
    pred = torch.cat(preds)
    mse = F.mse_loss(pred, sdf).item()
    mae = F.l1_loss(pred, sdf).item()
    iou = ((pred < 0) & (sdf < 0)).float().sum() / (((pred < 0) | (sdf < 0)).float().sum() + 1e-8)
    near = sdf.abs() < 0.02
    sign_acc = ((pred[near] * sdf[near]) > 0).float().mean().item() if near.sum() > 0 else float('nan')
    return {"mse": mse, "mae": mae, "iou": iou.item(), "near_sign_acc": sign_acc}

@torch.no_grad()
def code_analysis(codes, chunk_has_surface):
    c = codes.detach().cpu()
    has_surf = chunk_has_surface.cpu()
    print(f"\n[codes] shape: {tuple(c.shape)}")
    print(f"[codes] mean norm: {c.norm(dim=1).mean().item():.4f}  "
          f"std: {c.norm(dim=1).std().item():.4f}")
    if has_surf.sum() > 0 and (~has_surf).sum() > 0:
        surf = c[has_surf]; empty = c[~has_surf]
        d_centroids = (surf.mean(0) - empty.mean(0)).norm().item()
        print(f"[codes] surface chunks: mean code norm {surf.norm(dim=1).mean().item():.4f}  ({has_surf.sum().item()})")
        print(f"[codes] empty   chunks: mean code norm {empty.norm(dim=1).mean().item():.4f}  ({(~has_surf).sum().item()})")
        print(f"[codes] centroid distance (surface vs empty): {d_centroids:.4f}")
    d = torch.cdist(c, c)
    d_self = d + torch.eye(d.shape[0]) * 1e9
    nn_dist = d_self.min(dim=1).values
    print(f"[codes] mean NN dist: {nn_dist.mean().item():.4f}  "
          f"mean pairwise dist: {d[d>0].mean().item():.4f}  "
          f"ratio: {nn_dist.mean().item()/max(d[d>0].mean().item(),1e-8):.3f}")

# -------------------- Mesh extraction --------------------
@torch.no_grad()
def extract_mesh(siren, codes, res=192, save_path=None):
    try:
        from skimage import measure
    except ImportError:
        print("[mesh] skimage missing, skipping")
        return
    device = next(siren.parameters()).device
    lin = torch.linspace(-1, 1, res, device=device)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    p_world = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    bs = 65536  # smaller for blended forward (8x evals/point)
    preds = []
    for i in range(0, p_world.shape[0], bs):
        preds.append(blended_forward(siren, codes, p_world[i:i+bs]).clamp(-SDF_CLAMP, SDF_CLAMP))
    sdf_grid = torch.cat(preds).reshape(res, res, res).cpu().numpy()
    print(f"[mesh] sdf_grid range: [{sdf_grid.min():.4f}, {sdf_grid.max():.4f}]")
    if sdf_grid.min() >= 0 or sdf_grid.max() <= 0:
        print("[mesh] no zero crossing — skipping mesh")
        return
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf_grid, level=0.0)
        verts = verts / (res - 1) * 2.0 - 1.0
        if save_path:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh.export(str(save_path))
            print(f"[mesh] saved {save_path}  ({len(verts)} v, {len(faces)} f)")
    except Exception as e:
        print(f"[mesh] marching cubes failed: {e}")

# -------------------- Main --------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Validation 1 v3: Chunked SIREN + trilinear blending on obj_00")
    print("=" * 60)

    pts, sdf = load_data()

    print("\n" + "=" * 60)
    print("Training (8x SIREN evals per point — slower but smooth)")
    print("=" * 60)
    siren, codes, losses, chunk_has_surface = train(pts, sdf)

    print("\n" + "=" * 60)
    print("Evaluation")
    print("=" * 60)
    metrics = evaluate(siren, codes, pts, sdf)
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  MAE: {metrics['mae']:.6f}")
    print(f"  IoU @ 0: {metrics['iou']:.4f}")
    print(f"  Near-surface sign accuracy: {metrics['near_sign_acc']:.4f}")

    print("\n" + "=" * 60)
    print("Code analysis")
    print("=" * 60)
    code_analysis(codes, chunk_has_surface)

    print("\n" + "=" * 60)
    print("Mesh extraction")
    print("=" * 60)
    extract_mesh(siren, codes, res=192, save_path=OUT_DIR / "obj_00_blended_recon.obj")

    torch.save({
        "siren_state": siren.state_dict(),
        "codes": codes.detach().cpu(),
        "losses": losses,
        "metrics": metrics,
        "chunk_has_surface": chunk_has_surface.cpu(),
        "config": {
            "grid_res": GRID_RES, "code_dim": CODE_DIM, "hidden": HIDDEN,
            "hidden_layers": HIDDEN_LAYERS, "omega_0": OMEGA_0,
            "n_steps": N_STEPS, "lr": LR, "code_lr_mult": CODE_LR_MULT,
            "sdf_clamp": SDF_CLAMP, "obj": "obj_00", "blending": "trilinear_8nn",
        },
    }, OUT_DIR / "val1_real_v3_run.pt")
    print(f"\n[done] saved -> {OUT_DIR / 'val1_real_v3_run.pt'}")
    print("\nCompare against v2:")
    print("  v2:  MAE 0.00157, IoU 0.6262, sign_acc 0.7342, visible 4x4x4 seams")
    print("  v3:  expect cleaner mesh, IoU/sign_acc up. MAE may be similar or slightly higher.")


if __name__ == "__main__":
    main()
