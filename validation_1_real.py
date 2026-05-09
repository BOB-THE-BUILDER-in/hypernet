"""
Validation 1 (v2): Shared SIREN + per-chunk codes on a REAL Objaverse object.

Reads pre-computed SDF samples from data/sdf_samples/obj_00.npz (points + sdf,
coords in [-1, 1]^3, SDF clamped to ±sdf_truncation by the sampler).

Architecture:
- 4x4x4 = 64 chunks
- 64-dim learnable code per chunk
- Shared SIREN (h=90, 3 layers, omega_0=30) takes (code, local_xyz) -> SDF
- Joint optimization of codes + SIREN
- L1 loss + small code L2 reg, your locked recipe

What this tests:
- Does the chunked architecture train on real geometry?
- Does it produce a meaningful latent space (codes differentiate)?
- How good is reconstruction vs. a per-shape SIREN?

Run: python validation_1_real.py
Outputs: data/val1_real/ with checkpoint, mesh, code analysis, loss curve.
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
OUT_DIR = WORKSPACE / "data" / "val1_real"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID_RES = 4                    # 4x4x4 = 64 chunks
CODE_DIM = 64
HIDDEN = 90                     # your locked shape-SIREN width
HIDDEN_LAYERS = 3
OMEGA_0 = 30.0
SDF_CLAMP = 0.1
N_SAMPLES_PER_STEP = 16384
LR = 1e-4
CODE_LR_MULT = 10.0             # standard DeepSDF: codes get higher LR
N_STEPS = 8000
CODE_REG = 1e-4
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)

# -------------------- SIREN --------------------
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
    """(code, local_xyz) -> SDF. Same network handles all chunks."""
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

# -------------------- Chunking --------------------
def world_to_chunk(p_world, grid_res=GRID_RES):
    """Map world coords in [-1, 1]^3 to (chunk_idx, local_xyz in [-1, 1]^3)."""
    p01 = (p_world + 1.0) * 0.5
    chunk_xyz = torch.clamp((p01 * grid_res).floor().long(), 0, grid_res - 1)
    chunk_idx = (chunk_xyz[:, 0] * grid_res * grid_res
                 + chunk_xyz[:, 1] * grid_res
                 + chunk_xyz[:, 2])
    local01 = p01 * grid_res - chunk_xyz.float()
    local_xyz = local01 * 2.0 - 1.0
    return chunk_idx, local_xyz

# -------------------- Data --------------------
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
    in_range = ((pts.abs().max(dim=1).values <= 1.0).float().mean().item())
    print(f"[data] fraction within [-1,1]^3: {in_range:.4f}")
    # clip to [-1, 1] to match chunking domain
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

    # Per-chunk surface fraction (which chunks contain surface samples?)
    chunk_idx_all, _ = world_to_chunk(pts)
    near_surface = sdf.abs() < 0.02
    chunk_has_surface = torch.zeros(n_chunks, dtype=torch.bool, device=device)
    chunk_has_surface[chunk_idx_all[near_surface].unique()] = True
    print(f"[train] chunks with surface: {chunk_has_surface.sum().item()}/{n_chunks}")

    # Init codes small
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
        # random batch from precomputed samples
        idx = torch.randint(0, n_total, (N_SAMPLES_PER_STEP,), device=device)
        p_batch = pts[idx]
        sdf_gt = sdf[idx]

        chunk_idx, local_xyz = world_to_chunk(p_batch)
        chunk_codes = codes[chunk_idx]
        sdf_pred = siren(chunk_codes, local_xyz).clamp(-SDF_CLAMP, SDF_CLAMP)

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
    """MSE/MAE/IoU on the held-out (or full) sample set."""
    device = next(siren.parameters()).device
    pts = pts.to(device)
    sdf = sdf.to(device).clamp(-SDF_CLAMP, SDF_CLAMP)
    bs = 65536
    preds = []
    for i in range(0, pts.shape[0], bs):
        p = pts[i:i+bs]
        ci, lx = world_to_chunk(p)
        preds.append(siren(codes[ci], lx).clamp(-SDF_CLAMP, SDF_CLAMP))
    pred = torch.cat(preds)
    mse = F.mse_loss(pred, sdf).item()
    mae = F.l1_loss(pred, sdf).item()
    iou = ((pred < 0) & (sdf < 0)).float().sum() / (((pred < 0) | (sdf < 0)).float().sum() + 1e-8)
    # near-surface accuracy: how well do we get the sign of points within 0.02 of surface?
    near = sdf.abs() < 0.02
    if near.sum() > 0:
        sign_acc = ((pred[near] * sdf[near]) > 0).float().mean().item()
    else:
        sign_acc = float('nan')
    return {"mse": mse, "mae": mae, "iou": iou.item(), "near_sign_acc": sign_acc}

@torch.no_grad()
def code_analysis(codes, chunk_has_surface):
    """Manifold vs lookup-table check."""
    c = codes.detach().cpu()
    has_surf = chunk_has_surface.cpu()
    print(f"\n[codes] shape: {tuple(c.shape)}")
    print(f"[codes] mean norm: {c.norm(dim=1).mean().item():.4f}  "
          f"std: {c.norm(dim=1).std().item():.4f}")

    # Surface-chunk codes vs empty-chunk codes — should differ if codes carry info
    if has_surf.sum() > 0 and (~has_surf).sum() > 0:
        surf_codes = c[has_surf]
        empty_codes = c[~has_surf]
        surf_mean = surf_codes.norm(dim=1).mean().item()
        empty_mean = empty_codes.norm(dim=1).mean().item()
        # Centroid distance between groups
        d_centroids = (surf_codes.mean(0) - empty_codes.mean(0)).norm().item()
        print(f"[codes] surface chunks: mean code norm {surf_mean:.4f}  ({has_surf.sum().item()} chunks)")
        print(f"[codes] empty   chunks: mean code norm {empty_mean:.4f}  ({(~has_surf).sum().item()} chunks)")
        print(f"[codes] centroid distance (surface vs empty): {d_centroids:.4f}")
        print(f"        ^ if >> 0, codes have learned to distinguish surface vs empty")

    d = torch.cdist(c, c)
    d_self = d + torch.eye(d.shape[0]) * 1e9
    nn_dist = d_self.min(dim=1).values
    print(f"[codes] mean nearest-neighbor dist: {nn_dist.mean().item():.4f}")
    print(f"[codes] mean pairwise dist:         {d[d > 0].mean().item():.4f}")
    ratio = nn_dist.mean().item() / max(d[d > 0].mean().item(), 1e-8)
    print(f"[codes] NN/pairwise ratio: {ratio:.3f}  (smaller = more clustering = manifold-like)")
    return c

# -------------------- Mesh extraction (optional sanity check) --------------------
@torch.no_grad()
def extract_mesh(siren, codes, res=192, save_path=None):
    """Marching cubes over the full SDF field, for visual inspection."""
    try:
        from skimage import measure
    except ImportError:
        print("[mesh] skimage not available, skipping mesh extraction")
        return None
    device = next(siren.parameters()).device
    lin = torch.linspace(-1, 1, res, device=device)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    p_world = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    bs = 131072
    preds = []
    for i in range(0, p_world.shape[0], bs):
        p = p_world[i:i+bs]
        ci, lx = world_to_chunk(p)
        preds.append(siren(codes[ci], lx).clamp(-SDF_CLAMP, SDF_CLAMP))
    sdf_grid = torch.cat(preds).reshape(res, res, res).cpu().numpy()
    print(f"[mesh] sdf_grid range: [{sdf_grid.min():.4f}, {sdf_grid.max():.4f}]")
    if sdf_grid.min() >= 0 or sdf_grid.max() <= 0:
        print("[mesh] no zero crossing — model didn't learn surface; skipping mesh")
        return None
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf_grid, level=0.0)
        verts = verts / (res - 1) * 2.0 - 1.0
        if save_path:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh.export(str(save_path))
            print(f"[mesh] saved {save_path}  ({len(verts)} v, {len(faces)} f)")
        return verts, faces
    except Exception as e:
        print(f"[mesh] marching cubes failed: {e}")
        return None

# -------------------- Main --------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Validation 1 (real data): Chunked SIREN on obj_00")
    print("=" * 60)

    pts, sdf = load_data()

    print("\n" + "=" * 60)
    print("Training")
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
    extract_mesh(siren, codes, res=192, save_path=OUT_DIR / "obj_00_chunked_recon.obj")

    # Save everything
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
            "sdf_clamp": SDF_CLAMP, "obj": "obj_00",
        },
    }, OUT_DIR / "val1_real_run.pt")
    print(f"\n[done] saved -> {OUT_DIR / 'val1_real_run.pt'}")
    print("\nPass criteria:")
    print("  MAE < 0.005")
    print("  IoU > 0.85")
    print("  Near-surface sign accuracy > 0.90")
    print("  Centroid distance (surface vs empty codes) >> 0  (codes carry info)")


if __name__ == "__main__":
    main()
