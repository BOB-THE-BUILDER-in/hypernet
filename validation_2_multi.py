"""
Validation 2: Shared SIREN + per-shape per-chunk codes across 10 Objaverse objects.

Builds on validation_1_real_v3 (chunked + trilinear blending). Now:
- 10 shapes (obj_00 .. obj_09), each with its own 4x4x4 grid of codes
- ONE shared SIREN decodes codes for all shapes
- Joint training: each step picks a random shape, samples points, updates
  that shape's codes + the shared SIREN

Key questions this validation answers:
1. Does one shared SIREN have enough capacity for 10 shapes?
2. Do similar local geometries across shapes get nearby codes?
   (the patchify-across-dataset property)
3. Or do codes just encode shape-identity? (would be a worse outcome)

Run: python validation_2_multi.py
Outputs: data/val2/ with checkpoint, 10 reconstructed meshes, code analysis.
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
SDF_SAMPLES_DIR = WORKSPACE / "data" / "sdf_samples"
OUT_DIR = WORKSPACE / "data" / "val2"
NUM_SHAPES = 10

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
N_STEPS = 25000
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

# -------------------- Trilinear chunk blending (same as v3) --------------------
def world_to_chunks_blend(p_world, grid_res=GRID_RES):
    N = p_world.shape[0]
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
    """codes_for_shape: (n_chunks, code_dim) -- the codes for one specific shape."""
    chunk_idx, local_xyz, weights = world_to_chunks_blend(p_world)
    N = p_world.shape[0]
    flat_codes = codes_for_shape[chunk_idx.reshape(-1)]
    flat_local = local_xyz.reshape(-1, 3)
    flat_pred = siren(flat_codes, flat_local)
    pred_per_corner = flat_pred.reshape(N, 8)
    blended = (pred_per_corner * weights).sum(dim=1)
    return blended

# -------------------- Data --------------------
def load_all_shapes():
    """Load all 10 shapes' SDF samples into a list of (pts, sdf) tensors."""
    shapes = []
    for i in range(NUM_SHAPES):
        path = SDF_SAMPLES_DIR / f"obj_{i:02d}.npz"
        assert path.exists(), f"missing: {path}"
        data = np.load(path)
        pts = torch.from_numpy(data["points"]).float()
        sdf = torch.from_numpy(data["sdf"]).float()
        pts = torch.clamp(pts, -1.0, 1.0)
        sdf = sdf.clamp(-SDF_CLAMP, SDF_CLAMP)
        shapes.append((pts, sdf))
        print(f"[data] obj_{i:02d}: {pts.shape[0]} points, sdf range [{sdf.min():.4f}, {sdf.max():.4f}]")
    return shapes


def compute_chunk_has_surface(pts, sdf):
    """For a single shape, which chunks contain near-surface samples?"""
    n_chunks = GRID_RES ** 3
    p01 = (pts + 1.0) * 0.5
    hard_xyz = torch.clamp((p01 * GRID_RES).floor().long(), 0, GRID_RES - 1)
    hard_idx = (hard_xyz[:, 0] * GRID_RES * GRID_RES + hard_xyz[:, 1] * GRID_RES + hard_xyz[:, 2])
    near_surface = sdf.abs() < 0.02
    has = torch.zeros(n_chunks, dtype=torch.bool)
    has[hard_idx[near_surface].unique()] = True
    return has

# -------------------- Training --------------------
def train(shapes):
    device = torch.device(DEVICE)
    print(f"[train] device: {device}")
    n_chunks = GRID_RES ** 3

    # Move data to device once (10 * 450K * 4 bytes * 4 cols ≈ 70 MB, fits easily)
    shapes_dev = [(p.to(device), s.to(device)) for p, s in shapes]

    # Per-shape chunk-surface masks (on CPU, just for diagnostics)
    chunk_has_surface = torch.stack([compute_chunk_has_surface(p, s) for p, s in shapes])
    print(f"[train] chunks with surface per shape: {chunk_has_surface.sum(dim=1).tolist()}")

    # Codes: shape (NUM_SHAPES, n_chunks, code_dim) -- per-shape per-chunk
    codes = nn.Parameter(torch.randn(NUM_SHAPES, n_chunks, CODE_DIM, device=device) * 0.01)
    siren = SharedSIREN().to(device)

    opt = torch.optim.Adam([
        {"params": siren.parameters(), "lr": LR},
        {"params": [codes], "lr": LR * CODE_LR_MULT},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS, eta_min=0)

    losses = []
    per_shape_recent_loss = [[] for _ in range(NUM_SHAPES)]
    t0 = time.time()

    for step in range(N_STEPS):
        # Pick a random shape for this batch
        shape_id = int(torch.randint(0, NUM_SHAPES, (1,)).item())
        pts, sdf = shapes_dev[shape_id]
        n_total = pts.shape[0]

        idx = torch.randint(0, n_total, (N_SAMPLES_PER_STEP,), device=device)
        p_batch = pts[idx]
        sdf_gt = sdf[idx]

        sdf_pred = blended_forward(siren, codes[shape_id], p_batch).clamp(-SDF_CLAMP, SDF_CLAMP)
        recon = F.l1_loss(sdf_pred, sdf_gt)
        reg = CODE_REG * (codes ** 2).mean()
        loss = recon + reg

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        losses.append(loss.item())
        per_shape_recent_loss[shape_id].append(recon.item())

        if step % 1000 == 0 or step == N_STEPS - 1:
            elapsed = time.time() - t0
            # Compute per-shape average over recent window
            recent_means = []
            for k in range(NUM_SHAPES):
                window = per_shape_recent_loss[k][-200:] if per_shape_recent_loss[k] else [float('nan')]
                recent_means.append(np.mean(window))
            recent_str = " ".join(f"{m:.4f}" for m in recent_means)
            print(f"step {step:5d}/{N_STEPS}  loss {loss.item():.5f}  "
                  f"reg {reg.item():.6f}  ({elapsed:.1f}s)")
            print(f"    per-shape recent recon: {recent_str}")

    return siren, codes, losses, chunk_has_surface

# -------------------- Eval --------------------
@torch.no_grad()
def evaluate_per_shape(siren, codes, shapes):
    """Compute MAE/IoU/sign-acc for each shape independently."""
    device = next(siren.parameters()).device
    bs = 32768
    results = []
    for i, (pts, sdf) in enumerate(shapes):
        pts_d = pts.to(device); sdf_d = sdf.to(device).clamp(-SDF_CLAMP, SDF_CLAMP)
        preds = []
        for j in range(0, pts_d.shape[0], bs):
            p = pts_d[j:j+bs]
            preds.append(blended_forward(siren, codes[i], p).clamp(-SDF_CLAMP, SDF_CLAMP))
        pred = torch.cat(preds)
        mae = F.l1_loss(pred, sdf_d).item()
        iou = (((pred < 0) & (sdf_d < 0)).float().sum()
               / (((pred < 0) | (sdf_d < 0)).float().sum() + 1e-8)).item()
        near = sdf_d.abs() < 0.02
        sign_acc = ((pred[near] * sdf_d[near]) > 0).float().mean().item() if near.sum() > 0 else float('nan')
        results.append({"shape": i, "mae": mae, "iou": iou, "near_sign_acc": sign_acc})
    return results

# -------------------- Code analysis --------------------
@torch.no_grad()
def code_analysis_cross_shape(codes, chunk_has_surface):
    """The KEY analysis for validation 2:
    Do similar local geometries across shapes get nearby codes?
    """
    c = codes.detach().cpu()  # (NUM_SHAPES, n_chunks, code_dim)
    has_surf = chunk_has_surface  # (NUM_SHAPES, n_chunks) bool
    NS, NC, CD = c.shape

    # Flatten to (NS*NC, code_dim) with shape and chunk-pos labels
    flat_codes = c.reshape(NS * NC, CD)
    shape_labels = torch.arange(NS).unsqueeze(1).expand(NS, NC).reshape(-1)
    chunk_labels = torch.arange(NC).unsqueeze(0).expand(NS, NC).reshape(-1)
    flat_has_surf = has_surf.reshape(-1)

    print(f"\n[codes] tensor: {tuple(c.shape)}  total codes: {NS*NC}")
    print(f"[codes] mean code norm: {flat_codes.norm(dim=1).mean().item():.4f}  "
          f"std: {flat_codes.norm(dim=1).std().item():.4f}")

    # Surface vs empty separation (should still hold)
    if flat_has_surf.sum() > 0 and (~flat_has_surf).sum() > 0:
        surf_mean = flat_codes[flat_has_surf].mean(0)
        empty_mean = flat_codes[~flat_has_surf].mean(0)
        d_surf_empty = (surf_mean - empty_mean).norm().item()
        print(f"[codes] centroid distance (surface vs empty): {d_surf_empty:.4f}")

    # === SHAPE-MIXING INDEX ===
    # For each surface code, find its k=10 nearest neighbors among ALL codes.
    # Compute fraction that come from a DIFFERENT shape.
    # 0.0 = pure shape-identity coding (codes cluster by shape, not geometry)
    # 0.9 = random (uniform across shapes; this is the upper bound for a clean
    #       local-feature representation since all 9 other shapes are equally likely)
    # ~0.5+ = healthy local-feature coding
    surface_codes = flat_codes[flat_has_surf]
    surface_shape_lbls = shape_labels[flat_has_surf]
    K = 10
    if surface_codes.shape[0] > K + 1:
        d = torch.cdist(surface_codes, flat_codes)
        # Mask out self-matches by adding huge value where shape AND chunk match
        # (i.e. exact same code vector)
        same_idx = torch.zeros_like(d, dtype=torch.bool)
        for i, (sl, cl) in enumerate(zip(surface_shape_lbls.tolist(),
                                          chunk_labels[flat_has_surf].tolist())):
            global_idx = sl * NC + cl
            same_idx[i, global_idx] = True
        d_masked = d + same_idx.float() * 1e9
        nn_idx = d_masked.topk(K, dim=1, largest=False).indices  # (n_surf, K)
        nn_shapes = shape_labels[nn_idx.reshape(-1)].reshape(-1, K)
        my_shape = surface_shape_lbls.unsqueeze(1).expand(-1, K)
        diff_shape_frac = (nn_shapes != my_shape).float().mean().item()
        print(f"[codes] SHAPE-MIXING INDEX: {diff_shape_frac:.4f}")
        print(f"        0.0 = codes encode shape-identity (BAD: just memorized)")
        print(f"        0.5+ = codes encode local geometry (GOOD: cross-shape manifold)")
        print(f"        0.9 = uniform random (perfect local-feature, no shape preference)")

        # Per-shape breakdown: how isolated is each shape?
        print(f"[codes] per-shape mixing (frac of surface chunks whose nearest neighbor is from a different shape):")
        for s in range(NS):
            mask = (surface_shape_lbls == s)
            if mask.sum() == 0:
                continue
            nn1 = nn_idx[mask][:, 0]   # k=1 nearest only, for this metric
            nn1_shapes = shape_labels[nn1]
            frac_diff = (nn1_shapes != s).float().mean().item()
            print(f"    obj_{s:02d}: {frac_diff:.3f}")

    # === WITHIN-SHAPE vs CROSS-SHAPE distances ===
    # Healthy local-feature coding: cross-shape distance ~ within-shape distance
    # Shape-identity coding: cross-shape >> within-shape
    print(f"\n[codes] within- vs cross-shape distance:")
    within_ds, cross_ds = [], []
    sample = min(500, NS*NC)
    sample_idx = torch.randperm(NS*NC)[:sample]
    sub = flat_codes[sample_idx]
    sub_shapes = shape_labels[sample_idx]
    d_sub = torch.cdist(sub, sub)
    for i in range(sample):
        for j in range(i+1, sample):
            if sub_shapes[i] == sub_shapes[j]:
                within_ds.append(d_sub[i, j].item())
            else:
                cross_ds.append(d_sub[i, j].item())
    if within_ds and cross_ds:
        wm = np.mean(within_ds); cm = np.mean(cross_ds)
        print(f"    within-shape mean dist:  {wm:.4f}")
        print(f"    cross-shape mean dist:   {cm:.4f}")
        print(f"    ratio cross/within:      {cm/max(wm,1e-8):.3f}  (1.0 = no shape bias, > 1.5 = strong shape bias)")

    return flat_codes, shape_labels, chunk_labels

# -------------------- Mesh extraction --------------------
@torch.no_grad()
def extract_mesh(siren, codes_one_shape, res=192, save_path=None, label=""):
    try:
        from skimage import measure
    except ImportError:
        print(f"[mesh-{label}] skimage missing")
        return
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
    if sdf_grid.min() >= 0 or sdf_grid.max() <= 0:
        print(f"[mesh-{label}] no zero crossing (range [{sdf_grid.min():.3f},{sdf_grid.max():.3f}])")
        return
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf_grid, level=0.0)
        verts = verts / (res - 1) * 2.0 - 1.0
        if save_path:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh.export(str(save_path))
            print(f"[mesh-{label}] saved {save_path.name}  ({len(verts)}v)")
    except Exception as e:
        print(f"[mesh-{label}] marching cubes failed: {e}")

# -------------------- Main --------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mesh_dir = OUT_DIR / "meshes"
    mesh_dir.mkdir(exist_ok=True)
    print("=" * 60)
    print(f"Validation 2: Shared SIREN over {NUM_SHAPES} shapes, blended chunks")
    print("=" * 60)

    print("\n[load]")
    shapes = load_all_shapes()

    print(f"\n[arch] codes: {NUM_SHAPES} x {GRID_RES**3} x {CODE_DIM} = {NUM_SHAPES * (GRID_RES**3) * CODE_DIM} params")
    siren_param_count = sum(p.numel() for p in SharedSIREN().parameters())
    print(f"[arch] shared SIREN params: {siren_param_count}")

    print("\n" + "=" * 60)
    print(f"Training {N_STEPS} steps, batch {N_SAMPLES_PER_STEP}, blended (8x evals/pt)")
    print("=" * 60)
    siren, codes, losses, chunk_has_surface = train(shapes)

    print("\n" + "=" * 60)
    print("Per-shape evaluation")
    print("=" * 60)
    results = evaluate_per_shape(siren, codes, shapes)
    print(f"{'shape':<10} {'MAE':>10} {'IoU':>10} {'sign_acc':>10}")
    for r in results:
        print(f"obj_{r['shape']:02d}      {r['mae']:>10.6f} {r['iou']:>10.4f} {r['near_sign_acc']:>10.4f}")
    mae_mean = np.mean([r['mae'] for r in results])
    iou_mean = np.mean([r['iou'] for r in results])
    sign_mean = np.mean([r['near_sign_acc'] for r in results])
    print(f"{'mean':<10} {mae_mean:>10.6f} {iou_mean:>10.4f} {sign_mean:>10.4f}")

    print("\n" + "=" * 60)
    print("Code analysis (the cross-shape manifold question)")
    print("=" * 60)
    flat_codes, shape_labels, chunk_labels = code_analysis_cross_shape(codes, chunk_has_surface)

    print("\n" + "=" * 60)
    print("Mesh extraction (all 10 shapes)")
    print("=" * 60)
    for i in range(NUM_SHAPES):
        save_path = mesh_dir / f"obj_{i:02d}_recon.obj"
        extract_mesh(siren, codes[i], res=192, save_path=save_path, label=f"obj_{i:02d}")

    # Save everything
    torch.save({
        "siren_state": siren.state_dict(),
        "codes": codes.detach().cpu(),
        "losses": losses,
        "per_shape_results": results,
        "chunk_has_surface": chunk_has_surface,
        "config": {
            "num_shapes": NUM_SHAPES, "grid_res": GRID_RES, "code_dim": CODE_DIM,
            "hidden": HIDDEN, "hidden_layers": HIDDEN_LAYERS, "omega_0": OMEGA_0,
            "n_steps": N_STEPS, "lr": LR, "code_lr_mult": CODE_LR_MULT,
            "sdf_clamp": SDF_CLAMP, "blending": "trilinear_8nn",
        },
    }, OUT_DIR / "val2_run.pt")
    print(f"\n[done] saved -> {OUT_DIR / 'val2_run.pt'}")
    print(f"[done] meshes in -> {mesh_dir}/")

    print("\nWhat to look for:")
    print(" - Per-shape MAE/IoU should be ~ comparable to validation 1 (MAE ~0.0015-0.003)")
    print("   if any shape is dramatically worse, capacity may be insufficient")
    print(" - SHAPE-MIXING INDEX > 0.5: cross-shape manifold has emerged (GOOD)")
    print(" - SHAPE-MIXING INDEX < 0.2: codes are encoding shape-identity (BAD)")


if __name__ == "__main__":
    main()
