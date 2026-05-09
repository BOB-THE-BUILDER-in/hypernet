"""
Validation 3: Rectified Flow generator over chunked-SIREN code grids.

Pipeline:
  1. Load val2_run.pt (10 trained code grids of shape (4,4,4,64) + shared SIREN)
  2. Train tiny DiT to learn rectified flow over the 10 code grids
  3. Sample new code grids from noise via Euler integration
  4. Decode samples through the frozen shared SIREN -> meshes

What this validates:
  - Does rectified flow converge on chunked-SIREN code distribution? (yes if loss ->0)
  - Do samples decode to plausible geometry? (yes if meshes look like real shapes)
  - Do interpolations between samples produce smooth shape transitions?
    (the actual manifold-density question)

Caveat: N=10 is far too small for generalization. The DiT will memorize all 10
training grids. We're testing whether the architecture *works*, not whether it
generates novel shapes. Validating with N=10 means:
  - If meshes from sampled grids look like training shapes, the pipeline works
  - If interpolation produces smooth in-between shapes, the manifold is dense
  - To get true generation, scale to 100+ shapes after this passes

Run: python validation_3_dit.py
Outputs: data/val3/ with DiT checkpoint, sampled meshes, interpolation meshes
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
VAL2_PATH = WORKSPACE / "data" / "val2" / "val2_run.pt"
OUT_DIR = WORKSPACE / "data" / "val3"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID_RES = 4
CODE_DIM = 64
N_TOKENS = GRID_RES ** 3   # 64

# DiT config
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 6
D_TIME = 128

# Training
N_STEPS = 5000
BATCH_SIZE = 32                # batches drawn from the 10 training grids
LR = 3e-4
SEED = 0

# Sampling
N_SAMPLE_STEPS = 8             # rectified flow is fast, 4-8 steps is plenty
N_SAMPLES_TO_GENERATE = 6
N_INTERP_STEPS = 5             # for interpolation between two samples

# SIREN (must match val2's shared SIREN)
HIDDEN = 90
HIDDEN_LAYERS = 3
OMEGA_0 = 30.0
SDF_CLAMP = 0.1

torch.manual_seed(SEED)
np.random.seed(SEED)

# -------------------- SIREN (must match val2 exactly) --------------------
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
    def forward(self, code, local_xyz):
        x = torch.cat([code, local_xyz], dim=-1)
        return self.final(self.net(x)).squeeze(-1)

# -------------------- Trilinear blending (must match val2) --------------------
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
    chunk_idx, local_xyz, weights = world_to_chunks_blend(p_world)
    N = p_world.shape[0]
    flat_codes = codes_for_shape[chunk_idx.reshape(-1)]
    flat_local = local_xyz.reshape(-1, 3)
    flat_pred = siren(flat_codes, flat_local)
    pred_per_corner = flat_pred.reshape(N, 8)
    blended = (pred_per_corner * weights).sum(dim=1)
    return blended

# -------------------- Tiny DiT --------------------
def sinusoidal_time_embed(t, dim):
    """t: (B,) in [0,1]. Returns (B, dim)."""
    device = t.device
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device) / half)
    args = t.unsqueeze(1) * freqs.unsqueeze(0) * 1000.0  # scale to make timesteps spread out
    return torch.cat([args.sin(), args.cos()], dim=-1)

class AdaLN(nn.Module):
    """Adaptive LayerNorm: scale and shift conditioned on time embedding."""
    def __init__(self, d_model, d_cond):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.to_scale_shift = nn.Linear(d_cond, 2 * d_model)
        # zero-init so AdaLN starts as identity LayerNorm
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)
    def forward(self, x, cond):
        # x: (B, N, D)  cond: (B, d_cond)
        scale, shift = self.to_scale_shift(cond).chunk(2, dim=-1)
        scale = scale.unsqueeze(1)  # (B, 1, D)
        shift = shift.unsqueeze(1)
        return self.norm(x) * (1 + scale) + shift

class DiTBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_cond):
        super().__init__()
        self.adaln1 = AdaLN(d_model, d_cond)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.adaln2 = AdaLN(d_model, d_cond)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
    def forward(self, x, cond):
        h = self.adaln1(x, cond)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h = self.adaln2(x, cond)
        x = x + self.mlp(h)
        return x

class TinyDiT(nn.Module):
    """Predicts velocity field over a 4x4x4 grid of 64-dim codes."""
    def __init__(self, code_dim=CODE_DIM, n_tokens=N_TOKENS, d_model=D_MODEL,
                 n_layers=N_LAYERS, n_heads=N_HEADS, d_time=D_TIME):
        super().__init__()
        self.code_dim = code_dim
        self.n_tokens = n_tokens
        self.d_model = d_model

        # Token + position embeddings
        self.in_proj = nn.Linear(code_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(d_time, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.d_time = d_time

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, d_model) for _ in range(n_layers)
        ])

        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, code_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t):
        """x: (B, n_tokens, code_dim)   t: (B,) in [0,1]
        Returns predicted velocity, same shape as x."""
        h = self.in_proj(x) + self.pos_embed
        time_emb = sinusoidal_time_embed(t, self.d_time)
        cond = self.time_mlp(time_emb)
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.out_norm(h)
        return self.out_proj(h)

# -------------------- Rectified Flow training --------------------
def train_dit(code_grids):
    """code_grids: (N_shapes, n_tokens, code_dim)"""
    device = torch.device(DEVICE)
    code_grids = code_grids.to(device)
    N_shapes = code_grids.shape[0]
    print(f"[dit] training on {N_shapes} code grids of shape {tuple(code_grids.shape[1:])}")

    # Normalize codes to ~unit scale to make rectified flow training easier
    code_mean = code_grids.mean(dim=(0, 1), keepdim=True)
    code_std = code_grids.std(dim=(0, 1), keepdim=True) + 1e-6
    grids_norm = (code_grids - code_mean) / code_std
    print(f"[dit] code normalization: mean abs {code_mean.abs().mean():.4f}  "
          f"std mean {code_std.mean():.4f}")

    dit = TinyDiT().to(device)
    n_params = sum(p.numel() for p in dit.parameters())
    print(f"[dit] params: {n_params:,}")

    opt = torch.optim.AdamW(dit.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS, eta_min=LR * 0.1)

    losses = []
    t0 = time.time()
    for step in range(N_STEPS):
        # Sample a batch of training grids (with replacement since N=10 is small)
        idx = torch.randint(0, N_shapes, (BATCH_SIZE,), device=device)
        x_1 = grids_norm[idx]                          # (B, N, D) — clean data
        x_0 = torch.randn_like(x_1)                    # (B, N, D) — noise
        t = torch.rand(BATCH_SIZE, device=device)      # (B,)
        # Rectified flow path: x_t = (1-t) * x_0 + t * x_1
        x_t = (1 - t).view(-1, 1, 1) * x_0 + t.view(-1, 1, 1) * x_1
        v_target = x_1 - x_0                           # straight-line velocity

        v_pred = dit(x_t, t)
        loss = F.mse_loss(v_pred, v_target)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step()
        sched.step()

        losses.append(loss.item())
        if step % 250 == 0 or step == N_STEPS - 1:
            elapsed = time.time() - t0
            print(f"[dit] step {step:5d}/{N_STEPS}  loss {loss.item():.5f}  ({elapsed:.1f}s)")

    return dit, code_mean, code_std, losses

# -------------------- Sampling --------------------
@torch.no_grad()
def sample_grid(dit, code_mean, code_std, n_samples=1, n_steps=N_SAMPLE_STEPS, x_init=None):
    """Euler integration of the rectified-flow velocity field from t=0 to t=1.
    Returns generated code grids in original (un-normalized) scale.
    """
    device = next(dit.parameters()).device
    if x_init is None:
        x = torch.randn(n_samples, N_TOKENS, CODE_DIM, device=device)
    else:
        x = x_init.to(device)
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=device)
        v = dit(x, t)
        x = x + v * dt
    # Un-normalize
    x = x * code_std + code_mean
    return x

# -------------------- Mesh extraction --------------------
@torch.no_grad()
def extract_mesh(siren, codes_one_grid, res=128, save_path=None, label=""):
    """codes_one_grid: (n_tokens, code_dim)"""
    try:
        from skimage import measure
    except ImportError:
        print(f"[mesh-{label}] skimage missing")
        return False
    device = next(siren.parameters()).device
    codes_one_grid = codes_one_grid.to(device)
    lin = torch.linspace(-1, 1, res, device=device)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    p_world = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    bs = 65536
    preds = []
    for i in range(0, p_world.shape[0], bs):
        preds.append(blended_forward(siren, codes_one_grid, p_world[i:i+bs])
                     .clamp(-SDF_CLAMP, SDF_CLAMP))
    sdf_grid = torch.cat(preds).reshape(res, res, res).cpu().numpy()
    if sdf_grid.min() >= 0 or sdf_grid.max() <= 0:
        print(f"[mesh-{label}] no zero crossing (range [{sdf_grid.min():.3f},{sdf_grid.max():.3f}])")
        return False
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf_grid, level=0.0)
        verts = verts / (res - 1) * 2.0 - 1.0
        if save_path:
            import trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)
            mesh.export(str(save_path))
            print(f"[mesh-{label}] saved {save_path.name}  ({len(verts)}v)")
        return True
    except Exception as e:
        print(f"[mesh-{label}] marching cubes failed: {e}")
        return False

# -------------------- Main --------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_dir = OUT_DIR / "samples"
    interp_dir = OUT_DIR / "interpolation"
    sample_dir.mkdir(exist_ok=True)
    interp_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("Validation 3: Rectified Flow + Tiny DiT over chunked-SIREN codes")
    print("=" * 60)

    # ---- Load val2 outputs ----
    print(f"\n[load] {VAL2_PATH}")
    assert VAL2_PATH.exists(), f"missing: {VAL2_PATH}"
    val2 = torch.load(VAL2_PATH, map_location="cpu", weights_only=False)
    codes_all = val2["codes"]                        # (10, 64, 64)
    print(f"[load] codes shape: {tuple(codes_all.shape)}")
    print(f"[load] code stats:  mean {codes_all.mean():.4f}  "
          f"std {codes_all.std():.4f}  norm/code {codes_all.flatten(1,2).norm(dim=1).mean():.4f}")

    # Load shared SIREN
    siren = SharedSIREN().to(DEVICE)
    siren.load_state_dict(val2["siren_state"])
    siren.eval()
    for p in siren.parameters():
        p.requires_grad = False
    print(f"[load] shared SIREN loaded, frozen")

    # ---- Train DiT ----
    print("\n" + "=" * 60)
    print("Training rectified flow DiT")
    print("=" * 60)
    dit, code_mean, code_std, losses = train_dit(codes_all)

    # ---- Sample grids ----
    print("\n" + "=" * 60)
    print(f"Sampling {N_SAMPLES_TO_GENERATE} grids from noise ({N_SAMPLE_STEPS} Euler steps)")
    print("=" * 60)
    sampled_grids = sample_grid(dit, code_mean, code_std, n_samples=N_SAMPLES_TO_GENERATE)
    print(f"[sample] sampled grids shape: {tuple(sampled_grids.shape)}")
    print(f"[sample] sampled stats: mean {sampled_grids.mean():.4f}  std {sampled_grids.std():.4f}")
    print(f"[sample] training stats: mean {codes_all.mean():.4f}  std {codes_all.std():.4f}")

    # Compare each sample to nearest training grid
    train_flat = codes_all.flatten(1).to(DEVICE)
    sampled_flat = sampled_grids.flatten(1)
    d = torch.cdist(sampled_flat, train_flat)
    nn_idx = d.argmin(dim=1)
    nn_dist = d.min(dim=1).values
    print(f"[sample] nearest-training-grid for each sample:")
    for i in range(N_SAMPLES_TO_GENERATE):
        print(f"    sample_{i}  -> obj_{nn_idx[i].item():02d}  (dist {nn_dist[i].item():.3f})")

    # ---- Decode samples to meshes ----
    print("\n" + "=" * 60)
    print("Decoding sampled grids to meshes")
    print("=" * 60)
    n_meshed = 0
    for i in range(N_SAMPLES_TO_GENERATE):
        ok = extract_mesh(siren, sampled_grids[i], res=128,
                          save_path=sample_dir / f"sample_{i:02d}.obj",
                          label=f"sample_{i:02d}")
        if ok:
            n_meshed += 1
    print(f"[meshes] {n_meshed}/{N_SAMPLES_TO_GENERATE} samples decoded successfully")

    # ---- Interpolation between two samples ----
    print("\n" + "=" * 60)
    print(f"Interpolation: morph from sample_00 to sample_01 in {N_INTERP_STEPS} steps")
    print("=" * 60)
    # Use the noise inputs that produced sample_0 and sample_1; integrate linearly
    # between two noise vectors and let rectified flow take care of it.
    z0 = torch.randn(1, N_TOKENS, CODE_DIM, device=DEVICE)
    z1 = torch.randn(1, N_TOKENS, CODE_DIM, device=DEVICE)
    for k in range(N_INTERP_STEPS):
        alpha = k / (N_INTERP_STEPS - 1)
        # Spherical interpolation on noise (preserves variance)
        theta = math.acos(max(-1.0, min(1.0, (z0.flatten() @ z1.flatten()).item()
                                              / (z0.norm() * z1.norm() + 1e-8))))
        if abs(theta) < 1e-4:
            z = (1 - alpha) * z0 + alpha * z1
        else:
            z = (math.sin((1 - alpha) * theta) / math.sin(theta)) * z0 \
              + (math.sin(alpha * theta) / math.sin(theta)) * z1
        grid = sample_grid(dit, code_mean, code_std, n_samples=1, x_init=z)[0]
        ok = extract_mesh(siren, grid, res=128,
                          save_path=interp_dir / f"interp_{k:02d}_a{alpha:.2f}.obj",
                          label=f"interp_{k:02d}")

    # Save dit + metadata
    torch.save({
        "dit_state": dit.state_dict(),
        "code_mean": code_mean.cpu(),
        "code_std": code_std.cpu(),
        "losses": losses,
        "config": {
            "d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS,
            "n_tokens": N_TOKENS, "code_dim": CODE_DIM,
            "n_steps": N_STEPS, "lr": LR, "n_sample_steps": N_SAMPLE_STEPS,
        },
    }, OUT_DIR / "val3_dit.pt")
    print(f"\n[done] saved -> {OUT_DIR / 'val3_dit.pt'}")
    print(f"[done] samples in       -> {sample_dir}/")
    print(f"[done] interpolations in -> {interp_dir}/")

    print("\nWhat to look for:")
    print(" - DiT loss should drop close to zero (overfitting 10 grids is trivial)")
    print(" - Each sampled grid should look like one of the 10 training shapes")
    print(" - Interpolation steps should morph smoothly between two shapes")
    print(" - If samples look like noise/garbage: code distribution may be too non-Gaussian")


if __name__ == "__main__":
    main()
