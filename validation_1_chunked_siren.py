"""
Validation 1: Can a shared SIREN fit chunked geometry on a single shape?

Setup:
- 1 synthetic shape (replace with your Objaverse SDF later)
- 4x4x4 = 64 chunks
- Shared SIREN (h=90, your locked config) takes (code, local_xyz) -> SDF
- Per-chunk learnable codes (dim=64)
- Joint optimization of codes + SIREN

What this tests:
- Does the architecture train at all?
- Does reconstruction match the original?
- Are codes for empty chunks distinguishable from surface chunks?

Run on your Vast.ai box. Should take ~5-10 min on a 3060/5060Ti.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# -------------------- Config --------------------
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
GRID_RES = 4                    # 4x4x4 = 64 chunks
CODE_DIM = 64                   # per-chunk latent dim
HIDDEN = 90                     # your locked shape-SIREN width
HIDDEN_LAYERS = 3               # your locked depth
OMEGA_0 = 30.0                  # your locked first-layer freq
SDF_CLAMP = 0.1                 # your locked clamp
N_SAMPLES_PER_STEP = 16384      # your locked mini-batch
LR = 1e-4                       # your locked LR
N_STEPS = 5000
CODE_REG = 1e-4                 # small L2 prior on codes
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)

# -------------------- Synthetic shape --------------------
# Use a torus union with a sphere as the test shape -- has curved surfaces,
# thin features, and empty regions, so chunks will have varied content.
def gt_sdf(p):
    """Ground truth SDF: torus union sphere, both centered roughly at origin.
    p: (N, 3) in [-1, 1]^3
    """
    # Torus around z-axis
    R, r = 0.5, 0.18
    qx = torch.sqrt(p[:, 0]**2 + p[:, 1]**2) - R
    torus = torch.sqrt(qx**2 + p[:, 2]**2) - r
    # Sphere offset
    center = torch.tensor([0.3, 0.0, 0.3], device=p.device)
    sphere = torch.norm(p - center, dim=1) - 0.25
    return torch.minimum(torus, sphere)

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
                bound = np.sqrt(6.0 / in_f) / omega_0
                self.linear.weight.uniform_(-bound, bound)
    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class SharedSIREN(nn.Module):
    """Takes (code, local_xyz) -> SDF.
    Code is concatenated to xyz at input; same network handles all chunks.
    """
    def __init__(self, code_dim=CODE_DIM, hidden=HIDDEN, n_layers=HIDDEN_LAYERS, omega_0=OMEGA_0):
        super().__init__()
        in_dim = code_dim + 3
        layers = [SineLayer(in_dim, hidden, is_first=True, omega_0=omega_0)]
        for _ in range(n_layers - 1):
            layers.append(SineLayer(hidden, hidden, is_first=False, omega_0=omega_0))
        self.net = nn.Sequential(*layers)
        # SIREN-init final linear (not a sine layer -- outputs SDF directly)
        self.final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = np.sqrt(6.0 / hidden) / omega_0
            self.final.weight.uniform_(-bound, bound)
            self.final.bias.zero_()
    def forward(self, code, local_xyz):
        # code: (N, code_dim), local_xyz: (N, 3)
        x = torch.cat([code, local_xyz], dim=-1)
        return self.final(self.net(x)).squeeze(-1)

# -------------------- Chunking helpers --------------------
def world_to_chunk(p_world, grid_res=GRID_RES):
    """Map world coords in [-1, 1]^3 to (chunk_idx, local_xyz in [-1, 1]^3).
    chunk_idx is a flat index in [0, grid_res^3).
    """
    # Shift to [0, 1]^3
    p01 = (p_world + 1.0) * 0.5
    # Chunk index along each axis
    chunk_xyz = torch.clamp((p01 * grid_res).floor().long(), 0, grid_res - 1)
    chunk_idx = (chunk_xyz[:, 0] * grid_res * grid_res
                 + chunk_xyz[:, 1] * grid_res
                 + chunk_xyz[:, 2])
    # Local coords within chunk, mapped to [-1, 1]^3
    chunk_origin01 = chunk_xyz.float() / grid_res          # in [0, 1)
    local01 = p01 * grid_res - chunk_xyz.float()           # in [0, 1)
    local_xyz = local01 * 2.0 - 1.0                        # in [-1, 1)
    return chunk_idx, local_xyz

# -------------------- Sampling --------------------
def sample_points(n, device):
    """Multi-scale noise sampling, your locked recipe."""
    # 1/3 uniform in cube, 1/3 near-surface (small noise), 1/3 medium noise
    n3 = n // 3
    uniform = torch.rand(n3, 3, device=device) * 2 - 1
    # For "near-surface" without a known surface we just use mixture of noise scales
    # like your training pipeline does
    near = (torch.rand(n3, 3, device=device) * 2 - 1) * 0.6
    near += torch.randn(n3, 3, device=device) * 0.005
    mid = (torch.rand(n - 2*n3, 3, device=device) * 2 - 1) * 0.8
    mid += torch.randn(n - 2*n3, 3, device=device) * 0.02
    pts = torch.cat([uniform, near, mid], dim=0)
    pts = torch.clamp(pts, -1.0, 1.0)
    return pts

# -------------------- Training --------------------
def train():
    device = torch.device(DEVICE)
    print(f"Device: {device}")

    n_chunks = GRID_RES ** 3
    print(f"Chunks: {n_chunks}")

    # Per-chunk codes (free parameters, DeepSDF-style)
    codes = nn.Parameter(torch.randn(n_chunks, CODE_DIM, device=device) * 0.01)
    siren = SharedSIREN().to(device)

    opt = torch.optim.Adam(
        [{"params": siren.parameters(), "lr": LR},
         {"params": [codes], "lr": LR * 10}],   # codes get higher LR, standard DeepSDF practice
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS, eta_min=0)

    losses = []
    for step in range(N_STEPS):
        # Sample points in world space
        p_world = sample_points(N_SAMPLES_PER_STEP, device)
        # Ground truth SDF
        with torch.no_grad():
            sdf_gt = gt_sdf(p_world).clamp(-SDF_CLAMP, SDF_CLAMP)
        # Chunk lookup
        chunk_idx, local_xyz = world_to_chunk(p_world)
        chunk_codes = codes[chunk_idx]  # (N, code_dim)
        # Predict
        sdf_pred = siren(chunk_codes, local_xyz).clamp(-SDF_CLAMP, SDF_CLAMP)
        # L1 loss (your locked choice) + small code reg
        recon = F.l1_loss(sdf_pred, sdf_gt)
        reg = CODE_REG * (codes ** 2).mean()
        loss = recon + reg

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        losses.append(loss.item())
        if step % 500 == 0 or step == N_STEPS - 1:
            print(f"step {step:5d}  loss {loss.item():.5f}  recon {recon.item():.5f}  reg {reg.item():.6f}")

    return siren, codes, losses

# -------------------- Evaluation --------------------
@torch.no_grad()
def evaluate(siren, codes):
    """Compute reconstruction error on a dense grid of test points."""
    device = next(siren.parameters()).device
    res = 64
    lin = torch.linspace(-1, 1, res, device=device)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    p_world = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
    chunk_idx, local_xyz = world_to_chunk(p_world)
    sdf_pred = siren(codes[chunk_idx], local_xyz).clamp(-SDF_CLAMP, SDF_CLAMP)
    sdf_gt = gt_sdf(p_world).clamp(-SDF_CLAMP, SDF_CLAMP)
    mse = F.mse_loss(sdf_pred, sdf_gt).item()
    mae = F.l1_loss(sdf_pred, sdf_gt).item()
    # Surface IoU at threshold 0
    iou = ((sdf_pred < 0) & (sdf_gt < 0)).float().sum() / \
          (((sdf_pred < 0) | (sdf_gt < 0)).float().sum() + 1e-8)
    return {"mse": mse, "mae": mae, "iou": iou.item(), "sdf_pred": sdf_pred.cpu(), "sdf_gt": sdf_gt.cpu()}

@torch.no_grad()
def code_analysis(codes):
    """Quick look at code statistics + similarity structure."""
    c = codes.detach().cpu()
    print(f"\nCode stats:")
    print(f"  shape: {tuple(c.shape)}")
    print(f"  mean norm: {c.norm(dim=1).mean().item():.3f}")
    print(f"  std of norms: {c.norm(dim=1).std().item():.3f}")
    # Pairwise distances
    d = torch.cdist(c, c)
    # Mean distance between nearest neighbors (excluding self)
    d_self_masked = d + torch.eye(d.shape[0]) * 1e9
    nn_dist = d_self_masked.min(dim=1).values
    print(f"  mean nearest-neighbor dist: {nn_dist.mean().item():.3f}")
    print(f"  mean pairwise dist:         {d[d > 0].mean().item():.3f}")
    return c, d

if __name__ == "__main__":
    print("=" * 60)
    print("Validation 1: Shared SIREN + per-chunk codes, single shape")
    print("=" * 60)
    siren, codes, losses = train()
    print("\n" + "=" * 60)
    print("Evaluation on dense grid")
    print("=" * 60)
    metrics = evaluate(siren, codes)
    print(f"Recon MSE: {metrics['mse']:.6f}")
    print(f"Recon MAE: {metrics['mae']:.6f}")
    print(f"Surface IoU @ 0: {metrics['iou']:.4f}")
    code_analysis(codes)

    # Save artifacts so you can inspect later
    out_dir = Path("/home/claude/val1_outputs")
    out_dir.mkdir(exist_ok=True)
    torch.save({
        "siren_state": siren.state_dict(),
        "codes": codes.detach().cpu(),
        "losses": losses,
        "metrics": {k: v for k, v in metrics.items() if not isinstance(v, torch.Tensor)},
        "sdf_pred": metrics["sdf_pred"],
        "sdf_gt": metrics["sdf_gt"],
        "config": {
            "grid_res": GRID_RES, "code_dim": CODE_DIM, "hidden": HIDDEN,
            "hidden_layers": HIDDEN_LAYERS, "omega_0": OMEGA_0,
            "n_steps": N_STEPS, "lr": LR,
        },
    }, out_dir / "val1_run.pt")
    print(f"\nSaved checkpoint to {out_dir / 'val1_run.pt'}")
    print("\nNext: inspect losses + metrics. If MSE < 1e-3 and IoU > 0.9, validation 1 passes.")
