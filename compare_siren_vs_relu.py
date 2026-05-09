"""
Standalone benchmark: SIREN vs ReLU+PositionalEncoding MLP on a single shape.

Goal: see directly which decoder is faster to train and produces sharper SDFs.
Both models have similar param counts so the comparison is fair.

Run from the project root (so phase1_pershape.siren_sdf import resolves):

    cd /workspace/hypernet
    python compare_siren_vs_relu.py --obj 119 --steps 5000

Outputs (in ./compare_results/):
    siren_obj_NNNN.obj         mesh from SIREN
    relu_obj_NNNN.obj          mesh from ReLU+PE
    metrics.txt                params, train time, final loss, surface error
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# SIREN (matches your phase1_pershape h=90 configuration)
# ─────────────────────────────────────────────────────────────────────────────

class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_f, 1 / in_f)
            else:
                bound = math.sqrt(6 / in_f) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    def __init__(self, hidden=90, n_hidden_layers=3, omega_0=30.0):
        super().__init__()
        layers = [SineLayer(3, hidden, is_first=True, omega_0=omega_0)]
        for _ in range(n_hidden_layers):
            layers.append(SineLayer(hidden, hidden, omega_0=omega_0))
        final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden) / omega_0
            final.weight.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# ReLU + Positional Encoding (DeepSDF-style)
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """NeRF-style frequency encoding: maps (x,y,z) -> (sin/cos of L freqs)."""
    def __init__(self, num_frequencies=6):
        super().__init__()
        self.L = num_frequencies
        self.freqs = 2.0 ** torch.arange(num_frequencies).float() * math.pi

    def forward(self, x):
        # x: (..., 3)
        freqs = self.freqs.to(x.device)
        scaled = x.unsqueeze(-1) * freqs                    # (..., 3, L)
        sins = torch.sin(scaled)                            # (..., 3, L)
        coss = torch.cos(scaled)                            # (..., 3, L)
        encoded = torch.cat([sins, coss], dim=-1)           # (..., 3, 2L)
        encoded = encoded.flatten(-2)                       # (..., 6L)
        return torch.cat([x, encoded], dim=-1)              # (..., 3 + 6L)

    @property
    def out_dim(self):
        return 3 + 6 * self.L


class ReLU_MLP(nn.Module):
    """ReLU MLP with positional encoding, sized to match SIREN param count."""
    def __init__(self, hidden=128, n_hidden_layers=3, num_frequencies=6):
        super().__init__()
        self.pe = PositionalEncoding(num_frequencies)
        layers = [nn.Linear(self.pe.out_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.pe(x)).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Shared training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one(model, points, sdfs, steps, lr, batch_size, device, name):
    """SDF regression training. Returns (final_loss, elapsed_sec)."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)

    points = points.to(device)
    sdfs = sdfs.to(device)
    n_total = points.shape[0]
    sdf_clamp = 0.1

    losses = []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, n_total, (batch_size,), device=device)
        x = points[idx]
        gt = sdfs[idx].clamp(-sdf_clamp, sdf_clamp)

        pred = model(x).clamp(-sdf_clamp, sdf_clamp)
        loss = F.l1_loss(pred, gt)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        losses.append(loss.item())
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            recent = np.mean(losses[-100:])
            print(f"[{name:6s}] step {step:5d}/{steps}  loss={loss.item():.5f}  "
                  f"avg100={recent:.5f}")

    elapsed = time.time() - t0
    final = float(np.mean(losses[-200:]))
    return final, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Marching cubes from a trained model
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_mesh(model, device, res=128):
    from skimage import measure

    model.eval()
    grid_1d = torch.linspace(-1.0, 1.0, res, device=device)
    xs, ys, zs = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = torch.stack([xs, ys, zs], dim=-1).reshape(-1, 3)

    sdf_vals = []
    chunk = 65536
    for i in range(0, pts.shape[0], chunk):
        sdf_vals.append(model(pts[i:i+chunk]).cpu())
    sdf = torch.cat(sdf_vals).reshape(res, res, res).numpy()

    if sdf.min() > 0 or sdf.max() < 0:
        return None, None

    spacing = 2.0 / (res - 1)
    verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0, spacing=(spacing,)*3)
    verts -= 1.0  # back to [-1, 1]
    return verts, faces


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def surface_error(verts, gt_points, gt_sdfs):
    """Mean |SDF| at predicted vertices, sampled from the gt point cloud's nearest neighbors.

    Cheap proxy: for each generated vertex, find the nearest gt sample and
    report |gt_sdf at that sample|. Lower is better (closer to surface).
    """
    if verts is None or len(verts) == 0:
        return float("nan")
    # downsample verts for speed
    vs = verts[np.random.choice(len(verts), min(5000, len(verts)), replace=False)]
    vs_t = torch.from_numpy(vs).float()
    gt_pts = gt_points.cpu()
    gt_s = gt_sdfs.cpu().abs()

    # nearest-neighbor in gt point cloud
    chunked = []
    for i in range(0, vs_t.shape[0], 256):
        chunk = vs_t[i:i+256]                             # (b, 3)
        dists = torch.cdist(chunk, gt_pts)                # (b, N)
        nn = dists.argmin(dim=1)
        chunked.append(gt_s[nn])
    nearest_abs_sdf = torch.cat(chunked)
    return float(nearest_abs_sdf.mean())


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, default=119,
                        help="object id, expects /workspace/hypernet/data/sdf_samples/obj_NNNN.npz")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mc_res", type=int, default=128)
    parser.add_argument("--data_dir", type=str,
                        default="/workspace/hypernet/data/sdf_samples")
    parser.add_argument("--out_dir", type=str,
                        default="/workspace/hypernet/compare_results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # load SDF samples for this object
    npz_path = Path(args.data_dir) / f"obj_{args.obj:04d}.npz"
    if not npz_path.exists():
        raise SystemExit(f"missing {npz_path}")
    data = np.load(npz_path)
    points = torch.from_numpy(data["points"]).float()        # (N, 3)
    sdfs = torch.from_numpy(data["sdf"]).float()             # (N,)
    print(f"[data] obj {args.obj}: {points.shape[0]} samples")

    # build models
    siren = SIREN(hidden=90, n_hidden_layers=3, omega_0=30.0)
    relu = ReLU_MLP(hidden=128, n_hidden_layers=3, num_frequencies=6)

    n_siren = sum(p.numel() for p in siren.parameters())
    n_relu = sum(p.numel() for p in relu.parameters())
    print(f"[params] SIREN={n_siren:,}   ReLU+PE={n_relu:,}")

    # train both
    print("\n" + "="*60 + "\n  Training SIREN\n" + "="*60)
    siren_loss, siren_time = train_one(
        siren, points, sdfs, args.steps, args.lr, args.batch, device, "SIREN")

    print("\n" + "="*60 + "\n  Training ReLU+PE\n" + "="*60)
    relu_loss, relu_time = train_one(
        relu, points, sdfs, args.steps, args.lr, args.batch, device, "ReLU")

    # extract meshes
    print("\n[mesh] extracting from SIREN...")
    sv, sf = extract_mesh(siren, device, args.mc_res)
    siren_obj = out / f"siren_obj_{args.obj:04d}.obj"
    if sv is not None:
        write_obj(siren_obj, sv, sf)
        siren_err = surface_error(sv, points, sdfs)
        print(f"  -> {siren_obj}  verts={len(sv):,} faces={len(sf):,} surface_err={siren_err:.5f}")
    else:
        siren_err = float("nan")
        print(f"  marching cubes failed for SIREN")

    print("\n[mesh] extracting from ReLU+PE...")
    rv, rf = extract_mesh(relu, device, args.mc_res)
    relu_obj = out / f"relu_obj_{args.obj:04d}.obj"
    if rv is not None:
        write_obj(relu_obj, rv, rf)
        relu_err = surface_error(rv, points, sdfs)
        print(f"  -> {relu_obj}  verts={len(rv):,} faces={len(rf):,} surface_err={relu_err:.5f}")
    else:
        relu_err = float("nan")
        print(f"  marching cubes failed for ReLU+PE")

    # write metrics
    metrics_path = out / f"metrics_obj_{args.obj:04d}.txt"
    with open(metrics_path, "w") as f:
        f.write(f"obj_id: {args.obj}\n")
        f.write(f"steps: {args.steps}\n")
        f.write(f"batch: {args.batch}\n")
        f.write(f"lr: {args.lr}\n")
        f.write(f"mc_res: {args.mc_res}\n\n")
        f.write(f"{'metric':<22s} {'SIREN':>14s} {'ReLU+PE':>14s}\n")
        f.write(f"{'-'*52}\n")
        f.write(f"{'params':<22s} {n_siren:>14,d} {n_relu:>14,d}\n")
        f.write(f"{'train_time_sec':<22s} {siren_time:>14.2f} {relu_time:>14.2f}\n")
        f.write(f"{'final_loss':<22s} {siren_loss:>14.5f} {relu_loss:>14.5f}\n")
        f.write(f"{'surface_err':<22s} {siren_err:>14.5f} {relu_err:>14.5f}\n")
        f.write(f"{'mesh_verts':<22s} "
                f"{(len(sv) if sv is not None else 0):>14d} "
                f"{(len(rv) if rv is not None else 0):>14d}\n")

    print(f"\n[done] metrics -> {metrics_path}")
    print(f"\nSummary:")
    print(f"  SIREN:    params={n_siren:>7,d}  time={siren_time:>5.1f}s  "
          f"loss={siren_loss:.5f}  surf_err={siren_err:.5f}")
    print(f"  ReLU+PE:  params={n_relu:>7,d}  time={relu_time:>5.1f}s  "
          f"loss={relu_loss:.5f}  surf_err={relu_err:.5f}")


if __name__ == "__main__":
    main()
