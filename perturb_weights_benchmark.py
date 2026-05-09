"""
Weight perturbation benchmark: which decoder survives noisy weights?

The real question for weight-space generation isn't fit quality — it's
whether the decoder degrades gracefully when given approximate weights.

Procedure:
  1. Train SIREN and ReLU+PE on a single shape (same as compare_siren_vs_relu.py)
  2. Save the trained weight vectors w_clean for both
  3. For each noise magnitude sigma in [0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]:
       - Add Gaussian noise: w_noisy = w_clean + sigma * randn_like(w_clean)
       - Reload the perturbed weights into the model
       - Run marching cubes
       - Measure: mesh exists? vertex count? surface error vs gt SDF?
  4. Plot/report degradation curves

Key insight: noise is added in absolute terms, not relative to weight scale.
Weight scales differ between architectures, so we ALSO report relative
perturbations (sigma / weight_std) for fair comparison.

Run from project root:
    cd /workspace/hypernet
    python perturb_weights_benchmark.py --obj 119 --steps 5000
"""

import argparse
import math
import time
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Models (same as compare_siren_vs_relu.py)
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


class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies=6):
        super().__init__()
        self.L = num_frequencies
        self.freqs = 2.0 ** torch.arange(num_frequencies).float() * math.pi

    def forward(self, x):
        freqs = self.freqs.to(x.device)
        scaled = x.unsqueeze(-1) * freqs
        sins = torch.sin(scaled)
        coss = torch.cos(scaled)
        encoded = torch.cat([sins, coss], dim=-1).flatten(-2)
        return torch.cat([x, encoded], dim=-1)

    @property
    def out_dim(self):
        return 3 + 6 * self.L


class ReLU_MLP(nn.Module):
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
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_flat_weights(model):
    """Concatenate all parameters into a single 1-D tensor."""
    return torch.cat([p.data.flatten() for p in model.parameters()])


def set_flat_weights(model, flat):
    """Inverse of get_flat_weights — copy values back into the model in-place."""
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def train_one(model, points, sdfs, steps, lr, batch_size, device, name):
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
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            recent = np.mean(losses[-100:])
            print(f"[{name:6s}] step {step:5d}/{steps}  loss={loss.item():.5f}  "
                  f"avg100={recent:.5f}")
    return float(np.mean(losses[-200:])), time.time() - t0


@torch.no_grad()
def extract_mesh(model, device, res=128):
    from skimage import measure
    model.eval()
    grid_1d = torch.linspace(-1.0, 1.0, res, device=device)
    xs, ys, zs = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts = torch.stack([xs, ys, zs], dim=-1).reshape(-1, 3)

    sdf_vals = []
    for i in range(0, pts.shape[0], 65536):
        sdf_vals.append(model(pts[i:i+65536]).cpu())
    sdf = torch.cat(sdf_vals).reshape(res, res, res).numpy()

    if sdf.min() > 0 or sdf.max() < 0:
        return None, None, sdf

    spacing = 2.0 / (res - 1)
    try:
        verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0, spacing=(spacing,)*3)
        verts -= 1.0
        return verts, faces, sdf
    except Exception:
        return None, None, sdf


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def surface_error(verts, gt_points, gt_sdfs):
    if verts is None or len(verts) == 0:
        return float("nan")
    vs = verts[np.random.choice(len(verts), min(3000, len(verts)), replace=False)]
    vs_t = torch.from_numpy(vs).float()
    gt_pts = gt_points.cpu()
    gt_s = gt_sdfs.cpu().abs()
    chunked = []
    for i in range(0, vs_t.shape[0], 256):
        chunk = vs_t[i:i+256]
        dists = torch.cdist(chunk, gt_pts)
        nn = dists.argmin(dim=1)
        chunked.append(gt_s[nn])
    return float(torch.cat(chunked).mean())


# ─────────────────────────────────────────────────────────────────────────────
# Perturbation sweep
# ─────────────────────────────────────────────────────────────────────────────

def perturb_sweep(model, w_clean, weight_std, sigmas, points, sdfs,
                  device, mc_res, out_dir, name, n_seeds=3):
    """For each sigma, add noise n_seeds times and report stats."""
    rows = []
    for sigma in sigmas:
        seed_results = []
        for seed in range(n_seeds):
            torch.manual_seed(seed * 1000 + int(sigma * 1e6))
            noise = torch.randn_like(w_clean) * sigma
            w_noisy = w_clean + noise
            set_flat_weights(model, w_noisy)
            verts, faces, sdf = extract_mesh(model, device, mc_res)
            n_verts = 0 if verts is None else len(verts)
            n_faces = 0 if faces is None else len(faces)
            err = surface_error(verts, points, sdfs) if verts is not None else float("nan")

            # save the first seed's mesh for visual inspection at each sigma
            if seed == 0 and verts is not None:
                obj_path = out_dir / f"{name}_sigma_{sigma:.4f}.obj"
                write_obj(obj_path, verts, faces)

            seed_results.append({
                "sigma": sigma,
                "seed": seed,
                "verts": n_verts,
                "faces": n_faces,
                "surface_err": err,
                "mesh_ok": verts is not None,
            })

        # aggregate across seeds
        verts_arr = np.array([r["verts"] for r in seed_results])
        err_arr = np.array([r["surface_err"] for r in seed_results])
        ok_arr = np.array([r["mesh_ok"] for r in seed_results])
        rel_sigma = sigma / weight_std

        row = {
            "name": name,
            "sigma": sigma,
            "rel_sigma": rel_sigma,
            "verts_mean": int(verts_arr.mean()),
            "verts_std": int(verts_arr.std()),
            "err_mean": float(np.nanmean(err_arr)),
            "err_std": float(np.nanstd(err_arr)),
            "mesh_success_rate": float(ok_arr.mean()),
        }
        rows.append(row)
        print(f"[{name:6s}] sigma={sigma:.4f} (rel={rel_sigma:.3f})  "
              f"verts={row['verts_mean']:>6d}±{row['verts_std']:<5d}  "
              f"err={row['err_mean']:.5f}  "
              f"success={row['mesh_success_rate']*100:.0f}%")

    # restore clean weights
    set_flat_weights(model, w_clean)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, default=119)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mc_res", type=int, default=128)
    parser.add_argument("--n_seeds", type=int, default=3,
                        help="random noise samples per sigma")
    parser.add_argument("--data_dir", type=str,
                        default="/workspace/hypernet/data/sdf_samples")
    parser.add_argument("--out_dir", type=str,
                        default="/workspace/hypernet/perturb_results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # load data
    npz_path = Path(args.data_dir) / f"obj_{args.obj:04d}.npz"
    if not npz_path.exists():
        raise SystemExit(f"missing {npz_path}")
    data = np.load(npz_path)
    points = torch.from_numpy(data["points"]).float()
    sdfs = torch.from_numpy(data["sdf"]).float()
    print(f"[data] obj {args.obj}: {points.shape[0]} samples")

    # build & train both
    siren = SIREN(hidden=90, n_hidden_layers=3, omega_0=30.0)
    relu = ReLU_MLP(hidden=128, n_hidden_layers=3, num_frequencies=6)
    print(f"[params] SIREN={sum(p.numel() for p in siren.parameters()):,}   "
          f"ReLU+PE={sum(p.numel() for p in relu.parameters()):,}")

    print("\n" + "="*60 + "\n  Training SIREN\n" + "="*60)
    train_one(siren, points, sdfs, args.steps, args.lr, args.batch, device, "SIREN")

    print("\n" + "="*60 + "\n  Training ReLU+PE\n" + "="*60)
    train_one(relu, points, sdfs, args.steps, args.lr, args.batch, device, "ReLU")

    siren = siren.to(device)
    relu = relu.to(device)

    # snapshot clean weights & weight stats
    w_siren = get_flat_weights(siren).clone()
    w_relu = get_flat_weights(relu).clone()
    siren_std = float(w_siren.std())
    relu_std = float(w_relu.std())
    print(f"\n[weights] SIREN: ||w||={w_siren.norm():.2f}  std={siren_std:.4f}")
    print(f"[weights] ReLU:  ||w||={w_relu.norm():.2f}  std={relu_std:.4f}")

    # save clean meshes for reference
    print("\n[mesh] saving clean reference meshes")
    sv, sf, _ = extract_mesh(siren, device, args.mc_res)
    if sv is not None:
        write_obj(out / "siren_clean.obj", sv, sf)
        print(f"  -> siren_clean.obj  verts={len(sv):,}")
    rv, rf, _ = extract_mesh(relu, device, args.mc_res)
    if rv is not None:
        write_obj(out / "relu_clean.obj", rv, rf)
        print(f"  -> relu_clean.obj   verts={len(rv):,}")

    # sigma sweep — same absolute sigmas for both
    sigmas = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

    print("\n" + "="*60 + "\n  Perturbation sweep: SIREN\n" + "="*60)
    siren_rows = perturb_sweep(
        siren, w_siren, siren_std, sigmas, points, sdfs,
        device, args.mc_res, out, "siren", args.n_seeds)

    print("\n" + "="*60 + "\n  Perturbation sweep: ReLU+PE\n" + "="*60)
    relu_rows = perturb_sweep(
        relu, w_relu, relu_std, sigmas, points, sdfs,
        device, args.mc_res, out, "relu", args.n_seeds)

    # write metrics table
    csv_path = out / f"perturb_obj_{args.obj:04d}.csv"
    with open(csv_path, "w") as f:
        f.write("name,sigma,rel_sigma,verts_mean,verts_std,err_mean,err_std,mesh_success_rate\n")
        for row in siren_rows + relu_rows:
            f.write(f"{row['name']},{row['sigma']},{row['rel_sigma']:.4f},"
                    f"{row['verts_mean']},{row['verts_std']},"
                    f"{row['err_mean']:.6f},{row['err_std']:.6f},"
                    f"{row['mesh_success_rate']:.3f}\n")

    # text summary
    summary = out / f"perturb_obj_{args.obj:04d}.txt"
    with open(summary, "w") as f:
        f.write(f"obj {args.obj} — weight perturbation sweep\n")
        f.write(f"SIREN weight std:    {siren_std:.4f}\n")
        f.write(f"ReLU+PE weight std:  {relu_std:.4f}\n\n")
        f.write(f"{'arch':6s} {'sigma':>9s} {'rel_sigma':>10s} {'verts':>10s} "
                f"{'err':>10s} {'success':>10s}\n")
        f.write("-"*60 + "\n")
        for row in siren_rows + relu_rows:
            f.write(f"{row['name']:6s} {row['sigma']:>9.4f} {row['rel_sigma']:>10.4f} "
                    f"{row['verts_mean']:>10d} "
                    f"{row['err_mean']:>10.5f} "
                    f"{row['mesh_success_rate']*100:>9.0f}%\n")

    print(f"\n[done] csv -> {csv_path}")
    print(f"[done] summary -> {summary}")
    print(f"[done] meshes per sigma -> {out}/")
    print("\nInspect siren_sigma_*.obj and relu_sigma_*.obj to see degradation visually.")


if __name__ == "__main__":
    main()
