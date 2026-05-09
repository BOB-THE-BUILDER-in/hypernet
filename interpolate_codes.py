#!/usr/bin/env python3
"""
Latent interpolation diagnostic.

Take two trained latent codes (default: z_03, z_06), blend them at
t = 0, 0.25, 0.5, 0.75, 1.0, push each through the hypernet to get SIREN
weights, mesh each.

If the latent space is structured: smooth shape morphing.
If it's memorized point-lookup: t=0 and t=1 work, t=0.25/0.5/0.75 are garbage.

Usage:
  python interpolate_codes.py
  python interpolate_codes.py --a 03 --b 06 --steps 5
  python interpolate_codes.py --a 50 --b 99 --steps 9
"""

from __future__ import annotations

import argparse
import math
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ─── Config (must match training) ────────────────────────────────────────────

HIDDEN = 90
HIDDEN_LAYERS = 3
W0 = 30.0
MC_RES = 256

HYPERNET_PATH = Path("data/hypernet_vae/hypernet.pt")
CODES_PATH = Path("data/hypernet_vae/latent_codes.pt")
ORIG_SIREN_DIR = Path("data/shape_sirens_h90")  # for state_dict template
OUT_DIR = Path("data/interp_meshes")


# ─── Hypernet head (must match training architecture exactly) ────────────────

class HypernetHead(nn.Module):
    def __init__(self, latent_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class HypernetOverShapes(nn.Module):
    def __init__(self, latent_dim, hidden, param_sizes):
        super().__init__()
        self.heads = nn.ModuleList([
            HypernetHead(latent_dim, hidden, sz) for sz in param_sizes
        ])
        self.param_sizes = param_sizes

    def forward(self, z):
        return [head(z) for head in self.heads]


# ─── SIREN (must match training) ─────────────────────────────────────────────

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN_SDF(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [SirenLayer(3, HIDDEN, W0, is_first=True)]
        for _ in range(HIDDEN_LAYERS):
            layers.append(SirenLayer(HIDDEN, HIDDEN, W0))
        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(HIDDEN, 1)

    def forward(self, coords):
        return self.final(self.net(coords))


# ─── Helpers ─────────────────────────────────────────────────────────────────

def decode_z_to_weights(H, z, group_means, group_stds, device):
    """z: [1, latent_dim]  →  flat weight vector [total_dim] on device."""
    H.eval()
    with torch.no_grad():
        preds_n = H(z)  # list of [1, group_size] (normalized)
        flat_pieces = []
        for pn, m, s in zip(preds_n, group_means, group_stds):
            p_raw = pn * s.to(device) + m.to(device)
            flat_pieces.append(p_raw.flatten())
        flat = torch.cat(flat_pieces)
    return flat


def load_weights_into_siren(flat_weights, template_state_dict, device):
    """Unflatten a 25K-dim vector into the SIREN's state_dict structure."""
    siren = SIREN_SDF().to(device)
    new_sd = {}
    offset = 0
    for k, v in template_state_dict.items():
        n = v.numel()
        chunk = flat_weights[offset:offset + n].reshape(v.shape)
        new_sd[k] = chunk.to(dtype=v.dtype)
        offset += n
    siren.load_state_dict(new_sd)
    return siren


@torch.no_grad()
def mesh_siren(siren, device, out_path, res=MC_RES):
    from skimage.measure import marching_cubes
    import trimesh

    siren.eval()
    lin = np.linspace(-1, 1, res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    pts_t = torch.from_numpy(pts).to(device)

    chunk = 65536
    sdf_vals = []
    for i in range(0, len(pts_t), chunk):
        sdf_vals.append(siren(pts_t[i:i+chunk]).cpu())
    sdf_vol = torch.cat(sdf_vals, 0).numpy().reshape(res, res, res)

    try:
        verts, faces, _, _ = marching_cubes(
            sdf_vol, level=0.0, spacing=(2/res, 2/res, 2/res)
        )
        verts = verts - 1.0
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        m.export(str(out_path))
        return len(verts), len(faces)
    except (ValueError, RuntimeError) as e:
        return None, str(e)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=int, default=3, help="first shape id (e.g. 3 for obj_03)")
    p.add_argument("--b", type=int, default=6, help="second shape id (e.g. 6 for obj_06)")
    p.add_argument("--steps", type=int, default=5,
                   help="number of interpolation steps including endpoints")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Load hypernet checkpoint
    print(f"\n[load] hypernet from {HYPERNET_PATH}")
    h_ckpt = torch.load(HYPERNET_PATH, map_location=device, weights_only=False)
    H = HypernetOverShapes(
        latent_dim=h_ckpt["latent_dim"],
        hidden=h_ckpt["head_hidden"],
        param_sizes=h_ckpt["param_sizes"],
    ).to(device)
    H.load_state_dict(h_ckpt["state_dict"])
    H.eval()
    group_means = h_ckpt["group_means"]
    group_stds = h_ckpt["group_stds"]
    print(f"  latent_dim={h_ckpt['latent_dim']}, head_hidden={h_ckpt['head_hidden']}")

    # 2. Load latent codes
    z_data = torch.load(CODES_PATH, map_location=device, weights_only=False)
    z_all = z_data["z"].to(device)   # [100, latent_dim]
    ids = z_data["ids"]
    print(f"  loaded {len(ids)} latent codes")

    # 3. Find z_a and z_b
    if args.a not in ids or args.b not in ids:
        print(f"ERROR: shape ids {args.a} and/or {args.b} not in trained set")
        return
    z_a = z_all[ids.index(args.a):ids.index(args.a)+1]
    z_b = z_all[ids.index(args.b):ids.index(args.b)+1]
    print(f"\n  z_a (obj_{args.a:02d}): norm={z_a.norm().item():.4f}")
    print(f"  z_b (obj_{args.b:02d}): norm={z_b.norm().item():.4f}")
    print(f"  cosine similarity: "
          f"{torch.nn.functional.cosine_similarity(z_a, z_b).item():.4f}")
    print(f"  z_b - z_a norm: {(z_b - z_a).norm().item():.4f}")

    # 4. Load template state_dict (for the SIREN structure)
    template_path = ORIG_SIREN_DIR / f"obj_{args.a:02d}.pt"
    template_sd = torch.load(template_path, map_location="cpu")
    if isinstance(template_sd, dict) and "state_dict" in template_sd:
        template_sd = template_sd["state_dict"]

    # 5. Interpolate, decode, mesh
    ts = np.linspace(0, 1, args.steps)
    print(f"\n[interp] {args.steps} steps from t=0 to t=1")

    summary = []
    for i, t in enumerate(ts):
        z_t = (1 - t) * z_a + t * z_b
        flat = decode_z_to_weights(H, z_t, group_means, group_stds, device)
        siren = load_weights_into_siren(flat, template_sd, device)

        out_path = OUT_DIR / f"interp_{args.a:02d}_to_{args.b:02d}_t{i:02d}_{t:.2f}.obj"
        t0 = time.time()
        result = mesh_siren(siren, device, out_path)
        elapsed = time.time() - t0

        if result[0] is None:
            print(f"  t={t:.2f}  FAILED: {result[1]}")
            summary.append(f"t={t:.2f}  FAILED")
        else:
            print(f"  t={t:.2f}  {result[0]:>7d} verts, {result[1]:>7d} faces "
                  f"({elapsed:.1f}s)")
            summary.append(f"t={t:.2f}  {result[0]} verts, {result[1]} faces")

    # Pack for download
    tar_path = OUT_DIR / f"interp_{args.a:02d}_to_{args.b:02d}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for obj in sorted(OUT_DIR.glob(f"interp_{args.a:02d}_to_{args.b:02d}_*.obj")):
            tar.add(obj, arcname=obj.name)
    size_mb = tar_path.stat().st_size / 1024 / 1024
    print(f"\nPacked: {tar_path} ({size_mb:.1f} MB)")
    print("\nSummary:")
    for s in summary:
        print(f"  {s}")
    print(f"\nTo download to Mac:")
    print(f"  scp <vast>:{tar_path.resolve()} ~/Downloads/")


if __name__ == "__main__":
    main()
