#!/usr/bin/env python3
"""
Diagnostics on the trained hypernet's latent space.

(1) Code-space PCA: how many effective dimensions do the 100 codes use?
    - If ~10-20 effective dims, the codes have hidden structure even if
      interpolation fails (means the hypernet is invariant in many directions).
    - If all 128 dims contribute equally, codes are isotropic random.

(2) Random sampling: z ~ N(0, σ_train), decode, mesh.
    - Repeat 5 times.
    - If any produce coherent shapes, the hypernet has implicit smoothness.
    - If all produce fragments / no zero-crossing, the hypernet only outputs
      valid weights at the exact 100 trained code positions.

(3) Pairwise cosine similarity heatmap data: are any two codes near each other,
    or are they all near-orthogonal?

Outputs:
  data/diagnostics/code_pca.txt          PCA explained variance
  data/diagnostics/code_similarity.txt   pairwise cosine stats
  data/diagnostics/random_sample_NN.obj  5 random-sampled meshes
  data/diagnostics/random_samples.tar.gz packaged for download
"""

from __future__ import annotations

import math
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Reuse the architecture from training
HIDDEN = 90
HIDDEN_LAYERS = 3
W0 = 30.0
MC_RES = 192   # slightly lower for speed since these are diagnostic

HYPERNET_PATH = Path("data/hypernet_vae/hypernet.pt")
CODES_PATH = Path("data/hypernet_vae/latent_codes.pt")
ORIG_SIREN_DIR = Path("data/shape_sirens_h90")
OUT_DIR = Path("data/diagnostics")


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


def decode_z(H, z, group_means, group_stds, device):
    H.eval()
    with torch.no_grad():
        preds_n = H(z)
        flat_pieces = []
        for pn, m, s in zip(preds_n, group_means, group_stds):
            p_raw = pn * s.to(device) + m.to(device)
            flat_pieces.append(p_raw.flatten())
        return torch.cat(flat_pieces)


def load_into_siren(flat_w, template_sd, device):
    siren = SIREN_SDF().to(device)
    new_sd = {}
    offset = 0
    for k, v in template_sd.items():
        n = v.numel()
        new_sd[k] = flat_w[offset:offset+n].reshape(v.shape).to(dtype=v.dtype)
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
        return len(verts), len(faces), float(sdf_vol.min()), float(sdf_vol.max())
    except (ValueError, RuntimeError) as e:
        return None, str(e), float(sdf_vol.min()), float(sdf_vol.max())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load everything
    h_ckpt = torch.load(HYPERNET_PATH, map_location=device, weights_only=False)
    H = HypernetOverShapes(
        latent_dim=h_ckpt["latent_dim"],
        hidden=h_ckpt["head_hidden"],
        param_sizes=h_ckpt["param_sizes"],
    ).to(device)
    H.load_state_dict(h_ckpt["state_dict"])
    H.eval()

    z_data = torch.load(CODES_PATH, map_location=device, weights_only=False)
    Z = z_data["z"].to(device).cpu().numpy()    # [100, 128]
    ids = z_data["ids"]
    group_means = h_ckpt["group_means"]
    group_stds = h_ckpt["group_stds"]

    template_sd = torch.load(ORIG_SIREN_DIR / f"obj_{ids[0]:02d}.pt", map_location="cpu")
    if isinstance(template_sd, dict) and "state_dict" in template_sd:
        template_sd = template_sd["state_dict"]

    # ─── (1) PCA on codes ────────────────────────────────────────────────
    print("\n=== Diagnostic 1: PCA on 100 latent codes ===")
    Z_centered = Z - Z.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    var = S ** 2
    var_ratio = var / var.sum()
    cumvar = np.cumsum(var_ratio)

    # Effective dimensionality at 90% / 95% / 99% variance
    dim_90 = int(np.searchsorted(cumvar, 0.90)) + 1
    dim_95 = int(np.searchsorted(cumvar, 0.95)) + 1
    dim_99 = int(np.searchsorted(cumvar, 0.99)) + 1

    print(f"  Total dims: {Z.shape[1]}")
    print(f"  Dims to explain 90% variance: {dim_90}")
    print(f"  Dims to explain 95% variance: {dim_95}")
    print(f"  Dims to explain 99% variance: {dim_99}")
    print(f"  Top 10 singular values: {S[:10]}")
    print(f"  Top 10 variance ratios: {var_ratio[:10]}")

    pca_lines = [
        f"PCA on 100 codes (latent_dim={Z.shape[1]})",
        f"Dims to explain 90% var: {dim_90}",
        f"Dims to explain 95% var: {dim_95}",
        f"Dims to explain 99% var: {dim_99}",
        "",
        "Per-dimension variance ratio (first 30):",
    ]
    for i in range(min(30, len(var_ratio))):
        bar = "█" * int(var_ratio[i] * 200)
        pca_lines.append(f"  dim {i:3d}: {var_ratio[i]:.4f} {bar}")
    (OUT_DIR / "code_pca.txt").write_text("\n".join(pca_lines) + "\n")

    # ─── (2) Pairwise cosine similarity ──────────────────────────────────
    print("\n=== Diagnostic 2: pairwise cosine similarities ===")
    Z_norm = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    cos = Z_norm @ Z_norm.T
    # Mask diagonal (self-similarity = 1)
    mask = ~np.eye(len(Z), dtype=bool)
    cos_off = cos[mask]
    print(f"  Off-diagonal cosine: mean={cos_off.mean():.4f}  "
          f"std={cos_off.std():.4f}  "
          f"min={cos_off.min():.4f}  max={cos_off.max():.4f}")

    # Find the 5 most similar and most dissimilar pairs
    top_pairs = []
    for i in range(len(Z)):
        for j in range(i+1, len(Z)):
            top_pairs.append((cos[i, j], i, j))
    top_pairs.sort()
    most_sim = top_pairs[-5:]
    most_dissim = top_pairs[:5]
    print(f"\n  Most similar pairs:")
    for c, i, j in reversed(most_sim):
        print(f"    obj_{ids[i]:02d} ↔ obj_{ids[j]:02d}: cos={c:.4f}")
    print(f"  Most dissimilar pairs:")
    for c, i, j in most_dissim:
        print(f"    obj_{ids[i]:02d} ↔ obj_{ids[j]:02d}: cos={c:.4f}")

    sim_lines = [
        f"Off-diagonal cosine: mean={cos_off.mean():.4f} std={cos_off.std():.4f}",
        f"  min={cos_off.min():.4f}  max={cos_off.max():.4f}",
        "",
        "Most similar pairs:",
    ]
    for c, i, j in reversed(most_sim):
        sim_lines.append(f"  obj_{ids[i]:02d} ↔ obj_{ids[j]:02d}  cos={c:.4f}")
    sim_lines.append("Most dissimilar pairs:")
    for c, i, j in most_dissim:
        sim_lines.append(f"  obj_{ids[i]:02d} ↔ obj_{ids[j]:02d}  cos={c:.4f}")
    (OUT_DIR / "code_similarity.txt").write_text("\n".join(sim_lines) + "\n")

    # ─── (3) Random sampling ─────────────────────────────────────────────
    print("\n=== Diagnostic 3: random sampling z ~ N(0, σ_train) ===")
    z_std = Z.std(0).mean()
    z_mean_norm = np.linalg.norm(Z, axis=1).mean()
    print(f"  Trained codes: mean per-dim std={z_std:.4f}, "
          f"mean norm={z_mean_norm:.4f}")

    np.random.seed(42)
    rng_torch = torch.Generator(device=device).manual_seed(42)

    sample_lines = [
        f"Random samples z ~ N(0, σ={z_std:.4f})",
        f"Trained code mean norm: {z_mean_norm:.4f}",
        "",
    ]

    for k in range(5):
        z_random = torch.randn(1, Z.shape[1], device=device, generator=rng_torch) * z_std
        z_norm = z_random.norm().item()
        flat = decode_z(H, z_random, group_means, group_stds, device)
        siren = load_into_siren(flat, template_sd, device)

        out_path = OUT_DIR / f"random_sample_{k:02d}.obj"
        result = mesh_siren(siren, device, out_path)

        if result[0] is None:
            print(f"  sample {k}: NO ZERO-CROSSING  z_norm={z_norm:.3f}  "
                  f"sdf_range=[{result[2]:.3f}, {result[3]:.3f}]")
            sample_lines.append(
                f"sample {k}: NO ZERO-CROSSING  z_norm={z_norm:.3f}  "
                f"sdf_range=[{result[2]:.3f}, {result[3]:.3f}]"
            )
        else:
            print(f"  sample {k}: {result[0]} verts, {result[1]} faces  "
                  f"z_norm={z_norm:.3f}  sdf_range=[{result[2]:.3f}, {result[3]:.3f}]")
            sample_lines.append(
                f"sample {k}: {result[0]} verts, {result[1]} faces  "
                f"z_norm={z_norm:.3f}"
            )

    (OUT_DIR / "random_samples.txt").write_text("\n".join(sample_lines) + "\n")

    # Pack random samples
    tar_path = OUT_DIR / "random_samples.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for obj in sorted(OUT_DIR.glob("random_sample_*.obj")):
            tar.add(obj, arcname=obj.name)
    if tar_path.exists():
        size_mb = tar_path.stat().st_size / 1024 / 1024
        print(f"\nPacked random samples: {tar_path} ({size_mb:.1f} MB)")
    print(f"All diagnostic outputs in: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
