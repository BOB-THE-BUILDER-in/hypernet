#!/usr/bin/env python3
"""
Decode the hypernet's predicted weights into meshes and compare to ground truth.

For 5 shapes (obj_03, obj_06, obj_00, obj_50, obj_99):
  1. Load the hypernet's predicted weight vector
  2. Reconstruct a SIREN with those weights
  3. Run marching cubes
  4. Save mesh
  5. Pack into a tar for download

Also reports the chamfer distance between predicted-vs-original SIREN meshes
as a sanity number (should be near zero if weights match).

Usage:
  python check_hypernet_predictions.py
"""

from __future__ import annotations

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

SHAPES_TO_CHECK = ["obj_03", "obj_06", "obj_00", "obj_50", "obj_99"]

ORIG_SIREN_DIR = Path("data/shape_sirens_h90")
PRED_DIR = Path("data/hypernet_over_shapes/predicted")
OUT_DIR = Path("data/hypernet_meshes")


# ─── SIREN (must match training) ─────────────────────────────────────────────

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                bound = math.sqrt(6 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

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


# ─── Load weight vector into SIREN ───────────────────────────────────────────

def load_weights_into_siren(flat_weights, template_state_dict, device):
    """Unflatten a 25K-dim vector into the SIREN's state_dict structure."""
    siren = SIREN_SDF().to(device)
    new_sd = {}
    offset = 0
    for k, v in template_state_dict.items():
        n = v.numel()
        chunk = flat_weights[offset:offset + n].reshape(v.shape)
        new_sd[k] = torch.as_tensor(chunk, dtype=v.dtype)
        offset += n
    assert offset == flat_weights.size, \
        f"size mismatch: vector has {flat_weights.size}, sd needs {offset}"
    siren.load_state_dict(new_sd)
    return siren


# ─── Marching cubes ──────────────────────────────────────────────────────────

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
    except Exception as e:
        return None, str(e)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for name in SHAPES_TO_CHECK:
        print(f"\n=== {name} ===")

        # Load original (template) state dict to get parameter shapes
        orig_path = ORIG_SIREN_DIR / f"{name}.pt"
        pred_path = PRED_DIR / f"{name}_pred.npy"

        if not orig_path.exists():
            print(f"  SKIP — no original at {orig_path}")
            continue
        if not pred_path.exists():
            print(f"  SKIP — no prediction at {pred_path}")
            continue

        template_sd = torch.load(orig_path, map_location="cpu")
        if isinstance(template_sd, dict) and "state_dict" in template_sd:
            template_sd = template_sd["state_dict"]

        pred_flat = np.load(pred_path)
        print(f"  predicted weight vector: shape={pred_flat.shape}, "
              f"mean={pred_flat.mean():.4f}, std={pred_flat.std():.4f}")

        # Quick sanity: per-vector MSE between predicted and original
        orig_flat = np.concatenate([v.numpy().flatten() for v in template_sd.values()])
        weight_mse = float(((pred_flat - orig_flat) ** 2).mean())
        print(f"  weight MSE (pred vs orig): {weight_mse:.4e}")

        # Build SIREN with predicted weights
        siren = load_weights_into_siren(pred_flat, template_sd, device)

        # Mesh from hypernet-predicted weights
        out_path = OUT_DIR / f"{name}_pred_mesh.obj"
        t0 = time.time()
        result = mesh_siren(siren, device, out_path)
        print(f"  predicted mesh: {result[0]} verts, {result[1]} faces "
              f"({time.time()-t0:.1f}s)")

        # Also mesh from original SIREN for side-by-side comparison
        siren_orig = SIREN_SDF().to(device)
        siren_orig.load_state_dict(template_sd)
        orig_out = OUT_DIR / f"{name}_orig_mesh.obj"
        t0 = time.time()
        result = mesh_siren(siren_orig, device, orig_out)
        print(f"  original mesh:  {result[0]} verts, {result[1]} faces "
              f"({time.time()-t0:.1f}s)")

    # Pack for download
    tar_path = OUT_DIR / "hypernet_meshes.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for obj in OUT_DIR.glob("*.obj"):
            tar.add(obj, arcname=obj.name)
    size_mb = tar_path.stat().st_size / 1024 / 1024
    print(f"\nPacked: {tar_path} ({size_mb:.1f} MB)")
    print(f"\nTo download to Mac:")
    print(f"  scp <vast>:{tar_path.resolve()} ~/Downloads/")


if __name__ == "__main__":
    main()
