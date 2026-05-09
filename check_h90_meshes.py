#!/usr/bin/env python3
"""
Mesh a handful of the trained h=90 SIRENs to spot-check quality before running
the downstream mapper.

Outputs:
  data/check_meshes_h90/obj_NN.obj   (5 reconstructions)
  data/check_meshes_h90/check_h90.tar.gz   (zipped for scp)

Usage:
  python check_h90_meshes.py
"""

from __future__ import annotations

import math
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ─── Config ──────────────────────────────────────────────────────────────────

HIDDEN = 90
HIDDEN_LAYERS = 3
W0 = 30.0
MC_RES = 256
SHAPES_TO_CHECK = ["obj_03", "obj_06", "obj_00", "obj_50", "obj_99"]

CKPT_DIR = Path("data/shape_sirens_h90")
OUT_DIR = Path("data/check_meshes_h90")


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
    def __init__(self, hidden=HIDDEN, hidden_layers=HIDDEN_LAYERS, omega_0=W0):
        super().__init__()
        layers = [SirenLayer(3, hidden, omega_0, is_first=True)]
        for _ in range(hidden_layers):
            layers.append(SirenLayer(hidden, hidden, omega_0))
        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(hidden, 1)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden) / omega_0
            self.final.weight.uniform_(-bound, bound)

    def forward(self, coords):
        return self.final(self.net(coords))


# ─── Marching cubes ──────────────────────────────────────────────────────────

@torch.no_grad()
def mesh_one(model, device, out_path, res=MC_RES):
    from skimage.measure import marching_cubes
    import trimesh

    model.eval()
    lin = np.linspace(-1, 1, res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    pts_t = torch.from_numpy(pts).to(device)

    chunk = 65536
    sdf_vals = []
    for i in range(0, len(pts_t), chunk):
        sdf_vals.append(model(pts_t[i:i+chunk]).cpu())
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
        ckpt_path = CKPT_DIR / f"{name}.pt"
        if not ckpt_path.exists():
            print(f"{name}: SKIP (no checkpoint at {ckpt_path})")
            continue

        model = SIREN_SDF().to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)

        out_path = OUT_DIR / f"{name}.obj"
        t0 = time.time()
        result = mesh_one(model, device, out_path)
        elapsed = time.time() - t0

        if result[0] is None:
            print(f"{name}: FAILED — {result[1]}")
        else:
            print(f"{name}: {result[0]} verts, {result[1]} faces, {elapsed:.1f}s")

    # Tar them up for easy scp
    tar_path = OUT_DIR / "check_h90.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for obj in OUT_DIR.glob("*.obj"):
            tar.add(obj, arcname=obj.name)
    size_mb = tar_path.stat().st_size / 1024 / 1024
    print(f"\nPacked: {tar_path} ({size_mb:.1f} MB)")
    print("\nTo download to Mac:")
    print(f"  scp <vast-user>@<vast-ip>:/workspace/hypernet/{tar_path} ~/Downloads/")


if __name__ == "__main__":
    main()
