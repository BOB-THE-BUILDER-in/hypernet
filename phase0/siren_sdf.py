"""
Neural Implicit SDF using SIREN
Fits f(x,y,z) -> signed distance to a single mesh.

Usage:
    python siren_sdf.py --mesh path/to/mesh.obj
    python siren_sdf.py --mesh path/to/mesh.obj --steps 5000 --hidden 256 --layers 4

Outputs:
    output_sdf/reconstruction.obj  — marching cubes mesh
    output_sdf/siren_sdf_weights.pt — trained weights

NOTE (Phase 0): we only import SIREN_SDF from this file. The training/mesh I/O
below is left intact so the file is unchanged from your canonical version.
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh
from skimage.measure import marching_cubes


# ─── SIREN ──────────────────────────────────────────────────────────────────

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
    def __init__(self, in_features=3, hidden_features=256, hidden_layers=3, omega_0=30.0):
        super().__init__()
        layers = []
        layers.append(SirenLayer(in_features, hidden_features, omega_0, is_first=True))
        for _ in range(hidden_layers):
            layers.append(SirenLayer(hidden_features, hidden_features, omega_0))
        self.net = nn.Sequential(*layers)
        # Output: raw SDF value (no activation)
        self.final = nn.Linear(hidden_features, 1)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden_features) / omega_0
            self.final.weight.uniform_(-bound, bound)

    def forward(self, coords):
        """coords: (N, 3) -> (N, 1) signed distance"""
        return self.final(self.net(coords))


# ─── Data: Sample SDF from Mesh ────────────────────────────────────────────

def sample_sdf_from_mesh(mesh, n_surface=100000, n_space=50000):
    """
    Sample points and their SDF values from a mesh.
    Strategy:
      - Surface points + small noise (near-surface detail)
      - Uniform random points in bounding box (global structure)
    """
    # Normalize mesh to [-1, 1] cube
    vertices = mesh.vertices.copy()
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    vertices -= center
    scale = np.abs(vertices).max()
    vertices /= scale * 1.1  # slight margin
    mesh_normalized = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)

    print(f"Mesh: {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces")

    # 1) Near-surface samples
    surface_pts, _ = trimesh.sample.sample_surface(mesh_normalized, n_surface)
    surface_pts = surface_pts.astype(np.float32)

    # Add noise at multiple scales for near-surface detail
    noise_small = surface_pts + np.random.randn(*surface_pts.shape).astype(np.float32) * 0.005
    noise_medium = surface_pts + np.random.randn(*surface_pts.shape).astype(np.float32) * 0.02
    noise_large = surface_pts + np.random.randn(*surface_pts.shape).astype(np.float32) * 0.1

    # 2) Uniform samples in [-1, 1]^3
    uniform_pts = np.random.uniform(-1, 1, (n_space, 3)).astype(np.float32)

    # Combine all points
    all_pts = np.concatenate([surface_pts, noise_small, noise_medium, noise_large, uniform_pts], axis=0)

    # Compute SDF for all points
    print("Computing SDF values...")
    t0 = time.time()

    # Process in chunks to keep memory reasonable
    chunk_size = 50000
    sdf = np.zeros(len(all_pts), dtype=np.float32)

    for i in range(0, len(all_pts), chunk_size):
        chunk = all_pts[i:i+chunk_size]
        closest, distance, triangle_id = trimesh.proximity.closest_point(mesh_normalized, chunk)

        # Sign from dot product: (point - closest) · face_normal
        # If pointing same direction as normal -> outside (positive)
        # If pointing opposite -> inside (negative)
        face_normals = mesh_normalized.face_normals[triangle_id]
        direction = chunk - closest
        dots = np.sum(direction * face_normals, axis=-1)
        sign = np.where(dots >= 0, 1.0, -1.0)

        sdf[i:i+chunk_size] = distance.astype(np.float32) * sign.astype(np.float32)
        print(f"  Chunk {i//chunk_size + 1}/{math.ceil(len(all_pts)/chunk_size)} done")

    print(f"SDF computed for {len(all_pts):,} points in {time.time() - t0:.1f}s")

    return (
        torch.from_numpy(all_pts),
        torch.from_numpy(sdf).unsqueeze(-1),
        mesh_normalized,
    )


# ─── Training ─────────────────────────────────────────────────────────────

def train(args):
    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Load mesh
    mesh = trimesh.load(args.mesh, force="mesh")
    points, sdf_vals, mesh_norm = sample_sdf_from_mesh(
        mesh, n_surface=args.n_surface, n_space=args.n_space
    )
    points = points.to(device)
    sdf_vals = sdf_vals.to(device)

    # Model
    model = SIREN_SDF(
        in_features=3,
        hidden_features=args.hidden,
        hidden_layers=args.layers,
        omega_0=args.omega,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    # Output dir
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clamp SDF targets to avoid outliers dominating the loss
    sdf_clamp = args.sdf_clamp
    sdf_vals_clamped = torch.clamp(sdf_vals, -sdf_clamp, sdf_clamp)

    # Training loop (full-batch for MPS speed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        pred = model(points)
        pred_clamped = torch.clamp(pred, -sdf_clamp, sdf_clamp)

        # L1 loss (more robust than L2 for SDF)
        loss = F.l1_loss(pred_clamped, sdf_vals_clamped)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0:
            elapsed = time.time() - t0
            print(f"Step {step:5d}/{args.steps}  |  Loss: {loss.item():.6f}  |  Time: {elapsed:.1f}s")

    # Save weights
    torch.save(model.state_dict(), out_dir / "siren_sdf_weights.pt")
    print(f"\nWeights saved: {out_dir / 'siren_sdf_weights.pt'}")

    # Extract mesh with marching cubes
    print("\nExtracting mesh with marching cubes...")
    extract_mesh(model, device, resolution=args.mc_resolution, path=out_dir / "reconstruction.obj")

    # Also save the normalized ground truth for comparison
    mesh_norm.export(out_dir / "ground_truth_normalized.obj")
    print(f"Ground truth: {out_dir / 'ground_truth_normalized.obj'}")


# ─── Marching Cubes Extraction ─────────────────────────────────────────────

@torch.no_grad()
def extract_mesh(model, device, resolution=256, path="reconstruction.obj"):
    model.eval()

    # Create 3D grid in [-1, 1]^3
    t0 = time.time()
    lin = np.linspace(-1, 1, resolution, dtype=np.float32)
    xx, yy, zz = np.meshgrid(lin, lin, lin, indexing="ij")
    grid_pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    grid_tensor = torch.from_numpy(grid_pts).to(device)

    # Query in chunks (resolution^3 can be large)
    chunk = 65536
    sdf_values = []
    for i in range(0, len(grid_tensor), chunk):
        sdf_values.append(model(grid_tensor[i:i+chunk]).cpu())
    sdf_vol = torch.cat(sdf_values, dim=0).numpy().reshape(resolution, resolution, resolution)

    print(f"Grid queried: {resolution}^3 = {resolution**3:,} points in {time.time()-t0:.1f}s")

    # Marching cubes at level=0
    try:
        verts, faces, normals, _ = marching_cubes(sdf_vol, level=0.0, spacing=(2/resolution, 2/resolution, 2/resolution))
        # Shift vertices to [-1, 1] range
        verts = verts - 1.0
        recon_mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)
        recon_mesh.export(str(path))
        print(f"Reconstruction: {len(verts):,} verts, {len(faces):,} faces -> {path}")
    except Exception as e:
        print(f"Marching cubes failed: {e}")

    model.train()


# ─── CLI ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIREN Neural Implicit SDF")
    parser.add_argument("--mesh", type=str, required=True, help="Path to input mesh (OBJ, PLY, STL...)")
    parser.add_argument("--steps", type=int, default=3000, help="Training steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--layers", type=int, default=3, help="Number of hidden layers")
    parser.add_argument("--omega", type=float, default=30.0, help="SIREN omega_0")
    parser.add_argument("--n_surface", type=int, default=50000, help="Surface sample count")
    parser.add_argument("--n_space", type=int, default=25000, help="Uniform sample count")
    parser.add_argument("--sdf_clamp", type=float, default=0.1, help="Clamp SDF targets to [-c, c]")
    parser.add_argument("--mc_resolution", type=int, default=256, help="Marching cubes resolution")
    parser.add_argument("--output_dir", type=str, default="output_sdf", help="Output directory")
    parser.add_argument("--log_every", type=int, default=100, help="Log interval")
    args = parser.parse_args()

    train(args)
