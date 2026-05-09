"""
Phase 5 step 40: OOD scan (fast version, persistent renderer).

Same as v9 but reuses one OffscreenRenderer across all meshes (~3x faster).

Run:
    cd /workspace/hypernet
    python -m phase5_image_cond.step_40_test_ood

    # decode specific shapes after scan
    python -m phase5_image_cond.step_40_test_ood --decode 0,5,17,42
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.hypernet import Hypernet  # noqa: E402
from phase3_hypernet.configs import ANCHOR_PATH, HYPERNET_CKPT_PATH  # noqa: E402

from phase5_image_cond.step_20_train_encoder import (  # noqa: E402
    ImageEncoder, load_image_as_tensor,
)
from phase5_image_cond.step_10_render_canonical import (  # noqa: E402
    normalize_mesh, make_camera_pose, IMG_RES,
)

PHASE5_DIR = PROJECT_ROOT / "phase5_results"
WATERTIGHT_DIR = PROJECT_ROOT / "data" / "watertight"
ENCODER_MV_CKPT_PATH = PHASE5_DIR / "encoder_multiview.pt"
OOD_DIR = PHASE5_DIR / "ood"

ID_THRESHOLD = 0.999


# ---- persistent renderer ----
_RENDERER = None


def get_renderer():
    """Singleton OffscreenRenderer to avoid recreating it per mesh."""
    global _RENDERER
    import pyrender
    if _RENDERER is None:
        _RENDERER = pyrender.OffscreenRenderer(IMG_RES, IMG_RES)
    return _RENDERER


def render_mesh_fast(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Same as step_10's render_mesh but reuses the OffscreenRenderer."""
    import pyrender, trimesh

    verts_n = normalize_mesh(verts)
    mesh = trimesh.Trimesh(vertices=verts_n, faces=faces, process=True)

    pose = make_camera_pose(distance=2.5, elevation_deg=25.0, azimuth_deg=45.0)

    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 1.0],
        ambient_light=[0.2, 0.2, 0.2],
    )
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.7, 0.7, 0.75, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.4,
    )
    pyr_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
    scene.add(pyr_mesh)

    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(40.0))
    scene.add(camera, pose=pose)

    headlight = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0)
    scene.add(headlight, pose=pose)

    rim_pose = make_camera_pose(distance=2.5, elevation_deg=60, azimuth_deg=-30)
    rim_light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
    scene.add(rim_light, pose=rim_pose)

    r = get_renderer()
    color, _depth = r.render(scene)
    return color


def load_encoder(device):
    blob = torch.load(ENCODER_MV_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    enc = ImageEncoder(latent_dim=cfg["latent_dim"]).to(device)
    enc.load_state_dict(blob["state_dict"])
    enc.eval()
    print(f"[ood] encoder @ step {blob['step']}, ema={blob['loss_ema']:.4f}")
    return enc


def load_hypernet(device):
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    param_shapes = {k: torch.Size(v) for k, v in blob["param_shapes"].items()}
    hyp = Hypernet(
        latent_dim=cfg["latent_dim"], param_shapes=param_shapes,
        trunk_hidden=cfg["trunk_hidden"], trunk_layers=cfg["trunk_layers"],
        head_hidden=cfg["head_hidden"], head_layers=cfg["head_layers"],
        head_final_init_scale=cfg["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob["hypernet_state"])
    hyp.eval()
    return hyp, blob


def render_input_mesh(mesh_path):
    import trimesh
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        if hasattr(mesh, "geometry"):
            mesh = list(mesh.geometry.values())[0]
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    return render_mesh_fast(verts, faces)


def encode(mesh_path, encoder, device):
    name = mesh_path.stem
    OOD_DIR.mkdir(parents=True, exist_ok=True)
    img_arr = render_input_mesh(mesh_path)
    in_path = OOD_DIR / f"{name}_input.png"
    Image.fromarray(img_arr).save(in_path)

    img_tensor = load_image_as_tensor(in_path).unsqueeze(0).to(device)
    with torch.no_grad():
        z_pred = encoder(img_tensor)[0]
    return z_pred, in_path


def classify(z_pred, train_z, train_obj_ids):
    cos_sims = (train_z @ z_pred) / (train_z.norm(dim=-1) * z_pred.norm() + 1e-8)
    top1_idx = cos_sims.argmax().item()
    top1_cos = cos_sims[top1_idx].item()
    top1_obj_id = train_obj_ids[top1_idx]
    is_id = top1_cos >= ID_THRESHOLD
    L2 = (train_z[top1_idx] - z_pred).norm().item()
    return dict(is_id=is_id, nearest_obj_id=top1_obj_id,
                nearest_cos=top1_cos, nearest_L2=L2,
                z_norm=z_pred.norm().item())


def decode_mesh(z_pred, hyp, anchor_state, device, out_path, mc_resolution=192):
    template = make_shape_siren(device)
    with torch.no_grad():
        deltas = hyp(z_pred.unsqueeze(0))
    sd = {k: v + deltas[k][0] for k, v in anchor_state.items()}
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, mc_resolution, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")
    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print("  marching cubes failed")
        return
    import trimesh
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.export(str(out_path))
    print(f"  saved -> {out_path.name}  verts={len(verts):,} faces={len(faces):,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=str, default=None)
    parser.add_argument("--decode", type=str, default=None,
                        help="Comma-separated obj indices to decode after scan")
    parser.add_argument("--mc_resolution", type=int, default=192)
    args = parser.parse_args()

    device = "cuda"

    encoder = load_encoder(device)
    hyp, hyp_blob = load_hypernet(device)
    print(f"[ood] hypernet @ step {hyp_blob['step']}, ema={hyp_blob['loss_ema']:.4e}")

    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    train_z = hyp_blob["latents"]["z"].to(device)
    train_obj_ids = hyp_blob["obj_ids"]

    if args.mesh is not None:
        p = Path(args.mesh)
        z_pred, _ = encode(p, encoder, device)
        c = classify(z_pred, train_z, train_obj_ids)
        cls = "ID" if c["is_id"] else "OOD"
        print(f"\n  {p.stem:>10s}  {cls:>5s}  obj_{c['nearest_obj_id']:04d}  "
              f"cos={c['nearest_cos']:.3f}  L2={c['nearest_L2']:.3f}  "
              f"||z||={c['z_norm']:.3f}")
        out_path = OOD_DIR / f"{p.stem}_pred.obj"
        decode_mesh(z_pred, hyp, anchor_state, device, out_path, args.mc_resolution)
        return

    # Scan all
    mesh_paths = sorted(WATERTIGHT_DIR.glob("obj_*.obj"))
    print(f"[ood] scanning {len(mesh_paths)} meshes (encode only, persistent renderer)")
    print(f"\n{'mesh':>10s}  {'class':>5s}  {'nearest':>10s}  {'cos':>6s}  {'L2':>6s}  {'||z||':>6s}")
    print("-" * 60)

    z_cache = {}
    n_id, n_ood = 0, 0
    for p in mesh_paths:
        try:
            z_pred, _ = encode(p, encoder, device)
        except Exception as e:
            print(f"  {p.stem:>10s}  FAIL  ({e})")
            continue
        c = classify(z_pred, train_z, train_obj_ids)
        cls = "ID" if c["is_id"] else "OOD"
        if c["is_id"]:
            n_id += 1
        else:
            n_ood += 1
        z_cache[p.stem] = z_pred
        print(f"  {p.stem:>10s}  {cls:>5s}  obj_{c['nearest_obj_id']:04d}  "
              f"{c['nearest_cos']:.3f}  {c['nearest_L2']:.3f}  {c['z_norm']:.3f}")

    print(f"\n[ood] summary: {n_id} ID, {n_ood} OOD")

    if args.decode:
        decode_indices = [int(x.strip()) for x in args.decode.split(",")]
        print(f"\n[ood] decoding {len(decode_indices)} shapes")
        for idx in decode_indices:
            name = f"obj_{idx:02d}"
            if name not in z_cache:
                print(f"  {name}: not in cache")
                continue
            print(f"\n[ood] decoding {name}")
            out_path = OOD_DIR / f"{name}_pred.obj"
            decode_mesh(z_cache[name], hyp, anchor_state, device, out_path,
                        args.mc_resolution)


if __name__ == "__main__":
    main()