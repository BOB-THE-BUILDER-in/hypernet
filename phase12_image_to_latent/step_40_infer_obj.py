"""End-to-end OOD test: arbitrary .obj -> rendered views -> latent -> mesh.

Pipeline:
  1. Load .obj with trimesh.
  2. Normalize to unit bounding sphere (same as training renders did).
  3. Render 64 Fibonacci-sphere views with the SAME camera/lighting/material
     as phase5_image_cond.step_10_render_canonical.render_mesh(), so DINOv2
     features land in the same distribution.
  4. Extract DINOv2-base/14 CLS features per view.
  5. Run phase 12 DiT with K views -> standardized latent.
  6. De-standardize, decode through phase 11 shared decoder, marching cubes,
     save .obj.

Artifacts saved to:
    {parent_of_obj}/{obj_stem}_renders/view_{KK}.png         (64 PNGs)
    {parent_of_obj}/{obj_stem}_predicted.obj                 (final mesh)

Run:
    cd /workspace/hypernet
    python -m phase12_image_to_latent.step_40_infer_obj \
        --obj_path /workspace/hypernet/phase12_image_to_latent/tunnel.obj \
        -K 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .configs import (
    CFG, DIT_CKPT_PATH, LATENT_STATS_PATH, DECODER_CKPT_PATH,
    LATENT_DIM, IMAGE_FEATURE_DIM, IMAGE_RESOLUTION, DINO_MODEL,
    MULTIVIEW_DIR,
)
from .dataset import load_latent_stats
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose

# Reuse the exact rendering function used to make training images
sys.path.insert(0, str(Path("/workspace/hypernet")))
from phase5_image_cond.step_10_render_canonical import (
    render_mesh as _render_mesh_internal,
    make_camera_pose,
)
import phase5_image_cond.step_10_render_canonical as _render_mod

# Reuse phase 11 decoder + marching cubes utilities
from phase11_deepsdf.deepsdf_decoder import make_decoder
from phase11_deepsdf.step_20_verify import (
    query_grid_sdf, marching_cubes_sdf, write_obj,
)


def fibonacci_views(n_views: int):
    """Same as render_full_coverage.py — must match exactly."""
    out = []
    for i in range(n_views):
        y = 1.0 - (i + 0.5) * (2.0 / n_views)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * i
        az = (np.degrees(theta) % 360.0)
        el = np.degrees(np.arcsin(y))
        out.append((float(az), float(el)))
    return out


def render_one_view(verts, faces, az_deg, el_deg, out_path):
    """Render verts/faces from (az, el) — patches make_camera_pose temporarily."""
    orig_make_pose = _render_mod.make_camera_pose

    def _patched_pose(distance=2.5, elevation_deg=el_deg, azimuth_deg=az_deg,
                      _a=az_deg, _e=el_deg):
        return orig_make_pose(distance, _e, _a)

    _render_mod.make_camera_pose = _patched_pose
    try:
        img = _render_mesh_internal(verts, faces)
    finally:
        _render_mod.make_camera_pose = orig_make_pose
    Image.fromarray(img).save(out_path)
    return img


def load_dinov2(device):
    model = torch.hub.load("facebookresearch/dinov2", DINO_MODEL)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def make_dino_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(IMAGE_RESOLUTION,
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(IMAGE_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])


def load_dit(device):
    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    cfg_dict = blob["config"]
    class _C: pass
    cfg = _C(); cfg.dit = _C()
    for k, v in cfg_dict.items():
        setattr(cfg.dit, k, v)
    model = build_dit(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    sched = DiffusionSchedule(
        num_train_timesteps=blob["diffusion_config"]["num_train_timesteps"],
        schedule=blob["diffusion_config"]["schedule"],
        device=device,
    )
    return model, sched, blob


def load_phase11_decoder(device):
    blob = torch.load(DECODER_CKPT_PATH, map_location=device, weights_only=False)
    decoder = make_decoder(device)
    decoder.load_state_dict(blob["state_dict"])
    decoder.eval()
    return decoder, blob


@torch.no_grad()
def predict_latent(model, sched, image_feats, pose_az, pose_el,
                   latent_dim, device, n_inference_steps=50):
    K = image_feats.shape[0]
    feats = image_feats.unsqueeze(0)
    poses = torch.stack([pose_az, pose_el], dim=-1).unsqueeze(0)
    pose_emb = encode_pose(poses[..., 0], poses[..., 1])
    view_tokens = model.make_view_tokens(feats, pose_emb)
    view_mask = torch.ones(1, K, dtype=torch.bool, device=device)
    z_norm = sched.ddim_sample(
        model, shape=(1, latent_dim),
        n_inference_steps=n_inference_steps,
        view_tokens=view_tokens, view_mask=view_mask,
        view_tokens_uncond=None, view_mask_uncond=None,
        guidance_scale=1.0, device=device,
    )
    return z_norm[0]


def load_obj_as_arrays(obj_path):
    import trimesh
    m = trimesh.load(obj_path, process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        # combine all geometries
        m = trimesh.util.concatenate(
            [g for g in m.geometry.values()]
        )
    verts = np.asarray(m.vertices, dtype=np.float32)
    faces = np.asarray(m.faces, dtype=np.int64)
    return verts, faces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_path", type=str, required=True)
    parser.add_argument("-K", "--num_views", type=int, default=8,
                        help="how many of the 64 views to feed the DiT")
    parser.add_argument("--n_views_to_render", type=int, default=64,
                        help="render this many (must be >= K)")
    parser.add_argument("--res", type=int, default=192, help="MC grid")
    parser.add_argument("--n_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip_render", action="store_true",
                        help="reuse cached renders if present")
    args = parser.parse_args()

    device = CFG.device
    obj_path = Path(args.obj_path)
    if not obj_path.exists():
        raise SystemExit(f"missing {obj_path}")

    obj_stem = obj_path.stem
    work_dir = obj_path.parent / f"{obj_stem}_ood"
    renders_dir = work_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ood] obj_path={obj_path}")
    print(f"[ood] work_dir={work_dir}")

    # ---- 1) load + 2) normalize happens inside render_mesh() (it calls
    #         normalize_mesh on every render call) ----
    print(f"[ood] loading .obj ...")
    verts, faces = load_obj_as_arrays(obj_path)
    print(f"[ood] verts={verts.shape}  faces={faces.shape}")
    # sanity: normalize_mesh inside render_mesh will center+scale to unit sphere

    # ---- 3) render 64 views ----
    views = fibonacci_views(args.n_views_to_render)
    if not args.skip_render or not all(
        (renders_dir / f"view_{i:02d}.png").exists()
        for i in range(args.n_views_to_render)
    ):
        print(f"[ood] rendering {args.n_views_to_render} views ...")
        t0 = time.time()
        for v_idx, (az, el) in enumerate(views):
            out_path = renders_dir / f"view_{v_idx:02d}.png"
            render_one_view(verts, faces, az, el, out_path)
            if (v_idx + 1) % 16 == 0:
                print(f"  rendered {v_idx+1}/{args.n_views_to_render}  "
                      f"elapsed={time.time()-t0:.1f}s")
        print(f"[ood] renders done in {time.time()-t0:.1f}s -> {renders_dir}")
    else:
        print(f"[ood] reusing cached renders in {renders_dir}")

    # ---- 4) DINOv2 features on first K views ----
    K = args.num_views
    if K > args.n_views_to_render:
        raise SystemExit(f"K={K} > rendered views={args.n_views_to_render}")

    print(f"[ood] loading DINOv2 ({DINO_MODEL}) ...")
    dino = load_dinov2(device)
    tfm = make_dino_transform()

    feats_list = []
    for v_idx in range(K):
        img = Image.open(renders_dir / f"view_{v_idx:02d}.png").convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = dino(x)                                # (1, 768)
        feats_list.append(f.float()[0])
    feats = torch.stack(feats_list, dim=0)             # (K, 768)
    print(f"[ood] features: {tuple(feats.shape)}  "
          f"||f|| mean={feats.norm(dim=-1).mean():.3f}")

    # ---- 5) DiT predicts latent ----
    print(f"[ood] loading DiT ...")
    dit, sched, dit_blob = load_dit(device)
    latent_dim = dit_blob["config"]["latent_dim"]
    lat_mean, lat_std = load_latent_stats()
    lat_mean = lat_mean.to(device)
    lat_std = lat_std.to(device)

    # poses for the K views we used
    pose_az = torch.tensor([views[i][0] for i in range(K)],
                            dtype=torch.float32, device=device)
    pose_el = torch.tensor([views[i][1] for i in range(K)],
                            dtype=torch.float32, device=device)

    torch.manual_seed(args.seed)
    z_norm = predict_latent(
        dit, sched, feats, pose_az, pose_el,
        latent_dim, device,
        n_inference_steps=args.n_inference_steps,
    )
    z_pred = z_norm * lat_std + lat_mean
    print(f"[ood] z_pred:  ||z||={z_pred.norm():.3f}  "
          f"min={z_pred.min():.3f}  max={z_pred.max():.3f}")

    # nearest training latent (for reference)
    ref_blob = torch.load(
        DIT_CKPT_PATH.parent.parent / "phase11_results" / "shape_latents.pt",
        map_location=device, weights_only=False,
    )
    ref_codes = ref_blob["codes"].to(device)
    ref_obj_ids = ref_blob["obj_ids"]
    cos_to_all = (
        (ref_codes / ref_codes.norm(dim=-1, keepdim=True).clamp_min(1e-8)) @
        (z_pred / z_pred.norm().clamp_min(1e-8))
    ).cpu()
    top5 = cos_to_all.topk(5)
    print(f"[ood] top-5 nearest training latents to PREDICTION:")
    for r, (s, idx) in enumerate(zip(top5.values, top5.indices)):
        print(f"    #{r+1}: obj_{ref_obj_ids[int(idx)]:04d}  cos={float(s):.4f}")

    # ---- 6) decode -> mesh ----
    print(f"[ood] decoding through phase 11 shared decoder ...")
    decoder, _ = load_phase11_decoder(device)
    sdf = query_grid_sdf(decoder, z_pred, args.res, device)
    print(f"[ood] SDF range: [{sdf.min():.4f}, {sdf.max():.4f}]")
    verts_pred, faces_pred = marching_cubes_sdf(sdf, level=0.0)
    if len(verts_pred) == 0:
        print(f"[ood] marching cubes FAILED (no zero crossing in SDF)")
        return

    out_mesh = work_dir / f"{obj_stem}_predicted_K{K}.obj"
    write_obj(out_mesh, verts_pred, faces_pred)
    print(f"[ood] verts={len(verts_pred):,}  faces={len(faces_pred):,}")
    print(f"[ood] mesh -> {out_mesh}")
    print(f"[ood] view_00 (front view of input) for reference: "
          f"{renders_dir/'view_00.png'}")


if __name__ == "__main__":
    main()
