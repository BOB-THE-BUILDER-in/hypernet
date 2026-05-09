"""End-to-end inference: image(s) -> 64-dim latent -> SDF mesh.

Pipeline:
  1. Load DiT, latent stats, phase11 shared decoder.
  2. For each requested obj_id, fetch K views' DINOv2 features + camera poses.
  3. DDIM denoise -> standardized latent.
  4. De-standardize: z = z_norm * std + mean.
  5. Query phase11 decoder on a 3D grid: SDF = decoder(z, points).
  6. Marching cubes -> mesh.

Run:
    cd /workspace/hypernet
    # recall test on 5 training shapes, K=8 views:
    python -m phase12_image_to_latent.step_30_infer --obj 0 5 9 15 19 -K 8

    # recall test with single view:
    python -m phase12_image_to_latent.step_30_infer --obj 0 5 9 15 19 -K 1
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .configs import (
    CFG, DIT_CKPT_PATH, LATENT_STATS_PATH, DECODER_CKPT_PATH,
    DINO_FEATURES_PATH, PHASE12_DIR, SAMPLES_DIR,
)
from .dataset import load_latent_stats
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose, load_view_poses

# Reuse phase11 decoder
from phase11_deepsdf.deepsdf_decoder import make_decoder
from phase11_deepsdf.step_20_verify import (
    query_grid_sdf, marching_cubes_sdf, write_obj,
)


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
    """image_feats: (K, 768)
       pose_az, pose_el: (K,) degrees
    """
    K = image_feats.shape[0]
    feats = image_feats.unsqueeze(0)                          # (1, K, 768)
    poses = torch.stack([pose_az, pose_el], dim=-1).unsqueeze(0)  # (1, K, 2)
    pose_emb = encode_pose(poses[..., 0], poses[..., 1])      # (1, K, pose_dim)
    view_tokens = model.make_view_tokens(feats, pose_emb)
    view_mask = torch.ones(1, K, dtype=torch.bool, device=device)

    z_norm = sched.ddim_sample(
        model, shape=(1, latent_dim),
        n_inference_steps=n_inference_steps,
        view_tokens=view_tokens, view_mask=view_mask,
        view_tokens_uncond=None, view_mask_uncond=None,
        guidance_scale=1.0, device=device,
    )
    return z_norm[0]                                           # (latent_dim,)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, nargs="+", required=True,
                        help="obj_ids to reconstruct (must have multiview cache)")
    parser.add_argument("-K", "--num_views", type=int, default=8,
                        help="number of views to condition on")
    parser.add_argument("--res", type=int, default=192)
    parser.add_argument("--n_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    device = CFG.device
    out_dir = args.out_dir or (SAMPLES_DIR / f"K{args.num_views}")
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)

    # ---- load all artifacts ----
    print(f"[infer] loading DiT...")
    dit, sched, dit_blob = load_dit(device)
    latent_dim = dit_blob["config"]["latent_dim"]
    print(f"[infer] DiT @ step={dit_blob['step']}  ema={dit_blob['loss_ema']:.6f}  "
          f"latent_dim={latent_dim}")

    print(f"[infer] loading phase11 decoder...")
    decoder, dec_blob = load_phase11_decoder(device)
    trained_obj_ids = dec_blob["obj_ids"]

    print(f"[infer] loading latent stats...")
    lat_mean, lat_std = load_latent_stats()
    lat_mean = lat_mean.to(device)
    lat_std = lat_std.to(device)

    print(f"[infer] loading multiview cache...")
    cache = torch.load(DINO_FEATURES_PATH, map_location=device, weights_only=False)
    feats_all = cache["features"].to(device)                   # (N, V, 768)
    cache_obj_ids = cache["obj_ids"]
    n_views = cache["n_views"]
    poses_all = load_view_poses().to(device)                   # (V, 2)

    # ---- also load reference latents (for recall comparison) ----
    ref_blob = torch.load(
        DIT_CKPT_PATH.parent.parent / "phase11_results" / "shape_latents.pt",
        map_location=device, weights_only=False,
    )
    ref_codes = ref_blob["codes"].to(device)
    ref_obj_ids = ref_blob["obj_ids"]

    # ---- run each requested obj ----
    K = args.num_views
    if K > n_views:
        raise SystemExit(f"K={K} > available views={n_views}")

    print(f"\n[infer] running with K={K} views, n_inference_steps={args.n_inference_steps}\n")

    for obj_id in args.obj:
        if obj_id not in cache_obj_ids:
            print(f"[skip] obj_{obj_id:04d} not in DINOv2 cache")
            continue

        ci = cache_obj_ids.index(obj_id)
        # pick first K views (deterministic) — or could be random
        view_idxs = torch.arange(K, device=device)
        feats = feats_all[ci, view_idxs]                       # (K, 768)
        az = poses_all[view_idxs, 0]
        el = poses_all[view_idxs, 1]

        z_norm = predict_latent(
            dit, sched, feats, az, el,
            latent_dim, device,
            n_inference_steps=args.n_inference_steps,
        )
        z_pred = z_norm * lat_std + lat_mean                    # de-standardize

        # ---- recall stats ----
        if obj_id in ref_obj_ids:
            ri = ref_obj_ids.index(obj_id)
            z_true = ref_codes[ri]
            cos_to_true = float(
                (z_pred / z_pred.norm()).dot(z_true / z_true.norm())
            )
            l2 = float((z_pred - z_true).norm())

            # distance to all training latents
            cos_to_all = (
                (ref_codes / ref_codes.norm(dim=-1, keepdim=True).clamp_min(1e-8)) @
                (z_pred / z_pred.norm().clamp_min(1e-8))
            ).cpu()
            top5 = cos_to_all.topk(5)
            print(f"obj_{obj_id:04d}:  ||z_pred||={z_pred.norm():.3f}  "
                  f"||z_true||={z_true.norm():.3f}  "
                  f"cos(pred,true)={cos_to_true:.4f}  L2={l2:.3f}")
            print(f"  top-5 nearest training latents to PREDICTION:")
            for r, (s, idx) in enumerate(zip(top5.values, top5.indices)):
                tag = "  <-- TRUE" if int(idx) == ri else ""
                print(f"    #{r+1}: obj_{ref_obj_ids[int(idx)]:04d}  "
                      f"cos={float(s):.4f}{tag}")
        else:
            print(f"obj_{obj_id:04d}:  ||z_pred||={z_pred.norm():.3f}  "
                  f"(not in trained set — OOD)")

        # ---- decode to mesh ----
        sdf = query_grid_sdf(decoder, z_pred, args.res, device)
        verts, faces = marching_cubes_sdf(sdf, level=0.0)
        if len(verts) == 0:
            print(f"  marching cubes failed (sdf range "
                  f"[{sdf.min():.3f}, {sdf.max():.3f}])")
            continue
        out_path = out_dir / f"obj_{obj_id:04d}_K{K}.obj"
        write_obj(out_path, verts, faces)
        print(f"  verts={len(verts):,}  -> {out_path}\n")


if __name__ == "__main__":
    main()
