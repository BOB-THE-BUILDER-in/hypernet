"""Phase7 inference.

Usage examples (run from /workspace/hypernet):

  # 1 view from training cache
  python -m phase7_multiview_cond.step_30_infer --obj 119 --views 0

  # 4 views from training cache
  python -m phase7_multiview_cond.step_30_infer --obj 119 --views 0 16 32 48

  # 8 external images with poses (each as path:az:el)
  python -m phase7_multiview_cond.step_30_infer \\
      --image /path/a.png:0:25 /path/b.png:90:25 /path/c.png:180:25

  # external images, no pose info (model uses its null-pose token)
  python -m phase7_multiview_cond.step_30_infer \\
      --image /path/a.png /path/b.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .configs import (
    CFG, DIT_CKPT_PATH, NORM_STATS_PATH, DINO_FEATURES_PATH, SAMPLES_DIR,
    DECODER_PARAMS_RAW, IMAGE_FEATURE_DIM,
)
from .dataset import flat_to_tokens, tokens_to_flat
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose, load_view_poses

# decoder lives in phase1_relu_pershape (re-used)
from phase1_relu_pershape.relu_sdf import (
    make_relu_sdf, unflatten_to_state_dict,
)
from phase1_relu_pershape.step_30_verify_reconstruction import (
    query_grid_sdf, marching_cubes_sdf, write_obj,
)


def load_dit(device: str):
    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    cfg_dict = blob["config"]
    class _C: pass
    cfg_obj = _C(); cfg_obj.dit = _C()
    for k, v in cfg_dict.items():
        setattr(cfg_obj.dit, k, v)
    model = build_dit(cfg_obj).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    print(f"[infer] DiT step={blob['step']} ema={blob['loss_ema']:.5f} "
          f"K_max={blob.get('K_max', 8)}")
    return model, blob


def load_norm_stats():
    s = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=False)
    return s["mean"], s["std"]


def parse_image_arg(arg: str) -> tuple[str, float | None, float | None]:
    """'path' or 'path:az:el' -> (path, az, el or None)."""
    parts = arg.split(":")
    if len(parts) == 1:
        return parts[0], None, None
    if len(parts) == 3:
        return parts[0], float(parts[1]), float(parts[2])
    raise SystemExit(f"bad --image arg '{arg}'; expected PATH or PATH:az:el")


def build_views_from_training(obj_id: int, view_idxs: list[int], device: str
                              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (feats Kx768, poses Kx2, has_pose Kx bool)."""
    cache = torch.load(DINO_FEATURES_PATH, map_location="cpu", weights_only=False)
    obj_ids = cache["obj_ids"]
    if obj_id not in obj_ids:
        raise SystemExit(f"obj {obj_id} not in DINO cache")
    oi = obj_ids.index(obj_id)
    feats = cache["features"][oi, view_idxs].to(device)               # (K, 768)
    poses = load_view_poses()[view_idxs].to(device)                   # (K, 2)
    has_pose = torch.ones(len(view_idxs), dtype=torch.bool, device=device)
    return feats, poses, has_pose


def build_views_from_paths(image_args: list[str], device: str
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run DINOv2 on each image. Poses optional via 'path:az:el' syntax."""
    # only import here so phase7 inference for cached-only paths doesn't
    # need to download DINO every time
    from phase6_image_cond.step_05_extract_dino_features import (
        load_dinov2, make_transform,
    )
    dino = load_dinov2(device)
    tfm = make_transform()
    feats_list = []
    poses_list = []
    has_pose_list = []
    for arg in image_args:
        path, az, el = parse_image_arg(arg)
        img = Image.open(path).convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = dino(x).float()                                        # (1, 768)
        feats_list.append(f[0])
        poses_list.append(torch.tensor(
            [az if az is not None else 0.0, el if el is not None else 0.0],
            dtype=torch.float32, device=device,
        ))
        has_pose_list.append(az is not None and el is not None)
    feats = torch.stack(feats_list, dim=0)                              # (K, 768)
    poses = torch.stack(poses_list, dim=0)                              # (K, 2)
    has_pose = torch.tensor(has_pose_list, dtype=torch.bool, device=device)
    del dino
    return feats, poses, has_pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, default=None,
                        help="cached training obj_id")
    parser.add_argument("--views", type=int, nargs="+", default=None,
                        help="view indices for --obj (e.g. 0 16 32 48)")
    parser.add_argument("--image", type=str, nargs="+", default=None,
                        help="external image(s); each as PATH or PATH:az:el")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--mc_res", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_name", type=str, default=None)
    args = parser.parse_args()

    if args.obj is None and args.image is None:
        raise SystemExit("supply either --obj ID --views ... or --image PATH ...")

    device = CFG.device
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # ---- model + schedule ----
    model, blob = load_dit(device)
    sched = DiffusionSchedule(
        num_train_timesteps=blob["diffusion_config"]["num_train_timesteps"],
        schedule=blob["diffusion_config"]["schedule"],
        device=device,
    )
    K_max = blob.get("K_max", 8)

    # ---- views ----
    if args.obj is not None:
        if args.views is None:
            args.views = [0]
        feats, poses, has_pose = build_views_from_training(
            args.obj, args.views, device,
        )
    else:
        feats, poses, has_pose = build_views_from_paths(args.image, device)

    K = feats.shape[0]
    print(f"[infer] K={K} views (cap K_max={K_max}); pose info present: "
          f"{int(has_pose.sum())}/{K}")
    if K > K_max:
        print(f"[infer] WARNING: K={K} > K_max={K_max} from training. "
              f"DiT may not handle this gracefully; using all anyway.")

    # ---- build view tokens ----
    pose_emb = encode_pose(poses[..., 0], poses[..., 1])   # (K, pose_dim)
    # for views without pose info, swap in null_pose
    if (~has_pose).any():
        null = model.null_pose[0, 0].detach()              # (pose_dim,)
        pose_emb = torch.where(has_pose.unsqueeze(-1), pose_emb, null.unsqueeze(0))

    feats_b = feats.unsqueeze(0)        # (1, K, 768)
    pose_emb_b = pose_emb.unsqueeze(0)  # (1, K, pose_dim)
    view_tokens = model.make_view_tokens(feats_b, pose_emb_b)   # (1, K, d_model)
    view_mask = torch.ones(1, K, dtype=torch.bool, device=device)

    # ---- guidance: use all-False mask as "uncond" ----
    guidance = (args.guidance_scale if args.guidance_scale is not None
                else CFG.sample.cfg_guidance_scale)
    if guidance != 1.0:
        view_tokens_uncond = view_tokens
        view_mask_uncond = torch.zeros_like(view_mask)
    else:
        view_tokens_uncond = None
        view_mask_uncond = None

    # ---- DDIM ----
    torch.manual_seed(args.seed)
    n_tokens = blob["config"]["n_tokens"]
    token_dim = blob["config"]["token_in_dim"]
    shape = (1, n_tokens, token_dim)
    print(f"[infer] DDIM {args.num_inference_steps} steps, guidance={guidance}")

    z_norm_tokens = sched.ddim_sample(
        model, shape,
        n_inference_steps=args.num_inference_steps,
        view_tokens=view_tokens, view_mask=view_mask,
        view_tokens_uncond=view_tokens_uncond, view_mask_uncond=view_mask_uncond,
        guidance_scale=guidance, device=device,
    )
    z_norm = tokens_to_flat(z_norm_tokens)

    mean, std = load_norm_stats()
    weights_raw = z_norm[0] * std.to(device) + mean.to(device)
    print(f"[infer] predicted weights: norm={weights_raw.norm():.3f} "
          f"mean={weights_raw.mean():.4f} std={weights_raw.std():.4f}")

    template = make_relu_sdf(device)
    sd = unflatten_to_state_dict(weights_raw, template.state_dict())
    template.load_state_dict(sd)
    template.eval()

    sdf = query_grid_sdf(template, args.mc_res, device)
    print(f"[infer] sdf range [{sdf.min():.4f}, {sdf.max():.4f}]")
    verts, faces = marching_cubes_sdf(sdf, level=0.0)
    if len(verts) == 0:
        print("[infer] marching cubes failed (no zero crossing)")
        return

    # filename
    if args.out_name is not None:
        out_path = SAMPLES_DIR / args.out_name
    elif args.obj is not None:
        vstr = "_".join(str(v) for v in args.views)
        out_path = SAMPLES_DIR / f"obj_{args.obj:04d}_K{K}_views_{vstr}.obj"
    else:
        stem = Path(args.image[0].split(":")[0]).stem
        out_path = SAMPLES_DIR / f"{stem}_K{K}.obj"
    if not str(out_path).endswith(".obj"):
        out_path = out_path.with_suffix(".obj")
    write_obj(out_path, verts, faces)
    print(f"[infer] saved -> {out_path}  verts={len(verts):,} faces={len(faces):,}")


if __name__ == "__main__":
    main()
