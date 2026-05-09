"""Phase 6 step 30: image -> 3D mesh.

Two modes:
  1. --image <path>            run DINOv2 on a user-supplied image
  2. --obj <id> --view <k>     use a training image (by obj_id, view_idx)

Pipeline:
  image -> DINOv2 -> 768-dim CLS feature -> DiT denoising via DDIM -> 
  54,785-dim weight vector -> ReLU+PE architecture -> SDF on grid ->
  marching cubes -> mesh

Run:
    cd /workspace/hypernet
    python -m phase6_image_cond.step_30_infer --obj 119 --view 0
    python -m phase6_image_cond.step_30_infer --image /path/to/img.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .configs import (
    CFG, DIT_CKPT_PATH, NORM_STATS_PATH, DINO_FEATURES_PATH, SAMPLES_DIR,
    MULTIVIEW_DIR, DECODER_PARAMS_RAW, DINO_MODEL,
)
from .dataset import (
    flat_to_tokens, tokens_to_flat, denormalize, load_norm_stats,
)
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .step_05_extract_dino_features import load_dinov2, make_transform

# decoder lives in phase1_relu_pershape
from phase1_relu_pershape.relu_sdf import (
    make_relu_sdf, unflatten_to_state_dict,
)
from phase1_relu_pershape.step_30_verify_reconstruction import (
    query_grid_sdf, marching_cubes_sdf, write_obj,
)


def load_dit(device: str):
    if not DIT_CKPT_PATH.exists():
        raise SystemExit(f"missing DiT checkpoint at {DIT_CKPT_PATH}")
    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    cfg_dict = blob["config"]
    # build with stored config
    class _C: pass
    cfg_obj = _C()
    cfg_obj.dit = _C()
    for k, v in cfg_dict.items():
        setattr(cfg_obj.dit, k, v)
    model = build_dit(cfg_obj).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    print(f"[infer] DiT @ step {blob['step']}, ema={blob.get('loss_ema'):.5f}")
    return model, blob


def get_image_feature(args, device: str) -> torch.Tensor:
    """Returns a (1, 768) image feature tensor, ready to feed the DiT."""
    if args.image is not None:
        # user-supplied image: run DINOv2 fresh
        dino = load_dinov2(device)
        tfm = make_transform()
        img = Image.open(args.image).convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = dino(x).float()                         # (1, 768)
        del dino
        return feat
    else:
        # training image lookup from cache
        cache = torch.load(DINO_FEATURES_PATH, map_location="cpu",
                           weights_only=False)
        feats = cache["features"]                          # (N_obj, N_views, 768)
        obj_ids = cache["obj_ids"]
        if args.obj not in obj_ids:
            raise SystemExit(f"obj {args.obj} not in DINO cache. "
                             f"Available examples: {obj_ids[:5]}...")
        oi = obj_ids.index(args.obj)
        return feats[oi, args.view].unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                        help="path to an image; ignored if --obj is set")
    parser.add_argument("--obj", type=int, default=None,
                        help="training obj_id (uses cached DINO features)")
    parser.add_argument("--view", type=int, default=0,
                        help="view index (0-63) when using --obj")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=None,
                        help="classifier-free guidance scale; "
                             "default uses CFG.sample.cfg_guidance_scale")
    parser.add_argument("--mc_res", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_name", type=str, default=None)
    args = parser.parse_args()

    if args.image is None and args.obj is None:
        raise SystemExit("supply either --image PATH or --obj ID --view K")

    device = CFG.device
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # ---- DiT ----
    dit, dit_blob = load_dit(device)

    # ---- diffusion schedule ----
    sched = DiffusionSchedule(
        num_train_timesteps=dit_blob["diffusion_config"]["num_train_timesteps"],
        schedule=dit_blob["diffusion_config"]["schedule"],
        device=device,
    )

    # ---- image feature ----
    cond = get_image_feature(args, device)              # (1, 768)
    print(f"[infer] image feature: norm={cond.norm():.3f}")

    # ---- DDIM sampling ----
    torch.manual_seed(args.seed)
    n_tokens = dit_blob["config"]["n_tokens"]
    token_dim = dit_blob["config"]["token_in_dim"]
    shape = (1, n_tokens, token_dim)

    guidance = args.guidance_scale if args.guidance_scale is not None \
        else CFG.sample.cfg_guidance_scale
    cond_uncond = torch.zeros_like(cond) if guidance != 1.0 else None
    print(f"[infer] DDIM {args.num_inference_steps} steps, guidance={guidance}")

    z_norm_tokens = sched.ddim_sample(
        dit, shape,
        n_inference_steps=args.num_inference_steps,
        cond=cond, cond_uncond=cond_uncond, guidance_scale=guidance,
        device=device,
    )
    z_norm = tokens_to_flat(z_norm_tokens)               # (1, 54785)

    # ---- denormalize back to raw weight space ----
    mean, std = load_norm_stats()
    mean = mean.to(device)
    std = std.to(device)
    weights_raw = z_norm[0] * std + mean                  # (54785,)
    print(f"[infer] predicted weights: norm={weights_raw.norm():.3f}, "
          f"mean={weights_raw.mean():.4f}, std={weights_raw.std():.4f}")

    # ---- decode through ReLU+PE architecture ----
    template = make_relu_sdf(device)
    sd = unflatten_to_state_dict(weights_raw, template.state_dict())
    template.load_state_dict(sd)
    template.eval()

    sdf = query_grid_sdf(template, args.mc_res, device)
    print(f"[infer] sdf range [{sdf.min():.4f}, {sdf.max():.4f}]")
    verts, faces = marching_cubes_sdf(sdf, level=0.0)
    if len(verts) == 0:
        print(f"[infer] marching cubes failed (no zero crossing)")
        return

    # ---- save mesh ----
    if args.out_name is not None:
        out_path = SAMPLES_DIR / args.out_name
    elif args.obj is not None:
        out_path = SAMPLES_DIR / f"obj_{args.obj:04d}_view{args.view:02d}_pred.obj"
    else:
        stem = Path(args.image).stem
        out_path = SAMPLES_DIR / f"{stem}_pred.obj"
    if not str(out_path).endswith(".obj"):
        out_path = out_path.with_suffix(".obj")

    write_obj(out_path, verts, faces)
    print(f"[infer] saved -> {out_path}  verts={len(verts):,} faces={len(faces):,}")


if __name__ == "__main__":
    main()
