"""
Phase 2 step 30: sample new shapes via DDIM.
Reads prediction_target from checkpoint (eps or x_0) and uses correct DDIM math.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .configs import (
    CFG, NORM_STATS_PATH, DIT_CKPT_PATH, SAMPLES_DIR,
    N_TOKENS, TOKEN_DIM, SHAPE_PARAMS_RAW,
)
from .dataset import (
    ShapeDataset, load_norm_stats, denormalize, load_shape, tokens_to_flat,
    list_available_obj_ids,
)
from .dit import ShapeDiT
from .diffusion import DiffusionSchedule

sys.path.insert(0, "/workspace/hypernet")
from phase1_pershape.siren_sdf import make_shape_siren, unflatten_to_state_dict  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)


def load_model(device: str) -> tuple[ShapeDiT, dict, str]:
    if not DIT_CKPT_PATH.exists():
        raise SystemExit(f"DiT checkpoint missing at {DIT_CKPT_PATH}")
    blob = torch.load(DIT_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    model = ShapeDiT(
        token_in_dim=cfg["token_in_dim"],
        n_tokens=cfg["n_tokens"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        mlp_ratio=cfg["mlp_ratio"],
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    pred_target = blob.get("diffusion_config", {}).get("prediction_target", "x_0")
    print(f"[sample] loaded DiT @ step {blob['step']}, "
          f"loss_ema={blob.get('loss_ema'):.5f}")
    print(f"[sample] diffusion_config: {blob.get('diffusion_config')}")
    return model, blob, pred_target


def decode_to_mesh(weights_flat: torch.Tensor, out_path: Path,
                   device: str, mc_resolution: int):
    template = make_shape_siren(device)
    sd = unflatten_to_state_dict(weights_flat.to(device), template.state_dict())
    template.load_state_dict(sd)
    template.eval()

    sdf_grid = query_grid_sdf(template, mc_resolution, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")

    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print("  marching cubes failed")
        return None

    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"  saved -> {out_path}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        print("  trimesh not available, can't save")
    return verts.shape[0]


def sample_new_shapes(model, mean, std, n_samples, device,
                      schedule, num_inference_steps, prediction_target):
    cfg = CFG
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[sample] generating {n_samples} shapes "
          f"(DDIM {num_inference_steps} steps over T={schedule.T}, target={prediction_target})")
    t0 = time.time()
    z_tokens = schedule.ddim_sample(
        model,
        shape=(n_samples, N_TOKENS, TOKEN_DIM),
        num_inference_steps=num_inference_steps,
        device=device,
        prediction_target=prediction_target,
    )
    print(f"[sample] sampling: {time.time()-t0:.1f}s")

    z_flat = tokens_to_flat(z_tokens)
    mean_d = mean.to(device)
    std_d = std.to(device)
    weights = z_flat * std_d + mean_d

    for i in range(n_samples):
        out_path = SAMPLES_DIR / f"sample_{i:02d}.obj"
        print(f"[sample] decoding sample {i}")
        decode_to_mesh(weights[i], out_path, device, cfg.sample.mc_resolution)


def reconstruct_training(model, mean, std, device, schedule,
                         num_inference_steps, prediction_target):
    cfg = CFG
    out_dir = SAMPLES_DIR / "training_reconstructed"
    out_dir.mkdir(parents=True, exist_ok=True)

    obj_ids = list_available_obj_ids()[:5]
    ds = ShapeDataset(obj_ids, mean, std)
    mean_d = mean.to(device)
    std_d = std.to(device)

    for ds_idx, o in enumerate(obj_ids):
        print(f"\n[recon-train] obj_{o:04d}")
        x_gt = ds[ds_idx]["x"].unsqueeze(0).to(device)
        z = schedule.ddim_sample(
            model, shape=x_gt.shape,
            num_inference_steps=num_inference_steps, device=device,
            prediction_target=prediction_target,
        )
        diff = (z - x_gt).abs().mean().item()
        print(f"  z-space diff vs ground truth: {diff:.4f}")

        z_flat = tokens_to_flat(z[0])
        weights = z_flat * std_d + mean_d
        out_path = out_dir / f"obj_{o:04d}_resampled.obj"
        decode_to_mesh(weights, out_path, device, cfg.sample.mc_resolution)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruct_training", action="store_true")
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    args = parser.parse_args()

    cfg = CFG
    device = cfg.device

    mean, std = load_norm_stats()
    model, blob, pred_target = load_model(device)
    schedule = DiffusionSchedule(cfg.diffusion.num_train_timesteps, device)
    n_steps = (args.num_inference_steps if args.num_inference_steps is not None
               else cfg.diffusion.num_inference_steps)

    if args.reconstruct_training:
        reconstruct_training(model, mean, std, device, schedule, n_steps, pred_target)
    else:
        n = args.n_samples if args.n_samples is not None else cfg.sample.n_samples
        sample_new_shapes(model, mean, std, n, device, schedule, n_steps, pred_target)


if __name__ == "__main__":
    main()
