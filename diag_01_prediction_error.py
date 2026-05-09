"""Diagnostic 1: characterize DiT prediction error on TRAINED shapes.

For each of a few training shapes:
  1. Take the ground-truth weight vector w_true
  2. Run the DiT (denoising from noise, conditioned on the shape's image) -> w_pred
  3. Measure:
     - overall standardized MSE  (apples-to-apples with training loss)
     - overall raw weight MSE
     - per-layer breakdown (PE-Linear / hidden Linears / final Linear)
     - cosine similarity to nearest training weight vector — is w_pred close
       to ANY training shape, or floating in between?

Run:
    cd /workspace/hypernet
    python -m phase7_multiview_cond.diag_01_prediction_error
"""
from __future__ import annotations

import torch

from .configs import (
    CFG, DIT_CKPT_PATH, NORM_STATS_PATH, DINO_FEATURES_PATH,
    DECODERS_DIR, DECODER_PARAMS_RAW,
)
from .dataset import tokens_to_flat
from .dit import build_dit
from .diffusion import DiffusionSchedule
from .poses import encode_pose, load_view_poses


HIDDEN = 128
PE_OUT_DIM = 39
N_HIDDEN_LAYERS = 3


def get_layer_offsets():
    layers = []
    o = 0
    def add(name, n):
        nonlocal o
        layers.append((name, o, o + n))
        o += n
    add("L0_weight",   HIDDEN * PE_OUT_DIM)
    add("L0_bias",     HIDDEN)
    for i in range(1, N_HIDDEN_LAYERS + 1):
        add(f"L{i}_weight", HIDDEN * HIDDEN)
        add(f"L{i}_bias",   HIDDEN)
    add("Lfinal_weight", 1 * HIDDEN)
    add("Lfinal_bias",   1)
    assert o == DECODER_PARAMS_RAW
    return layers


def load_artifacts(device):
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
    norm = torch.load(NORM_STATS_PATH, map_location=device, weights_only=False)
    mean = norm["mean"].to(device)
    std = norm["std"].to(device)
    cache = torch.load(DINO_FEATURES_PATH, map_location=device, weights_only=False)
    feats_all = cache["features"].to(device)
    obj_ids = cache["obj_ids"]
    n_views = cache["n_views"]
    poses_all = load_view_poses().to(device)
    return model, sched, mean, std, feats_all, obj_ids, n_views, poses_all, blob


@torch.no_grad()
def predict_one_shape(model, sched, mean, std, image_feat, pose_az, pose_el,
                      n_tokens, token_in_dim, device, n_inference_steps=50):
    feats = image_feat.unsqueeze(0).unsqueeze(0)
    poses = torch.tensor(
        [[[pose_az, pose_el]]], dtype=torch.float32, device=device
    )
    pose_emb = encode_pose(poses[..., 0], poses[..., 1])
    view_tokens = model.make_view_tokens(feats, pose_emb)
    view_mask = torch.ones(1, 1, dtype=torch.bool, device=device)

    z_norm_tokens = sched.ddim_sample(
        model, shape=(1, n_tokens, token_in_dim),
        n_inference_steps=n_inference_steps,
        view_tokens=view_tokens, view_mask=view_mask,
        view_tokens_uncond=None, view_mask_uncond=None,
        guidance_scale=1.0, device=device,
    )
    z_norm = tokens_to_flat(z_norm_tokens)
    weights_raw = z_norm[0] * std + mean
    return z_norm[0], weights_raw


def main():
    device = CFG.device

    model, sched, mean, std, feats_all, obj_ids, n_views, poses_all, blob = \
        load_artifacts(device)
    n_tokens = blob["config"]["n_tokens"]
    token_in_dim = blob["config"]["token_in_dim"]
    print(f"[diag1] DiT @ step={blob['step']} ema={blob['loss_ema']:.5f}")
    print(f"[diag1] {len(obj_ids)} cached objects, {n_views} views each")

    print(f"[diag1] loading all decoder weights...")
    all_weights = []
    for o in obj_ids:
        b = torch.load(DECODERS_DIR / f"obj_{o:04d}_relu.pt",
                        map_location=device, weights_only=False)
        all_weights.append(b["weights"].float().to(device))
    W_all = torch.stack(all_weights, dim=0)
    W_all_norm = W_all / W_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    layer_offsets = get_layer_offsets()
    test_objs = [119, 0, 50, 100]
    test_obj_set = [o for o in test_objs if o in obj_ids]

    print()
    print(f"{'='*78}")
    print(f"  Per-shape DiT prediction error (single view, view_idx=0)")
    print(f"{'='*78}\n")

    for obj_id in test_obj_set:
        oi = obj_ids.index(obj_id)
        w_true = W_all[oi]
        w_true_norm = (w_true - mean) / std

        image_feat = feats_all[oi, 0]
        pose_az = float(poses_all[0, 0])
        pose_el = float(poses_all[0, 1])

        z_norm_pred, w_pred = predict_one_shape(
            model, sched, mean, std, image_feat, pose_az, pose_el,
            n_tokens, token_in_dim, device,
        )

        err_norm = z_norm_pred - w_true_norm
        err_raw = w_pred - w_true
        mse_norm = float((err_norm ** 2).mean())
        mse_raw = float((err_raw ** 2).mean())

        wp_n = w_pred / w_pred.norm().clamp_min(1e-8)
        cos_to_all = (W_all_norm @ wp_n).cpu()
        top5 = cos_to_all.topk(5)
        true_cos = float(cos_to_all[oi])

        print(f"obj_{obj_id:04d}:")
        print(f"  ||w_true||={w_true.norm():.3f}  ||w_pred||={w_pred.norm():.3f}")
        print(f"  standardized MSE: {mse_norm:.5f}   "
              f"(training EMA was {blob['loss_ema']:.5f})")
        print(f"  raw weight MSE:   {mse_raw:.6e}")
        print(f"  cos(pred, true):  {true_cos:.4f}")
        print(f"  top-5 nearest training latents to PREDICTION:")
        for rank, (sim, idx) in enumerate(zip(top5.values, top5.indices)):
            tag = "  <-- THIS IS THE TRUE SHAPE" if int(idx) == oi else ""
            print(f"    #{rank+1}: obj_{obj_ids[int(idx)]:04d}  cos={float(sim):.4f}{tag}")

        print(f"  per-layer error:")
        for name, s, e in layer_offsets:
            mse_layer = float((err_norm[s:e] ** 2).mean())
            mse_layer_raw = float((err_raw[s:e] ** 2).mean())
            scale = float(w_true[s:e].abs().mean()) + 1e-9
            print(f"    {name:14s}  norm={mse_layer:.4f}  "
                  f"raw={mse_layer_raw:.2e}  rel={mse_layer_raw**0.5/scale:.3f}")
        print()


if __name__ == "__main__":
    main()
