"""Diagnostic 1 for phase 8: same analysis, no standardization.

If standardization was the cause of mode collapse, the predicted weight
vectors should now be top-1 close to their TRUE shape (not always close to
the same 4 attractor shapes).

Run after probe checkpoint is saved:
    python -m phase8_no_standardization.diag_01_prediction_error --probe
"""
from __future__ import annotations

import argparse

import torch

from .configs import (
    CFG, DIT_CKPT_PATH, PROBE_CKPT_PATH, DINO_FEATURES_PATH,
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


def load_artifacts(device, path):
    blob = torch.load(path, map_location=device, weights_only=False)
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
    cache = torch.load(DINO_FEATURES_PATH, map_location=device, weights_only=False)
    feats_all = cache["features"].to(device)
    obj_ids = cache["obj_ids"]
    n_views = cache["n_views"]
    poses_all = load_view_poses().to(device)
    return model, sched, feats_all, obj_ids, n_views, poses_all, blob


@torch.no_grad()
def predict_one_shape(model, sched, image_feat, pose_az, pose_el,
                      n_tokens, token_in_dim, device, n_inference_steps=50):
    feats = image_feat.unsqueeze(0).unsqueeze(0)
    poses = torch.tensor(
        [[[pose_az, pose_el]]], dtype=torch.float32, device=device
    )
    pose_emb = encode_pose(poses[..., 0], poses[..., 1])
    view_tokens = model.make_view_tokens(feats, pose_emb)
    view_mask = torch.ones(1, 1, dtype=torch.bool, device=device)
    z_tokens = sched.ddim_sample(
        model, shape=(1, n_tokens, token_in_dim),
        n_inference_steps=n_inference_steps,
        view_tokens=view_tokens, view_mask=view_mask,
        view_tokens_uncond=None, view_mask_uncond=None,
        guidance_scale=1.0, device=device,
    )
    weights_raw = tokens_to_flat(z_tokens)[0]   # NO denormalize — already raw
    return weights_raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true",
                        help="use probe checkpoint instead of final dit.pt")
    args = parser.parse_args()

    device = CFG.device
    ckpt_path = PROBE_CKPT_PATH if args.probe else DIT_CKPT_PATH
    if not ckpt_path.exists():
        raise SystemExit(f"missing checkpoint: {ckpt_path}")

    model, sched, feats_all, obj_ids, n_views, poses_all, blob = \
        load_artifacts(device, ckpt_path)
    n_tokens = blob["config"]["n_tokens"]
    token_in_dim = blob["config"]["token_in_dim"]
    print(f"[diag1] DiT @ step={blob['step']} ema={blob['loss_ema']:.6f}  "
          f"path={ckpt_path.name}")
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
    print(f"  Per-shape DiT prediction error (PHASE 8 — RAW WEIGHTS)")
    print(f"{'='*78}\n")

    n_correct_top1 = 0
    for obj_id in test_obj_set:
        oi = obj_ids.index(obj_id)
        w_true = W_all[oi]
        image_feat = feats_all[oi, 0]
        pose_az = float(poses_all[0, 0])
        pose_el = float(poses_all[0, 1])

        w_pred = predict_one_shape(
            model, sched, image_feat, pose_az, pose_el,
            n_tokens, token_in_dim, device,
        )
        err_raw = w_pred - w_true
        mse_raw = float((err_raw ** 2).mean())

        wp_n = w_pred / w_pred.norm().clamp_min(1e-8)
        cos_to_all = (W_all_norm @ wp_n).cpu()
        top5 = cos_to_all.topk(5)
        true_cos = float(cos_to_all[oi])
        is_top1_true = int(top5.indices[0]) == oi
        if is_top1_true:
            n_correct_top1 += 1

        print(f"obj_{obj_id:04d}:  ||w_true||={w_true.norm():.3f}  "
              f"||w_pred||={w_pred.norm():.3f}")
        print(f"  raw weight MSE:  {mse_raw:.6e}")
        print(f"  cos(pred, true): {true_cos:.4f}")
        print(f"  top-5 nearest training latents to PREDICTION:")
        for rank, (sim, idx) in enumerate(zip(top5.values, top5.indices)):
            tag = "  <-- TRUE" if int(idx) == oi else ""
            print(f"    #{rank+1}: obj_{obj_ids[int(idx)]:04d}  "
                  f"cos={float(sim):.4f}{tag}")

        print(f"  per-layer error (raw MSE & relative):")
        for name, s, e in layer_offsets:
            mse_layer = float((err_raw[s:e] ** 2).mean())
            scale = float(w_true[s:e].abs().mean()) + 1e-9
            print(f"    {name:14s}  raw={mse_layer:.2e}  "
                  f"rel={mse_layer**0.5/scale:.3f}")
        print()

    print(f"[diag1] top-1-correct count: {n_correct_top1}/{len(test_obj_set)}")
    if n_correct_top1 == len(test_obj_set):
        print("[diag1] ALL test shapes top-1 themselves — mode collapse RESOLVED.")
    elif n_correct_top1 == 0:
        print("[diag1] NONE top-1 themselves — mode collapse persists.")
    else:
        print(f"[diag1] partial — some shapes are recovered, conditioning is "
              f"working but imperfectly.")


if __name__ == "__main__":
    main()
