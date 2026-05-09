"""Phase 11 trainer: joint optimization of shared decoder + per-shape latents.

Updates from v2 (which OOM'd in final eval after 6.3h of training):
  - SAVE CHECKPOINTS BEFORE FINAL EVAL (so we never lose progress to eval crash)
  - Final eval also chunks over POINTS (not just shapes)
  - Periodic checkpoint save every 200 epochs as additional safety
  - n_epochs default reduced via configs (set to 1500)

Run:
    cd /workspace/hypernet
    python -m phase11_deepsdf.step_10_train
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .configs import (
    CFG, PHASE11_DIR, DECODER_CKPT_PATH, LATENTS_PATH, SDF_SAMPLES_DIR,
    LATENT_DIM,
)
from .deepsdf_decoder import make_decoder, ShapeLatents


EVAL_SHAPE_CHUNK = 256
EVAL_POINTS = 4096
PERIODIC_SAVE_EPOCHS = 200      # save every N epochs as a safety net


def find_sdf_samples_dir():
    candidates = [
        SDF_SAMPLES_DIR,
        SDF_SAMPLES_DIR.parent.parent / "dataset" / "sdf_samples",
    ]
    for c in candidates:
        if c.exists() and any(c.glob("obj_*.npz")):
            return c
    raise SystemExit(f"no SDF samples found in any of: {candidates}")


def list_obj_ids(samples_dir, n_pilot: int):
    files = sorted(samples_dir.glob("obj_*.npz"))
    ids = [int(f.stem.split("_")[1]) for f in files]
    if n_pilot > 0:
        ids = ids[:n_pilot]
    return ids


def load_sdf(samples_dir, obj_id: int):
    d = np.load(samples_dir / f"obj_{obj_id:04d}.npz")
    return (
        torch.from_numpy(d["points"]).float(),
        torch.from_numpy(d["sdf"]).float(),
    )


def lr_schedule(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def chunked_eval(decoder, latents_codes, pts_all, sdf_all, sdf_clamp,
                 chunk_shapes=EVAL_SHAPE_CHUNK, eval_points=EVAL_POINTS,
                 point_chunk=8192):
    """Returns (full_loss_mean, per_shape_loss_tensor).

    Chunks over both shapes (avoid huge intermediate) and over points (avoid
    PE-expansion blowing up at large eval_points).
    """
    n_shapes = pts_all.shape[0]
    n_points_avail = pts_all.shape[1]
    n_points = min(eval_points, n_points_avail)

    eval_pts = pts_all[:, :n_points]
    eval_sdf = sdf_all[:, :n_points].clamp(-sdf_clamp, sdf_clamp)

    per_shape_acc = torch.zeros(n_shapes, device=pts_all.device)
    per_shape_count = 0

    for s0 in range(0, n_shapes, chunk_shapes):
        s1 = min(s0 + chunk_shapes, n_shapes)
        z_chunk = latents_codes[s0:s1]
        # chunk over points within each shape-chunk
        sums = torch.zeros(s1 - s0, device=pts_all.device)
        for p0 in range(0, n_points, point_chunk):
            p1 = min(p0 + point_chunk, n_points)
            pp = eval_pts[s0:s1, p0:p1]
            gg = eval_sdf[s0:s1, p0:p1]
            pred = decoder(z_chunk, pp).clamp(-sdf_clamp, sdf_clamp)
            sums += (pred - gg).abs().sum(dim=-1)
        per_shape_acc[s0:s1] = sums / n_points

    return float(per_shape_acc.mean()), per_shape_acc


def save_checkpoint(decoder, latents, obj_ids, per_shape_loss=None):
    torch.save({
        "state_dict": decoder.state_dict(),
        "obj_ids": obj_ids,
        "config": {
            "latent_dim": LATENT_DIM,
            "decoder_hidden": 512,
            "decoder_n_hidden_layers": 8,
            "num_frequencies": 6,
        },
    }, DECODER_CKPT_PATH)
    payload = {
        "codes": latents.codes.detach().cpu(),
        "obj_ids": obj_ids,
        "latent_dim": LATENT_DIM,
    }
    if per_shape_loss is not None:
        payload["per_shape_loss"] = [float(x) for x in per_shape_loss]
    torch.save(payload, LATENTS_PATH)


def main():
    cfg = CFG
    device = cfg.device
    PHASE11_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.train.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    samples_dir = find_sdf_samples_dir()
    obj_ids = list_obj_ids(samples_dir, cfg.train.n_pilot_shapes)
    n_shapes = len(obj_ids)
    print(f"[train] using SDF samples from: {samples_dir}")
    print(f"[train] training on {n_shapes} shapes")

    print(f"[train] loading SDF samples...")
    pts_list, sdf_list = [], []
    for o in obj_ids:
        p, s = load_sdf(samples_dir, o)
        pts_list.append(p)
        sdf_list.append(s)
    n_min = min(p.shape[0] for p in pts_list)
    pts_all = torch.stack([p[:n_min] for p in pts_list], dim=0).to(device)
    sdf_all = torch.stack([s[:n_min] for s in sdf_list], dim=0).to(device)
    print(f"[train] data: {tuple(pts_all.shape)}, "
          f"sdf range [{sdf_all.min():.3f}, {sdf_all.max():.3f}]")

    decoder = make_decoder(device)
    latents = ShapeLatents(
        n_shapes, latent_dim=LATENT_DIM,
        init_std=cfg.train.latent_init_std,
    ).to(device)

    n_dec = sum(p.numel() for p in decoder.parameters())
    n_lat = sum(p.numel() for p in latents.parameters())
    print(f"[train] decoder params: {n_dec:,}  latent params: {n_lat:,}")

    opt = torch.optim.Adam([
        {"params": decoder.parameters(), "lr": cfg.train.lr_decoder},
        {"params": latents.parameters(), "lr": cfg.train.lr_latent},
    ], weight_decay=cfg.train.weight_decay)
    base_lrs = [cfg.train.lr_decoder, cfg.train.lr_latent]

    n_total_pts = pts_all.shape[1]
    bs = cfg.train.batch_size_pts
    S_step = min(cfg.train.n_shapes_per_step, n_shapes)
    sdf_clamp = cfg.train.sdf_clamp

    steps_per_epoch = max(1, n_shapes // S_step)
    total_steps = cfg.train.n_epochs * steps_per_epoch
    print(f"[train] {cfg.train.n_epochs} epochs x {steps_per_epoch} steps/epoch "
          f"= {total_steps} total steps  (S_step={S_step})")

    bf16 = (device == "cuda")
    scaler_dtype = torch.bfloat16 if bf16 else torch.float32

    t0 = time.time()
    step = 0
    last_save_epoch = -1

    for epoch in range(cfg.train.n_epochs):
        shape_perm = torch.randperm(n_shapes, device=device)

        for batch_i in range(steps_per_epoch):
            shape_idx = shape_perm[batch_i*S_step:(batch_i+1)*S_step]
            if shape_idx.numel() < S_step:
                continue

            pt_idx = torch.randint(0, n_total_pts, (S_step, bs), device=device)
            x = torch.gather(
                pts_all[shape_idx], 1,
                pt_idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            gt = torch.gather(sdf_all[shape_idx], 1, pt_idx)
            gt = gt.clamp(-sdf_clamp, sdf_clamp)

            lat = latents(shape_idx)

            for i, g in enumerate(opt.param_groups):
                g["lr"] = lr_schedule(step, cfg.train.warmup_steps,
                                       total_steps, base_lrs[i])

            with torch.autocast(device_type="cuda" if bf16 else "cpu",
                                dtype=scaler_dtype, enabled=bf16):
                pred = decoder(lat, x).clamp(-sdf_clamp, sdf_clamp)
                sdf_loss = F.l1_loss(pred, gt)
                lat_l2 = (lat ** 2).sum(dim=-1).mean()
                loss = sdf_loss + cfg.train.latent_l2_weight * lat_l2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

        # ---- periodic safety-net save ----
        if (epoch + 1) % PERIODIC_SAVE_EPOCHS == 0 or epoch == cfg.train.n_epochs - 1:
            save_checkpoint(decoder, latents, obj_ids)
            last_save_epoch = epoch
            # don't print every save line, only on log epochs

        if epoch % cfg.train.log_every_epochs == 0 or epoch == cfg.train.n_epochs - 1:
            with torch.no_grad():
                full_loss, per_shape_loss = chunked_eval(
                    decoder, latents.codes, pts_all, sdf_all, sdf_clamp,
                )
                z = latents.codes
                z_n = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                z_pair_acc = 0.0
                z_pair_count = 0
                pair_chunk = 256
                for i0 in range(0, n_shapes, pair_chunk):
                    i1 = min(i0+pair_chunk, n_shapes)
                    block = z_n[i0:i1] @ z_n.T
                    block_mask = torch.ones_like(block, dtype=torch.bool)
                    rows = torch.arange(i0, i1, device=device)
                    block_mask[torch.arange(i1-i0, device=device), rows] = False
                    z_pair_acc += float(block[block_mask].sum())
                    z_pair_count += int(block_mask.sum())
                z_pair_cos = z_pair_acc / max(1, z_pair_count)
                z_norm_mean = float(z.norm(dim=-1).mean())

            elapsed = time.time() - t0
            eta = elapsed / max(1, step) * (total_steps - step)
            saved_tag = f" [saved@{last_save_epoch}]" if last_save_epoch >= 0 else ""
            print(f"[train] epoch {epoch:4d}/{cfg.train.n_epochs}  "
                  f"sdf_loss={sdf_loss.item():.5f}  "
                  f"full_eval={full_loss:.5f}  "
                  f"per_shape: min={per_shape_loss.min():.5f} "
                  f"max={per_shape_loss.max():.5f}  "
                  f"||z||={z_norm_mean:.3f}  z_pair_cos={z_pair_cos:.4f}  "
                  f"elapsed={elapsed/60:.1f}m  eta={eta/60:.1f}m{saved_tag}")

    # ---- final save (we already saved within the loop, but resave with
    #      per-shape losses; this is now memory-safe due to chunked eval) ----
    print(f"\n[train] FINAL EVAL:")
    decoder.eval()
    with torch.no_grad():
        full_loss, per_shape_loss = chunked_eval(
            decoder, latents.codes, pts_all, sdf_all, sdf_clamp,
            eval_points=n_total_pts, point_chunk=4096,
        )
    print(f"  per-shape final SDF L1:")
    print(f"    mean: {float(per_shape_loss.mean()):.5f}")
    print(f"    max:  {float(per_shape_loss.max()):.5f}")
    print(f"    min:  {float(per_shape_loss.min()):.5f}")
    order = per_shape_loss.argsort(descending=True)
    print(f"  worst 10 shapes:")
    for k in range(min(10, n_shapes)):
        i = int(order[k])
        print(f"    obj_{obj_ids[i]:04d}: {float(per_shape_loss[i]):.5f}")

    save_checkpoint(decoder, latents, obj_ids,
                    per_shape_loss=per_shape_loss.cpu())
    print(f"\n[train] decoder -> {DECODER_CKPT_PATH}")
    print(f"[train] latents -> {LATENTS_PATH}")
    print(f"[train] total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
