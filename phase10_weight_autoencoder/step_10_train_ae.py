"""Train the weight autoencoder on all available decoder weight vectors.

After training, encode every shape and save a (n_obj, latent_dim) tensor
as latents.pt. That tensor is what phase11 DiT will predict.

Run:
    cd /workspace/hypernet
    python -m phase10_weight_autoencoder.step_10_train_ae
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .configs import CFG, DECODERS_DIR, PHASE10_DIR, AE_CKPT_PATH, LATENTS_PATH
from .ae import build_ae


def lr_schedule(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def main():
    cfg = CFG
    device = cfg.device
    PHASE10_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.train.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- load all weight vectors ----
    files = sorted(DECODERS_DIR.glob("obj_*_relu.pt"))
    print(f"[ae] loading {len(files)} decoder weights...")
    obj_ids = []
    all_w = []
    for f in files:
        b = torch.load(f, map_location=device, weights_only=False)
        all_w.append(b["weights"].float())
        obj_ids.append(int(f.stem.split("_")[1]))
    W = torch.stack(all_w, dim=0).to(device)              # (N, 54785)
    N = W.shape[0]
    print(f"[ae] W: {tuple(W.shape)}, ||w|| mean={W.norm(dim=-1).mean():.3f}")

    # ---- compute mean (will be used as zero-center) ----
    W_mean = W.mean(dim=0)
    print(f"[ae] W_mean stats: min={W_mean.min():.4f} "
          f"max={W_mean.max():.4f}  ||W_mean||={W_mean.norm():.3f}")
    residuals = W - W_mean
    print(f"[ae] residual ||w-mean||: mean={residuals.norm(dim=-1).mean():.3f}  "
          f"max={residuals.norm(dim=-1).max():.3f}")

    # ---- build model ----
    model = build_ae(cfg).to(device)
    model.set_mean(W_mean)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ae] AE params: {n_params:,}  latent_dim={cfg.ae.latent_dim}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                             weight_decay=cfg.train.weight_decay)

    # ---- training loop ----
    bs = cfg.train.batch_size
    steps_per_epoch = max(1, N // bs)
    total_steps = cfg.train.n_epochs * steps_per_epoch
    print(f"[ae] {cfg.train.n_epochs} epochs x {steps_per_epoch} steps/epoch "
          f"= {total_steps} steps")

    t0 = time.time()
    step = 0
    for epoch in range(cfg.train.n_epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i:i+bs]
            if idx.shape[0] < bs:
                continue
            w = W[idx]

            lr_now = lr_schedule(step, cfg.train.warmup, total_steps, cfg.train.lr)
            set_lr(opt, lr_now)

            w_rec, z = model(w)
            loss = F.mse_loss(w_rec, w)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

        if epoch % cfg.train.log_every == 0 or epoch == cfg.train.n_epochs - 1:
            with torch.no_grad():
                w_rec_all, z_all = model(W)
                full_mse = float(F.mse_loss(w_rec_all, W))
                # per-shape reconstruction quality
                per_shape_mse = ((w_rec_all - W) ** 2).mean(dim=-1)        # (N,)
                # cosine of reconstruction to true
                w_norm = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                wr_norm = w_rec_all / w_rec_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cos_rec = (w_norm * wr_norm).sum(dim=-1)                    # (N,)
                # latent diversity
                z_pairwise_cos = (z_all / z_all.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                z_cos_matrix = z_pairwise_cos @ z_pairwise_cos.T
                z_cos_matrix.fill_diagonal_(float("nan"))
                z_pair_mean = float(z_cos_matrix[~torch.isnan(z_cos_matrix)].mean())

            print(f"[ae] epoch {epoch:4d}/{cfg.train.n_epochs}  "
                  f"loss={loss.item():.6f}  "
                  f"full_mse={full_mse:.6f}  "
                  f"cos(rec,true)={cos_rec.mean():.4f}  "
                  f"z_pair_cos={z_pair_mean:.4f}  "
                  f"lr={lr_now:.2e}")

    elapsed = time.time() - t0
    print(f"[ae] training done in {elapsed:.1f}s")

    # ---- final evaluation ----
    print(f"\n[ae] FINAL EVALUATION:")
    model.eval()
    with torch.no_grad():
        w_rec_all, z_all = model(W)
        rec_mse_per_shape = ((w_rec_all - W) ** 2).mean(dim=-1)
        cos_rec = ((W / W.norm(dim=-1, keepdim=True).clamp_min(1e-8)) *
                   (w_rec_all / w_rec_all.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                  ).sum(dim=-1)
        # latent stats
        z_norms = z_all.norm(dim=-1)
        z_pairwise = z_all / z_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z_cos_mat = z_pairwise @ z_pairwise.T
        z_cos_mat.fill_diagonal_(float("nan"))
        z_pair_finite = z_cos_mat[~torch.isnan(z_cos_mat)]

    print(f"  reconstruction MSE (raw weight space):")
    print(f"    mean: {rec_mse_per_shape.mean():.6e}")
    print(f"    max:  {rec_mse_per_shape.max():.6e}")
    print(f"    min:  {rec_mse_per_shape.min():.6e}")
    print(f"  cos(rec, true):  mean={cos_rec.mean():.5f}  "
          f"min={cos_rec.min():.5f}")
    print(f"  latent norms:  mean={z_norms.mean():.3f}  std={z_norms.std():.3f}")
    print(f"  latent pairwise cos:  mean={z_pair_finite.mean():.4f}")
    print(f"    (was {0.96:.4f} in raw weight space — lower = better)")

    # ---- save AE + latents ----
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "weight_dim": cfg.ae.weight_dim,
            "latent_dim": cfg.ae.latent_dim,
            "hidden": cfg.ae.hidden,
            "n_hidden": cfg.ae.n_hidden,
        },
        "obj_ids": obj_ids,
    }, AE_CKPT_PATH)
    print(f"[ae] saved AE -> {AE_CKPT_PATH}")

    torch.save({
        "latents": z_all.cpu(),                        # (N, latent_dim)
        "obj_ids": obj_ids,
        "latent_dim": cfg.ae.latent_dim,
    }, LATENTS_PATH)
    print(f"[ae] saved latents -> {LATENTS_PATH}  shape={tuple(z_all.shape)}")


if __name__ == "__main__":
    main()
