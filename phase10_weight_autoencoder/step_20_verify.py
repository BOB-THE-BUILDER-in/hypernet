"""Verify the AE reconstructs shapes coherently by saving meshes.

For each test obj_id:
  1. Load original weights w_true
  2. Encode -> latent z
  3. Decode -> w_rec
  4. Load w_rec into ReLU+PE architecture, marching cubes -> mesh
  5. Save mesh

If the meshes look like the originals, the AE is fine and we can train
the DiT on its latent space.

Run:
    cd /workspace/hypernet
    python -m phase10_weight_autoencoder.step_20_verify --obj 0 50 100 119 500
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .configs import CFG, DECODERS_DIR, AE_CKPT_PATH, PHASE10_DIR
from .ae import build_ae

from phase1_relu_pershape.relu_sdf import (
    make_relu_sdf, unflatten_to_state_dict,
)
from phase1_relu_pershape.step_30_verify_reconstruction import (
    query_grid_sdf, marching_cubes_sdf, write_obj,
)


def load_ae(device):
    blob = torch.load(AE_CKPT_PATH, map_location=device, weights_only=False)
    cfg_dict = blob["config"]
    class _C: pass
    cfg = _C(); cfg.ae = _C()
    for k, v in cfg_dict.items():
        setattr(cfg.ae, k, v)
    model = build_ae(cfg).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, nargs="+", default=[0, 50, 100, 119, 500])
    parser.add_argument("--mc_res", type=int, default=192)
    args = parser.parse_args()

    device = CFG.device
    out_dir = PHASE10_DIR / "ae_recon"
    out_dir.mkdir(parents=True, exist_ok=True)

    ae, blob = load_ae(device)
    print(f"[verify] AE loaded, latent_dim={ae.latent_dim}")

    for obj_id in args.obj:
        path = DECODERS_DIR / f"obj_{obj_id:04d}_relu.pt"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        b = torch.load(path, map_location=device, weights_only=False)
        w_true = b["weights"].float().to(device)

        with torch.no_grad():
            w_rec, z = ae(w_true.unsqueeze(0))
            w_rec = w_rec[0]
            z = z[0]

        # raw error
        rec_mse = float(((w_rec - w_true) ** 2).mean())
        cos = float(((w_rec / w_rec.norm()) * (w_true / w_true.norm())).sum())
        print(f"\nobj_{obj_id:04d}:  rec_mse={rec_mse:.6e}  "
              f"cos(rec,true)={cos:.5f}  ||z||={z.norm():.3f}")

        # save TRUE mesh and RECONSTRUCTED mesh
        for tag, w in [("true", w_true), ("rec", w_rec)]:
            template = make_relu_sdf(device)
            sd = unflatten_to_state_dict(w, template.state_dict())
            template.load_state_dict(sd)
            template.eval()

            sdf = query_grid_sdf(template, args.mc_res, device)
            verts, faces = marching_cubes_sdf(sdf, level=0.0)
            if len(verts) == 0:
                print(f"  [{tag}] mc failed, sdf range "
                      f"[{sdf.min():.3f}, {sdf.max():.3f}]")
                continue
            out_path = out_dir / f"obj_{obj_id:04d}_{tag}.obj"
            write_obj(out_path, verts, faces)
            print(f"  [{tag}] verts={len(verts):,}  -> {out_path}")


if __name__ == "__main__":
    main()
