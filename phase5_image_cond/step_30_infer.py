"""
Phase 5 step 30: image-conditioned generation.

Take an image, encode -> z -> hypernet -> SIREN -> mesh.

Run:
    cd /workspace/hypernet

    # Test on a random training image (recall)
    python -m phase5_image_cond.step_30_infer

    # Specific training image
    python -m phase5_image_cond.step_30_infer --image /workspace/hypernet/phase5_results/renders/obj_0050.png

    # Out-of-distribution image
    python -m phase5_image_cond.step_30_infer --image /path/to/test.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.hypernet import Hypernet  # noqa: E402
from phase3_hypernet.configs import ANCHOR_PATH, HYPERNET_CKPT_PATH  # noqa: E402

from phase5_image_cond.step_20_train_encoder import (  # noqa: E402
    ImageEncoder, load_image_as_tensor, ENCODER_CKPT_PATH, RENDERS_DIR,
)

PHASE5_DIR = PROJECT_ROOT / "phase5_results"
INFER_DIR = PHASE5_DIR / "inferred"


def load_encoder(device: str):
    blob = torch.load(ENCODER_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    enc = ImageEncoder(latent_dim=cfg["latent_dim"]).to(device)
    enc.load_state_dict(blob["state_dict"])
    enc.eval()
    print(f"[infer] encoder @ step {blob['step']}, ema={blob['loss_ema']:.4f}")
    return enc, blob


def load_hypernet(device: str):
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    param_shapes = {k: torch.Size(v) for k, v in blob["param_shapes"].items()}
    hyp = Hypernet(
        latent_dim=cfg["latent_dim"], param_shapes=param_shapes,
        trunk_hidden=cfg["trunk_hidden"], trunk_layers=cfg["trunk_layers"],
        head_hidden=cfg["head_hidden"], head_layers=cfg["head_layers"],
        head_final_init_scale=cfg["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob["hypernet_state"])
    hyp.eval()
    print(f"[infer] hypernet @ step {blob['step']}, ema={blob['loss_ema']:.4e}")
    return hyp, blob


def decode_z_to_mesh(z: torch.Tensor, hyp, anchor_state: dict, device: str,
                     out_path: Path, mc_resolution: int = 192):
    template = make_shape_siren(device)
    with torch.no_grad():
        deltas = hyp(z.unsqueeze(0))
    sd = {k: v + deltas[k][0] for k, v in anchor_state.items()}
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
        print(f"  saved -> {out_path.name}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        print("  trimesh not available")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                        help="Image path (default: pick random training image)")
    parser.add_argument("--mc_resolution", type=int, default=192)
    args = parser.parse_args()

    device = "cuda"
    INFER_DIR.mkdir(parents=True, exist_ok=True)

    enc, enc_blob = load_encoder(device)
    hyp, hyp_blob = load_hypernet(device)
    train_z = hyp_blob["latents"]["z"].to(device)
    train_obj_ids = hyp_blob["obj_ids"]

    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}

    # decide which image to use
    if args.image is None:
        valid = enc_blob["valid_obj_ids"]
        obj_id = valid[np.random.randint(len(valid))]
        img_path = RENDERS_DIR / f"obj_{obj_id:04d}.png"
        print(f"[infer] random training image: obj_{obj_id:04d}")
    else:
        img_path = Path(args.image)
        obj_id = None
        print(f"[infer] custom image: {img_path}")

    img = load_image_as_tensor(img_path).unsqueeze(0).to(device)

    # encode
    with torch.no_grad():
        z_pred = enc(img)[0]
    print(f"[infer] predicted z: ||z||={z_pred.norm().item():.3f}")

    # nearest training latent (sanity check)
    cos_sims = (train_z @ z_pred) / (train_z.norm(dim=-1) * z_pred.norm() + 1e-8)
    top3 = cos_sims.argsort(descending=True)[:3]
    print(f"[infer] nearest training latents:")
    for k, idx in enumerate(top3):
        ii = idx.item()
        print(f"  #{k+1}: obj_{train_obj_ids[ii]:04d}  cos={cos_sims[ii].item():.3f}  "
              f"L2={(train_z[ii] - z_pred).norm().item():.3f}")

    # decode
    out_name = (f"obj_{obj_id:04d}_pred.obj" if obj_id is not None
                else f"{img_path.stem}_pred.obj")
    out_path = INFER_DIR / out_name
    decode_z_to_mesh(z_pred, hyp, anchor_state, device, out_path, args.mc_resolution)


if __name__ == "__main__":
    main()
