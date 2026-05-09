"""
Phase 5 step 35: image-conditioned generation using MULTIVIEW encoder.

Same as step_30 but uses encoder_multiview.pt by default.
Key test: feed in alt-azimuth images (e.g., obj_0119_az180.png) and check if
predicted z still maps to obj_0119 with high cos_sim. If so, view-invariance
worked.

Run:
    cd /workspace/hypernet

    # Test on a training canonical image (sanity check, should still work)
    python -m phase5_image_cond.step_35_infer_multiview --image /workspace/hypernet/phase5_results/renders/obj_0119.png

    # Test on a novel azimuth (this is the real test)
    python -m phase5_image_cond.step_35_infer_multiview --image /workspace/hypernet/phase5_results/altview/obj_0119_az180.png

    # Test on a multiview render (should match perfectly since seen in training)
    python -m phase5_image_cond.step_35_infer_multiview --image /workspace/hypernet/phase5_results/multiview/obj_0119_view_32.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path("/workspace/hypernet")
sys.path.insert(0, str(PROJECT_ROOT))

from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)
from phase3_hypernet.hypernet import Hypernet  # noqa: E402
from phase3_hypernet.configs import ANCHOR_PATH, HYPERNET_CKPT_PATH  # noqa: E402

from phase5_image_cond.step_20_train_encoder import (  # noqa: E402
    ImageEncoder, load_image_as_tensor,
)

PHASE5_DIR = PROJECT_ROOT / "phase5_results"
ENCODER_MV_CKPT_PATH = PHASE5_DIR / "encoder_multiview.pt"
INFER_DIR = PHASE5_DIR / "inferred_multiview"


def load_encoder(device: str):
    blob = torch.load(ENCODER_MV_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    enc = ImageEncoder(latent_dim=cfg["latent_dim"]).to(device)
    enc.load_state_dict(blob["state_dict"])
    enc.eval()
    print(f"[infer-mv] encoder @ step {blob['step']}, ema={blob['loss_ema']:.4f}")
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
    print(f"[infer-mv] hypernet @ step {blob['step']}, ema={blob['loss_ema']:.4e}")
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
    parser.add_argument("--image", type=str, required=True,
                        help="Image path")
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

    img_path = Path(args.image)
    print(f"[infer-mv] image: {img_path}")
    img = load_image_as_tensor(img_path).unsqueeze(0).to(device)

    with torch.no_grad():
        z_pred = enc(img)[0]
    print(f"[infer-mv] predicted z: ||z||={z_pred.norm().item():.3f}")

    cos_sims = (train_z @ z_pred) / (train_z.norm(dim=-1) * z_pred.norm() + 1e-8)
    top3 = cos_sims.argsort(descending=True)[:3]
    print(f"[infer-mv] nearest training latents:")
    for k, idx in enumerate(top3):
        ii = idx.item()
        print(f"  #{k+1}: obj_{train_obj_ids[ii]:04d}  cos={cos_sims[ii].item():.3f}  "
              f"L2={(train_z[ii] - z_pred).norm().item():.3f}")

    out_name = f"{img_path.stem}_pred.obj"
    out_path = INFER_DIR / out_name
    decode_z_to_mesh(z_pred, hyp, anchor_state, device, out_path, args.mc_resolution)


if __name__ == "__main__":
    main()
