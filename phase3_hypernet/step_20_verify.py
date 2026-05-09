"""
Phase 3 step 20: verify hypernet reconstructions.

For specified obj_ids:
  - Look up that shape's learned latent z
  - Run hypernet H(z) -> deltas
  - Build SIREN with weights = anchor + delta
  - Query 192^3 grid, marching cubes, save mesh

Compare to phase1_pershape_results/reconstructions/obj_NNNN_recon.obj
to see how well the hypernet reproduces each shape.

Run:
    cd /workspace/hypernet
    python -m phase3_hypernet.step_20_verify --obj 0 --obj 50 --obj 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .configs import CFG, ANCHOR_PATH, HYPERNET_CKPT_PATH, PHASE3_DIR
from .hypernet import Hypernet, LatentBank

sys.path.insert(0, "/workspace/hypernet")
from phase1_pershape.siren_sdf import make_shape_siren  # noqa: E402
from phase1_pershape.step_30_verify_reconstruction import (  # noqa: E402
    query_grid_sdf, marching_cubes_sdf,
)


def load_hypernet(device: str):
    blob = torch.load(HYPERNET_CKPT_PATH, map_location=device, weights_only=False)
    cfg = blob["config"]
    param_shapes = {k: torch.Size(v) for k, v in blob["param_shapes"].items()}
    hyp = Hypernet(
        latent_dim=cfg["latent_dim"],
        param_shapes=param_shapes,
        trunk_hidden=cfg["trunk_hidden"],
        trunk_layers=cfg["trunk_layers"],
        head_hidden=cfg["head_hidden"],
        head_layers=cfg["head_layers"],
        head_final_init_scale=cfg["head_final_init_scale"],
    ).to(device)
    hyp.load_state_dict(blob["hypernet_state"])
    hyp.eval()

    n_shapes = len(blob["obj_ids"])
    latents = LatentBank(n_shapes, cfg["latent_dim"]).to(device)
    latents.load_state_dict(blob["latents"])

    print(f"[verify] loaded hypernet @ step {blob['step']}, ema={blob['loss_ema']:.4e}")
    return hyp, latents, blob["obj_ids"]


def reconstruct_one(obj_id: int, hyp, latents, obj_ids, anchor_state, device):
    if obj_id not in obj_ids:
        print(f"[verify] obj_{obj_id:04d} not in training set; skipping")
        return
    idx = obj_ids.index(obj_id)
    print(f"\n[verify] obj_{obj_id:04d} (latent idx {idx})")

    with torch.no_grad():
        z = latents(torch.tensor([idx], device=device))   # (1, latent_dim)
        deltas = hyp(z)                                   # dict of (1, *shape)

    # build a SIREN, set weights = anchor + delta
    template = make_shape_siren(device)
    sd = {}
    for k, v in anchor_state.items():
        delta = deltas[k][0]
        sd[k] = v + delta
        # report delta magnitude
        print(f"  {k}: ||delta||={delta.norm().item():.4e}, "
              f"||anchor||={v.norm().item():.4e}")
    template.load_state_dict(sd)
    template.eval()

    # query + marching cubes
    sdf_grid = query_grid_sdf(template, 192, device)
    print(f"  sdf range [{sdf_grid.min().item():.3f}, {sdf_grid.max().item():.3f}]")
    verts, faces = marching_cubes_sdf(sdf_grid, level=0.0)
    if verts is None:
        print("  marching cubes failed")
        return

    out_dir = PHASE3_DIR / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"obj_{obj_id:04d}_hyper.obj"
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(out_path))
        print(f"  saved -> {out_path}  verts={len(verts):,} faces={len(faces):,}")
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", type=int, action="append", required=True)
    args = parser.parse_args()

    device = CFG.device
    anchor_blob = torch.load(ANCHOR_PATH, map_location=device, weights_only=False)
    anchor_state = {k: v.to(device) for k, v in anchor_blob["state_dict"].items()}
    print(f"[verify] loaded anchor")

    hyp, latents, obj_ids = load_hypernet(device)

    for o in args.obj:
        reconstruct_one(o, hyp, latents, obj_ids, anchor_state, device)


if __name__ == "__main__":
    main()
