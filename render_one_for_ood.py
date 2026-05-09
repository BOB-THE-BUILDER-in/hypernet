"""Render a single shape from one camera angle for OOD testing."""
import os, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, "/workspace/hypernet")

import argparse
import torch
from PIL import Image

from phase1_relu_pershape.relu_sdf import make_relu_sdf, unflatten_to_state_dict
from phase1_relu_pershape.step_30_verify_reconstruction import (
    query_grid_sdf, marching_cubes_sdf,
)
from phase1_relu_pershape.configs import DECODERS_DIR
import phase5_image_cond.step_10_render_canonical as r_mod


parser = argparse.ArgumentParser()
parser.add_argument("--obj", type=int, required=True)
parser.add_argument("--az", type=float, default=45.0)
parser.add_argument("--el", type=float, default=25.0)
parser.add_argument("--out", type=str, default="/workspace/hypernet/phase6_results/ood_input.png")
parser.add_argument("--mc_res", type=int, default=128)
args = parser.parse_args()

device = "cuda"

# load the OOD shape's ReLU+PE decoder, marching-cubes it
shape_path = DECODERS_DIR / f"obj_{args.obj:04d}_relu.pt"
blob = torch.load(shape_path, map_location=device, weights_only=False)
template = make_relu_sdf(device)
sd = unflatten_to_state_dict(blob["weights"].to(device), template.state_dict())
template.load_state_dict(sd)
template.eval()

with torch.no_grad():
    sdf = query_grid_sdf(template, args.mc_res, device)
verts, faces = marching_cubes_sdf(sdf, level=0.0)
print(f"[render_one] obj_{args.obj:04d}: {len(verts):,} verts")

# render via the same rim-light setup the training images used
orig_make_pose = r_mod.make_camera_pose
def _patched(distance=2.5, elevation_deg=args.el, azimuth_deg=args.az,
             _a=args.az, _e=args.el):
    return orig_make_pose(distance, _e, _a)
r_mod.make_camera_pose = _patched

img = r_mod.render_mesh(verts, faces)
Image.fromarray(img).save(args.out)
r_mod.make_camera_pose = orig_make_pose
print(f"[render_one] saved -> {args.out}")
