# Hypernet: Image-to-3D Research Archive

A complete record of a multi-month image-to-3D research project. Twelve experimental phases trace the path from per-shape neural-network weight prediction (which fails informatively at small data scale) to a working DeepSDF + image-conditioned latent diffusion pipeline.

> **Try the working pipeline live:** [**HuggingFace Space**](https://huggingface.co/spaces/bobthebuilderinternational/image-to-3d-deepsdf) — upload 1-8 images of an object, get a 3D mesh back. No install needed.
>
> **Full technical write-up:** see [`docs/thesis.docx`](./docs/thesis.docx) — 30-page report with figures, tables, and quantitative diagnostics.
>
> **Dataset:** [bobthebuilderinternational/hypernet-image-to-3d-data](https://huggingface.co/datasets/bobthebuilderinternational/hypernet-image-to-3d-data) on HuggingFace (4,127 files, 26 GB — meshes, SDF samples, multi-view tarballs, DINOv2 features, all checkpoints).

---

## Headline result

At 976 training shapes (LVIS-Objaverse subset), the **phase 11 + phase 12** pipeline produces clean recall on training shapes and **category-appropriate out-of-distribution generation** for never-seen inputs:

<table>
<tr>
<td align="center"><b>Input: humanoid figure</b></td>
<td align="center"><b>Predicted output (K=8 views)</b></td>
</tr>
<tr>
<td><img src="docs/figures/fig_phase12_976_human_input.png" width="350"/></td>
<td><img src="docs/figures/fig_phase12_976_human_predicted.png" width="350"/></td>
</tr>
<tr>
<td align="center"><b>Input: head bust</b></td>
<td align="center"><b>Predicted output (K=8 views)</b></td>
</tr>
<tr>
<td><img src="docs/figures/fig_phase12_976_head_input.png" width="350"/></td>
<td><img src="docs/figures/fig_phase12_976_head_predicted.png" width="350"/></td>
</tr>
<tr>
<td align="center"><b>Input: tunnel (long thin object)</b></td>
<td align="center"><b>Predicted output (K=8 views)</b></td>
</tr>
<tr>
<td><img src="docs/figures/fig_phase12_976_tunnel_input.png" width="350"/></td>
<td><img src="docs/figures/fig_phase12_976_tunnel_predicted.png" width="350"/></td>
</tr>
</table>

The model has never seen any of these specific shapes during training. It produces topologically correct outputs (humanoid → humanoid, head → head, long-thin → long-thin) — qualitatively beyond pure nearest-neighbor retrieval, despite training on ~10⁻³ the data scale of large-scale published image-to-3D systems.

**Recall on training shapes** is essentially perfect:

<p align="center">
<img src="docs/figures/fig_phase12_976_obj0009_recall.png" width="400"/>
</p>
<p align="center"><i>obj_0009 (wagon wheel) reconstructed through the full image → DiT → decoder → marching cubes pipeline. All 13 spokes, hub, and outer rim preserved.</i></p>

## Working pipeline (phase 11 + 12)

```
input image(s)
    → DINOv2 ViT-B/14 (CLS features per view)
    → DiT [image-conditioned latent diffusion]
    → 64-dim shape latent z
    → shared DeepSDF decoder
    → SDF
    → marching cubes
    → output mesh (.obj)
```

| Component | Details |
|---|---|
| Shared SDF decoder | 8-layer MLP, hidden=512, ReLU + positional encoding, ~1.95M params |
| Per-shape latent | 64-dim, jointly optimized with decoder (DeepSDF-style) |
| Image features | DINOv2 ViT-B/14 CLS token (768-dim per view) |
| DiT | d_model=384, n_layers=4, ~10M params, predicts 64-dim latent as single token |
| Conditioning | Cross-attention to (DINOv2 CLS + sinusoidal pose embedding) per view; K∈[1,8] views |
| Diffusion | Cosine T=500, x_0 prediction, DDIM sampling at 50 steps |

## Phase-by-phase

### Foundation: per-shape SDF networks

| Folder | What it does |
|---|---|
| `phase0/` | Anchor SIREN training; base SDF architecture |
| `phase1/` | Per-shape SIREN decoders (batched, one MLP per shape) |
| `phase1_5_align/` | Weight-space alignment between per-shape SIRENs (warm-start permutation matching) |
| `phase1_pershape/` | Per-shape SIREN variant used by phase 3-5 |
| `phase1_relu_pershape/` | Per-shape ReLU+PE decoders (used by phase 6-10 — chosen for higher weight-perturbation tolerance) |

### Hypernetwork / weight-space generation

| Folder | What it does | Status |
|---|---|---|
| `phase2/` | Early hypernet weight-space DiT | partial |
| `phase3_hypernet/` | Per-layer hypernetwork (the **prior topic 03** work — successful at unconditional weight reconstruction) | success at its scope |
| `phase4_latent_diffusion/` | Latent diffusion over hypernet outputs | partial |
| `phase4_vae_diffusion/` | VAE + diffusion variant | partial |

### Image-conditioned (the failed weight-space line)

| Folder | What it does | Status |
|---|---|---|
| `phase5_image_cond/` | First image-conditioned attempt (single-view, SIREN family) | partial |
| `phase6_image_cond/` | Image-conditioned weight-space DiT (ReLU+PE family) | **FAILED** — mode collapse to 4-shape attractor cluster |
| `phase7_multiview_cond/` | Multi-view extension of phase 6 | **FAILED** — same mode collapse |
| `phase8_no_standardization/` | Phase 7 ablation removing per-dim standardization | **FAILED** (rules out standardization as cause) |
| `phase9_no_dropout/` | Phase 7 ablation removing CFG/pose dropout | **FAILED** (rules out dropout as cause) |
| `phase10_weight_autoencoder/` | Compress weights via autoencoder, then diffuse | **FAILED visually** despite cos(rec, true) = 0.997 |

### The pivot — what works

| Folder | What it does | Status |
|---|---|---|
| **`phase11_deepsdf/`** | **DeepSDF shared decoder + per-shape latents (jointly optimized)** | **WORKS** — clean reconstructions across all 976 shapes |
| **`phase12_image_to_latent/`** | **Image-conditioned latent DiT (predicts 64-dim latent from DINOv2 features + camera poses)** | **WORKS** — perfect recall + category-appropriate OOD |

## What the failed phases taught us

### The weight-space dominance problem

When per-shape SDF MLPs are warm-started from a shared anchor (necessary for downstream weight-space interpolation), the resulting weight distribution has mean pairwise cosine similarity ≥ 0.96. Per-shape signal is buried under shared anchor structure — too thin for diffusion to extract at our data scale. Phases 6, 7, 8, 9 all collapse to the centroid of training shapes regardless of input image.

### The autoencoder trap

Phase 10 compresses weights with an autoencoder. Numerically excellent (cos(rec, true) = 0.997), but ReLU+PE decoders are non-uniformly sensitive to which dimensions absorb error. 0.3% MSE error destroys topology for shapes with thin geometry, while leaving simple convex shapes intact — **numerical metrics ≠ mesh quality**:

<table>
<tr>
<td align="center"><b>Ground truth (turkey)</b></td>
<td align="center"><b>AE reconstruction</b></td>
</tr>
<tr>
<td><img src="docs/figures/fig_phase10_obj0100_turkey_true.png" width="320"/></td>
<td><img src="docs/figures/fig_phase10_obj0100_turkey_rec.png" width="320"/></td>
</tr>
</table>

<p align="center"><i>cos(rec, true) = 0.994 — numerically excellent, but the bird's neck, head, and legs are gone.</i></p>

### The DeepSDF pivot

Phase 11 sidesteps both problems by constraining per-shape variation to a 64-dim latent space *by construction* (jointly optimized with the shared decoder), rather than extracting it from the 54,785-dim weight space. Once the architecture is right, training produces clean reconstructions across all training shapes:

<table>
<tr>
<td align="center"><b>obj_0003 (sword)</b></td>
<td align="center"><b>obj_0006 (pants)</b></td>
<td align="center"><b>obj_0009 (wagon wheel)</b></td>
</tr>
<tr>
<td><img src="docs/figures/fig_phase11_obj0003_sword.png" width="220"/></td>
<td><img src="docs/figures/fig_phase11_obj0006_pants.png" width="220"/></td>
<td><img src="docs/figures/fig_phase11_obj0009_wagonwheel.png" width="220"/></td>
</tr>
</table>

<p align="center"><i>Phase 11 reconstructions (20-shape pilot, 4000 epochs). The wagon wheel — 13 spokes, hub, rim — is preserved with razor-sharp thin geometry that catastrophically failed in every prior architecture.</i></p>

See [`docs/thesis.docx`](./docs/thesis.docx) for the full 30-page write-up: diagnostic tables, weight-distribution statistics, and per-phase ablations.

## Diagnostic scripts (top level)

| Script | What it diagnoses |
|---|---|
| `diag_01_prediction_error.py` | Where does mode-collapsed prediction land? Ranks DiT predictions against full training set. |
| `diag_01_capacity.py` | Network capacity ablation |
| `diag_02_coherence.py` | Coherence of weight-space interpolations |
| `diag_04_loss_per_timestep.py` | Reveals that phase 7's loss is flat across ALL timesteps — structural failure, not optimization |
| `diagnose_latent_space.py` | Latent space geometry (norms, pairwise distances) |

## Prior topic 03 (legacy, top-level loose scripts)

These are scripts from a prior research project on per-layer hypernetworks for 3D shape generation. Kept for historical context; not part of the current image-to-3D pipeline.

- `retrain_shape_sirens_h90.py`, `siren_sdf.py` — SIREN architecture work
- `train_hypernet_over_shapes.py`, `train_hypernet_vae.py`, `train_direct_mapper_h90.py` — hypernet training variants
- `validation_1_*.py`, `validation_2_*.py`, `validation_3_dit.py`, `validation_2_5_interp.py` — validation harnesses
- `check_h90_meshes.py`, `check_hypernet_predictions.py` — sanity checks
- `compare_siren_vs_relu.py`, `perturb_weights_benchmark.py` — architecture comparisons
- `interpolate_codes.py`, `step_10_compute_norm_stats.py`, `render_one_for_ood.py`, `patch_utils.py`, `configs.py` — utilities

## Data

Data and trained checkpoints live on HuggingFace:

**Dataset:** [bobthebuilderinternational/hypernet-image-to-3d-data](https://huggingface.co/datasets/bobthebuilderinternational/hypernet-image-to-3d-data)

Contents:

- 976 watertight meshes (LVIS-Objaverse subset, ~5 GB)
- 976 SDF samples (200K points each, ~3 GB)
- 976 × 64 multi-view PNG renders (~1 GB)
- DINOv2 ViT-B/14 features for all (shape, view) pairs (192 MB)
- All trained checkpoints from phases 1-12
- `manifest.json` with obj_idx ↔ uid ↔ LVIS category mapping

## Running the working pipeline (from this repo)

```bash
git clone [email protected]:BOB-THE-BUILDER-in/hypernet.git
cd hypernet
pip install -r requirements.txt

# Download data from HuggingFace (~10 GB full, or just checkpoints ~70 MB)
hf download bobthebuilderinternational/hypernet-image-to-3d-data \
    --repo-type dataset --local-dir data/

# Train phase 11 (~2.5 hours on RTX 5060 Ti)
python -m phase11_deepsdf.step_10_train

# Extract DINOv2 features (~6 min)
python -m phase6_image_cond.step_05_extract_dino_features

# Train phase 12 (~7 min)
python -m phase12_image_to_latent.step_20_train

# Run inference on an arbitrary mesh
python -m phase12_image_to_latent.step_40_infer_obj \
    --obj_path /path/to/test.obj \
    --K 8
```

For a no-install demo of just the working pipeline, see the [**HuggingFace Space**](https://huggingface.co/spaces/bobthebuilderinternational/image-to-3d-deepsdf).

## Repository structure

```
hypernet/
├── README.md                           # this file
├── LICENSE                             # Apache 2.0
├── requirements.txt
├── docs/
│   ├── thesis.docx                     # 30-page technical write-up
│   └── figures/                        # README and thesis figures
│
├── phase0/                             # Anchor SIREN + base architecture
├── phase1/, phase1_5_align/            # Per-shape SIRENs + alignment
├── phase1_pershape/                    # SIREN per-shape (used by phase 3-5)
├── phase1_relu_pershape/               # ReLU+PE per-shape (used by phase 6-10)
├── phase2/                             # Early weight-space DiT
├── phase3_hypernet/                    # Per-layer hypernetwork (Topic 03)
├── phase4_latent_diffusion/            # Latent diffusion variant
├── phase4_vae_diffusion/               # VAE + diffusion variant
├── phase5_image_cond/                  # First image-conditioned attempt
├── phase6_image_cond/                  # Weight-space image-cond DiT (FAILED)
├── phase7_multiview_cond/              # Multi-view weight-cond (FAILED)
├── phase8_no_standardization/          # Ablation (FAILED, by design)
├── phase9_no_dropout/                  # Ablation (FAILED, by design)
├── phase10_weight_autoencoder/         # Weight AE + diffusion (FAILED)
│
├── phase11_deepsdf/                    # ★ DeepSDF shared decoder (WORKS)
├── phase12_image_to_latent/            # ★ Image-cond latent DiT (WORKS)
│
├── diag_*.py                           # Diagnostic scripts
├── compare_siren_vs_relu.py            # Architecture comparison
├── perturb_weights_benchmark.py        # Weight perturbation tolerance test
└── ...                                 # Top-level legacy / utilities
```

## Why this looks messy

This repo is an honest snapshot of an in-progress research project. Phases were added iteratively as ideas were tested. Code style varies. Some scripts are from a prior project (Topic 03) and use slightly different conventions than later phases. Phases import each other across the directory tree.

The Topic 03 work (per-shape SIREN decoders, per-layer hypernetworks on a 100-shape pilot) is archived as a separate dataset: [**hypernet-prior-topic03**](https://huggingface.co/datasets/bobthebuilderinternational/hypernet-prior-topic03) on HuggingFace.

If you just want to use the working pipeline without installing anything, the [**HuggingFace Space**](https://huggingface.co/spaces/bobthebuilderinternational/image-to-3d-deepsdf) lets you run inference in the browser.

## Citation

```
Jain, A. (2026). Image-to-3D via DeepSDF Shared Decoder + Latent Diffusion at Small Data Scale.
GitHub:      BOB-THE-BUILDER-in/hypernet
HuggingFace: bobthebuilderinternational/hypernet-image-to-3d-data
```

## License

Apache License 2.0. See [LICENSE](./LICENSE).
