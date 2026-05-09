"""
Diagnostic 2: Weight-space coherence across objects.

Question: When the same spatial patch is fit on multiple shapes (warm-started
from a single anchor), do the resulting weights live close together in weight
space, with distance correlated to geometric similarity?

Method:
  1. Pick one cell index that is non-empty across ALL objects.
  2. Train one ANCHOR patch-MLP on obj_anchor's patch (cfg.anchor_steps).
  3. Fine-tune n_objects patch-MLPs from that anchor — one per object.
  4. Compute pairwise weight L2 distances (n x n).
  5. Compute pairwise GEOMETRIC distances by querying each fitted patch-MLP
     at shared random points in [-1,1]^3 (local patch space) and taking L1
     of the resulting SDF vectors.
  6. Spearman correlation between the upper triangles.
  7. PCA(2) of weights, scatter plot.
  8. Save phase0_results/coherence_test.json + coherence_pca.png

Pass criterion: Spearman > cfg.pass_correlation.

Run from project root:
    cd /workspace/hypernet
    python -m phase0.diag_02_coherence
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from siren_sdf import SIREN_SDF  # noqa: E402
import patch_utils as pu          # noqa: E402
from configs import CFG, RESULTS_DIR, SDF_SAMPLES_DIR  # noqa: E402


def load_obj_samples(obj_id: int):
    path = SDF_SAMPLES_DIR / f"obj_{obj_id:02d}.npz"
    data = np.load(path)
    return data["points"].astype(np.float32), data["sdf"].astype(np.float32)


def pick_shared_cell(cfg, min_points: int = 200) -> tuple[int, int, int]:
    """Find a cell that is non-empty (>=min_points) for ALL objects.

    Strategy:
      1. Try cfg.cell_index and cfg.fallback_cells first (fast path).
      2. If none work, scan ALL 512 cells, computing point counts per object,
         and return the first cell where every object has >= min_points.
      3. If still nothing, print a diagnostic showing the BEST cell (highest
         minimum across objects) so you can lower the threshold or pick by hand.
    """
    # load all objects' points once
    print("[diag_02] loading all objects to find shared cell...")
    all_points = []
    for o in range(cfg.n_objects):
        pts, _ = load_obj_samples(o)
        all_points.append(pts)

    def per_obj_counts(ijk):
        return [int(pu.points_in_cell(p, *ijk).sum()) for p in all_points]

    # fast path: try preferred cells first
    candidates = [tuple(cfg.cell_index)] + list(cfg.fallback_cells)
    for ijk in candidates:
        counts = per_obj_counts(ijk)
        if min(counts) >= min_points:
            print(f"[diag_02] cell {ijk} works (min count: {min(counts)})")
            return ijk

    # full scan
    print(f"[diag_02] preferred cells failed; scanning all {pu.GRID_RES**3} cells...")
    best_ijk = None
    best_min = -1
    candidates_passing = []
    for ijk in pu.all_cell_indices():
        counts = per_obj_counts(ijk)
        m = min(counts)
        if m >= min_points:
            candidates_passing.append((ijk, m, counts))
        if m > best_min:
            best_min = m
            best_ijk = ijk

    if candidates_passing:
        # pick the one with highest minimum (most balanced across objects)
        candidates_passing.sort(key=lambda x: -x[1])
        ijk, m, counts = candidates_passing[0]
        print(f"[diag_02] found {len(candidates_passing)} qualifying cell(s); "
              f"using {ijk} (min count: {m})")
        return ijk

    # nothing met the threshold — print diagnostic and raise
    counts = per_obj_counts(best_ijk)
    print(f"\n[diag_02] DIAGNOSTIC: no cell has >={min_points} points across all "
          f"{cfg.n_objects} objects.")
    print(f"[diag_02] best cell {best_ijk} has counts (per obj 0..{cfg.n_objects-1}):")
    print(f"  {counts}")
    print(f"[diag_02] min count across objects: {best_min}")
    print(f"[diag_02] options:")
    print(f"  - lower min_points threshold (currently {min_points})")
    print(f"  - examine your sampler: are objects normalized to [-1,1]^3?")
    print(f"  - some shapes may sit far from origin, missing central cells")
    raise RuntimeError(
        f"No cell with >={min_points} points across all objects. "
        f"Best minimum was {best_min} at cell {best_ijk}."
    )


def make_siren(cfg, device):
    return SIREN_SDF(
        in_features=3,
        hidden_features=cfg.hidden_features,
        hidden_layers=cfg.hidden_layers,
        omega_0=cfg.omega_0,
    ).to(device)


def fit_one(model, pts_local, sdf_vals, steps, lr, batch_size, device,
            sdf_clamp: float = 0.1) -> float:
    pts_t = torch.from_numpy(pts_local).to(device)
    sdf_t = torch.from_numpy(sdf_vals).to(device).unsqueeze(-1)
    sdf_t_c = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
    n = pts_t.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        x = pts_t[idx]
        if step % 3 == 0:
            x = x + torch.randn_like(x) * 0.005
        elif step % 3 == 1:
            x = x + torch.randn_like(x) * 0.02
        y = sdf_t_c[idx]
        pred = model(x)
        pred = torch.clamp(pred, -sdf_clamp, sdf_clamp)
        loss = F.l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        pred = torch.clamp(model(pts_t), -sdf_clamp, sdf_clamp)
        target = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
        return float(((pred - target) ** 2).mean().item())


def flatten_weights(model) -> np.ndarray:
    parts = [p.detach().cpu().numpy().ravel() for p in model.parameters()]
    return np.concatenate(parts).astype(np.float64)


def weight_distance_matrix(weights: list[np.ndarray]) -> np.ndarray:
    n = len(weights)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = np.linalg.norm(weights[i] - weights[j])
    return D


def geometric_distance_matrix(models, query_pts, device,
                              sdf_clamp: float = 0.1) -> np.ndarray:
    n = len(models)
    q = torch.from_numpy(query_pts).to(device)
    sdf_vecs = []
    for m in models:
        with torch.no_grad():
            s = torch.clamp(m(q), -sdf_clamp, sdf_clamp).squeeze(-1).cpu().numpy()
        sdf_vecs.append(s)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(np.abs(sdf_vecs[i] - sdf_vecs[j]).mean())
    return D


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx * ry).sum() / (np.sqrt((rx ** 2).sum() * (ry ** 2).sum()) + 1e-12))


def upper_triangle(D: np.ndarray) -> np.ndarray:
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    return D[iu]


def pca_2d(weights: list[np.ndarray]) -> np.ndarray:
    W = np.stack(weights, axis=0)
    W = W - W.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return (U[:, :2] * S[:2])


def save_pca_plot(coords_2d: np.ndarray, labels: list[int], path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[diag_02] matplotlib not available, skipping PCA plot")
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(coords_2d[:, 0], coords_2d[:, 1], s=80)
    for i, lbl in enumerate(labels):
        ax.annotate(f"obj_{lbl:02d}", coords_2d[i], fontsize=9,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Weight-space PCA (warm-started patch-MLPs, one cell, 10 objs)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    cfg = CFG.coherence
    device = CFG.device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[diag_02] picking shared cell across {cfg.n_objects} objects")
    ijk = pick_shared_cell(cfg)
    print(f"[diag_02] using cell {ijk}")

    # extract patches per object
    patches = []
    for o in range(cfg.n_objects):
        pts, sdf = load_obj_samples(o)
        pts_l, sdf_l = pu.extract_patch(pts, sdf, *ijk)
        summary = pu.patch_summary(pts_l, sdf_l)
        print(f"  obj_{o:02d}: n={summary['n']:>6d} class={pu.classify_patch(summary)}")
        patches.append((pts_l, sdf_l))

    # train anchor on obj cfg.anchor_obj
    print(f"\n[diag_02] training anchor on obj_{cfg.anchor_obj:02d} "
          f"({cfg.anchor_steps} steps, hf={cfg.hidden_features} hl={cfg.hidden_layers})")
    anchor = make_siren(cfg, device)
    n_params = sum(p.numel() for p in anchor.parameters())
    print(f"[diag_02] anchor params: {n_params}")
    pts_a, sdf_a = patches[cfg.anchor_obj]
    t0 = time.time()
    anchor_mse = fit_one(anchor, pts_a, sdf_a,
                         cfg.anchor_steps, cfg.anchor_lr, cfg.batch_size, device)
    print(f"[diag_02] anchor mse={anchor_mse:.2e}  ({time.time()-t0:.1f}s)")
    anchor_state = copy.deepcopy(anchor.state_dict())

    # fine-tune one model per object from anchor
    print(f"\n[diag_02] fine-tuning {cfg.n_objects} models "
          f"({cfg.finetune_steps} steps each)")
    models = []
    weights = []
    finetune_mses = []
    t0 = time.time()
    for o in range(cfg.n_objects):
        m = make_siren(cfg, device)
        m.load_state_dict(anchor_state)
        pts_o, sdf_o = patches[o]
        mse = fit_one(m, pts_o, sdf_o,
                      cfg.finetune_steps, cfg.finetune_lr, cfg.batch_size, device)
        finetune_mses.append(mse)
        models.append(m)
        weights.append(flatten_weights(m))
        print(f"  obj_{o:02d}  ft_mse={mse:.2e}")
    print(f"[diag_02] fine-tune wall: {time.time()-t0:.1f}s")

    # pairwise distances
    print("\n[diag_02] computing pairwise distances")
    Dw = weight_distance_matrix(weights)
    rng = np.random.default_rng(cfg.seed)
    qpts = rng.uniform(-1.0, 1.0, size=(cfg.n_geom_query, 3)).astype(np.float32)
    Dg = geometric_distance_matrix(models, qpts, device)
    wt = upper_triangle(Dw)
    gt = upper_triangle(Dg)
    rho = spearman(wt, gt)
    print(f"[diag_02] Spearman(weight_dist, geom_dist) = {rho:.3f}")

    coords = pca_2d(weights)
    save_pca_plot(coords, list(range(cfg.n_objects)),
                  RESULTS_DIR / "coherence_pca.png")

    out = RESULTS_DIR / "coherence_test.json"
    results = dict(
        cell=list(ijk),
        n_objects=cfg.n_objects,
        anchor_obj=cfg.anchor_obj,
        anchor_steps=cfg.anchor_steps,
        finetune_steps=cfg.finetune_steps,
        hidden_features=cfg.hidden_features,
        hidden_layers=cfg.hidden_layers,
        n_params=n_params,
        anchor_mse=anchor_mse,
        finetune_mses=finetune_mses,
        weight_distance_matrix=Dw.tolist(),
        geom_distance_matrix=Dg.tolist(),
        spearman_correlation=rho,
        pass_threshold=cfg.pass_correlation,
        pass_=bool(rho > cfg.pass_correlation),
    )
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[diag_02] saved -> {out}")
    print(f"[diag_02] PASS: {results['pass_']}  (rho={rho:.3f}, "
          f"need >{cfg.pass_correlation})")


if __name__ == "__main__":
    main()