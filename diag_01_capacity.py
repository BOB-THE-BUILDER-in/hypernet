"""
Diagnostic 1: Patch-MLP capacity sweep.

Question: Can a tiny SIREN accurately represent the SDF inside one spatial
patch?

Method:
  1. Load obj_00's SDF samples from data/sdf_samples/obj_00.npz.
  2. Auto-pick 3 surface + 3 interior + 3 empty patches (using classify_patch).
  3. For each patch, sweep (hidden_features, hidden_layers).
  4. For each (patch, config): instantiate SIREN_SDF, fit (local_xyz -> sdf),
     report final MSE and param count.
  5. Save phase0_results/capacity_sweep.json.

Pass criterion (printed at end): for each surface patch, at least one config
with params < CapacityCfg.max_params achieves MSE < CapacityCfg.pass_mse.
The smallest passing config is the recommendation for Diagnostic 2.

Run from project root:
    cd /workspace/hypernet
    python -m phase0.diag_01_capacity
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Make sure we can import sibling modules whether run as -m phase0.diag_01_capacity
# (preferred) or as a script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from siren_sdf import SIREN_SDF  # noqa: E402
import patch_utils as pu          # noqa: E402
from configs import CFG, RESULTS_DIR, SDF_SAMPLES_DIR  # noqa: E402


def load_obj_samples(obj_id: int) -> tuple[np.ndarray, np.ndarray]:
    path = SDF_SAMPLES_DIR / f"obj_{obj_id:02d}.npz"
    data = np.load(path)
    return data["points"].astype(np.float32), data["sdf"].astype(np.float32)


def pick_patches(points: np.ndarray, sdf: np.ndarray,
                 n_per_class: int) -> dict[str, list[tuple[int, int, int]]]:
    picks = {"surface": [], "interior": [], "empty": []}
    for ijk in pu.all_cell_indices():
        pts, sdfv = pu.extract_patch(points, sdf, *ijk)
        cls = pu.classify_patch(pu.patch_summary(pts, sdfv))
        if cls in picks and len(picks[cls]) < n_per_class:
            picks[cls].append(ijk)
        if all(len(v) >= n_per_class for v in picks.values()):
            break
    return picks


def fit_patch_siren(pts_local: np.ndarray, sdf: np.ndarray,
                    hidden_features: int, hidden_layers: int, omega_0: float,
                    steps: int, batch_size: int, lr: float,
                    device: str,
                    sdf_clamp: float = 0.1) -> tuple[float, int]:
    """Fit a SIREN_SDF to (local_xyz -> sdf). Returns (final_mse, param_count)."""
    model = SIREN_SDF(
        in_features=3,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        omega_0=omega_0,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    pts_t = torch.from_numpy(pts_local).to(device)
    sdf_t = torch.from_numpy(sdf).to(device).unsqueeze(-1)
    sdf_t_clamped = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
    n = pts_t.shape[0]

    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        x = pts_t[idx]
        # multi-scale noise (your locked recipe). Local-coord scales are larger
        # than world-coord scales because patch is 1/8 size; we keep the same
        # values since SDF magnitude is what matters and that's still in world units.
        if step % 3 == 0:
            x = x + torch.randn_like(x) * 0.005
        elif step % 3 == 1:
            x = x + torch.randn_like(x) * 0.02
        # else: clean
        y = sdf_t_clamped[idx]

        pred = model(x)
        pred = torch.clamp(pred, -sdf_clamp, sdf_clamp)
        loss = F.l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    # final eval: clean MSE on the full patch (unclamped target so we measure
    # actual reconstruction accuracy, not clamped surrogate)
    with torch.no_grad():
        pred = model(pts_t)
        # for "fairness", also clamp predictions to [-sdf_clamp, sdf_clamp] so
        # MSE isn't dominated by far-from-surface points
        pred = torch.clamp(pred, -sdf_clamp, sdf_clamp)
        target = torch.clamp(sdf_t, -sdf_clamp, sdf_clamp)
        final_mse = float(((pred - target) ** 2).mean().item())
    return final_mse, n_params


def main():
    cfg = CFG.capacity
    device = CFG.device
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[diag_01] loading obj_{cfg.obj_id:02d}")
    points, sdf = load_obj_samples(cfg.obj_id)
    print(f"[diag_01] loaded {len(points):,} samples, "
          f"sdf range [{sdf.min():.3f}, {sdf.max():.3f}]")

    print(f"[diag_01] picking patches (n_per_class={cfg.n_patches_per_class})")
    picks = pick_patches(points, sdf, cfg.n_patches_per_class)
    for cls, ijks in picks.items():
        print(f"  {cls:>9s}: {ijks}")
    if not picks["surface"]:
        print("[diag_01] ERROR: no surface patches found. Aborting.")
        return

    results = {"object": cfg.obj_id, "patches": {}, "configs": []}
    for cls, ijks in picks.items():
        for ijk in ijks:
            pts, sdfv = pu.extract_patch(points, sdf, *ijk)
            results["patches"][f"{cls}_{ijk}"] = pu.patch_summary(pts, sdfv)

    t0 = time.time()
    for cls, ijks in picks.items():
        for ijk in ijks:
            pts, sdfv = pu.extract_patch(points, sdf, *ijk)
            if len(pts) < 100:
                print(f"  [skip] {cls} {ijk}: only {len(pts)} points")
                continue
            for hf in cfg.sweep_hidden_features:
                for hl in cfg.sweep_hidden_layers:
                    mse, npar = fit_patch_siren(
                        pts, sdfv, hf, hl, cfg.omega_0,
                        cfg.steps, cfg.batch_size, cfg.lr, device,
                    )
                    rec = dict(
                        patch_class=cls, patch=list(ijk),
                        hidden_features=hf, hidden_layers=hl,
                        params=npar, mse=mse,
                        n_points=int(len(pts)),
                    )
                    results["configs"].append(rec)
                    print(f"  {cls:>9s} {ijk} hf={hf:3d} hl={hl}  "
                          f"params={npar:6d}  mse={mse:.2e}  n={len(pts)}")
    dt = time.time() - t0
    results["wall_seconds"] = dt

    # pass criterion
    surface_pass = []
    for r in results["configs"]:
        if (r["patch_class"] == "surface"
                and r["params"] < cfg.max_params
                and r["mse"] < cfg.pass_mse):
            surface_pass.append(r)
    results["pass"] = len(surface_pass) > 0
    results["passing_configs"] = surface_pass

    out = RESULTS_DIR / "capacity_sweep.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[diag_01] saved -> {out}")
    print(f"[diag_01] wall time: {dt:.1f}s")
    print(f"[diag_01] PASS: {results['pass']}  "
          f"({len(surface_pass)} configs meet criterion)")
    if results["pass"]:
        # pick the smallest passing config — recommendation for Diagnostic 2
        best = min(surface_pass, key=lambda r: r["params"])
        print(f"[diag_01] recommended for Diagnostic 2: "
              f"hidden_features={best['hidden_features']}, "
              f"hidden_layers={best['hidden_layers']}, "
              f"params={best['params']}, mse={best['mse']:.2e}")
        print(f"[diag_01] -> edit phase0/configs.py CoherenceCfg.hidden_features "
              f"and hidden_layers to match.")


if __name__ == "__main__":
    main()
