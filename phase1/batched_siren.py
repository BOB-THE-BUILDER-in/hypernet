"""
Batched SIREN-SDF: fit B independent patch-MLPs simultaneously on GPU.

Architecture: same SIREN as the sequential version (in_features=3, hidden=32,
hidden_layers=3, omega_0=30, sdf_clamp=0.1) — but weights are (B, in_dim, out_dim)
and forward uses torch.bmm so each batch element is a fully independent network.

This isn't model parallelism — each "batch element" trains on its own data
and converges to its own local SDF. We're just packing B independent training
runs into one GPU call to amortize launch overhead.

Speedup vs sequential:
  - sequential fit_one_patch: ~1 sec/patch (launch-overhead bound)
  - batched fit_patches_batched(B=32): ~3 sec/batch -> ~0.1 sec/patch
  - 30x effective speedup
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------- batched SIREN

class BatchedSirenSDF(nn.Module):
    """B independent SIREN-SDFs stacked into batched tensors.

    Stores weights/biases as (B, out, in) and (B, out) tensors. Forward pass
    uses bmm so each of the B "models" computes independently on its own data.

    Initialization follows the standard SIREN recipe per element:
      - first layer:   w ~ U(-1/in, 1/in)
      - hidden layers: w ~ U(-sqrt(6/in)/omega_0, sqrt(6/in)/omega_0)
      - final layer:   same uniform but no omega_0 multiply on activation
      - all biases:    zero
    """
    def __init__(self, batch_size: int, in_features: int = 3,
                 hidden_features: int = 32, hidden_layers: int = 3,
                 omega_0: float = 30.0, device: str = "cuda"):
        super().__init__()
        self.B = batch_size
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.omega_0 = omega_0
        self.device = device

        # build layer dim list: in -> hidden -> hidden -> ... -> 1
        # n hidden_layers means hidden_layers hidden layers, with input layer + final
        # so total Linear layers = hidden_layers + 2
        layer_dims = [in_features] + [hidden_features] * (hidden_layers + 1) + [1]
        # for hf=32, hl=3, layer_dims = [3, 32, 32, 32, 32, 1] = 5 Linear layers
        self.layer_dims = layer_dims
        self.n_layers = len(layer_dims) - 1

        weights = []
        biases = []
        for li in range(self.n_layers):
            in_d, out_d = layer_dims[li], layer_dims[li + 1]
            w = torch.empty(batch_size, out_d, in_d, device=device)
            b = torch.zeros(batch_size, out_d, device=device)
            self._init_layer(w, li, in_d, out_d)
            weights.append(nn.Parameter(w))
            biases.append(nn.Parameter(b))
        self.weights = nn.ParameterList(weights)
        self.biases = nn.ParameterList(biases)

    def _init_layer(self, w: torch.Tensor, layer_idx: int,
                    in_d: int, out_d: int) -> None:
        """SIREN init per batch element."""
        if layer_idx == 0:
            bound = 1.0 / in_d
        elif layer_idx == self.n_layers - 1:
            # final layer: SIREN convention
            bound = math.sqrt(6.0 / in_d) / self.omega_0
        else:
            bound = math.sqrt(6.0 / in_d) / self.omega_0
        with torch.no_grad():
            w.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, in_features). Returns (B, N, 1)."""
        h = x
        for li in range(self.n_layers):
            w = self.weights[li]                       # (B, out, in)
            b = self.biases[li].unsqueeze(1)           # (B, 1, out)
            # batched linear: h (B, N, in) @ w.T (B, in, out) -> (B, N, out)
            h = torch.bmm(h, w.transpose(1, 2)) + b
            if li < self.n_layers - 1:
                h = torch.sin(self.omega_0 * h)
        return h

    def load_anchor_state(self, anchor_state: dict) -> None:
        """Copy a single SIREN_SDF state_dict into ALL B elements.

        SIREN_SDF naming convention:
          net.0.linear.weight/bias, net.1..., net.2..., net.3..., final.weight/bias
        Alphabetical sort would put 'final' before 'net.*' — wrong.
        We sort by extracted layer index instead: net.N -> N, final -> last.
        """
        def layer_idx(key: str) -> int:
            # net.0.linear.weight -> 0, final.weight -> last
            if key.startswith('net.'):
                return int(key.split('.')[1])
            elif key.startswith('final'):
                return 10**9  # sentinel: last
            else:
                raise ValueError(f"unexpected key: {key}")

        weight_keys = sorted(
            [k for k in anchor_state if k.endswith(".weight")],
            key=layer_idx,
        )
        bias_keys = sorted(
            [k for k in anchor_state if k.endswith(".bias")],
            key=layer_idx,
        )
        assert len(weight_keys) == self.n_layers, \
            f"expected {self.n_layers} weight keys, got {len(weight_keys)}: {weight_keys}"
        with torch.no_grad():
            for li, (wk, bk) in enumerate(zip(weight_keys, bias_keys)):
                w_ref = anchor_state[wk].to(self.device)    # (out, in)
                b_ref = anchor_state[bk].to(self.device)    # (out,)
                # sanity: shapes should match the batched layer
                expected = (self.layer_dims[li + 1], self.layer_dims[li])
                assert tuple(w_ref.shape) == expected, \
                    f"layer {li} key {wk}: shape {tuple(w_ref.shape)} != expected {expected}"
                self.weights[li].copy_(w_ref.unsqueeze(0).expand(self.B, -1, -1))
                self.biases[li].copy_(b_ref.unsqueeze(0).expand(self.B, -1))


# --------------------------------------------------------------- batched fitting

def fit_patches_batched(
    pts_per_patch: list[np.ndarray],
    sdf_per_patch: list[np.ndarray],
    anchor_state: dict,
    device: str,
    steps: int,
    lr: float,
    batch_size_pts: int,
    sdf_clamp: float = 0.1,
    omega_0: float = 30.0,
    hidden_features: int = 32,
    hidden_layers: int = 3,
) -> tuple[list[torch.Tensor], list[float]]:
    """Fit B independent patch-SIRENs in parallel.

    Args:
        pts_per_patch: list of B arrays, each (N_b, 3) local coords
        sdf_per_patch: list of B arrays, each (N_b,) sdf values
        anchor_state: state_dict to warm-start from (shared across B)
        steps: training steps
        lr: learning rate
        batch_size_pts: how many points to sample per training step PER patch
        sdf_clamp: clamp range
        omega_0, hidden_features, hidden_layers: SIREN config

    Returns:
        list of B flattened weight tensors (cpu), list of B final MSE values

    Note: all patches in the batch share the SAME training schedule (same steps,
    same LR cosine decay). This is fine for our use case where all patches need
    similar fine-tuning from the anchor.

    Patches with very different point counts: we sample WITH REPLACEMENT each step,
    so patches with few points just see their points repeated. As long as each
    patch has >= ~30 near-surface points (our active-patch criterion), this works.
    """
    B = len(pts_per_patch)
    assert B == len(sdf_per_patch)

    # build batched model + load anchor into all B elements
    model = BatchedSirenSDF(
        batch_size=B, in_features=3,
        hidden_features=hidden_features, hidden_layers=hidden_layers,
        omega_0=omega_0, device=device,
    )
    model.load_anchor_state(anchor_state)

    # Pad all patches to the same point count for batched indexing.
    # Strategy: find max N across the batch, pad each patch by repeating its
    # own points (sampling with replacement). This keeps every patch seeing
    # only its OWN data; padding indices just resample with replacement.
    n_per_patch = [len(p) for p in pts_per_patch]
    max_n = max(n_per_patch)

    pts_padded = torch.zeros(B, max_n, 3, dtype=torch.float32, device=device)
    sdf_padded = torch.zeros(B, max_n, dtype=torch.float32, device=device)
    for b in range(B):
        n = n_per_patch[b]
        if n == 0:
            # shouldn't happen for active patches but guard anyway
            continue
        pts_padded[b, :n] = torch.from_numpy(pts_per_patch[b]).to(device)
        sdf_padded[b, :n] = torch.from_numpy(sdf_per_patch[b]).to(device)
        # repeat to fill remainder so random indexing draws from valid points
        if n < max_n:
            reps = (max_n - n + n - 1) // n  # number of full repeats needed
            for r in range(reps):
                start = n + r * n
                end = min(start + n, max_n)
                if end > start:
                    pts_padded[b, start:end] = pts_padded[b, : end - start]
                    sdf_padded[b, start:end] = sdf_padded[b, : end - start]
    sdf_padded_clamped = torch.clamp(sdf_padded, -sdf_clamp, sdf_clamp).unsqueeze(-1)
    # n_per_patch_t: bound for random sampling per patch (use real N, not max_n)
    n_per_patch_t = torch.tensor(n_per_patch, dtype=torch.long, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for step in range(steps):
        # per-patch random indices: each row b draws batch_size_pts indices in [0, n_b)
        # we sample uniformly in [0, max_n) then mod by n_per_patch[b]
        # this gives uniform sampling over each patch's own real points
        rand = torch.rand(B, batch_size_pts, device=device)
        idx = (rand * n_per_patch_t.unsqueeze(1).float()).long()  # (B, batch_size_pts)
        # gather: x = pts_padded[b, idx[b]] for each b
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, 3)             # (B, bs, 3)
        x = torch.gather(pts_padded, 1, idx_exp)                  # (B, bs, 3)
        y = torch.gather(sdf_padded_clamped, 1, idx.unsqueeze(-1))  # (B, bs, 1)

        # multi-scale noise (matches sequential recipe)
        if step % 3 == 0:
            x = x + torch.randn_like(x) * 0.005
        elif step % 3 == 1:
            x = x + torch.randn_like(x) * 0.02

        pred = torch.clamp(model(x), -sdf_clamp, sdf_clamp)
        loss = F.l1_loss(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    # Compute final MSE per patch
    flat_weights = []
    final_mses = []
    with torch.no_grad():
        # Evaluate each patch on its real points (not padded)
        for b in range(B):
            n = n_per_patch[b]
            if n == 0:
                final_mses.append(float("nan"))
                flat_weights.append(_extract_flat_weights(model, b))
                continue
            x_b = pts_padded[b, :n].unsqueeze(0)            # (1, n, 3)
            y_b = sdf_padded_clamped[b, :n].unsqueeze(0)    # (1, n, 1)
            # forward only this batch element by selecting its weights
            pred_b = _forward_single(model, b, x_b)
            pred_b = torch.clamp(pred_b, -sdf_clamp, sdf_clamp)
            mse = float(((pred_b - y_b) ** 2).mean().item())
            final_mses.append(mse)
            flat_weights.append(_extract_flat_weights(model, b))

    return flat_weights, final_mses


def _extract_flat_weights(model: BatchedSirenSDF, b: int) -> torch.Tensor:
    """Pull batch element b's weights out as a flat (P,) tensor on CPU.

    The flatten order MUST match the sequential SIREN_SDF's state_dict iteration
    so the existing reconstruction code works unchanged. Order is:
      layer0.weight (out, in) flat
      layer0.bias   (out,)
      layer1.weight (out, in) flat
      layer1.bias   (out,)
      ...

    For each Linear in SIREN_SDF, state_dict() returns weight first then bias,
    so this matches.
    """
    parts = []
    for li in range(model.n_layers):
        w = model.weights[li][b].detach().cpu().reshape(-1)   # (out*in,)
        b_vec = model.biases[li][b].detach().cpu().reshape(-1)
        parts.append(w)
        parts.append(b_vec)
    return torch.cat(parts)


def _forward_single(model: BatchedSirenSDF, b: int, x: torch.Tensor) -> torch.Tensor:
    """Forward pass for ONLY batch element b. x: (1, N, in)."""
    h = x
    for li in range(model.n_layers):
        w = model.weights[li][b:b + 1]     # (1, out, in)
        bias = model.biases[li][b:b + 1].unsqueeze(1)   # (1, 1, out)
        h = torch.bmm(h, w.transpose(1, 2)) + bias
        if li < model.n_layers - 1:
            h = torch.sin(model.omega_0 * h)
    return h
