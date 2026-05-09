"""Per-shape SIREN model factory (h=90, 4 hidden layers, omega_0=30).

Reuses the SIREN_SDF class from phase1 (same architecture, same naming
convention), just at larger hidden dim.

State dict keys (same as patch-SIREN, identical structure):
  net.0.linear.weight: (90, 3)
  net.0.linear.bias:   (90,)
  net.1.linear.weight: (90, 90)
  net.1.linear.bias:   (90,)
  net.2.linear.weight: (90, 90)
  net.2.linear.bias:   (90,)
  net.3.linear.weight: (90, 90)
  net.3.linear.bias:   (90,)
  final.weight:        (1, 90)
  final.bias:          (1,)

Total: 4*(90*90 + 90) + 90*3 + 90 + 90 + 1 = 25,021 params per shape.
"""
from __future__ import annotations

import sys
import torch.nn as nn

# Reuse the existing SIREN_SDF class
sys.path.insert(0, "/workspace/hypernet")
from phase0.siren_sdf import SIREN_SDF  # noqa: E402

from .configs import CFG


def make_shape_siren(device: str) -> nn.Module:
    """Build a fresh per-shape SIREN with the locked spec."""
    return SIREN_SDF(
        in_features=CFG.siren.in_features,
        hidden_features=CFG.siren.hidden_features,
        hidden_layers=CFG.siren.hidden_layers,
        omega_0=CFG.siren.omega_0,
    ).to(device)


def flatten_state_dict(state_dict: dict) -> "torch.Tensor":
    """Flatten a SIREN state_dict into a 1D tensor.

    Order MUST match unflatten_to_state_dict below: by sorted layer index
    using the SIREN naming convention (net.0..net.3 first, then final).
    """
    import torch
    parts = []
    weight_keys = sorted(
        [k for k in state_dict if k.endswith(".weight")],
        key=_layer_idx,
    )
    bias_keys = sorted(
        [k for k in state_dict if k.endswith(".bias")],
        key=_layer_idx,
    )
    for wk, bk in zip(weight_keys, bias_keys):
        parts.append(state_dict[wk].detach().cpu().reshape(-1))
        parts.append(state_dict[bk].detach().cpu().reshape(-1))
    return torch.cat(parts)


def unflatten_to_state_dict(flat: "torch.Tensor", ref_state_dict: dict) -> dict:
    """Inverse of flatten_state_dict. Returns a state_dict with the same keys
    and shapes as ref_state_dict, populated from the flat tensor."""
    import torch
    weight_keys = sorted(
        [k for k in ref_state_dict if k.endswith(".weight")],
        key=_layer_idx,
    )
    bias_keys = sorted(
        [k for k in ref_state_dict if k.endswith(".bias")],
        key=_layer_idx,
    )
    out = {}
    cursor = 0
    for wk, bk in zip(weight_keys, bias_keys):
        wshape = ref_state_dict[wk].shape
        bshape = ref_state_dict[bk].shape
        wn, bn = wshape.numel(), bshape.numel()
        out[wk] = flat[cursor:cursor + wn].reshape(wshape).to(ref_state_dict[wk].device)
        cursor += wn
        out[bk] = flat[cursor:cursor + bn].reshape(bshape).to(ref_state_dict[bk].device)
        cursor += bn
    assert cursor == flat.numel(), f"size mismatch: {cursor} vs {flat.numel()}"
    return out


def _layer_idx(key: str) -> int:
    """Sort key for SIREN_SDF naming: net.0..net.3 by index, then final last."""
    if key.startswith("net."):
        return int(key.split(".")[1])
    elif key.startswith("final"):
        return 10**9
    else:
        raise ValueError(f"unexpected key: {key}")
