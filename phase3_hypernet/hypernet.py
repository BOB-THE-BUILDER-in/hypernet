"""
Per-layer hypernetwork.

Input:  z (B, latent_dim)
Output: dict mapping each SIREN parameter group name -> delta tensor of that
        group's shape.

Final SIREN weights = anchor + delta.

Architecture:
  trunk: latent -> trunk_hidden (shared MLP)
  for each parameter group:
    head: trunk_hidden -> param_numel (separate MLP, small-init final layer)
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn


class HypernetHead(nn.Module):
    """Per-parameter-group MLP head."""
    def __init__(self, in_dim: int, hidden: int, layers: int, out_dim: int,
                 final_init_scale: float = 1e-3):
        super().__init__()
        mlp = []
        d = in_dim
        for _ in range(layers - 1):
            mlp += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        mlp += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*mlp)

        # small-init final linear so head outputs ~0 initially
        # (so SIREN starts at anchor, not random)
        with torch.no_grad():
            self.net[-1].weight.mul_(final_init_scale)
            self.net[-1].bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Hypernet(nn.Module):
    """Per-layer hypernetwork mapping latent z -> SIREN weight delta dict."""

    def __init__(self,
                 latent_dim: int,
                 param_shapes: Mapping[str, torch.Size],
                 trunk_hidden: int = 512, trunk_layers: int = 3,
                 head_hidden: int = 256, head_layers: int = 3,
                 head_final_init_scale: float = 1e-3):
        super().__init__()
        self.latent_dim = latent_dim
        self.param_shapes = dict(param_shapes)

        # shared trunk
        trunk = []
        d = latent_dim
        for _ in range(trunk_layers - 1):
            trunk += [nn.Linear(d, trunk_hidden), nn.GELU()]
            d = trunk_hidden
        trunk += [nn.Linear(d, trunk_hidden), nn.GELU()]
        self.trunk = nn.Sequential(*trunk)

        # per-parameter heads
        self.heads = nn.ModuleDict()
        for name, shape in param_shapes.items():
            numel = int(torch.tensor(list(shape)).prod().item())
            # name has dots which ModuleDict doesn't like — replace with underscores
            key = name.replace(".", "__")
            self.heads[key] = HypernetHead(
                in_dim=trunk_hidden, hidden=head_hidden,
                layers=head_layers, out_dim=numel,
                final_init_scale=head_final_init_scale,
            )

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """z: (B, latent_dim) -> dict of (B, *param_shape) deltas."""
        h = self.trunk(z)                      # (B, trunk_hidden)
        out = {}
        for name, shape in self.param_shapes.items():
            key = name.replace(".", "__")
            flat = self.heads[key](h)          # (B, numel)
            out[name] = flat.reshape(z.shape[0], *shape)
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LatentBank(nn.Module):
    """Learnable per-shape latent codes."""
    def __init__(self, n_shapes: int, latent_dim: int):
        super().__init__()
        # init small so initial output ~ anchor + ~0
        self.z = nn.Parameter(torch.randn(n_shapes, latent_dim) * 0.01)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.z[idx]
