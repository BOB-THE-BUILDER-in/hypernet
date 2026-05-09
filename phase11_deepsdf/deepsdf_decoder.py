"""Shared DeepSDF-style decoder.

Architecture:
    input    = concat(latent_64, PE(xyz))   (103-dim)
    output   = SDF scalar

    Linear(103 -> 256) -> ReLU
    Linear(256 -> 256) -> ReLU       <- skip connection ends here
    [Linear(256 -> 256) -> ReLU] x 2
    Linear(256 -> 1)

The DeepSDF paper uses a skip connection that re-injects the input vector
at the middle layer. We include this — it helps the decoder maintain
sensitivity to the latent code through the network.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import (
    LATENT_DIM, NUM_FREQUENCIES, PE_OUT_DIM,
    DECODER_HIDDEN, DECODER_N_HIDDEN_LAYERS, DECODER_INPUT_DIM,
)


class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies: int = NUM_FREQUENCIES):
        super().__init__()
        self.L = num_frequencies
        self.register_buffer(
            "freqs", 2.0 ** torch.arange(num_frequencies).float() * math.pi
        )

    def forward(self, x):
        # x: (..., 3)
        scaled = x.unsqueeze(-1) * self.freqs                # (..., 3, L)
        sins = torch.sin(scaled)
        coss = torch.cos(scaled)
        encoded = torch.cat([sins, coss], dim=-1).flatten(-2)
        return torch.cat([x, encoded], dim=-1)               # (..., 3 + 6L)


class SharedDecoder(nn.Module):
    """Decoder maps (latent, point) -> SDF.

    Skip connection: the input vector is re-concatenated at the middle layer.
    """

    def __init__(self,
                 latent_dim: int = LATENT_DIM,
                 num_frequencies: int = NUM_FREQUENCIES,
                 hidden: int = DECODER_HIDDEN,
                 n_hidden_layers: int = DECODER_N_HIDDEN_LAYERS):
        super().__init__()
        self.pe = PositionalEncoding(num_frequencies)
        self.input_dim = latent_dim + self.pe.out_dim_simple()  # 64 + 39 = 103

        # First half: input -> hidden
        # Second half: input gets re-concatenated, so layer at skip point
        # takes hidden + input_dim -> hidden.
        # We split layers as evenly as possible.
        n_first = n_hidden_layers // 2

        layers_first = [nn.Linear(self.input_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(n_first - 1):
            layers_first += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        self.net_first = nn.Sequential(*layers_first)

        # at skip, layer takes (hidden + input_dim) and projects back to hidden
        self.skip_linear = nn.Linear(hidden + self.input_dim, hidden)
        self.skip_act = nn.ReLU(inplace=True)

        layers_second = []
        for _ in range(n_hidden_layers - n_first - 1):
            layers_second += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        self.net_second = nn.Sequential(*layers_second)
        self.final = nn.Linear(hidden, 1)

    def forward(self, latent: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """
        latent: (B, latent_dim)        — one per shape in the batch
        points: (B, N, 3)              — N query points per shape
        returns: (B, N)                — SDF per point
        """
        B, N, _ = points.shape
        pe_pts = self.pe(points)                              # (B, N, pe_dim)
        # broadcast latent over N points
        lat_exp = latent.unsqueeze(1).expand(B, N, -1)        # (B, N, latent_dim)
        x = torch.cat([lat_exp, pe_pts], dim=-1)              # (B, N, input_dim)
        h = self.net_first(x)                                 # (B, N, hidden)
        h = torch.cat([h, x], dim=-1)                         # skip
        h = self.skip_act(self.skip_linear(h))
        h = self.net_second(h)
        return self.final(h).squeeze(-1)                      # (B, N)


# small helper: PE.out_dim_simple wasn't defined above; add as method
def _pe_out_dim(self):
    return 3 + 6 * self.L
PositionalEncoding.out_dim_simple = _pe_out_dim


def make_decoder(device: str) -> SharedDecoder:
    return SharedDecoder().to(device)


class ShapeLatents(nn.Module):
    """A learnable table of (n_shapes, latent_dim) latent codes."""

    def __init__(self, n_shapes: int, latent_dim: int = LATENT_DIM,
                 init_std: float = 0.01):
        super().__init__()
        self.codes = nn.Parameter(
            torch.randn(n_shapes, latent_dim) * init_std
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.codes[idx]
