"""Simple MLP autoencoder for weight vectors.

Input: 54,785-dim weight vector.
Latent: configurable, default 128.
Output: 54,785-dim reconstruction.

We encode the RESIDUAL from the dataset mean. The mean weight vector is
stored as a buffer and added back after decoding. This makes the encoder
operate on zero-centered, smaller-magnitude vectors which are easier to
learn.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightAE(nn.Module):
    def __init__(self, weight_dim: int, latent_dim: int,
                 hidden: int, n_hidden: int):
        super().__init__()
        self.weight_dim = weight_dim
        self.latent_dim = latent_dim

        # mean buffer — set after instantiation via .set_mean()
        self.register_buffer("mean", torch.zeros(weight_dim))

        # encoder
        enc = [nn.Linear(weight_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(n_hidden - 1):
            enc += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        enc.append(nn.Linear(hidden, latent_dim))
        self.encoder = nn.Sequential(*enc)

        # decoder
        dec = [nn.Linear(latent_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(n_hidden - 1):
            dec += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        dec.append(nn.Linear(hidden, weight_dim))
        self.decoder = nn.Sequential(*dec)

    def set_mean(self, mean: torch.Tensor):
        self.mean.copy_(mean)

    def encode(self, w: torch.Tensor) -> torch.Tensor:
        return self.encoder(w - self.mean)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) + self.mean

    def forward(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(w)
        w_rec = self.decode(z)
        return w_rec, z


def build_ae(cfg) -> WeightAE:
    return WeightAE(
        weight_dim=cfg.ae.weight_dim,
        latent_dim=cfg.ae.latent_dim,
        hidden=cfg.ae.hidden,
        n_hidden=cfg.ae.n_hidden,
    )
