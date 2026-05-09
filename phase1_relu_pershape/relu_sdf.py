"""ReLU + Positional Encoding SDF decoder.

Architecture:
    PE(xyz) -> Linear -> ReLU -> [Linear -> ReLU] x N -> Linear -> SDF

PE: NeRF-style log-linear frequencies, sin and cos.
    encoded = [x, y, z, sin(2^0 pi x), cos(2^0 pi x), ..., sin(2^(L-1) pi z), cos(2^(L-1) pi z)]
    out_dim = 3 + 6 * L

Provides:
    ReLU_SDF              standard nn.Module, one shape's MLP
    BatchedReLU_SDF       fits B shapes in parallel; weights have shape (B, *)
    state_dict_for_idx    extract a single shape's state_dict from the batched module
    flatten_state_dict    flatten params -> 1D vector (deterministic ordering)
    unflatten_to_state_dict  inverse of the above
"""
from __future__ import annotations

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import HIDDEN, N_HIDDEN_LAYERS, NUM_FREQUENCIES, PE_OUT_DIM


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies: int = NUM_FREQUENCIES):
        super().__init__()
        self.L = num_frequencies
        # frequencies fixed, no parameters
        self.register_buffer(
            "freqs", 2.0 ** torch.arange(num_frequencies).float() * math.pi
        )

    @property
    def out_dim(self):
        return 3 + 6 * self.L

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 3)
        scaled = x.unsqueeze(-1) * self.freqs                  # (..., 3, L)
        sins = torch.sin(scaled)
        coss = torch.cos(scaled)
        encoded = torch.cat([sins, coss], dim=-1).flatten(-2)  # (..., 6L)
        return torch.cat([x, encoded], dim=-1)                 # (..., 3 + 6L)


# ---------------------------------------------------------------------------
# Single-shape ReLU+PE decoder
# ---------------------------------------------------------------------------

class ReLU_SDF(nn.Module):
    def __init__(self, hidden: int = HIDDEN,
                 n_hidden_layers: int = N_HIDDEN_LAYERS,
                 num_frequencies: int = NUM_FREQUENCIES):
        super().__init__()
        self.pe = PositionalEncoding(num_frequencies)
        layers = [nn.Linear(self.pe.out_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.pe(x)).squeeze(-1)


def make_relu_sdf(device: str) -> ReLU_SDF:
    return ReLU_SDF().to(device)


# ---------------------------------------------------------------------------
# Batched ReLU+PE decoder — fits B shapes simultaneously
#
# Each Linear's weight is (B, out, in) and bias is (B, out). For a query of
# shape (B, N, in) we do `torch.einsum("boi,bni->bno", W, x)`.
# Same idea as phase1_pershape's BatchedSirenSDF but with ReLU.
# ---------------------------------------------------------------------------

class BatchedLinear(nn.Module):
    def __init__(self, batch: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(batch, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(batch, out_features))

        # Kaiming uniform — same as nn.Linear's default for ReLU
        with torch.no_grad():
            for b in range(batch):
                nn.init.kaiming_uniform_(self.weight[b], a=math.sqrt(5))
            fan_in = in_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in)  W: (B, out, in)  bias: (B, out)
        out = torch.einsum("boi,bni->bno", self.weight, x) + self.bias.unsqueeze(1)
        return out


class BatchedReLU_SDF(nn.Module):
    """B independent ReLU+PE MLPs, fit in parallel."""

    def __init__(self, batch: int,
                 hidden: int = HIDDEN,
                 n_hidden_layers: int = N_HIDDEN_LAYERS,
                 num_frequencies: int = NUM_FREQUENCIES):
        super().__init__()
        self.batch = batch
        self.pe = PositionalEncoding(num_frequencies)

        layers = []
        layers.append(BatchedLinear(batch, self.pe.out_dim, hidden))
        for _ in range(n_hidden_layers):
            layers.append(BatchedLinear(batch, hidden, hidden))
        layers.append(BatchedLinear(batch, hidden, 1))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 3) — the same query points or different per-shape
        h = self.pe(x)                  # (B, N, pe_out)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = F.relu(h, inplace=True)
        return h.squeeze(-1)            # (B, N)

    # ---- anchor warm-start ----
    def load_anchor_state(self, anchor_sd: OrderedDict):
        """Copy one (non-batched) ReLU_SDF state_dict into all B slots."""
        # Sequential = [Linear, ReLU, Linear, ReLU, ..., Linear]
        # Linear indices: 0, 2, 4, ..., 2*n_hidden + 2
        src_linear_idx = list(range(0, 2 * (len(self.layers) - 1) + 1, 2))
        assert len(src_linear_idx) == len(self.layers), (
            f"layer-count mismatch: src={len(src_linear_idx)} dst={len(self.layers)}"
        )

        with torch.no_grad():
            for src_i, dst in zip(src_linear_idx, self.layers):
                W = anchor_sd[f"net.{src_i}.weight"]    # (out, in)
                b = anchor_sd[f"net.{src_i}.bias"]      # (out,)
                for k in range(self.batch):
                    dst.weight[k].copy_(W)
                    dst.bias[k].copy_(b)

    def state_dict_for_idx(self, idx: int) -> OrderedDict:
        """Extract one shape's weights as a regular ReLU_SDF state_dict.

        The returned dict has keys 'net.{i}.weight' and 'net.{i}.bias' for the
        Linear layers (i=0,2,4,...). The PE buffer 'pe.freqs' is NOT included
        here — when loading into a ReLU_SDF, use `model.load_state_dict(sd,
        strict=False)` OR fill the buffer separately. Keeping it out makes the
        state_dict purely a parameter container, matching how flatten/unflatten
        operate.
        """
        sd = OrderedDict()
        seq_idx = 0
        for dst in self.layers:
            sd[f"net.{seq_idx}.weight"] = dst.weight[idx].detach().clone().cpu()
            sd[f"net.{seq_idx}.bias"] = dst.bias[idx].detach().clone().cpu()
            seq_idx += 2  # skip the ReLU between Linears
        return sd


# ---------------------------------------------------------------------------
# Flatten / unflatten — operate ONLY on parameters, not buffers
#
# A ReLU_SDF's state_dict() includes the PE buffer 'pe.freqs' (6 floats).
# Buffers are derived constants, not parameters — flattening must skip them.
# Total parameter count: PE_OUT_DIM*HIDDEN + HIDDEN  +  n_hidden*(HIDDEN^2 + HIDDEN)  +  HIDDEN+1
# Default config: 39*128+128 + 3*(128*128+128) + 128+1 = 54,785
# ---------------------------------------------------------------------------

def _is_param_key(k: str) -> bool:
    """True if state_dict key refers to a learnable parameter (not a buffer).

    The only buffer in this architecture is 'pe.freqs'.
    """
    return not k.endswith(".freqs")


def flatten_state_dict(sd: OrderedDict) -> torch.Tensor:
    """Concatenate every parameter tensor into one 1-D vector.

    Buffers (PE freqs) are skipped — they are constants reproduced by every
    fresh PositionalEncoding instance.
    """
    return torch.cat([v.flatten() for k, v in sd.items() if _is_param_key(k)])


def unflatten_to_state_dict(flat: torch.Tensor, template_sd: OrderedDict
                            ) -> OrderedDict:
    """Inverse of `flatten_state_dict`.

    `template_sd` provides the keys, shapes, and any buffer values to carry
    through unchanged. Only parameter slots are filled from `flat`.
    """
    out = OrderedDict()
    offset = 0
    for k, v in template_sd.items():
        if not _is_param_key(k):
            # buffer (e.g. 'pe.freqs') — keep template value as-is
            out[k] = v.clone()
            continue
        n = v.numel()
        if offset + n > flat.numel():
            raise RuntimeError(
                f"unflatten ran out of values at key '{k}': "
                f"need {n}, have {flat.numel() - offset} remaining"
            )
        out[k] = flat[offset:offset + n].view_as(v)
        offset += n
    if offset != flat.numel():
        raise RuntimeError(
            f"flat size {flat.numel()} != template parameter total {offset}. "
            f"Either the architecture changed, or a non-buffer key was misclassified."
        )
    return out
