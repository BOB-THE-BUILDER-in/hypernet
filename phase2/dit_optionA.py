"""
Phase 2 DiT — small adaptive-LayerNorm transformer for rectified flow.

Architecture (Option A — one token per cell):
  - Input: x of shape (B, 512, 3329)  standardized patch-SIREN weights, one cell per token
  - Time embedding: sinusoidal -> MLP -> (B, d_model)
  - Per-token projection: 3329 -> d_model
  - Add learned 3D positional embedding (cell index → d_model)
  - N AdaLN-Zero DiT blocks (self-attention + MLP, conditioned on time)
  - Output projection: d_model -> 3329
  - Output: predicted velocity v_pred of shape (B, 512, 3329)

Difference from prior chunked version:
  - 8x fewer tokens (512 instead of 4096)
  - 8x larger token dim (3329 instead of 417)
  - Tokens have semantic identity ("this cell's full SIREN")
  - Position embedding indexes cells in the 8x8x8 grid only (no chunk index)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------- time embedding

def sinusoidal_time_embedding(t: torch.Tensor, dim: int,
                              max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal time embedding for continuous t in [0, 1]."""
    t_scaled = t.float() * 100.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t_scaled[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeEmbedder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_time_embedding(t, self.d_model)
        return self.mlp(emb)


# --------------------------------------------------------------- positional emb

class PosCellEmbedder(nn.Module):
    """Learned 3D positional embedding for tokens indexed by (i, j, k).

    Each token represents one cell's full flattened SIREN weights. Position
    is just (cell_i, cell_j, cell_k) in the 8x8x8 grid.

    PE(cell c with index (i,j,k)) = E_i[i] + E_j[j] + E_k[k]

    Returns a tensor of shape (n_cells, d_model) ordered by cartesian (i,j,k).
    """
    def __init__(self, grid_res: int, d_model: int):
        super().__init__()
        self.grid_res = grid_res
        self.E_i = nn.Embedding(grid_res, d_model)
        self.E_j = nn.Embedding(grid_res, d_model)
        self.E_k = nn.Embedding(grid_res, d_model)
        nn.init.normal_(self.E_i.weight, std=0.02)
        nn.init.normal_(self.E_j.weight, std=0.02)
        nn.init.normal_(self.E_k.weight, std=0.02)

    def forward(self, device) -> torch.Tensor:
        n = self.grid_res
        ii = torch.arange(n, device=device)
        ijk = torch.cartesian_prod(ii, ii, ii)              # (n^3, 3)
        return (self.E_i(ijk[:, 0]) + self.E_j(ijk[:, 1])
                + self.E_k(ijk[:, 2]))


# --------------------------------------------------------------- DiT block

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
             ) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class FlashAttention(nn.Module):
    """Multi-head self-attention using PyTorch's flash SDPA backend."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class DiTBlock(nn.Module):
    """AdaLN-Zero DiT block: self-attention + MLP, conditioned on time embedding."""
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = FlashAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift1, scale1)
        attn_out = self.attn(h)
        x = x + gate1.unsqueeze(1) * attn_out
        h = modulate(self.norm2(x), shift2, scale2)
        x = x + gate2.unsqueeze(1) * self.mlp(h)
        return x


# --------------------------------------------------------------- final layer

class FinalLayer(nn.Module):
    """Output projection with AdaLN modulation, matches DiT recipe."""
    def __init__(self, d_model: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.proj = nn.Linear(d_model, out_dim)
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln(c).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.proj(x)


# --------------------------------------------------------------- DiT

class GridDiT(nn.Module):
    """DiT operating on (B, n_tokens, token_in_dim) sequences.

    Option A: n_tokens = n_cells = 512, token_in_dim = 3329.
    Each token = one cell's full flattened patch-SIREN weights.
    Positional embedding uses cell (i,j,k) index only.

    The n_chunks parameter is kept in the constructor for API compatibility
    with the chunked version; in Option A it's always 1.
    """
    def __init__(self, token_in_dim: int, n_cells: int, n_chunks: int,
                 grid_res: int,
                 d_model: int = 768, n_layers: int = 8, n_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        assert n_chunks == 1, \
            f"Option A expects n_chunks=1 (one token per cell), got {n_chunks}"
        self.token_in_dim = token_in_dim
        self.n_cells = n_cells
        self.n_chunks = n_chunks
        self.n_tokens = n_cells * n_chunks
        self.grid_res = grid_res
        self.d_model = d_model

        self.in_proj = nn.Linear(token_in_dim, d_model)
        self.pos_emb = PosCellEmbedder(grid_res, d_model)
        self.t_emb = TimeEmbedder(d_model)

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        self.final = FinalLayer(d_model, token_in_dim)

        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (B, n_tokens, token_in_dim)
        t: (B,) in [0, 1]
        returns v_pred of same shape as x.
        """
        h = self.in_proj(x)                              # (B, n_tokens, d_model)
        pe = self.pos_emb(x.device)                      # (n_tokens, d_model)
        h = h + pe.unsqueeze(0)
        c = self.t_emb(t)                                # (B, d_model)

        for blk in self.blocks:
            h = blk(h, c)

        v = self.final(h, c)                             # (B, n_tokens, token_in_dim)
        return v
