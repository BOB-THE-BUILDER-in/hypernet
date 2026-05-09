"""
Phase 2 DiT — operates on per-shape SIREN tokenized weights.

Architecture:
  - Input: x of shape (B, 8, 3128)  standardized SIREN weights as 8 tokens
  - Time embedding: sinusoidal -> MLP -> (B, d_model)
  - Per-token projection: 3128 -> d_model (768)
  - Add learned 1D positional embedding (token index 0..7 -> d_model)
  - N AdaLN-Zero DiT blocks (self-attention + MLP, conditioned on time)
  - Output projection: d_model -> 3128
  - Output: predicted x_0 of shape (B, 8, 3128)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------- time embedding

def sinusoidal_time_embedding(t: torch.Tensor, dim: int,
                              max_period: float = 10000.0) -> torch.Tensor:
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

class TokenPosEmbedder(nn.Module):
    """1D learned positional embedding for n_tokens tokens."""
    def __init__(self, n_tokens: int, d_model: int):
        super().__init__()
        self.E = nn.Embedding(n_tokens, d_model)
        nn.init.normal_(self.E.weight, std=0.02)

    def forward(self, n_tokens: int, device) -> torch.Tensor:
        idx = torch.arange(n_tokens, device=device)
        return self.E(idx)


# --------------------------------------------------------------- DiT block

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
             ) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class FlashAttention(nn.Module):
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


class FinalLayer(nn.Module):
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

class ShapeDiT(nn.Module):
    """DiT for per-shape SIREN weights.

    Input:  (B, n_tokens, token_in_dim) standardized weight tokens
    Output: (B, n_tokens, token_in_dim) predicted x_0
    """
    def __init__(self, token_in_dim: int, n_tokens: int,
                 d_model: int = 768, n_layers: int = 8, n_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.token_in_dim = token_in_dim
        self.n_tokens = n_tokens
        self.d_model = d_model

        self.in_proj = nn.Linear(token_in_dim, d_model)
        self.pos_emb = TokenPosEmbedder(n_tokens, d_model)
        self.t_emb = TimeEmbedder(d_model)

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        self.final = FinalLayer(d_model, token_in_dim)

        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)                                    # (B, N, d_model)
        pe = self.pos_emb(self.n_tokens, x.device)             # (N, d_model)
        h = h + pe.unsqueeze(0)
        c = self.t_emb(t)                                      # (B, d_model)
        for blk in self.blocks:
            h = blk(h, c)
        return self.final(h, c)
