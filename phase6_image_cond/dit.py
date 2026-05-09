"""Image-conditioned weight-space DiT for phase6.

Mirrors the phase2 unconditional DiT but with image-feature conditioning
through AdaLN-Zero. The image feature (DINOv2 CLS, 768d) is projected to
d_model and added to the timestep embedding before computing modulation
shifts/scales/gates.

Forward:
    x:       (B, N_TOKENS, TOKEN_DIM)   noisy weight chunks
    t:       (B,)                       integer timesteps
    cond:    (B, IMAGE_FEATURE_DIM)     DINOv2 features (or zero for uncond)
returns:
    x0_hat:  (B, N_TOKENS, TOKEN_DIM)   denoised prediction

Pre/post:
    DiT works on standardized, tokenized weights. The dataset / sampler
    handles flat<->tokens and normalize<->denormalize.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep embeddings, shape (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
             ) -> torch.Tensor:
    """AdaLN modulation: x * (1 + scale) + shift.  shift/scale: (B, 1, d)"""
    return x * (1 + scale) + shift


# ---------------------------------------------------------------------------
# DiT block with AdaLN-Zero
# ---------------------------------------------------------------------------

class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        # AdaLN-Zero: produces 6 modulation vectors per token
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model)
        )
        # zero-init the final linear so block starts as identity
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # c: (B, d_model)
        mod = self.adaLN_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            mod.chunk(6, dim=-1)
        # add token dim
        shift_msa = shift_msa.unsqueeze(1)
        scale_msa = scale_msa.unsqueeze(1)
        gate_msa = gate_msa.unsqueeze(1)
        shift_mlp = shift_mlp.unsqueeze(1)
        scale_mlp = scale_mlp.unsqueeze(1)
        gate_mlp = gate_mlp.unsqueeze(1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa * attn_out

        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(h)
        return x


# ---------------------------------------------------------------------------
# the DiT
# ---------------------------------------------------------------------------

class WeightSpaceDiT(nn.Module):
    def __init__(self,
                 token_in_dim: int,
                 n_tokens: int,
                 image_feature_dim: int,
                 d_model: int = 768,
                 n_layers: int = 8,
                 n_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        super().__init__()
        self.token_in_dim = token_in_dim
        self.n_tokens = n_tokens
        self.d_model = d_model

        # token embedding & positional
        self.in_proj = nn.Linear(token_in_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        # timestep embedding -> d_model
        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.t_embed_dim = d_model

        # image-feature projection -> d_model
        self.cond_proj = nn.Sequential(
            nn.Linear(image_feature_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # blocks
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])

        # final layer: AdaLN + Linear (also zero-init the modulation)
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False,
                                       eps=1e-6)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model)
        )
        nn.init.zeros_(self.final_modulation[1].weight)
        nn.init.zeros_(self.final_modulation[1].bias)
        self.final_proj = nn.Linear(d_model, token_in_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        # x: (B, N, token_in_dim)
        # t: (B,)
        # cond: (B, image_feature_dim)
        B = x.shape[0]
        h = self.in_proj(x) + self.pos_embed                  # (B, N, d_model)

        t_emb = sinusoidal_timestep_embedding(t, self.d_model)
        t_emb = self.t_embed(t_emb)                            # (B, d_model)
        cond_emb = self.cond_proj(cond)                        # (B, d_model)
        c = t_emb + cond_emb                                   # (B, d_model)

        for blk in self.blocks:
            h = blk(h, c)

        # final modulated output
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift.unsqueeze(1), scale.unsqueeze(1))
        return self.final_proj(h)                              # (B, N, token_in_dim)


def build_dit(cfg) -> WeightSpaceDiT:
    return WeightSpaceDiT(
        token_in_dim=cfg.dit.token_in_dim,
        n_tokens=cfg.dit.n_tokens,
        image_feature_dim=cfg.dit.image_feature_dim,
        d_model=cfg.dit.d_model,
        n_layers=cfg.dit.n_layers,
        n_heads=cfg.dit.n_heads,
        mlp_ratio=cfg.dit.mlp_ratio,
        dropout=cfg.dit.dropout,
    )
