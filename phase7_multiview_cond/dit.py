"""Phase7 DiT: weight-space denoiser with multi-view cross-attention.

Per block:
    weight_tokens -> AdaLN(t) -> SelfAttn -> +residual
                  -> AdaLN(t) -> CrossAttn -> view_tokens (with mask)
                  -> AdaLN(t) -> MLP -> +residual

View token construction:
    view_token[k] = Linear( concat( DINO_feature_k, pose_embed(az_k, el_k) ) )
                  = (B, K_max, d_model)

Padding views are masked out in cross-attention (key_padding_mask).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .poses import encode_pose


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """Self-attn -> cross-attn -> MLP, all with AdaLN-Zero modulation."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_xa = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model), nn.Dropout(dropout),
        )

        # AdaLN-Zero: 9 modulation vectors (3 per sub-block * 3 sub-blocks)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor,
                view_tokens: torch.Tensor, key_padding_mask: torch.Tensor):
        """
        x:                (B, N_tokens, d_model)   weight tokens
        c:                (B, d_model)             timestep embedding
        view_tokens:      (B, K_max, d_model)
        key_padding_mask: (B, K_max)  True = pad (will be ignored)
        """
        mods = self.adaLN(c).chunk(9, dim=-1)
        # add token dim
        mods = [m.unsqueeze(1) for m in mods]
        sh1, sc1, gt1, shx, scx, gtx, sh2, sc2, gt2 = mods

        # 1. self-attention on weight tokens
        h = modulate(self.norm1(x), sh1, sc1)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gt1 * sa_out

        # 2. cross-attention from weight tokens to view tokens
        # If ALL views in a sample are padded (uncond mode), key_padding_mask
        # is all True for that row, which would NaN the softmax. Detect and
        # skip cross-attention for those rows.
        all_padded = key_padding_mask.all(dim=1)               # (B,)
        if all_padded.any():
            # Trick: for rows with all-pad, mark first key as valid (it's
            # zero anyway, contributes nothing meaningful, but keeps softmax
            # well-defined). Then zero out the cross-attn output for those
            # rows downstream.
            kpm = key_padding_mask.clone()
            kpm[all_padded, 0] = False
        else:
            kpm = key_padding_mask
        h = modulate(self.norm_xa(x), shx, scx)
        ca_out, _ = self.cross_attn(h, view_tokens, view_tokens,
                                    key_padding_mask=kpm,
                                    need_weights=False)
        if all_padded.any():
            ca_out = ca_out.clone()
            ca_out[all_padded] = 0.0
        x = x + gtx * ca_out

        # 3. MLP
        h = modulate(self.norm2(x), sh2, sc2)
        x = x + gt2 * self.mlp(h)
        return x


class MultiViewDiT(nn.Module):
    def __init__(self, token_in_dim: int, n_tokens: int,
                 image_feature_dim: int, pose_embed_dim: int,
                 d_model: int, n_layers: int, n_heads: int,
                 mlp_ratio: float, dropout: float):
        super().__init__()
        self.d_model = d_model

        # weight tokens
        self.in_proj = nn.Linear(token_in_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        # timestep
        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model),
        )

        # view token: concat( image_feature, pose_embed ) -> Linear -> d_model
        self.view_proj = nn.Sequential(
            nn.Linear(image_feature_dim + pose_embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # learnable null-pose vector for "image but no pose" mode
        self.null_pose = nn.Parameter(torch.zeros(1, 1, pose_embed_dim))

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])

        # final
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)
        self.final_proj = nn.Linear(d_model, token_in_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def make_view_tokens(self, view_feats: torch.Tensor,
                         view_poses_emb: torch.Tensor) -> torch.Tensor:
        """view_feats: (B, K, 768)   view_poses_emb: (B, K, pose_dim)"""
        cat = torch.cat([view_feats, view_poses_emb], dim=-1)   # (B, K, 768+pose)
        return self.view_proj(cat)                              # (B, K, d_model)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                view_tokens: torch.Tensor, view_mask: torch.Tensor):
        """
        x:           (B, N_tokens, token_in_dim)   noisy weight tokens
        t:           (B,)                          integer timesteps
        view_tokens: (B, K_max, d_model)           prepared by caller
        view_mask:   (B, K_max)                    True = valid view, False = pad
        """
        h = self.in_proj(x) + self.pos_embed
        c = self.t_embed(sinusoidal_timestep_embedding(t, self.d_model))

        # nn.MultiheadAttention's key_padding_mask: True = ignore that key
        kpm = ~view_mask

        for blk in self.blocks:
            h = blk(h, c, view_tokens, kpm)

        sh, sc = self.final_mod(c).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), sh.unsqueeze(1), sc.unsqueeze(1))
        return self.final_proj(h)


def build_dit(cfg) -> MultiViewDiT:
    return MultiViewDiT(
        token_in_dim=cfg.dit.token_in_dim,
        n_tokens=cfg.dit.n_tokens,
        image_feature_dim=cfg.dit.image_feature_dim,
        pose_embed_dim=cfg.dit.pose_embed_dim,
        d_model=cfg.dit.d_model,
        n_layers=cfg.dit.n_layers,
        n_heads=cfg.dit.n_heads,
        mlp_ratio=cfg.dit.mlp_ratio,
        dropout=cfg.dit.dropout,
    )
