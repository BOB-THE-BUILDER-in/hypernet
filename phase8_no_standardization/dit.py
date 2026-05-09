"""Multi-view cross-attention DiT (same architecture as phase7)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .poses import encode_pose


def sinusoidal_timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio, dropout):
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
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x, c, view_tokens, key_padding_mask):
        mods = self.adaLN(c).chunk(9, dim=-1)
        mods = [m.unsqueeze(1) for m in mods]
        sh1, sc1, gt1, shx, scx, gtx, sh2, sc2, gt2 = mods

        h = modulate(self.norm1(x), sh1, sc1)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gt1 * sa_out

        all_padded = key_padding_mask.all(dim=1)
        if all_padded.any():
            kpm = key_padding_mask.clone()
            kpm[all_padded, 0] = False
        else:
            kpm = key_padding_mask
        h = modulate(self.norm_xa(x), shx, scx)
        ca_out, _ = self.cross_attn(h, view_tokens, view_tokens,
                                    key_padding_mask=kpm, need_weights=False)
        if all_padded.any():
            ca_out = ca_out.clone()
            ca_out[all_padded] = 0.0
        x = x + gtx * ca_out

        h = modulate(self.norm2(x), sh2, sc2)
        x = x + gt2 * self.mlp(h)
        return x


class MultiViewDiT(nn.Module):
    def __init__(self, token_in_dim, n_tokens, image_feature_dim, pose_embed_dim,
                 d_model, n_layers, n_heads, mlp_ratio, dropout):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(token_in_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model),
        )
        self.view_proj = nn.Sequential(
            nn.Linear(image_feature_dim + pose_embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.null_pose = nn.Parameter(torch.zeros(1, 1, pose_embed_dim))
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)
        self.final_proj = nn.Linear(d_model, token_in_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def make_view_tokens(self, view_feats, view_poses_emb):
        cat = torch.cat([view_feats, view_poses_emb], dim=-1)
        return self.view_proj(cat)

    def forward(self, x, t, view_tokens, view_mask):
        h = self.in_proj(x) + self.pos_embed
        c = self.t_embed(sinusoidal_timestep_embedding(t, self.d_model))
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
