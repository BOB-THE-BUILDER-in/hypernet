"""Small image-conditioned DiT for 64-dim DeepSDF latents.

Architecture sketch:
  - input: x_t   (B, latent_dim)   noisy latent at timestep t
  - input: t     (B,)              timestep
  - input: view_tokens (B, K, d_model)  conditioning, K can vary per batch row
  - input: view_mask   (B, K)      bool mask for valid views

  - in_proj:   (B, latent_dim) -> (B, d_model)  treat as 1 token
  - blocks: AdaLN -> self-attn (1 token, no-op) -> cross-attn(views) -> MLP
  - out_proj: (B, d_model) -> (B, latent_dim)

We keep the "1 token" framing so the cross-attention machinery from phase 7
maps cleanly. The self-attention with only 1 token is essentially a noop
identity, but it's there to keep DiT-block structure standard.

Total params: ~10M (vs 132M for phase 7).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, x, c, view_tokens, view_kpm):
        # x: (B, 1, d_model)   c: (B, d_model)
        mods = self.adaLN(c).chunk(9, dim=-1)
        mods = [m.unsqueeze(1) for m in mods]
        sh1, sc1, gt1, shx, scx, gtx, sh2, sc2, gt2 = mods

        # self-attn (with 1 token this is essentially identity, but we keep
        # the structure for parity with phase7-style DiT)
        h = modulate(self.norm1(x), sh1, sc1)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gt1 * sa_out

        # cross-attn to views
        all_padded = view_kpm.all(dim=1)
        if all_padded.any():
            kpm = view_kpm.clone()
            kpm[all_padded, 0] = False
        else:
            kpm = view_kpm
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


class LatentDiT(nn.Module):
    def __init__(self, latent_dim, d_model, n_layers, n_heads, mlp_ratio,
                 dropout, image_feature_dim, pose_embed_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model

        self.in_proj = nn.Linear(latent_dim, d_model)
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
        self.final_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def make_view_tokens(self, view_feats, view_poses_emb):
        """view_feats: (B, K, image_feat_dim)
           view_poses_emb: (B, K, pose_embed_dim)
           returns: (B, K, d_model)
        """
        cat = torch.cat([view_feats, view_poses_emb], dim=-1)
        return self.view_proj(cat)

    def forward(self, x, t, view_tokens, view_mask):
        """x: (B, latent_dim)   t: (B,)
           view_tokens: (B, K, d_model)   view_mask: (B, K) bool
           returns: (B, latent_dim)  predicted x_0
        """
        h = self.in_proj(x).unsqueeze(1)                    # (B, 1, d_model)
        c = self.t_embed(sinusoidal_timestep_embedding(t, self.d_model))
        kpm = ~view_mask
        for blk in self.blocks:
            h = blk(h, c, view_tokens, kpm)
        sh, sc = self.final_mod(c).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), sh.unsqueeze(1), sc.unsqueeze(1))
        out = self.final_proj(h).squeeze(1)                  # (B, latent_dim)
        return out


def build_dit(cfg) -> LatentDiT:
    return LatentDiT(
        latent_dim=cfg.dit.latent_dim,
        d_model=cfg.dit.d_model,
        n_layers=cfg.dit.n_layers,
        n_heads=cfg.dit.n_heads,
        mlp_ratio=cfg.dit.mlp_ratio,
        dropout=cfg.dit.dropout,
        image_feature_dim=cfg.dit.image_feature_dim,
        pose_embed_dim=cfg.dit.pose_embed_dim,
    )
