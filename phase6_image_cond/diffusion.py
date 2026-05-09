"""DDPM noise schedule + DDIM sampler for phase6.

Same recipe as phase2:
  - cosine alpha_bar schedule (Nichol & Dhariwal 2021)
  - T = 500 timesteps
  - model predicts x_0 (denoised data) directly
  - DDIM sampler for inference

Forward:
    x_t = sqrt(a_t) * x_0 + sqrt(1 - a_t) * noise

Training target:
    loss = MSE(model(x_t, t, cond), x_0)

Inference (DDIM):
    eps_hat = (x_t - sqrt(a_t) * x_0_hat) / sqrt(1 - a_t)
    x_s = sqrt(a_s) * x_0_hat + sqrt(1 - a_s) * eps_hat
"""
from __future__ import annotations

import math
import torch


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine alpha_bar schedule. Returns alpha_bar of shape (num_steps + 1,)."""
    t = torch.arange(num_steps + 1).float() / num_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    alpha_bar = torch.clamp(alpha_bar, min=1e-9, max=1.0)
    return alpha_bar


class DiffusionSchedule:
    """Stores alpha_bar values and provides q_sample + DDIM step."""

    def __init__(self, num_train_timesteps: int = 500,
                 schedule: str = "cosine", device: str = "cuda"):
        self.T = num_train_timesteps
        if schedule == "cosine":
            ab = cosine_alpha_bar(num_train_timesteps)
        else:
            raise ValueError(f"unsupported schedule {schedule}")
        # ab[i] = alpha_bar at end of step i, with ab[0] = 1.0
        # Use ab[1:] indexed 0..T-1 as alpha_bar at "timestep i"
        self.alpha_bar = ab[1:].to(device)             # (T,)
        self.device = device

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        """Forward noising. t: (B,) integer timesteps in [0, T-1]."""
        a = self.alpha_bar[t]                           # (B,)
        # broadcast over remaining dims
        while a.dim() < x0.dim():
            a = a.unsqueeze(-1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def ddim_sample(self, model, shape, n_inference_steps: int,
                    cond=None, cond_uncond=None, guidance_scale: float = 1.0,
                    device: str = "cuda") -> torch.Tensor:
        """DDIM with optional classifier-free guidance.

        cond:        the actual conditioning input (image features)
        cond_uncond: the "null" conditioning (e.g. zero vector). If provided
                     and guidance_scale != 1.0, do CFG.
        """
        assert self.T % n_inference_steps == 0 or n_inference_steps == self.T, (
            "n_inference_steps should divide T cleanly for simplicity"
        )
        # subset of timesteps, descending
        skip = self.T // n_inference_steps
        ts = list(range(0, self.T, skip))[::-1]         # e.g. T=500, n=50 -> [490, 480, ...]
        ts_next = ts[1:] + [-1]                          # what we step toward; -1 means a=1.0

        x = torch.randn(shape, device=device)

        for t, t_next in zip(ts, ts_next):
            t_b = torch.full((shape[0],), t, dtype=torch.long, device=device)
            a_t = self.alpha_bar[t]
            if t_next < 0:
                a_next = torch.tensor(1.0, device=device)
            else:
                a_next = self.alpha_bar[t_next]

            if guidance_scale != 1.0 and cond_uncond is not None:
                # classifier-free guidance: run twice, blend
                x0_cond = model(x, t_b, cond)
                x0_uncond = model(x, t_b, cond_uncond)
                x0_hat = x0_uncond + guidance_scale * (x0_cond - x0_uncond)
            else:
                x0_hat = model(x, t_b, cond)

            # implied epsilon and DDIM step
            eps_hat = (x - a_t.sqrt() * x0_hat) / (1 - a_t).sqrt().clamp_min(1e-8)
            x = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps_hat

        return x
