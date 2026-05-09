"""DDPM + DDIM for phase7 (multi-view conditioning).

Identical schedule to phase6. Only difference: the model signature is
    model(x_t, t, view_tokens, view_mask)
where view_tokens has shape (B, K_max, view_token_dim) and view_mask is
(B, K_max) with 1s for valid views and 0s for padding.

For classifier-free guidance, we provide an "unconditioned" view_mask of
all zeros — the cross-attention will then attend to nothing (or fall back
to default modulation), producing a prior-only x_0 estimate.
"""
from __future__ import annotations

import math
import torch


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(num_steps + 1).float() / num_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    return torch.clamp(alpha_bar, min=1e-9, max=1.0)


class DiffusionSchedule:
    def __init__(self, num_train_timesteps: int = 500,
                 schedule: str = "cosine", device: str = "cuda"):
        self.T = num_train_timesteps
        if schedule == "cosine":
            ab = cosine_alpha_bar(num_train_timesteps)
        else:
            raise ValueError(f"unsupported schedule {schedule}")
        self.alpha_bar = ab[1:].to(device)
        self.device = device

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        a = self.alpha_bar[t]
        while a.dim() < x0.dim():
            a = a.unsqueeze(-1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def ddim_sample(self, model, shape, n_inference_steps: int,
                    view_tokens, view_mask,
                    view_tokens_uncond=None, view_mask_uncond=None,
                    guidance_scale: float = 1.0,
                    device: str = "cuda") -> torch.Tensor:
        """Variable-K conditioning version of DDIM sampling."""
        skip = self.T // n_inference_steps
        ts = list(range(0, self.T, skip))[::-1]
        ts_next = ts[1:] + [-1]

        x = torch.randn(shape, device=device)
        for t, t_next in zip(ts, ts_next):
            t_b = torch.full((shape[0],), t, dtype=torch.long, device=device)
            a_t = self.alpha_bar[t]
            a_next = (torch.tensor(1.0, device=device)
                      if t_next < 0 else self.alpha_bar[t_next])

            if guidance_scale != 1.0 and view_tokens_uncond is not None:
                x0_cond = model(x, t_b, view_tokens, view_mask)
                x0_uncond = model(x, t_b, view_tokens_uncond, view_mask_uncond)
                x0_hat = x0_uncond + guidance_scale * (x0_cond - x0_uncond)
            else:
                x0_hat = model(x, t_b, view_tokens, view_mask)

            eps_hat = (x - a_t.sqrt() * x0_hat) / (1 - a_t).sqrt().clamp_min(1e-8)
            x = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps_hat
        return x
