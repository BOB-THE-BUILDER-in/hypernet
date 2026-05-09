"""DDPM noise schedule and DDIM sampler. Supports eps and x_0 prediction targets."""
from __future__ import annotations

import math
import torch


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
    f = f / f[0]
    alpha_bar = f[1:]
    alpha_bar = alpha_bar.clamp(min=1e-6, max=0.9999).float()
    return alpha_bar


class DiffusionSchedule:
    def __init__(self, num_train_timesteps: int = 500, device: str = "cuda"):
        self.T = num_train_timesteps
        self.alpha_bar = cosine_alpha_bar(num_train_timesteps).to(device)
        self.device = device

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_0)
        a = self.alpha_bar[t]
        for _ in range(x_0.dim() - 1):
            a = a.unsqueeze(-1)
        x_t = a.sqrt() * x_0 + (1 - a).sqrt() * noise
        return x_t, noise

    def t_to_normalized(self, t: torch.Tensor) -> torch.Tensor:
        return t.float() / max(self.T - 1, 1)

    @torch.no_grad()
    def ddim_sample(self, model, shape: tuple, num_inference_steps: int,
                    device: str, prediction_target: str = "x_0") -> torch.Tensor:
        """DDIM sampling. prediction_target tells us how to interpret model output.

        For prediction_target="eps":  model(x_t, t) returns predicted noise
        For prediction_target="x_0":  model(x_t, t) returns predicted clean data
        Both produce the same DDIM update internally.
        """
        step_indices = torch.linspace(self.T - 1, 0, num_inference_steps + 1,
                                      dtype=torch.long, device=device)
        x = torch.randn(shape, device=device)
        for i in range(num_inference_steps):
            t_now = step_indices[i].item()
            t_next = step_indices[i + 1].item()
            t_now_b = torch.full((shape[0],), t_now, device=device, dtype=torch.long)
            t_norm = self.t_to_normalized(t_now_b)

            pred = model(x, t_norm)

            a_now = self.alpha_bar[t_now]
            a_next = self.alpha_bar[t_next]
            sqrt_a_now = a_now.sqrt()
            sqrt_one_minus_a_now = (1 - a_now).sqrt()
            sqrt_a_next = a_next.sqrt()
            sqrt_one_minus_a_next = (1 - a_next).sqrt()

            if prediction_target == "eps":
                # pred IS noise estimate; derive x_0 from it
                eps = pred
                x_0_pred = (x - sqrt_one_minus_a_now * eps) / sqrt_a_now.clamp(min=1e-6)
            elif prediction_target == "x_0":
                x_0_pred = pred
                eps = (x - sqrt_a_now * x_0_pred) / sqrt_one_minus_a_now.clamp(min=1e-6)
            else:
                raise ValueError(f"unknown prediction_target: {prediction_target}")

            # DDIM deterministic step
            x = sqrt_a_next * x_0_pred + sqrt_one_minus_a_next * eps

        return x
