"""
Diffusion process: DDPM with x0 direct prediction and cosine beta schedule.
Supports Classifier-Free Guidance (CFG).
"""

import math
import torch
import torch.nn as nn
import numpy as np


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from 'Improved Denoising Diffusion Probabilistic Models'."""
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001,
                         beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion(nn.Module):
    """Gaussian diffusion process with x0 direct prediction.

    Key design choices from the design doc:
    - x0 prediction (not epsilon): reconstruct original motion at each step
    - Cosine beta schedule: better for motion data
    - CFG: 10% condition dropout during training, scaled guidance at inference
    """

    def __init__(self, num_timesteps: int = 1000,
                 beta_schedule: str = "cosine",
                 prediction_type: str = "x0",
                 cfg_dropout: float = 0.1,
                 pred_x0_clamp: float | None = 5.0,
                 cosine_s: float = 0.008):
        super().__init__()

        self.num_timesteps = num_timesteps
        self.prediction_type = prediction_type
        self.cfg_dropout = cfg_dropout
        # Symmetric clamp applied to predicted x0 for numerical stability.
        # Set to None to disable. Default 5.0 preserves legacy behaviour; the
        # appropriate range depends on the preprocessing normalisation and
        # should be validated against empirical distribution statistics.
        self.pred_x0_clamp = pred_x0_clamp

        # Compute schedule
        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps, s=cosine_s)
        else:
            betas = linear_beta_schedule(num_timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # Register as buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod",
                             torch.sqrt(1.0 - alphas_cumprod))

        # For posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance",
                             torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer("posterior_mean_coef1",
                             betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2",
                             (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor | None = None) -> torch.Tensor:
        """Forward diffusion: q(x_t | x_0).

        Args:
            x_start: [B, ...] clean data
            t: [B] timestep indices
            noise: optional pre-generated noise

        Returns:
            x_t: [B, ...] noised data
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def predict_x0_from_noise(self, x_t: torch.Tensor, t: torch.Tensor,
                               noise: torch.Tensor) -> torch.Tensor:
        """Recover x_0 from predicted noise."""
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus * noise) / sqrt_alpha.clamp(min=1e-8)

    def q_posterior(self, x_start: torch.Tensor, x_t: torch.Tensor,
                    t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior q(x_{t-1} | x_t, x_0).

        Returns:
            posterior_mean, posterior_log_variance
        """
        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * x_start + coef2 * x_t
        log_var = self._extract(self.posterior_log_variance, t, x_t.shape)
        return mean, log_var

    def p_mean_variance(self, model, x_t: torch.Tensor, t: torch.Tensor,
                        cond: dict, cfg_scale: float = 1.0):
        """Compute p(x_{t-1} | x_t) using the model prediction.

        With CFG: pred = (1 + s) * pred_cond - s * pred_uncond

        Args:
            model: denoiser network
            x_t: [B, T, J, 4] noisy motion
            t: [B] timesteps
            cond: conditioning dict
            cfg_scale: guidance scale (1.0 = no guidance)

        Returns:
            model_mean, posterior_log_variance, pred_x0
        """
        # Conditional prediction
        pred_x0_cond = model(x_t, t, **cond)

        if cfg_scale > 1.0:
            # Unconditional prediction (null condition)
            uncond = {k: v for k, v in cond.items()}
            uncond["cfg_mask"] = torch.zeros(x_t.shape[0], device=x_t.device)
            pred_x0_uncond = model(x_t, t, **uncond)

            # CFG formula
            pred_x0 = (1 + cfg_scale) * pred_x0_cond - cfg_scale * pred_x0_uncond
        else:
            pred_x0 = pred_x0_cond

        # Clamp predicted x0 for stability (range is config-driven)
        if self.pred_x0_clamp is not None:
            pred_x0 = pred_x0.clamp(-self.pred_x0_clamp, self.pred_x0_clamp)

        model_mean, posterior_log_var = self.q_posterior(pred_x0, x_t, t)
        return model_mean, posterior_log_var, pred_x0

    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t: torch.Tensor,
                 cond: dict, cfg_scale: float = 1.0) -> torch.Tensor:
        """Single reverse step."""
        model_mean, log_var, pred_x0 = self.p_mean_variance(
            model, x_t, t, cond, cfg_scale
        )

        noise = torch.randn_like(x_t)
        # No noise at t=0
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x_t.dim() - 1)))

        return model_mean + nonzero_mask * torch.exp(0.5 * log_var) * noise

    @torch.no_grad()
    def sample(self, model, shape: tuple, cond: dict,
               cfg_scale: float = 2.5, device: str = "cuda") -> torch.Tensor:
        """Full reverse diffusion sampling loop.

        Args:
            model: denoiser
            shape: (B, T, J, 4)
            cond: conditioning dict
            cfg_scale: CFG guidance scale
            device: target device

        Returns:
            x_0: [B, T, J, 4] generated motion
        """
        x = torch.randn(shape, device=device)

        for t_val in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, cond, cfg_scale)

        return x

    def training_loss(self, model, x_start: torch.Tensor, cond: dict,
                      loss_fn=None, t_override: torch.Tensor = None):
        """Compute training loss with random timesteps and optional CFG dropout.

        Args:
            model: denoiser network
            x_start: [B, T, J, 4] clean motion
            cond: conditioning dict
            loss_fn: optional custom loss function

        Returns:
            loss, loss_dict
        """
        B = x_start.shape[0]
        device = x_start.device

        # Random timesteps (or use override for bucketed evaluation)
        if t_override is not None:
            t = t_override.to(device)
        else:
            t = torch.randint(0, self.num_timesteps, (B,), device=device)

        # Forward diffusion
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)

        # CFG dropout: randomly drop conditioning
        if self.training and self.cfg_dropout > 0:
            drop_mask = torch.rand(B, device=device) < self.cfg_dropout
            cond = {k: v for k, v in cond.items()}
            cond["cfg_mask"] = (~drop_mask).float()

        # Model prediction (x0 prediction)
        pred_x0 = model(x_t, t, **cond)

        if loss_fn is not None:
            mask = cond.get("padding_mask", None)
            loss, loss_dict = loss_fn(pred_x0, x_start, mask)
        else:
            loss = nn.functional.l1_loss(pred_x0, x_start)
            loss_dict = {"l1": loss.item()}

        return loss, loss_dict

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, shape: tuple) -> torch.Tensor:
        """Extract values from a at indices t, broadcasting to shape."""
        out = a.gather(-1, t)
        return out.view(-1, *([1] * (len(shape) - 1)))
