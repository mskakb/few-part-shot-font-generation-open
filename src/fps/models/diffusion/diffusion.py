"""Forward (noising) process and training loss of the diffusion model.

Based on: https://arxiv.org/pdf/2408.07259
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn

from .blocks import unsqueeze_to


@dataclass(frozen=True)
class DiffusionModelConfig:
    """Settings of the diffusion process.

    Attributes:
        num_timesteps: Number of noising steps T.
        target_type: What the network predicts: ``pred_x_0``, ``pred_eps`` or
            ``pred_v``.
        noise_schedule_type: ``linear`` or ``cosine``.
        loss_type: ``l1`` or ``l2``.
        gamma_type: Reverse-process variance, ``ddim`` (deterministic) or ``ddpm``.
    """

    num_timesteps: int
    target_type: str = "pred_eps"
    noise_schedule_type: str = "cosine"
    loss_type: str = "l2"
    gamma_type: str = "ddim"

    def __post_init__(self) -> None:
        """Reject unknown option values."""
        assert self.num_timesteps > 0
        assert self.target_type in ("pred_x_0", "pred_eps", "pred_v")
        assert self.noise_schedule_type in ("linear", "cosine")
        assert self.loss_type in ("l1", "l2")
        assert self.gamma_type in ("ddim", "ddpm")


class DiffusionModel(nn.Module):
    """Wraps a denoiser with a noise schedule and computes the training loss."""

    alpha_t: torch.Tensor
    sigma_t: torch.Tensor

    def __init__(
        self,
        input_shape: tuple[int, ...],
        nn_module: nn.Module,
        config: DiffusionModelConfig,
    ) -> None:
        """
        Args:
            input_shape: Shape of one sample, ``(c,)``, ``(c, h, w)`` or
                ``(c, t, h, w)``.
            nn_module: Denoiser called as ``nn_module(x_t, t, label)``.
            config: Diffusion process settings.
        """
        super().__init__()
        self.input_shape = input_shape
        self.nn_module = nn_module
        self.num_timesteps = config.num_timesteps
        self.target_type = config.target_type
        self.gamma_type = config.gamma_type
        self.noise_schedule_type = config.noise_schedule_type
        self.loss_type = config.loss_type
        # Input shape must be either (c,) or (c, h, w) or (c, t, h, w)
        assert len(input_shape) in (1, 3, 4)

        # Construct the noise schedule
        if self.noise_schedule_type == "linear":
            beta_t = torch.linspace(1e-4, 2e-2, self.num_timesteps + 1)
            alpha_t = torch.cumprod(1 - beta_t, dim=0) ** 0.5
        elif self.noise_schedule_type == "cosine":
            linspace = torch.linspace(0, 1, self.num_timesteps + 1)
            f_t = torch.cos((linspace + 0.008) / (1 + 0.008) * math.pi / 2) ** 2
            bar_alpha_t = f_t / f_t[0]
            beta_t = torch.zeros_like(bar_alpha_t)
            beta_t[1:] = (1 - (bar_alpha_t[1:] / bar_alpha_t[:-1])).clamp(
                min=0, max=0.999
            )
            alpha_t = torch.cumprod(1 - beta_t, dim=0) ** 0.5
        else:
            raise AssertionError(f"Invalid {self.noise_schedule_type=}.")

        # These tensors are shape (num_timesteps + 1, *self.input_shape)
        # For example, 2D: (num_timesteps + 1, 1, 1, 1)
        #              1D: (num_timesteps + 1, 1)
        alpha_t = unsqueeze_to(alpha_t, len(self.input_shape) + 1)
        sigma_t = (1 - alpha_t**2).clamp(min=0) ** 0.5
        self.register_buffer("alpha_t", alpha_t)
        self.register_buffer("sigma_t", sigma_t)

    def loss(self, x: torch.Tensor, label: list[torch.Tensor]) -> torch.Tensor:
        """Per-element loss at a uniformly drawn timestep.

        Args:
            x: (B, *input_shape) clean samples.
            label: Conditioning passed through to the denoiser.

        Returns:
            (B, *input_shape) unreduced loss.
        """
        bsz, *_ = x.shape
        t_sample = torch.randint(
            1, self.num_timesteps + 1, size=(bsz,), device=x.device
        )
        eps = torch.randn_like(x)
        x_t = self.alpha_t[t_sample] * x + self.sigma_t[t_sample] * eps
        pred_target = cast(torch.Tensor, self.nn_module(x_t, t_sample, label))

        if self.target_type == "pred_x_0":
            gt_target = x
        elif self.target_type == "pred_eps":
            gt_target = eps
        elif self.target_type == "pred_v":
            gt_target = self.alpha_t[t_sample] * eps - self.sigma_t[t_sample] * x
        else:
            raise AssertionError(f"Invalid {self.target_type=}.")

        loss: torch.Tensor
        if self.loss_type == "l2":
            loss = 0.5 * (gt_target - pred_target) ** 2
        elif self.loss_type == "l1":
            loss = torch.abs(gt_target - pred_target)
        else:
            raise AssertionError(f"Invalid {self.loss_type=}.")

        return loss

    # Sampling lives in fps.models.diffusion.sampler.Sampler, which needs the
    # buffers and attributes above but keeps the reverse process out of the module
    # that defines the forward process and the loss.
