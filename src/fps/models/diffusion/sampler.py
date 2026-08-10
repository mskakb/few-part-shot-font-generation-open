"""Reverse-process sampling for the conditional diffusion model.

The original code carried three copies of this loop -- ``DiffusionModel.sample``,
``GRIF_DM/ddim_sampler.py`` and ``GRIF_DM/my_sampler.py`` -- identical except for
where the noise came from. They are one class here, with the noise source as a
parameter.

The runs behind the paper's figures used the third of those, which draws its noise
once from a fixed seed and shares it across the batch. That matters for the
figures that vary K or the part size: holding the noise fixed makes the visible
differences attributable to the conditioning rather than to the sample.

Despite living under the name DDIM, that sampler keeps the stochastic term
(``gamma_type: ddpm`` in the config). ``eta`` scales that term, so ``eta=0``
recovers deterministic DDIM and the default of 1 reproduces the paper.
"""

from collections.abc import Sequence
from typing import cast

import torch

from fps.models.diffusion.diffusion import DiffusionModel


class Sampler:
    """Runs the reverse diffusion process to generate glyph images.

    Attributes:
        model: The diffusion model being sampled from.
        eta: Scale applied to the stochastic term.
        seed: Seed of the noise stream, or None to use the global RNG.
        share_across_batch: Whether all batch elements get identical noise.
    """

    def __init__(
        self,
        model: DiffusionModel,
        eta: float = 1.0,
        seed: int | None = 42,
        share_across_batch: bool = True,
    ) -> None:
        """Configure the sampler.

        Args:
            model: Trained diffusion model.
            eta: Scale of the stochastic term. 0 gives deterministic DDIM; 1
                reproduces the paper's runs.
            seed: Seed for the noise stream. With a seed, repeated calls with the
                same arguments produce the same images. None uses the global RNG and
                gives a different sample each call.
            share_across_batch: Whether every batch element gets the same noise.
                True is what makes an A-to-Z strip comparable across configurations,
                since the letters then differ only by their conditioning.

        Raises:
            ValueError: If eta is negative.
        """
        if eta < 0:
            raise ValueError(f"eta must be non-negative, got {eta}")
        self.model = model
        self.eta = eta
        self.seed = seed
        self.share_across_batch = share_across_batch

    # alpha_t and sigma_t are registered buffers, which nn.Module types as
    # Tensor | Module; these narrow them once instead of at every use.
    @property
    def _alpha(self) -> torch.Tensor:
        """Per-timestep signal scale of the noise schedule."""
        return cast(torch.Tensor, self.model.alpha_t)

    @property
    def _sigma(self) -> torch.Tensor:
        """Per-timestep noise scale of the noise schedule."""
        return cast(torch.Tensor, self.model.sigma_t)

    def _make_generator(self, device: torch.device) -> torch.Generator | None:
        """Create the RNG for one sampling call.

        Args:
            device: Device the noise is drawn on.

        Returns:
            A seeded generator, or None to fall back to the global RNG.
        """
        if self.seed is None:
            return None
        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed)
        return generator

    def _noise(
        self, bsz: int, device: torch.device, generator: torch.Generator | None
    ) -> torch.Tensor:
        """Draw one noise tensor for the batch.

        Args:
            bsz: Batch size.
            device: Device to draw on.
            generator: Seeded generator, or None for the global RNG.

        Returns:
            Tensor of shape (bsz, *input_shape). When noise is shared, a single
            sample is broadcast to the batch rather than drawn per element.
        """
        shape = (1 if self.share_across_batch else bsz, *self.model.input_shape)
        noise = torch.randn(shape, device=device, generator=generator)
        return noise.expand(bsz, *self.model.input_shape)

    def _gamma(
        self, t_start: torch.Tensor, t_end: torch.Tensor
    ) -> torch.Tensor | float:
        """Standard deviation of the stochastic term for one step.

        Args:
            t_start: Timestep being denoised from.
            t_end: Timestep being denoised to.

        Returns:
            Zero for DDIM, or the DDPM posterior standard deviation.

        Raises:
            ValueError: If the model's gamma_type is unknown.
        """
        if self.model.gamma_type == "ddim":
            return 0.0
        if self.model.gamma_type == "ddpm":
            alpha, sigma = self._alpha, self._sigma
            ratio = 1 - alpha[t_start] ** 2 / alpha[t_end] ** 2
            return cast(torch.Tensor, sigma[t_end] / sigma[t_start] * ratio**0.5)
        raise ValueError(f"unknown gamma_type {self.model.gamma_type!r}")

    def _predict(
        self, x: torch.Tensor, t: torch.Tensor, nn_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert the network output into x_0 and eps predictions.

        Args:
            x: Current noisy sample.
            t: Current timestep index.
            nn_out: Raw network output.

        Returns:
            Tuple of predicted x_0 and predicted eps.

        Raises:
            ValueError: If the model's target_type is unknown.
        """
        model = self.model
        alpha, sigma = self._alpha[t], self._sigma[t]
        if model.target_type == "pred_x_0":
            return nn_out, (x - alpha * nn_out) / sigma
        if model.target_type == "pred_eps":
            return (x - sigma * nn_out) / alpha, nn_out
        if model.target_type == "pred_v":
            return alpha * x - sigma * nn_out, sigma * x + alpha * nn_out
        raise ValueError(f"unknown target_type {model.target_type!r}")

    @torch.no_grad()
    def sample(
        self,
        cond: Sequence[torch.Tensor],
        bsz: int,
        device: torch.device,
        num_steps: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        """Generate images from noise.

        Args:
            cond: Conditioning passed to the network, as (character index, style
                vector).
            bsz: Number of images to generate.
            device: Device to sample on.
            num_steps: Number of reverse steps. Defaults to the model's full
                schedule; the paper evaluates with 200.
            return_trajectory: Whether to return every intermediate step instead of
                just the final image. The trajectory costs ``num_steps`` times the
                memory, so it is off by default.

        Returns:
            Images of shape (bsz, *input_shape), still in the model's [-1, 1] range.
            With ``return_trajectory`` the shape is (num_steps + 1, bsz,
            *input_shape), index 0 being the final image and the last index the
            initial noise.

        Raises:
            ValueError: If num_steps is outside the model's schedule.
        """
        model = self.model
        # `or` would silently turn an explicit 0 into the full schedule.
        if num_steps is None:
            num_steps = model.num_timesteps
        if not 1 <= num_steps <= model.num_timesteps:
            raise ValueError(
                f"num_steps must be between 1 and {model.num_timesteps}, "
                f"got {num_steps}"
            )

        generator = self._make_generator(device)
        x = self._noise(bsz, device, generator)

        trajectory = None
        if return_trajectory:
            trajectory = torch.empty(
                (num_steps + 1, bsz, *model.input_shape), device=device
            )
            trajectory[-1] = x

        subseq = torch.linspace(model.num_timesteps, 0, num_steps + 1).round()
        t_start = torch.empty((bsz,), dtype=torch.int64, device=device)
        t_end = torch.empty((bsz,), dtype=torch.int64, device=device)

        for idx, (start, end) in enumerate(zip(subseq[:-1], subseq[1:])):
            t_start.fill_(int(start))
            t_end.fill_(int(end))

            gamma = self._gamma(t_start, t_end)
            pred_x_0, pred_eps = self._predict(
                x, t_start, model.nn_module(x, t_start, list(cond))
            )

            # The last step lands on t=0, which is the clean image, so no noise.
            noise = (
                torch.zeros_like(x) if end == 0 else self._noise(bsz, device, generator)
            )
            direction = (self._sigma[t_end] ** 2 - gamma**2).clamp(min=0) ** 0.5
            x = self._alpha[t_end] * pred_x_0 + direction * pred_eps
            x = x + self.eta * gamma * noise

            if trajectory is not None:
                trajectory[-2 - idx] = x

        return trajectory if trajectory is not None else x


def to_image_range(x: torch.Tensor) -> torch.Tensor:
    """Map the model's [-1, 1] output into the [0, 1] range images are saved in.

    Args:
        x: Samples in the model's range.

    Returns:
        Samples clamped and rescaled to [0, 1].
    """
    # The second clamp is not redundant: in float32 the rescale of an input at
    # exactly -1 or 1 can land a hair outside the range, which strict validators
    # such as piq's reject.
    return ((x.clamp(-1, 1) + 1) / 2).clamp(0, 1)
