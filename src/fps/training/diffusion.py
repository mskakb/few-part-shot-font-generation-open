"""Stage 2: train the conditional diffusion model on part-derived style vectors.

The U-Net learns to denoise a glyph given its character class and the style vector
the encoder produces from a set of parts. The encoder keeps training here too, as
the paper describes, so it can adapt to what the generator actually needs.

Progress is counted in iterations rather than epochs because the paper reports a
budget of about 200k iterations, and an epoch over 5,326 fonts x 26 characters is
not a natural unit for that.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from fps.models.diffusion.diffusion import DiffusionModel
from fps.training.logging import Logger, NullLogger
from fps.utils import cycle


@dataclass
class TrainState:
    """Progress that has to survive a restart.

    Attributes:
        iteration: Number of completed iterations.
        best_valid_loss: Lowest validation loss seen.
    """

    iteration: int = 0
    best_valid_loss: float = float("inf")


class DiffusionTrainer:
    """Trains the denoising U-Net, optionally fine-tuning the style encoder.

    Attributes:
        model: The diffusion model wrapping the U-Net.
        encoder: The style encoder producing conditioning vectors.
        state: Progress across iterations.
        save_dir: Directory checkpoints are written to.
    """

    def __init__(
        self,
        model: DiffusionModel,
        encoder: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader[dict[str, torch.Tensor]],
        valid_loader: DataLoader[dict[str, torch.Tensor]],
        device: torch.device,
        save_dir: str | Path,
        min_parts: int = 1,
        max_parts: int = 8,
        finetune_encoder: bool = True,
        valid_every: int = 1000,
        valid_iters: int = 50,
        save_every: int = 5000,
        logger: Logger | None = None,
    ) -> None:
        """Wire up the trainer.

        Args:
            model: Diffusion model to train.
            encoder: Style encoder mapping (B, N, 1, P, P) to (B, D).
            optimizer: Optimizer over whichever parameters are being trained.
            train_loader: Loader over the training split.
            valid_loader: Loader over the validation split.
            device: Device to train on.
            save_dir: Directory checkpoints are written to.
            min_parts: Smallest part-set size used during training.
            max_parts: Largest part-set size used during training.
            finetune_encoder: Whether the encoder keeps training. When False it is
                frozen and evaluated in eval mode.
            valid_every: Iterations between validation passes.
            valid_iters: Batches averaged per validation pass.
            save_every: Iterations between periodic checkpoints.
            logger: Metric sink; metrics are dropped when omitted.
        """
        self.model = model.to(device)
        self.encoder = encoder.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self._train_batches = cycle(train_loader)
        self._valid_batches = cycle(valid_loader)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.finetune_encoder = finetune_encoder
        self.valid_every = valid_every
        self.valid_iters = valid_iters
        self.save_every = save_every
        self.logger: Logger = logger if logger is not None else NullLogger()
        self.state = TrainState()

    def _loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the denoising loss for one batch.

        Args:
            batch: Batch with ``image``, ``parts`` and ``char_idx``.

        Returns:
            Scalar loss.
        """
        # One draw per batch, since a batch has a single shape. The dataset always
        # supplies max_parts, and this is where the paper's 1-to-8 variation happens.
        n = min(random.randint(self.min_parts, self.max_parts), batch["parts"].shape[1])
        parts = batch["parts"][:, :n].to(self.device)
        char_idx = batch["char_idx"].to(self.device)
        # The dataset yields [0, 1]; the diffusion process is defined on [-1, 1].
        image = batch["image"].to(self.device) * 2 - 1

        style = self.encoder(parts)
        return self.model.loss(image, [char_idx, style]).mean()

    def _set_mode(self, training: bool) -> None:
        """Put the model and encoder into train or eval mode.

        Args:
            training: Whether to enter training mode. A frozen encoder stays in eval
                mode either way, so its dropout does not perturb the conditioning.
        """
        self.model.train(training)
        self.encoder.train(training and self.finetune_encoder)

    def train_step(self) -> float:
        """Run one optimizer step.

        Returns:
            The loss for this step.
        """
        self._set_mode(True)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(next(self._train_batches))
        # torch does not annotate Tensor.backward, which mypy strict rejects.
        loss.backward()  # type: ignore[no-untyped-call]
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def validate(self) -> float:
        """Average the loss over a fixed number of validation batches.

        Returns:
            Mean validation loss.
        """
        self._set_mode(False)
        total = 0.0
        for _ in range(self.valid_iters):
            total += self._loss(next(self._valid_batches)).item()
        return total / max(self.valid_iters, 1)

    def save(self, name: str, **extra: Any) -> Path:
        """Write a checkpoint.

        Args:
            name: File stem, e.g. "best" or "last".
            **extra: Additional values stored alongside the weights.

        Returns:
            Path the checkpoint was written to.
        """
        path = self.save_dir / f"{name}.pt"
        torch.save(
            {
                "model": self.model.state_dict(),
                "encoder": self.encoder.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state": vars(self.state),
                **extra,
            },
            path,
        )
        return path

    def load(self, path: str | Path) -> None:
        """Restore weights, optimizer and progress from a checkpoint.

        Args:
            path: Checkpoint to load.
        """
        item = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(item["model"])
        self.encoder.load_state_dict(item["encoder"])
        self.optimizer.load_state_dict(item["optimizer"])
        self.state = TrainState(**item["state"])

    def run(self, iterations: int) -> TrainState:
        """Train up to a total iteration count.

        Args:
            iterations: Total iterations, counting any already completed.

        Returns:
            Final progress.
        """
        with tqdm(initial=self.state.iteration, total=iterations, desc="train") as bar:
            while self.state.iteration < iterations:
                train_loss = self.train_step()
                self.state.iteration += 1
                bar.update(1)
                bar.set_postfix(loss=f"{train_loss:.4f}")

                metrics = {"train_loss": train_loss}
                if self.state.iteration % self.valid_every == 0:
                    valid_loss = self.validate()
                    metrics["valid_loss"] = valid_loss
                    if valid_loss < self.state.best_valid_loss:
                        self.state.best_valid_loss = valid_loss
                        self.save("best")
                    metrics["best_valid_loss"] = self.state.best_valid_loss
                    bar.write(
                        f"iter {self.state.iteration}: train {train_loss:.4f} "
                        f"valid {valid_loss:.4f} "
                        f"best {self.state.best_valid_loss:.4f}"
                    )

                self.logger.log(metrics, step=self.state.iteration)

                if self.state.iteration % self.save_every == 0:
                    self.save("last")

        self.save("last")
        (self.save_dir / "summary.json").write_text(
            json.dumps(vars(self.state), indent=2), encoding="utf-8"
        )
        return self.state
