"""Stage 1: pre-train the style encoder with contrastive learning.

Two disjoint part sets drawn from the same font form a positive pair; every other
font in the batch supplies a negative. Training this way pushes the encoder to
describe the font rather than the particular parts it was shown, which is what lets
the style vector stay stable as the user changes which parts they supply.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class Logger(Protocol):
    """Sink for scalar metrics, satisfied by wandb and by the no-op default."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Record one step's metrics.

        Args:
            metrics: Metric name to value.
            step: Step the metrics belong to.
        """


class NullLogger:
    """Logger that discards everything, so wandb stays optional."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Discard the metrics.

        Args:
            metrics: Ignored.
            step: Ignored.
        """


def info_nce(
    anchor: torch.Tensor, positive: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """InfoNCE loss with in-batch negatives.

    Element ``i`` of ``positive`` is the positive for element ``i`` of ``anchor``;
    the other ``B - 1`` entries are the negatives. This matches the unpaired mode of
    the info-nce-pytorch package the original experiments used, reimplemented here
    to avoid a dependency for twenty lines.

    Args:
        anchor: Embeddings of shape (B, D).
        positive: Matching embeddings of shape (B, D).
        temperature: Softmax temperature.

    Returns:
        Scalar loss.

    Raises:
        ValueError: If the two batches disagree in shape or hold a single element.
    """
    if anchor.shape != positive.shape:
        raise ValueError(
            f"anchor {tuple(anchor.shape)} and positive {tuple(positive.shape)} "
            "must have the same shape"
        )
    if anchor.shape[0] < 2:
        raise ValueError("in-batch negatives need a batch of at least 2")

    # The encoder already L2-normalises its output, but normalising here keeps the
    # loss correct if it is ever used with an encoder that does not.
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)

    logits = anchor @ positive.t() / temperature  # (B, B)
    targets = torch.arange(len(anchor), device=anchor.device)
    return F.cross_entropy(logits, targets)


@dataclass
class TrainState:
    """Progress that has to survive a restart.

    Attributes:
        epoch: Number of completed epochs.
        best_valid_loss: Lowest validation loss seen.
        epochs_since_improvement: Validations without an improvement.
    """

    epoch: int = 0
    best_valid_loss: float = float("inf")
    epochs_since_improvement: int = 0


class ContrastiveTrainer:
    """Trains the style encoder on positive pairs of part sets.

    Attributes:
        model: The style encoder.
        state: Progress across epochs.
        save_dir: Directory checkpoints are written to.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader[dict[str, torch.Tensor]],
        valid_loader: DataLoader[dict[str, torch.Tensor]],
        device: torch.device,
        save_dir: str | Path,
        min_parts: int = 1,
        max_parts: int = 8,
        temperature: float = 1.0,
        early_stop_epochs: int = 500,
        logger: Logger | None = None,
    ) -> None:
        """Wire up the trainer.

        Args:
            model: Style encoder mapping (B, N, 1, P, P) to (B, D).
            optimizer: Optimizer over the encoder's parameters.
            train_loader: Loader yielding ``anchor`` and ``positive`` part sets.
            valid_loader: Loader over the validation split.
            device: Device to train on.
            save_dir: Directory checkpoints are written to.
            min_parts: Smallest part-set size used during training.
            max_parts: Largest part-set size used during training.
            temperature: InfoNCE temperature.
            early_stop_epochs: Validations without improvement before stopping.
            logger: Metric sink; metrics are dropped when omitted.
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.temperature = temperature
        self.early_stop_epochs = early_stop_epochs
        self.logger: Logger = logger if logger is not None else NullLogger()
        self.state = TrainState()

    def _draw_num_parts(self) -> int:
        """Pick this batch's part-set size.

        Returns:
            A size in ``[min_parts, max_parts]``, capped at what the loader supplies.
            One draw per batch, not per item, because a batch has a single shape.
        """
        return random.randint(self.min_parts, self.max_parts)

    def _step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the loss for one batch.

        Args:
            batch: Batch with ``anchor`` and ``positive`` of shape (B, N, 1, P, P).

        Returns:
            Scalar loss.
        """
        n = min(self._draw_num_parts(), batch["anchor"].shape[1])
        anchor = batch["anchor"][:, :n].to(self.device)
        positive = batch["positive"][:, :n].to(self.device)
        return info_nce(self.model(anchor), self.model(positive), self.temperature)

    def train_epoch(self) -> float:
        """Run one pass over the training split.

        Returns:
            Mean training loss.
        """
        self.model.train()
        total = 0.0
        count = 0
        for batch in tqdm(self.train_loader, desc="train", leave=False):
            self.optimizer.zero_grad(set_to_none=True)
            loss = self._step(batch)
            # torch does not annotate Tensor.backward, which mypy strict rejects.
            loss.backward()  # type: ignore[no-untyped-call]
            self.optimizer.step()
            total += loss.item()
            count += 1
        return total / max(count, 1)

    @torch.no_grad()
    def validate(self) -> float:
        """Run one pass over the validation split.

        Returns:
            Mean validation loss.
        """
        self.model.eval()
        total = 0.0
        count = 0
        for batch in tqdm(self.valid_loader, desc="valid", leave=False):
            total += self._step(batch).item()
            count += 1
        return total / max(count, 1)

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
        self.optimizer.load_state_dict(item["optimizer"])
        self.state = TrainState(**item["state"])

    def run(self, max_epochs: int) -> TrainState:
        """Train until validation stops improving or the epoch bound is reached.

        Args:
            max_epochs: Upper bound on total epochs, counting any already completed.

        Returns:
            Final progress.
        """
        while self.state.epoch < max_epochs:
            self.state.epoch += 1
            train_loss = self.train_epoch()
            valid_loss = self.validate()

            improved = valid_loss < self.state.best_valid_loss
            if improved:
                self.state.best_valid_loss = valid_loss
                self.state.epochs_since_improvement = 0
            else:
                self.state.epochs_since_improvement += 1

            self.logger.log(
                {
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "best_valid_loss": self.state.best_valid_loss,
                    "epochs_since_improvement": self.state.epochs_since_improvement,
                },
                step=self.state.epoch,
            )
            print(
                f"epoch {self.state.epoch}: train {train_loss:.4f} "
                f"valid {valid_loss:.4f} best {self.state.best_valid_loss:.4f}"
            )

            # Saved after the state update so a resumed run does not repeat an epoch.
            self.save("last")
            if improved:
                self.save("best")

            if self.state.epochs_since_improvement >= self.early_stop_epochs:
                print(f"early stopping at epoch {self.state.epoch}")
                break

        (self.save_dir / "summary.json").write_text(
            json.dumps(vars(self.state), indent=2), encoding="utf-8"
        )
        return self.state
