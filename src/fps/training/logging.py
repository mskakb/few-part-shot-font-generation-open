"""Metric logging shared by both training stages.

wandb stays optional: the trainers depend on the ``Logger`` protocol, and a run
without wandb configured or installed silently uses the no-op sink.
"""

import sys
from typing import Protocol


class Logger(Protocol):
    """Sink for scalar metrics, satisfied by wandb and by the no-op default."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Record one step's metrics.

        Args:
            metrics: Metric name to value.
            step: Step the metrics belong to.
        """


class NullLogger:
    """Logger that discards everything."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Discard the metrics.

        Args:
            metrics: Ignored.
            step: Ignored.
        """


def make_logger(project: str | None, name: str) -> Logger | None:
    """Create a wandb logger if one was asked for and wandb is importable.

    Args:
        project: wandb project, or None to log nothing.
        name: Run name.

    Returns:
        A logger, or None to let the caller fall back to the no-op sink.
    """
    if project is None:
        return None
    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError:
        print("wandb is not installed; continuing without it", file=sys.stderr)
        return None

    run = wandb.init(project=project, name=name)

    class WandbLogger:
        """Forwards metrics to an active wandb run."""

        def log(self, metrics: dict[str, float], step: int) -> None:
            """Send one step's metrics to wandb.

            Args:
                metrics: Metric name to value.
                step: Step the metrics belong to.
            """
            run.log(metrics, step=step)

    return WandbLogger()
