"""Metric logging shared by both training stages.

Every run writes its metrics to ``metrics.jsonl`` in its save directory, one JSON
object per call with the step and the wall-clock time; that file is what the result
viewer draws the training curves from. wandb stays optional on top of it: the
trainers depend on the ``Logger`` protocol, and a run without wandb configured or
installed simply does not send anything remotely.
"""

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Protocol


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


class JsonlLogger:
    """Appends each call as one JSON line, so a resumed run extends the file."""

    def __init__(self, path: Path) -> None:
        """
        Args:
            path: File to append to; its directory is created if needed.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        # Line buffered, so the file can be read while training is still running.
        self._file: IO[str] = path.open("a", encoding="utf-8", buffering=1)

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Write one step's metrics with the current time.

        Args:
            metrics: Metric name to value.
            step: Step the metrics belong to.
        """
        record = {"step": step, "time": round(time.time(), 3), **metrics}
        self._file.write(json.dumps(record) + "\n")


class MultiLogger:
    """Forwards every call to several loggers."""

    def __init__(self, loggers: Sequence[Logger]) -> None:
        """
        Args:
            loggers: Sinks to forward to.
        """
        self._loggers = list(loggers)

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Forward one step's metrics.

        Args:
            metrics: Metric name to value.
            step: Step the metrics belong to.
        """
        for logger in self._loggers:
            logger.log(metrics, step)


def make_logger(
    project: str | None, name: str, save_dir: Path | None = None
) -> Logger | None:
    """Create the loggers a run asked for.

    Args:
        project: wandb project, or None not to use wandb.
        name: Run name.
        save_dir: Directory to write ``metrics.jsonl`` to, or None not to.

    Returns:
        A logger, or None to let the caller fall back to the no-op sink.
    """
    sinks: list[Logger] = []
    if save_dir is not None:
        sinks.append(JsonlLogger(save_dir / "metrics.jsonl"))
    wandb_logger = _make_wandb_logger(project, name) if project else None
    if wandb_logger is not None:
        sinks.append(wandb_logger)
    if not sinks:
        return None
    return sinks[0] if len(sinks) == 1 else MultiLogger(sinks)


def _make_wandb_logger(project: str, name: str) -> Logger | None:
    """Create a wandb logger if wandb is importable.

    Args:
        project: wandb project.
        name: Run name.

    Returns:
        A logger, or None if wandb is not installed.
    """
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
