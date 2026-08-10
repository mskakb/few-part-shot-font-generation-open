"""Shared utilities for reproducibility, data iteration, and model inspection.

This module is the single home for helpers that were duplicated across the original
experiment scripts (``set_seed`` alone was redefined in 36 files). Add a helper here
only when more than one module needs it.
"""

import random
from collections.abc import Iterable, Iterator
from typing import TypeVar

import numpy as np
import torch
import torch.nn as nn

T = TypeVar("T")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` for reproducible runs.

    Args:
        seed: Seed shared by all three random number generators.
        deterministic: Whether to force cuDNN into deterministic mode. This also
            disables cuDNN benchmarking, which measurably slows down long training
            runs, so pass False when throughput matters more than bit-exact
            reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cycle(dataloader: Iterable[T]) -> Iterator[T]:
    """Iterate over a finite iterable endlessly, restarting when it is exhausted.

    Training loops are driven by an iteration count rather than an epoch count, so
    they consume batches through this wrapper instead of a ``for`` loop.

    Args:
        dataloader: Any re-iterable source of batches, typically a DataLoader.

    Yields:
        Items from the underlying iterable, looping forever.
    """
    while True:
        yield from dataloader


def count_parameters(model: nn.Module, trainable: bool = True) -> int:
    """Count the parameters of a model.

    Args:
        model: Model to inspect.
        trainable: Whether to count only parameters with ``requires_grad`` set.

    Returns:
        Total number of scalar parameters.
    """
    parameters = model.parameters()
    if trainable:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


def requires_grad(model: nn.Module, flag: bool = True) -> None:
    """Set ``requires_grad`` on every parameter of a model in place.

    Args:
        model: Model whose parameters are updated.
        flag: Value assigned to each parameter's ``requires_grad``.
    """
    for p in model.parameters():
        p.requires_grad = flag
