"""Image metrics for comparing generated glyphs against their targets.

Every function takes images in [0, 1] and returns one value per image, so callers
can group the results by character class or by font. Aggregate at the end; the
paper's per-class box plot needs the individual values.

Working in [0, 1] is a deliberate change from the original code, which passed
[-1, 1] tensors around and wrote ``x / 2 + 0.5`` at each metric call site. The
sampler's ``to_image_range`` performs that conversion once instead.

``local_l1`` is the paper's own metric (Section 5.2): detect SIFT keypoints on the
target, crop the same regions out of both images, and measure L1 between them. It
scores how faithfully local structure is reproduced, which the global L1 washes out.
"""

from collections.abc import Sequence
from typing import cast

import numpy as np
import piq
import polars as pl
import torch
import torch.nn.functional as F

from fps.data.patch import get_keypoints


def mean_of(column: str) -> pl.Expr:
    """Mean of a per-image metric column, leaving undefined values out.

    A metric is NaN where it is undefined for an image, such as local L1 on a target
    with no keypoints. polars' plain mean would turn the whole aggregate into NaN, and
    counting those images as zero would score them as perfect.

    Args:
        column: Metric column.

    Returns:
        An aggregation expression named after the column.
    """
    return pl.col(column).fill_nan(None).mean().alias(column)


# Glyphs sit on a white background, so a crop running past the border is padded white.
_BACKGROUND = 1.0

# Three scales rather than the default five: at 96x96 the fourth downsampling would
# fall below the 11-pixel SSIM window. These are the weights the original code used.
MS_SSIM_WEIGHTS = (0.45, 0.3, 0.25)

# Each extra scale halves the image, and the coarsest one still needs to hold the
# 11-pixel SSIM window. Three scales therefore need 41x41, which 96x96 clears.
MS_SSIM_MIN_SIZE = 2 ** (len(MS_SSIM_WEIGHTS) - 1) * 10 + 1


def _check_pair(pred: torch.Tensor, target: torch.Tensor) -> None:
    """Validate that two batches can be compared.

    Args:
        pred: Generated images of shape (B, C, H, W).
        target: Target images of the same shape.

    Raises:
        ValueError: If the shapes differ or are not 4-dimensional.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred {tuple(pred.shape)} and target {tuple(target.shape)} "
            "must have the same shape"
        )
    if pred.dim() != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(pred.shape)}")


def l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute pixel difference, per image.

    Args:
        pred: Generated images of shape (B, C, H, W) in [0, 1].
        target: Target images of the same shape.

    Returns:
        Tensor of shape (B,).
    """
    _check_pair(pred, target)
    return (pred - target).abs().mean(dim=(1, 2, 3))


def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Structural similarity, per image.

    Args:
        pred: Generated images of shape (B, C, H, W) in [0, 1].
        target: Target images of the same shape.

    Returns:
        Tensor of shape (B,), higher being better.
    """
    _check_pair(pred, target)
    return cast(torch.Tensor, piq.ssim(pred, target, data_range=1.0, reduction="none"))


def ms_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-scale structural similarity, per image.

    Args:
        pred: Generated images of shape (B, C, H, W) in [0, 1].
        target: Target images of the same shape.

    Returns:
        Tensor of shape (B,), higher being better. Degenerate pairs can make the
        multi-scale product undefined; those entries come back as 0 rather than NaN,
        matching how the original evaluator handled them.

    Raises:
        ValueError: If the images are too small for the configured scale count.
    """
    _check_pair(pred, target)
    if min(pred.shape[-2:]) < MS_SSIM_MIN_SIZE:
        raise ValueError(
            f"MS-SSIM over {len(MS_SSIM_WEIGHTS)} scales needs images of at least "
            f"{MS_SSIM_MIN_SIZE}x{MS_SSIM_MIN_SIZE}, got "
            f"{pred.shape[-2]}x{pred.shape[-1]}"
        )
    weights = torch.tensor(MS_SSIM_WEIGHTS, device=pred.device, dtype=pred.dtype)
    value = cast(
        torch.Tensor,
        piq.multi_scale_ssim(
            pred, target, data_range=1.0, reduction="none", scale_weights=weights
        ),
    )
    return torch.nan_to_num(value, nan=0.0)


def crop_patches(
    images: torch.Tensor, keypoints: Sequence[tuple[int, int]], patch_size: int
) -> torch.Tensor:
    """Crop square patches centred on the given points, from every image in a batch.

    Args:
        images: Batch of shape (B, C, H, W).
        keypoints: (x, y) centres, shared across the batch.
        patch_size: Side length of each patch.

    Returns:
        Tensor of shape (B, len(keypoints), C, patch_size, patch_size). Regions that
        fall outside the image are padded with the background value, so a keypoint
        near the border still yields a full patch.
    """
    half = patch_size // 2
    padded = F.pad(images, (half, half, half, half), value=_BACKGROUND)
    # After padding, a keypoint at (x, y) has its top-left corner at exactly (x, y).
    patches = [
        padded[:, :, y : y + patch_size, x : x + patch_size] for x, y in keypoints
    ]
    return torch.stack(patches, dim=1)


def local_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    keypoints: Sequence[Sequence[tuple[int, int]]],
    patch_size: int,
) -> torch.Tensor:
    """L1 distance restricted to local regions of the target, per image.

    Args:
        pred: Generated images of shape (B, C, H, W) in [0, 1].
        target: Target images of the same shape.
        keypoints: Per-image (x, y) centres, taken from the target image.
        patch_size: Side length of the compared regions.

    Returns:
        Tensor of shape (B,). An image with no keypoints scores NaN, so that it can
        be excluded from the average rather than counted as a perfect match.

    Raises:
        ValueError: If the batch sizes disagree.
    """
    _check_pair(pred, target)
    if len(keypoints) != len(pred):
        raise ValueError(
            f"got {len(keypoints)} keypoint sets for a batch of {len(pred)}"
        )

    scores = []
    for i, points in enumerate(keypoints):
        if not points:
            scores.append(torch.tensor(float("nan"), device=pred.device))
            continue
        a = crop_patches(pred[i : i + 1], points, patch_size)
        b = crop_patches(target[i : i + 1], points, patch_size)
        scores.append((a - b).abs().mean())
    return torch.stack(scores)


def detect_keypoints(
    target: torch.Tensor,
    n_keypoints: int | None = None,
    min_distance: float | None = None,
) -> list[list[tuple[int, int]]]:
    """Find SIFT keypoints on each target image.

    The paper takes the keypoints from the target, not the generated image, so that
    the compared regions are the same for every method.

    Args:
        target: Target images of shape (B, 1, H, W) in [0, 1].
        n_keypoints: Maximum keypoints per image, strongest first.
        min_distance: Minimum pixel distance between kept keypoints.

    Returns:
        Per-image list of (x, y) coordinates.
    """
    from PIL import Image

    result = []
    for image in target:
        array = (image[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        found = get_keypoints(
            Image.fromarray(array),
            n_keypoints=n_keypoints,
            min_distance=min_distance,
        )
        result.append([(kp.x, kp.y) for kp in found])
    return result
