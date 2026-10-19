"""Keypoint extraction and patch cropping utilities using SIFT."""

from typing import NamedTuple, Optional

import cv2
import numpy as np
from PIL import Image


class SIFTKeypoint(NamedTuple):
    """SIFT keypoint with pixel coordinates and descriptor.

    Attributes:
        x: Horizontal pixel coordinate.
        y: Vertical pixel coordinate.
        descriptor: 128-dimensional SIFT descriptor vector (float32).
    """

    x: int
    y: int
    descriptor: np.ndarray


def _suppress_nearby(
    keypoints: list[cv2.KeyPoint],
    descriptors: np.ndarray,
    min_distance: float,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    """Greedy distance-based suppression of nearby keypoints.

    Iterates keypoints in descending response order and discards any keypoint
    whose Euclidean distance to an already-kept keypoint is less than min_distance.

    Args:
        keypoints: Keypoints sorted by response strength (strongest first).
        descriptors: Descriptor array of shape (N, 128) aligned with keypoints.
        min_distance: Minimum allowed pixel distance between kept keypoints.

    Returns:
        Tuple of (filtered keypoints, filtered descriptors).
    """
    kept_kps: list[cv2.KeyPoint] = []
    kept_idx: list[int] = []
    for i, kp in enumerate(keypoints):
        x, y = kp.pt
        if all(
            (x - kx) ** 2 + (y - ky) ** 2 >= min_distance**2
            for kx, ky in (k.pt for k in kept_kps)
        ):
            kept_kps.append(kp)
            kept_idx.append(i)
    return kept_kps, descriptors[kept_idx]


def get_keypoints(
    image: Image.Image,
    n_keypoints: Optional[int] = None,
    min_distance: Optional[float] = None,
    n_octave_layers: int = 3,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
    sigma: float = 1.6,
) -> list[SIFTKeypoint]:
    """Extract SIFT keypoints and descriptors from a grayscale image.

    Args:
        image: Input image (converted to grayscale internally).
        n_keypoints: Maximum number of keypoints to return, sorted by response
            strength (strongest first). If None, all detected keypoints are returned.
        min_distance: Minimum pixel distance between returned keypoints.
            Nearby weaker keypoints are suppressed greedily. If None, no
            suppression is applied.
        n_octave_layers: Number of layers per octave (cv2.SIFT_create nOctaveLayers).
        contrast_threshold: Threshold to filter low-contrast keypoints.
        edge_threshold: Threshold to filter edge-like keypoints.
        sigma: Gaussian sigma applied to the image at octave 0.

    Returns:
        List of SIFTKeypoint (x, y, descriptor) sorted by response strength.
    """
    gray = np.array(image.convert("L"))
    sift = cv2.SIFT.create(
        nOctaveLayers=n_octave_layers,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
        sigma=sigma,
    )
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if not keypoints or descriptors is None:
        return []
    order = sorted(
        range(len(keypoints)), key=lambda i: keypoints[i].response, reverse=True
    )
    keypoints = [keypoints[i] for i in order]
    descriptors = descriptors[order]
    if min_distance is not None:
        keypoints, descriptors = _suppress_nearby(keypoints, descriptors, min_distance)
    if n_keypoints is not None:
        keypoints = keypoints[:n_keypoints]
        descriptors = descriptors[:n_keypoints]
    return [
        SIFTKeypoint(int(kp.pt[0]), int(kp.pt[1]), desc)
        for kp, desc in zip(keypoints, descriptors)
    ]


def crop_patch(
    image: Image.Image,
    keypoint: SIFTKeypoint | tuple[int, int],
    patch_size: int,
    fill: int | tuple[int, ...] = 255,
) -> Image.Image:
    """Crop a square patch centred on a keypoint.

    Regions that fall outside the image boundary are filled with fill.

    Args:
        image: Source image.
        keypoint: (x, y) centre coordinate of the patch.
        patch_size: Side length of the square patch in pixels.
        fill: Pixel value used to pad out-of-boundary regions.
            Passed directly to PIL.Image.new, so tuples are accepted for
            multi-channel modes (e.g. ``(255, 255, 255)`` for RGB).

    Returns:
        Cropped patch as a PIL Image with the same mode as the input.
    """
    x, y = keypoint[0], keypoint[1]
    half = patch_size // 2
    background = Image.new(image.mode, (patch_size, patch_size), color=fill)
    src_left = max(x - half, 0)
    src_top = max(y - half, 0)
    src_right = min(x + half, image.width)
    src_bottom = min(y + half, image.height)
    region = image.crop((src_left, src_top, src_right, src_bottom))
    dst_left = src_left - (x - half)
    dst_top = src_top - (y - half)
    background.paste(region, (dst_left, dst_top))
    return background


def crop_patches(
    image: Image.Image,
    keypoints: list[SIFTKeypoint] | list[tuple[int, int]],
    patch_size: int,
    fill: int | tuple[int, ...] = 255,
) -> list[Image.Image]:
    """Crop patches for all given keypoints.

    Args:
        image: Source image.
        keypoints: List of (x, y) centre coordinates.
        patch_size: Side length of each square patch in pixels.
        fill: Pixel value used to pad out-of-boundary regions (forwarded to crop_patch).

    Returns:
        List of cropped patches in the same order as keypoints.
    """
    return [crop_patch(image, kp, patch_size, fill) for kp in keypoints]
