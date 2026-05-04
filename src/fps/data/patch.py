"""Keypoint extraction and patch cropping utilities using SIFT."""

from typing import Optional

import cv2
import numpy as np
from PIL import Image


def _suppress_nearby(
    keypoints: list[cv2.KeyPoint],
    min_distance: float,
) -> list[cv2.KeyPoint]:
    """Greedy distance-based suppression of nearby keypoints.

    Iterates keypoints in descending response order and discards any keypoint
    whose Euclidean distance to an already-kept keypoint is less than min_distance.

    Args:
        keypoints: Keypoints sorted by response strength (strongest first).
        min_distance: Minimum allowed pixel distance between kept keypoints.

    Returns:
        Filtered keypoint list.
    """
    kept: list[cv2.KeyPoint] = []
    for kp in keypoints:
        x, y = kp.pt
        if all(
            (x - kx) ** 2 + (y - ky) ** 2 >= min_distance ** 2
            for kx, ky in (k.pt for k in kept)
        ):
            kept.append(kp)
    return kept


def get_keypoints(
    image: Image.Image,
    n_keypoints: Optional[int] = None,
    min_distance: Optional[float] = None,
    n_octave_layers: int = 3,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
    sigma: float = 1.6,
) -> list[tuple[int, int]]:
    """Extract SIFT keypoints from a grayscale image.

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
        List of (x, y) keypoint coordinates in pixel space.
    """
    gray = np.array(image.convert("L"))
    sift = cv2.SIFT_create(
        nOctaveLayers=n_octave_layers,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
        sigma=sigma,
    )
    keypoints = sift.detect(gray, None)
    keypoints = sorted(keypoints, key=lambda kp: kp.response, reverse=True)
    if min_distance is not None:
        keypoints = _suppress_nearby(keypoints, min_distance)
    if n_keypoints is not None:
        keypoints = keypoints[:n_keypoints]
    return [(int(kp.pt[0]), int(kp.pt[1])) for kp in keypoints]


def crop_patch(
    image: Image.Image,
    keypoint: tuple[int, int],
    patch_size: int,
) -> Image.Image:
    """Crop a square patch centred on a keypoint.

    Regions that fall outside the image boundary are filled with white.

    Args:
        image: Source image.
        keypoint: (x, y) centre coordinate of the patch.
        patch_size: Side length of the square patch in pixels.

    Returns:
        Cropped patch as a PIL Image with the same mode as the input.
    """
    x, y = keypoint
    half = patch_size // 2
    background = Image.new(image.mode, (patch_size, patch_size), color=255)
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
    keypoints: list[tuple[int, int]],
    patch_size: int,
) -> list[Image.Image]:
    """Crop patches for all given keypoints.

    Args:
        image: Source image.
        keypoints: List of (x, y) centre coordinates.
        patch_size: Side length of each square patch in pixels.

    Returns:
        List of cropped patches in the same order as keypoints.
    """
    return [crop_patch(image, kp, patch_size) for kp in keypoints]
