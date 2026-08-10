"""Frechet distance between real and generated glyphs, in a classifier's features.

Follows font_translator_gan: the distance is computed **per class group** and then
averaged over groups weighted by how many images each holds, rather than once over
the whole test set. For StyleFID the groups are fonts, for ContentFID they are
characters, matching whichever classifier supplies the features.

A caveat worth knowing when reading the numbers: a group holds at most as many
images as the font has characters, so a 2048-dimensional covariance estimated from
26 samples is heavily rank-deficient. The value is still comparable between methods
measured the same way, which is what a benchmark needs, but it is not an absolute
distance between distributions.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import torch
from scipy import linalg

from fps.evaluation.classifier import ResNetClassifier, normalise


@torch.no_grad()
def extract_features(
    model: ResNetClassifier, images: torch.Tensor, batch_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the classifier over images, collecting logits and pooled features.

    Args:
        model: Trained classifier, already on the target device.
        images: Glyphs of shape (N, 1, H, W) in [0, 1].
        batch_size: Images per forward pass.

    Returns:
        Tuple of logits (N, num_classes) and features (N, feature_dim), on CPU.
    """
    device = next(model.parameters()).device
    logits, features = [], []
    for start in range(0, len(images), batch_size):
        chunk = normalise(images[start : start + batch_size].to(device))
        chunk_logits, chunk_features = model(chunk)
        logits.append(chunk_logits.cpu())
        features.append(chunk_features.cpu())
    return torch.cat(logits), torch.cat(features)


def activation_statistics(features: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Summarise a feature set by its mean and covariance.

    Args:
        features: Features of shape (N, D).

    Returns:
        Tuple of the mean (D,) and covariance (D, D).
    """
    array = features.numpy().astype(np.float64)
    return np.mean(array, axis=0), np.cov(array, rowvar=False)


def frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Frechet distance between two multivariate Gaussians.

    d^2 = ||mu1 - mu2||^2 + Tr(C1 + C2 - 2*sqrt(C1*C2)).

    Args:
        mu1: Mean of the first set.
        sigma1: Covariance of the first set.
        mu2: Mean of the second set.
        sigma2: Covariance of the second set.
        eps: Added to the diagonals when the covariance product is singular, which
            is common here because a group holds far fewer images than the feature
            space has dimensions.

    Returns:
        The distance.

    Raises:
        ValueError: If the shapes disagree, or the matrix square root comes back with
            a meaningful imaginary part.
    """
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape:
        raise ValueError(f"mean shapes differ: {mu1.shape} vs {mu2.shape}")
    if sigma1.shape != sigma2.shape:
        raise ValueError(f"covariance shapes differ: {sigma1.shape} vs {sigma2.shape}")

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        imaginary = np.max(np.abs(covmean.imag))
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"matrix square root has imaginary component {imaginary}")
        covmean = covmean.real

    return float(
        diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    )


def _centred_factor(features: torch.Tensor) -> np.ndarray:
    """Factorise a group's covariance as ``S = X @ X.T``.

    Args:
        features: Features of shape (N, D).

    Returns:
        The factor X of shape (D, N), i.e. the centred features scaled by
        ``1/sqrt(N-1)``.
    """
    array = features.numpy().astype(np.float64)
    centred = array - array.mean(axis=0, keepdims=True)
    factor: np.ndarray = (centred / np.sqrt(len(array) - 1)).T
    return factor


def frechet_distance_from_features(real: torch.Tensor, fake: torch.Tensor) -> float:
    """Frechet distance computed directly from two feature sets.

    Mathematically identical to ``frechet_distance`` but far cheaper here. Writing
    the covariances as ``S1 = X X^T`` and ``S2 = Y Y^T``, the nonzero eigenvalues of
    ``S1 S2`` are those of the small matrix ``M M^T`` with ``M = X^T Y``, so

        Tr(sqrt(S1 S2)) = sum of the singular values of M

    and the 2048x2048 matrix square root collapses to an SVD of an ``n1 x n2``
    matrix. That matters: a group holds a few dozen images, so the direct route
    spends over a minute per group on a matrix whose rank is at most n-1, and the
    paper's grid needs one per font.

    Args:
        real: Target features of shape (N1, D).
        fake: Generated features of shape (N2, D).

    Returns:
        The distance.

    Raises:
        ValueError: If either set has fewer than two samples, which leaves the
            covariance undefined.
    """
    if len(real) < 2 or len(fake) < 2:
        raise ValueError(
            f"need at least 2 samples per set, got {len(real)} and {len(fake)}"
        )

    x = _centred_factor(real)
    y = _centred_factor(fake)
    diff = real.numpy().astype(np.float64).mean(axis=0) - fake.numpy().astype(
        np.float64
    ).mean(axis=0)

    trace_sqrt = float(np.linalg.svd(x.T @ y, compute_uv=False).sum())
    return float(diff.dot(diff) + np.sum(x * x) + np.sum(y * y) - 2 * trace_sqrt)


def grouped_fid(
    real: torch.Tensor,
    fake: torch.Tensor,
    groups: Sequence[int],
    model: ResNetClassifier,
    batch_size: int = 64,
    min_group_size: int = 2,
) -> tuple[float, list[dict[str, float]]]:
    """Average the Frechet distance over class groups, weighted by group size.

    Args:
        real: Target glyphs of shape (N, 1, H, W) in [0, 1].
        fake: Generated glyphs, aligned with real.
        groups: Group label per image, e.g. font id for style or character index for
            content.
        model: Classifier supplying the features.
        batch_size: Images per forward pass.
        min_group_size: Groups smaller than this are skipped, since a covariance
            cannot be estimated from a single sample.

    Returns:
        Tuple of the weighted mean distance and the per-group records.

    Raises:
        ValueError: If the inputs disagree in length.
    """
    if not (len(real) == len(fake) == len(groups)):
        raise ValueError(
            f"real ({len(real)}), fake ({len(fake)}) and groups ({len(groups)}) "
            "must have the same length"
        )

    _, real_features = extract_features(model, real, batch_size)
    _, fake_features = extract_features(model, fake, batch_size)

    positions: dict[int, list[int]] = {}
    for i, key in enumerate(groups):
        positions.setdefault(int(key), []).append(i)

    records = []
    total_weight = 0
    total = 0.0
    for key in sorted(positions):
        index = torch.tensor(positions[key])
        if len(index) < min_group_size:
            continue
        value = frechet_distance_from_features(
            real_features[index], fake_features[index]
        )
        records.append({"group": float(key), "n": float(len(index)), "fid": value})
        total += value * len(index)
        total_weight += len(index)

    mean = total / total_weight if total_weight else float("nan")
    return mean, records


@torch.no_grad()
def classification_accuracy(
    model: ResNetClassifier, images: torch.Tensor, labels: Iterable[int]
) -> float:
    """Fraction of images the classifier assigns the correct label.

    Only meaningful when the labels live in the classifier's label space. That holds
    for content, whose classes are the 26 characters, but not for style: the test
    fonts are disjoint from the fonts the style classifier was trained on, which is
    exactly why the features are used as a feature space rather than a predictor.

    Args:
        model: Trained classifier.
        images: Glyphs of shape (N, 1, H, W) in [0, 1].
        labels: True label per image.

    Returns:
        Accuracy in [0, 1].
    """
    logits, _ = extract_features(model, images)
    target = torch.tensor(list(labels))
    return float((logits.argmax(dim=1) == target).float().mean())
