"""Font dataset utilities."""

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from fps.data.patch import SIFTKeypoint, crop_patch, get_keypoints


def _kmedoids(
    descriptors: np.ndarray,
    k: int,
    metric: str = "euclidean",
    max_iter: int = 100,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """PAM-based K-medoids clustering.

    Args:
        descriptors: Feature matrix of shape (N, D).
        k: Number of clusters.
        metric: Distance metric accepted by scipy.spatial.distance.cdist.
        max_iter: Maximum number of iterations.
        rng: Random number generator for reproducibility.

    Returns:
        Index array of shape (k,) indicating the medoid row in descriptors.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(descriptors)
    dist = cdist(descriptors, descriptors, metric=metric)  # (N, N)
    medoid_indices = rng.choice(n, k, replace=False)

    for _ in range(max_iter):
        # Assign each point to nearest medoid
        labels = np.argmin(dist[:, medoid_indices], axis=1)  # (N,)

        new_medoids = medoid_indices.copy()
        for j in range(k):
            cluster = np.where(labels == j)[0]
            if len(cluster) == 0:
                continue
            # Medoid = point minimising total distance to others in cluster
            new_medoids[j] = cluster[np.argmin(dist[np.ix_(cluster, cluster)].sum(axis=1))]

        if np.array_equal(new_medoids, medoid_indices):
            break
        medoid_indices = new_medoids

    return medoid_indices


def filter_by_kmedoids(
    keypoints: list[SIFTKeypoint],
    k: int,
    metric: str = "euclidean",
    max_iter: int = 100,
    random_state: int | None = None,
) -> list[SIFTKeypoint]:
    """Select k representative keypoints via K-medoids on SIFT descriptors.

    Args:
        keypoints: Keypoints collected across one font's character images.
        k: Number of representative keypoints to select.
        metric: Distance metric for descriptor comparison (default: "euclidean").
        max_iter: Maximum PAM iterations.
        random_state: Seed for reproducibility. If None, non-deterministic.

    Returns:
        List of k medoid SIFTKeypoints, one per cluster.

    Raises:
        ValueError: If k > len(keypoints).
    """
    if k > len(keypoints):
        raise ValueError(f"k={k} exceeds number of keypoints ({len(keypoints)})")

    descriptors = np.stack([kp.descriptor for kp in keypoints])
    rng = np.random.default_rng(random_state)
    medoid_indices = _kmedoids(descriptors, k, metric=metric, max_iter=max_iter, rng=rng)
    return [keypoints[i] for i in medoid_indices]


def get_font_patches(
    images: list[Image.Image],
    k: int,
    patch_size: int,
    get_keypoints_kwargs: dict | None = None,
    kmedoids_kwargs: dict | None = None,
    fill: int | tuple[int, ...] = 255,
) -> tuple[list[Image.Image], list[SIFTKeypoint]]:
    """Extract and filter patches from a set of font character images.

    Collects SIFT keypoints from all images, applies K-medoids to select k
    representative keypoints, then crops and returns the corresponding patches.

    Args:
        images: Character images belonging to one font.
        k: Number of patches to select via K-medoids.
        patch_size: Side length of each square patch in pixels.
        get_keypoints_kwargs: Extra keyword arguments forwarded to get_keypoints.
        kmedoids_kwargs: Extra keyword arguments forwarded to filter_by_kmedoids.
        fill: Fill value for out-of-boundary regions in crop_patch.

    Returns:
        Tuple of (patches, medoid_keypoints):
            patches: k cropped patch images.
            medoid_keypoints: Corresponding SIFTKeypoints (include descriptors).
    """
    get_keypoints_kwargs = get_keypoints_kwargs or {}
    kmedoids_kwargs = kmedoids_kwargs or {}

    all_keypoints: list[SIFTKeypoint] = []
    source_images: list[Image.Image] = []
    for image in images:
        kps = get_keypoints(image, **get_keypoints_kwargs)
        all_keypoints.extend(kps)
        source_images.extend([image] * len(kps))

    medoids = filter_by_kmedoids(all_keypoints, k, **kmedoids_kwargs)

    id_to_idx = {id(kp): i for i, kp in enumerate(all_keypoints)}
    medoid_indices = [id_to_idx[id(m)] for m in medoids]
    patches = [
        crop_patch(source_images[idx], medoids[i], patch_size, fill)
        for i, idx in enumerate(medoid_indices)
    ]
    return patches, medoids
