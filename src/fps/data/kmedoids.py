"""K-medoids clustering over SIFT descriptors.

Part selection uses medoids rather than centroids because a medoid is an actual
observed keypoint, so every selected part corresponds to a real image patch that can
be cropped from a glyph.
"""

from typing import Any, cast

import numpy as np
from scipy.spatial.distance import cdist

# scipy's stubs type `metric` as a Literal of the supported names, but ours arrives
# from a config file as a plain str. cdist validates the name itself and raises on an
# unknown one, so casting here loses nothing.
_Metric = Any


def kmedoids(
    descriptors: np.ndarray,
    k: int,
    metric: str = "euclidean",
    max_iter: int = 100,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Cluster feature vectors with the PAM (partitioning around medoids) algorithm.

    Args:
        descriptors: Feature matrix of shape (N, D).
        k: Number of clusters.
        metric: Distance metric accepted by scipy.spatial.distance.cdist.
        max_iter: Maximum number of iterations.
        rng: Random number generator used to pick the initial medoids.

    Returns:
        Index array of shape (k,) giving the medoid row of descriptors per cluster.

    Raises:
        ValueError: If k is not between 1 and the number of descriptors.
    """
    n = len(descriptors)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and the descriptor count ({n})")

    if rng is None:
        rng = np.random.default_rng()

    dist = cdist(descriptors, descriptors, metric=cast(_Metric, metric))  # (N, N)
    medoid_indices = rng.choice(n, k, replace=False)

    for _ in range(max_iter):
        labels = np.argmin(dist[:, medoid_indices], axis=1)  # (N,)

        new_medoids = medoid_indices.copy()
        for j in range(k):
            cluster = np.where(labels == j)[0]
            if len(cluster) == 0:
                continue
            # The medoid minimises the total distance to the rest of its cluster.
            within = dist[np.ix_(cluster, cluster)].sum(axis=1)
            new_medoids[j] = cluster[np.argmin(within)]

        if np.array_equal(new_medoids, medoid_indices):
            break
        medoid_indices = new_medoids

    return medoid_indices


def assign_clusters(
    descriptors: np.ndarray, medoid_indices: np.ndarray, metric: str = "euclidean"
) -> np.ndarray:
    """Assign every descriptor to its nearest medoid.

    Args:
        descriptors: Feature matrix of shape (N, D).
        medoid_indices: Medoid rows returned by kmedoids, of shape (k,).
        metric: Distance metric accepted by scipy.spatial.distance.cdist.

    Returns:
        Cluster index per descriptor, of shape (N,).
    """
    dist = cdist(descriptors, descriptors[medoid_indices], metric=cast(_Metric, metric))
    return np.asarray(np.argmin(dist, axis=1))
