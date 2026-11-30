
import numpy as np
from sklearn.cluster import DBSCAN


def cluster_obstacles(
    points,
    eps=0.5,
    min_samples=8
):
    """
    Separate non-ground LiDAR points into obstacle clusters.

    Args:
        points: Nx3 obstacle point cloud
        eps: Maximum neighborhood distance
        min_samples: Minimum points required for a core point

    Returns:
        labels: Cluster ID for each point (-1 means noise)
        clusters: List of individual point clusters
    """

    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an Nx3 point cloud.")

    if len(points) == 0:
        return np.empty(0, dtype=int), []

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = model.fit_predict(points)

    cluster_ids = sorted(set(labels) - {-1})

    clusters = [
        points[labels == cluster_id]
        for cluster_id in cluster_ids
    ]

    return labels, clusters
