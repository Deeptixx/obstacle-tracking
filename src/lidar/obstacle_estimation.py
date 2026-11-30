
import numpy as np
import open3d as o3d


def estimate_obstacle(cluster, cluster_id=0):
    """
    Estimate geometric properties of an obstacle cluster.
    """

    points = np.asarray(cluster, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an Nx3 point cloud.")

    if len(points) < 3:
        raise ValueError("Cluster has too few points.")

    minimum = np.min(points, axis=0)
    maximum = np.max(points, axis=0)

    centroid = np.mean(points, axis=0)

    dimensions = maximum - minimum

    length, width, height = dimensions

    distance = np.linalg.norm(centroid)

    return {
        "id": cluster_id,
        "centroid": centroid,
        "length": float(length),
        "width": float(width),
        "height": float(height),
        "distance": float(distance),
        "min_bound": minimum,
        "max_bound": maximum,
    }


def create_bounding_box(cluster):
    """
    Create an axis-aligned 3D bounding box.
    """

    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        np.asarray(cluster, dtype=np.float64)
    )

    bbox = cloud.get_axis_aligned_bounding_box()

    bbox.color = (1, 0, 0)

    return bbox


def estimate_all_obstacles(clusters):
    """
    Estimate geometric properties for all clusters.
    """

    return [
        estimate_obstacle(cluster, cluster_id=i)
        for i, cluster in enumerate(clusters)
    ]

def filter_obstacles(
    estimates,
    min_height=0.25,
    max_height=4.0,
    min_length=0.2,
    min_width=0.2,
    max_distance=40.0
):
    filtered = []

    for obj in estimates:
        length = obj["length"]
        width = obj["width"]
        height = obj["height"]
        distance = obj["distance"]

        if not (min_height <= height <= max_height):
            continue

        if not (min_length <= length <= 12.0):
            continue

        if not (min_width <= width <= 4.0):
            continue

        if distance > max_distance:
            continue

        filtered.append(obj)

    return filtered
