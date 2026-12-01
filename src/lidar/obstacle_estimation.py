
import numpy as np
import open3d as o3d


def estimate_obstacle(cluster, cluster_id=0):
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
        "point_count": int(len(points)),
        "min_bound": minimum,
        "max_bound": maximum,
    }


def estimate_all_obstacles(clusters):
   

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
    max_distance=40.0,
    verbose=False
):
    filtered = []
    rejected = []

    for obj in estimates:
        length = obj["length"]
        width = obj["width"]
        height = obj["height"]
        distance = obj["distance"]

        reason = None

        if not (min_height <= height <= max_height):
            reason = "height"

        elif not (min_length <= length <= 12.0):
            reason = "length"

        elif not (min_width <= width <= 4.0):
            reason = "width"

        elif distance > max_distance:
            reason = "distance"

        if reason:
            rejected.append((obj, reason))
        else:
            filtered.append(obj)

    if verbose:
        print("\nFILTER REJECTION ANALYSIS")
        print("Accepted:", len(filtered))
        print("Rejected:", len(rejected))

        for obj, reason in rejected:
            print(
                f"Rejected: {reason:8s} | "
                f"distance={obj['distance']:.2f}m | "
                f"dimensions="
                f"{obj['length']:.2f} x "
                f"{obj['width']:.2f} x "
                f"{obj['height']:.2f}m"
            )

    return filtered
