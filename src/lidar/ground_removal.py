
import numpy as np
import open3d as o3d


def remove_ground(points, distance_threshold=0.2,
                  ransac_n=3, num_iterations=1000):
    """
    Separate ground and non-ground points using RANSAC.

    Returns:
        obstacles: Non-ground points
        ground: Ground-plane inliers
        plane_model: [a, b, c, d]
    """

    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an Nx3 point cloud.")

    if len(points) < ransac_n:
        raise ValueError("Not enough points for RANSAC.")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)

    plane_model, inliers = cloud.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations
    )

    ground = points[inliers]

    obstacle_mask = np.ones(len(points), dtype=bool)
    obstacle_mask[inliers] = False

    obstacles = points[obstacle_mask]

    return obstacles, ground, plane_model
