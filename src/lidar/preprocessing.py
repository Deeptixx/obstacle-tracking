
import numpy as np
import open3d as o3d

def validate_point_cloud(points):

    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("Expected an Nx4 point cloud.")

    # Remove NaN and infinite values
    points = points[np.isfinite(points).all(axis=1)]

    return points


def crop_roi(points,
             x_range=(0, 50),
             y_range=(-20, 20),
             z_range=(-3, 3)):
    """
    Keep points within the vehicle's region of interest.

    KITTI Velodyne coordinates:
    X = forward
    Y = left
    Z = upward
    """

    mask = (
        (points[:, 0] >= x_range[0]) &
        (points[:, 0] <= x_range[1]) &
        (points[:, 1] >= y_range[0]) &
        (points[:, 1] <= y_range[1]) &
        (points[:, 2] >= z_range[0]) &
        (points[:, 2] <= z_range[1])
    )

    return points[mask]


def voxel_downsample(points, voxel_size=0.15):
    """
    Reduce point-cloud density using voxel downsampling.
    """

    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        points[:, :3].astype(np.float64)
    )

    downsampled = cloud.voxel_down_sample(voxel_size)

    return np.asarray(
        downsampled.points,
        dtype=np.float32
    )
