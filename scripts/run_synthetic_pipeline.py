
import numpy as np
import open3d as o3d
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.lidar.preprocessing import (
    validate_point_cloud,
    crop_roi,
    voxel_downsample
)

from src.lidar.ground_removal import remove_ground

from src.lidar.clustering import cluster_obstacles

from src.lidar.obstacle_estimation import (
    estimate_all_obstacles,
    create_bounding_box
)


np.random.seed(42)

# Simulate road surface
ground = np.column_stack([
    np.random.uniform(0, 30, 5000),
    np.random.uniform(-10, 10, 5000),
    np.random.normal(-1.5, 0.015, 5000),
    np.random.uniform(0, 255, 5000)
])

# Simulate three obstacles
centers = [
    [6, 2, -0.5],
    [14, -3, -0.5],
    [23, 4, -0.5]
]

obstacles = []

for center in centers:
    x, y, z = center

    cluster = np.column_stack([
        np.random.uniform(x - 1, x + 1, 300),
        np.random.uniform(y - 0.7, y + 0.7, 300),
        np.random.uniform(z - 1, z + 1, 300),
        np.random.uniform(0, 255, 300)
    ])

    obstacles.append(cluster)

points = np.vstack([ground] + obstacles)

print("Raw points:", len(points))

points = validate_point_cloud(points)
points = crop_roi(points)

print("After ROI filtering:", len(points))

points = voxel_downsample(points, 0.08)

print("After downsampling:", len(points))

obstacle_points, ground_points, plane = remove_ground(
    points,
    distance_threshold=0.08,
    num_iterations=1000
)

print("Ground points:", len(ground_points))
print("Non-ground points:", len(obstacle_points))

labels, clusters = cluster_obstacles(
    obstacle_points,
    eps=0.6,
    min_samples=5
)

print("Detected clusters:", len(clusters))

results = estimate_all_obstacles(clusters)

geometries = []

# Display ground in grey
ground_cloud = o3d.geometry.PointCloud()
ground_cloud.points = o3d.utility.Vector3dVector(
    ground_points.astype(np.float64)
)
ground_cloud.paint_uniform_color([0.5, 0.5, 0.5])

geometries.append(ground_cloud)

# Display clusters and bounding boxes
for i, cluster in enumerate(clusters):
    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        cluster.astype(np.float64)
    )

    cloud.paint_uniform_color([
        np.random.uniform(0.2, 1),
        np.random.uniform(0.2, 1),
        np.random.uniform(0.2, 1)
    ])

    geometries.append(cloud)
    geometries.append(create_bounding_box(cluster))

for result in results:
    print("\nObstacle:", result["id"])
    print("Centroid:", result["centroid"])
    print("Dimensions:",
          result["length"],
          result["width"],
          result["height"])
    print("Distance:", result["distance"])

o3d.visualization.draw_geometries(
    geometries,
    window_name="Complete LiDAR Obstacle Detection Pipeline"
)
