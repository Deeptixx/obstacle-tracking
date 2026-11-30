from pathlib import Path
import sys
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.lidar.preprocessing import (
    validate_point_cloud,
    crop_roi,
    voxel_downsample,
)
from src.lidar.ground_removal import remove_ground
from src.lidar.clustering import cluster_obstacles
from src.lidar.obstacle_estimation import (
    estimate_all_obstacles,
    filter_obstacles,
)

DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)
frame = dataset.load_frame(0)

points = validate_point_cloud(frame["points"])

points = crop_roi(
    points,
    x_range=(0, 40),
    y_range=(-15, 15),
    z_range=(-3, 2),
)

points = voxel_downsample(points, voxel_size=0.15)

obstacles, ground, plane = remove_ground(points)

labels, clusters = cluster_obstacles(obstacles)

# Estimate and filter each cluster while preserving its original index
detections = []

for cluster_id, cluster in enumerate(clusters):
    estimate = estimate_all_obstacles([cluster])[0]

    filtered = filter_obstacles([estimate])

    if filtered:
        detections.append({
            "cluster_id": cluster_id,
            "cluster": cluster,
            "estimate": filtered[0]
        })

geometries = []

# Ground points
ground_cloud = o3d.geometry.PointCloud()
ground_cloud.points = o3d.utility.Vector3dVector(ground[:, :3])
ground_cloud.paint_uniform_color([0.5, 0.5, 0.5])
geometries.append(ground_cloud)

# Only visualize clusters that passed filtering
for detection in detections:
    cluster = detection["cluster"]
    estimate = detection["estimate"]
    cluster_id = detection["cluster_id"]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(cluster[:, :3])

    colour = [
        (cluster_id * 0.37) % 1.0,
        (cluster_id * 0.61) % 1.0,
        (cluster_id * 0.83) % 1.0,
    ]

    cloud.paint_uniform_color(colour)
    geometries.append(cloud)

    bbox = cloud.get_axis_aligned_bounding_box()
    bbox.color = (1, 0, 0)
    geometries.append(bbox)

print("Raw clusters:", len(clusters))
print("Filtered detections:", len(detections))

for detection in detections:
    e = detection["estimate"]
    print(
        f"Cluster {detection['cluster_id']}: "
        f"distance={e['distance']:.2f}m, "
        f"dimensions=({e['length']:.2f}, "
        f"{e['width']:.2f}, {e['height']:.2f})"
    )

print("Opening 3D visualization")

o3d.visualization.draw_geometries(
    geometries,
    window_name="KITTI LiDAR Obstacle Clusters"
)