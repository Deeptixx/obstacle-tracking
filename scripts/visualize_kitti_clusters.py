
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

# Load frame
dataset = KITTIRawDataset(SEQUENCE_DIR)
frame = dataset.load_frame(0)

points = validate_point_cloud(frame["points"])

# Preprocessing
points = crop_roi(
    points,
    x_range=(0, 40),
    y_range=(-15, 15),
    z_range=(-3, 2),
)

points = voxel_downsample(points, voxel_size=0.15)

# Ground removal
obstacles, ground, plane = remove_ground(points)

# Clustering
labels, clusters = cluster_obstacles(obstacles)

# Estimate every cluster
all_estimates = estimate_all_obstacles(clusters)

# Filter all estimates
accepted = filter_obstacles(all_estimates)

accepted_ids = {obj["id"] for obj in accepted}

geometries = []

# Ground cloud
ground_cloud = o3d.geometry.PointCloud()
ground_cloud.points = o3d.utility.Vector3dVector(
    ground[:, :3]
)
ground_cloud.paint_uniform_color([0.45, 0.45, 0.45])
geometries.append(ground_cloud)

# Display every cluster
print("\nCLUSTER VISUALIZATION")

for cluster_id, cluster in enumerate(clusters):

    estimate = all_estimates[cluster_id]

    distance = estimate["distance"]
    is_accepted = cluster_id in accepted_ids
    is_near = distance < 10

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(cluster[:, :3])

    # Colour selection
    if is_near:
        colour = [1.0, 0.45, 0.0]  # Orange: near-field
        status = "NEAR"
    elif is_accepted:
        colour = [0.1, 0.8, 0.2]  # Green: accepted
        status = "ACCEPTED"
    else:
        colour = [0.9, 0.15, 0.15]  # Red: rejected
        status = "REJECTED"

    cloud.paint_uniform_color(colour)
    geometries.append(cloud)

    # Bounding box
    bbox = cloud.get_axis_aligned_bounding_box()
    bbox.color = colour
    geometries.append(bbox)

    # Label at cluster centroid
    label_position = estimate["centroid"] + np.array([0, 0, 0.3])

    label = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.25,
        origin=estimate["centroid"]
    )
    geometries.append(label)

    print(
        f"Cluster {cluster_id:02d} | "
        f"{status:8s} | "
        f"Distance={distance:.2f}m | "
        f"Points={len(cluster)} | "
        f"Dimensions="
        f"{estimate['length']:.2f} x "
        f"{estimate['width']:.2f} x "
        f"{estimate['height']:.2f}m"
    )

print("\nRaw clusters:", len(clusters))
print("Accepted:", len(accepted))
print("Rejected:", len(clusters) - len(accepted))

print("\nOrange clusters represent candidates within 10 metres.")
print("Opening 3D visualization...")

# Coordinate axes
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=2.0,
    origin=[0, 0, 0]
)
geometries.append(axes)

o3d.visualization.draw_geometries(
    geometries,
    window_name="KITTI - All Obstacle Clusters",
    width=1400,
    height=900
)
