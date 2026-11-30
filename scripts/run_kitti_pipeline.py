
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.lidar.preprocessing import validate_point_cloud, crop_roi, voxel_downsample
from src.lidar.ground_removal import remove_ground
from src.lidar.clustering import cluster_obstacles
from src.lidar.obstacle_estimation import estimate_all_obstacles
from src.lidar.obstacle_estimation import filter_obstacles


DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"
dataset = KITTIRawDataset(SEQUENCE_DIR)
frame = dataset.load_frame(0)

points = frame["points"]

print("\n KITTI LIDAR PIPELINE")
print("Frame:", frame["frame_id"])
print("Initial points:", len(points))
# 1. Validate
points = validate_point_cloud(points)
print("After validation:", len(points))

# 2. Crop region of interest
points = crop_roi(
    points,
    x_range=(0, 40),
    y_range=(-15, 15),
    z_range=(-3, 2)
)
print("After ROI crop:", len(points))

# 3. Voxel downsampling
points = voxel_downsample(points, voxel_size=0.15)
print("After voxel downsampling:", len(points))

# 4. Ground removal
obstacles, ground, plane = remove_ground(
    points,
    distance_threshold=0.2,
    ransac_n=3,
    num_iterations=1000
)

print("Ground points:", len(ground))
print("Obstacle points:", len(obstacles))
print("Ground plane:", plane)

# 5. DBSCAN clustering
labels, clusters = cluster_obstacles(
    obstacles,
    eps=0.5,
    min_samples=8
)

print("Detected clusters:", len(clusters))

all_estimates = estimate_all_obstacles(clusters)
estimates = filter_obstacles(all_estimates)

print("Raw clusters:", len(all_estimates))
print("Filtered obstacles:", len(estimates))

print("\n DETECTED OBSTACLES")

for i, obj in enumerate(estimates):
    print(f"\nObstacle {i}")
    print("Centroid:", obj["centroid"])
    print("Dimensions (L, W, H):",
          obj["length"], obj["width"], obj["height"])
    print("Distance:", round(obj["distance"], 2), "m")

print("\nkitti pipeline completed")
