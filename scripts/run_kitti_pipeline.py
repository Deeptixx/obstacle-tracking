
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.lidar.preprocessing import validate_point_cloud, crop_roi, voxel_downsample
from src.lidar.ground_removal import remove_ground
from src.lidar.clustering import cluster_obstacles
from src.lidar.obstacle_estimation import estimate_all_obstacles, filter_obstacles

DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)
frame = dataset.load_frame(0)
points = frame["points"]

print("\nKITTI LIDAR PIPELINE")
print("Frame:", frame["frame_id"])
print("Initial points:", len(points))

# 1. Validate
points = validate_point_cloud(points)
print("After validation:", len(points))

# 2. ROI crop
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

# 6. Estimate all clusters BEFORE filtering
all_estimates = estimate_all_obstacles(clusters)
print("\nNEAR-FIELD CLUSTER ANALYSIS ")

near_candidates = [
    obj for obj in all_estimates
    if obj["distance"] < 15
]

for obj in sorted(near_candidates, key=lambda x: x["distance"]):
    print(
        f"ID={obj['id']} | "
        f"Distance={obj['distance']:.2f}m | "
        f"Points={obj['point_count']} | "
        f"Dimensions="
        f"{obj['length']:.2f} x "
        f"{obj['width']:.2f} x "
        f"{obj['height']:.2f}m"
    )

print("\nBEFORE FILTERING ")
print("Raw estimates:", len(all_estimates))

def print_distance_distribution(objects, label):
    distances = np.array([obj["distance"] for obj in objects])

    print(f"\n{label}")
    print("Total:", len(distances))

    if len(distances) == 0:
        print("No candidates")
        return

    print("Closest:", round(float(distances.min()), 2), "m")
    print("Under 10 m:", int(np.sum(distances < 10)))
    print("10–25 m:", int(np.sum((distances >= 10) & (distances < 25))))
    print("25–40 m:", int(np.sum((distances >= 25) & (distances < 40))))

    print("\nClosest 10 candidates:")
    for obj in sorted(objects, key=lambda x: x["distance"])[:10]:
        print(
            f"Distance={obj['distance']:.2f}m | "
            f"Dimensions={obj['length']:.2f} x "
            f"{obj['width']:.2f} x {obj['height']:.2f}m"
        )

print_distance_distribution(all_estimates, "RAW CANDIDATES")

# 7. Apply existing filters
estimates = filter_obstacles(all_estimates,verbose=True)

print("\n AFTER FILTERING")
print("Filtered obstacles:", len(estimates))
print_distance_distribution(estimates, "FILTERED CANDIDATES")

print("\nPIPELINE COMPLETE")

