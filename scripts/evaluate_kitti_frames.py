
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.lidar.preprocessing import validate_point_cloud, crop_roi, voxel_downsample
from src.lidar.ground_removal import remove_ground
from src.lidar.clustering import cluster_obstacles
from src.lidar.obstacle_estimation import (
    estimate_all_obstacles,
    filter_obstacles
)

DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)

NUM_FRAMES = min(20, len(dataset))

results = []

print("\n MULTI-FRAME EVALUATION")

for frame_index in range(NUM_FRAMES):
    start = time.perf_counter()

    frame = dataset.load_frame(frame_index)

    points = validate_point_cloud(frame["points"])

    points = crop_roi(
        points,
        x_range=(0, 40),
        y_range=(-15, 15),
        z_range=(-3, 2)
    )

    points = voxel_downsample(points, voxel_size=0.15)

    obstacles, ground, plane = remove_ground(points)

    labels, clusters = cluster_obstacles(
        obstacles,
        eps=0.5,
        min_samples=8
    )

    estimates = estimate_all_obstacles(clusters)
    detections = filter_obstacles(estimates)

    elapsed = time.perf_counter() - start

    results.append({
        "frame": frame["frame_id"],
        "input_points": len(frame["points"]),
        "ground_points": len(ground),
        "obstacle_points": len(obstacles),
        "clusters": len(clusters),
        "detections": len(detections),
        "time_ms": elapsed * 1000
    })

    print(
        f"Frame {frame_index:02d} | "
        f"Clusters: {len(clusters):3d} | "
        f"Detections: {len(detections):3d} | "
        f"Time: {elapsed * 1000:.1f} ms"
    )

print("\n SUMMARY")

print("Frames processed:", len(results))
print("Average clusters:", np.mean([r["clusters"] for r in results]))
print("Average detections:", np.mean([r["detections"] for r in results]))
print("Average processing time (ms):",
      np.mean([r["time_ms"] for r in results]))
print("Total processing time (s):",
      sum(r["time_ms"] for r in results) / 1000)

# Save CSV
import csv

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "kitti_multiframe_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("Results saved to:", csv_path)
