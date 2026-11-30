
from pathlib import Path
import sys
import csv
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.lidar.preprocessing import (
    validate_point_cloud,
    crop_roi,
    voxel_downsample
)
from src.lidar.ground_removal import remove_ground
from src.lidar.clustering import cluster_obstacles
from src.lidar.obstacle_estimation import (
    estimate_all_obstacles,
    filter_obstacles
)
from src.tracking.kalman_tracker import KalmanTracker


DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "kitti_tracking_results.csv"

MAX_FRAMES = None  # None = process all frames

FRAME_INTERVAL = 0.1  # KITTI approximate 10 Hz




dataset = KITTIRawDataset(SEQUENCE_DIR)

tracker = KalmanTracker(
    max_distance=3.0,
    max_missed=5,
    min_hits=2
)

num_frames = len(dataset)

if MAX_FRAMES is not None:
    num_frames = min(num_frames, MAX_FRAMES)

print("Total frames:", num_frames)



csv_rows = []

total_processing_time = 0.0
total_detections = 0
total_track_observations = 0

for frame_idx in range(num_frames):

    start_time = time.perf_counter()

    frame = dataset.load_frame(frame_idx)

    # LiDAR preprocessing
    points = validate_point_cloud(frame["points"])

    points = crop_roi(
        points,
        (0, 40),
        (-15, 15),
        (-3, 2)
    )

    points = voxel_downsample(
        points,
        voxel_size=0.15
    )

    obstacles, ground, plane = remove_ground(points)

    labels, clusters = cluster_obstacles(obstacles)

    # Estimate and filter obstacles
    detections = []

    for cluster in clusters:

        estimate = estimate_all_obstacles([cluster])[0]

        if filter_obstacles([estimate]):
            detections.append(estimate)

    # Update tracker
    tracks = tracker.update(
        detections,
        dt=FRAME_INTERVAL
    )

    processing_time = time.perf_counter() - start_time

    total_processing_time += processing_time
    total_detections += len(detections)
    total_track_observations += len(tracks)

    # Save tracking records
    for track in tracks:

        csv_rows.append({
            "frame_id": frame["frame_id"],
            "track_id": track["track_id"],
            "x": track["x"],
            "y": track["y"],
            "vx": track["vx"],
            "vy": track["vy"],
            "age": track["age"],
            "hits": track["hits"],
            "missed": track["missed"],
            "processing_time_ms": processing_time * 1000
        })

    print(
        f"Frame {frame_idx + 1:03d}/{num_frames:03d} | "
        f"Detections: {len(detections):02d} | "
        f"Active tracks: {len(tracks):02d} | "
        f"Processing: {processing_time * 1000:.1f} ms"
    )


fieldnames = [
    "frame_id",
    "track_id",
    "x",
    "y",
    "vx",
    "vy",
    "age",
    "hits",
    "missed",
    "processing_time_ms"
]

with open(CSV_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(csv_rows)



average_time_ms = (
    total_processing_time / num_frames * 1000
    if num_frames else 0
)

print("\nKITTI TRACKING SUMMARY ")

print("Frames processed:", num_frames)
print("Total detections:", total_detections)
print("Track observations:", total_track_observations)
print("Average processing time (ms):", round(average_time_ms, 2))
print("Average FPS:", round(1000 / average_time_ms, 2) if average_time_ms else 0)
print("Saved tracking results:", CSV_PATH)
