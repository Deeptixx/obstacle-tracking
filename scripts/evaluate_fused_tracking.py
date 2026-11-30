
from pathlib import Path
import sys
import csv
import time
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.data.calibration import load_kitti_calibration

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

from src.camera.yolo_detector import YOLODetector

from src.fusion.association import associate_detections
from src.tracking.kalman_tracker import KalmanTracker



DATE_DIR = ROOT / "data" / "2011_09_26"

SEQUENCE_DIR = (
    DATE_DIR / "2011_09_26_drive_0001_sync"
)

RESULTS_DIR = ROOT / "results" / "evaluation"
PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

FRAME_INTERVAL = 0.1
IOU_THRESHOLD = 0.05

MAX_FRAMES = None

dataset = KITTIRawDataset(SEQUENCE_DIR)

calibration = load_kitti_calibration(DATE_DIR)

detector = YOLODetector(
    model_path="yolo11n.pt",
    confidence=0.35
)

tracker = KalmanTracker(
    max_distance=3.0,
    max_missed=5,
    min_hits=2
)

num_frames = len(dataset)

if MAX_FRAMES is not None:
    num_frames = min(num_frames, MAX_FRAMES)

if num_frames == 0:
    raise RuntimeError("No KITTI frames available.")
frame_metrics = []
object_metrics = []

track_history = defaultdict(list)

total_time = 0.0

total_camera = 0
total_lidar = 0
total_associations = 0

all_ious = []

print("\nSTARTING FUSED PIPELINE EVALUATION")
print("Frames:", num_frames)

for frame_idx in range(num_frames):

    start_time = time.perf_counter()

    frame = dataset.load_frame(frame_idx)

    rgb_image = frame["image"]

    camera_detections = detector.detect(rgb_image)

    lidar_points = frame.get(
        "points",
        frame.get("lidar")
    )

    if lidar_points is None:
        raise KeyError("LiDAR data missing from frame.")

    points = validate_point_cloud(lidar_points)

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

    valid_clusters = []
    valid_estimates = []

    for cluster_id, cluster in enumerate(clusters):

        estimate = estimate_all_obstacles([cluster])[0]

        filtered = filter_obstacles([estimate])

        if filtered:
            valid_clusters.append(cluster)
            valid_estimates.append(estimate)


    associations = associate_detections(
        valid_clusters,
        camera_detections,
        calibration,
        rgb_image.shape,
        iou_threshold=IOU_THRESHOLD
    )

    fused_positions = []
    fused_metadata = []

    for match in associations:

        cluster_id = match["cluster_id"]
        camera_id = match["camera_id"]

        estimate = valid_estimates[cluster_id]

        centroid = np.asarray(
            estimate["centroid"],
            dtype=float
        )

        fused_positions.append({
            "centroid": centroid
        })

        fused_metadata.append({
            "cluster_id": cluster_id,
            "camera_id": camera_id,
            "class_name": camera_detections[camera_id]["class_name"],
            "confidence": camera_detections[camera_id]["confidence"],
            "iou": float(match["iou"]),
            "distance": float(np.linalg.norm(centroid)),
            "x": float(centroid[0]),
            "y": float(centroid[1]),
            "z": float(centroid[2])
        })

    tracks = tracker.update(
        fused_positions,
        dt=FRAME_INTERVAL
    )

    frame_track_ids = set()

    for track in tracks:

        track_id = track["track_id"]

        frame_track_ids.add(track_id)

        detection_index = track["detection_index"]

        if detection_index is None:
            continue

        if detection_index >= len(fused_metadata):
            continue

        metadata = fused_metadata[detection_index]

        track_history[track_id].append({
            "frame": frame_idx,
            "distance": metadata["distance"],
            "class_name": metadata["class_name"]
        })

        metadata["track_id"] = track_id


    ious = [
        float(match["iou"])
        for match in associations
    ]

    all_ious.extend(ious)

    distances = [
        item["distance"]
        for item in fused_metadata
    ]

    near_count = sum(d < 10 for d in distances)
    medium_count = sum(10 <= d < 25 for d in distances)
    far_count = sum(25 <= d <= 40 for d in distances)


    for item in fused_metadata:

        object_metrics.append({
            "frame": frame_idx,
            "track_id": item.get("track_id", ""),
            "class_name": item["class_name"],
            "confidence": item["confidence"],
            "association_iou": item["iou"],
            "distance_m": item["distance"],
            "x": item["x"],
            "y": item["y"],
            "z": item["z"],
            "lidar_cluster_id": item["cluster_id"],
            "camera_detection_id": item["camera_id"]
        })


    processing_time = time.perf_counter() - start_time

    total_time += processing_time

    total_camera += len(camera_detections)
    total_lidar += len(valid_clusters)
    total_associations += len(associations)

    frame_metrics.append({
        "frame": frame_idx,
        "camera_detections": len(camera_detections),
        "lidar_clusters": len(valid_clusters),
        "associations": len(associations),
        "active_tracks": len(tracks),
        "near_objects": near_count,
        "medium_objects": medium_count,
        "far_objects": far_count,
        "mean_iou": float(np.mean(ious)) if ious else 0,
        "processing_time_ms": processing_time * 1000,
        "processing_fps": 1 / processing_time if processing_time > 0 else 0
    })

    print(
        f"Frame {frame_idx + 1:03d}/{num_frames:03d} | "
        f"Camera: {len(camera_detections):02d} | "
        f"LiDAR: {len(valid_clusters):02d} | "
        f"Fused: {len(associations):02d} | "
        f"Tracks: {len(tracks):02d} | "
        f"Time: {processing_time * 1000:.1f} ms"
    )


track_summary = []

for track_id, observations in track_history.items():

    observed_frames = [
        item["frame"]
        for item in observations
    ]

    classes = [
        item["class_name"]
        for item in observations
    ]

    track_summary.append({
        "track_id": track_id,
        "observations": len(observations),
        "first_frame": min(observed_frames),
        "last_frame": max(observed_frames),
        "observed_span_frames": (
            max(observed_frames) - min(observed_frames) + 1
        ),
        "most_common_class": max(
            set(classes),
            key=classes.count
        )
    })

def save_csv(path, rows):

    if not rows:
        print("No data to save:", path)
        return

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


save_csv(
    RESULTS_DIR / "frame_metrics.csv",
    frame_metrics
)

save_csv(
    RESULTS_DIR / "fused_object_metrics.csv",
    object_metrics
)

save_csv(
    RESULTS_DIR / "track_summary.csv",
    track_summary
)

avg_time_ms = (
    total_time / num_frames * 1000
)

avg_fps = (
    num_frames / total_time
    if total_time > 0 else 0
)

print("\nFUSED EVALUATION SUMMARY ")

print("Frames processed:", num_frames)

print("Total camera detections:", total_camera)
print("Total LiDAR clusters:", total_lidar)
print("Total fused associations:", total_associations)

print(
    "Average associations per frame:",
    round(total_associations / num_frames, 2)
)

print(
    "Average association IoU:",
    round(float(np.mean(all_ious)), 4)
    if all_ious else "N/A"
)

print(
    "Median association IoU:",
    round(float(np.median(all_ious)), 4)
    if all_ious else "N/A"
)

print("Unique observed track IDs:", len(track_summary))

print(
    "Average processing time (ms):",
    round(avg_time_ms, 2)
)

print(
    "Average processing FPS:",
    round(avg_fps, 2)
)

print("\nDistance distribution:")

print(
    "Near (<10m):",
    sum(item["near_objects"] for item in frame_metrics)
)

print(
    "Medium (10-25m):",
    sum(item["medium_objects"] for item in frame_metrics)
)

print(
    "Far (25-40m):",
    sum(item["far_objects"] for item in frame_metrics)
)



frames = [item["frame"] for item in frame_metrics]

plt.figure(figsize=(12, 5))

plt.plot(
    frames,
    [item["camera_detections"] for item in frame_metrics],
    label="Camera detections"
)

plt.plot(
    frames,
    [item["lidar_clusters"] for item in frame_metrics],
    label="LiDAR clusters"
)

plt.plot(
    frames,
    [item["associations"] for item in frame_metrics],
    label="Fused associations"
)

plt.xlabel("Frame")
plt.ylabel("Count")
plt.title("Camera-LiDAR Detection and Association Counts")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "detection_association_counts.png",
    dpi=200
)

plt.close()
plt.figure(figsize=(12, 5))

plt.plot(
    frames,
    [item["processing_time_ms"] for item in frame_metrics]
)

plt.axhline(
    avg_time_ms,
    linestyle="--",
    label=f"Mean: {avg_time_ms:.1f} ms"
)

plt.xlabel("Frame")
plt.ylabel("Processing time (ms)")
plt.title("Fused Pipeline Processing Time")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "processing_time.png",
    dpi=200
)

plt.close()

if all_ious:

    plt.figure(figsize=(8, 5))

    plt.hist(
        all_ious,
        bins=15,
        edgecolor="black"
    )

    plt.xlabel("Association IoU")
    plt.ylabel("Frequency")
    plt.title("Camera-LiDAR Association IoU Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "association_iou_distribution.png",
        dpi=200
    )

    plt.close()

all_distances = [
    item["distance_m"]
    for item in object_metrics
]

if all_distances:

    plt.figure(figsize=(8, 5))

    plt.hist(
        all_distances,
        bins=15,
        edgecolor="black"
    )

    plt.xlabel("Estimated distance (m)")
    plt.ylabel("Fused observations")
    plt.title("Fused Object Distance Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "distance_distribution.png",
        dpi=200
    )

    plt.close()

if track_summary:

    durations = [
        item["observations"]
        for item in track_summary
    ]

    plt.figure(figsize=(8, 5))

    plt.hist(
        durations,
        bins=min(15, max(1, len(set(durations)))),
        edgecolor="black"
    )

    plt.xlabel("Observed frames per track ID")
    plt.ylabel("Number of track IDs")
    plt.title("Track Observation Duration Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "track_duration_distribution.png",
        dpi=200
    )

    plt.close()


print("\nEvaluation plots saved in:", PLOTS_DIR)
print("EVALUATION COMPLETE")
