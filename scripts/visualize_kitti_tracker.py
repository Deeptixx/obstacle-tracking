
from pathlib import Path
import sys
import cv2
import numpy as np
import time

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

from src.fusion.association import project_cluster_to_image
from src.tracking.kalman_tracker import KalmanTracker
DATE_DIR = ROOT / "data" / "2011_09_26"

SEQUENCE_DIR = (
    DATE_DIR / "2011_09_26_drive_0001_sync"
)

OUTPUT_DIR = ROOT / "results" / "videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT_DIR / "kitti_obstacle_tracking.mp4"

FRAME_INTERVAL = 0.1
VIDEO_FPS = 10

MAX_FRAMES = None  # None processes all frames
dataset = KITTIRawDataset(SEQUENCE_DIR)
calibration = load_kitti_calibration(DATE_DIR)

tracker = KalmanTracker(
    max_distance=3.0,
    max_missed=5,
    min_hits=2
)

num_frames = len(dataset)

if MAX_FRAMES is not None:
    num_frames = min(num_frames, MAX_FRAMES)

if num_frames == 0:
    raise RuntimeError("No frames found in the KITTI dataset.")

first_frame = dataset.load_frame(0)

height, width = first_frame["image"].shape[:2]

# MP4 encoding is more reliable with even dimensions.
video_width = width + (width % 2)
video_height = height + (height % 2)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(VIDEO_PATH),
    fourcc,
    VIDEO_FPS,
    (video_width, video_height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

print("Starting KITTI tracking visualization...")
print("Frames:", num_frames)
print("Video resolution:", video_width, "x", video_height)
total_time = 0.0
total_detections = 0
frames_written = 0

for frame_idx in range(num_frames):

    start_time = time.perf_counter()

    frame = dataset.load_frame(frame_idx)

    image = cv2.cvtColor(
        frame["image"].copy(),
        cv2.COLOR_RGB2BGR
    )
    lidar_points = frame.get("points", frame.get("lidar"))

    if lidar_points is None:
        writer.release()
        raise KeyError(
            "LiDAR data not found. Expected 'points' or 'lidar' in frame."
        )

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

    detections = []
    valid_clusters = []

    for cluster_id, cluster in enumerate(clusters):

        estimate = estimate_all_obstacles([cluster])[0]

        filtered = filter_obstacles([estimate])

        if filtered:
            detections.append(estimate)
            valid_clusters.append(cluster)

    total_detections += len(detections)

    tracks = tracker.update(
        detections,
        dt=FRAME_INTERVAL
    )

    for track in tracks:

        detection_index = track["detection_index"]

        if detection_index is None:
            continue

        if detection_index >= len(valid_clusters):
            continue

        cluster = valid_clusters[detection_index]

        projection = project_cluster_to_image(
            cluster,
            calibration,
            frame["image"].shape
        )

        # Support either (bbox, pixels) or dictionary return format.
        if projection is None:
            continue

        if isinstance(projection, dict):
            bbox = projection.get("bbox")
        else:
            bbox, pixels = projection

        if bbox is None:
            continue

        x1, y1, x2, y2 = np.round(bbox).astype(int)

        # Keep coordinates inside the image.
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        track_id = track["track_id"]
        color = (
            int((track_id * 73) % 255),
            int((track_id * 137) % 255),
            int((track_id * 197) % 255)
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        distance = np.linalg.norm(
            cluster[:, :3].mean(axis=0)
        )

        label = f"Track {track_id} | D={distance:.1f}m"

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )
    cv2.putText(
        image,
        f"Frame: {frame_idx + 1}/{num_frames}",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        image,
        f"Detections: {len(detections)} | Tracks: {len(tracks)}",
        (15, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    image = cv2.copyMakeBorder(
        image,
        0,
        video_height - height,
        0,
        video_width - width,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    writer.write(image)
    frames_written += 1

    processing_time = time.perf_counter() - start_time
    total_time += processing_time

    print(
        f"Frame {frame_idx + 1:03d}/{num_frames:03d} | "
        f"Detections: {len(detections):02d} | "
        f"Tracks: {len(tracks):02d} | "
        f"Time: {processing_time * 1000:.1f} ms"
    )

writer.release()

print("\nTRACKING VIDEO SUMMARY")

print("Frames processed:", num_frames)
print("Frames written:", frames_written)
print("Total detections:", total_detections)

print(
    "Average processing time (ms):",
    round(total_time / num_frames * 1000, 2)
)

print(
    "Average processing FPS:",
    round(num_frames / total_time, 2)
    if total_time > 0 else 0
)

print("Video saved:", VIDEO_PATH)
print(
    "Video size (MB):",
    round(VIDEO_PATH.stat().st_size / (1024 * 1024), 2)
)



cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Generated video cannot be opened.")

encoded_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

success, test_frame = cap.read()

print("\nVIDEO VERIFICATION")

print("Video opened:", cap.isOpened())
print("Encoded frames:", encoded_frames)
print("First frame decoded:", success)

if success:
    print("Decoded frame shape:", test_frame.shape)

cap.release()

if not success:
    raise RuntimeError(
        "Video was generated but its first frame cannot be decoded."
    )

if encoded_frames != frames_written:
    raise RuntimeError(
        f"Frame count mismatch: expected {frames_written}, "
        f"got {encoded_frames}"
    )

print("\nVideo verification successful")
