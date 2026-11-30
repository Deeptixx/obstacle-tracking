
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

from src.camera.yolo_detector import YOLODetector

from src.fusion.association import (
    associate_detections,
    project_cluster_to_image
)

from src.tracking.kalman_tracker import KalmanTracker

DATE_DIR = ROOT / "data" / "2011_09_26"

SEQUENCE_DIR = (
    DATE_DIR / "2011_09_26_drive_0001_sync"
)

OUTPUT_DIR = ROOT / "results" / "videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT_DIR / "kitti_fused_tracking.mp4"

VIDEO_FPS = 10
FRAME_INTERVAL = 0.1

MAX_FRAMES = None

IOU_THRESHOLD = 0.05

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
    raise RuntimeError("No KITTI frames found.")

first_frame = dataset.load_frame(0)

height, width = first_frame["image"].shape[:2]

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


total_time = 0.0
total_camera_detections = 0
total_lidar_clusters = 0
total_associations = 0
frames_written = 0


print("\nSTARTING CAMERA-LIDAR FUSED TRACKING")
print("Frames:", num_frames)

for frame_idx in range(num_frames):

    start_time = time.perf_counter()

    frame = dataset.load_frame(frame_idx)

    rgb_image = frame["image"]

    image = cv2.cvtColor(
        rgb_image.copy(),
        cv2.COLOR_RGB2BGR
    )

    camera_detections = detector.detect(rgb_image)

    total_camera_detections += len(camera_detections)

    lidar_points = frame.get(
        "points",
        frame.get("lidar")
    )

    if lidar_points is None:
        writer.release()
        raise KeyError("LiDAR data missing from dataset frame.")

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

    total_lidar_clusters += len(valid_clusters)

    associations = associate_detections(
        valid_clusters,
        camera_detections,
        calibration,
        rgb_image.shape,
        iou_threshold=IOU_THRESHOLD
    )

    total_associations += len(associations)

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

        fused_positions.append({"centroid":centroid})

        fused_metadata.append({
            "cluster": valid_clusters[cluster_id],
            "estimate": estimate,
            "camera_detection": camera_detections[camera_id],
            "iou": match["iou"]
        })

    tracks = tracker.update(
        fused_positions,
        dt=FRAME_INTERVAL
    )

    for track in tracks:

        detection_index = track["detection_index"]

        if detection_index is None:
            continue

        if detection_index >= len(fused_metadata):
            continue

        metadata = fused_metadata[detection_index]

        cluster = metadata["cluster"]
        estimate = metadata["estimate"]

        camera_detection = metadata["camera_detection"]

        track_id = track["track_id"]

        class_name = camera_detection["class_name"]
        confidence = camera_detection["confidence"]
        iou = metadata["iou"]

        centroid = np.asarray(
            estimate["centroid"],
            dtype=float
        )

        distance = np.linalg.norm(centroid)

        # Camera bounding box
        camera_bbox = camera_detection["bbox"]

        x1, y1, x2, y2 = np.round(
            camera_bbox
        ).astype(int)

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        # Consistent color for each track
        color = (
            int((track_id * 73) % 255),
            int((track_id * 137) % 255),
            int((track_id * 197) % 255)
        )

        # Draw camera detection box
        if x2 > x1 and y2 > y1:

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

        # Project associated LiDAR cluster
        lidar_bbox, pixels = project_cluster_to_image(
            cluster,
            calibration,
            rgb_image.shape
        )

        # Draw LiDAR projected box in green
        if lidar_bbox is not None:

            lx1, ly1, lx2, ly2 = np.round(
                lidar_bbox
            ).astype(int)

            lx1 = max(0, min(lx1, width - 1))
            lx2 = max(0, min(lx2, width - 1))
            ly1 = max(0, min(ly1, height - 1))
            ly2 = max(0, min(ly2, height - 1))

            if lx2 > lx1 and ly2 > ly1:

                cv2.rectangle(
                    image,
                    (lx1, ly1),
                    (lx2, ly2),
                    (0, 255, 0),
                    2
                )

        # Object label
        label = (
            f"ID {track_id} | {class_name} | "
            f"{distance:.1f}m"
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2
        )

        # Association information
        cv2.putText(
            image,
            f"YOLO:{confidence:.2f} IoU:{iou:.2f}",
            (x1, min(y2 + 18, height - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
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
        f"Camera: {len(camera_detections)} | "
        f"LiDAR: {len(valid_clusters)} | "
        f"Fused: {len(associations)} | "
        f"Tracks: {len(tracks)}",
        (15, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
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
        f"Camera: {len(camera_detections):02d} | "
        f"LiDAR: {len(valid_clusters):02d} | "
        f"Fused: {len(associations):02d} | "
        f"Tracks: {len(tracks):02d} | "
        f"Time: {processing_time * 1000:.1f} ms"
    )

writer.release()

print("\nCAMERA-LIDAR FUSED TRACKING SUMMARY")

print("Frames processed:", num_frames)
print("Frames written:", frames_written)

print("Total camera detections:", total_camera_detections)
print("Total LiDAR clusters:", total_lidar_clusters)
print("Total associations:", total_associations)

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
    print("Frame dimensions:", test_frame.shape)

cap.release()

if not success:
    raise RuntimeError("First video frame could not be decoded.")

if encoded_frames != frames_written:
    raise RuntimeError(
        f"Expected {frames_written} frames, got {encoded_frames}"
    )

print("\nFUSED TRACKING VIDEO VERIFIED")
