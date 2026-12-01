
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.data.calibration import load_kitti_calibration
from src.camera.yolo_detector import YOLODetector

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

from src.fusion.association import (
    associate_detections,
    project_cluster_to_image,
    calculate_iou
)


DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)
calibration = load_kitti_calibration(DATE_DIR)

frame = dataset.load_frame(0)


detector = YOLODetector("yolo11n.pt", confidence=0.35)
camera_detections = detector.detect(frame["image"])


points = validate_point_cloud(frame["points"])

points = crop_roi(
    points,
    (0, 40),
    (-15, 15),
    (-3, 2)
)

points = voxel_downsample(points, voxel_size=0.15)

obstacles, ground, plane = remove_ground(points)

labels, clusters = cluster_obstacles(obstacles)


valid_clusters = []

for cluster_id, cluster in enumerate(clusters):

    estimate = estimate_all_obstacles([cluster])[0]

    if filter_obstacles([estimate]):
        valid_clusters.append((cluster_id, cluster))

clusters_for_fusion = [
    cluster for _, cluster in valid_clusters
]



print("\n CAMERA BOXES ")

for i, detection in enumerate(camera_detections):

    print(
        f"Camera {i}: {detection['class_name']} "
        f"confidence={detection['confidence']:.3f} "
        f"box={np.round(detection['bbox'], 1)}"
    )


projected_boxes = []

print("\n LIDAR PROJECTED BOXES")

for i, cluster in enumerate(clusters_for_fusion):

    bbox, pixels = project_cluster_to_image(
        cluster,
        calibration,
        frame["image"].shape
    )

    projected_boxes.append(bbox)

    print(
        f"LiDAR {i}: "
        f"original_cluster={valid_clusters[i][0]}, "
        f"pixels={len(pixels)}, "
        f"box={np.round(bbox, 1) if bbox is not None else None}"
    )



print("\n ALL CAMERA-LIDAR IoUs")

for lidar_id, lidar_bbox in enumerate(projected_boxes):

    if lidar_bbox is None:
        continue

    original_cluster_id = valid_clusters[lidar_id][0]

    for camera_id, detection in enumerate(camera_detections):

        iou = calculate_iou(
            lidar_bbox,
            detection["bbox"]
        )

        print(
            f"LiDAR cluster {original_cluster_id} "
            f"<-> Camera {camera_id} ({detection['class_name']}): "
            f"IoU={iou:.4f}"
        )


associations = associate_detections(
    clusters_for_fusion,
    camera_detections,
    calibration,
    frame["image"].shape
)



print("\n CAMERA-LIDAR FUSION")

print("Camera detections:", len(camera_detections))
print("Filtered LiDAR clusters:", len(clusters_for_fusion))
print("Associations:", len(associations))

output = cv2.cvtColor(
    frame["image"].copy(),
    cv2.COLOR_RGB2BGR
)



for match in associations:

    cluster_id = match["cluster_id"]
    camera_id = match["camera_id"]

    original_cluster_id = valid_clusters[cluster_id][0]
    detection = camera_detections[camera_id]

    print(
        f"LiDAR cluster {original_cluster_id} <-> "
        f"{detection['class_name']} "
        f"(IoU={match['iou']:.3f})"
    )

    x1, y1, x2, y2 = map(int, detection["bbox"])

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"{detection['class_name']} | LiDAR {original_cluster_id}",
        (x1, max(y1 - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )


output_dir = ROOT / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = (
    output_dir / "camera_lidar_fusion_0000000000.png"
)

cv2.imwrite(str(output_path), output)

print("\nSaved fusion image:", output_path)
