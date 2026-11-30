
import numpy as np


def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two boxes:
    [x1, y1, x2, y2]
    """

    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection = max(0, x_right - x_left) * max(0, y_bottom - y_top)

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def project_cluster_to_image(cluster, calibration, image_shape):
    """
    Project one LiDAR cluster into the camera image.
    Returns its 2D bounding box and projected pixel points.
    """

    points_h = np.column_stack((
        cluster[:, :3],
        np.ones(len(cluster))
    ))

    camera_points = (
        calibration["R_rect"] @
        calibration["T_velo_cam"] @
        points_h.T
    ).T

    projected = (calibration["P2"] @ camera_points.T).T

    depth = camera_points[:, 2]
    valid = depth > 0

    projected_pixels = np.zeros((len(cluster), 2))
    projected_pixels[valid] = (
        projected[valid, :2] / projected[valid, 2:3]
    )

    height, width = image_shape[:2]

    valid &= (
        (projected_pixels[:, 0] >= 0) &
        (projected_pixels[:, 0] < width) &
        (projected_pixels[:, 1] >= 0) &
        (projected_pixels[:, 1] < height)
    )

    pixels = projected_pixels[valid]

    if len(pixels) < 3:
        return None, pixels

    bbox = [
        float(pixels[:, 0].min()),
        float(pixels[:, 1].min()),
        float(pixels[:, 0].max()),
        float(pixels[:, 1].max())
    ]

    return bbox, pixels


def associate_detections(
    lidar_clusters,
    camera_detections,
    calibration,
    image_shape,
    iou_threshold=0.05
):
    """
    Associate LiDAR clusters with YOLO detections.

    Greedy one-to-one matching based on IoU.
    """

    candidates = []

    for cluster_id, cluster in enumerate(lidar_clusters):
        lidar_bbox, pixels = project_cluster_to_image(
            cluster,
            calibration,
            image_shape
        )

        if lidar_bbox is None:
            continue

        for camera_id, detection in enumerate(camera_detections):
            iou = calculate_iou(
                lidar_bbox,
                detection["bbox"]
            )

            if iou >= iou_threshold:
                candidates.append((iou, cluster_id, camera_id))

    candidates.sort(reverse=True)

    used_clusters = set()
    used_cameras = set()
    associations = []

    for iou, cluster_id, camera_id in candidates:
        if cluster_id in used_clusters or camera_id in used_cameras:
            continue

        used_clusters.add(cluster_id)
        used_cameras.add(camera_id)

        associations.append({
            "cluster_id": cluster_id,
            "camera_id": camera_id,
            "iou": iou
        })

    return associations
