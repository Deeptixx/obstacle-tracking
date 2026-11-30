
from pathlib import Path
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.data.calibration import load_kitti_calibration


DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"
dataset = KITTIRawDataset(SEQUENCE_DIR)
calib = load_kitti_calibration(DATE_DIR)

frame = dataset.load_frame(0)

image = frame["image"].copy()
points = frame["points"]

P2 = calib["P2"]
R_rect = calib["R_rect"]
T_velo_cam = calib["T_velo_cam"]
points_h = np.column_stack((
    points[:, :3],
    np.ones(len(points))
))
camera_points = (R_rect @ T_velo_cam @ points_h.T).T
projected = (P2 @ camera_points.T).T

depth = camera_points[:, 2]
valid = depth > 0

pixels = np.zeros((len(points), 2))
pixels[valid] = projected[valid, :2] / projected[valid, 2:3]
height, width = image.shape[:2]

valid &= (
    (pixels[:, 0] >= 0) &
    (pixels[:, 0] < width) &
    (pixels[:, 1] >= 0) &
    (pixels[:, 1] < height)
)

pixels = pixels[valid].astype(np.int32)
valid_depth = depth[valid]

# Colour points by depth: near = red, far = blue
depth_normalized = np.clip(valid_depth / 50.0, 0, 1)
colours = cv2.applyColorMap(
    (depth_normalized * 255).astype(np.uint8),
    cv2.COLORMAP_JET
).reshape(-1, 3)

# Draw projected points
output = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

for (u, v), colour in zip(pixels, colours):
    cv2.circle(
        output,
        (u, v),
        2,
        tuple(int(c) for c in colour),
        -1
    )

# Save result
output_dir = ROOT / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "lidar_projection_0000000000.png"

cv2.imwrite(str(output_path), output)

print("\nLIDAR PROJECTION")
print("Original LiDAR points:", len(points))
print("Points projected inside image:", len(pixels))
print("Image dimensions:", width, "x", height)
print("Saved visualization:", output_path)
