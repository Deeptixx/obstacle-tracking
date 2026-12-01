
from pathlib import Path
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.data.calibration import load_kitti_calibration

DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)
calib = load_kitti_calibration(DATE_DIR)

frame = dataset.load_frame(0)

print("\n KITTI LOADbER TEST")
print("Frame ID:", frame["frame_id"])
print("Image shape:", frame["image"].shape)
print("LiDAR shape:", frame["points"].shape)
print("Projection matrix:", calib["P2"].shape)
print("Rectification matrix:", calib["R_rect"].shape)
print("Velodyne transform:", calib["T_velo_cam"].shape)

assert frame["image"].ndim == 3
assert frame["points"].shape[1] == 4
assert calib["P2"].shape == (3, 4)
assert calib["R_rect"].shape == (4, 4)
assert calib["T_velo_cam"].shape == (4, 4)

print("\nKITTI LOADER TEST PASSED")
