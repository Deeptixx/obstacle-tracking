
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))


from src.lidar.preprocessing import (
    validate_point_cloud,
    crop_roi,
    voxel_downsample
)


# Generate synthetic LiDAR measurements
np.random.seed(42)

points = np.random.uniform(
    low=[-10, -30, -5, 0],
    high=[60, 30, 5, 255],
    size=(10000, 4)
).astype(np.float32)

# Introduce one invalid measurement
points[0, 0] = np.nan

print("Original points:", len(points))

cleaned = validate_point_cloud(points)
print("After validation:", len(cleaned))

cropped = crop_roi(cleaned)
print("After ROI filtering:", len(cropped))

downsampled = voxel_downsample(
    cropped,
    voxel_size=0.15
)

print("After voxel downsampling:", len(downsampled))

assert len(cleaned) == 9999
assert downsampled.shape[1] == 3

print("\nPREPROCESSING TEST PASSED")
