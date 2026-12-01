
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.lidar.obstacle_estimation import (
    estimate_obstacle,
    estimate_all_obstacles
)

np.random.seed(42)

# Synthetic obstacle with known dimensions
points = np.random.uniform(
    low=[4, 1, -1],
    high=[8, 3, 2],
    size=(1000, 3)
)

result = estimate_obstacle(points, cluster_id=0)

print("Obstacle ID:", result["id"])
print("Centroid:", result["centroid"])
print("Length:", result["length"])
print("Width:", result["width"])
print("Height:", result["height"])
print("Distance:", result["distance"])

assert abs(result["length"] - 4) < 0.1
assert abs(result["width"] - 2) < 0.1
assert abs(result["height"] - 3) < 0.1

print("\nOBSTACLE ESTIMATION TEST PASSED")
