
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.lidar.ground_removal import remove_ground

np.random.seed(42)

# Generate ground points around z = -1.5
ground = np.random.uniform(
    [-20, -10, -1.51],
    [20, 10, -1.49],
    size=(5000, 3)
)

# Generate an obstacle above the ground
obstacle = np.random.uniform(
    [4, 1, -1.0],
    [7, 3, 1.5],
    size=(1000, 3)
)

points = np.vstack([ground, obstacle])

obstacles, ground_points, plane = remove_ground(
    points,
    distance_threshold=0.05
)

print("Total points:", len(points))
print("Ground points:", len(ground_points))
print("Obstacle points:", len(obstacles))
print("Estimated plane:", plane)

assert len(ground_points) > 4500
assert len(obstacles) > 800

print("\nGROUND REMOVAL TEST PASSED")
