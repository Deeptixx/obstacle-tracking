
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.lidar.clustering import cluster_obstacles

np.random.seed(42)

# Generate three spatially separated obstacles
obstacle_1 = np.random.normal(
    loc=[5, 2, 0],
    scale=0.15,
    size=(200, 3)
)

obstacle_2 = np.random.normal(
    loc=[12, -3, 0],
    scale=0.15,
    size=(180, 3)
)

obstacle_3 = np.random.normal(
    loc=[20, 4, 0],
    scale=0.15,
    size=(150, 3)
)

# Add random noise
noise = np.random.uniform(
    low=[0, -10, -2],
    high=[25, 10, 2],
    size=(30, 3)
)

points = np.vstack([
    obstacle_1,
    obstacle_2,
    obstacle_3,
    noise
])

labels, clusters = cluster_obstacles(
    points,
    eps=0.6,
    min_samples=8
)

print("Total points:", len(points))
print("Detected clusters:", len(clusters))
print("Noise points:", np.sum(labels == -1))

for i, cluster in enumerate(clusters):
    print(f"Cluster {i}: {len(cluster)} points")

assert len(clusters) == 3

print("\nDBSCAN TEST PASSED")
