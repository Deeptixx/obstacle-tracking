
import numpy as np
import open3d as o3d
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.lidar.clustering import cluster_obstacles

np.random.seed(42)

centers = [
    [5, 2, 0],
    [12, -3, 0],
    [20, 4, 0]
]

points = np.vstack([
    np.random.normal(center, 0.15, size=(200, 3))
    for center in centers
])

labels, clusters = cluster_obstacles(
    points,
    eps=0.6,
    min_samples=8
)

colors = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0]
]

geometries = []

for i, cluster in enumerate(clusters):
    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        cluster.astype(np.float64)
    )

    cloud.paint_uniform_color(
        colors[i % len(colors)]
    )

    geometries.append(cloud)

o3d.visualization.draw_geometries(
    geometries,
    window_name="DBSCAN Obstacle Clusters"
)
