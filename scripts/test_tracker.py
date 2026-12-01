
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))
from src.tracking.kalman_tracker import KalmanTracker

tracker = KalmanTracker(
    max_distance=3.0,
    max_missed=5,
    min_hits=2
)

# Simulated detections across five frames
frames = [
    [{"centroid": [10.0, 2.0, 0.5]},
     {"centroid": [20.0, -3.0, 0.5]}],

    [{"centroid": [10.5, 2.0, 0.5]},
     {"centroid": [19.5, -3.0, 0.5]}],

    [{"centroid": [11.0, 2.0, 0.5]},
     {"centroid": [19.0, -3.0, 0.5]}],

    [{"centroid": [11.5, 2.0, 0.5]}],

    [{"centroid": [12.0, 2.0, 0.5]},
     {"centroid": [18.0, -3.0, 0.5]}]
]

for frame_id, detections in enumerate(frames):

    tracks = tracker.update(
        detections,
        dt=0.1
    )

    print(f"\nFrame {frame_id}")

    for track in tracks:
        print(
            f"ID={track['track_id']} "
            f"position=({track['x']:.2f}, {track['y']:.2f}) "
            f"velocity=({track['vx']:.2f}, {track['vy']:.2f}) "
            f"missed={track['missed']}"
        )
