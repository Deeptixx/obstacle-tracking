
from pathlib import Path

import cv2
import numpy as np


class KITTIRawDataset:
    def __init__(self, sequence_dir):
        self.sequence_dir = Path(sequence_dir)

        self.image_dir = self.sequence_dir / "image_02" / "data"
        self.lidar_dir = self.sequence_dir / "velodyne_points" / "data"

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        if not self.lidar_dir.exists():
            raise FileNotFoundError(f"LiDAR directory not found: {self.lidar_dir}")

        self.image_files = sorted(self.image_dir.glob("*.png"))
        self.lidar_files = sorted(self.lidar_dir.glob("*.bin"))

        self.image_ids = {p.stem for p in self.image_files}
        self.lidar_ids = {p.stem for p in self.lidar_files}
        self.frame_ids = sorted(self.image_ids & self.lidar_ids)

        if not self.frame_ids:
            raise RuntimeError("No matching camera and LiDAR frames found.")

        print(f"Camera frames: {len(self.image_files)}")
        print(f"LiDAR frames: {len(self.lidar_files)}")
        print(f"Matched frames: {len(self.frame_ids)}")

    def __len__(self):
        return len(self.frame_ids)

    def load_frame(self, index):
        frame_id = self.frame_ids[index]

        image_path = self.image_dir / f"{frame_id}.png"
        lidar_path = self.lidar_dir / f"{frame_id}.bin"

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)

        return {
            "frame_id": frame_id,
            "image": image,
            "points": points
        }
