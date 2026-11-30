
from pathlib import Path
import numpy as np


def read_calibration(path):
    calibration = {}

    with open(path, "r") as file:
        for line in file:
            if ":" not in line:
                continue

            key, values = line.split(":", 1)

            try:
                calibration[key.strip()] = np.array(
                    [float(x) for x in values.split()],
                    dtype=np.float64
                )
            except ValueError:
                continue

    return calibration


def load_kitti_calibration(date_dir):
    date_dir = Path(date_dir)

    camera = read_calibration(date_dir / "calib_cam_to_cam.txt")
    velo = read_calibration(date_dir / "calib_velo_to_cam.txt")

    P2 = camera["P_rect_02"].reshape(3, 4)
    R_rect = camera["R_rect_00"].reshape(3, 3)

    R = velo["R"].reshape(3, 3)
    T = velo["T"].reshape(3, 1)

    T_velo_cam = np.eye(4)
    T_velo_cam[:3, :3] = R
    T_velo_cam[:3, 3] = T.flatten()

    R_rect_4x4 = np.eye(4)
    R_rect_4x4[:3, :3] = R_rect

    return {
        "P2": P2,
        "R_rect": R_rect_4x4,
        "T_velo_cam": T_velo_cam
    }
