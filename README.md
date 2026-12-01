# Camera–LiDAR Fusion for Obstacle Detection and Multi-Object Tracking

## Overview

A perception pipeline for autonomous vehicles that combines camera-based object detection with LiDAR-based 3D perception to detect, localize, and track surrounding obstacles.

The project uses the **KITTI Raw dataset** to develop and evaluate a camera–LiDAR perception workflow.

## Key Features

- **LiDAR Processing:** Point cloud filtering, region-of-interest cropping, voxel downsampling, ground plane removal, and DBSCAN clustering.
- **3D Obstacle Estimation:** Extracts obstacle centroids, dimensions, and distances from LiDAR clusters.
- **Camera Detection:** Uses YOLO11n to detect objects such as cars, pedestrians, trucks, and bicycles.
- **Sensor Fusion:** Projects LiDAR clusters into the camera image and associates detections using bounding-box IoU.
- **Multi-Object Tracking:** Uses Kalman filtering and Hungarian assignment to maintain object tracks across consecutive frames.
- **Evaluation:** Generates detection, association, tracking, distance-distribution, and processing-time statistics.

## Pipeline

```text
KITTI Camera Images + LiDAR Point Clouds
                  |
          LiDAR Preprocessing
                  |
       Ground Removal & Clustering
                  |
          3D Obstacle Estimation
                  |
Camera Images --> YOLO Object Detection
                  |
       Camera–LiDAR Association
                  |
          Multi-Object Tracking
                  |
        Evaluation & Visualization
```

## Tech Stack

Python · OpenCV · Open3D · NumPy · SciPy · Scikit-learn · Ultralytics YOLO · Matplotlib · Pandas

## Dataset

[KITTI Raw Dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php)

The project uses synchronized camera images and Velodyne LiDAR point clouds from a KITTI driving sequence.

Place the downloaded data under `data/`. Raw dataset files are excluded from GitHub.

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main components:

```bash
python scripts/run_kitti_pipeline.py
python scripts/visualize_kitti_clusters.py
python scripts/test_yolo.py
python scripts/test_fusion.py
python scripts/run_fused_tracking.py
python scripts/evaluate_fused_tracking.py
```

## Outputs

- LiDAR obstacle clusters and 3D bounding boxes
- Camera object detections
- Camera–LiDAR association visualizations
- Annotated multi-object tracking video
- Evaluation CSV files and performance plots

## Future Improvements

- More robust camera–LiDAR association
- Improved near-field obstacle detection
- Temporal sensor fusion
- Evaluation against annotated object-level ground truth

