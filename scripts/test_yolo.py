
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import KITTIRawDataset
from src.camera.yolo_detector import YOLODetector

DATE_DIR = ROOT / "data" / "2011_09_26"
SEQUENCE_DIR = DATE_DIR / "2011_09_26_drive_0001_sync"

dataset = KITTIRawDataset(SEQUENCE_DIR)
frame = dataset.load_frame(0)

detector = YOLODetector(
    model_path="yolo11n.pt",
    confidence=0.35
)

detections = detector.detect(frame["image"])

output = cv2.cvtColor(frame["image"].copy(), cv2.COLOR_RGB2BGR)

print("\nYOLO CAMERA DETECTIONS")

for detection in detections:
    x1, y1, x2, y2 = map(int, detection["bbox"])

    name = detection["class_name"]
    confidence = detection["confidence"]

    print(f"{name}: {confidence:.3f}")

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"{name} {confidence:.2f}",
        (x1, max(y1 - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

output_dir = ROOT / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "yolo_detections_0000000000.png"

cv2.imwrite(str(output_path), output)

print("\nTotal detections:", len(detections))
print("Saved:", output_path)
