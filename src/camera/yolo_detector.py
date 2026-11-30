
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path="yolo11n.pt", confidence=0.35):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, image):
        """
        Input: RGB image (NumPy array)
        Output: list of detections
        """
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                detections.append({
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "confidence": float(box.conf[0]),
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])]
                })

        return detections
