"""
detect.py
YOLOv8-based license plate detection module.
"""

from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


class PlateDetector:
    """Wraps a YOLOv8 model for license plate detection."""

    def __init__(self, weights_path: str, conf: float = 0.40,
                 iou: float = 0.45, device: str = "cpu"):
        weights = Path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, image: np.ndarray) -> list[dict]:
        """
        Run detection on a BGR image.
        Returns list of dicts: {bbox: [x1,y1,x2,y2], confidence: float}
        """
        results = self.model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf})
        return detections

    def crop_plate(self, image: np.ndarray, bbox: list) -> np.ndarray:
        """Crop the detected plate region from the image."""
        x1, y1, x2, y2 = bbox
        # Add small padding
        pad = 4
        h, w = image.shape[:2]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        return image[y1:y2, x1:x2]
