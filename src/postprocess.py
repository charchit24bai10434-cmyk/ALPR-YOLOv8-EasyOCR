"""
postprocess.py
Post-processing utilities: annotation drawing, CSV export.
"""

import csv
import datetime
from pathlib import Path

import cv2
import numpy as np


def draw_detection(image: np.ndarray, bbox: list, text: str,
                   confidence: float, color: tuple = (0, 255, 0)) -> np.ndarray:
    """Draw bounding box and plate text on the image."""
    img = image.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    label = f"{text} ({confidence:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Background rectangle for text
    cv2.rectangle(img, (x1, y1 - th - baseline - 6), (x1 + tw, y1), color, -1)
    cv2.putText(img, label, (x1, y1 - baseline - 3),
                font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return img


def save_to_csv(records: list[dict], csv_path: str):
    """Save detection records to a CSV file."""
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["timestamp", "image", "plate_text", "raw_ocr",
                  "ocr_confidence", "det_confidence", "valid"]
    file_exists = Path(csv_path).exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)


def build_record(image_name: str, plate_text: str, raw_ocr: str,
                 ocr_conf: float, det_conf: float, valid: bool) -> dict:
    """Build a record dict for CSV export."""
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "image": image_name,
        "plate_text": plate_text,
        "raw_ocr": raw_ocr,
        "ocr_confidence": round(ocr_conf, 4),
        "det_confidence": round(det_conf, 4),
        "valid": valid,
    }
