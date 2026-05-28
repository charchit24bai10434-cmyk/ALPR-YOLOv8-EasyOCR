"""
utils.py
Utility functions: CSV logging, result display, config loading.
"""

import csv
import os
import cv2
import yaml
import numpy as np
from datetime import datetime
from typing import Optional


def save_to_csv(output_path: str, plate_text: str, confidence: float, source: str) -> None:
    """
    Append a detection result to a CSV log file.
    Creates the file with headers if it does not exist.
    """
    file_exists = os.path.isfile(output_path)
    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "source", "plate_text", "confidence"])
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": os.path.basename(source),
            "plate_text": plate_text,
            "confidence": f"{confidence:.4f}",
        })


def display_result(image: np.ndarray, plate_text: str, window_name: str = "ALPR Result") -> None:
    """Show annotated image using OpenCV window (local use only)."""
    cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_result_image(image: np.ndarray, output_path: str) -> None:
    """Save annotated image to disk."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"[✓] Saved result image: {output_path}")


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def draw_plate_text(image: np.ndarray, text: str, location: np.ndarray) -> np.ndarray:
    """
    Overlay extracted plate text on the original image near the detected plate.
    """
    annotated = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Bounding box for text placement
    x_vals = [pt[0][0] for pt in location]
    y_vals = [pt[0][1] for pt in location]
    x1, y1 = min(x_vals), min(y_vals)
    x2, y2 = max(x_vals), max(y_vals)

    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(annotated, text, (x1, y2 + 30), font, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    return annotated
