"""
preprocess.py
Image preprocessing utilities for ALPR pipeline.
"""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_bilateral_filter(gray: np.ndarray, d: int = 11,
                            sigma_color: int = 17, sigma_space: int = 17) -> np.ndarray:
    """Reduce noise while preserving edges."""
    return cv2.bilateralFilter(gray, d, sigma_color, sigma_space)


def detect_edges(filtered: np.ndarray, low: int = 30, high: int = 200) -> np.ndarray:
    """Apply Canny edge detection."""
    return cv2.Canny(filtered, low, high)


def sharpen_image(image: np.ndarray) -> np.ndarray:
    """Sharpen the cropped plate image for better OCR."""
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)


def preprocess_for_ocr(plate_crop: np.ndarray) -> np.ndarray:
    """
    Full preprocessing chain for OCR input:
    grayscale → sharpen → threshold.
    """
    if len(plate_crop.shape) == 3:
        gray = to_grayscale(plate_crop)
    else:
        gray = plate_crop
    sharpened = sharpen_image(gray)
    _, thresh = cv2.threshold(sharpened, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def full_preprocessing_pipeline(image: np.ndarray, cfg: dict) -> tuple:
    """
    Run full preprocessing pipeline.
    Returns: (gray, filtered, edges)
    """
    p = cfg.get("preprocessing", {})
    gray = to_grayscale(image)
    filtered = apply_bilateral_filter(
        gray,
        d=p.get("bilateral_d", 11),
        sigma_color=p.get("bilateral_sigma_color", 17),
        sigma_space=p.get("bilateral_sigma_space", 17),
    )
    edges = detect_edges(
        filtered,
        low=p.get("canny_low", 30),
        high=p.get("canny_high", 200),
    )
    return gray, filtered, edges
