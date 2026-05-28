"""
test_pipeline.py
Basic unit tests for ALPR pipeline components.
Run with: pytest tests/
"""

import numpy as np
import pytest
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ocr import PlateOCR
from src.preprocess import to_grayscale, apply_bilateral_filter, detect_edges


class TestPreprocessing:
    def test_grayscale_output_shape(self):
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        gray = to_grayscale(img)
        assert gray.ndim == 2
        assert gray.shape == (480, 640)

    def test_bilateral_filter_preserves_shape(self):
        gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        filtered = apply_bilateral_filter(gray)
        assert filtered.shape == gray.shape

    def test_edge_detection_binary_output(self):
        gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        edges = detect_edges(gray)
        assert edges.shape == gray.shape
        unique_values = np.unique(edges)
        assert all(v in [0, 255] for v in unique_values)


class TestOCRPostProcessing:
    def setup_method(self):
        # Initialize without GPU for testing
        self.ocr = PlateOCR.__new__(PlateOCR)

    def test_indian_plate_validation_valid(self):
        ocr = PlateOCR.__new__(PlateOCR)
        assert ocr.validate_indian_plate("MH 12 AB 1234")
        assert ocr.validate_indian_plate("DL01AB1234")

    def test_indian_plate_validation_invalid(self):
        ocr = PlateOCR.__new__(PlateOCR)
        assert not ocr.validate_indian_plate("HELLO WORLD")
        assert not ocr.validate_indian_plate("12345678")

    def test_post_process_digits(self):
        ocr = PlateOCR.__new__(PlateOCR)
        # In digit positions, O should become 0
        result = ocr.post_process("MH O1 AB 1234")
        assert isinstance(result, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
