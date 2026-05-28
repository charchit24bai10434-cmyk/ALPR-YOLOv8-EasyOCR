"""
ocr.py
EasyOCR-based character recognition for license plates.
"""

import re
import easyocr
import numpy as np


CHAR_CORRECTIONS = {
    "O": "0", "Q": "0",
    "I": "1", "L": "1",
    "B": "8",
    "S": "5",
    "Z": "2",
}

PLATE_PATTERNS = [
    r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$",   # Standard Indian: MH12AB1234
    r"^[A-Z]{2}\d{2}[A-Z]{2}\d{4}$",
]


class PlateOCR:
    """Wraps EasyOCR for license plate text recognition."""

    def __init__(self, languages: list = None, gpu: bool = False,
                 min_confidence: float = 0.30):
        self.reader = easyocr.Reader(languages or ["en"], gpu=gpu)
        self.min_confidence = min_confidence

    def read(self, plate_crop: np.ndarray) -> dict:
        """
        Extract text from a cropped plate image.
        Returns dict: {text: str, confidence: float, raw: str}
        """
        results = self.reader.readtext(
            plate_crop,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,
        )
        if not results:
            return {"text": "", "confidence": 0.0, "raw": ""}

        # Concatenate all detected text segments
        texts, confs = [], []
        for (_, text, conf) in results:
            if conf >= self.min_confidence:
                texts.append(text.upper().strip())
                confs.append(conf)

        raw = "".join(texts)
        cleaned = self._clean(raw)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return {"text": cleaned, "confidence": avg_conf, "raw": raw}

    def _clean(self, text: str) -> str:
        """Apply character corrections and remove non-alphanumeric chars."""
        text = re.sub(r"[^A-Z0-9]", "", text.upper())
        corrected = ""
        for ch in text:
            corrected += CHAR_CORRECTIONS.get(ch, ch)
        return corrected

    def validate_plate(self, text: str) -> bool:
        """Check if the text matches known Indian plate formats."""
        return any(re.match(p, text) for p in PLATE_PATTERNS)
