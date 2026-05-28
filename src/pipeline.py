"""
pipeline.py
End-to-end ALPR pipeline combining detection + OCR + post-processing.
"""

import cv2
import yaml
import numpy as np
from pathlib import Path

from src.detect import PlateDetector
from src.ocr import PlateOCR
from src.preprocess import preprocess_for_ocr
from src.postprocess import draw_detection, save_to_csv, build_record


class ALPRPipeline:
    """Full Automatic License Plate Recognition pipeline."""

    def __init__(self, model_path: str = "models/best.pt",
                 config_path: str = "configs/config.yaml"):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        m = self.cfg["model"]
        self.detector = PlateDetector(
            weights_path=model_path,
            conf=m.get("confidence_threshold", 0.40),
            iou=m.get("iou_threshold", 0.45),
            device=m.get("device", "cpu"),
        )

        o = self.cfg["ocr"]
        self.ocr = PlateOCR(
            languages=o.get("languages", ["en"]),
            gpu=o.get("gpu", False),
            min_confidence=o.get("min_confidence", 0.30),
        )

        self.cfg_out = self.cfg.get("output", {})

    def run(self, image_input, image_name: str = "input") -> list[dict]:
        """
        Run full ALPR on an image.

        Args:
            image_input: file path (str/Path) or numpy BGR array
            image_name: label for CSV logging

        Returns:
            List of result dicts per detection
        """
        if isinstance(image_input, (str, Path)):
            image = cv2.imread(str(image_input))
            if image is None:
                raise ValueError(f"Could not read image: {image_input}")
            image_name = Path(image_input).name
        else:
            image = image_input

        detections = self.detector.detect(image)
        results = []
        annotated = image.copy()

        for det in detections:
            bbox = det["bbox"]
            det_conf = det["confidence"]

            crop = self.detector.crop_plate(image, bbox)
            processed_crop = preprocess_for_ocr(crop)

            ocr_result = self.ocr.read(processed_crop)
            text = ocr_result["text"]
            raw = ocr_result["raw"]
            ocr_conf = ocr_result["confidence"]
            valid = self.ocr.validate_plate(text)

            annotated = draw_detection(annotated, bbox, text, ocr_conf)

            record = build_record(image_name, text, raw, ocr_conf, det_conf, valid)
            results.append({**record, "bbox": bbox, "annotated_image": annotated})

        if self.cfg_out.get("save_csv") and results:
            csv_records = [{k: v for k, v in r.items()
                            if k not in ("bbox", "annotated_image")}
                           for r in results]
            save_to_csv(csv_records, self.cfg_out.get("csv_path", "results/detections.csv"))

        if self.cfg_out.get("save_annotated_image") and results:
            out_dir = Path(self.cfg_out.get("output_dir", "outputs/"))
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"annotated_{image_name}"
            cv2.imwrite(str(out_path), annotated)

        return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    pipeline = ALPRPipeline(model_path=args.model, config_path=args.config)
    results = pipeline.run(args.source)
    for r in results:
        print(f"Plate: {r['plate_text']} | Confidence: {r['ocr_confidence']:.2f} | Valid: {r['valid']}")
