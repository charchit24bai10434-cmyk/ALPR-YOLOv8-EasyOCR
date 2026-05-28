"""Export all detections from outputs directory to a consolidated CSV."""
import csv, cv2, sys
from pathlib import Path
sys.path.append(".")
from src.pipeline import ALPRPipeline

pipeline = ALPRPipeline()
image_dir = Path("assets/")
all_records = []

for img_path in sorted(image_dir.glob("*.jpg")):
    results = pipeline.run(img_path)
    all_records.extend(results)
    print(f"Processed: {img_path.name} → {[r['plate_text'] for r in results]}")

print(f"\nTotal detections: {len(all_records)}")
