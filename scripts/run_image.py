"""Run ALPR on a single image."""
import argparse
import sys
sys.path.append(".")
from src.pipeline import ALPRPipeline

parser = argparse.ArgumentParser(description="ALPR - Single Image")
parser.add_argument("--source", required=True, help="Path to input image")
parser.add_argument("--model", default="models/best.pt")
parser.add_argument("--config", default="configs/config.yaml")
args = parser.parse_args()

pipeline = ALPRPipeline(model_path=args.model, config_path=args.config)
results = pipeline.run(args.source)

if not results:
    print("No license plates detected.")
else:
    for r in results:
        print(f"Plate : {r['plate_text']}")
        print(f"Conf  : {r['ocr_confidence']:.2f}")
        print(f"Valid : {r['valid']}")
        print("-" * 30)
