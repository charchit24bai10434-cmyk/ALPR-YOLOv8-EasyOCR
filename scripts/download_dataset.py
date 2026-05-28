"""
scripts/download_dataset.py
----------------------------
Downloads the Indian License Plate dataset from Roboflow.

Usage:
    python scripts/download_dataset.py --api-key YOUR_KEY
"""

import argparse
import os


def download(api_key: str, save_dir: str = "./data") -> None:
    """Download dataset using Roboflow API."""
    try:
        from roboflow import Roboflow
    except ImportError:
        raise ImportError("Run: pip install roboflow")

    print("📥 Connecting to Roboflow...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("yolov5-fotiw").project("indian-license-plate-5n0vn")
    version = project.version(1)

    print(f"📦 Downloading dataset to: {save_dir}/")
    dataset = version.download("yolov8", location=save_dir)
    print(f"✅ Dataset downloaded: {dataset.location}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Indian License Plate dataset from Roboflow"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var)"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./data",
        help="Directory to save the dataset"
    )
    args = parser.parse_args()

    if not args.api_key:
        print("❌ Error: Roboflow API key required.")
        print("   Use --api-key YOUR_KEY or set ROBOFLOW_API_KEY env variable.")
        exit(1)

    download(args.api_key, args.save_dir)
