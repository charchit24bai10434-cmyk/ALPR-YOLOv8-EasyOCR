# 🚗 Automatic License Plate Recognition (ALPR)
### YOLOv8 + EasyOCR | Deep Learning | Computer Vision

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/EasyOCR-1.7%2B-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/OpenCV-4.6%2B-red?style=for-the-badge&logo=opencv" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
</p>

<p align="center">
  <b>A production-ready Automatic License Plate Recognition system built with state-of-the-art deep learning — YOLOv8 for real-time plate detection and EasyOCR for robust character recognition.</b>
</p>

---

## 📌 Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Results](#results)
- [Applications](#applications)
- [Team](#team)
- [References](#references)

---

## 🔍 Overview

This project implements an end-to-end **Automatic License Plate Recognition (ALPR)** pipeline designed for real-world conditions including varying lighting, plate orientations, blur, and diverse backgrounds. Optimized for **Indian license plates**.

### Key Features
- ⚡ **Real-time detection** using YOLOv8s (~75ms inference on T4 GPU, 8.1 GFLOPs)
- 🔤 **Robust OCR** via EasyOCR with multilingual support
- 🎥 **Image & Video support** — static frames and live video streams
- 📊 **Results export** — plates saved to CSV with timestamps
- 🧹 **Post-processing** — regex format validation + character correction (O↔0, I↔1)
- 🔬 **Modular codebase** — detection, OCR, utilities cleanly separated

---

## 🏗️ System Architecture

```
Input (Image / Video)
        │
        ▼
┌─────────────────────────────┐
│       Preprocessing         │  ← Grayscale, bilateral filter, Canny edges
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   YOLOv8 Plate Detection    │  ← Fine-tuned on Indian LP dataset (Roboflow)
│                             │  ← Outputs bounding boxes around plate ROI
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│      ROI Crop & Enhance     │  ← Crop + sharpen plate region
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│        EasyOCR (OCR)        │  ← Character recognition on cropped plate
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│       Post-Processing       │  ← Regex validation, char fixes, confidence filter
└──────────────┬──────────────┘
               │
               ▼
        Annotated Output + CSV Log
```

---

## 📁 Project Structure

```
ALPR-YOLOv8-EasyOCR/
│
├── 📓 notebooks/
│   ├── ALPR_Training.ipynb        # YOLOv8 model training pipeline
│   └── ALPR_Demo.ipynb            # End-to-end inference demo
│
├── 🐍 src/
│   ├── detect.py                  # YOLOv8 plate detection module
│   ├── ocr.py                     # EasyOCR character recognition module
│   ├── pipeline.py                # Full end-to-end ALPR pipeline
│   ├── preprocess.py              # Image preprocessing utilities
│   └── postprocess.py             # OCR post-processing & validation
│
├── ⚙️ configs/
│   └── config.yaml                # Model paths, thresholds, OCR settings
│
├── 📜 scripts/
│   ├── run_image.py               # Run ALPR on a single image
│   ├── run_video.py               # Run ALPR on a video file
│   └── export_results.py          # Export detections to CSV
│
├── 🤖 models/
│   └── best.pt                    # Trained YOLOv8 weights (download separately)
│
├── 📄 docs/
│   └── Project_Report.pdf         # Full academic project report
│
├── assets/                        # Sample images and demo outputs
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (recommended)
- Google Colab (for quick cloud-based runs)

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/ALPR-YOLOv8-EasyOCR.git
cd ALPR-YOLOv8-EasyOCR
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download model weights
Place `best.pt` in the `models/` directory. You can train your own (see [Model Training](#model-training)) or use the pretrained weights from the Colab notebook.

---

## 🚀 Usage

### Single image
```bash
python scripts/run_image.py --source assets/sample.jpg --model models/best.pt
```

### Video file
```bash
python scripts/run_video.py --source assets/sample.mp4 --model models/best.pt --save
```

### Python API
```python
from src.pipeline import ALPRPipeline

pipeline = ALPRPipeline(model_path="models/best.pt")
result = pipeline.run("assets/sample.jpg")

print(result["plate_text"])   # e.g., "MH12AB1234"
print(result["confidence"])   # e.g., 0.92
```

---

## 📦 Dataset

Trained on the **Indian License Plate** dataset from [Roboflow](https://roboflow.com/).

| Split | Images |
|-------|--------|
| Train | ~800   |
| Validation | ~80 |
| Test  | ~40    |

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("yolov5-fotiw").project("indian-license-plate-5n0vn")
dataset = project.version(1).download("yolov8")
```

---

## 🏋️ Model Training

Full pipeline: [`notebooks/ALPR_Training.ipynb`](notebooks/ALPR_Training.ipynb)

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data="Indian-License-Plate-1/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="alpr_yolov8s"
)
```

**Environment:** Google Colab · NVIDIA Tesla T4 · `torch==2.5.1+cu118` · `ultralytics==8.0.221`

---

## 📊 Results

| Metric | Value |
|--------|-------|
| mAP@0.5 | ~0.91 |
| Inference Speed | ~75ms / image (T4 GPU) |
| OCR Accuracy | ~88% on clear plates |
| End-to-end Latency | <200ms per frame |

---

## 🌍 Applications

| Domain | Use Case |
|--------|----------|
| 🅿️ Smart Parking | Automated vehicle entry/exit |
| 🛣️ Toll Collection | Barrier-free electronic tolling |
| 👮 Law Enforcement | Suspect vehicle tracking |
| 🚦 Traffic Monitoring | Congestion analysis |
| 🏭 Fleet Management | Logistics vehicle tracking |

---

## 👥 Team

**B.Tech CSE (AI & ML) · VIT Bhopal University · 2025**

| Name | Enrollment | Contribution |
|------|-----------|--------------|
| Anushka Thakur | 24BAI10438 | Problem Statement & Research |
| Charchit Bari | 24BAI10434 | System Requirements |
| Anshika Kumari | 24BAI10333 | Process Flow & Architecture |
| Mohit Kumar Mishra | 24BAI10174 | Model Training & Detection |
| Vishal Dubey | 24BAI10041 | Applications & Use Cases |
| Siddhi Sibangi Kar | 24BAI10280 | Documentation & Presentation |

**Guide:** Dr. Anil Kumar Yadav · **Chair:** Dr. Siddharth Singh Chouhan

---

## 📚 References

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [EasyOCR GitHub](https://github.com/JaidedAI/EasyOCR)
- [Roboflow Dataset](https://roboflow.com/)
- Redmon & Farhadi (2018). *YOLOv3: An Incremental Improvement.* arXiv:1804.02767

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Made with ❤️ by Team ALPR | VIT Bhopal University | 2025</p>
