"""
ALPR Streamlit App
Automatic License Plate Recognition using YOLOv8 + EasyOCR
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import easyocr
import time
import pandas as pd
from datetime import datetime
import io

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ALPR — License Plate Recognition",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #aaa;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 2px solid #00C9FF;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .plate-text {
        font-size: 2.5rem;
        font-weight: 900;
        color: #00C9FF;
        letter-spacing: 6px;
        font-family: 'Courier New', monospace;
    }
    .conf-badge {
        background: #00C9FF22;
        border: 1px solid #00C9FF;
        border-radius: 20px;
        padding: 4px 16px;
        color: #00C9FF;
        font-size: 0.85rem;
        display: inline-block;
        margin-top: 8px;
    }
    .metric-card {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #333;
    }
    .stButton > button {
        background: linear-gradient(90deg, #00C9FF, #92FE9D);
        color: black;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        width: 100%;
    }
    .stButton > button:hover {
        opacity: 0.85;
        transform: translateY(-1px);
    }
    div[data-testid="stSidebar"] {
        background: #0f0f1a;
    }
    .step-label {
        background: #00C9FF;
        color: black;
        border-radius: 50%;
        width: 24px;
        height: 24px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        margin-right: 8px;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Load model (cached) ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    """Load trained YOLOv8 + EasyOCR."""
    from ultralytics import YOLO
    import os
    model_path = os.path.join(os.path.dirname(__file__), "best.pt")
    if not os.path.exists(model_path):
        st.error("❌ best.pt not found! Place your trained model in the ALPR-showcase folder.")
        st.stop()
    model = YOLO(model_path)
    reader = easyocr.Reader(["en"], gpu=False)
    return model, reader


# ── Core detection logic ────────────────────────────────────────────────────────
CHAR_FIX = {"O": "0", "Q": "0", "I": "1", "L": "1", "B": "8", "S": "5"}

def fix_plate(text: str) -> str:
    return "".join(CHAR_FIX.get(c, c) for c in text.upper()
                   if c.isalnum())

def run_alpr(image_np: np.ndarray, model, reader,
             det_conf: float, ocr_conf: float) -> dict:
    """ALPR pipeline using trained YOLOv8 + EasyOCR."""
    t0 = time.time()
    annotated = image_np.copy()
    plates = []
    h, w = image_np.shape[:2]

    results = model.predict(source=image_np, conf=det_conf, verbose=False)
    det_time = (time.time() - t0) * 1000
    seen_texts = set()

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            det_c = float(box.conf[0])
            pad = 6
            cx1=max(0,x1-pad); cy1=max(0,y1-pad)
            cx2=min(w,x2+pad); cy2=min(h,y2+pad)
            crop = image_np[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            ocr_res = reader.readtext(
                thresh,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
                detail=1, paragraph=False,
            )
            # Sort by x-coordinate (left to right) for correct reading order
            ocr_res = sorted(ocr_res, key=lambda r: r[0][0][0])
            raw_texts = [t for (_, t, c) in ocr_res if c >= ocr_conf]
            raw = " ".join(raw_texts)
            cleaned = fix_plate("".join(raw_texts))
            if len(cleaned) < 3 or cleaned in seen_texts:
                continue
            seen_texts.add(cleaned)

            avg_ocr_conf = float(np.mean([c for (_, _, c) in ocr_res if c >= ocr_conf])) if raw_texts else 0.0

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 100), 3)
            label = cleaned or "?"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(annotated, (x1, y1-th-14), (x1+tw+8, y1), (0, 255, 100), -1)
            cv2.putText(annotated, label, (x1+4, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)

            plates.append({
                "plate_text": cleaned, "raw_ocr": raw,
                "det_confidence": round(det_c, 3),
                "ocr_confidence": round(avg_ocr_conf, 3),
                "bbox": [x1, y1, x2, y2], "crop": crop, "preprocessed": thresh,
            })

    total_time = (time.time() - t0) * 1000
    return {"plates": plates, "annotated": annotated,
            "det_time_ms": round(det_time, 1), "total_time_ms": round(total_time, 1)}


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    det_conf = st.slider("Detection Confidence", 0.1, 0.95, 0.40, 0.05,
                         help="Minimum confidence for plate detection")
    ocr_conf = st.slider("OCR Confidence", 0.1, 0.95, 0.30, 0.05,
                         help="Minimum confidence for character recognition")

    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
- **Detection:** YOLOv8m
- **OCR:** EasyOCR
- **Dataset:** Indian License Plates
- **Team:** VIT Bhopal · 2025
    """)
    st.markdown("---")
    st.markdown("### 🔗 Links")
    st.markdown("[GitHub Repo](https://github.com/charchit24bai10434-cmyk/ALPR-YOLOv8-EasyOCR)")


# ── Main UI ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🚗 License Plate Recognition</div>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">YOLOv8 + EasyOCR · Deep Learning · Real-time Detection</div>',
            unsafe_allow_html=True)

# Load models with spinner
with st.spinner("🔄 Loading AI models (first run takes ~30s)..."):
    model, reader = load_models()
st.success("✅ Models loaded and ready!")

st.markdown("---")

# Input tabs
tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Use Camera"])

uploaded = None
with tab1:
    uploaded_file = st.file_uploader(
        "Upload a vehicle image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Upload any image with a visible license plate"
    )
    if uploaded_file:
        uploaded = Image.open(uploaded_file).convert("RGB")

with tab2:
    camera_image = st.camera_input("Take a photo")
    if camera_image:
        uploaded = Image.open(camera_image).convert("RGB")

# Run detection
if uploaded is not None:
    img_np = np.array(uploaded)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 📸 Input Image")
        st.image(uploaded, use_container_width=True)

    if st.button("🔍 Detect License Plate", use_container_width=True):
        with st.spinner("Running ALPR pipeline..."):
            output = run_alpr(img_bgr, model, reader, det_conf, ocr_conf)

        with col2:
            st.markdown("### 🎯 Detection Result")
            annotated_rgb = cv2.cvtColor(output["annotated"], cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("---")

        if output["plates"]:
            st.markdown("## 🏆 Recognized Plates")
            for i, p in enumerate(output["plates"]):
                c1, c2, c3 = st.columns([2, 1, 1])
                with c1:
                    st.markdown(f"""
                    <div class="result-box">
                        <div style="color:#aaa;font-size:0.85rem;margin-bottom:8px">
                            PLATE {i+1}
                        </div>
                        <div class="plate-text">{p['plate_text'] or '—'}</div>
                        <div class="conf-badge">
                            OCR Confidence: {p['ocr_confidence']*100:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown("**Cropped Plate**")
                    st.image(cv2.cvtColor(p["crop"], cv2.COLOR_BGR2RGB),
                             use_container_width=True)
                with c3:
                    st.markdown("**Preprocessed**")
                    st.image(p["preprocessed"], use_container_width=True)

            # Metrics row
            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Plates Found", len(output["plates"]))
            m2.metric("Detection Time", f"{output['det_time_ms']} ms")
            m3.metric("Total Time", f"{output['total_time_ms']} ms")
            m4.metric("Det. Confidence",
                      f"{output['plates'][0]['det_confidence']*100:.1f}%")

            # Export
            st.markdown("---")
            st.markdown("### 📥 Export Results")
            records = [{
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "plate_text": p["plate_text"],
                "raw_ocr": p["raw_ocr"],
                "det_confidence": p["det_confidence"],
                "ocr_confidence": p["ocr_confidence"],
            } for p in output["plates"]]
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False)
            st.download_button("⬇️ Download CSV", csv,
                               "alpr_results.csv", "text/csv")

            # Download annotated image
            annotated_pil = Image.fromarray(
                cv2.cvtColor(output["annotated"], cv2.COLOR_BGR2RGB))
            buf = io.BytesIO()
            annotated_pil.save(buf, format="PNG")
            st.download_button("🖼️ Download Annotated Image",
                               buf.getvalue(), "annotated.png", "image/png")
        else:
            st.warning("⚠️ No license plate detected. Try adjusting the confidence slider or use a clearer image.")

else:
    st.info("👆 Upload an image or use the camera to get started.")

    # Show pipeline steps when idle
    st.markdown("---")
    st.markdown("## 🔬 How It Works")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("1", "Input", "Upload any vehicle image (photo, CCTV, dashcam)"),
        ("2", "Detect", "YOLOv8 finds the license plate region in milliseconds"),
        ("3", "OCR", "EasyOCR reads the alphanumeric characters"),
        ("4", "Output", "Annotated image + plate text + CSV export"),
    ]
    for col, (num, title, desc) in zip([s1, s2, s3, s4], steps):
        col.markdown(f"""
        <div class="metric-card">
            <span class="step-label">{num}</span>
            <strong>{title}</strong><br>
            <small style="color:#aaa">{desc}</small>
        </div>
        """, unsafe_allow_html=True)
