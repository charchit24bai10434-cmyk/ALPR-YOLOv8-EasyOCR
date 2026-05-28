"""Run ALPR on a video file."""
import argparse, cv2, sys
sys.path.append(".")
from src.detect import PlateDetector
from src.ocr import PlateOCR
from src.preprocess import preprocess_for_ocr
from src.postprocess import draw_detection, save_to_csv, build_record

parser = argparse.ArgumentParser(description="ALPR - Video")
parser.add_argument("--source", required=True)
parser.add_argument("--model", default="models/best.pt")
parser.add_argument("--save", action="store_true")
args = parser.parse_args()

detector = PlateDetector(args.model)
ocr = PlateOCR()
cap = cv2.VideoCapture(args.source)
records = []
frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1
    detections = detector.detect(frame)
    for det in detections:
        crop = detector.crop_plate(frame, det["bbox"])
        ocr_result = ocr.read(preprocess_for_ocr(crop))
        valid = ocr.validate_plate(ocr_result["text"])
        frame = draw_detection(frame, det["bbox"], ocr_result["text"], ocr_result["confidence"])
        records.append(build_record(f"frame_{frame_id}", ocr_result["text"],
                                    ocr_result["raw"], ocr_result["confidence"],
                                    det["confidence"], valid))
    cv2.imshow("ALPR", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
if args.save and records:
    save_to_csv(records, "results/video_detections.csv")
    print(f"Saved {len(records)} detections.")
