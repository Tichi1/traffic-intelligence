
import json
import os
import sys

import cv2
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

load_dotenv()

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "md331_clip.mp4"
CAMERA = sys.argv[2] if len(sys.argv) > 2 else "US 50 AT MD 331"
SECONDS = 10
MODEL_ID = "route5-crops/1"   # your fine-tuned RF-DETR

model = get_model(MODEL_ID, api_key=os.environ["ROBOFLOW_API_KEY"])
x, y, w, h = json.load(open("zones.json"))[CAMERA]

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
out = cv2.VideoWriter("output_" + os.path.basename(VIDEO),
                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

tracker = sv.ByteTrack(frame_rate=int(fps))
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=2)
seen_ids = set()

for i in range(int(fps * SECONDS)):
    ok, frame = cap.read()
    if not ok:
        break
    crop = frame[y:y + h, x:x + w]                     # same zone the model was trained on
    result = model.infer(crop, confidence=0.4)[0]
    det = sv.Detections.from_inference(result)
    det = det.with_nms(threshold=0.5, class_agnostic=True)   # removes double boxes on one vehicle
    det = tracker.update_with_detections(det)
    seen_ids.update(det.tracker_id.tolist())

    names = det.data.get("class_name", [""] * len(det))
    labels = [f"#{tid} {cls}" for tid, cls in zip(det.tracker_id, names)]
    img = box_annotator.annotate(crop.copy(), det)
    img = label_annotator.annotate(img, det, labels)
    cv2.rectangle(img, (0, 0), (260, 26), (0, 0, 0), -1)
    cv2.putText(img, f"in view: {len(det)}  unique: {len(seen_ids)}", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    out.write(img)

cap.release()
out.release()
print(f"✅ Saved output_{os.path.basename(VIDEO)} | {len(seen_ids)} unique vehicles tracked")