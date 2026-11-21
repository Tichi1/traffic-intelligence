import glob
import json
import os

import cv2
import numpy as np
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

from cameras import CAMERAS

load_dotenv()
model = get_model("route5-crops/1", api_key=os.environ["ROBOFLOW_API_KEY"])
zones = json.load(open("zones.json"))

box = sv.BoxAnnotator(thickness=2)
label = sv.LabelAnnotator(text_scale=0.4, text_padding=2)

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

tiles = []
for cam in CAMERAS:
    f = sorted(glob.glob(f"frames_raw/{safe(cam['name'])}_*.jpg"))[-1]
    frame = cv2.imread(f)
    x, y, w, h = zones[cam["name"]]
    crop = frame[y:y + h, x:x + w]

    det = sv.Detections.from_inference(model.infer(crop, confidence=0.4)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)
    names = det.data.get("class_name", [""] * len(det))
    labels = [f"{n} {c:.2f}" for n, c in zip(names, det.confidence)]
    img = label.annotate(box.annotate(crop.copy(), det), det, labels)

    # same width for every tile, keep the shape
    img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
    bar = np.zeros((30, 640, 3), np.uint8)
    t = os.path.basename(f)[:-4].rsplit("_", 1)[1]
    cv2.putText(bar, f"{cam['name'].replace('US 50 ', '')}  {t[:2]}:{t[2:4]}  |  {len(det)} vehicles",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    tiles.append(cv2.vconcat([bar, img]))
    print(f"{cam['name']:35} {len(det)} vehicles")

cv2.imwrite("detections_now.jpg", cv2.vconcat(tiles))
print("\n✅ Saved detections_now.jpg")