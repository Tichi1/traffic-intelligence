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
polygons = json.load(open("polygons.json"))

SECONDS = 8
STEP = 3   # use every 3rd frame (10 per second)

for cam in CAMERAS:
    x, y, w, h = zones[cam["name"]]
    cap = cv2.VideoCapture(cam["stream_url"])
    tracker = sv.ByteTrack(frame_rate=10)
    tracks = {}   # track id -> list of (x, y) bottom-center points
    for i in range(30 * SECONDS):
        ok, frame = cap.read()
        if not ok:
            break
        if i % STEP:
            continue
        crop = frame[y:y + h, x:x + w]
        det = sv.Detections.from_inference(model.infer(crop, confidence=0.4)[0])
        det = det.with_nms(threshold=0.5, class_agnostic=True)
        det = tracker.update_with_detections(det)
        pts = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        for tid, (px, py) in zip(det.tracker_id, pts):
            tracks.setdefault(int(tid), []).append((float(px), float(py)))
    cap.release()

    print(f"\n{cam['name']}")
    for direction, poly in polygons.get(cam["name"], {}).items():
        path = np.array(poly, np.int32)
        moves = []
        for pts in tracks.values():
            if len(pts) < 4:
                continue
            start, end = pts[0], pts[-1]
            if cv2.pointPolygonTest(path, start, False) >= 0:
                moves.append(end[1] - start[1])   # + = moving down (toward camera)
        if not moves:
            print(f"   {direction:9} no cars tracked")
            continue
        away = sum(1 for m in moves if m < 0)
        toward = len(moves) - away
        verdict = "AWAY from camera" if away > toward else "TOWARD camera"
        print(f"   {direction:9} {len(moves)} cars → {away} away, {toward} toward  →  {verdict}")