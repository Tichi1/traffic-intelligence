import glob
import os
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

from cameras import CAMERAS
from sun_utils import is_daylight

START = datetime(2026, 10, 18, 15, 2)   # official dataset start
COLS = 6                                 # frames per camera, spread over time
TILE_W, TILE_H = 480, 360
VEHICLES = {"car", "truck", "bus", "motorcycle"}
model = YOLO("yolo11m.pt")

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

rows = []
for cam in CAMERAS:
    # Daylight frames from this camera since the official start
    files = []
    for f in sorted(glob.glob(f"frames_raw/{safe(cam['name'])}_*.jpg")):
        _, d, t = os.path.basename(f)[:-4].rsplit("_", 2)
        ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
        if ts >= START and is_daylight(ts):
            files.append((ts, f))
    if len(files) > COLS:
        step = len(files) / COLS
        files = [files[int(i * step)] for i in range(COLS)]

    tiles = []
    for ts, f in files:
        r = model(f, imgsz=1280, verbose=False)[0]
        n = sum(1 for b in r.boxes if r.names[int(b.cls[0])] in VEHICLES)
        img = cv2.resize(r.plot(labels=False), (TILE_W, TILE_H))
        cv2.rectangle(img, (0, TILE_H - 30), (TILE_W, TILE_H), (0, 0, 0), -1)
        cv2.putText(img, f"{ts:%a %H:%M} | {n} vehicles", (8, TILE_H - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) < COLS:
        tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))

    # Camera name panel on the left
    label = np.zeros((TILE_H, 230, 3), np.uint8)
    words, line, y = cam["name"].replace("US 50 ", "").split(), "", 40
    for w in words:
        if len(line + " " + w) > 14:
            cv2.putText(label, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            line, y = w, y + 32
        else:
            line = (line + " " + w).strip()
    cv2.putText(label, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(label, f"{len(files)} frames", (10, TILE_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    rows.append(cv2.hconcat([label] + tiles))
    print(f"{cam['name']:35} {len(files)} frames")

cv2.imwrite("audit_timeline.jpg", cv2.vconcat(rows))
print("\n✅ Saved audit_timeline.jpg")