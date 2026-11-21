import glob
import json
import os
import cv2
import numpy as np
from cameras import CAMERAS

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def minutes(path):
    t = os.path.basename(path)[:-4].rsplit("_", 1)[1]
    return int(t[:2]) * 60 + int(t[2:4])

TARGETS = [8 * 60, 11 * 60, 14 * 60, 17 * 60]
zones = json.load(open("zones.json"))
rows = []

for cam in CAMERAS:
    files = glob.glob(f"frames_label/{safe(cam['name'])}_*.jpg")
    x, y, w, h = zones[cam["name"]]
    tiles = []
    for target in TARGETS:
        f = min(files, key=lambda p: abs(minutes(p) - target))
        img = cv2.resize(cv2.imread(f), (640, 480))
        sx, sy = 640 / cv2.imread(f).shape[1], 480 / cv2.imread(f).shape[0]
        cv2.rectangle(img, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 3)
        t = os.path.basename(f)[:-4].rsplit("_", 1)[1]
        cv2.putText(img, f"{cam['name'].replace('US 50 ', '')}  {t[:2]}:{t[2:4]}", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(img)
    rows.append(cv2.hconcat(tiles))

cv2.imwrite("zones_preview.jpg", cv2.vconcat(rows))
print("✅ Saved zones_preview.jpg")