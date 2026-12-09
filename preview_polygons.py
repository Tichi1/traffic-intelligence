import json
import cv2
import numpy as np
from cameras import CAMERAS

zones = json.load(open("zones.json"))
polygons = json.load(open("polygons_v3.json"))
COLORS = {"eastbound": (0, 160, 0), "westbound": (200, 80, 160)}   # green / purple

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

tiles = []
for cam in CAMERAS:
    frame = cv2.imread(f"references/{safe(cam['name'])}.jpg")
    x, y, w, h = zones[cam["name"]]
    crop = frame[y:y + h, x:x + w].copy()
    overlay = crop.copy()
    for direction, pts in polygons.get(cam["name"], {}).items():
        p = np.array(pts, np.int32)
        cv2.fillPoly(overlay, [p], COLORS[direction])
        cv2.polylines(crop, [p], True, COLORS[direction], 2)
        cx, cy = p.mean(axis=0).astype(int)
        cv2.putText(crop, direction[:4].upper(), (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
    crop = cv2.addWeighted(overlay, 0.3, crop, 0.7, 0)
    crop = cv2.resize(crop, (640, int(640 * crop.shape[0] / crop.shape[1])))
    bar = np.zeros((30, 640, 3), np.uint8)
    cv2.putText(bar, cam["name"].replace("US 50 ", ""), (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    tiles.append(cv2.vconcat([bar, crop]))

cv2.imwrite("polygons_preview.jpg", cv2.vconcat(tiles))
print("✅ Saved polygons_preview.jpg")