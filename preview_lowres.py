import glob
import json
import cv2
import numpy as np

ZONES = json.load(open("zones_lowres.json"))
POLYGONS = json.load(open("polygons_lowres.json"))
COLORS = {"eastbound": (0, 160, 0), "westbound": (200, 80, 160)}   # green / purple
SCALE = 3


def pick(cam, hours):
    """Newest 352x240 photo of this camera taken in one of these hours."""
    safe = cam.replace(" ", "_")
    for f in sorted(glob.glob(f"frames_raw/{safe}_*.jpg"), reverse=True):
        hour = int(f.rsplit("_", 1)[1][:2])
        img = cv2.imread(f)
        if hour in hours and img.shape[:2] == (240, 352):
            return img
    return None


def draw(frame, cam):
    """Crop with the new low-res zone and draw the new polygons, 3x bigger."""
    x, y, w, h = ZONES[cam]
    crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE)
    for d, pts in POLYGONS[cam].items():
        p = (np.array(pts) * SCALE).astype(np.int32)
        cv2.polylines(crop, [p], True, COLORS[d], 2)
    return crop


tiles = []
for cam in ZONES:
    day = pick(cam, range(10, 16))                              # 10am-3pm
    night = pick(cam, list(range(19, 24)) + list(range(0, 6)))  # 7pm-5am
    pair = [draw(f, cam) for f in (day, night) if f is not None]
    row = cv2.hconcat(pair)
    cv2.putText(row, cam + "   DAY | NIGHT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(cv2.resize(row, (1280, int(1280 * row.shape[0] / row.shape[1]))))

cv2.imwrite("preview_lowres.jpg", cv2.vconcat(tiles))
print("✅ Saved preview_lowres.jpg")