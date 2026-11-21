"""
Night mask for a camera whose oncoming side is blown out by headlights at night.

  python3 night_mask.py "US 50 AT MD 202"

Step 1: shows a recent night frame (cropped to the camera's zone, 2x zoom) with the
        polygons. Click the corners of the area to KEEP at night (the taillight lanes).
          Left click = add corner   z = undo   Enter = save   Esc = cancel
        Everything outside that shape is blacked out at night.
        Saved to night_masks.json (crop coordinates, same as polygons.json).

Step 2: makes 10 night crops for labeling with the mask applied
        (7 from 5-8pm, 3 other night hours, different dates) -> night_crops_masked/
"""
import glob
import json
import os
import random
import sys
from datetime import datetime

import cv2
import numpy as np

from sun_utils import is_daylight

CAM = sys.argv[1] if len(sys.argv) > 1 else "US 50 AT MD 202"
SCALE = 2
random.seed(11)


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def apply_mask(crop, pts):
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    return cv2.bitwise_and(crop, crop, mask=mask)


zones = json.load(open("zones.json"))
polys = json.load(open("polygons.json"))
x, y, w, h = zones[CAM]

# night frames for this camera
frames = []
for f in glob.glob(f"frames_raw/{safe(CAM)}_*.jpg"):
    d, t = os.path.basename(f)[:-4].rsplit("_", 2)[1:]
    ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
    if not is_daylight(ts):
        frames.append((f, ts))
frames.sort(key=lambda p: p[1])
if not frames:
    sys.exit("No night frames found for " + CAM)

# ---------- Step 1: draw the area to keep ----------
evening = [p for p in frames if 17 <= p[1].hour < 20]
show_path = (evening or frames)[-1][0]
base = cv2.resize(cv2.imread(show_path)[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE,
                  interpolation=cv2.INTER_CUBIC)
colors = {"eastbound": (255, 120, 0), "westbound": (0, 140, 255)}
pts = []


def redraw():
    img = base.copy()
    for d, p in polys.get(CAM, {}).items():
        cv2.polylines(img, [(np.array(p) * SCALE).astype(np.int32)], True, colors[d], 2)
    if pts:
        cv2.polylines(img, [np.array(pts, np.int32)], len(pts) > 2, (0, 255, 0), 2)
        for q in pts:
            cv2.circle(img, q, 4, (0, 255, 0), -1)
    cv2.putText(img, "click corners of the area to KEEP at night | z undo | Enter save | Esc cancel",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.imshow("night mask", img)


def click(event, cx, cy, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((cx, cy))
        redraw()


cv2.namedWindow("night mask")
cv2.setMouseCallback("night mask", click)
redraw()
while True:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("z") and pts:
        pts.pop()
        redraw()
    elif k == 13 and len(pts) >= 3:
        break
    elif k == 27:
        cv2.destroyAllWindows()
        sys.exit("Cancelled, nothing saved")

keep = [[px // SCALE, py // SCALE] for px, py in pts]
masks = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}
masks[CAM] = keep
json.dump(masks, open("night_masks.json", "w"), indent=2)
print(f"✅ Saved night mask for {CAM} in night_masks.json")

# preview the result
preview = cv2.resize(apply_mask(cv2.imread(show_path)[y:y + h, x:x + w], keep), None,
                     fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
cv2.imshow("night mask", preview)
print("Preview shown, press any key...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# ---------- Step 2: masked crops for labeling ----------
def spread(items, n):
    random.shuffle(items)
    picked, dates = [], set()
    for f, ts in items:
        if ts.date() not in dates:
            picked.append((f, ts))
            dates.add(ts.date())
        if len(picked) == n:
            return picked
    rest = [p for p in items if p not in picked]
    return picked + rest[:n - len(picked)]


other = [p for p in frames if not 17 <= p[1].hour < 20]
chosen = spread(list(evening), 7) + spread(other, 3)
os.makedirs("night_crops_masked", exist_ok=True)
for f, ts in chosen:
    crop = apply_mask(cv2.imread(f)[y:y + h, x:x + w], keep)
    cv2.imwrite(f"night_crops_masked/nightmask_{os.path.basename(f)}", crop)
print(f"✅ {len(chosen)} masked crops in night_crops_masked/  (upload these to route5-crops and label)")
