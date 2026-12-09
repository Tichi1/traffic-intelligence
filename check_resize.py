import json
import glob
import cv2
import numpy as np

ZONES = json.load(open("zones.json"))
POLYGONS = json.load(open("polygons_v3.json"))
COLORS = {"eastbound": (0, 160, 0), "westbound": (200, 80, 160)}   # green / purple

CAMS = ["US 50 AT KENT NARROWS BRIDGE", "US 50 AT US 301 SPLIT", "US 50 AT MD 331"]

tiles = []
def draw(frame, cam):
    """Same cut + polygons as collect.py, returned at 640 wide."""
    x, y, w, h = ZONES[cam]
    crop = frame[y:y + h, x:x + w].copy()
    for d, pts in POLYGONS[cam].items():
        cv2.polylines(crop, [np.array(pts, np.int32)], True, COLORS[d], 2)
    return cv2.resize(crop, (640, int(640 * crop.shape[0] / crop.shape[1])))


for cam in CAMS:
    safe = cam.replace(" ", "_")
    old = cv2.imread(sorted(glob.glob(f"frames_raw/{safe}_20261128_1*.jpg"))[0])  # Nov 28 afternoon, 640x480
    new = cv2.imread(sorted(glob.glob(f"frames_raw/{safe}_*.jpg"))[-1])          # latest, 352x240
    new = cv2.resize(new, (640, 480))                                            # the fix we're testing

    row = cv2.hconcat([draw(old, cam), draw(new, cam)])                          # old | new
    cv2.putText(row, cam + "   OLD  |  NEW", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    tiles.append(row)

cv2.imwrite("check_resize.jpg", cv2.vconcat(tiles))
print("✅ Saved check_resize.jpg")