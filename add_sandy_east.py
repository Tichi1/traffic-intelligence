"""
Draw the EASTBOUND polygon for Sandy Point West and add it to polygons.json.

Shows the newest daytime Sandy Point West frame (cropped to its zone, 2x zoom)
with the existing WESTBOUND polygon in orange.

  Left click  = add a corner
  z           = undo last corner
  Enter       = save (needs at least 3 corners)
  Esc         = cancel without saving
"""
import glob
import json
import shutil

import cv2
import numpy as np

CAM = "US 50 AT SANDY POINT WEST"
SCALE = 2

zones = json.load(open("zones.json"))
polys = json.load(open("polygons.json"))

# newest frame taken between 10am and 3pm (good light)
files = sorted(glob.glob("frames_raw/US_50_AT_SANDY_POINT_WEST_*.jpg"))
day = [f for f in files if 10 <= int(f[-10:-8]) < 15]
path = (day or files)[-1]
print("Using", path)

x, y, w, h = zones[CAM]
crop = cv2.imread(path)[y:y + h, x:x + w]
base = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)

west = (np.array(polys[CAM]["westbound"]) * SCALE).astype(np.int32)
pts = []


def redraw():
    img = base.copy()
    cv2.polylines(img, [west], True, (0, 140, 255), 2)               # orange = westbound
    if pts:
        p = np.array(pts, np.int32)
        cv2.polylines(img, [p], len(pts) > 2, (255, 120, 0), 2)    # blue = new eastbound
        for q in pts:
            cv2.circle(img, q, 4, (255, 120, 0), -1)
    cv2.putText(img, "click corners of EASTBOUND lanes | z undo | Enter save | Esc cancel",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("eastbound", img)


def click(event, cx, cy, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((cx, cy))
        redraw()


cv2.namedWindow("eastbound")
cv2.setMouseCallback("eastbound", click)
redraw()

while True:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("z") and pts:
        pts.pop()
        redraw()
    elif k == 13 and len(pts) >= 3:          # Enter
        shutil.copy("polygons.json", "polygons_backup.json")
        polys[CAM]["eastbound"] = [[px // SCALE, py // SCALE] for px, py in pts]
        json.dump(polys, open("polygons.json", "w"), indent=2)
        print("✅ Saved eastbound polygon (backup in polygons_backup.json)")
        break
    elif k == 27:                            # Esc
        print("Cancelled, nothing saved")
        break

cv2.destroyAllWindows()