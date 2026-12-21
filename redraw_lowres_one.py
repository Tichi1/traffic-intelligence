"""Redraw one camera's direction polygons in polygons_lowres.json (352x240 view).
Keeps the crop zone and every other camera. Current polygons are shown in gray as a guide.

  python redraw_lowres_one.py "US 50 AT MD 331" frames_all/2026-12-09/US_50_AT_MD_331_20261209_163856_f3.jpg
"""
import json
import shutil
import sys

import cv2
import numpy as np

CAM, PHOTO = sys.argv[1], sys.argv[2]
SCALE = 3
zones = json.load(open("zones_lowres.json"))
polygons = json.load(open("polygons_lowres.json"))
shutil.copy("polygons_lowres.json", "polygons_lowres_backup.json")     # safety copy first


def draw_polygon(img, title):
    """Click corners. Right-click = undo, ENTER = done, s = keep the current polygon."""
    pts = []

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    while True:
        show = img.copy()
        for p in pts:
            cv2.circle(show, p, 4, (0, 255, 255), -1)
        if len(pts) > 1:
            cv2.polylines(show, [np.array(pts)], True, (0, 255, 0), 2)
        cv2.imshow(title, show)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(pts) >= 3:
            break
        if key == ord("s"):
            pts = []
            break
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return [[int(x / SCALE), int(y / SCALE)] for x, y in pts]


frame = cv2.imread(PHOTO)
print(f"{CAM}: photo size {frame.shape[1]}x{frame.shape[0]} (must be 352x240)")
x, y, w, h = zones[CAM]
crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE)
for d, pts in polygons[CAM].items():                                    # current polygons in gray
    cv2.polylines(crop, [(np.array(pts) * SCALE).astype(np.int32)], True, (160, 160, 160), 1)

for d in ("eastbound", "westbound"):
    pts = draw_polygon(crop, f"{CAM} - {d.upper()}: click corners, ENTER (s = keep current)")
    if pts:
        polygons[CAM][d] = pts
json.dump(polygons, open("polygons_lowres.json", "w"), indent=2)
print("✅ Updated polygons_lowres.json (backup: polygons_lowres_backup.json)")