"""Redraw Sandy Point West's direction polygons in polygons_v3.json (keeps every other camera)."""
import json
import shutil

import cv2
import numpy as np

CAM = "US 50 AT SANDY POINT WEST"
SCALE = 2
zones = json.load(open("zones.json"))
polygons = json.load(open("polygons_v3.json"))
shutil.copy("polygons_v3.json", "polygons_v3_backup.json")     # safety copy first


def draw_polygon(img, title):
    """Click corners. Right-click = undo, ENTER = done, s = skip."""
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


frame = cv2.imread("references/US_50_AT_SANDY_POINT_WEST.jpg")
big = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
x, y, w, h = cv2.selectROI("SANDY POINT - box the road, then ENTER", big, showCrosshair=True)
cv2.destroyAllWindows()
cv2.waitKey(1)
x, y, w, h = int(x / SCALE), int(y / SCALE), int(w / SCALE), int(h / SCALE)
zones[CAM] = [x, y, w, h]
crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE)

new = {}
for d in ("eastbound", "westbound"):
    pts = draw_polygon(crop, f"SANDY POINT - {d.upper()} lanes: click corners, ENTER")
    if pts:
        new[d] = pts
polygons[CAM] = new
shutil.copy("zones.json", "zones_backup.json")
json.dump(zones, open("zones.json", "w"), indent=2)
json.dump(polygons, open("polygons_v3.json", "w"), indent=2)
print("✅ Sandy Point polygons updated (backup: polygons_v3_backup.json)")