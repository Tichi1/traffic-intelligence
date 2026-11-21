import json
import cv2
import numpy as np
from cameras import CAMERAS

zones = json.load(open("zones.json"))
SCALE = 2   # show the crop 2x bigger so it's easier to click

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def draw_polygon(img, title):
    pts = []
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()                     # right-click = undo last point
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
        if key == 13 and len(pts) >= 3:   # ENTER = done
            break
        if key == ord("s"):               # s = skip (direction not usable)
            pts = []
            break
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return [[int(x / SCALE), int(y / SCALE)] for x, y in pts]

polygons = {}
for cam in CAMERAS:
    frame = cv2.imread(f"references/{safe(cam['name'])}.jpg")
    x, y, w, h = zones[cam["name"]]
    crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE)
    polygons[cam["name"]] = {}
    for direction in ["eastbound", "westbound"]:
        title = f"{cam['name']} - {direction.upper()} lanes: click corners, ENTER = done, s = skip"
        pts = draw_polygon(crop, title)
        if pts:
            polygons[cam["name"]][direction] = pts
        print(f"{cam['name']:32} {direction}: {len(pts)} points" if pts else
              f"{cam['name']:32} {direction}: skipped")

json.dump(polygons, open("polygons.json", "w"), indent=2)
print("\n✅ Saved polygons.json")