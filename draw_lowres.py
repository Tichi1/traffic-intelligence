import glob
import json
import cv2
import numpy as np

CAMS = ["US 50 AT KENT NARROWS BRIDGE", "US 50 AT US 301 SPLIT", "US 50 AT MD 331"]
SCALE = 3   # 352x240 is tiny: show it 3x bigger so it's easy to click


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


zones, polygons = {}, {}
for cam in CAMS:
    safe = cam.replace(" ", "_")
    frame = None
    for f in sorted(glob.glob(f"frames_raw/{safe}_*.jpg"), reverse=True):   # newest first
        hour = int(f.rsplit("_", 1)[1][:2])                                  # "..._143015.jpg" -> 14
        img = cv2.imread(f)
        if 10 <= hour <= 15 and img.shape[:2] == (240, 352):                 # daylight + new low-res size
            frame = img
            print(f"  using {f}")
            break
    if frame is None:
        print(f"⚠️ no daytime 352x240 photo found for {cam}, skipping")
        continue
    print(f"{cam}: photo size {frame.shape[1]}x{frame.shape[0]}")

    # 1) crop zone: drag a box around the road
    big = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
    x, y, w, h = cv2.selectROI(f"{cam} - box the road, then ENTER", big, showCrosshair=True)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    x, y, w, h = int(x / SCALE), int(y / SCALE), int(w / SCALE), int(h / SCALE)
    zones[cam] = [x, y, w, h]

    # 2) direction polygons inside that crop
    crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=SCALE, fy=SCALE)
    polygons[cam] = {}
    for d in ("eastbound", "westbound"):
        pts = draw_polygon(crop, f"{cam} - {d.upper()} lanes: click corners, ENTER")
        if pts:
            polygons[cam][d] = pts

json.dump(zones, open("zones_lowres.json", "w"), indent=2)
json.dump(polygons, open("polygons_lowres.json", "w"), indent=2)
print("✅ Saved zones_lowres.json and polygons_lowres.json")