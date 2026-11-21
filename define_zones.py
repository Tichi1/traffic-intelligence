import glob
import json
import os
from datetime import datetime
import cv2
from cameras import CAMERAS

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def midday_frame(cam_name):
    files = glob.glob(f"frames_label/{safe(cam_name)}_*.jpg")
    def minutes_from_1230(f):
        t = os.path.basename(f)[:-4].rsplit("_", 1)[1]
        ts = datetime.strptime(t, "%H%M%S")
        return abs(ts.hour * 60 + ts.minute - 750)
    return min(files, key=minutes_from_1230)

zones = {}
for cam in CAMERAS:
    img = cv2.imread(midday_frame(cam["name"]))
    scale = 1280 / img.shape[1]
    big = cv2.resize(img, None, fx=scale, fy=scale)
    title = f"{cam['name']} - box only cars you could label confidently, then ENTER"
    x, y, w, h = cv2.selectROI(title, big, showCrosshair=True)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    zones[cam["name"]] = [int(x / scale), int(y / scale), int(w / scale), int(h / scale)]
    print(f"✅ {cam['name']}: {zones[cam['name']]}")

with open("zones.json", "w") as f:
    json.dump(zones, f, indent=2)
print("\nSaved zones.json")