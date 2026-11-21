import glob
import json
import os
from datetime import datetime
import cv2
from sun_utils import is_daylight

NAME = "US 50 AT SANDY POINT WEST"
SAFE = "US_50_AT_SANDY_POINT_WEST"
MOVED_AT = datetime(2026, 10, 19, 8, 57)   # camera got tilted at this time
PER_CAMERA = 25

# Remove the wrong (sky) crops
for f in glob.glob(f"labeling_crops/{SAFE}_*.jpg"):
    os.remove(f)

# Keep only daylight frames from before the camera moved
good = []
for f in sorted(glob.glob(f"frames_label/{SAFE}_*.jpg")):
    _, d, t = os.path.basename(f)[:-4].rsplit("_", 2)
    ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
    if ts < MOVED_AT and is_daylight(ts):
        good.append(f)

if len(good) > PER_CAMERA:
    step = len(good) / PER_CAMERA
    good = [good[int(i * step)] for i in range(PER_CAMERA)]

x, y, w, h = json.load(open("zones.json"))[NAME]
for f in good:
    img = cv2.imread(f)
    cv2.imwrite(f"labeling_crops/{os.path.basename(f)}", img[y:y + h, x:x + w])

print(f"✅ {len(good)} Sandy Point West crops (normal view only)")