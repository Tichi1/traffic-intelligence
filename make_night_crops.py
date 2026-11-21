"""
Pick night frames for labeling (model v2) and crop them to each camera's zone.

Per camera: 7 evening frames (5pm-8pm, the dark rush hour) + 3 other night
frames (8pm-7am), spread over different dates. Output: night_crops/
Upload that folder to the Roboflow project route5-crops and label as usual.
"""
import glob
import json
import os
import random
import shutil
from datetime import datetime

import cv2

from cameras import CAMERAS
from sun_utils import is_daylight

EVENING, OTHER = 7, 3
random.seed(7)
ZONES = json.load(open("zones.json"))
OUT = "night_crops"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def spread(files, n):
    """Pick n files, at most one per date first, so we get many different nights."""
    random.shuffle(files)
    picked, dates = [], set()
    for f, ts in files:
        if ts.date() not in dates:
            picked.append((f, ts))
            dates.add(ts.date())
        if len(picked) == n:
            return picked
    rest = [x for x in files if x not in picked]
    return picked + rest[:n - len(picked)]


for cam in CAMERAS:
    name = cam["name"]
    evening, other = [], []
    for f in glob.glob(f"frames_raw/{safe(name)}_*.jpg"):
        d, t = os.path.basename(f)[:-4].rsplit("_", 2)[1:]
        ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
        if ts < datetime(2026, 10, 18, 15) or is_daylight(ts):
            continue
        (evening if 17 <= ts.hour < 20 else other).append((f, ts))

    chosen = spread(evening, EVENING) + spread(other, OTHER)
    x, y, w, h = ZONES[name]
    for f, ts in chosen:
        crop = cv2.imread(f)[y:y + h, x:x + w]
        cv2.imwrite(f"{OUT}/night_{os.path.basename(f)}", crop)
    print(f"{name}: {len(chosen)} crops ({len(evening)} evening / {len(other)} other night frames available)")

print(f"\n✅ {len(os.listdir(OUT))} crops in {OUT}/")