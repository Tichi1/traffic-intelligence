"""
Find the night frames with the LEAST glare, for labeling.

Glare = share of near-white pixels in the camera's crop. Only frames from
5pm-8pm (dark, but still traffic) are considered, at most 2 per date so
we get many different nights.

  python3 pick_clean_night.py                      (all cameras, 10 each)
  python3 pick_clean_night.py "US 50 AT MD 202" 15  (one camera, 15 frames)

Output: night_clean/   + prints the glare % of what it picked.
Cameras with a night mask (night_masks.json) get the mask applied.
"""
import glob
import json
import os
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np

from cameras import CAMERAS
from sun_utils import is_daylight

ONLY = sys.argv[1] if len(sys.argv) > 1 else None
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PER_DATE = 2
WHITE = 235                      # pixel brightness counted as glare (0-255)

zones = json.load(open("zones.json"))
masks = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}
OUT = "night_clean"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def crop_of(path, cam):
    x, y, w, h = zones[cam]
    crop = cv2.imread(path)[y:y + h, x:x + w]
    if cam in masks:
        m = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array(masks[cam], np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=m)
    return crop


for cam in [c["name"] for c in CAMERAS]:
    if ONLY and cam != ONLY:
        continue
    scored = []
    for f in glob.glob(f"frames_raw/{safe(cam)}_*.jpg"):
        d, t = os.path.basename(f)[:-4].rsplit("_", 2)[1:]
        ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
        if is_daylight(ts) or not 17 <= ts.hour < 20:
            continue
        crop = crop_of(f, cam)
        if crop is None or crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        glare = (gray >= WHITE).mean() * 100
        scored.append((glare, f, ts, crop))

    scored.sort(key=lambda s: s[0])
    picked, per_date = [], {}
    for glare, f, ts, crop in scored:
        if per_date.get(ts.date(), 0) >= PER_DATE:
            continue
        per_date[ts.date()] = per_date.get(ts.date(), 0) + 1
        picked.append((glare, f, crop))
        if len(picked) == N:
            break

    for glare, f, crop in picked:
        cv2.imwrite(f"{OUT}/nightclean_{os.path.basename(f)}", crop)
    if picked:
        print(f"{cam}: {len(picked)} picked from {len(scored)} evening frames, "
              f"glare {picked[0][0]:.1f}%-{picked[-1][0]:.1f}% "
              f"(worst evening frame {scored[-1][0]:.1f}%)")
    else:
        print(f"{cam}: no evening night frames found")

print(f"\n✅ {len(os.listdir(OUT))} crops in {OUT}/  (upload to route5-crops and label)")