"""
make_crops_v5.py : turn saved video clips into balanced training crops for model v5

For every clip in clips/ and clips_v5/ (not the annotated flow files):
  - read FRAMES_PER_CLIP frames spread over the clip (skipping the first second)
  - crop the camera's zone (low-res zone if the clip is 352x240 and the camera has one)
  - at night, apply the same night mask collect.py uses
Then keep at most MAX_PER_GROUP crops per (camera, day/night), picked at random,
so every camera and both periods are equally represented.
Output: crops_v5.jpg + crops_v5/manifest.csv   (crops_v5/ is gitignored)
Run:   python make_crops_v5.py
"""
import csv
import glob
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np

from sun_utils import is_daylight

FRAMES_PER_CLIP = 4
MAX_PER_GROUP = 16          # 7 cameras x 2 periods x 16 = at most 224 crops
OUT = "crops_v5"
random.seed(0)              # same pick every time you run it with the same clips

ZONES = json.load(open("zones.json"))
ZONES_LOW = json.load(open("zones_lowres.json"))
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


CAM_BY_SAFE = {safe(c): c for c in ZONES}                  # "US_50_AT_MD_202" -> "US 50 AT MD 202"
NAME_RE = re.compile(r"^(.+)_(\d{8})_(\d{6})(?:_(\w+))?\.mp4$")


def apply_night_mask(crop, camera_name):
    # Same as collect.py: black out the glare zone at night
    m = NIGHT_MASKS.get(camera_name)
    if isinstance(m, dict):
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop

# list every possible crop, grouped by (camera, day/night)
groups = defaultdict(list)
for path in sorted(glob.glob("clips/*.mp4") + glob.glob("clips_v5/*.mp4")):
    m = NAME_RE.match(os.path.basename(path))
    if not m or "_flow" in path:                   # skip annotated videos from flow_test.py
        continue
    cam = CAM_BY_SAFE.get(m.group(1))
    if cam is None:
        continue
    ts = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")   # Maryland time, from the file name
    period = "day" if is_daylight(ts) else "night"
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    if total < fps * 2:                            # broken or too short
        continue
    for idx in np.linspace(fps, total - 1, FRAMES_PER_CLIP).astype(int):
        groups[(cam, period)].append((path, int(idx), ts))

# start clean: remove crops from an earlier run
os.makedirs(OUT, exist_ok=True)
for old in glob.glob(f"{OUT}/*.jpg"):
    os.remove(old)

# pick at most MAX_PER_GROUP per group, crop and save
rows = []
print(f"{'camera':32} {'period':6} {'available':>9} {'kept':>5}") 
for (cam, period), cands in sorted(groups.items()):# which cam, day or night
    pick = random.sample(cands, min(MAX_PER_GROUP, len(cands)))
    print(f"{cam:32} {period:6} {len(cands):9} {len(pick):5}")
    for path, idx, ts in pick:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)      # jump to that frame
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        low = frame.shape[:2] == (240, 352) and cam in ZONES_LOW
        x, y, w, h = (ZONES_LOW if low else ZONES)[cam]
        crop = frame[y:y + h, x:x + w].copy()
        if period == "night":
            crop = apply_night_mask(crop, cam)
        res = "low" if frame.shape[:2] == (240, 352) else "std"
        name = f"{safe(cam)}_{ts:%Y%m%d_%H%M%S}_i{idx}_{period}_{res}.jpg"
        cv2.imwrite(f"{OUT}/{name}", crop)
        rows.append({"file": name, "camera": cam, "period": period, "res": res,
                     "clip": os.path.basename(path), "frame": idx})

with open(f"{OUT}/manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["file", "camera", "period", "res", "clip", "frame"])
    writer.writeheader()
    writer.writerows(rows)
print(f"\n✅ {len(rows)} crops in {OUT}/  (+ manifest.csv)")