"""
make_crops_v5.py : turn saved video clips into balanced training crops for model v5, in batches

Each run uses only clips that no earlier batch used (crops_v5/used_clips.txt):
  - read FRAMES_PER_CLIP frames spread over each clip (skipping the first second)
  - crop the camera zone (low-res zone if the clip is 352x240 and the camera has one)
  - at night, apply the same night mask collect.py uses
Keeps at most MAX_PER_GROUP[period] crops per (camera, day/night), picked at random.
Output: crops_v5/batch_<date>/*.jpg + manifest.csv   (crops_v5/ is gitignored)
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
MAX_PER_GROUP = {"day": 16, "night": 24}   # more night: many get deleted as unreadable
ROOT = "crops_v5"
USED = f"{ROOT}/used_clips.txt"            # clips already used by an earlier batch
random.seed(0)

ZONES = json.load(open("zones.json"))
ZONES_LOW = json.load(open("zones_lowres.json"))
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


CAM_BY_SAFE = {safe(c): c for c in ZONES}
NAME_RE = re.compile(r"^(.+)_(\d{8})_(\d{6})(?:_(\w+))?\.mp4$")


def apply_night_mask(crop, camera_name):
    """Same as collect.py: black out the glare zone at night."""
    m = NIGHT_MASKS.get(camera_name)
    if isinstance(m, dict):
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop


#  which clips were already used?
os.makedirs(ROOT, exist_ok=True)
used = set(open(USED).read().split()) if os.path.exists(USED) else set()
print(f"Clips already used by earlier batches: {len(used)}")

#list every possible crop from NEW clips, grouped by (camera, day/night)
groups = defaultdict(list)
new_clips = set()
for path in sorted(glob.glob("clips/*.mp4") + glob.glob("clips_v5/*.mp4")):
    base = os.path.basename(path)
    m = NAME_RE.match(base)
    if not m or "_flow" in base or base in used:
        continue
    cam = CAM_BY_SAFE.get(m.group(1))
    if cam is None:
        continue
    ts = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")   # Maryland time
    period = "day" if is_daylight(ts) else "night"
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    if total < fps * 2:
        continue
    new_clips.add(base)
    for idx in np.linspace(fps, total - 1, FRAMES_PER_CLIP).astype(int):
        groups[(cam, period)].append((path, int(idx), ts))

if not new_clips:
    raise SystemExit("No new clips since the last batch.")

# this batch gets its own folder
out = f"{ROOT}/batch_{datetime.now():%Y%m%d_%H%M}"
os.makedirs(out)

# pick, crop and save
rows = []
print(f"{'camera':32} {'period':6} {'available':>9} {'kept':>5}")
for (cam, period), cands in sorted(groups.items()):
    pick = random.sample(cands, min(MAX_PER_GROUP[period], len(cands)))
    print(f"{cam:32} {period:6} {len(cands):9} {len(pick):5}")
    for path, idx, ts in pick:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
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
        cv2.imwrite(f"{out}/{name}", crop, [cv2.IMWRITE_JPEG_QUALITY, 100])
        rows.append({"file": name, "camera": cam, "period": period, "res": res,
                     "clip": os.path.basename(path), "frame": idx})

with open(f"{out}/manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["file", "camera", "period", "res", "clip", "frame"])
    writer.writeheader()
    writer.writerows(rows)

# remember the clips this batch used, so the next batch skips them
with open(USED, "a") as f:
    for c in sorted(new_clips):
        f.write(c + "\n")
print(f"\n✅ {len(rows)} crops in {out}/  ({len(new_clips)} new clips marked as used)")