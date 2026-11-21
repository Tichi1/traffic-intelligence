import glob
import json
import os
from datetime import datetime

import cv2
import numpy as np

from cameras import CAMERAS
from sun_utils import is_daylight

SOURCE = "frames_label"
OUT = "labeling_crops"
PER_CAMERA = 25
MOVED_THRESHOLD = 0.4   # tilted/moved frames score far below this

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def small_gray(path):
    img = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (160, 120))
    return cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)

zones = json.load(open("zones.json"))
os.makedirs(OUT, exist_ok=True)
total = 0

for cam in CAMERAS:
    if cam["name"] not in zones:
        print(f"{cam['name']:35} no zone yet, skipped")
        continue

    # Daylight frames only
    files = []
    for f in sorted(glob.glob(f"{SOURCE}/{safe(cam['name'])}_*.jpg")):
        _, d, t = os.path.basename(f)[:-4].rsplit("_", 2)
        if is_daylight(datetime.strptime(d + t, "%Y%m%d%H%M%S")):
            files.append(f)

    # Drop frames where the camera was moved
    smalls = [small_gray(f) for f in files]
    ref = np.median(np.stack(smalls), axis=0)
    scores = [np.corrcoef(s.ravel(), ref.ravel())[0, 1] for s in smalls]
    good = [f for f, s in zip(files, scores) if s >= MOVED_THRESHOLD]
    moved = len(files) - len(good)

    # Pick evenly across time
    if len(good) > PER_CAMERA:
        step = len(good) / PER_CAMERA
        good = [good[int(i * step)] for i in range(PER_CAMERA)]

    # Crop to the zone and save
    x, y, w, h = zones[cam["name"]]
    for f in good:
        img = cv2.imread(f)
        cv2.imwrite(f"{OUT}/{os.path.basename(f)}", img[y:y + h, x:x + w])

    total += len(good)
    print(f"{cam['name']:35} {len(files)} daylight | {moved} moved skipped | {len(good)} cropped")

print(f"\n✅ {total} crops saved in {OUT}/")