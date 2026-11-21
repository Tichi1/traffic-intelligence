"""
recount.py  —  re-count all historical photos with model v3 + polygons_v3.json

For every collection cycle in frames_all/:
  1. Group the 5 frames (_f1 to _f5)
  2. Check if camera was turned (histogram first, OCR only if suspicious)
  3. If turned → update DB row with NULL counts, status='turned'
  4. If normal → count with v3 + polygons_v3, pick median frame
  5. Update the existing DB row (matched by camera + timestamp)

Run once after switching to v3:
    python3 recount.py

Progress is printed to screen and saved to recount_log.csv.
Safe to interrupt and re-run — skips rows already updated (model_version='rfdetr-v3').
"""

import glob
import json
import os
import re
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

from cameras import CAMERAS
from database import get_connection
from direction_check import is_camera_turned, _safe_name, scene_similarity
from sun_utils import is_daylight

load_dotenv()

# settings 
MODEL_ID      = "route5-crops/3"
MODEL_VERSION = "rfdetr-v3"
CONFIDENCE    = 0.4
FRAMES_ALL    = "frames_all"
LOG_FILE      = "recount_log.csv"

# Scene similarity threshold: above this → definitely normal, skip OCR
SCENE_OK_THRESHOLD  = 0.60
# Below this → definitely turned even without OCR
SCENE_BAD_THRESHOLD = 0.40

# ── load config ───────────────────────────────────────────────────────────────
ZONES = json.load(open("zones.json"))
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}
POLYGONS = {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                    triggering_anchors=[sv.Position.BOTTOM_CENTER])
                  for d, p in dirs.items()}
            for cam, dirs in json.load(open("polygons_v3.json")).items()}

CAMERA_NAMES = {cam["name"] for cam in CAMERAS}


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


# ── model ─────────────────────────────────────────────────────────────────────
print("Loading model v3...")
model = get_model(MODEL_ID, api_key=os.environ["ROBOFLOW_API_KEY"])
print("✅ Model loaded\n")


# ── night mask ────────────────────────────────────────────────────────────────
def apply_night_mask(crop, camera_name):
    m = NIGHT_MASKS.get(camera_name)
    if isinstance(m, dict):
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop


# ── count one frame ───────────────────────────────────────────────────────────
def count_frame(frame, camera_name, night):
    x, y, w, h = ZONES[camera_name]
    crop = frame[y:y + h, x:x + w].copy()
    if night:
        crop = apply_night_mask(crop, camera_name)
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)
    dirs = {"eastbound": 0, "westbound": 0}
    in_any = np.zeros(len(det), dtype=bool)
    for d, zone in POLYGONS.get(camera_name, {}).items():
        inside = zone.trigger(det)
        dirs[d] = int(inside.sum())
        in_any |= inside
    total = dirs["eastbound"] + dirs["westbound"]
    return total, dirs


# ── median across 5 frames ────────────────────────────────────────────────────
def median_count(frames, camera_name, night):
    results = [count_frame(f, camera_name, night) for f in frames]
    totals  = [r[0] for r in results]
    E = int(round(float(np.median([r[1]["eastbound"] for r in results]))))
    W = int(round(float(np.median([r[1]["westbound"] for r in results]))))
    target = E + W
    k = min(range(len(totals)), key=lambda j: abs(totals[j] - target))
    return E, W, target, k


# ── turned-camera check (histogram first, OCR only if needed) ─────────────────
def check_turned(frame, camera_name, night):
    """
    Returns (turned: bool, reason: str)
    Fast path: histogram similarity.
      > 0.60 → definitely normal (skip OCR)
      < 0.40 → definitely turned (skip OCR)
      0.40-0.60 → uncertain → run OCR to confirm
    """
    sim = scene_similarity(frame, camera_name, night)

    if sim >= SCENE_OK_THRESHOLD:
        return False, f"sim={sim:.2f} ok"

    if sim < SCENE_BAD_THRESHOLD:
        return True, f"sim={sim:.2f} turned (no OCR needed)"

    # Uncertain zone — use OCR to confirm
    turned, reason = is_camera_turned(frame, camera_name, night)
    return turned, f"sim={sim:.2f} ocr→{reason}"


# ── DB update ─────────────────────────────────────────────────────────────────
UPDATE_NORMAL = """
    UPDATE camera_observations
    SET vehicle_count    = %s,
        eastbound_count  = %s,
        westbound_count  = %s,
        model_version    = %s,
        camera_status    = %s,
        notes            = %s
    WHERE camera_location = %s
      AND timestamp BETWEEN %s - INTERVAL '8 minutes' AND %s + INTERVAL '8 minutes'
      AND model_version != %s
"""

UPDATE_TURNED = """
    UPDATE camera_observations
    SET vehicle_count    = NULL,
        eastbound_count  = NULL,
        westbound_count  = NULL,
        model_version    = %s,
        camera_status    = 'turned',
        notes            = %s
    WHERE camera_location = %s
      AND timestamp BETWEEN %s - INTERVAL '8 minutes' AND %s + INTERVAL '8 minutes'
      AND model_version != %s
"""


# ── main loop ─────────────────────────────────────────────────────────────────
conn = get_connection()
cur  = conn.cursor()

rows = []
skipped = turned_count = updated = 0

# Walk every date folder
date_dirs = sorted(glob.glob(f"{FRAMES_ALL}/????-??-??"))
total_cycles = 0
for d in date_dirs:
    # Find all unique cycle stems (strip _fN.jpg)
    files = glob.glob(f"{d}/*.jpg")
    stems = {re.sub(r"_f\d+\.jpg$", "", os.path.basename(f)) for f in files}
    total_cycles += len(stems)

print(f"Found {total_cycles} cycles across {len(date_dirs)} days\n")

done = 0
for d in date_dirs:
    files = glob.glob(f"{d}/*.jpg")
    stems = sorted({re.sub(r"_f\d+\.jpg$", "", os.path.basename(f)) for f in files})

    for stem in stems:
        done += 1

        # Parse camera name and timestamp from stem
        # stem format: US_50_AT_KENT_NARROWS_BRIDGE_20261108_122144
        # Last two parts are date + time, the rest is the camera safe-name
        parts = stem.split("_")
        date_str, time_str = parts[-2], parts[-1]
        cam_safe = "_".join(parts[:-2])

        # Find real camera name
        cam = next((c["name"] for c in CAMERAS if safe(c["name"]) == cam_safe), None)
        if cam is None:
            skipped += 1
            continue

        when = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
        night = not is_daylight(when)

        # Load all 5 frames
        frames = []
        for j in range(1, 6):
            p = f"{d}/{stem}_f{j}.jpg"
            img = cv2.imread(p)
            if img is not None:
                frames.append(img)

        if not frames:
            skipped += 1
            continue

        # Turned-camera check on frame 1 (representative)
        turned, reason = check_turned(frames[0], cam, night)

        if turned:
            cur.execute(UPDATE_TURNED,
                        (MODEL_VERSION, f"turned: {reason}",
                         cam, when, when, MODEL_VERSION))
            conn.commit()
            turned_count += 1
            rows.append({"stem": stem, "camera": cam, "when": str(when),
                         "status": "turned", "E": None, "W": None, "reason": reason})
            if done % 50 == 0 or turned:
                print(f"[{done}/{total_cycles}] ⚠️  TURNED  {cam}  {when}  ({reason})")
            continue

        # Count with v3
        try:
            E, W, total, k = median_count(frames, cam, night)
        except Exception as e:
            skipped += 1
            rows.append({"stem": stem, "camera": cam, "when": str(when),
                         "status": "error", "E": None, "W": None, "reason": str(e)})
            continue

        status = "night" if night else "ok"
        notes  = f"recount_v3 frame_kept=f{k+1} {reason}"
        cur.execute(UPDATE_NORMAL,
                    (total, E, W, MODEL_VERSION, status, notes,
                     cam, when, when, MODEL_VERSION))
        conn.commit()
        updated += 1
        rows.append({"stem": stem, "camera": cam, "when": str(when),
                     "status": status, "E": E, "W": W, "reason": reason})

        if done % 100 == 0:
            print(f"[{done}/{total_cycles}] ✅  {cam}  {when:%Y-%m-%d %H:%M}  E={E} W={W}  ({reason})")

cur.close()
conn.close()

# Save log
pd.DataFrame(rows).to_csv(LOG_FILE, index=False)
print(f"\n{'='*60}")
print(f"Done. {updated} rows updated, {turned_count} turned, {skipped} skipped.")
print(f"Log saved to {LOG_FILE}")