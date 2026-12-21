"""
recount_v4.py : re-count ALL v3 rows with model v4

Same counting as collect.py (zones, polygons by photo size, night masks, median of 5).
Each row is updated in place and relabeled rfdetr-v4, so the whole dataset comes
from one model. Safe to stop and re-run: it only picks rows still labeled v3.
Backup first: camera_observations_v3_backup.
Run:   python recount_v4.py
"""

import json
import os

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

from database import get_connection
from direction_check import is_camera_turned
from sun_utils import is_daylight

load_dotenv()

MODEL_ID = "route5-crops/4"        # 
OLD_VERSION = "rfdetr-v3"          #  rows to re-count
NEW_VERSION = "rfdetr-v4"          #  label they get after
CONFIDENCE = 0.4
TEST = False                        #  True = only 20 rows. Then set False.


def load_polygons(path):
    """Read a polygons file and turn each polygon into a supervision PolygonZone."""
    return {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                    triggering_anchors=[sv.Position.BOTTOM_CENTER])
                  for d, p in dirs.items()}
            for cam, dirs in json.load(open(path)).items()}


ZONES = json.load(open("zones.json"))
ZONES_LOW = json.load(open("zones_lowres.json"))
POLYGONS = load_polygons("polygons_v3.json")
POLYGONS_LOW = load_polygons("polygons_lowres.json")
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}

print("Loading model v4...")       # new
model = get_model(MODEL_ID, api_key=os.environ["ROBOFLOW_API_KEY"])


# same function as collect
def apply_night_mask(crop, camera_name):
    """Black out the glare zone at night (same as collect.py)."""
    m = NIGHT_MASKS.get(camera_name)
    if isinstance(m, dict):
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop


# count one photo
def count_frame(frame, camera_name, night):
    # Count one photo: crop, detect, keep vehicles inside a direction polygon.
    low = frame.shape[:2] == (240, 352) and camera_name in ZONES_LOW   # downgraded camera?
    x, y, w, h = (ZONES_LOW if low else ZONES)[camera_name]
    crop = frame[y:y + h, x:x + w].copy()
    if night:
        crop = apply_night_mask(crop, camera_name)
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)

    dirs = {"eastbound": 0, "westbound": 0}
    in_any = np.zeros(len(det), dtype=bool)
    for d, zone in (POLYGONS_LOW if low else POLYGONS).get(camera_name, {}).items():
        inside = zone.trigger(det)
        dirs[d] = int(inside.sum())
        in_any |= inside
    det = det[in_any]

    kinds = {"car": 0, "truck": 0, "bus": 0}
    for n in det.data.get("class_name", []):
        kinds[n if n in kinds else "car"] += 1
    return dirs, kinds


def median_count(frames, camera_name, night):
    # Count all 5 photos, keep the median per direction
    results = [count_frame(f, camera_name, night) for f in frames]
    E = int(round(float(np.median([r[0]["eastbound"] for r in results]))))
    W = int(round(float(np.median([r[0]["westbound"] for r in results]))))
    k = min(range(len(results)), key=lambda j: abs(sum(results[j][0].values()) - (E + W)))
    return E, W, results[k][1], k


# new :every v3 row that was counted (or flagged turned) gets re-counted
conn = get_connection()
targets = pd.read_sql("""
    SELECT camera_location AS camera, timestamp, camera_status, notes
    FROM camera_observations
    WHERE model_version = %(old)s
      AND camera_status IN ('ok', 'night', 'turned')
    ORDER BY timestamp
""", conn, params={"old": OLD_VERSION})
conn.close()

print(f"\nRows to re-count: {len(targets)}")
print(targets.groupby(["camera", "camera_status"]).size().to_string())


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


# also changes the label v3 -> v4
UPDATE = """
    UPDATE camera_observations
    SET vehicle_count = %s, eastbound_count = %s, westbound_count = %s,
        camera_status = %s, notes = %s, model_version = %s
    WHERE camera_location = %s AND timestamp = %s AND model_version = %s
"""

conn = get_connection()
cur = conn.cursor()
fixed = still_turned = no_photos = 0

for i, row in enumerate(targets.itertuples(), 1):
    if TEST and i > 20:            # NEW: test mode stops after 20 rows
        break
    cam, ts = row.camera, row.timestamp.to_pydatetime()

    # find the 5 photos of this cycle (same name collect.py used to save them)
    stem = f"{safe(cam)}_{ts:%Y%m%d_%H%M%S}"
    paths = [f"frames_all/{ts:%Y-%m-%d}/{stem}_f{j}.jpg" for j in range(1, 6)]
    frames = [cv2.imread(p) for p in paths if os.path.exists(p)]
    if not frames:
        no_photos += 1
        continue

    night = not is_daylight(ts)

    # 'turned' rows get a second chance with the 0.15 rule
    reason = "was counted"
    if row.camera_status == "turned":
        turned, reason = is_camera_turned(frames[0], cam, night)
        if turned:
            still_turned += 1
            continue

    # count again with v4, exactly like collect.py does now
    E, W, kinds, k = median_count(frames, cam, night)
    f = frames[k]
    notes = (f"cars={kinds['car']}, trucks={kinds['truck']}, buses={kinds['bus']}, "
             f"recount_v4 kept=f{k + 1}, res={f.shape[1]}x{f.shape[0]}, "   # NEW
             f"was={row.camera_status}, turn_check={reason}")

    # save the new numbers and the new label
    cur.execute(UPDATE, (E + W, E, W, "night" if night else "ok", notes, NEW_VERSION,   # NEW
                         cam, ts, OLD_VERSION))
    conn.commit()
    fixed += 1
    if TEST or i % 200 == 0:       # NEW: print every row in test, every 200 after
        print(f"[{i}/{len(targets)}] {cam}  {ts:%b %d %H:%M}  E={E} W={W}  (was {row.camera_status})")

cur.close()
conn.close()
print(f"\n✅ Done. re-counted {fixed}, still turned {still_turned}, no photos {no_photos}")