"""
recount_fix.py : re-count only the rows that were counted wrong

  1. cameras CHART downgraded to 352x240, counted with the old 640x480 zones (-> zeros)
       Kent Narrows from Dec 1, US 301 Split and MD 331 from Dec 7
  2. false 'turned' rows: OCR unreadable + scene_sim below the old 0.5 threshold

Same counting as collect.py: model v3, polygons_v3 or polygons_lowres (picked by photo size),
night masks, median of 5 photos. Photos come from frames_all/.
Run once:   python recount_fix.py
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

MODEL_ID = "route5-crops/3"
MODEL_VERSION = "rfdetr-v3"
CONFIDENCE = 0.4
FIXED_AT = "2026-12-08 17:14"   # collect was fixed at this time: newer rows are already right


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

print("Loading model v3...")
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
    #Count one photo: crop, detect, keep vehicles inside a direction polygon.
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
    #Count all 5 photos, keep the median per direction
    results = [count_frame(f, camera_name, night) for f in frames]
    E = int(round(float(np.median([r[0]["eastbound"] for r in results]))))
    W = int(round(float(np.median([r[0]["westbound"] for r in results]))))
    k = min(range(len(results)), key=lambda j: abs(sum(results[j][0].values()) - (E + W)))
    return E, W, results[k][1], k

# finding the rows that need fixing
# which rows need fixing
conn = get_connection()
targets = pd.read_sql("""
    SELECT camera_location AS camera, timestamp, camera_status, notes
    FROM camera_observations
    WHERE model_version = %(mv)s
      AND timestamp < %(fixed)s
      AND camera_status IN ('ok', 'night', 'turned')
      AND (
            (camera_location = 'US 50 AT KENT NARROWS BRIDGE' AND timestamp >= '2026-12-01')
         OR (camera_location IN ('US 50 AT US 301 SPLIT', 'US 50 AT MD 331')
             AND timestamp >= '2026-12-07')
         OR (camera_status = 'turned' AND notes LIKE '%%unreadable scene_sim=%%<0.5%%')
      )
    ORDER BY timestamp
""", conn, params={"mv": MODEL_VERSION, "fixed": FIXED_AT})
conn.close()

print(f"\nRows to fix: {len(targets)}")
print(targets.groupby(["camera", "camera_status"]).size().to_string())


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")



# for the rows in the 947. 
# look for the pphotos in frame all
# if camera_status is turned, check if it is still turned with the new 0.15 threshold(if yes skip
# count cars again
# update the row with the new counts and notes in database

UPDATE = """
    UPDATE camera_observations
    SET vehicle_count = %s, eastbound_count = %s, westbound_count = %s,
        camera_status = %s, notes = %s
    WHERE camera_location = %s AND timestamp = %s AND model_version = %s
"""

conn = get_connection()
cur = conn.cursor()
fixed = still_turned = no_photos = 0

for i, row in enumerate(targets.itertuples(), 1):
    cam, ts = row.camera, row.timestamp.to_pydatetime()

    # 1) find the 5 photos of this cycle (same name collect.py used to save them)
    stem = f"{safe(cam)}_{ts:%Y%m%d_%H%M%S}"
    paths = [f"frames_all/{ts:%Y-%m-%d}/{stem}_f{j}.jpg" for j in range(1, 6)]
    frames = [cv2.imread(p) for p in paths if os.path.exists(p)]
    if not frames:
        no_photos += 1
        continue

    night = not is_daylight(ts)

    # 2) 'turned' rows get a second chance with the new 0.15 rule
    reason = "was counted"
    if row.camera_status == "turned":
        turned, reason = is_camera_turned(frames[0], cam, night)
        if turned:
            still_turned += 1
            continue

    # 3) count again, exactly like collect.py does now
    E, W, kinds, k = median_count(frames, cam, night)
    f = frames[k]
    notes = (f"cars={kinds['car']}, trucks={kinds['truck']}, buses={kinds['bus']}, "
             f"fix_v3 kept=f{k + 1}, res={f.shape[1]}x{f.shape[0]}, "
             f"was={row.camera_status}, turn_check={reason}")

    # 4) replace the bad numbers in the database
    cur.execute(UPDATE, (E + W, E, W, "night" if night else "ok", notes,
                         cam, ts, MODEL_VERSION))
    conn.commit()
    fixed += 1
    if i % 50 == 0:
        print(f"[{i}/{len(targets)}] {cam}  {ts:%b %d %H:%M}  E={E} W={W}")

cur.close()
conn.close()
print(f"\n✅ Done. fixed {fixed}, still turned {still_turned}, no photos {no_photos}")