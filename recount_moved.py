"""
recount_moved.py : rescue 'moved' rows that were really just rain/fog

Before Dec 14 the moved check used VIEW_THRESHOLD 0.4; rain and fog drop normal views
to 0.3, so some good cycles were flagged 'moved' and never counted.
For each moved row: recompute view_score on its saved photos with the current 0.2 rule.
  score >= 0.2  -> count it with v4 (same counting as recount_v4.py) and relabel rfdetr-v4
  score <  0.2  -> really moved, leave it alone
Run:   python recount_moved.py
"""

import json
import os

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from collect import model, view_score, VIEW_THRESHOLD     # same model (v4) and same view check as collect.py
from database import get_connection
from sun_utils import is_daylight

OLD_VERSION = "rfdetr-v3"
NEW_VERSION = "rfdetr-v4"
CONFIDENCE = 0.4


def load_polygons(path):
    return {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                    triggering_anchors=[sv.Position.BOTTOM_CENTER])
                  for d, p in dirs.items()}
            for cam, dirs in json.load(open(path)).items()}


ZONES = json.load(open("zones.json"))
ZONES_LOW = json.load(open("zones_lowres.json"))
POLYGONS = load_polygons("polygons_v3.json")
POLYGONS_LOW = load_polygons("polygons_lowres.json")


def count_frame(frame, camera_name):
    # moved rows are always daytime, so no night mask here
    low = frame.shape[:2] == (240, 352) and camera_name in ZONES_LOW
    x, y, w, h = (ZONES_LOW if low else ZONES)[camera_name]
    crop = frame[y:y + h, x:x + w].copy()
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


def median_count(frames, camera_name):
    results = [count_frame(f, camera_name) for f in frames]
    E = int(round(float(np.median([r[0]["eastbound"] for r in results]))))
    W = int(round(float(np.median([r[0]["westbound"] for r in results]))))
    k = min(range(len(results)), key=lambda j: abs(sum(results[j][0].values()) - (E + W)))
    return E, W, results[k][1], k


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


conn = get_connection()
targets = pd.read_sql("""
    SELECT camera_location AS camera, timestamp
    FROM camera_observations
    WHERE camera_status = 'moved'
      AND model_version = %(old)s
      AND timestamp >= '2026-11-13'
    ORDER BY timestamp
""", conn, params={"old": OLD_VERSION})
conn.close()
print(f"\nMoved rows to check: {len(targets)}")

UPDATE = """
    UPDATE camera_observations
    SET vehicle_count = %s, eastbound_count = %s, westbound_count = %s,
        camera_status = 'ok', notes = %s, model_version = %s
    WHERE camera_location = %s AND timestamp = %s AND model_version = %s
"""

conn = get_connection()
cur = conn.cursor()
rescued = still_moved = no_photos = 0

for row in targets.itertuples():
    cam, ts = row.camera, row.timestamp.to_pydatetime()
    stem = f"{safe(cam)}_{ts:%Y%m%d_%H%M%S}"
    paths = [f"frames_all/{ts:%Y-%m-%d}/{stem}_f{j}.jpg" for j in range(1, 6)]
    frames = [cv2.imread(p) for p in paths if os.path.exists(p)]
    if not frames:
        no_photos += 1
        continue

    # recompute the view score; best of the 5 photos (one clear frame is enough)
    score = max(view_score(f, cam) for f in frames)
    if score < VIEW_THRESHOLD:
        still_moved += 1
        print(f"  still moved  {cam}  {ts:%b %d %H:%M}  view={score:.2f}")
        continue

    # it was rain/fog: count it with v4
    E, W, kinds, k = median_count(frames, cam)
    f = frames[k]
    notes = (f"cars={kinds['car']}, trucks={kinds['truck']}, buses={kinds['bus']}, "
             f"recount_moved kept=f{k + 1}, res={f.shape[1]}x{f.shape[0]}, "
             f"was=moved, view={score:.2f}, daylight={is_daylight(ts)}")
    cur.execute(UPDATE, (E + W, E, W, notes, NEW_VERSION, cam, ts, OLD_VERSION))
    conn.commit()
    rescued += 1
    print(f"  rescued      {cam}  {ts:%b %d %H:%M}  view={score:.2f}  E={E} W={W}")

cur.close()
conn.close()
print(f"\n✅ Done. rescued {rescued}, still moved {still_moved}, no photos {no_photos}")