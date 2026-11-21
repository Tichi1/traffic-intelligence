"""
Backfill with model v2: re-count every saved photo in frames_raw/ (day AND night)
with the same model, crop zones, polygons and night masks as collect.py.

Results go to a NEW table, counts_v3. counts_v2 (v1 results) and
camera_observations are not touched.
Safe to stop (Ctrl+C) and run again: photos already counted are skipped.

Note: old photos are single snapshots, so these rows are single-photo counts.
Live rows from the new collect.py (model_version rfdetr-m-v2-poly-med5) are
medians of 5 photos.
"""
import glob
import os
from datetime import datetime

import cv2

from collect import count_vehicles, view_score, safe, VIEW_THRESHOLD, MODEL_ID
from cameras import CAMERAS
from database import get_connection
from sun_utils import is_daylight

START = datetime(2026, 10, 18, 15, 0)        # final 7-camera set went live Oct 18 3:02pm
END = datetime(2026, 11, 7, 17, 44)          # new collect.py (v2, median of 5) took over here
METHOD = "rfdetr-m-v2-poly-backfill"
NAME_BY_SAFE = {safe(c["name"]): c["name"] for c in CAMERAS}
print(f"Using model {MODEL_ID}")


def parse(path):
    stem = os.path.basename(path)[:-4]
    cam_safe, d, t = stem.rsplit("_", 2)
    return NAME_BY_SAFE.get(cam_safe), datetime.strptime(d + t, "%Y%m%d%H%M%S")


conn = get_connection()
cur = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS counts_v3 (
        camera_location TEXT,
        timestamp       TIMESTAMP,
        is_daylight     BOOLEAN,
        camera_status   TEXT,
        view_score      REAL,
        vehicle_count   INT,
        cars            INT,
        trucks          INT,
        buses           INT,
        eastbound_count INT,
        westbound_count INT,
        method          TEXT,
        PRIMARY KEY (camera_location, timestamp)
    )
""")
conn.commit()

cur.execute("SELECT camera_location, timestamp FROM counts_v3")
done = set(cur.fetchall())

todo = []
for f in sorted(glob.glob("frames_raw/*.jpg")):
    try:
        cam, ts = parse(f)
    except ValueError:
        continue
    if cam is None or ts < START or ts >= END or (cam, ts) in done:
        continue
    todo.append((f, cam, ts))
print(f"{len(todo)} photos to count (day + night)")

for i, (f, cam, ts) in enumerate(todo, 1):
    frame = cv2.imread(f)
    if frame is None:
        continue
    day = is_daylight(ts)
    score = view_score(frame, cam)

    if day and score < VIEW_THRESHOLD:
        status, total = "moved", None
        counts = {"car": None, "truck": None, "bus": None}
        dirs = {"eastbound": None, "westbound": None}
    else:
        status = "ok" if day else "night"
        total, counts, dirs = count_vehicles(frame, cam, night=not day)

    cur.execute("""
        INSERT INTO counts_v3 VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING
    """, (cam, ts, day, status, score, total, counts["car"], counts["truck"],
          counts["bus"], dirs["eastbound"], dirs["westbound"], METHOD))

    if i % 200 == 0:
        conn.commit()
        print(f"  {i}/{len(todo)}  ({ts:%b %d %H:%M} {cam})")

conn.commit()
cur.close()
conn.close()
print("✅ Backfill v2 done")