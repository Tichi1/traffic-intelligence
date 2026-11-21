"""
Backfill: re-count every saved frame in frames_raw/ with the fine-tuned
RF-DETR model + direction polygons, so the whole dataset uses one method.

Results go to a NEW table (counts_v2). camera_observations is not touched.
"""
import glob
import os
from datetime import datetime

import cv2

# Reuses the exact same model, zones, polygons and health check as collect.py
from collect import count_vehicles, view_score, safe, VIEW_THRESHOLD
from cameras import CAMERAS
from database import get_connection
from sun_utils import is_daylight

START = datetime(2026, 10, 18, 15, 0)        # final 7-camera set went live Oct 18 3:02pm
METHOD = "rfdetr-m-v1-poly-backfill"

NAME_BY_SAFE = {safe(c["name"]): c["name"] for c in CAMERAS}


def parse(path):
    """'US_50_AT_MD_202_20261025_154900.jpg' -> ('US 50 AT MD 202', datetime)"""
    stem = os.path.basename(path)[:-4]
    cam_safe, d, t = stem.rsplit("_", 2)
    return NAME_BY_SAFE.get(cam_safe), datetime.strptime(d + t, "%Y%m%d%H%M%S")


conn = get_connection()
cur = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS counts_v2 (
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

cur.execute("SELECT camera_location, timestamp FROM counts_v2")
done = set(cur.fetchall())

files = sorted(glob.glob("frames_raw/*.jpg"))
todo = []
for f in files:
    try:
        cam, ts = parse(f)
    except ValueError:
        continue
    if cam is None or ts < START or (cam, ts) in done:
        continue                              # removed camera, too old, or already counted
    todo.append((f, cam, ts))

print(f"{len(files)} frames on disk, {len(todo)} to count")

for i, (f, cam, ts) in enumerate(todo, 1):
    frame = cv2.imread(f)
    if frame is None:
        continue
    score = view_score(frame, cam)
    day = is_daylight(ts)

    if day and score < VIEW_THRESHOLD:
        status, total, counts = "moved", None, {"car": None, "truck": None, "bus": None}
        dirs = {"eastbound": None, "westbound": None}
    else:
        status = "ok" if day else "night"
        total, counts, dirs = count_vehicles(frame, cam)

    cur.execute("""
        INSERT INTO counts_v2 VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING
    """, (cam, ts, day, status, score, total, counts["car"], counts["truck"],
          counts["bus"], dirs["eastbound"], dirs["westbound"], METHOD))

    if i % 100 == 0:
        conn.commit()
        print(f"  {i}/{len(todo)}  ({ts:%b %d %H:%M} {cam})")

conn.commit()
cur.close()
conn.close()
print("✅ Backfill done")