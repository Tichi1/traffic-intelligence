"""
make_crops_v4.py - pick photos for training model v4 and crop them to each camera's zone.

Focus: the 3 cameras CHART lowered to 352x240 (v3 never saw them at that size).
  low-res cameras (Kent Narrows from Dec 1, US 301 Split and MD 331 from Dec 7): 40 each (28 day, 12 night)
  other 4 cameras (Nov 22 on): 15 each (10 day, 5 night), so v4 keeps what v3 knows
Half of each camera's picks come from busy moments (most vehicles), half from any time.
Only rows with status ok / night (no turned or moved cameras).
Output: crops_v4/  -> upload to the Roboflow project route5-crops and label.
"""
import json
import os
import random
import shutil

import cv2
import pandas as pd

from database import get_connection

random.seed(4)
OUT = "crops_v4"
LOWRES = {"US 50 AT KENT NARROWS BRIDGE": "2026-12-01",     # date CHART lowered the resolution
          "US 50 AT US 301 SPLIT": "2026-12-07",
          "US 50 AT MD 331": "2026-12-07"}
ZONES = json.load(open("zones.json"))
ZONES_LOW = json.load(open("zones_lowres.json"))

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def pick(df, n):
    """Half from busy moments (top 25% vehicle counts), half from any other time."""
    if len(df) <= n:
        return df
    busy = df[df["vehicle_count"] >= df["vehicle_count"].quantile(0.75)]
    a = busy.sample(min(n // 2, len(busy)), random_state=4)
    b = df.drop(a.index).sample(n - len(a), random_state=4)
    return pd.concat([a, b])


# pick the photos and crop them

# all usable v3 rows since Nov 22 (the live collect.py rows, with their 5 photos saved)
conn = get_connection()
rows = pd.read_sql("""
    SELECT camera_location AS camera, timestamp, camera_status, vehicle_count
    FROM camera_observations
    WHERE model_version = 'rfdetr-v3'
      AND camera_status IN ('ok', 'night')
      AND timestamp >= '2026-11-22'
""", conn)
conn.close()

total = 0
for cam in sorted(rows["camera"].unique()):
    d = rows[rows["camera"] == cam]
    if cam in LOWRES:                                   # only photos after the resolution change
        d = d[d["timestamp"] >= LOWRES[cam]]
        n_day, n_night = 28, 12
    else:
        n_day, n_night = 10, 5
    chosen = pd.concat([pick(d[d["camera_status"] == "ok"], n_day),
                        pick(d[d["camera_status"] == "night"], n_night)])

    saved = 0
    for r in chosen.itertuples():
        ts = r.timestamp.to_pydatetime()
        j = random.randint(1, 5)                        # one of the 5 photos, at random
        f = f"frames_all/{ts:%Y-%m-%d}/{safe(cam)}_{ts:%Y%m%d_%H%M%S}_f{j}.jpg"
        img = cv2.imread(f)
        if img is None:
            continue
        low = img.shape[:2] == (240, 352) and cam in ZONES_LOW
        if cam in LOWRES and not low:                   # change day: skip leftover 640x480 photos
            continue
        x, y, w, h = (ZONES_LOW if low else ZONES)[cam]
        tag = "low" if low else "std"
        cv2.imwrite(f"{OUT}/{safe(cam)}_{ts:%Y%m%d_%H%M%S}_f{j}_{tag}.jpg", img[y:y + h, x:x + w])
        saved += 1

    total += saved
    print(f"{cam:32} {len(d):5} rows available -> {saved} crops")

print(f"\n✅ {total} crops saved in {OUT}/: upload roboflow (route5-crops)")