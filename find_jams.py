"""
Find jam photos for labeling (model v3).

A photo is a jam candidate when the CHART speed at its camera was below MAX_MPH
in at least one direction (speed columns come from build_dataset.py).

1. Reads data/dataset.csv   (run build_dataset.py first, so it is up to date)
2. Keeps the jam photos that still exist in frames_raw/
3. Groups them into episodes (same camera, photos less than EPISODE_GAP_MIN apart)
4. Picks a varied set: the slowest moments of each jam, at least MIN_GAP_MIN apart,
   at most PER_EPISODE per episode
5. Crops them to each camera's zone -> jam_crops/   (ready to upload to route5-crops)
   and saves the list -> jam_crops/jam_candidates.csv

The speed sensor says "there is a jam near this camera", not "the jam is visible in
this photo", so look at every crop before labeling it.

  python3 build_dataset.py
  python3 find_jams.py
"""
import json
import os
import shutil

import cv2
import pandas as pd

MAX_MPH = 30            # jam = speed below this
EPISODE_GAP_MIN = 60    # photos closer than this (same camera) belong to the same jam
MIN_GAP_MIN = 30        # picked photos of one camera are at least this far apart
PER_EPISODE = 3         # at most this many photos from one jam
OUT = "jam_crops"

ZONES = json.load(open("zones.json"))


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


df = pd.read_csv("data/dataset.csv", parse_dates=["timestamp"]) # read data
print(f"dataset.csv: {len(df)} photos, {df['timestamp'].min():%b %d} to {df['timestamp'].max():%b %d %H:%M}")

# 1. jam photos: slow in at least one direction
east = df["speed_east"] < MAX_MPH # finding jam rows
west = df["speed_west"] < MAX_MPH
jam = df[east | west].copy()
jam["direction"] = ["both" if e and w else "east" if e else "west" for e, w in zip(east[jam.index], west[jam.index])]
jam["speed"] = [min(v for v in (e, w) if pd.notna(v)) for e, w in zip(jam["speed_east"], jam["speed_west"])]
# source of the slower direction
jam["source"] = [sw if pd.isna(e) or (pd.notna(w) and w < e) else se
                 for e, w, se, sw in zip(jam["speed_east"], jam["speed_west"],
                                         jam["speed_source_east"], jam["speed_source_west"])]

#  only photos that are still on disk
jam["path"] = [f"frames_raw/{safe(c)}_{t:%Y%m%d_%H%M%S}.jpg" for c, t in zip(jam["camera"], jam["timestamp"])]
found = jam["path"].map(os.path.exists)
print(f"Jam photos (speed < {MAX_MPH} mph): {len(jam)}   with the photo on disk: {int(found.sum())}")
jam = jam[found].sort_values(["camera", "timestamp"]).reset_index(drop=True)
if jam.empty:
    raise SystemExit("No jam photos found yet.")

#  episodes: a new one starts when the camera changes or the gap is long
gap = jam.groupby("camera")["timestamp"].diff().dt.total_seconds() / 60
jam["episode"] = (gap.isna() | (gap > EPISODE_GAP_MIN)).cumsum()

# varied pick. for each jam  go through the photos slowest to fastest
picked = []
for _, ep in jam.groupby("episode"):
    times = []
    for i, t in ep.sort_values("speed")["timestamp"].items():      # slowest moments first
        if len(times) < PER_EPISODE and all(abs((t - u).total_seconds()) / 60 >= MIN_GAP_MIN for u in times):
            picked.append(i)
            times.append(t)
sel = jam.loc[sorted(picked)].copy()

# cut each photo to its camera zone
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
for path, cam in zip(sel["path"], sel["camera"]):
    x, y, w, h = ZONES[cam]
    cv2.imwrite(f"{OUT}/jam_{os.path.basename(path)}", cv2.imread(path)[y:y + h, x:x + w])


sel["when"] = sel["timestamp"].dt.strftime("%a %b %d %H:%M")
sel["light"] = sel["is_daylight"].map({True: "day", False: "night"})
table = sel[["camera", "when", "light", "direction", "speed", "source",
             "eastbound_count", "westbound_count"]].rename(
    columns={"speed": "mph", "eastbound_count": "model_E", "westbound_count": "model_W"})
table.to_csv(f"{OUT}/jam_candidates.csv", index=False)

# print
print(f"Different jams (episodes): {jam['episode'].nunique()}   picked photos: {len(sel)}\n")
print(table.to_string(index=False))
print("\nPicked photos per camera:")
print(sel.groupby(["camera", "light"]).size().unstack(fill_value=0).to_string())
print(f"\n✅ {len(sel)} crops in {OUT}/  (list in {OUT}/jam_candidates.csv)")
print("Source 'spot' = sensor at the camera (reliable). 'segment' = long stretch of road, "
      "the jam may not be in view.")
