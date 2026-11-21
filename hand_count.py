"""
Hand-count validation of the counting system (model + polygons).

Shows 10 random daytime frames per camera (from Oct 20 on, so none of the
training days). You count the vehicles yourself; the script compares your
counts with the model's counts stored in counts_v2.

The model's boxes are NOT shown, so your count is not influenced by them.

Rule (same as the model): a vehicle counts if its WHEELS are inside the polygon.
  Blue  polygon = EASTBOUND
  Orange polygon = WESTBOUND

In the terminal type:   E W   (e.g. "3 2")    Sandy Point West: only W (e.g. "4")
                        s = skip (frame unreadable)   q = quit and save
Progress is saved after every frame; run again to continue where you stopped.
Run with --results to only print the results.
"""
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from database import get_connection

PER_CAMERA = 10
FROM = datetime(2026, 10, 20)
OUT = "validation/hand_counts.csv"
SEED = 42

ZONES = json.load(open("zones.json"))
POLYGONS = json.load(open("polygons.json"))
os.makedirs("validation", exist_ok=True)


def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def load_model_counts():
    conn = get_connection()
    df = pd.read_sql("""
        SELECT camera_location AS camera, timestamp, vehicle_count,
               eastbound_count, westbound_count
        FROM counts_v2
        WHERE camera_status = 'ok' AND is_daylight AND timestamp >= %s
    """, conn, params=(FROM,))
    conn.close()
    df["path"] = [f"frames_raw/{safe(c)}_{t:%Y%m%d_%H%M%S}.jpg"
                  for c, t in zip(df["camera"], df["timestamp"])]
    return df[df["path"].map(os.path.exists)]


def show(frame, camera):
    x, y, w, h = ZONES[camera]
    crop = frame[y:y + h, x:x + w].copy()
    colors = {"eastbound": (255, 120, 0), "westbound": (0, 140, 255)}
    for d, pts in POLYGONS.get(camera, {}).items():
        p = np.array(pts, np.int32)
        cv2.polylines(crop, [p], True, colors[d], 2)
        cv2.putText(crop, d[:4].upper(), tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, colors[d], 2)
    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.imshow("hand count", big)
    cv2.waitKey(500)


def results():
    hc = pd.read_csv(OUT, parse_dates=["timestamp"])
    hc = hc[hc["skipped"] == False].copy()
    hc["E_err"] = hc["model_E"] - hc["human_E"]
    hc["W_err"] = hc["model_W"] - hc["human_W"]
    hc["T_err"] = hc["model_total"] - hc["human_total"]

    def summary(g):
        return pd.Series({
            "frames": len(g),
            "human_avg": g["human_total"].mean(),
            "model_avg": g["model_total"].mean(),
            "MAE_total": g["T_err"].abs().mean(),
            "bias_total": g["T_err"].mean(),          # < 0 = model undercounts
            "MAE_E": g["E_err"].abs().mean(),
            "MAE_W": g["W_err"].abs().mean(),
            "exact_%": (g["T_err"] == 0).mean() * 100,
        })

    per_cam = hc.groupby("camera").apply(summary, include_groups=False)
    overall = summary(hc).to_frame("ALL CAMERAS").T
    table = pd.concat([per_cam, overall]).round(2)
    print("\n" + table.to_string())
    print(f"\nTotal vehicles: human {int(hc['human_total'].sum())}, "
          f"model {int(hc['model_total'].sum())}")
    print("bias < 0 means the model undercounts; > 0 means it overcounts")
    table.to_csv("validation/results.csv")
    print("✅ Saved validation/results.csv")


if "--results" in sys.argv:
    results()
    sys.exit()

model = load_model_counts()
sample = (model.groupby("camera", group_keys=False)
               .apply(lambda g: g.sample(min(PER_CAMERA, len(g)), random_state=SEED))
               .sample(frac=1, random_state=SEED)          # mix cameras
               .reset_index(drop=True))

done = pd.read_csv(OUT)["path"].tolist() if os.path.exists(OUT) else []
todo = sample[~sample["path"].isin(done)]
print(f"{len(sample)} frames in the sample, {len(todo)} left to count\n")

for i, row in enumerate(todo.itertuples(), 1):
    frame = cv2.imread(row.path)
    has_east = "eastbound" in POLYGONS.get(row.camera, {})
    show(frame, row.camera)
    prompt = "E W" if has_east else "W"
    while True:
        ans = input(f"[{i}/{len(todo)}] {row.camera}  {row.timestamp:%b %d %H:%M}  → {prompt}: ").strip().lower()
        if ans in ("q", "s"):
            break
        nums = ans.split()
        if all(n.isdigit() for n in nums) and len(nums) == (2 if has_east else 1):
            break
        print(f"   type {prompt} as numbers, s to skip, q to quit")
    if ans == "q":
        break

    if ans == "s":
        hE = hW = None
    elif has_east:
        hE, hW = map(int, nums)
    else:
        hE, hW = None, int(nums[0])

    rec = pd.DataFrame([{
        "camera": row.camera, "timestamp": row.timestamp, "path": row.path,
        "skipped": ans == "s",
        "human_E": hE, "human_W": hW,
        "human_total": None if ans == "s" else (hE or 0) + hW,
        "model_E": row.eastbound_count, "model_W": row.westbound_count,
        "model_total": row.vehicle_count,
    }])
    rec.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)

cv2.destroyAllWindows()
if os.path.exists(OUT):
    results()
