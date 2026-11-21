"""
Night review of the counting system (model from collect.py + polygons + night masks).

Shows 5 random NIGHT frames per camera, 5pm-10pm, from Nov 6 on (after the
night training images were picked, so none of them were used for training).

Box colors:  BLUE = counted eastbound   ORANGE = counted westbound
             GRAY = detected but ignored (wheels outside both polygons)
Black area = night mask (glare zone, not counted).

In the terminal:
  Enter  = model is right
  E W    = model is wrong, type the correct counts (e.g. "3 2")
  s = skip (you honestly can't count it)   q = quit and save
Saves to validation/night_counts.csv; run again to continue.
Results:  python3 review_night.py --results
"""
import glob
import json
import os
import random
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from cameras import CAMERAS
from collect import model, ZONES, POLYGONS, CONFIDENCE, safe
from sun_utils import is_daylight

PER_CAMERA = 5
FROM = datetime(2026, 11, 6)
HOURS = range(17, 22)
OUT = "validation/night_counts.csv"
random.seed(42)
os.makedirs("validation/review_night", exist_ok=True)
MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}
BLUE, ORANGE, GRAY = (255, 120, 0), (0, 140, 255), (160, 160, 160)


def results():
    hc = pd.read_csv(OUT)
    hc = hc[hc["skipped"] == False].copy()
    for d in ("E", "W"):
        hc[f"{d}_err"] = hc[f"model_{d}"] - hc[f"human_{d}"]
    hc["T_err"] = hc["model_total"] - hc["human_total"]

    def summary(g):
        return pd.Series({
            "frames": len(g),
            "human_avg": g["human_total"].mean(),
            "model_avg": g["model_total"].mean(),
            "MAE_total": g["T_err"].abs().mean(),
            "bias_total": g["T_err"].mean(),
            "MAE_E": g["E_err"].abs().mean(),
            "MAE_W": g["W_err"].abs().mean(),
            "bias_E": g["E_err"].mean(),
            "bias_W": g["W_err"].mean(),
            "exact_%": (g["T_err"] == 0).mean() * 100,
        })

    table = pd.concat([hc.groupby("camera").apply(summary, include_groups=False),
                       summary(hc).to_frame("ALL CAMERAS").T]).round(2)
    print("\n" + table.to_string())
    print(f"\nTotal vehicles at night: human {int(hc['human_total'].sum())}, "
          f"model {int(hc['model_total'].sum())}   (bias < 0 = undercount)")
    table.to_csv("validation/night_results.csv")
    print("✅ Saved validation/night_results.csv")


if "--results" in sys.argv:
    results()
    sys.exit()


def detect(frame, camera):
    x, y, w, h = ZONES[camera]
    crop = frame[y:y + h, x:x + w].copy()
    m = MASKS.get(camera)
    if isinstance(m, dict):                       # new format: black out the glare zone
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:                                       # old format: keep only this area
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)

    counted, which = {}, ["ignored"] * len(det)
    for d, zone in POLYGONS.get(camera, {}).items():
        inside = zone.trigger(det)
        counted[d] = int(inside.sum())
        for i, hit in enumerate(inside):
            if hit:
                which[i] = d

    for d, zone in POLYGONS.get(camera, {}).items():
        cv2.polylines(crop, [zone.polygon], True, BLUE if d == "eastbound" else ORANGE, 1)
    for (x1, y1, x2, y2), d in zip(det.xyxy.astype(int), which):
        c = BLUE if d == "eastbound" else ORANGE if d == "westbound" else GRAY
        cv2.rectangle(crop, (x1, y1), (x2, y2), c, 2)
        cv2.circle(crop, ((x1 + x2) // 2, y2), 3, c, -1)

    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(big, (0, 0), (big.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(big, f"MODEL  E {counted.get('eastbound', '-')}  /  W {counted.get('westbound', '-')}"
                     f"   ignored {which.count('ignored')}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return big, counted.get("eastbound"), counted.get("westbound")


done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["camera", "path"])
todo = []
for cam in [c["name"] for c in CAMERAS]:
    need = PER_CAMERA - int((done["camera"] == cam).sum())
    if need <= 0:
        continue
    pool = []
    for f in glob.glob(f"frames_raw/{safe(cam)}_*.jpg"):
        d, t = os.path.basename(f)[:-4].rsplit("_", 2)[1:]
        ts = datetime.strptime(d + t, "%Y%m%d%H%M%S")
        if ts >= FROM and ts.hour in HOURS and not is_daylight(ts) and f not in set(done["path"]):
            pool.append((cam, ts, f))
    todo += random.sample(pool, min(need, len(pool)))
random.shuffle(todo)
print(f"{len(todo)} night frames to review\n")

for i, (cam, ts, path) in enumerate(todo, 1):
    img, mE, mW = detect(cv2.imread(path), cam)
    cv2.imwrite(f"validation/review_night/{os.path.basename(path)}", img)
    cv2.imshow("night review", img)
    cv2.waitKey(500)

    has_east = mE is not None
    while True:
        ans = input(f"[{i}/{len(todo)}] {cam}  {ts:%b %d %H:%M}  model E {mE if has_east else '-'} / W {mW}"
                    f"  → Enter if right, or correct {'E W' if has_east else 'W'}: ").strip().lower()
        nums = ans.split()
        if ans in ("", "q", "s"):
            break
        if all(n.isdigit() for n in nums) and len(nums) == (2 if has_east else 1):
            break
        print("   press Enter, or type the correct numbers, s to skip, q to quit")
    if ans == "q":
        break
    if ans == "s":
        hE = hW = None
    elif ans == "":
        hE, hW = mE, mW
    elif has_east:
        hE, hW = map(int, nums)
    else:
        hE, hW = None, int(nums[0])

    pd.DataFrame([{
        "camera": cam, "timestamp": ts, "path": path, "skipped": ans == "s",
        "human_E": hE, "human_W": hW,
        "human_total": None if ans == "s" else (hE or 0) + hW,
        "model_E": mE, "model_W": mW, "model_total": (mE or 0) + mW,
    }]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)

cv2.destroyAllWindows()
if os.path.exists(OUT):
    results()