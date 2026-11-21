"""
Compare model v2 and model v3 on the jam photos.

For every crop in jam_crops/ (made by find_jams.py) it counts vehicles with both
models, the same way collect.py does (confidence 0.4, one box per vehicle, direction
polygons, night mask at night), and prints the two counts side by side.

It also saves each photo with the v3 boxes drawn -> compare_v3/   (to check by eye)
and the table -> compare_v3/compare_v3.csv

Most of these photos were used to train v3, so v3 has an advantage on them. The fair
ones are marked in Roboflow as "test" (5 photos); the real check is your hand counts.
"""
import glob
import json
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

from sun_utils import is_daylight

load_dotenv()

CONFIDENCE = 0.4
MODELS = {"v2": "route5-crops/2", "v3": "route5-crops/3"}
IN = "jam_crops"
OUT = "compare_v3"

ZONES = json.load(open("zones.json")) # zones of the camera 
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {} # night 
POLYGONS = {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                    triggering_anchors=[sv.Position.BOTTOM_CENTER])
                  for d, p in dirs.items()}
            for cam, dirs in json.load(open("polygons.json")).items()}


def safe(name): # usable 
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


CAMERA_OF = {safe(cam): cam for cam in ZONES}      # file name piece -> real camera name


def apply_night_mask(crop, camera_name):
    m = NIGHT_MASKS.get(camera_name) # apply night mask if they have
    if isinstance(m, dict):
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop


def count(model, crop, camera_name): # count how many cars
    """Same counting rule as collect.py. Returns east, west and the boxes that counted."""
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)
    dirs = {"eastbound": 0, "westbound": 0}
    in_any = np.zeros(len(det), dtype=bool)
    for d, zone in POLYGONS.get(camera_name, {}).items():
        inside = zone.trigger(det)
        dirs[d] = int(inside.sum())
        in_any |= inside
    return dirs["eastbound"], dirs["westbound"], det[in_any]


print("Loading models...")
models = {name: get_model(mid, api_key=os.environ["ROBOFLOW_API_KEY"]) for name, mid in MODELS.items()}
os.makedirs(OUT, exist_ok=True)
boxes = sv.BoxAnnotator(thickness=1)

rows = []
for path in sorted(glob.glob(f"{IN}/jam_*.jpg")):
    # file name: jam_<camera>_<YYYYMMDD>_<HHMMSS>.jpg
    cam_key, date, clock = os.path.basename(path)[4:-4].rsplit("_", 2)
    cam = CAMERA_OF.get(cam_key)
    if cam is None:
        print(f"skip (unknown camera): {path}")
        continue
    when = datetime.strptime(date + clock, "%Y%m%d%H%M%S")
    night = not is_daylight(when)

    crop = cv2.imread(path)
    if night:
        crop = apply_night_mask(crop, cam)

    row = {"camera": cam.replace("US 50 AT ", ""), "when": f"{when:%a %b %d %H:%M}",
           "light": "night" if night else "day"}
    for name, model in models.items():
        e, w, det = count(model, crop, cam)
        row[f"{name}_E"], row[f"{name}_W"], row[f"{name}_total"] = e, w, e + w
        if name == "v3":
            cv2.imwrite(f"{OUT}/{os.path.basename(path)}", boxes.annotate(crop.copy(), det))
    row["diff"] = row["v3_total"] - row["v2_total"]
    rows.append(row)

t = pd.DataFrame(rows)
if t.empty:
    raise SystemExit(f"No photos found in {IN}/. Run find_jams.py first.")
t.to_csv(f"{OUT}/compare_v3.csv", index=False)

print(t.to_string(index=False))
print("\nAverage vehicles per photo:")
print(t.groupby(["camera", "light"])[["v2_total", "v3_total", "diff"]].mean().round(1).to_string())
print(f"\nAll {len(t)} photos:  v2 counted {t['v2_total'].sum()}   v3 counted {t['v3_total'].sum()}   "
      f"({(t['v3_total'].sum() / max(t['v2_total'].sum(), 1) - 1) * 100:+.0f}%)")
print(f"v3 higher in {(t['diff'] > 0).sum()} photos, equal in {(t['diff'] == 0).sum()}, "
      f"lower in {(t['diff'] < 0).sum()}")
print(f"\n✅ Photos with the v3 boxes in {OUT}/  (table in {OUT}/compare_v3.csv)")
