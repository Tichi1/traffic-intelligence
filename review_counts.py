"""
Visual review of the counting system: model boxes + polygons on each frame.

Box colors:
  BLUE   = counted EASTBOUND
  ORANGE = counted WESTBOUND
  GRAY   = detected but ignored (wheels outside both polygons)
The dot on each box is its bottom-center (the wheels) = what decides the count.

In the terminal:
  Enter      = model is right
  E W        = model is wrong, type the correct counts (e.g. "3 2"; Sandy Point: just W)
  s = skip   q = quit and save
Saves to validation/hand_counts.csv (same file as hand_count.py, so frames
already counted there are skipped and everything ends up in one results table).
Annotated images are saved to validation/review/ (useful as thesis figures).

Results:  python3 hand_count.py --results
"""
import os
from datetime import datetime

import cv2
import pandas as pd
import supervision as sv

from collect import model, ZONES, POLYGONS, CONFIDENCE, safe
from database import get_connection

PER_CAMERA = 5
FROM = datetime(2026, 10, 20)
OUT = "validation/hand_counts.csv"
SEED = 42
os.makedirs("validation/review", exist_ok=True)

BLUE, ORANGE, GRAY = (255, 120, 0), (0, 140, 255), (160, 160, 160)


def detect(frame, camera):
    x, y, w, h = ZONES[camera]
    crop = frame[y:y + h, x:x + w].copy()
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)

    counted = {}
    which = ["ignored"] * len(det)
    for d, zone in POLYGONS.get(camera, {}).items():
        inside = zone.trigger(det)
        counted[d] = int(inside.sum())
        for i, ok in enumerate(inside):
            if ok:
                which[i] = d

    # draw polygons
    for d, zone in POLYGONS.get(camera, {}).items():
        cv2.polylines(crop, [zone.polygon], True, BLUE if d == "eastbound" else ORANGE, 1)
    # draw boxes
    for (x1, y1, x2, y2), d in zip(det.xyxy.astype(int), which):
        c = BLUE if d == "eastbound" else ORANGE if d == "westbound" else GRAY
        cv2.rectangle(crop, (x1, y1), (x2, y2), c, 2)
        cv2.circle(crop, ((x1 + x2) // 2, y2), 3, c, -1)

    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    label = (f"MODEL  E {counted.get('eastbound', '-')}  /  W {counted.get('westbound', '-')}"
             f"   ignored {which.count('ignored')}")
    cv2.rectangle(big, (0, 0), (big.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(big, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return big, counted.get("eastbound"), counted.get("westbound")


conn = get_connection()
frames = pd.read_sql("""
    SELECT camera_location AS camera, timestamp FROM counts_v2
    WHERE camera_status = 'ok' AND is_daylight AND timestamp >= %s
""", conn, params=(FROM,))
conn.close()
frames["path"] = [f"frames_raw/{safe(c)}_{t:%Y%m%d_%H%M%S}.jpg"
                  for c, t in zip(frames["camera"], frames["timestamp"])]
frames = frames[frames["path"].map(os.path.exists)]

done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["camera", "path"])
done_per_cam = done.groupby("camera").size()

todo = []
for cam, g in frames.groupby("camera"):
    need = PER_CAMERA - int(done_per_cam.get(cam, 0))
    if need > 0:
        g = g[~g["path"].isin(done["path"])]
        todo.append(g.sample(min(need, len(g)), random_state=SEED))
todo = pd.concat(todo).sample(frac=1, random_state=SEED) if todo else pd.DataFrame()
print(f"{len(todo)} frames to review\n")

for i, row in enumerate(todo.itertuples(), 1):
    img, mE, mW = detect(cv2.imread(row.path), row.camera)
    cv2.imwrite(f"validation/review/{os.path.basename(row.path)}", img)
    cv2.imshow("review", img)
    cv2.waitKey(500)

    has_east = mE is not None
    prompt = "Enter if right, or correct E W" if has_east else "Enter if right, or correct W"
    while True:
        ans = input(f"[{i}/{len(todo)}] {row.camera}  {row.timestamp:%b %d %H:%M}  "
                    f"model E {mE if has_east else '-'} / W {mW}  → {prompt}: ").strip().lower()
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
        "camera": row.camera, "timestamp": row.timestamp, "path": row.path,
        "skipped": ans == "s",
        "human_E": hE, "human_W": hW,
        "human_total": None if ans == "s" else (hE or 0) + hW,
        "model_E": mE, "model_W": mW,
        "model_total": (mE or 0) + mW,
    }]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)

cv2.destroyAllWindows()
print("\nDone. See results with:  python3 hand_count.py --results")