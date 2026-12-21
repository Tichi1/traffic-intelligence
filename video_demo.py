"""
Demo video: record a live clip from one camera and draw the model's
boxes + direction polygons on every frame.

  python3 video_demo.py "US 50 AT MD 202"          (20 seconds)
  python3 video_demo.py "US 50 AT MD 202" 30       (30 seconds)

Box colors: BLUE = counted eastbound, ORANGE = counted westbound,
GRAY = detected but ignored (wheels outside both polygons).
Output: videos/<camera>_<time>.mp4
"""
import os
import subprocess
import sys
import time
from datetime import datetime

import cv2
import supervision as sv

from cameras import CAMERAS
from collect import model, ZONES, POLYGONS, safe
CONFIDENCE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4

CAM = sys.argv[1] if len(sys.argv) > 1 else "US 50 AT MD 202"
SECONDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
EVERY = 2          # run the model on every 2nd frame -> 15 fps output
SCALE = 2
BLUE, ORANGE, GRAY = (255, 120, 0), (0, 140, 255), (160, 160, 160)

camera = next((c for c in CAMERAS if c["name"] == CAM), None)
if camera is None:
    sys.exit("Unknown camera. Options:\n  " + "\n  ".join(c["name"] for c in CAMERAS))
os.makedirs("videos", exist_ok=True)

# 1. Record frames from the live stream
print(f"Recording {SECONDS}s from {CAM}...")
cap = cv2.VideoCapture(camera["stream_url"], cv2.CAP_FFMPEG,
                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
frames, start = [], time.time()
while time.time() - start < SECONDS:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()
if not frames:
    sys.exit("❌ No frames from the stream, try again in a minute")
frames = frames[::EVERY]
print(f"Got {len(frames)} frames, running the model...")

# 2. Detect + draw
x, y, w, h = ZONES[CAM]
out_tmp = f"videos/_tmp.mp4"
writer = None

t0 = time.time() # start timing the model


for i, frame in enumerate(frames, 1):
    crop = frame[y:y + h, x:x + w].copy()
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)

    which = ["ignored"] * len(det)
    counts = {}
    for d, zone in POLYGONS.get(CAM, {}).items():
        inside = zone.trigger(det)
        counts[d] = int(inside.sum())
        for j, hit in enumerate(inside):
            if hit:
                which[j] = d

    for d, zone in POLYGONS.get(CAM, {}).items():
        cv2.polylines(crop, [zone.polygon], True, BLUE if d == "eastbound" else ORANGE, 1)
    for (x1, y1, x2, y2), d in zip(det.xyxy.astype(int), which):
        c = BLUE if d == "eastbound" else ORANGE if d == "westbound" else GRAY
        cv2.rectangle(crop, (x1, y1), (x2, y2), c, 2)
        cv2.circle(crop, ((x1 + x2) // 2, y2), 3, c, -1)

    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    big = big[:big.shape[0] // 2 * 2, :big.shape[1] // 2 * 2]      # even size for H.264
    cv2.rectangle(big, (0, 0), (big.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(big, f"{CAM}   EAST {counts.get('eastbound', '-')}   WEST {counts.get('westbound', '-')}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if writer is None:
        writer = cv2.VideoWriter(out_tmp, cv2.VideoWriter_fourcc(*"mp4v"),
                                 30 / EVERY, (big.shape[1], big.shape[0]))
    writer.write(big)
    if i % 50 == 0:
        print(f"  {i}/{len(frames)}")
writer.release()

secs = time.time() - t0 # stop timing the model

print(f"⏱ Model: {secs:.1f}s for {len(frames)} frames = {secs / len(frames) * 1000:.0f} ms per frame")

# 3. Convert to H.264 so it plays everywhere (QuickTime, browsers, slides)
out = f"videos/{safe(CAM)}_{datetime.now():%Y%m%d_%H%M}_conf{CONFIDENCE}.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out_tmp, "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out], check=True)
os.remove(out_tmp)
print(f"✅ Saved {out}")
subprocess.run(["open", out])