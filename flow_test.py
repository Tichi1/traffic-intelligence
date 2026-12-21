"""
flow_test.py - prototype: count vehicles PASSING each direction (flow), not vehicles in one photo.

  python flow_test.py "US 50 AT MD 202"                     record a 15 s clip, then count
  python flow_test.py "US 50 AT MD 202" clips/<file>.mp4    count a clip already recorded

How: model on every 3rd frame (10 fps) + ByteTrack gives each vehicle an ID.
A vehicle counts once for a direction if its wheels are ever inside that direction's polygon.
Output: counts, vehicles per minute, and an annotated video with each vehicle's ID.
"""
import os
import sys
from datetime import datetime
import numpy as np

import cv2
import supervision as sv

from cameras import CAMERAS
from collect import model, ZONES, POLYGONS, ZONES_LOW, POLYGONS_LOW, safe


CONFIDENCE = 0.2
CLIP_SECONDS = 15
              # model on every 3rd frame: 30 fps stream -> ~10 fps
EVERY = 3
CAM = sys.argv[1]
camera = next(c for c in CAMERAS if c["name"] == CAM)
os.makedirs("clips", exist_ok=True)


def record(stream_url, seconds):
    """Save `seconds` of footage to clips/. Counts FRAMES, not clock time,
    because the stream sends a buffered burst when it connects."""
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    path = f"clips/{safe(CAM)}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    writer, n = None, 0
    while n < seconds * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
        n += 1
    cap.release()
    if writer:
        writer.release()
    print(f"🎥 Recorded {n} frames = {n / fps:.1f} s -> {path}")
    return path if n else None

# Part that will count

def count_flow(path):
    """Track vehicles through the clip and count unique IDs per direction polygon."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    every = max(1, round(fps / 10))      # aim for ~10 analyzed frames per second (30 fps -> 3, 15 fps -> 2)
    tracker = sv.ByteTrack(frame_rate=round(fps / every))
    seen = {"eastbound": set(), "westbound": set()} # IDs that passed each direction
    lines = {}
    crossers = {"eastbound": set(), "westbound": set()}   # IDs that crossed each line (each once)
    colors = {"eastbound": (255, 120, 0), "westbound": (0, 140, 255)}   # blue / orange
    out_path = path.replace(".mp4", "_flow.mp4")
    writer, i = None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % every:                  # skip 2 of every 3 frames
            continue

        # same zones/polygons as collect.py (low-res ones if the camera is 352x240)
        low = frame.shape[:2] == (240, 352) and CAM in ZONES_LOW
        x, y, w, h = (ZONES_LOW if low else ZONES)[CAM]
        polygons = (POLYGONS_LOW if low else POLYGONS)[CAM]
        if not lines:   # first frame only: a horizontal line across the middle of each polygon
            for d, zone in polygons.items():
                p = zone.polygon
                ymid = int(p[:, 1].mean())
                lines[d] = sv.LineZone(start=sv.Point(int(p[:, 0].min()), ymid),
                                       end=sv.Point(int(p[:, 0].max()), ymid),
                                       triggering_anchors=[sv.Position.BOTTOM_CENTER])
        crop = frame[y:y + h, x:x + w].copy()

        det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
        in_zone = np.zeros(len(det), dtype=bool)
        for zone in polygons.values():
            in_zone |= zone.trigger(det)
        det = det[in_zone]                 # only vehicles inside a direction polygon get tracked
        det = tracker.update_with_detections(det)       # gives each vehicle an ID number. check previous frame

        for d, zone in polygons.items():
            inside = zone.trigger(det)                  # wheels inside this polygon?
            seen[d].update(det.tracker_id[inside].tolist())
            d_det = det[inside]
            crossed_in, crossed_out = lines[d].trigger(d_det)          # who crossed in this frame
            crossers[d].update(d_det.tracker_id[crossed_in | crossed_out].tolist())
            cv2.line(crop, lines[d].vector.start.as_xy_int_tuple(),
                     lines[d].vector.end.as_xy_int_tuple(), colors[d], 2)
            cv2.polylines(crop, [zone.polygon], True, colors[d], 1)

        # draw each vehicle's box and ID so we can check by eye
        for (x1, y1, x2, y2), tid in zip(det.xyxy.astype(int), det.tracker_id):
            cv2.rectangle(crop, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(crop, str(tid), (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        big = cv2.resize(crop, None, fx=2, fy=2)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / every, (big.shape[1], big.shape[0]))
        writer.write(big)

    cap.release()
    if writer:
        writer.release()
    # return cars that crossed the line
    crossed = {d: len(ids) for d, ids in crossers.items()}
    return {d: len(ids) for d, ids in seen.items()}, crossed, i / fps, out_path

# only if we run the file
if __name__ == "__main__":
    # use a clip you pass in, or record a new one
    path = sys.argv[2] if len(sys.argv) > 2 else record(camera["stream_url"], CLIP_SECONDS)
    if not path:
        sys.exit("❌ No frames from the stream, try again in a minute")

    passed, crossed, seconds, out = count_flow(path)

    print(f"\n{CAM}   ({seconds:.1f} s of video)")
    for d in ("eastbound", "westbound"):
        c = crossed.get(d, 0)
        print(f"  {d:9}   seen in polygon: {passed[d]:3}   crossed line: {c:3}"
              f"   = {c / seconds * 60:.0f} vehicles/min")

    # convert to H.264 so QuickTime can play it
    final = out.replace(".mp4", "_h264.mp4")
    os.system(f'ffmpeg -y -loglevel error -i "{out}" -c:v libx264 -pix_fmt yuv420p "{final}"')
    print(f"🎬 Annotated video: {final}")
    os.system(f'open "{final}"')