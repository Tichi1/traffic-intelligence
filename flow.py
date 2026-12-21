"""
flow.py : count vehicles that PASS a camera, from a short video clip

record()      saves n seconds of the live stream to a file
count_flow()  tracks vehicles (ByteTrack) and counts them two ways:
                line       = IDs seen crossing the middle line (LineZone)
                trajectory = IDs whose wheels were seen on BOTH sides of that line
                             (catches cars the model lost for a few frames at the line)

No globals: collect.py passes the model, crop zone and polygons in.
Test live:      TZ=America/New_York python flow.py "US 50 AT MD 202"
Test a clip:    python flow.py "US 50 AT MD 202" clips/<file>.mp4
"""
import os
from datetime import datetime

import cv2
import numpy as np
import supervision as sv

CONFIDENCE = 0.2      # lower than photos (0.4): the tracker needs the car in many frames
TARGET_FPS = 10       # frames analyzed per second of video
MIN_MOVE = 5          # pixels: a track must move at least this much to count (stopped cars in jams)


def record(stream_url, path, seconds):
    """Save `seconds` of the stream to `path`. Counts frames, not clock time
    (the stream sends a buffered burst when it connects).
    Returns (frames saved, (height, width))."""
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, n, size = None, 0, None
    while n < seconds * fps:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            size = frame.shape[:2]
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[1], size[0]))
        writer.write(frame)
        n += 1
    cap.release()
    if writer:
        writer.release()
    return n, size


def make_lines(polygons):
    # one horizontal line in the middle of each polygon, for counting vehicles that cross it
    lines = {}
    for d, zone in polygons.items():
        p = zone.polygon
        ymid = int(p[:, 1].mean())
        lines[d] = sv.LineZone(start=sv.Point(int(p[:, 0].min()), ymid),
                               end=sv.Point(int(p[:, 0].max()), ymid),
                               triggering_anchors=[sv.Position.BOTTOM_CENTER])
    return lines


def count_flow(path, model, zone_box, polygons, mask=None):
    """Count vehicles crossing each direction's line in the clip.
    Returns (by_line, by_trajectory, seconds of video); each is {direction: count}."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    every = max(1, round(fps / TARGET_FPS))         # 30 fps -> every 3rd frame, 15 fps -> every 2nd
    tracker = sv.ByteTrack(frame_rate=round(fps / every), lost_track_buffer=60)   # wait ~2 s before giving a lost car a new ID
    lines = make_lines(polygons)
    crossers = {d: set() for d in polygons}         # IDs that crossed each line (each counts once)
    spans = {d: {} for d in polygons}               # direction -> {track id: (lowest y, highest y) of its wheels}
    line_y = {d: int(z.polygon[:, 1].mean()) for d, z in polygons.items()}
    x, y, w, h = zone_box
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % every:
            continue
        crop = frame[y:y + h, x:x + w].copy()
        if mask:
            crop = mask(crop)

        det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
        in_zone = np.zeros(len(det), dtype=bool)
        for zone in polygons.values():
            in_zone |= zone.trigger(det)
        det = tracker.update_with_detections(det[in_zone])    # only road vehicles get an ID

        for d, zone in polygons.items():
            d_det = det[zone.trigger(det)]
            crossed_in, crossed_out = lines[d].trigger(d_det)
            crossers[d].update(d_det.tracker_id[crossed_in | crossed_out].tolist())
            wheels_y = d_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)[:, 1]
            for tid, yb in zip(d_det.tracker_id, wheels_y):
                lo, hi = spans[d].get(tid, (yb, yb))
                spans[d][tid] = (min(lo, yb), max(hi, yb))

    cap.release()
    # two counts to compare against hand counts
    by_line = {d: len(ids) for d, ids in crossers.items()}
    by_track = {d: sum(1 for lo, hi in spans[d].values()
                       if lo < line_y[d] < hi and hi - lo >= MIN_MOVE)
                for d in polygons}
    return by_line, by_track, i / fps


# test one camera by hand (collect.py never runs this part)
if __name__ == "__main__":
    import sys
    from cameras import CAMERAS
    from collect import model, ZONES, ZONES_LOW, POLYGONS, POLYGONS_LOW, apply_night_mask, safe
    from sun_utils import is_daylight

    cam = sys.argv[1]
    camera = next(c for c in CAMERAS if c["name"] == cam)
    os.makedirs("clips", exist_ok=True)
    path = f"clips/{safe(cam)}_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    # NEW: use a clip you already have, or record a new one
    if len(sys.argv) > 2:
        path = sys.argv[2]
        cap = cv2.VideoCapture(path)
        ok, f = cap.read()
        cap.release()
        if not ok:
            sys.exit(f"❌ Can't read {path}")
        size = f.shape[:2]
        night = False                         # old test clips were recorded in daylight
    else:
        n, size = record(camera["stream_url"], path, 15)
        if not n:
            sys.exit("❌ No frames from the stream, try again in a minute")
        night = not is_daylight(datetime.now())

    low = size == (240, 352) and cam in ZONES_LOW
    box = (ZONES_LOW if low else ZONES)[cam]
    polygons = (POLYGONS_LOW if low else POLYGONS)[cam]
    mask = (lambda c: apply_night_mask(c, cam)) if night else None

    # print both methods side by side
    by_line, by_track, seconds = count_flow(path, model, box, polygons, mask)
    print(f"\n{cam}  ({seconds:.1f} s, {'low-res' if low else 'normal'}, {'night' if night else 'day'})")
    for d in polygons:
        print(f"  {d:9}  line: {by_line[d]:3}   trajectory: {by_track[d]:3}")