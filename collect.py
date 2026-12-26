import json
import os
import time
from datetime import datetime
import glob

import cv2
import numpy as np
import requests
import supervision as sv
from dotenv import load_dotenv
from inference import get_model

from cameras import CAMERAS
from config import WEATHER_API_KEY, WEATHER_ZONES
from database import get_connection
from direction_check import is_camera_turned
from sun_utils import is_daylight
import flow


load_dotenv()

# settings
DAY_MINUTES = 15
NIGHT_MINUTES = 40
MODEL_ID = "route5-crops/4"               # v4: v3 + 161 crops low-res/December
MODEL_VERSION = "rfdetr-v4"
CONFIDENCE = 0.4
VIEW_THRESHOLD = 0.2               # below this in daylight = camera moved
VIDEO = True              # False = photos only (quick off switch if video causes problems)
CLIP_SECONDS = 15
KEEP_CLIP_HOURS = (7, 8, 12, 16, 17, 19, 20, 22)   # dawn, rush, noon, late day, dusk, night x3
N_FRAMES = 5                             # photos per camera per cycle
GAP_SECONDS = 2                          # time between those photos
TIMEOUT_MS = 15000

SKIP_TURNED_CHECK = {"US 50 AT SANDY POINT WEST", "US 50 AT SANDY POINT EAST"}

print("Loading model...")
model = get_model(MODEL_ID, api_key=os.environ["ROBOFLOW_API_KEY"])
print("✅ Model loaded!\n")

ZONES = json.load(open("zones.json"))
NIGHT_MASKS = json.load(open("night_masks.json")) if os.path.exists("night_masks.json") else {}
os.makedirs("frames_raw", exist_ok=True)

POLYGONS = {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                    triggering_anchors=[sv.Position.BOTTOM_CENTER])
                  for d, p in dirs.items()}
            for cam, dirs in json.load(open("polygons_v3.json")).items()}

# low-res (352x240) zones + polygons for the cameras CHART downgraded in Dec 2026
ZONES_LOW = json.load(open("zones_lowres.json"))
POLYGONS_LOW = {cam: {d: sv.PolygonZone(polygon=np.array(p, np.int32),
                                        triggering_anchors=[sv.Position.BOTTOM_CENTER])
                      for d, p in dirs.items()}
                for cam, dirs in json.load(open("polygons_lowres.json")).items()}

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")


def small_gray(img):
    g = cv2.cvtColor(cv2.resize(img, (160, 120)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


REFERENCES = {cam["name"]: small_gray(cv2.imread(f"references/{safe(cam['name'])}.jpg"))
              for cam in CAMERAS}


# weather data
def get_weather(zone):
    c = WEATHER_ZONES[zone]
    url = (f"https://api.openweathermap.org/data/2.5/weather?lat={c['lat']}"
           f"&lon={c['lon']}&appid={WEATHER_API_KEY}&units=imperial")
    try:
        d = requests.get(url, timeout=5).json()
        return {"temperature": d["main"]["temp"], "weather_condition": d["weather"][0]["main"],
                "rain_mm": d.get("rain", {}).get("1h", 0.0), "humidity": d["main"]["humidity"],
                "wind_speed": d["wind"]["speed"]}
    except Exception:
        return {"temperature": None, "weather_condition": None, "rain_mm": None,
                "humidity": None, "wind_speed": None}


# capture: N sharp photos, GAP_SECONDS apart, from one stream connection
def sharpness(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def capture_frames(stream_url, n=N_FRAMES, gap_s=GAP_SECONDS, warmup=30, fps=30):
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS,
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS])
    frames, i = [], 0
    window, best, best_s = [], None, -1
    gap = int(gap_s * fps)
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i <= warmup:
            continue
        # within each gap, keep the sharpest of the first 5 frames (avoids decode ghosting)
        pos = (i - warmup - 1) % gap
        if pos < 5:
            s = sharpness(frame)
            if s > best_s:
                best, best_s = frame, s
        if pos == 4:
            frames.append(best)
            best, best_s = None, -1
    cap.release()
    return frames


# health check
def view_score(frame, camera_name):
    s = small_gray(frame)
    return float(np.corrcoef(s.ravel(), REFERENCES[camera_name].ravel())[0, 1])


def apply_night_mask(crop, camera_name):
    m = NIGHT_MASKS.get(camera_name)
    if isinstance(m, dict):                    # black out the glare zone
        cv2.fillPoly(crop, [np.array(m["hide"], np.int32)], (0, 0, 0))
    elif m:                                    # older format: keep only this area
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [np.array(m, np.int32)], 255)
        crop = cv2.bitwise_and(crop, crop, mask=keep)
    return crop


def count_vehicles(frame, camera_name, night=False):
    low = frame.shape[:2] == (240, 352) and camera_name in ZONES_LOW   # downgraded camera?
    x, y, w, h = (ZONES_LOW if low else ZONES)[camera_name]
    crop = frame[y:y + h, x:x + w].copy()
    if night:
        crop = apply_night_mask(crop, camera_name)
    det = sv.Detections.from_inference(model.infer(crop, confidence=CONFIDENCE)[0])
    det = det.with_nms(threshold=0.5, class_agnostic=True)   # one box per vehicle

    # a vehicle counts if its bottom-center (wheels) is inside a direction polygon
    directions = {"eastbound": None, "westbound": None}
    in_any = np.zeros(len(det), dtype=bool)
    for d, zone in (POLYGONS_LOW if low else POLYGONS).get(camera_name, {}).items():
        inside = zone.trigger(det)
        directions[d] = int(inside.sum())
        in_any |= inside
    det = det[in_any]

    counts = {"car": 0, "truck": 0, "bus": 0}
    for n in det.data.get("class_name", []):
        counts[n if n in counts else "car"] += 1
    return sum(counts.values()), counts, directions


def median_count(frames, camera_name, night):
    """Count every photo, keep the median per direction, and the photo closest to it."""
    results = [count_vehicles(f, camera_name, night) for f in frames]

    def med(vals):
        vals = [v for v in vals if v is not None]
        return int(round(float(np.median(vals)))) if vals else None

    E = med([r[2]["eastbound"] for r in results])
    W = med([r[2]["westbound"] for r in results])
    target = (E or 0) + (W or 0)
    k = min(range(len(results)), key=lambda j: abs(results[j][0] - target))
    _, counts, _ = results[k]
    detail = {"kept": k + 1,
              "E": [r[2]["eastbound"] for r in results],
              "W": [r[2]["westbound"] for r in results]}
    return target, counts, {"eastbound": E, "westbound": W}, frames[k], [r[0] for r in results], detail


INSERT = """
    INSERT INTO camera_observations
    (camera_id, camera_location, segment, vehicle_count, timestamp,
     day_of_week, hour, is_weekend, is_holiday, notes,
     temperature, weather_condition, rain_mm, humidity, wind_speed,
     is_daylight, model_version, camera_status, view_score,
     eastbound_count, westbound_count)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


INSERT_FLOW = """
    INSERT INTO camera_flow (camera_location, timestamp, eastbound_flow, westbound_flow,
        eastbound_line, westbound_line, clip_seconds, resolution, is_night,
        model_version, status, notes)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def count_video(camera, now, night, cur, conn):
    """Record a short clip, count vehicles crossing each direction, save one camera_flow row.
    Any failure is saved with status 'no_stream' or 'error', so the photo cycle keeps going."""
    name = camera["name"]
    os.makedirs("clips", exist_ok=True)
    path = f"clips/{safe(name)}_{now:%Y%m%d_%H%M%S}.mp4"
    row = dict(e=None, w=None, el=None, wl=None, secs=None, res=None, status="ok", notes=None)
    try:
        n, size = flow.record(camera["stream_url"], path, CLIP_SECONDS)
        if not n:
            row["status"] = "no_stream"
        else:
            low = size == (240, 352) and name in ZONES_LOW
            box = (ZONES_LOW if low else ZONES)[name]
            polygons = (POLYGONS_LOW if low else POLYGONS)[name]
            mask = (lambda c: apply_night_mask(c, name)) if night else None
            by_line, by_track, secs = flow.count_flow(path, model, box, polygons, mask)
            row.update(e=by_track.get("eastbound"), w=by_track.get("westbound"),
                       el=by_line.get("eastbound"), wl=by_line.get("westbound"),
                       secs=secs, res=f"{size[1]}x{size[0]}")
    except Exception as ex:
        row.update(status="error", notes=str(ex)[:200])
    finally:
        # keep the first clip of each KEEP_CLIP_HOURS hour per camera; delete the rest
        same_hour = [p for p in glob.glob(f"clips/{safe(name)}_{now:%Y%m%d_%H}*") if p != path]
        keep = now.hour in KEEP_CLIP_HOURS and not same_hour
        if os.path.exists(path) and not keep:
            os.remove(path)
    cur.execute(INSERT_FLOW, (name, now, row["e"], row["w"], row["el"], row["wl"], row["secs"],
                              row["res"], night, MODEL_VERSION, row["status"], row["notes"]))
    conn.commit()
    return row



# one collection cycle for all cameras
def collect_all_cameras():
    print(f"\n📷 Collecting at {datetime.now():%Y-%m-%d %H:%M:%S}")
    conn = get_connection()
    cur = conn.cursor()

    weather_cache = {z: get_weather(z) for z in WEATHER_ZONES}
    for z, w in weather_cache.items():
        print(f"  🌤 {z}: {w['weather_condition']} {w['temperature']}°F")

    for camera in CAMERAS:
        print(f"  → {camera['name']}...", end=" ", flush=True)
        frames = capture_frames(camera["stream_url"])
        now = datetime.now()
        day = is_daylight(now)
        weather = weather_cache[camera["location"]]
        base = (camera["feed_id"], camera["name"], camera["location"])
        when = (now, now.strftime("%A"), now.hour, now.weekday() >= 5, False)
        wx = (weather["temperature"], weather["weather_condition"], weather["rain_mm"],
              weather["humidity"], weather["wind_speed"])

        if not frames:
            # record the gap, so "camera down" is visible in the data
            cur.execute(INSERT, base + (None,) + when + ("no frame",) + wx +
                        (day, MODEL_VERSION, "no_frame", None, None, None))
            conn.commit()
            print("❌ no frame")
            continue

                # best of the 5 photos: rain or glare can spoil one photo, not usually all five
        score = max(view_score(f, camera["name"]) for f in frames)

        # Turned-camera check (OCR + scene similarity)
        if camera["name"] in SKIP_TURNED_CHECK:
            turned, turn_reason = False, "skip-check"
        else:
            turned, turn_reason = is_camera_turned(frames[0], camera["name"], not day)
            if turned:                     # second chance: try the other photos before giving up
                for f in frames[1:]:
                    t, r = is_camera_turned(f, camera["name"], not day)
                    if not t:
                        turned, turn_reason = False, f"{r} (later photo)"
                        break

        if turned:
            status, total, dirs, keep = "turned", None, {"eastbound": None, "westbound": None}, frames[0]
            counts, all_totals = {"car": None, "truck": None, "bus": None}, []
            detail = {"kept": 1, "E": [], "W": []}
        elif day and score < VIEW_THRESHOLD:
            status, total, dirs, keep = "moved", None, {"eastbound": None, "westbound": None}, frames[0]
            counts, all_totals = {"car": None, "truck": None, "bus": None}, []
            detail = {"kept": 1, "E": [], "W": []}
        else:
            status = "ok" if day else "night"
            total, counts, dirs, keep, all_totals, detail = median_count(frames, camera["name"], not day)

        stem = f"{safe(camera['name'])}_{now:%Y%m%d_%H%M%S}"
        cv2.imwrite(f"frames_raw/{stem}.jpg", keep)
        # all photos of the cycle, so a future model can redo the median of 5 on old data
        day_dir = f"frames_all/{now:%Y-%m-%d}"
        os.makedirs(day_dir, exist_ok=True)
        for j, f in enumerate(frames, 1):
            cv2.imwrite(f"{day_dir}/{stem}_f{j}.jpg", f)

        notes = (f"cars={counts['car']}, trucks={counts['truck']}, buses={counts['bus']}, "
                 f"frames={len(frames)}, per_frame={all_totals}, kept=f{detail['kept']}, "
                 f"per_frame_E={detail['E']}, per_frame_W={detail['W']}, "
                f"turn_check={turn_reason}, res={frames[0].shape[1]}x{frames[0].shape[0]}")
        cur.execute(INSERT, base + (total,) + when + (notes,) + wx +
                    (day, MODEL_VERSION, status, score, dirs["eastbound"], dirs["westbound"]))
        conn.commit()                     # save each camera right away

        spread = f" [{min(all_totals)}-{max(all_totals)}]" if all_totals else ""
        if status == "turned":
            print(f"⚠️ TURNED ({turn_reason}), not counted")
        elif status == "ok":
            print(f"✅ {total} vehicles (E {dirs['eastbound']} / W {dirs['westbound']}){spread} view {score:.2f}")
        elif status == "night":
            print(f"🌙 {total} vehicles (E {dirs['eastbound']} / W {dirs['westbound']}){spread} view {score:.2f}")
        else:
            print(f"⚠️ camera moved / no video (view {score:.2f}), not counted")
            
        # video: only when the photos say the camera view is good
        if VIDEO and status in ("ok", "night"):
            v = count_video(camera, now, not day, cur, conn)
            if v["status"] == "ok":
                print(f"      🎥 flow E {v['e']} / W {v['w']}  ({v['secs']:.0f} s)")
            else:
                print(f"      🎥 video {v['status']} {v['notes'] or ''}")

    conn.commit()
    cur.close()
    conn.close()


# scheduler
if __name__ == "__main__":
    print(f"⏰ Every {DAY_MINUTES} min from 5am to 10pm, {NIGHT_MINUTES} min from 10pm to 5am. "
          f"{N_FRAMES} photos per camera (all saved in frames_all/), median count. Ctrl+C to stop.")
    last_run = None
    while True:
        now = datetime.now()
        interval = DAY_MINUTES if 5 <= now.hour < 22 else NIGHT_MINUTES
        if last_run is None or (now - last_run).total_seconds() >= interval * 60:
            last_run = now
            try:
                collect_all_cameras()
            except Exception as e:
                print(f"⚠️ Cycle failed: {e}")
        time.sleep(30)
        
        