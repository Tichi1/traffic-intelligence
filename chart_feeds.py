"""
Collect Maryland CHART live feeds for the Route 50 corridor every 5 minutes.

Feeds are LIVE ONLY (no history), so whatever is not saved now is lost.

For each feed:
  1. keep only the Route 50 area (lat/lon box, or "US 50" routes for travel times)
  2. save the raw records, gzipped:   feeds_raw/<feed>/<YYYY-MM-DD>/<HHMMSS>.json.gz
  3. write the useful fields to PostgreSQL:
       chart_events        incidents + closures (first_seen / last_seen -> duration)
       chart_speeds        speed per sensor per direction
       chart_travel_times  US 50 route speed + travel time
       chart_road_weather  pavement temp, precipitation, wind, visibility

Run it in its own Terminal tab, next to collect.py:   python3 chart_feeds.py
"""
import gzip
import json
import os
import time
from datetime import datetime

import requests

from database import get_connection

# Paste the "Open Json" address of each feed (from chart.maryland.gov/DataFeeds/GetDataFeeds).
# Feeds left as "" are skipped.
FEEDS = {
    "incidents":      "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getEventMapDataJSON.do",
    "closures":       "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getActiveClosureMapDataJSON.do",
    "speeds":         "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getTSSMapDataJSON.do",
    "travel_times":   "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getTravelRouteDataJSON.do",
    "road_weather":   "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getRWISMapDataJSON.do",
}

EVERY_MIN = 5
# Route 50 corridor box: DC line (MD 202) to Ocean City, Annapolis/Kent Island up to US 301 split
LAT_MIN, LAT_MAX = 38.25, 39.15
LON_MIN, LON_MAX = -76.95, -75.0


def in_corridor(r):
    try:
        return LAT_MIN <= float(r["lat"]) <= LAT_MAX and LON_MIN <= float(r["lon"]) <= LON_MAX
    except (KeyError, TypeError, ValueError):
        return False


def keep(feed, records):
    if feed == "travel_times":
        return [r for r in records if "US 50" in r.get("name", "")]
    return [r for r in records if in_corridor(r)]


def ts(ms):
    """CHART epoch milliseconds -> local time (same convention as camera_observations)."""
    return datetime.fromtimestamp(ms / 1000) if ms and ms > 0 else None


def setup(cur):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chart_events (
            id TEXT, kind TEXT, incident_type TEXT, description TEXT, direction TEXT,
            county TEXT, lat REAL, lon REAL, start_time TIMESTAMP,
            first_seen TIMESTAMP, last_seen TIMESTAMP,
            lanes_status TEXT, lanes_closed INT, vehicles TEXT, closed BOOLEAN,
            PRIMARY KEY (id, kind))""")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chart_speeds (
            sensor_id TEXT, direction TEXT, timestamp TIMESTAMP,
            description TEXT, lat REAL, lon REAL, speed REAL,
            PRIMARY KEY (sensor_id, direction, timestamp))""")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chart_travel_times (
            route_id TEXT, timestamp TIMESTAMP, name TEXT,
            speed REAL, travel_time_secs INT, length_mi REAL, trend TEXT,
            PRIMARY KEY (route_id, timestamp))""")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chart_road_weather (
            station_id TEXT, timestamp TIMESTAMP, name TEXT, lat REAL, lon REAL,
            air_temp TEXT, pavement_temp TEXT, precipitation TEXT,
            wind TEXT, gust TEXT, visibility TEXT, humidity TEXT,
            PRIMARY KEY (station_id, timestamp))""")


def save_events(cur, kind, recs, now):
    for r in recs:
        lanes_closed = r.get("lanesClosed")
        try:
            lanes_closed = int(lanes_closed)
        except (TypeError, ValueError):
            lanes_closed = None
        cur.execute("""
            INSERT INTO chart_events VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (id, kind) DO UPDATE SET
                last_seen = EXCLUDED.last_seen, lanes_status = EXCLUDED.lanes_status,
                lanes_closed = EXCLUDED.lanes_closed, closed = EXCLUDED.closed,
                description = EXCLUDED.description""",
            (r["id"], kind, r.get("incidentType"), r.get("description"), r.get("direction"),
             r.get("county"), r.get("lat"), r.get("lon"), ts(r.get("startDateTime")),
             now, now, r.get("lanesStatus"), lanes_closed, r.get("vehicles"), r.get("closed")))


def save_speeds(cur, recs):
    n = 0
    for r in recs:
        t = ts(r.get("lastUpdateTime"))
        if r.get("opStatus") != "OK" or t is None:
            continue
        for z in r.get("zones", []):
            s = z.get("speed")
            if s is None or s < 0 or s > 120:        # 65535, 32794, -1 = no valid reading
                continue
            cur.execute("""INSERT INTO chart_speeds VALUES (%s,%s,%s,%s,%s,%s,%s)
                           ON CONFLICT DO NOTHING""",
                        (r["id"], z.get("direction"), t, r.get("description"),
                         r.get("lat"), r.get("lon"), s))
            n += 1
    return n


def save_travel_times(cur, recs):
    for r in recs:
        cur.execute("""INSERT INTO chart_travel_times VALUES (%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT DO NOTHING""",
                    (r["id"], ts(r.get("updateTime")), r.get("name"), r.get("speed"),
                     r.get("travelTimeSecs"), r.get("length"), r.get("trend")))


def save_weather(cur, recs):
    for r in recs:
        t = ts(r.get("lastUpdate"))
        if t is None:
            continue
        cur.execute("""INSERT INTO chart_road_weather VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT DO NOTHING""",
                    (r["id"], t, r.get("name"), r.get("lat"), r.get("lon"),
                     r.get("airTemp"), r.get("pavementTemp"), r.get("precipitationType"),
                     r.get("windDescription"), r.get("gustSpeed"), r.get("visibility"),
                     r.get("relativeHumidity")))


def cycle():
    now = datetime.now().replace(microsecond=0)
    conn = get_connection()
    cur = conn.cursor()
    setup(cur)
    summary = []
    for feed, url in FEEDS.items():
        if not url:
            continue
        try:
            resp = requests.get(url, timeout=20,
                                headers={"User-Agent": "Mozilla/5.0 (thesis traffic research)"})
            data = resp.json().get("data") or []
        except ValueError:
            summary.append(f"{feed} ❌ HTTP {resp.status_code}: {resp.text[:60]!r}")
            continue
        except Exception as e:
            summary.append(f"{feed} ❌ {type(e).__name__}")
            continue

        recs = keep(feed, data)
        folder = f"feeds_raw/{feed}/{now:%Y-%m-%d}"
        os.makedirs(folder, exist_ok=True)
        with gzip.open(f"{folder}/{now:%H%M%S}.json.gz", "wt") as f:
            json.dump(recs, f)

        if feed in ("incidents", "closures"):
            save_events(cur, feed[:-1] if feed == "incidents" else "closure", recs, now)
            on50 = sum("US 50" in (r.get("description") or "") for r in recs)
            summary.append(f"{feed} {len(recs)} ({on50} on US 50)")
        elif feed == "speeds":
            summary.append(f"speeds {save_speeds(cur, recs)} readings")
        elif feed == "travel_times":
            save_travel_times(cur, recs)
            summary.append(f"travel_times {len(recs)} routes")
        elif feed == "road_weather":
            save_weather(cur, recs)
            summary.append(f"road_weather {len(recs)} stations")

    conn.commit()
    cur.close()
    conn.close()
    print(f"🛰  {now:%b %d %H:%M}  " + " | ".join(summary))


if __name__ == "__main__":
    missing = [f for f, u in FEEDS.items() if not u]
    if missing:
        print(f"⚠️  No URL yet for: {', '.join(missing)} (skipped)")
    print(f"Collecting CHART feeds every {EVERY_MIN} min. Ctrl+C to stop.")
    while True:
        try:
            cycle()
        except Exception as e:
            print(f"⚠️ Cycle failed: {e}")
        time.sleep(EVERY_MIN * 60)