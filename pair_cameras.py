"""
Pair each of our 7 cameras with:
  - its nearest US 50 speed sensor per direction (spot speed, within MAX_KM)
  - the US 50 travel-time segment it sits on, per direction (always available)
  - its nearest road weather station

1. Downloads the CHART camera list and finds our cameras (by stream id) -> lat/lon
2. Reads the speed sensors and weather stations already saved by chart_feeds.py
3. Picks, for each camera: the closest sensor reading EAST, the closest reading WEST,
   and the closest weather station
Saves camera_links.json and prints the pairs so we can check they make sense.
"""
import json
import math

import pandas as pd
import requests
import warnings
warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")

from cameras import CAMERAS
from database import get_connection

CAMERA_FEED = "https://chartexp1.sha.maryland.gov/CHARTExportClientService/getCameraMapDataJSON.do"
MAX_KM = 3

# travel-time segment each camera sits on (names as in chart_travel_times)
SEGMENTS = {
    "US 50 AT MD 202": ("US 50 East, District of Columbia to I-495", "US 50 West, I-495 to District of Columbia"),
    "US 50 AT I-97": ("US 50 East, I-97 to Bay Bridge", "US 50 West, Bay Bridge to I-97"),
    "US 50 AT SANDY POINT WEST": ("US 50 East, I-97 to Bay Bridge", "US 50 West, Bay Bridge to I-97"),
    "US 50 AT KENT NARROWS BRIDGE": ("US 50 East, Bay Bridge to MD 404", "US 50 West, MD 404 to Bay Bridge"),
    "US 50 AT US 301 SPLIT": ("US 50 East, Bay Bridge to MD 404", "US 50 West, MD 404 to Bay Bridge"),
    "US 50 AT MD 331": ("US 50 East, MD 404 to MD 322 (S. of Easton)", "US 50 West, MD 322 (S. of Easton) to MD 404"),
    "US 50 AT OC DRAWBRIDGE": ("US 50 East, MD 90 to MD 528 Coastal Hwy", "US 50 West, MD 528 Coastal Hwy to US 13"),
}


def km(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# 1. camera locations
data = requests.get(CAMERA_FEED, timeout=30,
                    headers={"User-Agent": "Mozilla/5.0 (thesis traffic research)"}).json()["data"]
locations = {}
for cam in CAMERAS:
    match = next((r for r in data if cam["feed_id"] in json.dumps(r)), None)
    if match is None:
        print(f"⚠️ {cam['name']}: not found in the CHART camera list")
        continue
    locations[cam["name"]] = (float(match["lat"]), float(match["lon"]))

# 2. sensors and stations we have data for
conn = get_connection()
sensors = pd.read_sql("""
    SELECT sensor_id, direction, MAX(description) AS description,
           AVG(lat) AS lat, AVG(lon) AS lon, COUNT(*) AS readings
    FROM chart_speeds GROUP BY sensor_id, direction
""", conn)
# only sensors on US 50 itself (not MD 295, I-95, ramps from other roads)
desc = sensors["description"].str.upper()
sensors = sensors[desc.str.contains(r"US (?:WB |EB )?50") & ~desc.str.startswith(("MD ", "I-"))]
routes = pd.read_sql("SELECT DISTINCT route_id, name FROM chart_travel_times", conn)
stations = pd.read_sql("""
    SELECT station_id, MAX(name) AS name, AVG(lat) AS lat, AVG(lon) AS lon
    FROM chart_road_weather GROUP BY station_id
""", conn)
conn.close()

# 3. nearest per camera
links = {}
for name, (lat, lon) in locations.items():
    entry = {"lat": lat, "lon": lon}
    for d in ("EAST", "WEST"):
        s = sensors[sensors["direction"] == d].copy()
        s["km"] = [km(lat, lon, a, b) for a, b in zip(s["lat"], s["lon"])]
        s = s[s["km"] <= MAX_KM].sort_values("km")
        entry[f"sensor_{d.lower()}"] = (
            {"id": s.iloc[0]["sensor_id"], "description": s.iloc[0]["description"],
             "km": round(float(s.iloc[0]["km"]), 2)} if len(s) else None)
    for d, seg in zip(("east", "west"), SEGMENTS[name]):
        r = routes[routes["name"] == seg]
        entry[f"segment_{d}"] = ({"id": r.iloc[0]["route_id"], "name": seg} if len(r) else None)
    w = stations.copy()
    w["km"] = [km(lat, lon, a, b) for a, b in zip(w["lat"], w["lon"])]
    w = w[w["km"] <= 5].sort_values("km")        # weather can be a bit farther
    entry["weather_station"] = ({"id": w.iloc[0]["station_id"], "name": w.iloc[0]["name"],
                                 "km": round(float(w.iloc[0]["km"]), 2)} if len(w) else None)
    links[name] = entry

json.dump(links, open("camera_links.json", "w"), indent=2)

for name, e in links.items():
    print(f"\n{name}  ({e['lat']:.4f}, {e['lon']:.4f})")
    for key in ("sensor_east", "sensor_west"):
        s = e[key]
        print(f"   {key:12s}: " + (f"{s['description']}  ({s['km']} km)" if s else f"none within {MAX_KM} km"))
    for key in ("segment_east", "segment_west"):
        g = e[key]
        print(f"   {key:12s}: " + (g["name"] if g else "NOT FOUND in chart_travel_times"))
    w = e["weather_station"]
    print(f"   weather     : " + (f"{w['name']}  ({w['km']} km)" if w else "none within 5 km"))

print("\n✅ Saved camera_links.json")