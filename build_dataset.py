"""

Build the training table for the congestion model.

Source: camera_observations rows with model_version 'rfdetr-v3' only
  - Nov 13 -> Nov 21 : old 5-photo cycles re-counted by recount.py
  - Nov 22 -> now    : live rows from collect.py (v3 + polygons_v3 + turned check)
Older v1/v2 data is left out on purpose so all counts come from the same model.

Keeps day rows with camera_status 'ok' and night rows with status 'night'
(turned / moved cameras and missing frames are dropped). is_daylight is kept as a column.
Output: data/dataset.csv and data/hourly.csv
Run again any time to refresh with the newest data.

"""

import json # read files
import os # create files
import warnings
from datetime import timedelta # date math

import holidays # US holidays
import numpy as np 
import pandas as pd # manipulate tables

from database import get_connection # function to connect to the database psql


warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
os.makedirs("data", exist_ok=True)
conn = get_connection()

# 5 cols of weather
WEATHER = "temperature, weather_condition, rain_mm, humidity, wind_speed"



# all v4 rows (Nov 13 on, re-counted by recount_v4.py)
live = pd.read_sql(f"""
    SELECT camera_location AS camera, date_trunc('second', timestamp) AS timestamp,
           camera_status, is_daylight, vehicle_count, eastbound_count, westbound_count,
           notes, {WEATHER}
    FROM camera_observations
    WHERE model_version = 'rfdetr-v4'
""", conn)

# video flow (Dec 15 on): one row per camera per cycle, same timestamp as its photo row
flow = pd.read_sql("""
    SELECT camera_location AS camera, date_trunc('second', timestamp) AS timestamp,
           eastbound_flow, westbound_flow, clip_seconds
    FROM camera_flow
    WHERE status = 'ok' AND model_version = 'rfdetr-v4' AND clip_seconds > 0
""", conn)

conn.close()

# there is no ol for cars/trucks/buses in the live table, so we extract them from the notes text
# cars/trucks/buses live in the notes text for live rows: "cars=3, trucks=1, buses=0"
parts = live["notes"].str.extract(r"cars=(\w+), trucks=(\w+), buses=(\w+)")
for col, i in (("cars", 0), ("trucks", 1), ("buses", 2)):
    live[col] = pd.to_numeric(parts[i], errors="coerce")
live = live.drop(columns="notes")


df = live  # only one table now: all v4 rows
df["timestamp"] = pd.to_datetime(df["timestamp"])  # make sure it's a real date-time

# join the video: vehicles per minute that crossed each direction's line
flow["timestamp"] = pd.to_datetime(flow["timestamp"])
flow["flow_east"] = flow["eastbound_flow"] / flow["clip_seconds"] * 60
flow["flow_west"] = flow["westbound_flow"] / flow["clip_seconds"] * 60
df = df.merge(flow[["camera", "timestamp", "flow_east", "flow_west"]],
              on=["camera", "timestamp"], how="left")
print(f"Rows with video flow (Dec 15 on): {df['flow_east'].notna().sum()}")

#  Keep usable rows only
before = len(df) 
df = df[df["camera_status"].isin(["ok", "night"])].copy()
df["is_daylight"] = df["is_daylight"].astype(bool)
df = df.sort_values(["camera", "timestamp"]).reset_index(drop=True)

#  Time features, convert in data model can understand
md_holidays = holidays.US(state="MD", years=[2026, 2027])
df["date"] = df["timestamp"].dt.date
df["hour"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
df["day_of_week"] = df["timestamp"].dt.dayofweek          # 0 = Monday
df["is_weekend"] = df["day_of_week"] >= 5
df["is_holiday"] = df["date"].map(lambda d: d in md_holidays)

# give the count of previous camera observation (if it exists and is within 45 min) and the minutes since that previous observation
# Lag feature: same camera's count in the previous cycle (only if <= 45 min before)
g = df.groupby("camera")
df["prev_count"] = g["vehicle_count"].shift(1)
gap_min = (df["timestamp"] - g["timestamp"].shift(1)).dt.total_seconds() / 60
df.loc[gap_min > 45, "prev_count"] = None
df["minutes_since_prev"] = gap_min

# 6. Weather condition as a simple category
df["weather_condition"] = df["weather_condition"].fillna("Unknown") # create a category for missing weather (no weather data for that camera at that time)

# 6b. CHART features (exist from Nov 3 on; earlier rows stay empty)
#   spot_speed_*  : US 50 sensor at the camera (if there is one within 3 km)
#   seg_speed_*   : travel-time segment the camera sits on
#   speed_*       : spot speed if available, else segment speed
#   jam_*         : speed below JAM_MPH
#   incident_nearby   : crash or disabled vehicle within EVENT_KM (CHART "Incident" / "Disabled Vehicle Event")
#   congestion_nearby : CHART "Congestion Event" within EVENT_KM
#   closure_nearby    : active closure within EVENT_KM whose lane status says a lane is closed
#   ("Action Event" = signals/beacons and "Safety Message Event" are ignored: not traffic events)
JAM_MPH = 30
EVENT_KM = 3 # ratio of events
TOL = pd.Timedelta(minutes=10) # less ten minutos tolerance for the nearest CHART reading to a camera snapshot
links = json.load(open("camera_links.json"))

conn = get_connection() # access database
spot = pd.read_sql("SELECT sensor_id, direction, timestamp, speed FROM chart_speeds", conn)
spot = spot[spot["speed"] <= 90]          # rare junk readings (101, 104 mph) seen in the sensor check
seg = pd.read_sql("SELECT route_id, timestamp, speed FROM chart_travel_times", conn)
events = pd.read_sql("SELECT kind, description, lanes_status, lat, lon, first_seen, last_seen "
                     "FROM chart_events", conn) # see events
etype = events["description"].fillna("").str.split(" @").str[0]
lanes = events["lanes_status"].fillna("").str.lower()
events["group"] = None # new column to classify events into incident/congestion/closure

# classify events into incident/congestion/closure
events.loc[(events["kind"] == "incident") & etype.isin(["Incident", "Disabled Vehicle Event"]), "group"] = "incident"
events.loc[(events["kind"] == "incident") & (etype == "Congestion Event"), "group"] = "congestion"
# closure = a traffic line closed (shoulder-only closures barely affect traffic)
# and temporary: works that last 7+ days are part of the usual pattern, not news
dur = pd.to_datetime(events["last_seen"]) - pd.to_datetime(events["first_seen"])
events.loc[(events["kind"] == "closure")
           & lanes.str.contains("traffic lane") & lanes.str.contains("closed")
           & (dur < pd.Timedelta(days=7)), "group"] = "closure"
events = events[events["group"].notna()]
conn.close()

for t in (spot, seg): # go through the tables and convert timestamp to datetime
    t["timestamp"] = pd.to_datetime(t["timestamp"])

# for each photo, find the nearest CHART reading (if any) within TOL minutes. If none, leave it empty.
def asof(rows, series, name):
    """For each row, the reading closest in time (within TOL) from series[timestamp, speed]."""
    if series.empty:
        return pd.Series(np.nan, index=rows.index)
    left = rows[["timestamp"]].reset_index().sort_values("timestamp") # photos, sorted by timestamp
    right = series[["timestamp", "speed"]].sort_values("timestamp") # CHART readings, sorted by timestamp
    m = pd.merge_asof(left, right, on="timestamp", direction="nearest", tolerance=TOL) 
    return m.set_index("index")["speed"].rename(name)

# measure the distance in km between two lat/lon points (Haversine formula)
def km(lat1, lon1, lat2, lon2): # longitud, lattitude, distance in km
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


# prepare columns before
for col in ("spot_speed_east", "spot_speed_west", "seg_speed_east", "seg_speed_west"):
    df[col] = np.nan
for col in ("incident_nearby", "congestion_nearby", "closure_nearby"):
    df[col] = False

# fill empty cols. once at a time
# spot = accurate speed, segment = no sensor
for cam, rows in df.groupby("camera"): # 
    link = links.get(cam, {}) # see links 
    for d in ("east", "west"): # go trhough both directions
        s = link.get(f"sensor_{d}")
        if s: # if there is something
            ser = spot[(spot["sensor_id"] == s["id"]) & (spot["direction"] == d.upper())] # keep sensors. EAST.
            df.loc[rows.index, f"spot_speed_{d}"] = asof(rows, ser, "x") # give the sensor to the closes cameara
        g = link.get(f"segment_{d}")  #do the same but for the segment speed, not the sensor
        if g:
            # put segment
            df.loc[rows.index, f"seg_speed_{d}"] = asof(rows, seg[seg["route_id"] == g["id"]], "x")
            
            
    # see if inside time/radius. true if not false
    if link and not events.empty:
        # near 3 km
        near = events[km(link["lat"], link["lon"], events["lat"], events["lon"]) <= EVENT_KM]
        for grp in ("incident", "congestion", "closure"):
            col = f"{grp}_nearby"
            ev = near[near["group"] == grp] # group the event
            ts = rows["timestamp"].values
            active = np.zeros(len(rows), dtype=bool) # make false
            # see if photo is within time. True 
            for a, b in zip(pd.to_datetime(ev["first_seen"]), pd.to_datetime(ev["last_seen"])):
                active |= (ts >= np.datetime64(a)) & (ts <= np.datetime64(b + pd.Timedelta(minutes=5)))
            df.loc[rows.index, col] = active # save in table

# what speed to use and if there is a jam. do for west and east
for d in ("east", "west"):
    # put seg where is empty the speed
    df[f"speed_{d}"] = df[f"spot_speed_{d}"].fillna(df[f"seg_speed_{d}"])
    # where the speed came from: spot radar at the camera (reliable) or travel-time segment
    # (capped at the speed limit, only shows big slowdowns)
    # where is the speed. write spot if there is, if not do segment
    df[f"speed_source_{d}"] = np.where(df[f"spot_speed_{d}"].notna(), "spot",
                               np.where(df[f"seg_speed_{d}"].notna(), "segment", None))
    df[f"jam_{d}"] = df[f"speed_{d}"] < JAM_MPH # true if less than 30 km(jam). catch jams

df = df.drop(columns=["camera_status"])
df.to_csv("data/dataset.csv", index=False)


#  Summary

# print everything. is the data good to use?
print(f"Rows read: {before}  ->  usable (day ok + night): {len(df)}  "
      f"(day {int(df['is_daylight'].sum())}, night {int((~df['is_daylight']).sum())})")
print(f"Date range: {df['timestamp'].min():%b %d %H:%M}  to  {df['timestamp'].max():%b %d %H:%M}")
print(f"Days covered: {df['date'].nunique()}\n")
print(df.groupby("camera").agg(rows=("vehicle_count", "size"),
                               avg=("vehicle_count", "mean"),
                               east=("eastbound_count", "mean"),
                               west=("westbound_count", "mean")).round(1).to_string())
print(f"\nMissing weather: {df['temperature'].isna().sum()} rows")
print(f"Missing prev_count (first of a day or gap > 45 min): {df['prev_count'].isna().sum()} rows")
has_speed = df["speed_east"].notna() | df["speed_west"].notna()
print(f"Rows with CHART speed (Nov 3 on): {int(has_speed.sum())}   " # is the chart good to use
      f"jam east: {int(df['jam_east'].sum())}  jam west: {int(df['jam_west'].sum())}   "
      f"incident nearby: {int(df['incident_nearby'].sum())}  congestion event: {int(df['congestion_nearby'].sum())}  "
      f"closure nearby: {int(df['closure_nearby'].sum())}")
print("\n✅ Saved data/dataset.csv")

#  Hourly table: the prediction target 
# One row per camera per hour = average of that hour's snapshots.
# Averaging removes most of the snapshot-to-snapshot randomness.
df["hour_start"] = df["timestamp"].dt.floor("h")
hourly = (df.groupby(["camera", "hour_start"])
            .agg(avg_count=("vehicle_count", "mean"),
                 avg_east=("eastbound_count", "mean"),
                 avg_west=("westbound_count", "mean"),
                 flow_east=("flow_east", "mean"),
                 flow_west=("flow_west", "mean"),
                 video_clips=("flow_east", "count"),
                 snapshots=("vehicle_count", "size"),
                 daylight_share=("is_daylight", "mean"),
                 temperature=("temperature", "mean"),
                 humidity=("humidity", "mean"),
                 wind_speed=("wind_speed", "mean"),
                 rain_mm=("rain_mm", "sum"),
                 speed_east=("speed_east", "mean"),
                 speed_west=("speed_west", "mean"),
                 min_speed_east=("speed_east", "min"),
                 min_speed_west=("speed_west", "min"),
                 speed_source_east=("speed_source_east", lambda s: s.mode().iat[0] if s.notna().any() else None),
                 speed_source_west=("speed_source_west", lambda s: s.mode().iat[0] if s.notna().any() else None),
                 jam_east=("jam_east", "max"),
                 jam_west=("jam_west", "max"),
                 incident_nearby=("incident_nearby", "max"),
                 congestion_nearby=("congestion_nearby", "max"),
                 closure_nearby=("closure_nearby", "max"),
                 weather_condition=("weather_condition", lambda s: s.mode().iat[0]))
            .reset_index())

# night runs every 40 min, so a night hour can have a single snapshot: keep it, and
# keep the "snapshots" column so the model can give those hours less weight
hourly = hourly[hourly["snapshots"] >= 1]
hourly["date"] = hourly["hour_start"].dt.date
hourly["hour"] = hourly["hour_start"].dt.hour
hourly["day_of_week"] = hourly["hour_start"].dt.dayofweek
hourly["is_weekend"] = hourly["day_of_week"] >= 5
hourly["is_holiday"] = hourly["date"].map(lambda d: d in md_holidays)
# holiday_window: the holiday itself plus the day before and the day after (travel days)
hourly["holiday_window"] = hourly["date"].map(
    lambda d: any((d + timedelta(days=k)) in md_holidays for k in (-1, 0, 1)))

# Lags: same camera, previous hour and same hour one week earlier (only if they exist)
key = hourly.set_index(["camera", "hour_start"])["avg_count"]
hourly["prev_hour_avg"] = [key.get((c, t - pd.Timedelta(hours=1)))
                           for c, t in zip(hourly["camera"], hourly["hour_start"])]
hourly["last_week_avg"] = [key.get((c, t - pd.Timedelta(days=7)))
                           for c, t in zip(hourly["camera"], hourly["hour_start"])]

num = hourly.select_dtypes("number").columns
hourly[num] = hourly[num].round(3)
hourly.to_csv("data/hourly.csv", index=False)

print(f"\nHourly rows (camera x hour): {len(hourly)}  "
      f"(day {int((hourly['daylight_share'] >= 0.5).sum())}, night {int((hourly['daylight_share'] < 0.5).sum())})")
print(f"With previous hour: {hourly['prev_hour_avg'].notna().sum()}   "
      f"with same hour last week: {hourly['last_week_avg'].notna().sum()}")
print("✅ Saved data/hourly.csv")
