"""
Forecast test: can we predict next week's traffic better than simple rules?

Reads data/hourly.csv (made by build_dataset.py) and, for each target:
  avg_count, avg_east, avg_west     (vehicles in view, hourly average)
  speed_east, speed_west            (mph, only hours where the speed comes from a
                                     spot sensor at the camera, the reliable source)
  flow_east, flow_west              (vehicles/min crossing each direction, from 15 s video
                                     clips; Dec 15 on)
trains on older days and tests on the most recent days, which the model never sees.

Compares:
  - Baseline: usual value for this camera at this hour
  - Baseline: same, split weekday / weekend
  - Same hour last week
  - Same as the previous hour
  - Gradient boosting (camera, hour, day, weekend, holiday, daylight, weather)
  - Gradient boosting + previous hour + same hour last week

Prints error (MAE) overall, day and night, and per camera for the best method.
Saves everything to results/forecast_<date>.csv.

  python3 forecast.py
"""
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

# Test window per target. Speeds only exist from Nov 3, so their test is shorter
# until more weeks are collected.
TARGETS = {
    "avg_count":  {"test_days": 7, "unit": "vehicles"},
    "avg_east":   {"test_days": 7, "unit": "vehicles"},
    "avg_west":   {"test_days": 7, "unit": "vehicles"},
    "speed_east": {"test_days": 3, "unit": "mph", "source": "speed_source_east"},
    "speed_west": {"test_days": 3, "unit": "mph", "source": "speed_source_west"},
    "flow_east":  {"test_days": 3, "unit": "vehicles/min"},   # video, Dec 15 on
    "flow_west":  {"test_days": 3, "unit": "vehicles/min"},
}
CALENDAR = ["cam", "hour", "day_of_week", "is_weekend", "is_holiday", "holiday_window",
            "daylight_share", "temperature", "humidity", "wind_speed", "rain_mm"]

h = pd.read_csv("data/hourly.csv", parse_dates=["hour_start"])
h["cam"] = h["camera"].astype("category").cat.codes
h["night"] = h["daylight_share"] < 0.5
for c in ("is_weekend", "is_holiday", "holiday_window"):
    h[c] = h[c].astype(str).str.lower().eq("true").astype(int)
print(f"hourly.csv: {len(h)} camera-hours, {h['hour_start'].min():%b %d} to {h['hour_start'].max():%b %d}\n")


def add_lags(df, col):
    """Previous hour and same hour last week, for the same camera."""
    key = df.set_index(["camera", "hour_start"])[col]
    df[f"{col}_prev_hour"] = [key.get((c, t - pd.Timedelta(hours=1)))
                              for c, t in zip(df["camera"], df["hour_start"])]
    df[f"{col}_last_week"] = [key.get((c, t - pd.Timedelta(days=7)))
                              for c, t in zip(df["camera"], df["hour_start"])]
    return df


def mae(y, p, mask=None):
    ok = p.notna() & y.notna()
    if mask is not None:
        ok &= mask
    return mean_absolute_error(y[ok], p[ok]) if ok.sum() else np.nan


all_rows, best_rows = [], []
for target, cfg in TARGETS.items():
    d = h.copy()
    if "source" in cfg:                       # speeds: keep only the reliable spot sensors
        if cfg["source"] not in d.columns:
            print(f"{target}: hourly.csv has no '{cfg['source']}' column. "
                  f"Update build_dataset.py to the latest version and run it again.\n")
            continue
        d = d[d[cfg["source"]] == "spot"]
    d = d[d[target].notna()].copy()
    if d.empty:
        print(f"{target}: no data yet\n")
        continue
    d = add_lags(d, target)

    split = d["hour_start"].max().normalize() - pd.Timedelta(days=cfg["test_days"] - 1)
    tr, te = d[d["hour_start"] < split], d[d["hour_start"] >= split]
    if len(tr) < 50 or len(te) < 20:
        print(f"{target}: not enough data yet (train {len(tr)}, test {len(te)})\n")
        continue
    y = te[target]

    preds = {}
    m1 = tr.groupby(["camera", "hour"])[target].mean()
    p1 = pd.Series(te.set_index(["camera", "hour"]).index.map(m1), index=te.index, dtype=float)
    preds["Usual value for camera + hour"] = p1
    m2 = tr.groupby(["camera", "hour", "is_weekend"])[target].mean()
    p2 = pd.Series(te.set_index(["camera", "hour", "is_weekend"]).index.map(m2), index=te.index, dtype=float)
    preds["Same, split weekday / weekend"] = p2.fillna(p1)
    preds["Same hour last week"] = te[f"{target}_last_week"].astype(float)
    preds["Same as previous hour"] = te[f"{target}_prev_hour"].astype(float)

    for name, feats in (("Gradient boosting", CALENDAR),
                        ("Gradient boosting + prev hour + last week",
                         CALENDAR + [f"{target}_prev_hour", f"{target}_last_week"])):
        feats = [f for f in feats if tr[f].notna().any()]   # e.g. no "last week" speed yet
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4,
                                              categorical_features=[0], random_state=0)
        weight = tr["snapshots"].clip(upper=4) if "snapshots" in tr else None
        model.fit(tr[feats].astype(float), tr[target], sample_weight=weight)
        preds[name] = pd.Series(model.predict(te[feats].astype(float)), index=te.index)

    rows = []
    for name, p in preds.items():
        rows.append({"target": target, "method": name, "test_rows": int(p.notna().sum()),
                     "MAE": mae(y, p), "MAE_day": mae(y, p, ~te["night"]),
                     "MAE_night": mae(y, p, te["night"])})
    table = pd.DataFrame(rows)
    all_rows += rows

    print(f"=== {target}  ({cfg['unit']})   train {tr['hour_start'].min():%b %d}-{split - pd.Timedelta(days=1):%b %d}"
          f" ({len(tr)} rows), test {split:%b %d}-{te['hour_start'].max():%b %d} ({len(te)} rows),"
          f" test average {y.mean():.1f}")
    print(table.drop(columns="target").round(2).to_string(index=False))

    best = table.loc[table["MAE"].idxmin(), "method"]
    base = table.loc[table["method"] == "Same, split weekday / weekend", "MAE"].iat[0]
    gain = (base - table["MAE"].min()) / base * 100
    print(f"Best: {best}  ({gain:+.0f}% vs the weekday/weekend baseline)")
    per_cam = (te.assign(err=(preds[best] - y).abs(), base_err=(p2.fillna(p1) - y).abs())
                 .groupby("camera")[["err", "base_err"]].mean().round(2)
                 .rename(columns={"err": "best_MAE", "base_err": "baseline_MAE"}))
    print(per_cam.to_string())
    print()
    for cam, r in per_cam.iterrows():
        best_rows.append({"target": target, "camera": cam, **r.to_dict()})

out = f"results/forecast_{datetime.now():%Y%m%d}.csv"
pd.DataFrame(all_rows).round(3).to_csv(out, index=False)
pd.DataFrame(best_rows).to_csv(out.replace(".csv", "_per_camera.csv"), index=False)
print(f"✅ Saved {out} (and _per_camera.csv)")
