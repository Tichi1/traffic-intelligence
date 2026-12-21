# US 50 Traffic Intelligence

Tiziano Chialva · Senior Capstone, CS + Data Science, Washington College · Advisor: Dr. Poulsen

**Work in progress.** This is my senior thesis and I'm still building it. Numbers below are from December 2026.

The idea: count traffic in both directions at 7 spots on US 50 in Maryland, from DC to Ocean City, using the highway cameras the state already has. No sensors of my own. Then use that history to predict traffic.

| Direction zones on all 7 cameras | Detections at 4 times of day |
|---|---|
| ![Direction polygons](assets/polygons_preview.jpg) | ![Detections over a day](assets/zones_preview.jpg) |

Camera images from the [Maryland Department of Transportation](https://chart.maryland.gov) CHART system.

## How it works

Every 15 minutes during the day (every 40 at night), `collect.py` goes through the 7 cameras and:

1. Takes 5 photos from the live stream.
2. Runs my vehicle detector on them and counts cars, trucks and buses going east and west, using a polygon for each direction.
3. At night, masks the side of the road where oncoming headlights wash out the image, so glare doesn't get counted as cars (`night_mask.py`).
4. Checks that the camera wasn't turned to face somewhere else. MDOT operators move them a lot. It reads the direction label on screen with OCR and compares the scene to a reference (`direction_check.py`).
5. Saves the counts to PostgreSQL with the weather at that moment.

It runs 24/7 on a Google Cloud VM. I moved it there after MDOT started blocking my laptop's IP.

I also pair each camera with MDOT's own speed sensors and travel-time segments (`pair_cameras.py`), so I have something independent to compare against.

## Why 7 cameras

CHART lists 21 cameras on this road, and I found 31 working streams (some cameras have more than one). In October I went through all of them and picked 7 based on:

- **Spacing:** one per stretch that matters. DC (MD 202), Annapolis (I-97), the Bay Bridge (Sandy Point), Kent Island (Kent Narrows), the 301 split, Easton (MD 331), Ocean City (the drawbridge).
- **View:** a clear, stable shot of the lanes. A lot of them are blocked, blurry or pointed at the wrong thing.
- **Labeling time:** each camera needs its own hand-labeled crops, crop zone and direction polygons. 7 was what I could do well alongside classes.

The rest are backups. The audit scripts that narrowed them down are `check_all_streams.py`, `test_cameras.py` and `camera_audit.py`.

## The detector

RF-DETR (medium), trained in Roboflow on crops I labeled myself. Classes: car, truck, bus. Counting uses confidence 0.4.

- **v3** (November): 276 labeled images, day, night and traffic jams.
- **v4** (December, current): 437 labeled images. In December CHART dropped three of my cameras to 352×240 (Kent Narrows on Dec 1, US 301 Split and MD 331 on Dec 7), and v3 had never seen images that small. I added 161 crops, mostly from those three cameras, and retrained. `compare_v3_v4.py` compares both models on the same test photos.

Still to do: `hand_count.py` checks the model against my own manual counts, but I've only run it against an older model. I need to redo it for v4 before I report an accuracy number.

## Things that broke and what I did

- **Cameras getting turned.** Counts would quietly go wrong when an operator turned a camera. That's why the direction check exists. Rows from a turned or moved camera are marked and left out.
- **Rain and fog.** The "camera moved" check was flagging normal rainy views as moved, so good data was being thrown away. I lowered the threshold and `recount_moved.py` went back and recounted those rows.
- **Lower resolution.** When CHART downgraded three cameras, the detector got worse on them. That's what v4 is for. Those cameras also needed their zones and polygons redrawn (`redraw_lowres_one.py`).

## Forecasting (early)

With about 3 weeks of clean data (Nov 13 to Dec 8, Thanksgiving included), tested on Dec 2 to 8, I compared a gradient boosting model with lag features against a simple baseline: the average for that camera, hour and weekday/weekend.

| What I predicted | Winner | Result |
|---|---|---|
| Vehicle count | Baseline | MAE 0.72 vs 0.76 for the model |
| East / west counts | Baseline | |
| Speed eastbound | Baseline | |
| Speed westbound | Model | MAE 1.90 vs 2.04, about 7% better |

At first the model looked 13% better. Then I found that Kent Narrows had been stuck at 0 for a while, which is easy to predict and made the model look good. After fixing that, most of the gain was gone. With 3 weeks of data, camera plus hour plus day type already explains most of it. I'll rerun this with more data.

## Next

Counting from short video clips instead of only photos (`flow.py`). It records 15 seconds, tracks each vehicle with ByteTrack, and counts the ones that actually cross the road, which should be closer to real traffic flow than counting cars in a still photo.

## Running it

```bash
cp config.example.py config.py                    # weather API key and database
cp camera_feeds.example.json camera_feeds.json    # MDOT camera feed IDs
export ROBOFLOW_API_KEY=your_key_here
python3 collect.py
```

Most of the other scripts are one-off tools for labeling, auditing or fixing old rows, not steps you run every time.

## Main files

| File | What it does |
|---|---|
| `collect.py` | Main loop: photos, detection, counts, database |
| `cameras.py`, `feeds.py` | The 7 cameras. Feed IDs are in `camera_feeds.json`, which isn't in git |
| `direction_check.py`, `night_mask.py` | Turned-camera check, night headlight mask |
| `pair_cameras.py`, `chart_feeds.py` | Match cameras to MDOT speed sensors and travel-time segments |
| `forecast.py` | Forecasting experiments |
| `flow.py` | Counting from video clips (in progress) |
| `build_dataset.py`, `make_crops.py`, `make_crops_v4.py` | Pick and crop photos for labeling |
| `hand_count.py`, `compare_v3.py`, `compare_v3_v4.py` | Checking the model |
| `recount.py`, `recount_v4.py`, `recount_moved.py`, `find_jams.py` | Fix or re-check saved rows |
| `define_zones.py`, `define_polygons.py`, `redraw_lowres_one.py` | Draw each camera's crop zone and direction polygons |

Photos, video clips, datasets, `config.py` and `camera_feeds.json` stay off GitHub (see `.gitignore`).
