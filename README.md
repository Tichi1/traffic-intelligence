# US 50 Traffic Intelligence

**Author:** Tiziano Chialva · Senior Capstone (CS + Data Science), Washington College · advised by Dr. Poulsen

**Status: active, ongoing work.** This is my senior thesis, not a finished product — parts of it (the forecasting especially) are still being figured out. Code and numbers below are current as of early December.

Counts and classifies traffic in both directions at 7 points along US 50 in Maryland, from DC out to Ocean City, using the state's own public highway cameras. No sensors of my own — just cameras MDOT already has pointed at the road, read every few minutes.

## What it actually does

1. Pulls a handful of photos from each camera every 15 minutes (40 at night, since there's less to see) — `collect.py`
2. Runs a custom-trained detector on each photo to count vehicles going each direction
3. Masks out the headlight blowout on the oncoming side at night, so it doesn't start "seeing" cars that aren't there — `night_mask.py`
4. Checks that each camera hasn't been bumped or turned (MDOT does this more than you'd think) using OCR on the on-screen direction label plus a scene comparison as backup — `direction_check.py`
5. Matches each camera to MDOT's own speed sensors and travel-time segments, so the counts can be checked against an independent source — `pair_cameras.py`
6. Tries to forecast counts and speeds ahead of time from the history it's built up — `forecast.py`

Everything lands in Postgres. `find_jams.py` and `recount.py` are for digging into specific incidents after the fact.

| Direction zones, all 7 cameras | Detections across all 7, 4 times of day |
|---|---|
| ![Direction polygons](assets/polygons_preview.jpg) | ![Camera detections over a day](assets/zones_preview.jpg) |

Camera images courtesy of the [Maryland Department of Transportation](https://chart.maryland.gov) CHART system.

## Why these 7 cameras

MDOT's CHART system lists 21 cameras on this corridor; I confirmed 31 working streams (some cameras serve more than one stream). I picked 7 after manually checking every view over a couple of days in October, weighing three things:

- **Spacing** — one camera per segment that actually matters: DC (MD 202) → Annapolis (I-97) → the Bay Bridge (Sandy Point) → Kent Island (Kent Narrows) → the 301 split → the Easton area (MD 331) → Ocean City (the drawbridge).
- **View quality** — a clean, stable shot of the actual travel lanes. Most of these cameras are 640×480 and a lot of them are obstructed, pointed at the wrong thing, or basically unusable for counting.
- **Labeling cost** — every extra camera means another ~25 hand-labeled crops, its own masking zone, and its own direction polygons. 7 was about the limit of what I could label properly on top of classes.

The other ~24 stayed as backups (I-95/495, St. Margarets, the second Sandy Point feed, etc.) in case one of the 7 goes down for good.

## The detector (v3)

RF-DETR (`rfdetr-medium`), trained on Roboflow:

- 276 hand-labeled images (194 train / 50 valid / 32 test), 3x augmentation on the training split → 664 training examples
- Classes: car, truck, bus
- Runs at confidence 0.4, one box per vehicle

`compare_v3.py` checks v3 against the older v2 model on a set of saved jam photos — mostly photos v3 was trained on, so that comparison favors v3; the only fair numbers there are the 5 photos Roboflow marked as the held-out test split.

**Open item:** `hand_count.py` lets me manually recount a sample and compare against the model, but the saved results so far are against v2, not v3, and don't cover the lower-res cameras added after December 1. Re-running that against v3 is still on my list — I don't want to put a number here I haven't actually checked.

## Forecasting — early and, honestly, not a clear win yet

I have about 3 weeks of clean data (Nov 13–Dec 8, including Thanksgiving week), tested on the last week (Dec 2–8). I compared a gradient-boosting model with lagged features against a simple baseline (average for that camera, hour, and weekday/weekend):

| Target | Best so far | Result |
|---|---|---|
| Vehicle count | Baseline (MAE 0.72) | Model: 0.76 — no win |
| East/west counts | Baseline | No win |
| Speed, eastbound | Baseline | No win |
| Speed, westbound | Model (MAE 1.90 vs. 2.04) | ~7% better |

Before I fixed a data issue, the model looked 13% better overall — turned out one camera (Kent Narrows) was stuck reporting 0, which is trivially easy to predict and was dragging the error down. Once I caught and fixed that, most of the model's edge disappeared. With only 3 weeks of data, camera + hour + weekday/weekend already explains most of what's predictable; there isn't much signal left over for a more complex model to pick up yet. More data should change this.

## Setup

```bash
cp config.example.py config.py          # fill in your own weather/DB values
cp camera_feeds.example.json camera_feeds.json   # fill in real MDOT feed IDs
echo 'export ROBOFLOW_API_KEY=your_key_here' >> ~/.zshrc && source ~/.zshrc
```

Then `python3 collect.py` to start pulling frames, or open any of the other scripts directly — most are one-off tools (labeling, auditing, backfilling) rather than a pipeline you run end to end.

## Repo layout

| File(s) | What it's for |
|---|---|
| `collect.py` | Main loop: pulls frames, detects, counts, writes to Postgres |
| `cameras.py`, `feeds.py` | The 7 production cameras and candidate-camera lookup (feed IDs live in a gitignored `camera_feeds.json`, not in git) |
| `direction_check.py`, `night_mask.py` | Turned-camera detection, night headlight masking |
| `pair_cameras.py`, `chart_feeds.py` | Matches cameras to MDOT's own speed sensors / travel-time segments |
| `find_jams.py`, `recount.py` | Investigate a specific slowdown after the fact |
| `hand_count.py`, `compare_v3.py`, `review_counts.py` | Manual validation against the model |
| `forecast.py` | Forecasting experiments (see above) |
| `build_dataset.py`, `make_crops.py`, `make_night_crops.py` | Pull and prep frames for labeling in Roboflow |
| `check_all_streams.py`, `test_cameras.py`, `test_cameras2.py` | The camera audit that narrowed 31 streams down to 7 |
| `define_zones.py`, `define_polygons.py`, `redo_zone.py` | Click-based tools for setting each camera's crop zone / direction polygons |

Raw frames, clips, and the `.env`/`config.py`/`camera_feeds.json` secrets stay off GitHub (see `.gitignore`) — they're either too large, rebuildable, or not meant to be public.
