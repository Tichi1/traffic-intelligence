"""
grab_clips.py : record one 15 s clip from every camera right now, and KEEP it
(collect.py deletes its clips; these are for labeling model v5)

Run:   TZ=America/New_York python grab_clips.py night
       TZ=America/New_York python grab_clips.py day
The word at the end goes into the file name, so we know when each clip is from.
"""
import os
import sys
from datetime import datetime

import flow
from collect import CAMERAS, safe     # same camera list and names as collect.py

tag = sys.argv[1] if len(sys.argv) > 1 else "sample"
os.makedirs("clips_v5", exist_ok=True)

for cam in CAMERAS:
    path = f"clips_v5/{safe(cam['name'])}_{datetime.now():%Y%m%d_%H%M%S}_{tag}.mp4"
    n, size = flow.record(cam["stream_url"], path, 15)
    print(f"{cam['name']:32} {n:4} frames  {size}  -> {path if n else 'no stream'}")