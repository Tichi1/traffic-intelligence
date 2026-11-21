import os
import time
from datetime import datetime

import cv2

from cameras import CAMERAS
from sun_utils import is_daylight
from test_capture import capture_sharpest

OUT = "frames_label"
INTERVAL_MIN = 10   # one frame per camera every 10 minutes
os.makedirs(OUT, exist_ok=True)

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

print("Grabbing labeling frames during daylight. Ctrl+C to stop.")
while True:
    now = datetime.now()
    if is_daylight(now):
        for cam in CAMERAS:
            frame = capture_sharpest(cam["stream_url"])
            if frame is not None:
                cv2.imwrite(f"{OUT}/{safe(cam['name'])}_{now:%Y%m%d_%H%M%S}.jpg", frame)
        print(f"✅ {now:%H:%M} saved {len(CAMERAS)} frames")
    else:
        print(f"🌙 {now:%H:%M} dark, skipping")
    time.sleep(INTERVAL_MIN * 60)