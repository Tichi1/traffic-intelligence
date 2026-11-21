import glob
import os
import shutil
from datetime import datetime
from sun_utils import is_daylight

BATCH = "labeling_batch2"   # change to labeling_batch2 next time
PER_CAMERA = 25

os.makedirs(BATCH, exist_ok=True)

# Frames already used in any previous batch (so we never label the same frame twice)
used = set()
for folder in glob.glob("labeling_batch*"):
    used.update(os.listdir(folder))

# Group daylight frames by camera
by_camera = {}
for path in glob.glob("frames_label/*.jpg"):
    name = os.path.basename(path)
    cam, date, time = name[:-4].rsplit("_", 2)
    ts = datetime.strptime(date + time, "%Y%m%d%H%M%S")
    if is_daylight(ts) and name not in used:
        by_camera.setdefault(cam, []).append(path)

# Pick up to PER_CAMERA per camera, spread evenly across the day
total = 0
for cam, files in sorted(by_camera.items()):
    files.sort()
    if len(files) > PER_CAMERA:
        step = len(files) / PER_CAMERA
        files = [files[int(i * step)] for i in range(PER_CAMERA)]
    for f in files:
        shutil.copy(f, BATCH)
    total += len(files)
    print(f"{cam:40} {len(files)} frames")

print(f"\n✅ {total} frames copied to {BATCH}/ — ready to upload to Roboflow")