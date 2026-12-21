import os
import cv2
from test_capture import capture_sharpest

from feeds import _load, stream_url

# feed IDs live in the gitignored camera_feeds.json ("audit" section)
CANDIDATES = {name: stream_url(c["server"], c["feed_id"])
              for name, c in _load()["audit"].items()}

os.makedirs("camera_audit", exist_ok=True)
for name, url in CANDIDATES.items():
    frame = capture_sharpest(url)
    if frame is None:
        print(f"❌ {name}")
        continue
    cv2.imwrite(f"camera_audit/{name}.jpg", frame)
    h, w = frame.shape[:2]
    print(f"✅ {name:22} {w}x{h}")