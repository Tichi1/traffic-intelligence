import re
import requests
from cameras import CAMERAS

print(f"{'Camera':35} {'Resolution':>11} {'Bitrate':>10}")
print("-" * 58)

for cam in CAMERAS:
    try:
        text = requests.get(cam["stream_url"], timeout=5).text
        res = re.search(r"RESOLUTION=(\d+x\d+)", text)
        bw = re.search(r"BANDWIDTH=(\d+)", text)
        res = res.group(1) if res else "?"
        bw = f"{int(bw.group(1)) // 1000} kbps" if bw else "?"
        print(f"{cam['name']:35} {res:>11} {bw:>10}")
    except Exception:
        print(f"{cam['name']:35} {'error':>11}")