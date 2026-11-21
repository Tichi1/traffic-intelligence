import os
import cv2
from test_capture import capture_sharpest

CANDIDATES = {
    "SANDY_POINT_WEST": "https://strmr5.sha.maryland.gov/rtplive/3200f6fe0080000b005dd336c4235c0a/playlist.m3u8",
    "KENT_NARROWS_OTHER": "https://strmr3.sha.maryland.gov/rtplive/37003b8e0098007b00488436cf235d0a/playlist.m3u8",
    "KENT_NARROWS_CURRENT": "https://strmr3.sha.maryland.gov/rtplive/bb008726001e0030006ad336c4235c0a/playlist.m3u8",
    "W_OF_US_301_SPLIT": "https://strmr3.sha.maryland.gov/rtplive/40000a9300320014004a8436cf235d0a/playlist.m3u8",
    "US_301_SPLIT": "https://strmr3.sha.maryland.gov/rtplive/cb000f1800330014004a8436cf235d0a/playlist.m3u8",
    "BLOOMINGDALE_RD": "https://strmr3.sha.maryland.gov/rtplive/e900fc1700fe00040057fa36c4235c0a/playlist.m3u8",
    "MD_331": "https://strmr5.sha.maryland.gov/rtplive/6d0027da0096007b00488436cf235d0a/playlist.m3u8",
    "TRAPPE": "https://strmr3.sha.maryland.gov/rtplive/97001d0e0096007b00488436cf235d0a/playlist.m3u8",
}

os.makedirs("camera_audit", exist_ok=True)
for name, url in CANDIDATES.items():
    frame = capture_sharpest(url)
    if frame is None:
        print(f"❌ {name}")
        continue
    cv2.imwrite(f"camera_audit/{name}.jpg", frame)
    h, w = frame.shape[:2]
    print(f"✅ {name:22} {w}x{h}")