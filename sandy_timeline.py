"""One midday Sandy Point photo per day since Nov 13, with zone + polygons drawn, to see when the view changed."""
import glob
import json

import cv2
import numpy as np

CAM, SAFE = "US 50 AT SANDY POINT WEST", "US_50_AT_SANDY_POINT_WEST"
x, y, w, h = json.load(open("zones.json"))[CAM]
polys = json.load(open("polygons_v3.json"))[CAM]
COLORS = {"eastbound": (0, 160, 0), "westbound": (200, 80, 160)}

days = sorted({f.split("_")[-2] for f in glob.glob(f"frames_raw/{SAFE}_*.jpg")})
tiles = []
for day in days:
    if day < "20261113":
        continue
    noon = sorted(glob.glob(f"frames_raw/{SAFE}_{day}_1[12]*.jpg"))    # 11am-12:59pm
    if not noon:
        continue
    img = cv2.imread(noon[0])
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)        # crop zone (yellow)
    for d, p in polys.items():                                          # polygons are in crop coordinates
        cv2.polylines(img, [np.array(p, np.int32) + np.array([x, y], np.int32)], True, COLORS[d], 2)
    cv2.putText(img, day, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    tiles.append(cv2.resize(img, (320, 240)))

while len(tiles) % 5:                                                   # fill the last row
    tiles.append(np.zeros_like(tiles[0]))
rows = [cv2.hconcat(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
cv2.imwrite("sandy_timeline.jpg", cv2.vconcat(rows))
print(f"✅ Saved sandy_timeline.jpg ({len(days)} days)")