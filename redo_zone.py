import glob
import json
import cv2
import numpy as np
from cameras import CAMERAS

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def small_gray(path):
    img = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (160, 120))
    return cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)

zones = json.load(open("zones.json"))
for cam in CAMERAS:
    z = zones.get(cam["name"], [0, 0, 0, 0])
    if z[2] > 0 and z[3] > 0:
        continue  # zone already drawn
    files = sorted(glob.glob(f"frames_label/{safe(cam['name'])}_*.jpg"))
    smalls = [small_gray(f) for f in files]
    ref = np.median(np.stack(smalls), axis=0)
    scores = [np.corrcoef(s.ravel(), ref.ravel())[0, 1] for s in smalls]
    best = files[int(np.argmax(scores))]

    img = cv2.imread(best)
    scale = 1280 / img.shape[1]
    big = cv2.resize(img, None, fx=scale, fy=scale)
    x, y, w, h = cv2.selectROI(f"{cam['name']} - draw zone, then ENTER", big, showCrosshair=True)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    zones[cam["name"]] = [int(x / scale), int(y / scale), int(w / scale), int(h / scale)]
    print(f"✅ {cam['name']}: {zones[cam['name']]}")

json.dump(zones, open("zones.json", "w"), indent=2)
print("Saved zones.json")