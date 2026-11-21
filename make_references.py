import glob
import os
from datetime import datetime

import cv2
import numpy as np

from cameras import CAMERAS

START = datetime(2026, 10, 18, 15, 2)
END = datetime(2026, 10, 19, 8, 50)   # before Sandy Point was moved
os.makedirs("references", exist_ok=True)

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def small_gray(img):
    g = cv2.cvtColor(cv2.resize(img, (160, 120)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

for cam in CAMERAS:
    files = []
    for f in glob.glob(f"frames_label/{safe(cam['name'])}_*.jpg"):
        _, d, t = os.path.basename(f)[:-4].rsplit("_", 2)
        if START <= datetime.strptime(d + t, "%Y%m%d%H%M%S") <= END:
            files.append(f)
    imgs = [cv2.imread(f) for f in files]
    smalls = [small_gray(i) for i in imgs]
    median = np.median(np.stack(smalls), axis=0)
    scores = [np.corrcoef(s.ravel(), median.ravel())[0, 1] for s in smalls]
    best = imgs[int(np.argmax(scores))]
    cv2.imwrite(f"references/{safe(cam['name'])}.jpg", best)
    print(f"✅ {cam['name']:35} reference from {len(files)} frames")