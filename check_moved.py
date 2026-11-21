import glob
import os
import cv2
import numpy as np
from cameras import CAMERAS

def safe(name):
    return name.replace(" ", "_").replace(".", "").replace("/", "-")

def small_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (160, 120))
    return cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)

THRESHOLD = 0.6   # below this = camera probably moved

for cam in CAMERAS:
    files = sorted(glob.glob(f"frames_label/{safe(cam['name'])}_*.jpg"))
    imgs = [small_gray(f) for f in files]
    reference = np.median(np.stack(imgs), axis=0)   # the camera's "usual" view

    moved = []
    for f, img in zip(files, imgs):
        score = np.corrcoef(img.ravel(), reference.ravel())[0, 1]
        if score < THRESHOLD:
            time = os.path.basename(f)[:-4].rsplit("_", 2)
            moved.append(f"{time[1][4:]} {time[2][:2]}:{time[2][2:4]} ({score:.2f})")

    print(f"\n{cam['name']}: {len(moved)} of {len(files)} frames look moved")
    for m in moved:
        print(f"   {m}")
    