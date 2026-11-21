import glob
import cv2
import numpy as np

files = sorted(glob.glob("camera_audit/*.jpg"))
tiles = []
for f in files:
    img = cv2.resize(cv2.imread(f), (640, 480))
    label = f.split("/")[-1][:-4]
    cv2.rectangle(img, (0, 440), (640, 480), (0, 0, 0), -1)
    cv2.putText(img, label, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    tiles.append(img)

# 2 columns
if len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [cv2.hconcat(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite("audit_grid.jpg", cv2.vconcat(rows))
print("✅ Saved audit_grid.jpg")