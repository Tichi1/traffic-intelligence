import glob
import time
from ultralytics import YOLO

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

frames = sorted(glob.glob("frames_raw/*.jpg"))[-10:]  # 10 most recent clean frames
print(f"Testing on {len(frames)} frames\n")

for model_name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]:
    model = YOLO(model_name)
    total = 0
    start = time.time()
    for f in frames:
        results = model(f, imgsz=1280, verbose=False)
        n = sum(1 for b in results[0].boxes if int(b.cls[0]) in VEHICLE_CLASSES)
        total += n
        # Save annotated version so you can compare by eye
        results[0].save(filename=f"compare_{model_name.replace('.pt','')}_{f.split('/')[-1]}")
    elapsed = time.time() - start
    print(f"{model_name:12} → {total:3} vehicles total | {elapsed/len(frames):.2f} sec per frame")