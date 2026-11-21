import glob
import os
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

VEHICLES = {"car", "truck", "bus", "motorcycle"}
os.makedirs("sahi_out", exist_ok=True)

# Normal YOLO
normal_model = YOLO("yolo11m.pt")

# Same model, wrapped for SAHI
sahi_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo11m.pt",
    confidence_threshold=0.25,
    device="cpu",
)

# Latest clean frame from each camera
cameras = sorted({os.path.basename(f).rsplit("_", 2)[0] for f in glob.glob("frames_raw/*.jpg")})

print(f"{'Camera':40} {'Normal':>7} {'SAHI':>7}")
print("-" * 56)

for cam in cameras:
    frame = sorted(glob.glob(f"frames_raw/{cam}_*.jpg"))[-1]

    # Normal detection
    r = normal_model(frame, verbose=False)[0]
    normal_count = sum(1 for b in r.boxes if r.names[int(b.cls[0])] in VEHICLES)

    # SAHI: cut into overlapping tiles, detect on each, merge
    result = get_sliced_prediction(
        frame,
        sahi_model,
        slice_height=320,
        slice_width=320,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        verbose=0,
    )
    sahi_count = sum(1 for p in result.object_prediction_list if p.category.name in VEHICLES)

    # Save SAHI image with boxes so you can check by eye
    result.export_visuals(export_dir="sahi_out/", file_name=cam)

    print(f"{cam:40} {normal_count:>7} {sahi_count:>7}")

print("\n✅ Images with SAHI boxes saved in sahi_out/")