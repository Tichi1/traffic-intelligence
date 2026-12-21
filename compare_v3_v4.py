"""Compara v3 y v4 en el MISMO test set (el de v4) para elegir modelo."""
import os
import numpy as np
import supervision as sv
from dotenv import load_dotenv
from roboflow import Roboflow
from inference import get_model
from supervision.metrics import MeanAveragePrecision

load_dotenv()
CONF = 0.4   # el umbral con el que contamos de verdad

# Bajar el test set de v4
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
rf.workspace("soccertracking-wtqqu").project("route5-crops").version(4).download("coco", location="v4_dataset")
test = sv.DetectionDataset.from_coco(
    images_directory_path="v4_dataset/test",
    annotations_path="v4_dataset/test/_annotations.coco.json")

#  Pasar cada modelo por las mismas fotos
for name in ["route5-crops/3", "route5-crops/4"]:
    model = get_model(name)
    preds, targets = [], []
    errors = {"low": [], "std": []}
    for path, image, gt in test:
        det = sv.Detections.from_inference(model.infer(image, confidence=0.01)[0])
        det.class_id = np.zeros(len(det), int)   # auto/camión/bus = "vehículo"
        gt.class_id = np.zeros(len(gt), int)
        preds.append(det)
        targets.append(gt)
        kept = (det.confidence >= CONF).sum()
        kind = "low" if "_low" in path else "std"
        errors[kind].append(abs(kept - len(gt)))
    m = MeanAveragePrecision().update(preds, targets).compute()
    print(f"{name}: mAP50={m.map50:.3f} | error de conteo std={np.mean(errors['std']):.2f} "
          f"low={np.mean(errors['low']):.2f} (n low={len(errors['low'])})")