"""External test on RSNA (no training, threshold unchanged)."""
import argparse
import json
import os

import kagglehub
import numpy as np
import pandas as pd
import pydicom
import torch
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset import get_transforms
from src.gradcam import XRayGradCAM
from src.model import load_checkpoint


def read_dicom(path):
    d = pydicom.dcmread(path)
    pixels = d.pixel_array.astype(np.float32)
    if d.get("PhotometricInterpretation") == "MONOCHROME1":
        pixels = pixels.max() - pixels
    pixels = 255 * (pixels - pixels.min()) / max(float(np.ptp(pixels)), 1.0)
    return Image.fromarray(pixels.astype(np.uint8)).convert("RGB")


def main(dataset_path=None, limit=2000, config_path="config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if dataset_path is None:
        dataset_path = kagglehub.competition_download("rsna-pneumonia-detection-challenge")
    labels = pd.read_csv(os.path.join(dataset_path, "stage_2_train_labels.csv"))
    info = pd.read_csv(os.path.join(dataset_path, "stage_2_detailed_class_info.csv"))
    kind = dict(zip(info["patientId"], info["class"]))
    patients = labels.groupby("patientId")["Target"].max()
    patients = patients.sample(min(limit, len(patients)), random_state=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, threshold = load_checkpoint(
        cfg["training"]["checkpoint_path"], device, cfg["training"]["dropout"])
    size = cfg["dataset"]["image_size"]
    _, eval_tf = get_transforms(size)
    explainer = XRayGradCAM(model, eval_tf, device, size)

    y, probs, classes, hits, chance = [], [], [], [], []
    for i, (pid, target) in enumerate(patients.items(), 1):
        image = read_dicom(os.path.join(dataset_path, "stage_2_train_images", f"{pid}.dcm"))
        x = eval_tf(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs.append(float(model(x).sigmoid().item()))
        y.append(int(target))
        classes.append(kind[pid])
        if target == 1:
            # Does the hottest Grad-CAM point fall inside a marked box?
            heat = explainer.cam(input_tensor=x, targets=None)[0]
            mask = np.zeros(heat.shape, dtype=bool)
            sx, sy = size / image.width, size / image.height
            for b in labels[labels["patientId"] == pid].itertuples():
                mask[int(b.y * sy):int(np.ceil((b.y + b.height) * sy)),
                     int(b.x * sx):int(np.ceil((b.x + b.width) * sx))] = True
            hits.append(bool(mask[np.unravel_index(heat.argmax(), heat.shape)]))
            chance.append(float(mask.mean()))
        if i % 200 == 0:
            print(f"{i}/{len(patients)}")

    y, probs, classes = np.array(y), np.array(probs), np.array(classes)
    preds = probs >= threshold
    rate = lambda m: float(preds[m].mean()) if m.any() else None
    metrics = {
        "images": len(y),
        "positives": int(y.sum()),
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y, probs)),
        "pr_auc": float(average_precision_score(y, probs)),
        "sensitivity": rate(y == 1),
        "specificity": 1 - rate(y == 0),
        "false_positive_rate_by_class": {
            str(c): rate((classes == c) & (y == 0)) for c in np.unique(classes[y == 0])},
        "gradcam_peak_inside_box": float(np.mean(hits)),
        "expected_by_chance": float(np.mean(chance)),
    }
    out = cfg["evaluation"]["outputs_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "rsna_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.dataset_path, args.limit, args.config)
