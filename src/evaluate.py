import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, roc_auc_score)

from src.dataset import get_splits, get_transforms, make_loader
from src.gradcam import XRayGradCAM
from src.model import load_checkpoint
from src.train import predict


def evaluate(config_path="config.yaml", dataset_path=None, checkpoint_path=None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = cfg["evaluation"]["outputs_dir"]
    os.makedirs(out, exist_ok=True)

    _, _, df_test = get_splits(cfg, dataset_path)
    size = cfg["dataset"]["image_size"]
    _, eval_tf = get_transforms(size)
    model, threshold = load_checkpoint(
        checkpoint_path or cfg["training"]["checkpoint_path"], device, cfg["training"]["dropout"])

    labels, probs = predict(model, make_loader(df_test, eval_tf, cfg), device)
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    ratio = lambda a, b: a / b if b else 0.0
    metrics = {
        "threshold_from_validation": threshold,
        "test_images": len(labels),
        "test_pneumonia": int(labels.sum()),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "accuracy": ratio(tp + tn, len(labels)),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Pneumonia"]).plot(cmap="Blues")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "confusion_matrix.png"), dpi=150)
    plt.close()

    # One Grad-CAM example: the first pneumonia image in the test split
    positives = df_test[df_test["target"] == 1]
    if len(positives):
        explainer = XRayGradCAM(model, eval_tf, device, size)
        _, overlay = explainer.predict_and_explain(Image.open(positives.iloc[0]["img_path"]))
        Image.fromarray(overlay).save(os.path.join(out, "gradcam_example.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset_path")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    evaluate(args.config, args.dataset_path, args.checkpoint)
