import argparse
import json
import os
import yaml
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.dataset import (
    build_dataloaders,
    download_nih_sample,
    load_and_deduplicate_dataframe,
    patient_grouped_split,
)
from src.model import load_checkpoint


def evaluate(config_path: str = "config.yaml", dataset_path: str = None, checkpoint_path: str = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if dataset_path is None:
        dataset_path = download_nih_sample(cfg["dataset"]["kagglehub_id"])
    if checkpoint_path is None:
        checkpoint_path = cfg["training"]["checkpoint_path"]

    outputs_dir = cfg["evaluation"]["outputs_dir"]
    os.makedirs(outputs_dir, exist_ok=True)
    threshold = cfg["evaluation"]["default_threshold"]

    df = load_and_deduplicate_dataframe(dataset_path, cfg["dataset"]["csv_filename"])
    df_train, df_val, df_test = patient_grouped_split(
        df,
        test_size=cfg["dataset"]["test_size"],
        val_size_of_trainval=cfg["dataset"]["val_size_of_trainval"],
        random_state=cfg["dataset"]["random_state"],
    )
    _, _, test_loader, _ = build_dataloaders(
        df_train,
        df_val,
        df_test,
        image_size=cfg["dataset"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(checkpoint_path, device=device, dropout=cfg["training"]["dropout"])

    test_probs, test_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy().ravel()
            test_probs.extend(probs)
            test_labels.extend(labels.numpy().ravel())

    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)
    test_preds = (test_probs >= threshold).astype(int)

    auc = float(roc_auc_score(test_labels, test_probs)) if len(set(test_labels)) > 1 else None
    metrics = {
        "threshold": threshold,
        "test_samples": int(len(test_labels)),
        "roc_auc": auc,
        "accuracy": float(accuracy_score(test_labels, test_preds)),
        "precision": float(precision_score(test_labels, test_preds, zero_division=0)),
        "recall": float(recall_score(test_labels, test_preds, zero_division=0)),
        "f1_score": float(f1_score(test_labels, test_preds, zero_division=0)),
    }

    with open(os.path.join(outputs_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))

    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Pneumonia", "Pneumonia"],
        yticklabels=["No Pneumonia", "Pneumonia"],
    )
    plt.title(f"Test Confusion Matrix (Threshold = {threshold})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DenseNet-121 checkpoint on test split")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()
    evaluate(config_path=args.config, dataset_path=args.dataset_path, checkpoint_path=args.checkpoint)
