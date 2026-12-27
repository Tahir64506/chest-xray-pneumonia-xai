"""Train on Kaggle children's X-rays plus RSNA, never touching the RSNA test patients."""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torchvision import transforms

from src.dataset import get_splits, get_transforms, make_loader
from src.evaluate_rsna import read_dicom
from src.model import build_densenet121
from src.train import best_threshold, predict, set_seed


def rsna_splits(path, size, count, holdout, cache):
    labels = pd.read_csv(os.path.join(path, "stage_2_train_labels.csv"))
    patients = labels.groupby("patientId")["Target"].max()
    test_ids = patients.sample(min(holdout, len(patients)), random_state=42).index
    rest = patients.drop(test_ids)
    chosen = rest.sample(min(count, len(rest)), random_state=7)

    # Convert DICOM to small PNG files once, so each epoch is fast
    os.makedirs(cache, exist_ok=True)
    rows = []
    for i, (pid, target) in enumerate(chosen.items(), 1):
        out = os.path.join(cache, f"{pid}.png")
        if not os.path.exists(out):
            image = read_dicom(os.path.join(path, "stage_2_train_images", f"{pid}.dcm"))
            transforms.Resize((size, size))(image).save(out)
        rows.append({"img_path": out, "target": int(target)})
        if i % 1000 == 0:
            print(f"converted {i}/{len(chosen)}")
    frame = pd.DataFrame(rows)
    return train_test_split(frame, test_size=0.15, stratify=frame["target"], random_state=42)


def main(rsna_path, config_path="config_combined.yaml", kaggle_path=None,
         count=6000, holdout=2000, cache="rsna_png", pretrained=True):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    t, size = cfg["training"], cfg["dataset"]["image_size"]
    set_seed(cfg["dataset"]["random_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    k_train, k_val, _ = get_splits(cfg, kaggle_path)
    r_train, r_val = rsna_splits(rsna_path, size, count, holdout, cache)
    train_frame = pd.concat([k_train, r_train], ignore_index=True)
    print(f"Combined train: {len(train_frame)} images, {train_frame['target'].sum()} pneumonia")

    _, eval_tf = get_transforms(size)
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_loader = make_loader(train_frame, train_tf, cfg, shuffle=True)
    val_loaders = [make_loader(f, eval_tf, cfg) for f in (k_val, r_val)]

    pos = train_frame["target"].sum()
    weight = torch.tensor([(len(train_frame) - pos) / pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    model = build_densenet121(pretrained, t["dropout"]).to(device)

    best = -1.0
    for stage, epochs, lr in (("head", t["head_epochs"], t["head_lr"]),
                              ("finetune", t["finetune_epochs"], t["finetune_lr"])):
        frozen = stage == "head"
        for p in model.features.parameters():
            p.requires_grad = not frozen
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=t["weight_decay"])
        stale = 0
        for epoch in range(1, epochs + 1):
            model.train()
            if frozen:
                model.features.eval()
            total = 0.0
            for imgs, y in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(imgs.to(device)), y.unsqueeze(1).to(device))
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
            results = [predict(model, loader, device) for loader in val_loaders]
            kaggle_auc, rsna_auc = (roc_auc_score(y, p) for y, p in results)
            print(f"{stage} {epoch}/{epochs} | loss {total / len(train_frame):.4f} "
                  f"| val ROC-AUC kaggle {kaggle_auc:.4f}, rsna {rsna_auc:.4f}")
            score = (kaggle_auc + rsna_auc) / 2
            if score > best:
                best, stale = score, 0
                labels = np.concatenate([y for y, _ in results])
                probs = np.concatenate([p for _, p in results])
                torch.save({"model": model.state_dict(),
                            "threshold": best_threshold(labels, probs)}, t["checkpoint_path"])
            else:
                stale += 1
                if not frozen and stale >= t["patience"]:
                    break
    print(f"Saved {t['checkpoint_path']} (mean val ROC-AUC {best:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rsna_path", required=True)
    main(parser.parse_args().rsna_path)
