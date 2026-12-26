import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_curve

from src.dataset import get_splits, get_transforms, make_loader
from src.model import build_densenet121


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for imgs, y in loader:
            probs.extend(torch.sigmoid(model(imgs.to(device))).cpu().numpy().ravel())
            labels.extend(y.numpy())
    return np.array(labels), np.array(probs)


def best_threshold(labels, probs) -> float:
    """Threshold maximising sensitivity + specificity (Youden's J)."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j = tpr - fpr
    j[~np.isfinite(thresholds)] = -1
    return float(thresholds[np.argmax(j)])


def train(config_path="config.yaml", dataset_path=None, pretrained=True):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    t = cfg["training"]
    set_seed(cfg["dataset"]["random_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_train, df_val, _ = get_splits(cfg, dataset_path)
    train_tf, eval_tf = get_transforms(cfg["dataset"]["image_size"])
    train_loader = make_loader(df_train, train_tf, cfg, shuffle=True)
    val_loader = make_loader(df_val, eval_tf, cfg)

    pos = df_train["target"].sum()
    pos_weight = torch.tensor([(len(df_train) - pos) / pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = build_densenet121(pretrained, t["dropout"]).to(device)

    best = -1.0
    stages = (("head", t["head_epochs"], t["head_lr"]),
              ("finetune", t["finetune_epochs"], t["finetune_lr"]))
    for stage, epochs, lr in stages:
        frozen = stage == "head"
        for p in model.features.parameters():
            p.requires_grad = not frozen
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=t["weight_decay"])
        stale = 0
        for epoch in range(1, epochs + 1):
            model.train()
            if frozen:
                model.features.eval()  # keep batch-norm statistics fixed
            total = 0.0
            for imgs, y in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(imgs.to(device)), y.unsqueeze(1).to(device))
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
            labels, probs = predict(model, val_loader, device)
            score = average_precision_score(labels, probs)
            print(f"{stage} {epoch}/{epochs} | loss {total / len(df_train):.4f} | val PR-AUC {score:.4f}")
            if score > best:
                best, stale = score, 0
                torch.save({"model": model.state_dict(),
                            "threshold": best_threshold(labels, probs)}, t["checkpoint_path"])
            else:
                stale += 1
                if not frozen and stale >= t["patience"]:
                    break
    print(f"Best val PR-AUC {best:.4f}, saved to {t['checkpoint_path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset_path")
    args = parser.parse_args()
    train(args.config, args.dataset_path)
