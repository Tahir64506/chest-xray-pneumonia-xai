import argparse
import yaml
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src.dataset import (
    build_dataloaders,
    download_nih_sample,
    load_and_deduplicate_dataframe,
    patient_grouped_split,
)
from src.model import build_densenet121


def train(config_path: str = "config.yaml", dataset_path: str = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if dataset_path is None:
        dataset_path = download_nih_sample(cfg["dataset"]["kagglehub_id"])

    df = load_and_deduplicate_dataframe(dataset_path, cfg["dataset"]["csv_filename"])
    df_train, df_val, df_test = patient_grouped_split(
        df,
        test_size=cfg["dataset"]["test_size"],
        val_size_of_trainval=cfg["dataset"]["val_size_of_trainval"],
        random_state=cfg["dataset"]["random_state"],
    )

    train_loader, val_loader, _, _ = build_dataloaders(
        df_train,
        df_val,
        df_test,
        image_size=cfg["dataset"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_pos = max(int(df_train["target"].sum()), 1)
    n_neg = max(int((df_train["target"] == 0).sum()), 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    model = build_densenet121(pretrained=True, dropout=cfg["training"]["dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    epochs = cfg["training"]["epochs"]
    ckpt_path = cfg["training"]["checkpoint_path"]
    best_auc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.unsqueeze(1).to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(df_train)

        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy().ravel()
                val_probs.extend(probs)
                val_labels.extend(labels.numpy().ravel())

        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.5
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), ckpt_path)

    print(f"Training complete. Best Val ROC-AUC: {best_auc:.4f} | Saved to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DenseNet-121 on NIH Chest X-ray sample")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset_path", type=str, default=None)
    args = parser.parse_args()
    train(config_path=args.config, dataset_path=args.dataset_path)
