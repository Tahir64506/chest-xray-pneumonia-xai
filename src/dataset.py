import glob
import os
from typing import Tuple

import kagglehub
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def download_nih_sample(kagglehub_id: str = "nih-chest-xrays/sample") -> str:
    """Download the NIH Chest X-ray sample dataset using kagglehub."""
    path = kagglehub.dataset_download(kagglehub_id)
    print(f"Dataset path: {path}")
    return path


def load_and_deduplicate_dataframe(dataset_path: str, csv_filename: str = "sample_labels.csv") -> pd.DataFrame:
    """Load metadata CSV, deduplicate nested PNG paths by Image Index, and create binary Pneumonia target."""
    csv_path = os.path.join(dataset_path, csv_filename)
    if not os.path.exists(csv_path):
        csv_matches = glob.glob(os.path.join(dataset_path, "**", "*.csv"), recursive=True)
        if not csv_matches:
            raise FileNotFoundError(f"No CSV file found inside {dataset_path}")
        csv_path = csv_matches[0]

    png_files = glob.glob(os.path.join(dataset_path, "**", "*.png"), recursive=True)
    img_map = {}
    for p in png_files:
        fname = os.path.basename(p)
        if fname not in img_map:
            img_map[fname] = p

    df = pd.read_csv(csv_path)
    df["img_path"] = df["Image Index"].map(img_map)
    df = df.dropna(subset=["img_path"]).drop_duplicates(subset=["Image Index"]).reset_index(drop=True)
    df["target"] = df["Finding Labels"].astype(str).apply(
        lambda x: 1 if "Pneumonia" in x.split("|") else 0
    )
    print(f"Unique images: {len(df)} | Pneumonia positive: {df['target'].sum()}")
    return df


def patient_grouped_split(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size_of_trainval: float = 0.1765,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test grouped by Patient ID to prevent data leakage."""
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    trainval_idx, test_idx = next(gss_test.split(df, df["target"], groups=df["Patient ID"]))
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size_of_trainval, random_state=random_state)
    train_idx, val_idx = next(gss_val.split(df_trainval, df_trainval["target"], groups=df_trainval["Patient ID"]))
    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

    print(
        f"Splits -> Train: {len(df_train)} (Pos: {df_train['target'].sum()}), "
        f"Val: {len(df_val)} (Pos: {df_val['target'].sum()}), "
        f"Test: {len(df_test)} (Pos: {df_test['target'].sum()})"
    )
    return df_train, df_val, df_test


def get_transforms(image_size: int = 224):
    """Return training and evaluation image transforms."""
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


class ChestXRayDataset(Dataset):
    """PyTorch Dataset for NIH Chest X-ray binary Pneumonia classification."""

    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(row["target"], dtype=torch.float32)


def build_dataloaders(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
):
    train_tf, eval_tf = get_transforms(image_size)
    train_loader = DataLoader(
        ChestXRayDataset(df_train, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ChestXRayDataset(df_val, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        ChestXRayDataset(df_test, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, eval_tf
