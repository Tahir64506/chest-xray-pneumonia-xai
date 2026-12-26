import glob
import os
import re

import kagglehub
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def patient_id(filename: str, label: str) -> str:
    """Best-effort patient ID taken from the file name."""
    pneumonia = re.match(r"(person\d+)_", filename)
    if pneumonia:
        return pneumonia.group(1)
    normal = re.match(r"((?:NORMAL2-)?IM-\d+)", filename)
    if normal:
        return normal.group(1)
    return f"{label}-{os.path.splitext(filename)[0]}"


def load_dataframe(dataset_path: str) -> pd.DataFrame:
    """Pool every NORMAL/PNEUMONIA image; the original val folder is too small to use."""
    rows, seen = [], set()
    pattern = os.path.join(dataset_path, "**", "*.jpeg")
    for path in sorted(glob.glob(pattern, recursive=True)):
        label = os.path.basename(os.path.dirname(path))
        name = os.path.basename(path)
        if label not in ("NORMAL", "PNEUMONIA") or "__MACOSX" in path or (label, name) in seen:
            continue
        seen.add((label, name))
        rows.append({"img_path": path, "target": int(label == "PNEUMONIA"),
                     "patient": patient_id(name, label)})
    if not rows:
        raise FileNotFoundError(f"No NORMAL/PNEUMONIA .jpeg images inside {dataset_path}")
    return pd.DataFrame(rows)


def get_splits(cfg: dict, dataset_path: str = None):
    """Return train, validation and test frames with no patient shared between them."""
    d = cfg["dataset"]
    if dataset_path is None:
        dataset_path = kagglehub.dataset_download(d["kagglehub_id"])
    df = load_dataframe(dataset_path)

    def split(frame, size):
        gss = GroupShuffleSplit(n_splits=1, test_size=size, random_state=d["random_state"])
        a, b = next(gss.split(frame, groups=frame["patient"]))
        return frame.iloc[a].reset_index(drop=True), frame.iloc[b].reset_index(drop=True)

    trainval, test = split(df, d["test_size"])
    train, val = split(trainval, d["val_size_of_trainval"])
    for name, part in (("Train", train), ("Val", val), ("Test", test)):
        print(f"{name}: {len(part)} images, {part['target'].sum()} pneumonia")
    return train, val, test


def get_transforms(image_size: int = 224):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    size = transforms.Resize((image_size, image_size))
    train_tf = transforms.Compose(
        [size, transforms.RandomRotation(10), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([size, transforms.ToTensor(), norm])
    return train_tf, eval_tf


class ChestXRayDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        img = self.transform(Image.open(row["img_path"]).convert("RGB"))
        return img, torch.tensor(row["target"], dtype=torch.float32)


def make_loader(frame, transform, cfg, shuffle=False):
    t = cfg["training"]
    return DataLoader(ChestXRayDataset(frame, transform), batch_size=t["batch_size"],
                      shuffle=shuffle, num_workers=t["num_workers"],
                      pin_memory=torch.cuda.is_available())
