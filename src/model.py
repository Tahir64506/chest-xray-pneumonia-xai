import torch
import torch.nn as nn
from torchvision import models


def build_densenet121(pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """DenseNet-121 with a single-output head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(dropout), nn.Linear(model.classifier.in_features, 1))
    return model


def load_checkpoint(path: str, device: torch.device, dropout: float = 0.3):
    """Return the trained model and the threshold chosen on validation data."""
    ckpt = torch.load(path, map_location=device)
    model = build_densenet121(pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["threshold"]
