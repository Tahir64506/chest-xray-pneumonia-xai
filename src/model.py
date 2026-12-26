import torch
import torch.nn as nn
from torchvision import models


def build_densenet121(pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Build DenseNet-121 with a binary classification head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 1),
    )
    return model


def load_checkpoint(checkpoint_path: str, device: torch.device, dropout: float = 0.3) -> nn.Module:
    """Load trained DenseNet-121 weights from a checkpoint file."""
    model = build_densenet121(pretrained=False, dropout=dropout)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model
