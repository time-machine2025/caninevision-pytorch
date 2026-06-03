from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_resnet50(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_layer4: bool = False,
) -> nn.Module:
    if pretrained:
        weights = models.ResNet50_Weights.IMAGENET1K_V2
    else:
        weights = None

    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def trainable_parameters(model: nn.Module):
    return [param for param in model.parameters() if param.requires_grad]


def load_checkpoint(checkpoint_path: str, device: torch.device) -> dict:
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state" not in checkpoint:
        raise ValueError("Checkpoint must contain a 'model_state' key.")
    return checkpoint
