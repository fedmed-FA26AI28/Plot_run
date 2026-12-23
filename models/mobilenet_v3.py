"""MobileNetV3-Small model builder for MedMNIST federated & centralized training."""

from typing import Tuple

import torch.nn as nn
from torchvision.models import mobilenet_v3_small


def build_mobilenet_v3_small(
    num_classes: int = 8,
    in_channels: int = 3,
    input_size: Tuple[int, int] = (28, 28),
) -> nn.Module:
    """Build a torchvision MobileNetV3-Small model (from scratch) adapted for MedMNIST classification.

    Keeps standard torchvision ``features.*`` / ``classifier.*`` module names so that
    ``models.utils.is_bn_key`` and ``get_bn_mask`` automatically detect all 34
    ``BatchNorm2d`` layers for FedBN / FedBNS / Multi-BN inference.

    Args:
        num_classes: Number of target output classes.
        in_channels: Number of input image channels (default: 3).
        input_size: Spatial input dimensions ``(H, W)`` stored as metadata on the model.

    Returns:
        Configured ``torchvision.models.MobileNetV3`` module.
    """
    model = mobilenet_v3_small(weights=None)

    in_channels = int(in_channels)
    if in_channels != 3:
        old_conv = model.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=(old_conv.bias is not None),
        )
        model.features[0][0] = new_conv

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, int(num_classes))

    model.input_size = tuple(input_size)
    model.in_channels = in_channels
    model.num_classes = int(num_classes)

    return model


def MobileNetV3Small(
    num_classes: int = 8,
    in_channels: int = 3,
    input_size: Tuple[int, int] = (28, 28),
) -> nn.Module:
    """Instantiate MobileNetV3-Small trained from scratch (random initialization)."""
    return build_mobilenet_v3_small(
        num_classes=num_classes,
        in_channels=in_channels,
        input_size=input_size,
    )
