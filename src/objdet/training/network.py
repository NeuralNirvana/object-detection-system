"""Builds YOLOX networks and moves weights in and out of them."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .._yolox import YOLOPAFPN, YOLOX, YOLOXHead
from ..errors import ModelError

# name: (width multiplier, depthwise convolutions). Both use depth multiplier 0.33.
VARIANTS = {"yolox-nano": (0.25, True), "yolox-tiny": (0.375, False)}


def build(variant: str, class_count: int) -> YOLOX:
    width, depthwise = VARIANTS[variant]
    model = YOLOX(
        YOLOPAFPN(0.33, width, depthwise=depthwise),
        YOLOXHead(class_count, width, depthwise=depthwise),
    )
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps, module.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    return model


def load_pretrained(model: nn.Module, checkpoint: Path) -> int:
    """Load an official checkpoint, skipping layers whose shape depends on the class count.

    Call this only with a file whose hash was verified (models.fetch): `weights_only=True` is not a
    full defence in PyTorch 2.2, the last release for Intel Macs (CVE-2025-32434).
    Returns the number of tensors left at their initial values.
    """
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    target = model.state_dict()
    if source.keys() != target.keys():
        raise ModelError("the checkpoint does not belong to this model variant")
    usable = {k: v for k, v in source.items() if v.shape == target[k].shape}
    model.load_state_dict(usable, strict=False)
    return len(target) - len(usable)


def save_weights(model: nn.Module, path: Path) -> None:
    """Save as safetensors: plain tensors that cannot run code when loaded, unlike a pickle."""
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


def load_weights(model: nn.Module, path: Path) -> None:
    model.load_state_dict(load_file(path))
