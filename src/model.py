"""
ToolNet, the small convolutional network.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ToolNet(nn.Module):
    """conv(3->16, k5), maxpool5, conv(16->32, k3), then three dense layers."""

    def __init__(self, num_classes: int = 4, image_size: tuple[int, int] = (86, 128),
                 dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5)
        self.max_pool1 = nn.MaxPool2d(5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)

        flat = self._infer_flat_dim(image_size)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc1 = nn.Linear(flat, 4096)
        self.fc2 = nn.Linear(4096, 2048)
        self.fc3 = nn.Linear(2048, num_classes)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.max_pool1(x)
        x = F.relu(self.conv2(x))
        return x

    @torch.no_grad()
    def _infer_flat_dim(self, image_size: tuple[int, int]) -> int:
        probe = torch.zeros(1, 3, int(image_size[0]), int(image_size[1]))
        out = self._features(probe)
        if out.numel() == 0:
            raise ValueError(
                f"image_size {tuple(image_size)} is too small for this architecture. "
                f"The convolution and pooling layers reduce it to zero elements."
            )
        return int(out.flatten(1).shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._features(x)
        x = x.flatten(1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)


def build_model(cfg: dict, num_classes: int) -> nn.Module:
    model_cfg = cfg["model"]
    if model_cfg["name"] != "toolnet":
        raise ValueError(f"unknown model.name: {model_cfg['name']!r} (expected 'toolnet')")
    return ToolNet(
        num_classes=num_classes,
        image_size=tuple(cfg["data"]["image_size"]),
        dropout=model_cfg.get("dropout", 0.0),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
