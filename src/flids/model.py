"""A small MLP for tabular flow features."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden_sizes=(128, 64), dropout=0.1):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(in_features: int, num_classes: int, cfg: dict) -> MLP:
    m = cfg["model"]
    return MLP(in_features, num_classes, tuple(m["hidden_sizes"]), m["dropout"])
