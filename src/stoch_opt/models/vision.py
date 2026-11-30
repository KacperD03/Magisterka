"""Architektury wizyjne: MNISTSwishMLP (Zhang & Li 2025, sekcja 5.2) oraz lekki CNN bez BatchNorm."""

from __future__ import annotations

import torch
from torch import nn

from stoch_opt.models.linear import get_activation


class MNISTSwishMLP(nn.Module):
    """Dokładna architektura 3-warstwowego MLP z sekcji 5.2 Zhang & Li (2025):

    784 -> 128 (Swish) -> 64 (Swish) -> 10 (z możliwością przełączenia aktywacji
    na `relu` lub `gelu` w badaniach ablacyjnych gładkości).
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple[int, int] = (128, 64),
        num_classes: int = 10,
        activation: str = "swish",
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.act1 = get_activation(activation)
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.act2 = get_activation(activation)
        self.fc3 = nn.Linear(hidden_dims[1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0], -1)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


class SmallCNN(nn.Module):
    """Lekka sieć konwolucyjna bez BatchNorm (opcjonalnie z GroupNorm) dla MNIST / Fashion-MNIST / CIFAR-10.

    Brak BatchNorm zapewnia ścisłą niezależność przykładów w paczce — wymaganą przez
    per-sample gradients (`torch.func.vmap`) oraz spójny backtracking line search.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        activation: str = "swish",
        use_group_norm: bool = True,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2

        def norm(ch: int) -> nn.Module:
            if not use_group_norm:
                return nn.Identity()
            groups = min(8, ch)
            return nn.GroupNorm(groups, ch)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            norm(c1),
            get_activation(activation),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            norm(c2),
            get_activation(activation),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            norm(c2),
            get_activation(activation),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 4, 128),
            get_activation(activation),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
