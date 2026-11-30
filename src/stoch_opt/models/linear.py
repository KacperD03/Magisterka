"""Modele liniowe (reprodukcja sekcji 5.1 Zhang & Li 2025) oraz MLP do regresji."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def get_activation(name: str) -> nn.Module:
    key = name.lower()
    if key in ("swish", "silu"):
        return nn.SiLU()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Nieznana funkcja aktywacji: {name}")


class LinearBinaryClassifier(nn.Module):
    """Klasyfikator liniowy a_i^T x (bez lub z biasem) dla sekcji 5.1 Zhang & Li (2025)."""

    def __init__(self, num_features: int, bias: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(num_features, 1, bias=bias)
        nn.init.zeros_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def convex_logistic_loss(
    logits: torch.Tensor, targets_pm1: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Wypukła funkcja straty regresji logistycznej z równ. (5.2): log(1 + exp(-b_i * a_i^T x))."""
    per_sample = F.softplus(-targets_pm1.to(logits.dtype) * logits)
    if reduction == "none":
        return per_sample
    if reduction == "sum":
        return per_sample.sum()
    return per_sample.mean()


def nonconvex_sigmoid_loss(
    logits: torch.Tensor, targets_pm1: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Niewypukła sigmoidalna funkcja straty z równ. (5.1): 1 - tanh(b_i * a_i^T x)."""
    per_sample = 1.0 - torch.tanh(targets_pm1.to(logits.dtype) * logits)
    if reduction == "none":
        return per_sample
    if reduction == "sum":
        return per_sample.sum()
    return per_sample.mean()


class RegressionMLP(nn.Module):
    """Sieć MLP dla zadań regresji tabelarycznej (np. California Housing)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 64),
        activation: str = "swish",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(get_activation(activation))
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
