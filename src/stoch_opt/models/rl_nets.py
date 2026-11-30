"""Architektury sieci dla Deep RL: MLP (CartPole, MountainCar, LunarLander) oraz NatureCNN (Atari)."""

from __future__ import annotations

import torch
from torch import nn

from stoch_opt.models.linear import get_activation


class QNetworkMLP(nn.Module):
    """Sieć Q(s, a) dla dyskretnych środowisk wektorowych (CartPole, MountainCar, LunarLander)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: str = "swish",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(get_activation(activation))
            in_d = h
        layers.append(nn.Linear(in_d, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ActorCriticMLP(nn.Module):
    """Sieć Actor-Critic (A2C) z osobnymi głowicami polityki i wartości dla środowisk wektorowych."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: str = "swish",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(get_activation(activation))
            in_d = h
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(in_d, num_actions)
        self.value_head = nn.Linear(in_d, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        return self.policy_head(feat), self.value_head(feat).squeeze(-1)


class NatureCNN(nn.Module):
    """Architektura Nature-CNN (Mnih et al. 2015, bez BatchNorm) dla DQN na Atari 84x84."""

    def __init__(
        self,
        in_channels: int = 4,
        num_actions: int = 6,
        activation: str = "swish",
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            get_activation(activation),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            get_activation(activation),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            get_activation(activation),
            nn.Flatten(),
        )
        # Dla wejścia (4, 84, 84) po 3 konwolucjach wymiar to 64 * 7 * 7 = 3136
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            get_activation(activation),
            nn.Linear(512, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float()
        if x.max() > 1.5:
            x = x / 255.0
        return self.head(self.conv(x))


class ActorCriticCNN(nn.Module):
    """Sieć Actor-Critic oparta na Nature-CNN (bez BatchNorm) dla A2C na grach Atari 84x84."""

    def __init__(
        self,
        in_channels: int = 4,
        num_actions: int = 6,
        activation: str = "swish",
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            get_activation(activation),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            get_activation(activation),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            get_activation(activation),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            get_activation(activation),
        )
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs.float()
        if x.max() > 1.5:
            x = x / 255.0
        feat = self.conv(x)
        return self.policy_head(feat), self.value_head(feat).squeeze(-1)
