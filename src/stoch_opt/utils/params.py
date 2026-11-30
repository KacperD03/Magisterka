"""Pomocnicze operacje wektorowe na parametrach i gradientach PyTorch."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch


def collect_params(param_groups: Sequence[dict]) -> list[torch.Tensor]:
    """Zwraca płaską listę wszystkich tensorów parametrów wymagających gradientu."""
    params: list[torch.Tensor] = []
    for group in param_groups:
        for p in group["params"]:
            if p.requires_grad:
                params.append(p)
    return params


@torch.no_grad()
def params_to_vector(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Spłaszcza listę parametrów do pojedynczego wektora 1D (kopia)."""
    return torch.cat([p.detach().reshape(-1) for p in params]).clone()


@torch.no_grad()
def grads_to_vector(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Spłaszcza gradienty parametrów do wektora 1D (brakujący grad -> zera)."""
    flats = []
    for p in params:
        if p.grad is None:
            flats.append(torch.zeros_like(p).reshape(-1))
        else:
            flats.append(p.grad.detach().reshape(-1))
    return torch.cat(flats).clone()


@torch.no_grad()
def vector_to_params(vec: torch.Tensor, params: Sequence[torch.Tensor]) -> None:
    """Kopiuje wartości z wektora 1D z powrotem do tensorów parametrów in-place."""
    offset = 0
    for p in params:
        numel = p.numel()
        p.copy_(vec[offset : offset + numel].view_as(p))
        offset += numel


@torch.no_grad()
def add_scaled_vector_(
    params: Sequence[torch.Tensor], direction: torch.Tensor, alpha: float
) -> None:
    """Wykonuje in-place: p <- p + alpha * direction dla spłaszczonego wektora kierunku."""
    offset = 0
    for p in params:
        numel = p.numel()
        p.add_(direction[offset : offset + numel].view_as(p), alpha=alpha)
        offset += numel


@torch.no_grad()
def clone_params(params: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    """Tworzy niezależne kopie tensorów parametrów (np. przed backtrackingiem)."""
    return [p.detach().clone() for p in params]


@torch.no_grad()
def restore_params(
    params: Sequence[torch.Tensor], saved: Sequence[torch.Tensor]
) -> None:
    """Przywraca wartości parametrów ze sklonowanej listy in-place."""
    for p, s in zip(params, saved, strict=True):
        p.copy_(s)


@torch.no_grad()
def l1_norm_params(params: Sequence[torch.Tensor]) -> float:
    """Oblicza normę L1 połączonego wektora parametrów ||x||_1."""
    total = 0.0
    for p in params:
        total += float(p.detach().abs().sum().item())
    return total
