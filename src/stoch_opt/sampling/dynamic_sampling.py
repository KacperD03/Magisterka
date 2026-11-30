"""Dynamiczne próbkowanie (Dynamic Sampling) wg Zhang & Li (2025, sekcja 3.1).

Obsługuje zarówno tryb skończonego zbioru danych N (równ. 3.3, 3.11-3.12), jak i tryb
strumieniowy / RL (N -> inf z górnym limitem N_max), gdzie czynnik korekcji populacji
skończonej (N - N_k) / (N - 1) dąży do 1.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import torch
from torch import nn

ScheduleKind = Literal["polynomial", "geometric", "hybrid"]


class EpsilonSchedule:
    """Harmonogram tolerancji wariancji eps_k -> 0 z Zhang & Li (2025, równ. 3.13-3.14, sekcja 5.2)."""

    def __init__(
        self,
        kind: ScheduleKind = "hybrid",
        c: float = 100.0,
        kappa: float = 0.001,
        decay: float = 0.999,
        min_eps: float = 1e-12,
    ) -> None:
        self.kind = kind
        self.c = float(c)
        self.kappa = float(kappa)
        self.decay = float(decay)
        self.min_eps = float(min_eps)

    def __call__(self, step: int) -> float:
        k = max(int(step), 1)
        if self.kind == "polynomial":
            # Równ. (3.13): eps_k = C / k^{1 + kappa}
            val = self.c / (k ** (1.0 + self.kappa))
        elif self.kind == "geometric":
            # Równ. (3.14): eps_k = C * decay^k (dla decay = 1 / (1 + kappa))
            val = self.c * (self.decay ** step)
        elif self.kind == "hybrid":
            # Sekcja 5.2 (MNIST): max{C * decay^k, C / k^{1 + kappa}}
            poly = self.c / (k ** (1.0 + self.kappa))
            geom = self.c * (self.decay ** step)
            val = max(poly, geom)
        else:
            raise ValueError(f"Nieznany typ harmonogramu epsilon: {self.kind}")
        return max(val, self.min_eps)


class DynamicBatchController:
    """Sterownik dynamicznego rozmiaru paczki N_k (Algorithm 1, równ. 3.3 i 3.11-3.12).

    Umożliwia wyznaczanie wariancji S_k zarówno z gradientów per-sample (dokładny wzór 3.11),
    jak i z mikro-paczek (grupowana estymacja dla większych CNN / RL).
    """

    def __init__(
        self,
        initial_batch_size: int = 64,
        dataset_size: int | None = None,
        max_batch_size: int | None = None,
        eps_schedule: EpsilonSchedule | None = None,
        growth_cap_factor: float | None = 4.0,
    ) -> None:
        if initial_batch_size < 2:
            raise ValueError("initial_batch_size musi wynosić co najmniej 2 (mianownik N_k - 1).")
        self.batch_size = int(initial_batch_size)
        self.dataset_size = None if dataset_size is None else int(dataset_size)
        if max_batch_size is not None:
            self.max_batch_size = int(max_batch_size)
        elif self.dataset_size is not None:
            self.max_batch_size = self.dataset_size
        else:
            self.max_batch_size = max(initial_batch_size * 16, 1024)
        self.eps_schedule = eps_schedule or EpsilonSchedule()
        self.growth_cap_factor = growth_cap_factor
        self.step_count = 0

    @staticmethod
    @torch.no_grad()
    def sample_variance(preconditioned_grads: torch.Tensor) -> float:
        """Oblicza S_k zgodnie z równ. (3.11):

            S_k = (1 / (M - 1)) * sum_{i=1}^M || B_k^{-1} grad_i - B_k^{-1} g_k ||^2

        Parametry:
            preconditioned_grads: tensor o kształcie (M, d), gdzie każdy wiersz to H_k @ grad_i.
        """
        m = preconditioned_grads.shape[0]
        if m < 2:
            return 0.0
        mean_dir = preconditioned_grads.mean(dim=0, keepdim=True)
        diffs = preconditioned_grads - mean_dir
        sq_norms = (diffs * diffs).sum(dim=1)
        return float(sq_norms.sum().item() / (m - 1))

    def check_and_update(
        self,
        sample_var: float,
        current_batch_size: int | None = None,
        step: int | None = None,
    ) -> tuple[bool, int, float]:
        """Sprawdza warunek (3.3) / (3.12) i ewentualnie zwiększa rozmiar paczki N_k.

        Zwraca:
            (is_valid, new_batch_size, eps_k)
        """
        k = self.step_count if step is None else step
        self.step_count = k + 1
        nk = self.batch_size if current_batch_size is None else int(current_batch_size)
        eps_k = self.eps_schedule(k)

        if nk >= self.max_batch_size:
            self.batch_size = self.max_batch_size
            return True, self.batch_size, eps_k

        if self.dataset_size is not None and self.dataset_size > 1:
            n = self.dataset_size
            fpc = max(n - nk, 0) / (n - 1)
            lhs = sample_var * fpc / max(nk, 1)
            if lhs <= eps_k:
                self.batch_size = nk
                return True, nk, eps_k

            ratio = sample_var / eps_k
            proposed = math.ceil(ratio * n / max(n - 1.0 + ratio, 1e-12))
            new_nk = min(self.max_batch_size, n, max(proposed, nk + 1))
        else:
            # Granica N -> inf (np. środowisko RL lub strumień danych)
            lhs = sample_var / max(nk, 1)
            if lhs <= eps_k:
                self.batch_size = nk
                return True, nk, eps_k

            proposed = math.ceil(sample_var / eps_k)
            new_nk = min(self.max_batch_size, max(proposed, nk + 1))

        if self.growth_cap_factor is not None:
            capped = max(nk + 1, math.ceil(nk * self.growth_cap_factor))
            new_nk = min(new_nk, capped, self.max_batch_size)

        self.batch_size = new_nk
        return False, new_nk, eps_k


def compute_per_sample_grads(
    model: nn.Module,
    loss_fn_per_sample: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Wyznacza macierz spłaszczonych gradientów per-sample o kształcie (M, d).

    Używa wektoryzacji `torch.func.vmap` + `grad` + `functional_call` (PyTorch 2.x).
    Dla dużych paczek parametr `max_samples` pozwala oszacować S_k na losowej podpróbce
    bez narzutu pamięciowego O(N_k * d). W razie niekompatybilności warstwy z vmap
    (np. niestandardowe operacje in-place) automatycznie przechodzi na bezpieczną pętlę.
    """
    n_batch = inputs.shape[0]
    if max_samples is not None and n_batch > max_samples:
        idx = torch.randperm(n_batch, device=inputs.device)[:max_samples]
        inputs = inputs[idx]
        targets = targets[idx]
        n_batch = max_samples

    named_params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    params_dict = dict(named_params)
    buffers_dict = dict(model.named_buffers())
    param_keys = [k for k, _ in named_params]

    try:
        from torch.func import functional_call, grad, vmap

        def single_loss(p_dict: dict[str, torch.Tensor], x_i: torch.Tensor, y_i: torch.Tensor) -> torch.Tensor:
            out = functional_call(model, (p_dict, buffers_dict), (x_i.unsqueeze(0),))
            loss_i = loss_fn_per_sample(out, y_i.unsqueeze(0))
            return loss_i.reshape(())

        per_sample_dict = vmap(grad(single_loss), in_dims=(None, 0, 0))(params_dict, inputs, targets)
        flats = [per_sample_dict[k].detach().reshape(n_batch, -1) for k in param_keys]
        return torch.cat(flats, dim=1)
    except (RuntimeError, ValueError, TypeError, NotImplementedError):
        # Bezpieczny fallback (pętla po próbkach)
        trainable = [p for _, p in named_params]
        rows: list[torch.Tensor] = []
        for i in range(n_batch):
            model.zero_grad(set_to_none=True)
            out = model(inputs[i : i + 1])
            loss_i = loss_fn_per_sample(out, targets[i : i + 1]).mean()
            grads = torch.autograd.grad(loss_i, trainable, allow_unused=True)
            flat = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                    for p, g in zip(trainable, grads, strict=True)
                ]
            )
            rows.append(flat)
        model.zero_grad(set_to_none=True)
        return torch.stack(rows, dim=0)
