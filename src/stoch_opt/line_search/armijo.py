"""Współdzielone strategie przeszukiwania w kierunku (Stochastic Line Search, SLS).

Obejmuje mechanizmy z czterech prac:
- Zhang & Li (2025): monotoniczny backtracking Armijo dla celów złożonych (równ. 3.5 / 3.29).
- Vaswani et al. (2019): Armijo SLS na stałym batchu + reguła resetu (Algorytm 1 i 2).
- Galli, Rauhut & Schmidt (2023): niemonotoniczny warunek Zhang-Hager + krok Polaka +
  resetowanie licznika cofnięć (PoNoS, równ. 2, 4, 5).
- Lapucci & Pucci (2026): uogólniony krok SPS (równ. 7) + niemonotoniczne Armijo (równ. 5).
- Rafati & Marcia (2019): backtracking Wolfe'a z dolnym ograniczeniem kroku (równ. 9a-9b).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from stoch_opt.utils.params import add_scaled_vector_, restore_params


@dataclass
class LineSearchResult:
    """Wynik procedury line search."""

    step_size: float
    new_loss: float
    backtracks: int
    forward_evals: int
    backward_evals: int
    accepted: bool


class ZhangHagerState:
    """Stan referencyjnej wartości straty C_k dla niemonotonicznego warunku Zhang-Hager.

    Równ. (2) z Galli, Rauhut & Schmidt (2023) oraz równ. (5) z Lapucci & Pucci (2026):
        Q_{k+1} = xi * Q_k + 1
        C_tilde_k = (xi * Q_k * C_{k-1} + f_k) / Q_{k+1}
        C_k = max(C_tilde_k, f_k)
    Dla xi = 0 otrzymujemy dokładnie klasyczny warunek monotoniczny (C_k = f_k).
    """

    def __init__(self, xi: float = 0.85) -> None:
        if not (0.0 <= xi <= 1.0):
            raise ValueError("Parametr niemonotoniczności xi musi należeć do [0, 1].")
        self.xi = float(xi)
        self.q: float = 0.0
        self.c_prev: float = 0.0
        self._initialized: bool = False

    def reset(self) -> None:
        self.q = 0.0
        self.c_prev = 0.0
        self._initialized = False

    def reference_value(self, current_loss: float) -> float:
        """Oblicza C_k (nie modyfikując jeszcze c_prev na następny krok; wywołaj `commit`)."""
        if not self._initialized or self.xi == 0.0:
            return float(current_loss)
        q_next = self.xi * self.q + 1.0
        c_tilde = (self.xi * self.q * self.c_prev + current_loss) / q_next
        return max(c_tilde, float(current_loss))

    def update(self, current_loss: float) -> float:
        """Aktualizuje (Q, C) i zwraca referencyjną wartość C_k dla bieżącej iteracji."""
        if not self._initialized:
            self.q = 1.0
            self.c_prev = float(current_loss)
            self._initialized = True
            return float(current_loss)

        if self.xi == 0.0:
            self.q = 1.0
            self.c_prev = float(current_loss)
            return float(current_loss)

        q_next = self.xi * self.q + 1.0
        c_tilde = (self.xi * self.q * self.c_prev + current_loss) / q_next
        c_k = max(c_tilde, float(current_loss))
        self.q = q_next
        self.c_prev = c_k
        return c_k


def polyak_init_step_size(
    loss: float,
    norm_sq: float,
    c_p: float = 0.5,
    eta_max: float = 10.0,
    f_star: float = 0.0,
    eta_min: float = 1e-12,
    eps: float = 1e-12,
) -> float:
    """Wyznacza początkowy krok w duchu Polaka / Generalized SPS:

        eta_{k,0} = min( (f_k - f*) / (c_p * norm_sq), eta_max )

    Stosowane w PoNoS (równ. 4, norm_sq = ||g_k||^2) oraz MBCG-DP (równ. 7, norm_sq = ||d_k||^2).
    """
    gap = float(loss) - float(f_star)
    if norm_sq <= eps or gap <= 0.0:
        return min(eta_max, max(eta_min, 1.0))
    raw = gap / (c_p * norm_sq)
    return float(min(max(raw, eta_min), eta_max))


def vaswani_reset_step_size(
    eta_prev: float,
    eta_max: float = 1.0,
    gamma: float = 2.0,
    batch_size: int = 128,
    dataset_size: int | None = None,
    step: int = 0,
    option: int = 2,
) -> float:
    """Reguła resetu kroku początkowego z Vaswani et al. (2019, Algorytm 2).

    option:
        0: krok nierosnący (zwraca eta_prev)
        1: pełny reset do eta_max
        2: domyślny reset z pracy: min(eta_prev * gamma^(b / N), eta_max)
    """
    if step == 0 or option == 1:
        return float(eta_max)
    if option == 0:
        return float(min(eta_prev, eta_max))
    if option == 2:
        if dataset_size is not None and dataset_size > 0:
            exponent = float(batch_size) / float(dataset_size)
        else:
            # W trybie RL / bez skończonego N przyjmujemy łagodny wykładnik
            exponent = 0.02
        return float(min(eta_prev * (gamma ** exponent), eta_max))
    raise ValueError(f"Nieznana opcja resetu Vaswani: {option}")


@torch.no_grad()
def armijo_backtracking(
    params: Sequence[torch.Tensor],
    saved_params: Sequence[torch.Tensor],
    direction: torch.Tensor,
    eval_loss_fn: Callable[[], float],
    ref_loss: float,
    directional_term: float,
    alpha_init: float,
    c: float = 0.1,
    beta: float = 0.5,
    max_backtracks: int = 20,
    min_step_size: float = 1e-12,
    fallback_step_size: float | None = None,
) -> LineSearchResult:
    """Ogólny backtracking Armijo (monotoniczny dla ref_loss = f_k, niemonotoniczny dla ref_loss = C_k).

    Sprawdza warunek:
        psi(x_k + alpha * d_k) <= ref_loss + c * alpha * directional_term
    gdzie:
        - dla przypadku gładkiego: directional_term = g_k^T d_k (< 0),
        - dla przypadku proksymalnego (Zhang & Li równ. 3.5):
          directional_term = g_k^T (z_k - x_k) + h(z_k) - h(x_k) (< 0).

    Po zakończeniu parametry `params` pozostają ustawione w zaakceptowanym punkcie x_{k+1}.
    """
    alpha = float(alpha_init)
    fwd_evals = 0
    last_loss = ref_loss

    for bt in range(max_backtracks + 1):
        restore_params(params, saved_params)
        add_scaled_vector_(params, direction, alpha)
        trial_loss = float(eval_loss_fn())
        fwd_evals += 1
        last_loss = trial_loss

        if math.isfinite(trial_loss) and trial_loss <= ref_loss + c * alpha * directional_term:
            return LineSearchResult(
                step_size=alpha,
                new_loss=trial_loss,
                backtracks=bt,
                forward_evals=fwd_evals,
                backward_evals=0,
                accepted=True,
            )

        next_alpha = alpha * beta
        if next_alpha < min_step_size:
            break
        alpha = next_alpha

    # Jeśli backtracking przekroczył limit prób: bezpieczny krok zapasowy lub ostatni mały krok
    if fallback_step_size is not None:
        alpha = float(fallback_step_size)
        restore_params(params, saved_params)
        add_scaled_vector_(params, direction, alpha)
        last_loss = float(eval_loss_fn())
        fwd_evals += 1

    return LineSearchResult(
        step_size=alpha,
        new_loss=last_loss,
        backtracks=max_backtracks,
        forward_evals=fwd_evals,
        backward_evals=0,
        accepted=False,
    )


def wolfe_backtracking(
    params: Sequence[torch.Tensor],
    saved_params: Sequence[torch.Tensor],
    direction: torch.Tensor,
    eval_loss_and_grad_fn: Callable[[], tuple[float, torch.Tensor]],
    loss_0: float,
    dir_deriv_0: float,
    alpha_init: float = 1.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    beta: float = 0.5,
    alpha_min: float = 0.1,
    max_backtracks: int = 10,
) -> tuple[LineSearchResult, torch.Tensor | None]:
    """Backtracking sprawdzający słabe warunki Wolfe'a z dolną podłogą alpha_min (Rafati & Marcia 2019).

    Warunki (równ. 9a-9b):
        L(w + alpha * p) <= L(w) + c1 * alpha * (g^T p)
        g(w + alpha * p)^T p >= c2 * (g^T p)
    """
    alpha = float(alpha_init)
    fwd_evals = 0
    bwd_evals = 0
    last_loss = loss_0
    last_grad: torch.Tensor | None = None

    for bt in range(max_backtracks + 1):
        with torch.no_grad():
            restore_params(params, saved_params)
            add_scaled_vector_(params, direction, alpha)

        trial_loss, trial_grad = eval_loss_and_grad_fn()
        fwd_evals += 1
        bwd_evals += 1
        last_loss = float(trial_loss)
        last_grad = trial_grad

        armijo_ok = (
            math.isfinite(last_loss)
            and last_loss <= loss_0 + c1 * alpha * dir_deriv_0
        )
        curv_ok = float(torch.dot(trial_grad, direction).item()) >= c2 * dir_deriv_0

        if armijo_ok and curv_ok:
            return (
                LineSearchResult(
                    step_size=alpha,
                    new_loss=last_loss,
                    backtracks=bt,
                    forward_evals=fwd_evals,
                    backward_evals=bwd_evals,
                    accepted=True,
                ),
                last_grad,
            )

        if alpha <= alpha_min:
            break
        alpha = max(alpha * beta, alpha_min)

    return (
        LineSearchResult(
            step_size=alpha,
            new_loss=last_loss,
            backtracks=fwd_evals - 1,
            forward_evals=fwd_evals,
            backward_evals=bwd_evals,
            accepted=False,
        ),
        last_grad,
    )
