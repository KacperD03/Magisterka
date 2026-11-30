"""Implementacja SCG (Scaled Conjugate Gradient: SCGAdam, SCGAMSGrad, SCGRMSProp).

Źródło:
    Naoki Sato, Koshiro Izumi, Hideaki Iiduka (2024),
    "Scaled Conjugate Gradient Method for Nonconvex Optimization in Deep Neural Networks",
    Journal of Machine Learning Research (JMLR) 25(395):1-37.

Kluczowe wzory z Algorithm 1 (str. 3) oraz równań (2), (8), (9):
    1. Skalowany kierunek sprzężony (równ. 2, uwaga na jawny znak MINUS):
           G_n = (1 + gamma_n) * g_n - delta_n * G_{n-1}
    2. Pierwszy moment i korekcja obciążenia:
           m_n = beta_n * m_{n-1} + (1 - beta_n) * G_n
           m_hat_n = m_n / (1 - zeta^{n+1})
    3. Diagonalny preconditioner (z drugiego momentu kwadratu G_n, NIE surowego g_n!):
           v_n = theta * v_{n-1} + (1 - theta) * (G_n * G_n)
       - wariant `adam` (SCGAdam, równ. 8):
           v_bar_n = v_n / (1 - theta^{n+1}),  v_hat_n = max(v_hat_{n-1}, v_bar_n)
       - wariant `amsgrad` (SCGAMSGrad, równ. 9, zeta = 0):
           v_hat_n = max(v_hat_{n-1}, v_n)
       - wariant `rmsprop` (SCGRMSProp, lekka wariacja do RL, beta = 0, zeta = 0):
           v_hat_n = v_n
    4. Aktualizacja:
           x_{n+1} = x_n - alpha_n * m_hat_n / (sqrt(v_hat_n) + eps)
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Literal

import torch
from torch.optim import Optimizer

from stoch_opt.utils.metrics import StepStats

SCGVariant = Literal["adam", "amsgrad", "rmsprop"]
SCGSchedule = Literal["constant", "diminishing"]


class SCG(Optimizer):
    """Scaled Conjugate Gradient (Sato, Izumi & Iiduka, JMLR 2024)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        beta: float = 0.9,
        theta: float = 0.999,
        gamma: float = 0.1,
        delta: float = 1e-2,
        zeta: float | None = None,
        variant: SCGVariant = "adam",
        schedule: SCGSchedule = "constant",
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr musi być > 0, otrzymano {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"beta musi należeć do [0, 1), otrzymano {beta}")
        if not (0.0 <= theta < 1.0):
            raise ValueError(f"theta musi należeć do [0, 1), otrzymano {theta}")
        if gamma < 0.0:
            raise ValueError(f"gamma musi być >= 0, otrzymano {gamma}")
        if not (0.0 <= delta <= 0.5):
            raise ValueError(f"delta musi należeć do [0, 0.5] (Algorithm 1), otrzymano {delta}")
        if variant not in ("adam", "amsgrad", "rmsprop"):
            raise ValueError(f"Nieznany wariant SCG: {variant}")
        if schedule not in ("constant", "diminishing"):
            raise ValueError(f"Nieznany harmonogram SCG: {schedule}")

        if zeta is None:
            zeta_val = beta if variant == "adam" else 0.0
        else:
            zeta_val = float(zeta)
        if not (0.0 <= zeta_val < 1.0):
            raise ValueError(f"zeta musi należeć do [0, 1), otrzymano {zeta_val}")

        effective_beta = 0.0 if variant == "rmsprop" else float(beta)
        defaults = {
            "lr": float(lr),
            "beta": effective_beta,
            "theta": float(theta),
            "gamma": float(gamma),
            "delta": float(delta),
            "zeta": zeta_val,
            "variant": variant,
            "schedule": schedule,
            "weight_decay": float(weight_decay),
            "decoupled_weight_decay": bool(decoupled_weight_decay),
            "eps": float(eps),
        }
        super().__init__(params, defaults)
        self.last_stats: StepStats = StepStats()

    @torch.no_grad()
    def step(self, closure=None):
        """Wykonuje pojedynczy krok SCG (1x forward + 1x backward, koszt identyczny jak Adam)."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        last_alpha = 0.0

        for group in self.param_groups:
            lr = group["lr"]
            beta0 = group["beta"]
            theta = group["theta"]
            gamma0 = group["gamma"]
            delta0 = group["delta"]
            zeta = group["zeta"]
            variant = group["variant"]
            schedule = group["schedule"]
            wd = group["weight_decay"]
            decoupled_wd = group["decoupled_weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SCG nie obsługuje gradientów rzadkich (sparse).")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["G_prev"] = torch.zeros_like(p)
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["v_hat"] = torch.zeros_like(p)

                state["step"] += 1
                n1 = state["step"]  # 1-indeksowane: n + 1 w zapisie artykułu

                if schedule == "diminishing":
                    # Sekcja A.5: alpha_n = lr / sqrt(n+1), beta_n, gamma_n, delta_n zanikające
                    alpha_n = lr / math.sqrt(n1)
                    decay_pow = 0.5 ** n1
                    beta_n = beta0 * decay_pow
                    gamma_n = gamma0 * decay_pow
                    delta_n = delta0 * decay_pow
                else:
                    alpha_n = lr
                    beta_n = beta0
                    gamma_n = gamma0
                    delta_n = delta0

                last_alpha = alpha_n

                if wd != 0.0:
                    if decoupled_wd:
                        p.mul_(1.0 - alpha_n * wd)
                    else:
                        grad = grad.add(p, alpha=wd)

                # Równ. (2): G_n = (1 + gamma_n) * grad - delta_n * G_{n-1}
                g_prev: torch.Tensor = state["G_prev"]
                g_scg = grad.mul(1.0 + gamma_n).sub(g_prev, alpha=delta_n)
                g_prev.copy_(g_scg)

                # Pierwszy moment (Algorithm 1, linie 4-5)
                m: torch.Tensor = state["m"]
                m.mul_(beta_n).add_(g_scg, alpha=1.0 - beta_n)
                bias_corr_m = 1.0 - (zeta ** n1) if zeta > 0.0 else 1.0
                m_hat = m / bias_corr_m

                # Drugi moment z G_n^2 (równ. 8 i 9)
                v: torch.Tensor = state["v"]
                v.mul_(theta).addcmul_(g_scg, g_scg, value=1.0 - theta)

                v_hat: torch.Tensor = state["v_hat"]
                if variant == "adam":
                    # Równ. (8): korekcja obciążenia przed monotonicznym maksimum
                    v_bar = v / (1.0 - theta ** n1)
                    torch.maximum(v_hat, v_bar, out=v_hat)
                    denom = v_hat.sqrt().add_(eps)
                elif variant == "amsgrad":
                    # Równ. (9): monotoniczne maksimum bez korekcji v_n
                    torch.maximum(v_hat, v, out=v_hat)
                    denom = v_hat.sqrt().add_(eps)
                else:  # rmsprop
                    denom = v.sqrt().add_(eps)

                p.addcdiv_(m_hat, denom, value=-alpha_n)

        self.last_stats = StepStats(
            step_size=last_alpha,
            backtracks=0,
            forward_evals=1,
            backward_evals=1,
        )
        return loss
