"""Implementacja mL-BFGS (Momentum-based Block-wise L-BFGS).

Źródło:
    Yue Niu, Zalan Fabian, Sunwoo Lee, Mahdi Soltanolkotabi, Salman Avestimehr (2023),
    "mL-BFGS: A Momentum-based L-BFGS for Distributed Large-Scale Neural Network Optimization",
    Transactions on Machine Learning Research (TMLR), July 2023.

Kluczowe mechanizmy:
    - Algorithm 1 (str. 6): blokowo-diagonalne przybliżenie hesjanu po `param_groups`,
      wygładzanie parametrów i gradientów wykładniczą średnią kroczącą (EMA, równ. 5),
      rozgrzewka SGD przez 2*T kroków, okresowa aktualizacja par (s_k, y_k) co T kroków
      (z zapisem migawki już w kroku t = T) oraz adaptacyjne tłumienie krzywizny (równ. 7).
    - Algorithm 2 (Appendix A.1, str. 13): dwupętlowa rekurencja HVP dla każdego bloku.
    - Opcjonalny pęd pierwszego rzędu (`momentum`) i `weight_decay` (zgodnie z Tabelami 5-6).
    - Zero dodatkowych przebiegów forward/backward — standardowy interfejs `optimizer.step()`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import torch
from torch import nn
from torch.optim import Optimizer

from stoch_opt.utils.metrics import StepStats
from stoch_opt.utils.params import grads_to_vector, params_to_vector, vector_to_params


def make_block_param_groups(
    model: nn.Module, num_blocks: int = 1, **group_kwargs
) -> list[dict]:
    """Dzieli trenowalne parametry modelu na `num_blocks` bloków diagonalnych dla mL-BFGS."""
    params = [p for p in model.parameters() if p.requires_grad]
    if num_blocks <= 1 or len(params) <= 1:
        return [{"params": params, **group_kwargs}]

    num_blocks = min(int(num_blocks), len(params))
    # Równomierny podział pod względem liczby parametrów (zachowując kolejność warstw)
    total_numel = sum(p.numel() for p in params)
    target = total_numel / num_blocks

    groups: list[dict] = []
    cur_params: list[torch.Tensor] = []
    cur_count = 0
    for idx, p in enumerate(params):
        remaining_params = len(params) - idx
        remaining_blocks = num_blocks - len(groups)
        cur_params.append(p)
        cur_count += p.numel()
        if (
            remaining_blocks > 1
            and (cur_count >= target or remaining_params == remaining_blocks)
        ):
            groups.append({"params": cur_params, **group_kwargs})
            cur_params = []
            cur_count = 0
    if cur_params:
        groups.append({"params": cur_params, **group_kwargs})
    return groups


class mLBFGS(Optimizer):
    """Momentum-based Block-wise L-BFGS (Niu et al., TMLR 2023)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict],
        lr: float = 0.1,
        beta: float = 0.999,
        update_freq: int = 50,
        history_size: int = 10,
        sigma_l: float = 0.01,
        sigma_h: float = 1.5,
        tau_0: float = 0.99,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        max_step_norm: float | None = None,
        eps: float = 1e-12,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr musi być > 0, otrzymano {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"beta (EMA hesjanu) musi należeć do [0, 1), otrzymano {beta}")
        if update_freq < 1:
            raise ValueError(f"update_freq (T) musi być >= 1, otrzymano {update_freq}")
        if history_size < 1:
            raise ValueError(f"history_size (M) musi być >= 1, otrzymano {history_size}")
        if not (0.0 < sigma_l < 1.0 < sigma_h):
            raise ValueError(f"Wymagane 0 < sigma_l < 1 < sigma_h, otrzymano ({sigma_l}, {sigma_h})")
        if not (0.0 < tau_0 <= 1.0):
            raise ValueError(f"tau_0 musi należeć do (0, 1], otrzymano {tau_0}")

        defaults = {
            "lr": float(lr),
            "beta": float(beta),
            "update_freq": int(update_freq),
            "history_size": int(history_size),
            "sigma_l": float(sigma_l),
            "sigma_h": float(sigma_h),
            "tau_0": float(tau_0),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "max_step_norm": max_step_norm,
            "eps": float(eps),
        }
        super().__init__(params, defaults)

        # Stan per blok (param_group)
        self._block_states: list[dict] = [
            self._init_block_state(group["history_size"]) for group in self.param_groups
        ]
        self.last_stats: StepStats = StepStats()

    @staticmethod
    def _init_block_state(history_size: int) -> dict:
        return {
            "step": 0,
            "m_theta": None,
            "m_g": None,
            "prev_m_theta": None,
            "prev_m_g": None,
            "s_buf": deque(maxlen=history_size),
            "y_buf": deque(maxlen=history_size),
            "velocity": None,
        }

    def reset_curvature(self) -> None:
        """Czyści bufory historii L-BFGS i migawki EMA we wszystkich blokach (np. w RL)."""
        for idx, group in enumerate(self.param_groups):
            self._block_states[idx] = self._init_block_state(group["history_size"])

    @staticmethod
    @torch.no_grad()
    def _two_loop_hvp(
        g: torch.Tensor,
        s_buf: deque[torch.Tensor],
        y_buf: deque[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        """Algorithm 2 (Appendix A.1, str. 13): zwraca H_hat_k @ g."""
        m = len(s_buf)
        if m == 0:
            return g.clone()

        s_list = list(s_buf)
        y_list = list(y_buf)
        rhos = [max(float(torch.dot(s_list[i], y_list[i]).item()), eps) for i in range(m)]
        alphas = [0.0] * m

        q = g.clone()
        # Pętla wstecz: od najnowszego (m-1) do najstarszego (0)
        for i in range(m - 1, -1, -1):
            alpha_i = float(torch.dot(s_list[i], q).item()) / rhos[i]
            alphas[i] = alpha_i
            q.add_(y_list[i], alpha=-alpha_i)

        # Skalowanie bazowe H_0 = (s_{m-1}^T y_{m-1} / y_{m-1}^T y_{m-1}) I
        yy_last = max(float(torch.dot(y_list[-1], y_list[-1]).item()), eps)
        gamma = rhos[-1] / yy_last
        q.mul_(gamma)

        # Pętla w przód: od najstarszego (0) do najnowszego (m-1)
        for i in range(m):
            beta_i = float(torch.dot(y_list[i], q).item()) / rhos[i]
            q.add_(s_list[i], alpha=alphas[i] - beta_i)

        return q

    @staticmethod
    @torch.no_grad()
    def _adaptive_damping(
        s_k: torch.Tensor,
        y_k: torch.Tensor,
        sigma_l: float,
        sigma_h: float,
        tau_0: float,
        eps: float,
    ) -> torch.Tensor | None:
        """Adaptacyjne tłumienie krzywizny (równ. 7, str. 6-7), gwarantujące sigma_l <= mu_hat <= sigma_h."""
        ss = float(torch.dot(s_k, s_k).item())
        if ss <= eps:
            return None

        sy = float(torch.dot(s_k, y_k).item())
        mu = sy / ss

        if mu <= sigma_l:
            tau = min((1.0 - sigma_l) / max(1.0 - mu, eps), tau_0)
        elif mu >= sigma_h:
            tau = min((sigma_h - 1.0) / max(mu - 1.0, eps), tau_0)
        else:
            tau = tau_0

        y_hat = tau * y_k + (1.0 - tau) * s_k
        if not torch.isfinite(y_hat).all():
            return None
        if float(torch.dot(s_k, y_hat).item()) <= eps:
            return None
        return y_hat

    @torch.no_grad()
    def step(self, closure=None):
        """Wykonuje pojedynczy krok mL-BFGS (Algorithm 1, 1x forward + 1x backward)."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        any_curv_updated = False
        used_lr = 0.0

        for group, bstate in zip(self.param_groups, self._block_states, strict=True):
            block_params = [p for p in group["params"] if p.requires_grad]
            if not block_params:
                continue

            lr = group["lr"]
            used_lr = lr
            beta = group["beta"]
            freq = group["update_freq"]
            wd = group["weight_decay"]
            mom = group["momentum"]
            eps = group["eps"]

            theta = params_to_vector(block_params)
            g = grads_to_vector(block_params)
            if wd != 0.0:
                g = g + wd * theta

            bstate["step"] += 1
            t = bstate["step"]

            # 1. Aktualizacja buforów EMA (równ. 5)
            if bstate["m_theta"] is None:
                bstate["m_theta"] = theta.clone()
                bstate["m_g"] = g.clone()
            else:
                bstate["m_theta"].mul_(beta).add_(theta, alpha=1.0 - beta)
                bstate["m_g"].mul_(beta).add_(g, alpha=1.0 - beta)

            # 2. Wyznaczenie kierunku aktualizacji (warmup t <= 2T: SGD; potem HVP L-BFGS)
            if t <= 2 * freq or len(bstate["s_buf"]) == 0:
                step_dir = g
            else:
                step_dir = self._two_loop_hvp(g, bstate["s_buf"], bstate["y_buf"], eps=eps)
                # Zabezpieczenie: kierunek musi być spadkowy (g^T step_dir > 0)
                if float(torch.dot(g, step_dir).item()) <= 0.0 or not torch.isfinite(step_dir).all():
                    step_dir = g

            if mom != 0.0:
                if bstate["velocity"] is None:
                    bstate["velocity"] = step_dir.clone()
                else:
                    bstate["velocity"].mul_(mom).add_(step_dir)
                step_dir = bstate["velocity"]

            max_norm = group["max_step_norm"]
            if max_norm is not None:
                nrm = float(torch.linalg.norm(step_dir).item())
                if nrm > max_norm:
                    step_dir = step_dir * (max_norm / (nrm + eps))

            # Aktualizacja parametrów bloku
            theta_next = theta - lr * step_dir
            vector_to_params(theta_next, block_params)

            # 3. Okresowa aktualizacja par krzywizny (t mod T == 0)
            if t % freq == 0:
                if t > freq and bstate["prev_m_theta"] is not None:
                    s_k = bstate["m_theta"] - bstate["prev_m_theta"]
                    y_k = bstate["m_g"] - bstate["prev_m_g"]
                    y_hat = self._adaptive_damping(
                        s_k=s_k,
                        y_k=y_k,
                        sigma_l=group["sigma_l"],
                        sigma_h=group["sigma_h"],
                        tau_0=group["tau_0"],
                        eps=eps,
                    )
                    if y_hat is not None:
                        bstate["s_buf"].append(s_k.detach().clone())
                        bstate["y_buf"].append(y_hat.detach().clone())
                        any_curv_updated = True
                # Zapisujemy migawkę w t = T, 2T, 3T, ...
                bstate["prev_m_theta"] = bstate["m_theta"].detach().clone()
                bstate["prev_m_g"] = bstate["m_g"].detach().clone()

        self.last_stats = StepStats(
            step_size=used_lr,
            backtracks=0,
            forward_evals=1,
            backward_evals=1,
            curvature_updated=any_curv_updated,
            extra={
                "history_lens": [len(bs["s_buf"]) for bs in self._block_states],
                "step": self._block_states[0]["step"] if self._block_states else 0,
            },
        )
        return loss
