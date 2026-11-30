"""Implementacja Multi-Batch L-BFGS z ostrożnym pomijaniem krzywizny (DQN / RL blueprint).

Źródła:
    1. Jacob Rafati, Roummel F. Marcia (2019),
       "Deep Reinforcement Learning via L-BFGS Optimization", arXiv:1811.02693v2
       (Algorithm 1: dwupętlowa rekurencja L-BFGS z poprawioną kolejnością indeksów
       drugiej pętli; Algorithm 2: Multi-Batch L-BFGS z nakładką O_k i warunkami Wolfe'a).
    2. Albert S. Berahas, Martin Takáč (2020),
       "A Robust Multi-Batch L-BFGS Method for Machine Learning", OMS 35(1):191-219.

Cechy kluczowe:
    - Brak rosnącego batcha N_k: używa nakładki paczek J_k = O_{k-1} U O_k, składając
      gradient g_k^(J_k) = 0.5 * g_k^(O_k) + 0.5 * g_k^(O_{k-1}) z buforowanego
      gradientu g_k^(O_{k-1}) wyliczonego w poprzednim kroku.
    - Ostrożna aktualizacja krzywizny (cautious skipping): dodajemy (s_k, y_k) tylko gdy
      s_k^T y_k > curv_eps * ||s_k|| * ||y_k||, co chroni dodatnią określoność B_k.
    - Line search Armijo lub Wolfe'a z dolną podłogą `alpha_min` (domyślnie 0.1 jak w pracy).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from typing import Literal

import torch
from torch.optim import Optimizer

from stoch_opt.line_search.armijo import armijo_backtracking, wolfe_backtracking
from stoch_opt.utils.metrics import StepStats
from stoch_opt.utils.params import (
    add_scaled_vector_,
    clone_params,
    collect_params,
    grads_to_vector,
    params_to_vector,
)

LineSearchMode = Literal["armijo", "wolfe", "none"]


class MultiBatchLBFGS(Optimizer):
    """Multi-Batch L-BFGS z nakładką O_k i ostrożnym pomijaniem (Rafati & Marcia 2019; Berahas & Takáč 2020)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1.0,
        history_size: int = 20,
        line_search: LineSearchMode = "armijo",
        c1: float = 1e-4,
        c2: float = 0.9,
        beta: float = 0.5,
        alpha_min: float = 0.1,
        max_backtracks: int = 10,
        curv_eps: float = 1e-4,
        max_step_norm: float | None = None,
        eps: float = 1e-12,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr musi być > 0, otrzymano {lr}")
        if history_size < 1:
            raise ValueError(f"history_size musi być >= 1, otrzymano {history_size}")
        if line_search not in ("armijo", "wolfe", "none"):
            raise ValueError(f"Nieznany tryb line_search: {line_search}")

        defaults = {
            "lr": float(lr),
            "history_size": int(history_size),
            "line_search": line_search,
            "c1": float(c1),
            "c2": float(c2),
            "beta": float(beta),
            "alpha_min": float(alpha_min),
            "max_backtracks": int(max_backtracks),
            "curv_eps": float(curv_eps),
            "max_step_norm": max_step_norm,
            "eps": float(eps),
        }
        super().__init__(params, defaults)

        self._params = collect_params(self.param_groups)
        self._s_history: deque[torch.Tensor] = deque(maxlen=history_size)
        self._y_history: deque[torch.Tensor] = deque(maxlen=history_size)
        self._rho_history: deque[float] = deque(maxlen=history_size)
        self._cached_prev_overlap_grad: torch.Tensor | None = None
        self.last_stats: StepStats = StepStats()

    def reset_curvature(self) -> None:
        """Czyści historię L-BFGS oraz zbuforowany gradient nakładki (np. po synchronizacji celu DQN)."""
        self._s_history.clear()
        self._y_history.clear()
        self._rho_history.clear()
        self._cached_prev_overlap_grad = None

    @torch.no_grad()
    def _two_loop_direction(self, grad: torch.Tensor) -> torch.Tensor:
        """Algorithm 1 (poprawiona kolejność drugiej pętli: od najstarszego do najnowszego)."""
        m = len(self._s_history)
        if m == 0:
            return -grad

        s_list = list(self._s_history)
        y_list = list(self._y_history)
        rho_list = list(self._rho_history)
        alphas = [0.0] * m

        q = grad.clone()
        for i in range(m - 1, -1, -1):
            a_i = rho_list[i] * float(torch.dot(s_list[i], q).item())
            alphas[i] = a_i
            q.add_(y_list[i], alpha=-a_i)

        sy_last = float(torch.dot(s_list[-1], y_list[-1]).item())
        yy_last = max(float(torch.dot(y_list[-1], y_list[-1]).item()), self.defaults["eps"])
        gamma = sy_last / yy_last
        r = gamma * q

        for i in range(m):
            b_i = rho_list[i] * float(torch.dot(y_list[i], r).item())
            r.add_(s_list[i], alpha=alphas[i] - b_i)

        return -r

    @torch.no_grad()
    def _cautious_update(self, s_k: torch.Tensor, y_k: torch.Tensor) -> bool:
        """Ostrożne dodanie pary (s_k, y_k) wyłącznie przy wystarczająco dodatniej krzywiźnie."""
        eps = self.defaults["eps"]
        s_norm = float(torch.linalg.norm(s_k).item())
        y_norm = float(torch.linalg.norm(y_k).item())
        if s_norm <= eps or y_norm <= eps:
            return False
        sy = float(torch.dot(s_k, y_k).item())
        if sy <= self.defaults["curv_eps"] * s_norm * y_norm:
            return False
        if not torch.isfinite(y_k).all():
            return False
        self._s_history.append(s_k.detach().clone())
        self._y_history.append(y_k.detach().clone())
        self._rho_history.append(1.0 / sy)
        return True

    def step(
        self,
        closure: Callable[[], torch.Tensor],
        eval_loss_closure: Callable[[], torch.Tensor] | None = None,
        use_cached_overlap: bool = True,
    ) -> torch.Tensor:
        """Wykonuje krok Multi-Batch L-BFGS na paczce O_k.

        Parametry:
            closure: oblicza stratę i gradient na bieżącej paczce O_k (w DQN z zamrożonym celem!).
            eval_loss_closure: opcjonalna lekka funkcja (tylko forward) do backtrackingu Armijo.
            use_cached_overlap: jeśli True i dostępny jest gradient g_k^(O_{k-1}) z poprzedniego kroku,
                składa gradient g_k^(J_k) = 0.5 * g_k^(O_k) + 0.5 * g_k^(O_{k-1}) (równ. 14).
        """
        if closure is None:
            raise RuntimeError("MultiBatchLBFGS wymaga funkcji `closure`.")

        cfg = self.defaults
        with torch.enable_grad():
            loss_t = closure()
        loss_0 = float(loss_t.detach().item())
        g_ok = grads_to_vector(self._params)
        w_k = params_to_vector(self._params)

        fwd_evals = 1
        bwd_evals = 1

        with torch.no_grad():
            if use_cached_overlap and self._cached_prev_overlap_grad is not None:
                g_jk = 0.5 * g_ok + 0.5 * self._cached_prev_overlap_grad
            else:
                g_jk = g_ok

            p_k = self._two_loop_direction(g_jk)
            restarted = False
            # Kierunek musi być spadkowy dla g_ok (i g_jk)
            if float(torch.dot(p_k, g_ok).item()) >= -cfg["eps"] or not torch.isfinite(p_k).all():
                p_k = -g_jk
                if float(torch.dot(p_k, g_ok).item()) >= -cfg["eps"]:
                    p_k = -g_ok
                restarted = True

            if cfg["max_step_norm"] is not None:
                nrm = float(torch.linalg.norm(p_k).item())
                if nrm > cfg["max_step_norm"]:
                    p_k = p_k * (cfg["max_step_norm"] / (nrm + cfg["eps"]))

            dir_deriv = float(torch.dot(g_ok, p_k).item())

        saved = clone_params(self._params)
        ls_mode = cfg["line_search"]
        backtracks = 0
        g_next_ok: torch.Tensor | None = None

        if ls_mode == "wolfe" and dir_deriv < -cfg["eps"]:

            def eval_lg() -> tuple[float, torch.Tensor]:
                with torch.enable_grad():
                    lt = closure()
                return float(lt.detach().item()), grads_to_vector(self._params)

            ls, g_next_ok = wolfe_backtracking(
                params=self._params,
                saved_params=saved,
                direction=p_k,
                eval_loss_and_grad_fn=eval_lg,
                loss_0=loss_0,
                dir_deriv_0=dir_deriv,
                alpha_init=cfg["lr"],
                c1=cfg["c1"],
                c2=cfg["c2"],
                beta=cfg["beta"],
                alpha_min=cfg["alpha_min"],
                max_backtracks=cfg["max_backtracks"],
            )
            alpha_k = ls.step_size
            backtracks = ls.backtracks
            fwd_evals += ls.forward_evals
            bwd_evals += ls.backward_evals
        elif ls_mode == "armijo" and dir_deriv < -cfg["eps"]:

            def eval_l() -> float:
                if eval_loss_closure is not None:
                    with torch.no_grad():
                        return float(eval_loss_closure().detach().item())
                with torch.enable_grad():
                    return float(closure().detach().item())

            ls = armijo_backtracking(
                params=self._params,
                saved_params=saved,
                direction=p_k,
                eval_loss_fn=eval_l,
                ref_loss=loss_0,
                directional_term=dir_deriv,
                alpha_init=cfg["lr"],
                c=cfg["c1"],
                beta=cfg["beta"],
                max_backtracks=cfg["max_backtracks"],
                min_step_size=cfg["alpha_min"],
                fallback_step_size=cfg["alpha_min"],
            )
            alpha_k = ls.step_size
            backtracks = ls.backtracks
            fwd_evals += ls.forward_evals
            if eval_loss_closure is None:
                bwd_evals += ls.forward_evals
        else:
            alpha_k = cfg["lr"]
            with torch.no_grad():
                add_scaled_vector_(self._params, p_k, alpha_k)

        # Obliczenie spójnego gradientu g_{k+1}^(O_k) (jeśli Wolfe już go nie policzył)
        if g_next_ok is None:
            with torch.enable_grad():
                _ = closure()
            g_next_ok = grads_to_vector(self._params)
            fwd_evals += 1
            bwd_evals += 1

        w_next = params_to_vector(self._params)
        s_k = w_next - w_k
        y_k = g_next_ok - g_ok
        curv_ok = self._cautious_update(s_k, y_k)
        self._cached_prev_overlap_grad = g_next_ok.detach().clone()

        self.last_stats = StepStats(
            step_size=alpha_k,
            backtracks=backtracks,
            forward_evals=fwd_evals,
            backward_evals=bwd_evals,
            curvature_updated=curv_ok,
            direction_restarted=restarted,
            extra={"history_len": len(self._s_history)},
        )
        return loss_t
