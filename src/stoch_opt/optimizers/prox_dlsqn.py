"""Implementacja Prox-DLmLBFGS (oraz wariantów ablacyjnych DLmLBFGS, DmLBFGS, SmLBFGS).

Źródło:
    Mengxiang Zhang, Shengjie Li (2025),
    "A Proximal Stochastic Quasi-Newton Algorithm with Dynamical Sampling and
    Stochastic Line Search", Journal of Scientific Computing 102:23.
    DOI: 10.1007/s10915-024-02748-2

Kluczowe komponenty:
    - Algorithm 1 (Prox-DLSQN): główna pętla z dynamicznym próbkowaniem (zewnętrzny
      DynamicBatchController) i Armijo SLS (równ. 3.5 / 3.29).
    - Algorithm 2 (SmLBFGS): dwupętlowa rekurencja L-BFGS ze zmodyfikowanym wektorem
      różnicy gradientów Li-Fukushimy (równ. 3.16-3.18) zachowującym dodatnią określoność.
    - Appendix B (Algorithm 3 FISTA + zwarta reprezentacja B_k): aktywowane wyłącznie
      dla l1_lambda > 0 (dla l1_lambda = 0 kierunek to wprost -H_k g_k).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer

from stoch_opt.line_search.armijo import armijo_backtracking
from stoch_opt.proximal.fista import CompactLBFGSHessian, solve_prox_subproblem_fista
from stoch_opt.utils.metrics import StepStats
from stoch_opt.utils.params import (
    add_scaled_vector_,
    clone_params,
    collect_params,
    grads_to_vector,
    l1_norm_params,
    params_to_vector,
)


class ProxDLmLBFGS(Optimizer):
    """Proximal Stochastic Modified L-BFGS z Armijo SLS (Zhang & Li, 2025).

    Flagi konfiguracyjne pozwalają bezpośrednio uruchamiać warianty ablacyjne z sekcji 5:
        - Prox-DLmLBFGS: l1_lambda > 0, use_line_search=True  (+ DynamicBatchController)
        - DLmLBFGS:      l1_lambda = 0, use_line_search=True  (wariant gładki bez FISTA)
        - DmLBFGS:       l1_lambda >= 0, use_line_search=False, vanishing_lr=False
        - SmLBFGS:       l1_lambda >= 0, use_line_search=False, vanishing_lr=True
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1.0,
        alpha_init: float = 5.0,
        beta: float = 0.5,
        armijo_t: float = 0.45,
        history_size: int = 5,
        curv_c: float = 0.1,
        l1_lambda: float = 0.0,
        use_line_search: bool = True,
        vanishing_lr: bool = False,
        vanishing_decay: float = 0.01,
        max_backtracks: int = 20,
        min_step_size: float = 1e-8,
        fista_max_iters: int = 50,
        fista_tol: float = 1e-6,
        fista_warm_t: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Niepoprawny parametr lr: {lr}")
        if history_size < 1:
            raise ValueError(f"history_size musi być >= 1, otrzymano {history_size}")
        if curv_c <= 0.0:
            raise ValueError(f"Stała modyfikacji krzywizny curv_c musi być > 0, otrzymano {curv_c}")
        if not (0.0 < armijo_t < 1.0):
            raise ValueError(f"Parametr Armijo armijo_t musi należeć do (0, 1), otrzymano {armijo_t}")
        if not (0.0 < beta < 1.0):
            raise ValueError(f"Współczynnik backtrackingu beta musi należeć do (0, 1), otrzymano {beta}")
        if l1_lambda < 0.0:
            raise ValueError(f"l1_lambda nie może być ujemne: {l1_lambda}")

        defaults = {
            "lr": float(lr),
            "alpha_init": float(alpha_init),
            "beta": float(beta),
            "armijo_t": float(armijo_t),
            "history_size": int(history_size),
            "curv_c": float(curv_c),
            "l1_lambda": float(l1_lambda),
            "use_line_search": bool(use_line_search),
            "vanishing_lr": bool(vanishing_lr),
            "vanishing_decay": float(vanishing_decay),
            "max_backtracks": int(max_backtracks),
            "min_step_size": float(min_step_size),
            "fista_max_iters": int(fista_max_iters),
            "fista_tol": float(fista_tol),
            "fista_warm_t": bool(fista_warm_t),
            "eps": float(eps),
        }
        super().__init__(params, defaults)

        self._params: list[torch.Tensor] = collect_params(self.param_groups)
        self._s_history: deque[torch.Tensor] = deque(maxlen=history_size)
        self._y_history: deque[torch.Tensor] = deque(maxlen=history_size)
        self._eta_history: deque[float] = deque(maxlen=history_size)

        self._step_count: int = 0
        self._fista_t_old: float = 1.0
        self.last_stats: StepStats = StepStats()

    @property
    def history_len(self) -> int:
        return len(self._s_history)

    def reset_curvature(self) -> None:
        """Czyści historię L-BFGS (np. przy synchronizacji target network w DQN)."""
        self._s_history.clear()
        self._y_history.clear()
        self._eta_history.clear()
        self._fista_t_old = 1.0

    @torch.no_grad()
    def apply_inv_hessian(self, vec: torch.Tensor) -> torch.Tensor:
        """Oblicza H_bar_k @ vec za pomocą dwupętlowej rekurencji SmLBFGS (Algorithm 2).

        Obsługuje zarówno pojedynczy wektor (d,), jak i macierz gradientów per-sample (M, d)
        do szybkiego, zwektoryzowanego liczenia wariancji S_k (równ. 3.11).
        """
        j = len(self._s_history)
        if j == 0:
            return vec.clone()

        is_1d = vec.ndim == 1
        q = vec.unsqueeze(0).clone() if is_1d else vec.clone()  # (M, d)

        s_list = list(self._s_history)
        y_list = list(self._y_history)
        eta_list = list(self._eta_history)
        u_vals: list[torch.Tensor] = [torch.empty(0)] * j

        # Pierwsza pętla: od najnowszego (j-1) do najstarszego (0)
        for idx in range(j - 1, -1, -1):
            u = eta_list[idx] * (q @ s_list[idx])  # (M,)
            u_vals[idx] = u
            q = q - u.unsqueeze(1) * y_list[idx].unsqueeze(0)

        # Skalowanie bazowe H_bar_{k-j} (równ. 3.23)
        s_last = s_list[-1]
        y_last = y_list[-1]
        sy = float(torch.dot(s_last, y_last).item())
        yy = float(torch.dot(y_last, y_last).item())
        gamma = sy / max(yy, self.defaults["eps"])
        r = gamma * q

        # Druga pętla: od najstarszego (0) do najnowszego (j-1)
        for idx in range(j):
            v = eta_list[idx] * (r @ y_list[idx])  # (M,)
            r = r + (u_vals[idx] - v).unsqueeze(1) * s_list[idx].unsqueeze(0)

        return r.squeeze(0) if is_1d else r

    @torch.no_grad()
    def update_curvature(
        self,
        s_vec: torch.Tensor,
        y_tilde_vec: torch.Tensor,
    ) -> bool:
        """Aktualizuje historię SmLBFGS z modyfikacją Li-Fukushimy (równ. 3.16-3.17).

            c_{k-1} = c + max(-s^T y_tilde / ||s||^2, 0)
            y_bar   = y_tilde + c_{k-1} * s
        Gwarantuje s^T y_bar >= c * ||s||^2 > 0 nawet dla funkcji niewypukłych.
        """
        eps = self.defaults["eps"]
        s_norm_sq = float(torch.dot(s_vec, s_vec).item())
        if s_norm_sq <= eps:
            return False

        sy_tilde = float(torch.dot(s_vec, y_tilde_vec).item())
        c_const = self.defaults["curv_c"]
        c_k = c_const + max(-sy_tilde / s_norm_sq, 0.0)
        y_bar = y_tilde_vec + c_k * s_vec

        sy_bar = float(torch.dot(s_vec, y_bar).item())
        if not (sy_bar > eps and torch.isfinite(y_bar).all()):
            return False

        self._s_history.append(s_vec.detach().clone())
        self._y_history.append(y_bar.detach().clone())
        self._eta_history.append(1.0 / sy_bar)
        return True

    def _objective_value(self, smooth_loss: float) -> float:
        l1_lam = self.defaults["l1_lambda"]
        if l1_lam <= 0.0:
            return float(smooth_loss)
        return float(smooth_loss) + l1_lam * l1_norm_params(self._params)

    def step(
        self,
        closure: Callable[[], torch.Tensor],
        eval_loss_closure: Callable[[], torch.Tensor] | None = None,
        compute_aux_grad: Callable[[], torch.Tensor] | None = None,
        epoch_progress: float | None = None,
    ) -> torch.Tensor:
        """Wykonuje pojedynczy krok Prox-DLmLBFGS (Algorithm 1).

        Parametry:
            closure: funkcja zerująca gradienty, licząca stratę gładką f_{N_k}(x_k) i wywołująca backward().
            eval_loss_closure: opcjonalna lekka funkcja (tylko forward w no_grad) dla backtrackingu Armijo.
                Jeśli None, w backtrackingu wywoływane jest `closure()` w `torch.no_grad()`? Nie —
                bezpieczniej wywołać `eval_loss_closure`, a gdy None, używamy `closure` (z gradem).
            compute_aux_grad: opcjonalna funkcja obliczająca g_tilde_{k+1} = grad f_{N_k}(x_{k+1})
                na TEJ SAMEJ paczce N_k (spójny batch) po aktualizacji wag; jeśli podana,
                automatycznie aktualizuje parę krzywizny (s_k, y_bar_k). Jeśli None,
                wykorzystywane jest wywołanie `closure()` w nowym punkcie x_{k+1} (spójny batch).
            epoch_progress: postęp w epokach k * N_k / N dla malejącego kroku w wariancie SmLBFGS.
        """
        if closure is None:
            raise RuntimeError("ProxDLmLBFGS wymaga podania funkcji `closure`.")

        cfg = self.defaults
        l1_lam = cfg["l1_lambda"]

        # 1. Wartość straty i gradient g_k w x_k na bieżącej paczce N_k
        with torch.enable_grad():
            smooth_loss_t = closure()
        smooth_loss = float(smooth_loss_t.detach().item())
        x_k = params_to_vector(self._params)
        g_k = grads_to_vector(self._params)
        h_xk = l1_lam * float(x_k.abs().sum().item()) if l1_lam > 0.0 else 0.0
        psi_xk = smooth_loss + h_xk

        fwd_evals = 1
        bwd_evals = 1
        fista_iters = 0

        # 2. Rozwiązanie podproblemu (równ. 3.4)
        with torch.no_grad():
            if l1_lam <= 0.0:
                delta_k = -self.apply_inv_hessian(g_k)
                z_k = x_k + delta_k
                h_zk = 0.0
            else:
                hessian = CompactLBFGSHessian(self._s_history, self._y_history, eps=cfg["eps"])
                t_init = self._fista_t_old if cfg["fista_warm_t"] else 1.0
                z_k, t_last, fista_iters = solve_prox_subproblem_fista(
                    x_k=x_k,
                    g_k=g_k,
                    hessian=hessian,
                    l1_lambda=l1_lam,
                    max_iters=cfg["fista_max_iters"],
                    tol=cfg["fista_tol"],
                    t_init=t_init,
                )
                self._fista_t_old = t_last
                delta_k = z_k - x_k
                h_zk = l1_lam * float(z_k.abs().sum().item())

            dir_term = float(torch.dot(g_k, delta_k).item()) + h_zk - h_xk
            restarted = False
            if dir_term >= -cfg["eps"]:
                # Zabezpieczenie spadku: powrót do czystego kierunku gradientowego / proksymalnego
                restarted = True
                if l1_lam <= 0.0:
                    delta_k = -g_k
                    z_k = x_k + delta_k
                    dir_term = -float(torch.dot(g_k, g_k).item())
                else:
                    from stoch_opt.proximal.fista import prox_l1

                    z_k = prox_l1(x_k - g_k, l1_lam)
                    delta_k = z_k - x_k
                    h_zk = l1_lam * float(z_k.abs().sum().item())
                    dir_term = float(torch.dot(g_k, delta_k).item()) + h_zk - h_xk

        # 3. Wybór kroku alpha_k: Armijo SLS (równ. 3.5) lub krok stały/malejący
        saved_params = clone_params(self._params)
        backtracks = 0
        if cfg["use_line_search"] and dir_term < -cfg["eps"]:

            def eval_psi() -> float:
                if eval_loss_closure is not None:
                    with torch.no_grad():
                        val = float(eval_loss_closure().detach().item())
                else:
                    with torch.enable_grad():
                        val = float(closure().detach().item())
                return self._objective_value(val)

            ls_res = armijo_backtracking(
                params=self._params,
                saved_params=saved_params,
                direction=delta_k,
                eval_loss_fn=eval_psi,
                ref_loss=psi_xk,
                directional_term=dir_term,
                alpha_init=cfg["alpha_init"],
                c=cfg["armijo_t"],
                beta=cfg["beta"],
                max_backtracks=cfg["max_backtracks"],
                min_step_size=cfg["min_step_size"],
            )
            alpha_k = ls_res.step_size
            backtracks = ls_res.backtracks
            fwd_evals += ls_res.forward_evals
            if eval_loss_closure is None:
                bwd_evals += ls_res.forward_evals
        else:
            if cfg["vanishing_lr"]:
                prog = float(self._step_count) if epoch_progress is None else float(epoch_progress)
                alpha_k = cfg["lr"] / (1.0 + cfg["vanishing_decay"] * int(prog))
            else:
                alpha_k = cfg["lr"]
            with torch.no_grad():
                add_scaled_vector_(self._params, delta_k, alpha_k)

        # 4. Aktualizacja pary krzywizny SmLBFGS na spójnej paczce N_k: g_tilde = grad f_{N_k}(x_{k+1})
        x_next = params_to_vector(self._params)
        s_k = x_next - x_k
        curv_updated = False
        if float(torch.dot(s_k, s_k).item()) > cfg["eps"]:
            if compute_aux_grad is not None:
                g_tilde = compute_aux_grad().detach()
                fwd_evals += 1
                bwd_evals += 1
            else:
                with torch.enable_grad():
                    _ = closure()
                g_tilde = grads_to_vector(self._params)
                fwd_evals += 1
                bwd_evals += 1
            y_tilde = g_tilde - g_k
            curv_updated = self.update_curvature(s_k, y_tilde)

        self._step_count += 1
        self.last_stats = StepStats(
            step_size=alpha_k,
            backtracks=backtracks,
            forward_evals=fwd_evals,
            backward_evals=bwd_evals,
            curvature_updated=curv_updated,
            direction_restarted=restarted,
            extra={
                "history_len": len(self._s_history),
                "fista_iters": fista_iters,
                "psi_xk": psi_xk,
            },
        )
        return smooth_loss_t
