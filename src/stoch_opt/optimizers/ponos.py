"""Implementacja PoNoS (Galli, Rauhut & Schmidt, 2023) oraz ArmijoSLS (Vaswani et al., 2019).

Źródła:
    1. Leonardo Galli, Holger Rauhut, Mark Schmidt (2023),
       "Don't be so Monotone: Relaxing Stochastic Line Search in Over-Parameterized Models",
       NeurIPS 2023 (arXiv:2306.12747v2 — Algorithm 1 str. 16, Appendix C str. 26, Appendix D.5 str. 29).
    2. Sharan Vaswani, Aaron Mishkin, Issam Laradji, Mark Schmidt, Gauthier Gidel,
       Simon Lacoste-Julien (2019),
       "Painless Stochastic Gradient: Interpolation, Line-Search, and Convergence Rates",
       NeurIPS 2019 (Algorithm 1 i Algorithm 2).

Domyślne hiperparametry PoNoS (zweryfikowane z Appendix C, str. 26):
    xi = 1.0, delta = 0.5, c = 0.5, c_p = 0.1, eta_max = 10.0, f_star = 0.0.
    Dodatkowo zaimplementowano wariant preconditioned `PoNoS_prec` (Appendix D.5, str. 29)
    oraz tryb `use_polyak=False` (przydatny w A2C, gdzie strata aktora może być ujemna).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer

from stoch_opt.line_search.armijo import (
    ZhangHagerState,
    armijo_backtracking,
    polyak_init_step_size,
    vaswani_reset_step_size,
)
from stoch_opt.utils.metrics import StepStats
from stoch_opt.utils.params import (
    clone_params,
    collect_params,
    grads_to_vector,
)


class PoNoS(Optimizer):
    """POlyak NOnmonotone Stochastic line search (Galli, Rauhut & Schmidt, 2023).

    Parametry kluczowe:
        c: stała dostatecznego spadku Armijo (domyślnie 0.5; Uwaga: c=0.1 może rozbiegać!).
        c_p: skala mianownika w kroku Polaka (domyślnie 0.1 = 2x SPS).
        delta: czynnik zmniejszania kroku w backtrackingu (domyślnie 0.5).
        xi: współczynnik niemonotoniczności Zhang-Hager w [0, 1] (domyślnie 1.0; xi=0 -> monotoniczny).
        eta_max: górne ograniczenie kroku (domyślnie 10.0).
        f_star: dolny kres straty mini-batcha (0.0 dla Cross-Entropy / MSE / Huber).
        use_polyak: jeśli False, krok początkowy używa resetu Vaswaniego (do ujemnych strat w A2C).
        use_backtrack_reset: jeśli True, używa techniki resetowania l_bar z równ. (5) (domyślnie True).
        preconditioned: włącza wariant PoNoS_prec z Appendix D.5 (diagonalny Adam z beta_1 = 0).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        c: float = 0.5,
        c_p: float = 0.1,
        delta: float = 0.5,
        xi: float = 1.0,
        eta_max: float = 10.0,
        f_star: float = 0.0,
        use_polyak: bool = True,
        use_backtrack_reset: bool = True,
        reset_gamma: float = 2.0,
        batch_size: int = 128,
        dataset_size: int | None = None,
        preconditioned: bool = False,
        beta2: float = 0.999,
        max_backtracks: int = 20,
        min_step_size: float = 1e-10,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 < c < 1.0):
            raise ValueError(f"c musi należeć do (0, 1), otrzymano {c}")
        if c_p <= 0.0:
            raise ValueError(f"c_p musi być > 0, otrzymano {c_p}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta musi należeć do (0, 1), otrzymano {delta}")
        if not (0.0 <= xi <= 1.0):
            raise ValueError(f"xi musi należeć do [0, 1], otrzymano {xi}")

        defaults = {
            "lr": float(eta_max),
            "c": float(c),
            "c_p": float(c_p),
            "delta": float(delta),
            "xi": float(xi),
            "eta_max": float(eta_max),
            "f_star": float(f_star),
            "use_polyak": bool(use_polyak),
            "use_backtrack_reset": bool(use_backtrack_reset),
            "reset_gamma": float(reset_gamma),
            "batch_size": int(batch_size),
            "dataset_size": dataset_size,
            "preconditioned": bool(preconditioned),
            "beta2": float(beta2),
            "max_backtracks": int(max_backtracks),
            "min_step_size": float(min_step_size),
            "eps": float(eps),
        }
        super().__init__(params, defaults)

        self._params = collect_params(self.param_groups)
        self._zh = ZhangHagerState(xi=xi)
        self._l_bar: int = 0
        self._step_count: int = 0
        self._last_step_size: float = float(eta_max)
        self._v_ema: torch.Tensor | None = None
        self.last_stats: StepStats = StepStats()

    def reset_line_search_state(self) -> None:
        """Resetuje stan (C_k, Q_k, l_bar) — przydatne np. przy zmianie target network w DQN."""
        self._zh.reset()
        self._l_bar = 0
        self._last_step_size = float(self.defaults["eta_max"])

    def step(
        self,
        closure: Callable[[], torch.Tensor],
        eval_loss_closure: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if closure is None:
            raise RuntimeError("PoNoS wymaga funkcji `closure`.")

        cfg = self.defaults
        with torch.enable_grad():
            loss_t = closure()
        loss_val = float(loss_t.detach().item())
        g_k = grads_to_vector(self._params)

        with torch.no_grad():
            # Kierunek poszukiwania d_k: -g_k lub preconditioned PoNoS_prec (Appendix D.5)
            if cfg["preconditioned"]:
                t_1based = self._step_count + 1
                beta2 = cfg["beta2"]
                if self._v_ema is None:
                    self._v_ema = torch.zeros_like(g_k)
                self._v_ema.mul_(beta2).addcmul_(g_k, g_k, value=1.0 - beta2)
                v_hat = self._v_ema / (1.0 - beta2 ** t_1based)
                d_k = -g_k / (v_hat.sqrt() + cfg["eps"])
                dir_deriv = float(torch.dot(d_k, g_k).item())  # < 0
                polyak_denom = -dir_deriv
            else:
                d_k = -g_k
                grad_norm_sq = float(torch.dot(g_k, g_k).item())
                dir_deriv = -grad_norm_sq
                polyak_denom = grad_norm_sq

            c_k = self._zh.update(loss_val)

            if polyak_denom <= cfg["eps"] * cfg["eps"]:
                self._step_count += 1
                self.last_stats = StepStats(
                    step_size=0.0, backtracks=0, forward_evals=1, backward_evals=1
                )
                return loss_t

            # Krok początkowy eta_{k,0}
            if cfg["use_polyak"]:
                eta_k0 = polyak_init_step_size(
                    loss=loss_val,
                    norm_sq=polyak_denom,
                    c_p=cfg["c_p"],
                    eta_max=cfg["eta_max"],
                    f_star=cfg["f_star"],
                    eta_min=cfg["min_step_size"],
                    eps=cfg["eps"] ** 2,
                )
            else:
                eta_k0 = vaswani_reset_step_size(
                    eta_prev=self._last_step_size,
                    eta_max=cfg["eta_max"],
                    gamma=cfg["reset_gamma"],
                    batch_size=cfg["batch_size"],
                    dataset_size=cfg["dataset_size"],
                    step=self._step_count,
                    option=2,
                )

            # Resetowanie licznika cofnięć (równ. 5 / 14)
            if cfg["use_backtrack_reset"]:
                alpha_start = eta_k0 * (cfg["delta"] ** self._l_bar)
            else:
                alpha_start = eta_k0

        saved = clone_params(self._params)

        def safe_eval_fn() -> float:
            if eval_loss_closure is not None:
                with torch.no_grad():
                    return float(eval_loss_closure().detach().item())
            with torch.enable_grad():
                return float(closure().detach().item())

        ls = armijo_backtracking(
            params=self._params,
            saved_params=saved,
            direction=d_k,
            eval_loss_fn=safe_eval_fn,
            ref_loss=c_k,
            directional_term=dir_deriv,
            alpha_init=alpha_start,
            c=cfg["c"],
            beta=cfg["delta"],
            max_backtracks=cfg["max_backtracks"],
            min_step_size=cfg["min_step_size"],
        )

        # Aktualizacja licznika l_bar_{k+1} = max(l_bar_k + l_k - 1, 0) (Algorytm 1 linia 14)
        if cfg["use_backtrack_reset"]:
            self._l_bar = max(self._l_bar + ls.backtracks - 1, 0)

        self._last_step_size = ls.step_size
        self._step_count += 1
        self.last_stats = StepStats(
            step_size=ls.step_size,
            backtracks=ls.backtracks,
            forward_evals=1 + ls.forward_evals,
            backward_evals=1 if eval_loss_closure is not None else 1 + ls.forward_evals,
            extra={"C_k": c_k, "l_bar": self._l_bar, "eta_k0": eta_k0},
        )
        return loss_t


class ArmijoSLS(PoNoS):
    """Klasyczny monotoniczny SGD+Armijo SLS (Vaswani et al., NeurIPS 2019, Algorytm 1 i 2).

    Realizowany jako przypadek szczególny PoNoS (xi=0, use_polyak=False, use_backtrack_reset=False)
    z domyślnymi parametrami z Appendix G Vaswani et al. (2019):
        c = 0.1, beta = 0.9, gamma = 2.0, eta_max = 1.0, reset_option = 2.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        c: float = 0.1,
        beta: float = 0.9,
        gamma: float = 2.0,
        eta_max: float = 1.0,
        batch_size: int = 128,
        dataset_size: int | None = None,
        reset_option: int = 2,
        preconditioned: bool = False,
        beta2: float = 0.999,
        max_backtracks: int = 25,
        min_step_size: float = 1e-10,
        eps: float = 1e-8,
    ) -> None:
        self._reset_option = int(reset_option)
        super().__init__(
            params=params,
            c=c,
            c_p=0.1,
            delta=beta,
            xi=0.0,
            eta_max=eta_max,
            f_star=0.0,
            use_polyak=False,
            use_backtrack_reset=False,
            reset_gamma=gamma,
            batch_size=batch_size,
            dataset_size=dataset_size,
            preconditioned=preconditioned,
            beta2=beta2,
            max_backtracks=max_backtracks,
            min_step_size=min_step_size,
            eps=eps,
        )

    def step(
        self,
        closure: Callable[[], torch.Tensor],
        eval_loss_closure: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # Nadpisujemy tylko wybór opcji resetu (0, 1 lub 2) zgodnie z Algorytmem 2 Vaswani et al.
        if self._reset_option == 2:
            return super().step(closure=closure, eval_loss_closure=eval_loss_closure)

        if self._reset_option == 1:
            self._last_step_size = float(self.defaults["eta_max"])
            saved_gamma = self.defaults["reset_gamma"]
            self.defaults["reset_gamma"] = 1.0
            try:
                return super().step(closure=closure, eval_loss_closure=eval_loss_closure)
            finally:
                self.defaults["reset_gamma"] = saved_gamma
        if self._reset_option == 0:
            saved_gamma = self.defaults["reset_gamma"]
            self.defaults["reset_gamma"] = 1.0
            try:
                return super().step(closure=closure, eval_loss_closure=eval_loss_closure)
            finally:
                self.defaults["reset_gamma"] = saved_gamma
        raise ValueError(f"Nieznana opcja reset_option: {self._reset_option}")
