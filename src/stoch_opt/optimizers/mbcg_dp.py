"""Implementacja MBCG-DP (Mini-Batch Conjugate Gradient with Data Persistency).

Źródło:
    Matteo Lapucci, Davide Pucci (2026),
    "Effectively Leveraging Momentum Terms in Stochastic Line Search Frameworks
    for Fast Optimization of Finite-Sum Problems",
    Computational Optimization and Applications 94(2):543-569 (arXiv:2411.07102v4).

Zaimplementowane mechanizmy:
    - Algorithm 1 (praktyczny MBCG-DP / MBCG_FR — domyślny w sekcji 6 artykułu).
    - Algorithm 2 (`convergent_mode=True` — wariant z gwarancją zbieżności: przycinanie
      normy d_{k-1}, ograniczenie beta_k <= beta_bar, warunki kątowo-normowe równ. 13-14).
    - Trzy reguły CG wyznaczane spójnie na wspólnej podpróbce R_{k-1} (równ. 11):
      Fletcher-Reeves (`"fr"` — domyślna i najlepsza wg Fig. 4a),
      Polyak-Polak-Ribière (`"ppr"`), Hestenes-Stiefel (`"hs"`).
    - Trzy strategie odzyskiwania kierunku spadku (str. 12 & Fig. 4c):
      `"clipping"` (domyślne: beta <- 0.5 * beta aż d^T g < 0), `"restart"`, `"inversion"`.
    - Krok początkowy Generalized SPS (równ. 7) + niemonotoniczne Armijo Zhang-Hager (równ. 5).
    - Podział na dwa pół-batchowe przebiegi backward (grad_overlap, grad_new) dający
      zerowy narzut dodatkowych obliczeń gradientu.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Literal

import torch
from torch.optim import Optimizer

from stoch_opt.line_search.armijo import (
    ZhangHagerState,
    armijo_backtracking,
    polyak_init_step_size,
)
from stoch_opt.utils.metrics import StepStats
from stoch_opt.utils.params import (
    clone_params,
    collect_params,
    grads_to_vector,
    params_to_vector,
)

CGRule = Literal["fr", "ppr", "hs"]
SafeguardRule = Literal["clipping", "restart", "inversion"]


class MBCGDP(Optimizer):
    """Mini-Batch Conjugate Gradient with Data Persistency (Lapucci & Pucci, 2026)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        cg_rule: CGRule = "fr",
        safeguard: SafeguardRule = "clipping",
        gamma: float = 0.5,
        delta: float = 0.5,
        xi: float = 1.0,
        sps_c: float = 1.0,
        alpha_max: float = 10.0,
        f_star: float = 0.0,
        clip_factor: float = 0.5,
        max_clip_iters: int = 20,
        max_backtracks: int = 20,
        min_step_size: float = 1e-10,
        convergent_mode: bool = False,
        dir_norm_cap: float = 10.0,
        beta_max: float = 10.0,
        c1: float = 10.0,
        c2: float = 1e-4,
        eps: float = 1e-12,
    ) -> None:
        if cg_rule not in ("fr", "ppr", "hs"):
            raise ValueError(f"Nieznana reguła CG: {cg_rule}. Wybierz z ('fr', 'ppr', 'hs').")
        if safeguard not in ("clipping", "restart", "inversion"):
            raise ValueError(f"Nieznana strategia safeguard: {safeguard}.")

        defaults = {
            "lr": float(alpha_max),
            "cg_rule": cg_rule,
            "safeguard": safeguard,
            "gamma": float(gamma),
            "delta": float(delta),
            "xi": float(xi),
            "sps_c": float(sps_c),
            "alpha_max": float(alpha_max),
            "f_star": float(f_star),
            "clip_factor": float(clip_factor),
            "max_clip_iters": int(max_clip_iters),
            "max_backtracks": int(max_backtracks),
            "min_step_size": float(min_step_size),
            "convergent_mode": bool(convergent_mode),
            "dir_norm_cap": float(dir_norm_cap),
            "beta_max": float(beta_max),
            "c1": float(c1),
            "c2": float(c2),
            "eps": float(eps),
        }
        super().__init__(params, defaults)

        self._params = collect_params(self.param_groups)
        self._zh = ZhangHagerState(xi=xi)

        # Stan trwałości danych z kroku k-1:
        self._d_prev: torch.Tensor | None = None
        self._s_prev: torch.Tensor | None = None  # x^k - x^{k-1} (potrzebne dla HS)
        self._prev_new_grad: torch.Tensor | None = None  # grad f_{R_{k-1}}(x^{k-1})
        self._prev_new_grad_norm_sq: float | None = None  # ||grad f_{R_{k-1}}(x^{k-1})||^2 (wystarcza dla FR!)
        self._step_count: int = 0
        self.last_stats: StepStats = StepStats()

    def reset_state(self) -> None:
        """Resetuje kierunek sprzężony i pamięć nakładki (np. po synchronizacji target network w DQN)."""
        self._d_prev = None
        self._s_prev = None
        self._prev_new_grad = None
        self._prev_new_grad_norm_sq = None
        self._zh.reset()

    @torch.no_grad()
    def _compute_beta(
        self, grad_overlap_curr: torch.Tensor | None
    ) -> float:
        """Wyznacza współczynnik sprzężenia beta_k na wspólnej podpróbce R_{k-1} (równ. 11)."""
        cfg = self.defaults
        eps = cfg["eps"]
        if self._d_prev is None or grad_overlap_curr is None:
            return 0.0

        rule = cfg["cg_rule"]
        if rule == "fr":
            if self._prev_new_grad_norm_sq is None or self._prev_new_grad_norm_sq <= eps:
                return 0.0
            num = float(torch.dot(grad_overlap_curr, grad_overlap_curr).item())
            beta = num / self._prev_new_grad_norm_sq
        elif rule == "ppr":
            if self._prev_new_grad is None or self._prev_new_grad_norm_sq is None or self._prev_new_grad_norm_sq <= eps:
                return 0.0
            y_prev = grad_overlap_curr - self._prev_new_grad
            num = float(torch.dot(grad_overlap_curr, y_prev).item())
            beta = max(num / self._prev_new_grad_norm_sq, 0.0)
        elif rule == "hs":
            if self._prev_new_grad is None or self._s_prev is None:
                return 0.0
            y_prev = grad_overlap_curr - self._prev_new_grad
            denom = float(torch.dot(self._s_prev, y_prev).item())
            if abs(denom) <= eps:
                return 0.0
            num = float(torch.dot(grad_overlap_curr, y_prev).item())
            beta = max(num / denom, 0.0)
        else:
            beta = 0.0

        if not math.isfinite(beta):
            return 0.0
        if cfg["convergent_mode"]:
            beta = min(max(beta, 0.0), cfg["beta_max"])
        return float(beta)

    @torch.no_grad()
    def _build_descent_direction(
        self, g_k: torch.Tensor, beta_k: float
    ) -> tuple[torch.Tensor, bool, float]:
        """Konstruuje kierunek d_k = -g_k + beta_k * d_{k-1} ze strategią zabezpieczenia spadku."""
        cfg = self.defaults
        eps = cfg["eps"]

        if self._d_prev is None or beta_k == 0.0:
            return -g_k, False, 0.0

        d_prev = self._d_prev
        if cfg["convergent_mode"]:
            # Algorytm 2: przycięcie normy d_{k-1}
            d_prev_norm = float(torch.linalg.norm(d_prev).item())
            if d_prev_norm > cfg["dir_norm_cap"]:
                d_prev = d_prev * (cfg["dir_norm_cap"] / d_prev_norm)
            d = -g_k + beta_k * d_prev
            g_norm_sq = float(torch.dot(g_k, g_k).item())
            d_norm_sq = float(torch.dot(d, d).item())
            dg = float(torch.dot(d, g_k).item())
            if d_norm_sq <= (cfg["c1"] ** 2) * g_norm_sq and dg <= -cfg["c2"] * g_norm_sq:
                return d, False, beta_k
            return -g_k, True, 0.0

        # Algorytm 1: standardowy test spadku d^T g_k < 0
        d = -g_k + beta_k * d_prev
        if float(torch.dot(d, g_k).item()) < -eps:
            return d, False, beta_k

        mode = cfg["safeguard"]
        if mode == "restart":
            return -g_k, True, 0.0
        if mode == "inversion":
            if float(torch.dot(-d, g_k).item()) < -eps:
                return -d, True, beta_k
            return -g_k, True, 0.0

        # Domyślne: powtarzane przycinanie momentum beta <- clip_factor * beta (Fig. 4c winner)
        cur_beta = beta_k
        for _ in range(cfg["max_clip_iters"]):
            cur_beta *= cfg["clip_factor"]
            d = -g_k + cur_beta * d_prev
            if float(torch.dot(d, g_k).item()) < -eps:
                return d, True, cur_beta
        return -g_k, True, 0.0

    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        *,
        eval_loss_closure: Callable[[], torch.Tensor] | None = None,
        overlap_grad_closure: Callable[[], torch.Tensor] | None = None,
        new_grad_closure: Callable[[], torch.Tensor] | None = None,
        overlap_weight: float = 0.5,
    ) -> torch.Tensor:
        """Wykonuje krok MBCG-DP.

        Obsługuje dwa tryby wywołania:
        1. **Tryb 50% Data Persistency (zalecany, zero ekstra backward):**
           Podaj `overlap_grad_closure` (może być None w kroku 0, gdy R_0 = pusty),
           `new_grad_closure` (wymagane) oraz `eval_loss_closure` (forward na B_k = R_{k-1} U S_k).
           Optymalizator sam wylicza dwa pół-batchowe gradienty, składa g_k oraz oblicza beta_k
           dokładnie na części wspólnej R_{k-1}.
        2. **Tryb uproszczony (`closure`):**
           Gdy użytkownik wywoła `optimizer.step(closure)` jak zwykły optymalizator PyTorch
           (np. w testach deterministycznych na pełnym zbiorze — R_{k-1} = S_k = cały zbiór).
        """
        cfg = self.defaults
        fwd_evals = 0
        bwd_evals = 0

        if new_grad_closure is not None:
            # Tryb 1: Data Persistency z rozdziałem na pół-paczki R_{k-1} i S_k
            grad_overlap: torch.Tensor | None = None
            loss_overlap: float | None = None
            if overlap_grad_closure is not None:
                with torch.enable_grad():
                    loss_ov_t = overlap_grad_closure()
                loss_overlap = float(loss_ov_t.detach().item())
                grad_overlap = grads_to_vector(self._params)
                fwd_evals += 1
                bwd_evals += 1

            with torch.enable_grad():
                loss_new_t = new_grad_closure()
            loss_new = float(loss_new_t.detach().item())
            grad_new = grads_to_vector(self._params)
            fwd_evals += 1
            bwd_evals += 1

            if grad_overlap is not None and loss_overlap is not None:
                w = float(overlap_weight)
                loss_val = w * loss_overlap + (1.0 - w) * loss_new
                g_k = w * grad_overlap + (1.0 - w) * grad_new
                loss_t = loss_new_t.detach().new_tensor(loss_val)
            else:
                loss_val = loss_new
                g_k = grad_new
                loss_t = loss_new_t
        else:
            # Tryb 2: pojedyncze closure (np. przypadek deterministyczny / pełna nakładka)
            if closure is None:
                raise RuntimeError("Podaj `closure` albo `new_grad_closure`.")
            with torch.enable_grad():
                loss_t = closure()
            loss_val = float(loss_t.detach().item())
            g_k = grads_to_vector(self._params)
            grad_overlap = g_k
            grad_new = g_k
            fwd_evals += 1
            bwd_evals += 1

        x_k = params_to_vector(self._params)

        with torch.no_grad():
            # 1. Współczynnik beta_k na R_{k-1} oraz kierunek spadku d_k
            beta_k = self._compute_beta(grad_overlap)
            d_k, restarted, used_beta = self._build_descent_direction(g_k, beta_k)

            # 2. Zapis stanu z S_k (= R_k dla następnego kroku k+1)
            self._prev_new_grad_norm_sq = float(torch.dot(grad_new, grad_new).item())
            if cfg["cg_rule"] in ("ppr", "hs"):
                self._prev_new_grad = grad_new.detach().clone()
            else:
                self._prev_new_grad = None

            dir_deriv = float(torch.dot(d_k, g_k).item())
            d_norm_sq = float(torch.dot(d_k, d_k).item())
            c_k = self._zh.update(loss_val)

            if d_norm_sq <= cfg["eps"] or dir_deriv >= -cfg["eps"]:
                self._d_prev = d_k
                self._s_prev = torch.zeros_like(x_k)
                self._step_count += 1
                self.last_stats = StepStats(
                    step_size=0.0,
                    backtracks=0,
                    forward_evals=fwd_evals,
                    backward_evals=bwd_evals,
                    direction_restarted=restarted,
                )
                return loss_t

            # 3. Krok początkowy Generalized SPS (równ. 7)
            alpha_0 = polyak_init_step_size(
                loss=loss_val,
                norm_sq=d_norm_sq,
                c_p=cfg["sps_c"],
                eta_max=cfg["alpha_max"],
                f_star=cfg["f_star"],
                eta_min=cfg["min_step_size"],
                eps=cfg["eps"],
            )

        # 4. Niemonotoniczny backtracking Armijo (równ. 5 / 10)
        saved = clone_params(self._params)

        def eval_full_loss() -> float:
            if eval_loss_closure is not None:
                with torch.no_grad():
                    return float(eval_loss_closure().detach().item())
            if closure is not None:
                with torch.enable_grad():
                    return float(closure().detach().item())
            # Ostateczny fallback: średnia z obu pół-paczek
            vals = []
            if overlap_grad_closure is not None:
                with torch.enable_grad():
                    vals.append(float(overlap_grad_closure().detach().item()))
            if new_grad_closure is not None:
                with torch.enable_grad():
                    vals.append(float(new_grad_closure().detach().item()))
            if len(vals) == 2:
                return overlap_weight * vals[0] + (1.0 - overlap_weight) * vals[1]
            return vals[0]

        ls = armijo_backtracking(
            params=self._params,
            saved_params=saved,
            direction=d_k,
            eval_loss_fn=eval_full_loss,
            ref_loss=c_k,
            directional_term=dir_deriv,
            alpha_init=alpha_0,
            c=cfg["gamma"],
            beta=cfg["delta"],
            max_backtracks=cfg["max_backtracks"],
            min_step_size=cfg["min_step_size"],
        )
        fwd_evals += ls.forward_evals
        if eval_loss_closure is None:
            bwd_evals += ls.forward_evals

        with torch.no_grad():
            x_next = params_to_vector(self._params)
            self._s_prev = x_next - x_k
            self._d_prev = d_k.detach().clone()

        self._step_count += 1
        self.last_stats = StepStats(
            step_size=ls.step_size,
            backtracks=ls.backtracks,
            forward_evals=fwd_evals,
            backward_evals=bwd_evals,
            direction_restarted=restarted,
            extra={"beta_k": used_beta, "C_k": c_k, "alpha_0": alpha_0},
        )
        return loss_t
