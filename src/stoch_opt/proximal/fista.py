"""Operator proksymalny L1, zwarta reprezentacja macierzy B_k i solwer FISTA.

Implementacja oparta na:
- Zhang & Li (2025), "A Proximal Stochastic Quasi-Newton Algorithm with Dynamical
  Sampling and Stochastic Line Search", J. Sci. Comput. 102:23 (równ. 3.4, 3.25-3.27,
  Appendix B: Algorithm 3 FISTA oraz zwarta reprezentacja Byrd-Nocedal-Schnabel str. 34).
- Beck & Teboulle (2009), FISTA.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


@torch.no_grad()
def prox_l1(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Elementowy operator miękkiego progowania (soft-thresholding) dla h(u) = threshold * ||u||_1."""
    if threshold <= 0.0:
        return x.clone()
    return torch.sign(x) * torch.clamp(x.abs() - threshold, min=0.0)


class CompactLBFGSHessian:
    """Zwarta reprezentacja macierzy przybliżenia hesjanu B_k (Byrd-Nocedal-Schnabel, 1994).

    Dla historii j <= m par (s_i, y_i) uporządkowanych od najstarszej do najnowszej:
        B_k = gamma_inv * I - W_k M_k^{-1} W_k^T
    gdzie:
        gamma_inv = (y_{last}^T y_{last}) / (s_{last}^T y_{last})  (równ. 3.25)
        W_k = [gamma_inv * S_k, Y_k]  w R^{d x 2j}
        M_k = [[gamma_inv * S_k^T S_k, L_k], [L_k^T, -D_k]]  w R^{2j x 2j}
        D_k = diag(s_0^T y_0, ..., s_{j-1}^T y_{j-1})
        (L_k)_{p, q} = s_p^T y_q dla p > q oraz 0 w przeciwnym razie.

    Pozwala liczyć iloczyn B_k @ v w czasie O(j * d + j^3) bez budowania macierzy d x d.
    """

    def __init__(
        self,
        s_history: Sequence[torch.Tensor],
        y_history: Sequence[torch.Tensor],
        init_scale: float | None = None,
        eps: float = 1e-12,
    ) -> None:
        self.j = len(s_history)
        self.eps = eps

        if self.j == 0:
            self.gamma_inv = 1.0 if init_scale is None else float(init_scale)
            self.S: torch.Tensor | None = None
            self.Y: torch.Tensor | None = None
            self.W: torch.Tensor | None = None
            self.M: torch.Tensor | None = None
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            return

        # Stackujemy kolumny: S, Y maja ksztalt (d, j)
        S = torch.stack([s.detach() for s in s_history], dim=1)
        Y = torch.stack([y.detach() for y in y_history], dim=1)
        self.device = S.device
        self.dtype = S.dtype
        self.S = S
        self.Y = Y

        s_last = S[:, -1]
        y_last = Y[:, -1]
        sy_last = float(torch.dot(s_last, y_last).item())
        yy_last = float(torch.dot(y_last, y_last).item())
        if init_scale is not None:
            self.gamma_inv = float(init_scale)
        else:
            self.gamma_inv = max(yy_last / max(sy_last, eps), eps)

        # W = [gamma_inv * S, Y] -> (d, 2j)
        self.W = torch.cat([self.gamma_inv * S, Y], dim=1)

        # Obliczamy małą macierz M (2j x 2j) w float64 dla stabilności numerycznej
        S64 = S.to(torch.float64)
        Y64 = Y.to(torch.float64)
        StS = S64.T @ S64
        StY = S64.T @ Y64
        D = torch.diag(torch.diagonal(StY))
        L = torch.tril(StY, diagonal=-1)

        top = torch.cat([self.gamma_inv * StS, L], dim=1)
        bot = torch.cat([L.T, -D], dim=1)
        self.M = torch.cat([top, bot], dim=0)

    @torch.no_grad()
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Zwraca dokładnie B_k @ v dla wektora v w R^d."""
        if self.j == 0 or self.W is None or self.M is None:
            return self.gamma_inv * v

        # rhs = W^T v w R^{2j}
        rhs = (self.W.T @ v).to(torch.float64)
        try:
            sol = torch.linalg.solve(self.M, rhs)
        except RuntimeError:
            sol = torch.linalg.lstsq(self.M, rhs.unsqueeze(1)).solution.squeeze(1)
        sol = sol.to(dtype=v.dtype)
        return self.gamma_inv * v - self.W @ sol

    @torch.no_grad()
    def quad_form(self, v: torch.Tensor) -> float:
        """Zwraca v^T B_k v."""
        return float(torch.dot(v, self.matvec(v)).item())

    @torch.no_grad()
    def estimate_max_eigenvalue(
        self, dim: int, num_iters: int = 12, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> float:
        """Szacuje lambda_max(B_k) metodą potęgową (do bezpiecznego kroku FISTA 1 / lambda_max)."""
        if self.j == 0:
            return max(self.gamma_inv, self.eps)

        dev = device or self.device
        dt = dtype or self.dtype
        # Deterministyczny wektor startowy bazujący na ostatnim y_k (wskazuje kierunek dużej krzywizny)
        assert self.Y is not None
        v = self.Y[:, -1].clone().to(device=dev, dtype=dt)
        nrm = float(torch.linalg.norm(v).item())
        if nrm < self.eps:
            v = torch.ones(dim, device=dev, dtype=dt)
            nrm = float(torch.linalg.norm(v).item())
        v.div_(nrm)

        eig = self.gamma_inv
        for _ in range(num_iters):
            w = self.matvec(v)
            eig = float(torch.dot(v, w).item())
            w_nrm = float(torch.linalg.norm(w).item())
            if w_nrm < self.eps:
                break
            v = w / w_nrm
        return max(eig, self.gamma_inv, self.eps)


@torch.no_grad()
def solve_prox_subproblem_fista(
    x_k: torch.Tensor,
    g_k: torch.Tensor,
    hessian: CompactLBFGSHessian,
    l1_lambda: float,
    max_iters: int = 50,
    tol: float = 1e-6,
    step_size: float | None = None,
    t_init: float = 1.0,
    adaptive_restart: bool = True,
) -> tuple[torch.Tensor, float, int]:
    """Rozwiązuje skalowany podproblem proksymalny (równ. 3.4 Zhang & Li 2025) algorytmem FISTA:

        z_k = argmin_u { g_k^T (u - x_k) + 0.5 * (u - x_k)^T B_k (u - x_k) + l1_lambda * ||u||_1 }

    Parametry:
        x_k: bieżący wektor parametrów.
        g_k: estymator gradientu w x_k.
        hessian: obiekt CompactLBFGSHessian reprezentujący B_k.
        l1_lambda: współczynnik regularyzacji L1 (lambda >= 0).
        max_iters: maksymalna liczba iteracji wewnętrznych J.
        tol: próg zbieżności ||u_j - u_{j-1}|| / max(1, ||u_j||).
        step_size: jawny krok FISTA; jeśli None, wyznaczany automatycznie jako 1 / (1.05 * lambda_max(B_k))
            dla gwarancji zbieżności bez ryzyka rozbieżności do NaN.
        t_init: początkowy parametr momentum FISTA (1.0 lub t_old z poprzedniego kroku).
        adaptive_restart: restart pędu O'Donoghue-Candès przy naruszeniu spadku (stabilizuje FISTA).

    Zwraca:
        (z_k, t_last, num_iters)
    """
    if step_size is None:
        l_max = hessian.estimate_max_eigenvalue(
            dim=x_k.numel(), device=x_k.device, dtype=x_k.dtype
        )
        eta = 1.0 / (1.05 * l_max)
    else:
        eta = float(step_size)

    u_prev = x_k.clone()
    y = x_k.clone()
    t = max(float(t_init), 1.0)
    threshold = eta * l1_lambda

    iters_done = 0
    for j in range(1, max_iters + 1):
        iters_done = j
        # Gradient części gładkiej: grad_f_hat(y) = g_k + B_k (y - x_k)
        grad_q = g_k + hessian.matvec(y - x_k)
        u = prox_l1(y - eta * grad_q, threshold)

        diff = u - u_prev
        diff_norm = float(torch.linalg.norm(diff).item())
        u_norm = max(1.0, float(torch.linalg.norm(u).item()))
        if diff_norm <= tol * u_norm:
            u_prev = u
            break

        # Adaptacyjny restart momentu (zapobiega oscylacjom i przyspiesza zbieżność)
        if adaptive_restart and float(torch.dot(y - u, u - u_prev).item()) > 0.0:
            t_next = 1.0
            y = u.clone()
        else:
            t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
            momentum = (t - 1.0) / t_next
            y = u + momentum * diff

        t = t_next
        u_prev = u

    return u_prev, t, iters_done
