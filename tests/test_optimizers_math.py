"""Testy zbieżności (sanity checks) wszystkich 6 rodzin optymalizatorów na funkcji kwadratowej i Rosenbrocka."""

from __future__ import annotations

import pytest
import torch

from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.ml_bfgs import mLBFGS
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import ArmijoSLS, PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.optimizers.scg import SCG


def _make_quadratic(dim: int = 12, cond: float = 20.0):
    torch.manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(dim, dim))
    eigs = torch.linspace(1.0, cond, dim)
    A = q @ torch.diag(eigs) @ q.T
    x_star = torch.randn(dim)
    b = A @ x_star

    def loss_fn(x: torch.Tensor) -> torch.Tensor:
        diff = x - x_star
        return 0.5 * (diff @ (A @ diff))

    return loss_fn, x_star, A, b


def _rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2


def test_prox_dlmlbfgs_quadratic_and_rosenbrock_and_l1() -> None:
    loss_fn, x_star, _, _ = _make_quadratic(dim=10, cond=30.0)
    x = torch.nn.Parameter(torch.zeros(10))
    opt = ProxDLmLBFGS([x], alpha_init=2.0, history_size=5, curv_c=0.1, l1_lambda=0.0)
    init_loss = float(loss_fn(x).item())

    for _ in range(25):

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn(x)
            loss.backward()
            return loss

        opt.step(closure=closure, eval_loss_closure=lambda: loss_fn(x))

    assert float(loss_fn(x).item()) < 1e-4 * init_loss
    assert torch.allclose(x.detach(), x_star, atol=1e-2)

    # Niewypukła funkcja Rosenbrocka
    xr = torch.nn.Parameter(torch.tensor([-1.2, 1.0]))
    opt_r = ProxDLmLBFGS([xr], alpha_init=1.0, history_size=5, curv_c=0.1)
    init_r = float(_rosenbrock(xr).item())
    for _ in range(40):

        def closure_r() -> torch.Tensor:
            opt_r.zero_grad()
            loss = _rosenbrock(xr)
            loss.backward()
            return loss

        opt_r.step(closure=closure_r, eval_loss_closure=lambda: _rosenbrock(xr))

    assert float(_rosenbrock(xr).item()) < 0.05 * init_r

    # Wariant proksymalny z L1 (FISTA) zwiększa rzadkość i obniża psi(x) = f(x) + lam*||x||_1
    xl1 = torch.nn.Parameter(torch.ones(10))
    lam = 0.5
    opt_l1 = ProxDLmLBFGS([xl1], alpha_init=1.0, history_size=5, curv_c=0.1, l1_lambda=lam)
    psi0 = float(loss_fn(xl1).item()) + lam * float(xl1.abs().sum().item())
    for _ in range(20):

        def closure_l1() -> torch.Tensor:
            opt_l1.zero_grad()
            loss = loss_fn(xl1)
            loss.backward()
            return loss

        opt_l1.step(closure=closure_l1, eval_loss_closure=lambda: loss_fn(xl1))

    psi_end = float(loss_fn(xl1).item()) + lam * float(xl1.abs().sum().item())
    assert psi_end < 0.5 * psi0


@pytest.mark.parametrize(
    "mode,xi,tol_ratio",
    [
        ("ponos", 0.85, 1e-3),
        ("ponos", 1.0, 2e-2),  # xi=1.0 utrzymuje średnią wszystkich strat (Edge of Stability)
        ("ponos_prec", 0.85, 1e-2),
        ("sls", 0.0, 1e-3),
    ],
)
def test_ponos_and_sls_converge_on_quadratic(mode: str, xi: float, tol_ratio: float) -> None:
    loss_fn, _, _, _ = _make_quadratic(dim=10, cond=15.0)
    x = torch.nn.Parameter(torch.zeros(10))
    if mode == "ponos":
        opt = PoNoS([x], c=0.5, c_p=0.1, delta=0.5, xi=xi, eta_max=10.0)
    elif mode == "ponos_prec":
        opt = PoNoS([x], c=0.5, c_p=0.1, delta=0.5, xi=xi, eta_max=10.0, preconditioned=True)
    else:
        opt = ArmijoSLS([x], c=0.1, beta=0.9, gamma=2.0, eta_max=1.0)

    init_loss = float(loss_fn(x).item())
    for _ in range(40):

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn(x)
            loss.backward()
            return loss

        opt.step(closure=closure, eval_loss_closure=lambda: loss_fn(x))

    assert float(loss_fn(x).item()) < tol_ratio * init_loss


@pytest.mark.parametrize("cg_rule", ["fr", "ppr", "hs"])
def test_mbcg_dp_rules_and_convergent_mode(cg_rule: str) -> None:
    loss_fn, _, _, _ = _make_quadratic(dim=10, cond=20.0)
    x = torch.nn.Parameter(torch.zeros(10))
    opt = MBCGDP([x], cg_rule=cg_rule, safeguard="clipping", sps_c=1.0, gamma=0.5, delta=0.5)
    init_loss = float(loss_fn(x).item())

    for _ in range(30):

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn(x)
            loss.backward()
            return loss

        opt.step(closure=closure, eval_loss_closure=lambda: loss_fn(x))

    assert float(loss_fn(x).item()) < 1e-3 * init_loss

    # Sprawdzenie Algorithm 2 (`convergent_mode=True`)
    x2 = torch.nn.Parameter(torch.zeros(10))
    opt2 = MBCGDP([x2], cg_rule=cg_rule, convergent_mode=True)
    for _ in range(30):

        def closure2() -> torch.Tensor:
            opt2.zero_grad()
            loss = loss_fn(x2)
            loss.backward()
            return loss

        opt2.step(closure=closure2, eval_loss_closure=lambda: loss_fn(x2))
    assert float(loss_fn(x2).item()) < 1e-2 * init_loss


def test_ml_bfgs_blocks_damping_and_convergence() -> None:
    loss_fn, _, _, _ = _make_quadratic(dim=12, cond=15.0)
    p1 = torch.nn.Parameter(torch.zeros(6))
    p2 = torch.nn.Parameter(torch.zeros(6))
    opt = mLBFGS(
        [{"params": [p1]}, {"params": [p2]}],
        lr=0.05,
        beta=0.9,
        update_freq=5,
        history_size=5,
        sigma_l=0.01,
        sigma_h=1.5,
        tau_0=0.99,
    )
    init_loss = float(loss_fn(torch.cat([p1, p2])).item())

    for _ in range(60):
        opt.zero_grad()
        loss = loss_fn(torch.cat([p1, p2]))
        loss.backward()
        opt.step()

    assert float(loss_fn(torch.cat([p1, p2])).item()) < 1e-3 * init_loss
    # Po 60 krokach przy T=5 historia w obu blokach powinna być niepusta (pierwsza para w t=2T=10)
    assert all(h > 0 for h in opt.last_stats.extra["history_lens"])

    # Weryfikacja granic adaptacyjnego tłumienia równ. (7): sigma_l <= s^T y_hat / ||s||^2 <= sigma_h
    s = torch.randn(10)
    for scale in (-5.0, 0.0, 0.5, 10.0):
        y_hat = mLBFGS._adaptive_damping(s, scale * s, sigma_l=0.01, sigma_h=1.5, tau_0=0.99, eps=1e-12)
        assert y_hat is not None
        mu_hat = float(torch.dot(s, y_hat) / torch.dot(s, s))
        assert 0.01 - 1e-5 <= mu_hat <= 1.5 + 1e-5


@pytest.mark.parametrize("variant", ["adam", "amsgrad", "rmsprop"])
def test_scg_variants_and_schedules(variant: str) -> None:
    loss_fn, _, _, _ = _make_quadratic(dim=10, cond=10.0)
    x = torch.nn.Parameter(torch.zeros(10))
    opt = SCG([x], lr=0.1, gamma=0.1, delta=0.01, variant=variant, schedule="constant")
    init_loss = float(loss_fn(x).item())

    for _ in range(80):
        opt.zero_grad()
        loss = loss_fn(x)
        loss.backward()
        opt.step()

    assert float(loss_fn(x).item()) < 1e-2 * init_loss


@pytest.mark.parametrize("ls_mode", ["armijo", "wolfe"])
def test_multibatch_lbfgs_converges(ls_mode: str) -> None:
    loss_fn, _, _, _ = _make_quadratic(dim=10, cond=20.0)
    x = torch.nn.Parameter(torch.zeros(10))
    opt = MultiBatchLBFGS([x], lr=1.0, history_size=10, line_search=ls_mode, alpha_min=0.05)
    init_loss = float(loss_fn(x).item())

    for _ in range(25):

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn(x)
            loss.backward()
            return loss

        opt.step(closure=closure, eval_loss_closure=lambda: loss_fn(x), use_cached_overlap=False)

    assert float(loss_fn(x).item()) < 1e-3 * init_loss
