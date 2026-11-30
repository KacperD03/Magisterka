"""Testy matematyczne dla zwartej reprezentacji B_k (Byrd-Nocedal-Schnabel) i solwera FISTA."""

from __future__ import annotations

import torch

from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.proximal.fista import CompactLBFGSHessian, prox_l1, solve_prox_subproblem_fista


def _explicit_bfgs_matrix(
    s_hist: list[torch.Tensor], y_hist: list[torch.Tensor]
) -> torch.Tensor:
    """Jawnie konstruuje macierz B_k z równań (3.25)-(3.27) Zhang & Li (2025) w float64."""
    d = s_hist[0].numel()
    s_last = s_hist[-1].double()
    y_last = y_hist[-1].double()
    gamma_inv = float(torch.dot(y_last, y_last) / torch.dot(s_last, y_last))
    B = gamma_inv * torch.eye(d, dtype=torch.float64)
    for s, y in zip(s_hist, y_hist, strict=True):
        s64 = s.double()
        y64 = y.double()
        Bs = B @ s64
        B = B - torch.outer(Bs, Bs) / torch.dot(s64, Bs) + torch.outer(y64, y64) / torch.dot(s64, y64)
    return B


def test_compact_hessian_matches_explicit_and_inverts_two_loop() -> None:
    torch.manual_seed(0)
    d = 25
    # Tworzymy dodatnio określoną macierz A, aby pary (s, y = A s) spełniały s^T y > 0
    M = torch.randn(d, d, dtype=torch.float64)
    A = M.T @ M + 0.5 * torch.eye(d, dtype=torch.float64)

    param = torch.nn.Parameter(torch.zeros(d, dtype=torch.float64))
    opt = ProxDLmLBFGS([param], history_size=5, curv_c=0.1)

    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    for _ in range(5):
        s = torch.randn(d, dtype=torch.float64)
        y_tilde = A @ s
        assert opt.update_curvature(s, y_tilde)
        s_hist.append(opt._s_history[-1])
        y_hist.append(opt._y_history[-1])

    compact = CompactLBFGSHessian(s_hist, y_hist)
    B_dense = _explicit_bfgs_matrix(s_hist, y_hist)

    v = torch.randn(d, dtype=torch.float64)
    Bv_compact = compact.matvec(v)
    Bv_dense = B_dense @ v
    assert torch.allclose(Bv_compact, Bv_dense, atol=1e-9, rtol=1e-9)

    # Sprawdzenie odwrotności: B_k (H_k v) == v oraz H_k (B_k v) == v
    Hv = opt.apply_inv_hessian(v)
    assert torch.allclose(compact.matvec(Hv), v, atol=1e-9, rtol=1e-9)
    assert torch.allclose(opt.apply_inv_hessian(Bv_compact), v, atol=1e-9, rtol=1e-9)

    # Sprawdzenie wektoryzowanego apply_inv_hessian na macierzy (M, d)
    V = torch.randn(12, d, dtype=torch.float64)
    HV_batch = opt.apply_inv_hessian(V)
    for i in range(12):
        assert torch.allclose(HV_batch[i], opt.apply_inv_hessian(V[i]), atol=1e-10)


def test_fista_satisfies_kkt_conditions_for_scaled_prox_l1() -> None:
    torch.manual_seed(1)
    d = 15
    M = torch.randn(d, d, dtype=torch.float64)
    A = M.T @ M + 1.0 * torch.eye(d, dtype=torch.float64)

    s_hist, y_hist = [], []
    for _ in range(4):
        s = torch.randn(d, dtype=torch.float64)
        s_hist.append(s)
        y_hist.append(A @ s)

    hessian = CompactLBFGSHessian(s_hist, y_hist)
    x_k = torch.randn(d, dtype=torch.float64)
    g_k = torch.randn(d, dtype=torch.float64)
    l1_lambda = 0.5

    z_k, _, n_iters = solve_prox_subproblem_fista(
        x_k=x_k,
        g_k=g_k,
        hessian=hessian,
        l1_lambda=l1_lambda,
        max_iters=400,
        tol=1e-10,
    )
    assert n_iters > 0

    # Warunek KKT dla min_u { g^T(u-x) + 0.5*(u-x)^T B (u-x) + lam * ||u||_1 }:
    #   r := g + B (z - x)  musi spełniać:
    #     r_i + lam * sign(z_i) == 0 dla z_i != 0
    #     |r_i| <= lam               dla z_i == 0
    r = g_k + hessian.matvec(z_k - x_k)
    nz = z_k.abs() > 1e-6
    zr = ~nz
    if nz.any():
        assert torch.allclose(r[nz] + l1_lambda * torch.sign(z_k[nz]), torch.zeros_like(r[nz]), atol=1e-4)
    if zr.any():
        assert (r[zr].abs() <= l1_lambda + 1e-4).all()


def test_prox_l1_soft_thresholding() -> None:
    x = torch.tensor([-2.0, -0.3, 0.0, 0.4, 3.0])
    out = prox_l1(x, threshold=0.5)
    expected = torch.tensor([-1.5, 0.0, 0.0, 0.0, 2.5])
    assert torch.allclose(out, expected)
