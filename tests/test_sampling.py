"""Testy dla Dynamic Sampling (Zhang & Li 2025) oraz Data Persistency / Overlap (Lapucci & Pucci 2026)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stoch_opt.sampling.dynamic_sampling import (
    DynamicBatchController,
    EpsilonSchedule,
    compute_per_sample_grads,
)
from stoch_opt.sampling.overlap_sampler import OverlapBatchSampler, OverlapReplayBuffer


def test_dynamic_batch_controller_finite_and_infinite() -> None:
    sched = EpsilonSchedule(kind="hybrid", c=10.0, kappa=0.01, decay=0.99)
    assert sched(0) == 10.0
    assert sched(100) < sched(1)

    # Tryb skończonego N (równ. 3.3)
    ctrl = DynamicBatchController(
        initial_batch_size=8, dataset_size=1000, max_batch_size=256, eps_schedule=sched
    )
    valid, nk, _ = ctrl.check_and_update(sample_var=1.0, step=0)
    assert valid is True and nk == 8

    # Duża wariancja wymusza wzrost N_k
    valid2, nk2, _ = ctrl.check_and_update(sample_var=5000.0, step=1)
    assert valid2 is False and nk2 > 8 and nk2 <= 256

    # Tryb RL (N -> inf)
    ctrl_rl = DynamicBatchController(
        initial_batch_size=16, dataset_size=None, max_batch_size=128, eps_schedule=sched
    )
    valid_rl, nk_rl, _ = ctrl_rl.check_and_update(sample_var=1000.0, step=1)
    assert valid_rl is False and 16 < nk_rl <= 128


def test_per_sample_grads_vmap_matches_loop() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 8), nn.SiLU(), nn.Linear(8, 3))
    x = torch.randn(10, 6)
    y = torch.randint(0, 3, (10,))

    def loss_ps(out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(out, tgt, reduction="none")

    g_vmap = compute_per_sample_grads(model, loss_ps, x, y)
    assert g_vmap.shape[0] == 10

    # Porównanie średniej gradientów per-sample ze standardowym backward()
    model.zero_grad()
    loss_ps(model(x), y).mean().backward()
    g_mean_ref = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
    assert torch.allclose(g_vmap.mean(dim=0), g_mean_ref, atol=1e-5)


def test_overlap_batch_sampler_50_percent_persistency() -> None:
    sampler = OverlapBatchSampler(dataset_size=40, batch_size=8, shuffle=True, drop_last=True, seed=7)
    batches = list(sampler)
    # 40 / 4 = 10 kroków na epokę (każda pół-paczka ma rozmiar 4)
    assert len(batches) == 10
    assert batches[0][0] == [] and len(batches[0][1]) == 4
    for k in range(1, len(batches)):
        ov_k, new_k = batches[k]
        assert len(ov_k) == 4 and len(new_k) == 4
        # Dokładnie R_{k-1} == S_{k-1}
        assert ov_k == batches[k - 1][1]
        # Połowy są rozłączne w obrębie jednej epoki
        assert set(ov_k).isdisjoint(set(new_k))


def test_overlap_replay_buffer_modes() -> None:
    buf = OverlapReplayBuffer(capacity=100, state_shape=(4,), seed=123)
    for i in range(20):
        s = np.full(4, float(i), dtype=np.float32)
        buf.push(s, i % 2, 1.0, s + 1.0, False)

    ov1, new1 = buf.sample_overlapping(batch_size=8)
    assert ov1 is None and len(new1) == 4
    ov2, new2 = buf.sample_overlapping(batch_size=8)
    assert ov2 is not None and len(ov2) == 4 and len(new2) == 4
    assert torch.allclose(ov2.states, new1.states)

    # Tryb strumieniowy Rafati & Marcia (opróżnianie po kroku)
    buf.reset_overlap()
    ov_a, cur_a = buf.pop_all_as_overlap()
    assert ov_a is None and len(cur_a) == 20 and len(buf) == 0


def test_sparse_tensor_dataset_and_collate_subset() -> None:
    import scipy.sparse as sp

    from stoch_opt.sampling.overlap_sampler import collate_subset
    from stoch_opt.tasks.supervised.datasets import SparseTensorDataset

    dense = np.eye(10, dtype=np.float32)
    y = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(10)], dtype=np.float32)
    ds = SparseTensorDataset(sp.csr_matrix(dense), y)
    assert len(ds) == 10
    x0, y0 = ds[0]
    assert x0.shape == (10,) and float(y0.item()) == 1.0
    batch = collate_subset(ds, [1, 3, 5])
    assert batch is not None
    xb, yb = batch
    assert xb.shape == (3, 10) and yb.shape == (3,)
    assert torch.allclose(xb, torch.from_numpy(dense[[1, 3, 5]]))


def test_make_env_classic_and_atari_wrapper() -> None:
    from stoch_opt.tasks.rl.envs import is_atari_env, make_env

    assert not is_atari_env("CartPole-v1")
    assert is_atari_env("ALE/Pong-v5")
    env = make_env("CartPole-v1")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4,)
    env.close()

