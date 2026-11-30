"""Testy integracyjne end-to-end: SupervisedTrainer (klasyfikacja, regresja, CNN) oraz DQN i A2C (CartPole)."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import TensorDataset

from stoch_opt.models.linear import LinearBinaryClassifier, RegressionMLP
from stoch_opt.models.vision import SmallCNN
from stoch_opt.optimizers.factory import build_optimizer
from stoch_opt.tasks.rl.a2c import A2CConfig, A2CTrainer
from stoch_opt.tasks.rl.dqn import DQNConfig, DQNTrainer
from stoch_opt.tasks.supervised.datasets import load_regression_dataset, load_synthetic_binary
from stoch_opt.tasks.supervised.trainer import SupervisedConfig, SupervisedTrainer
from stoch_opt.utils.seed import set_seed


@pytest.mark.parametrize(
    "opt_name,opt_cfg,use_dyn,l1",
    [
        ("prox_dlmlbfgs", {"alpha_init": 2.0, "history_size": 5, "fista_max_iters": 15}, True, 1e-3),
        ("dlmlbfgs", {"alpha_init": 2.0, "history_size": 5}, False, 0.0),
        ("ponos", {"c": 0.5, "c_p": 0.1, "xi": 1.0}, False, 0.0),
        ("sls", {"c": 0.1, "beta": 0.9}, False, 0.0),
        ("mbcg_dp", {"cg_rule": "fr", "safeguard": "clipping"}, False, 0.0),
        ("ml_bfgs", {"lr": 0.1, "update_freq": 4, "history_size": 5, "num_blocks": 1}, False, 0.0),
        ("scg_adam", {"lr": 0.05, "gamma": 0.1, "delta": 0.01}, False, 0.0),
        ("multibatch_lbfgs", {"lr": 1.0, "history_size": 5, "line_search": "armijo"}, False, 0.0),
        ("adam", {"lr": 0.05}, False, 0.0),
    ],
)
def test_supervised_binary_classification_all_optimizers(
    opt_name: str, opt_cfg: dict, use_dyn: bool, l1: float
) -> None:
    set_seed(42)
    tr, te, dim = load_synthetic_binary(n_samples=320, n_features=12, seed=42)
    model = LinearBinaryClassifier(dim, bias=True)
    cfg_copy = dict(opt_cfg)
    if opt_name == "prox_dlmlbfgs":
        cfg_copy["l1_lambda"] = l1
    opt = build_optimizer(opt_name, model, cfg_copy)

    sup_cfg = SupervisedConfig(
        epochs=3,
        batch_size=32,
        loss_name="sigmoid_pm1",
        l1_lambda=l1,
        use_dynamic_sampling=use_dyn,
        dynamic_eps_c=50.0,
        dynamic_var_subsample=16,
        seed=42,
    )
    trainer = SupervisedTrainer(model, opt, tr, te, sup_cfg)
    records = trainer.fit()
    assert len(records) == 4  # epoka 0 + 3 epoki
    assert records[-1]["train_loss"] < records[0]["train_loss"]
    assert records[-1]["ifo_samples"] > 0


def test_supervised_regression_and_small_cnn_smoke() -> None:
    set_seed(0)
    tr, te, dim = load_regression_dataset("synthetic_regression", n_samples=256, n_features=8, seed=0)
    model = RegressionMLP(dim, hidden_dims=(32, 32), activation="swish")
    opt = build_optimizer("ponos", model)
    trainer = SupervisedTrainer(
        model, opt, tr, te, SupervisedConfig(epochs=3, batch_size=32, loss_name="mse", seed=0)
    )
    rec = trainer.fit()
    assert rec[-1]["train_loss"] < rec[0]["train_loss"]

    # Smoke test na małym CNN (GroupNorm, bez BatchNorm) z mL-BFGS (2 bloki)
    x_img = torch.randn(64, 1, 16, 16)
    y_img = torch.randint(0, 4, (64,))
    ds = TensorDataset(x_img, y_img)
    cnn = SmallCNN(in_channels=1, num_classes=4, activation="swish", use_group_norm=True, base_channels=8)
    opt_cnn = build_optimizer("ml_bfgs", cnn, {"lr": 0.05, "update_freq": 2, "num_blocks": 2})
    tr_cnn = SupervisedTrainer(
        cnn, opt_cnn, ds, ds, SupervisedConfig(epochs=3, batch_size=16, loss_name="cross_entropy", seed=0)
    )
    rec_cnn = tr_cnn.fit()
    assert rec_cnn[-1]["ifo_samples"] > 0


@pytest.mark.parametrize(
    "opt_name,opt_cfg",
    [
        ("adam", {"lr": 1e-3}),
        ("ml_bfgs", {"lr": 0.01, "update_freq": 5, "history_size": 5}),
        ("scg_adam", {"lr": 1e-3, "gamma": 0.1, "delta": 0.01}),
        ("ponos", {"c": 0.5, "c_p": 0.1, "eta_max": 1.0}),
        ("mbcg_dp", {"cg_rule": "fr", "alpha_max": 1.0}),
        ("multibatch_lbfgs", {"lr": 0.5, "history_size": 5, "line_search": "armijo"}),
        ("dlmlbfgs", {"alpha_init": 1.0, "history_size": 5}),
    ],
)
def test_dqn_cartpole_smoke_all_optimizers(opt_name: str, opt_cfg: dict) -> None:
    cfg = DQNConfig(
        env_id="CartPole-v1",
        optimizer_name=opt_name,
        optimizer_cfg=opt_cfg,
        total_steps=260,
        learning_starts=64,
        train_freq=4,
        batch_size=32,
        buffer_size=500,
        target_update_freq=20,
        hidden_dims=(32, 32),
        seed=42,
    )
    trainer = DQNTrainer(cfg)
    records = trainer.train()
    assert trainer._updates > 0
    assert trainer._ifo_samples > 0
    assert len(records) >= 1


@pytest.mark.parametrize(
    "opt_name,opt_cfg",
    [
        ("adam", {"lr": 3e-3}),
        ("scg_adam", {"lr": 3e-3, "gamma": 0.1, "delta": 0.01}),
        ("ml_bfgs", {"lr": 0.01, "update_freq": 3, "history_size": 5}),
        ("ponos", {"c": 0.5, "eta_max": 1.0}),
        ("dlmlbfgs", {"alpha_init": 1.0, "history_size": 5}),
    ],
)
def test_a2c_cartpole_smoke_all_optimizers(opt_name: str, opt_cfg: dict) -> None:
    cfg = A2CConfig(
        env_id="CartPole-v1",
        optimizer_name=opt_name,
        optimizer_cfg=opt_cfg,
        total_steps=260,
        rollout_steps=32,
        hidden_dims=(32, 32),
        seed=42,
    )
    trainer = A2CTrainer(cfg)
    records = trainer.train()
    assert trainer._updates > 0
    assert trainer._ifo_samples > 0
    assert len(records) >= 1
