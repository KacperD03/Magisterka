"""Seryjny runner eksperymentów (multi-optimizer x multi-seed) z automatyczną agregacją mean +/- std.

Obsługiwane zestawy (`--suite`):
    - sanity           : Funkcja kwadratowa (cond=50) + Rosenbrock (wykresy do Rozdziału 4)
    - libsvm           : Reprodukcja Zhang & Li (2025) sekcja 5.1 (ijcnn1, w8a; wypukła + niewypukła)
    - regression       : California Housing + RegressionMLP (Swish)
    - mnist            : Reprodukcja Zhang & Li (2025) sekcja 5.2 (MNISTSwishMLP)
    - mnist_ablations  : Ablacje: (a) wrażliwość na lr, (b) Swish vs ReLU, (c) L1 FISTA vs h=0
    - fashion_cnn      : Fashion-MNIST + SmallCNN (zalecane GPU / Colab)
    - cifar10_cnn      : CIFAR-10 + SmallCNN (zalecane GPU / Colab)
    - rl_cartpole      : CartPole-v1 (DQN oraz A2C)
    - rl_mountaincar   : MountainCar-v0 (Double DQN ze wspomaganiem energii)
    - rl_lunarlander   : LunarLander-v3 (Double DQN)
    - rl_atari_smoke   : Szybki smoke-test ALE/Pong-v5 (NatureCNN, 1500 kroków)
    - rl_atari         : Pełny eksperyment Atari ALE/Pong-v5 (zalecane GPU / Colab)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from stoch_opt.models.linear import LinearBinaryClassifier, RegressionMLP
from stoch_opt.models.vision import MNISTSwishMLP, SmallCNN
from stoch_opt.optimizers.factory import build_optimizer
from stoch_opt.tasks.rl.a2c import A2CConfig, A2CTrainer
from stoch_opt.tasks.rl.dqn import DQNConfig, DQNTrainer
from stoch_opt.tasks.supervised.datasets import (
    load_libsvm_dataset,
    load_regression_dataset,
    load_vision_dataset,
)
from stoch_opt.tasks.supervised.trainer import SupervisedConfig, SupervisedTrainer
from stoch_opt.utils.metrics import MetricsLogger
from stoch_opt.utils.seed import set_seed

# Domyślne konfiguracje optymalizatorów dla uczenia nadzorowanego
SUPERVISED_PRESETS: dict[str, dict[str, Any]] = {
    "sgd": {"lr": 0.05, "momentum": 0.9},
    "adam": {"lr": 1e-3},
    "adamw": {"lr": 1e-3, "weight_decay": 1e-2},
    "prox_dlmlbfgs": {
        "alpha_init": 5.0,
        "beta": 0.5,
        "armijo_t": 0.45,
        "history_size": 5,
        "curv_c": 0.1,
        "use_line_search": True,
        "fista_max_iters": 25,
    },
    "dlmlbfgs": {
        "alpha_init": 5.0,
        "beta": 0.5,
        "armijo_t": 0.45,
        "history_size": 5,
        "curv_c": 0.1,
        "l1_lambda": 0.0,
        "use_line_search": True,
    },
    "ponos": {"c": 0.5, "c_p": 0.1, "delta": 0.5, "xi": 1.0, "eta_max": 10.0},
    "sls": {"c": 0.1, "beta": 0.9, "gamma": 2.0, "eta_max": 1.0, "reset_option": 2},
    "mbcg_dp": {
        "cg_rule": "fr",
        "safeguard": "clipping",
        "gamma": 0.5,
        "delta": 0.5,
        "xi": 1.0,
        "sps_c": 1.0,
        "alpha_max": 10.0,
    },
    "ml_bfgs": {
        "lr": 0.05,
        "beta": 0.99,
        "update_freq": 20,
        "history_size": 10,
        "sigma_l": 0.01,
        "sigma_h": 1.5,
        "tau_0": 0.99,
        "momentum": 0.9,
        "num_blocks": 1,
        "max_step_norm": 10.0,
    },
    "scg_adam": {
        "lr": 1e-3,
        "beta": 0.9,
        "theta": 0.999,
        "gamma": 0.1,
        "delta": 0.01,
        "variant": "adam",
        "schedule": "constant",
    },
}

# Domyślne konfiguracje optymalizatorów dla Deep RL (DQN / A2C)
RL_DQN_PRESETS: dict[str, dict[str, Any]] = {
    "adam": {"lr": 1e-3},
    "rmsprop": {"lr": 1e-3, "alpha": 0.99},
    "scg_adam": {"lr": 1e-3, "beta": 0.9, "theta": 0.999, "gamma": 0.1, "delta": 0.01},
    "ml_bfgs": {
        "lr": 0.005,
        "beta": 0.99,
        "update_freq": 25,
        "history_size": 10,
        "sigma_l": 0.01,
        "sigma_h": 1.5,
        "tau_0": 0.99,
        "num_blocks": 1,
        "max_step_norm": 10.0,
    },
    "ponos": {"c": 0.5, "c_p": 0.2, "delta": 0.5, "xi": 0.9, "eta_max": 1.0},
    "sls": {"c": 0.1, "beta": 0.9, "gamma": 1.5, "eta_max": 0.5},
    "mbcg_dp": {"cg_rule": "fr", "safeguard": "clipping", "sps_c": 1.0, "alpha_max": 0.5},
    "multibatch_lbfgs": {
        "lr": 0.5,
        "history_size": 10,
        "line_search": "armijo",
        "alpha_min": 0.01,
        "max_step_norm": 5.0,
    },
    "dlmlbfgs": {
        "alpha_init": 1.0,
        "beta": 0.5,
        "armijo_t": 0.2,
        "history_size": 5,
        "curv_c": 0.1,
        "l1_lambda": 0.0,
        "use_line_search": True,
    },
}

RL_A2C_PRESETS: dict[str, dict[str, Any]] = {
    "adam": {"lr": 3e-3},
    "rmsprop": {"lr": 3e-3, "alpha": 0.99},
    "scg_adam": {"lr": 3e-3, "beta": 0.9, "theta": 0.999, "gamma": 0.1, "delta": 0.01},
    "ml_bfgs": {
        "lr": 0.01,
        "beta": 0.99,
        "update_freq": 15,
        "history_size": 10,
        "sigma_l": 0.01,
        "sigma_h": 1.5,
        "tau_0": 0.99,
        "num_blocks": 1,
        "max_step_norm": 5.0,
    },
    "ponos": {"c": 0.5, "delta": 0.5, "xi": 0.9, "eta_max": 0.2, "use_polyak": False},
    "sls": {"c": 0.1, "beta": 0.9, "gamma": 1.5, "eta_max": 0.2},
    "dlmlbfgs": {
        "alpha_init": 0.5,
        "beta": 0.5,
        "armijo_t": 0.2,
        "history_size": 5,
        "curv_c": 0.1,
        "l1_lambda": 0.0,
        "use_line_search": True,
    },
}


def _save_summary_table(rows: list[dict[str, Any]], out_dir: Path, group_cols: list[str]) -> None:
    """Tworzy summary.csv (surowe i zagregowane mean +/- std) oraz summary.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "runs_raw.csv", index=False)

    metric_cols = [c for c in df.columns if c not in (*group_cols, "seed")]
    agg_rows: list[dict[str, Any]] = []
    md_rows: list[dict[str, str]] = []

    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row_num: dict[str, Any] = dict(zip(group_cols, keys, strict=True))
        row_md: dict[str, str] = {k: str(v) for k, v in row_num.items()}
        row_num["n_seeds"] = len(grp)
        for col in metric_cols:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if len(vals) == 0:
                continue
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row_num[f"{col}_mean"] = mean_v
            row_num[f"{col}_std"] = std_v
            if abs(mean_v) >= 100:
                row_md[col] = f"{mean_v:.1f} ± {std_v:.1f}"
            else:
                row_md[col] = f"{mean_v:.4f} ± {std_v:.4f}"
        agg_rows.append(row_num)
        md_rows.append(row_md)

    pd.DataFrame(agg_rows).to_csv(out_dir / "summary.csv", index=False)
    md_df = pd.DataFrame(md_rows)
    headers = list(md_df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in md_df.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Suite 1: Sanity checks (Quadratic + Rosenbrock) do Rozdziału 4
# ---------------------------------------------------------------------------
def run_sanity_suite(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    dim = 20
    q, _ = torch.linalg.qr(torch.randn(dim, dim))
    A = q @ torch.diag(torch.linspace(1.0, 50.0, dim)) @ q.T
    x_star = torch.randn(dim)

    def quad_loss(x: torch.Tensor) -> torch.Tensor:
        d = x - x_star
        return 0.5 * (d @ (A @ d))

    def rosen_loss(x: torch.Tensor) -> torch.Tensor:
        return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2

    configs = [
        ("sgd", {"lr": 0.02, "momentum": 0.9}),
        ("adam", {"lr": 0.1}),
        ("dlmlbfgs", {"alpha_init": 1.0, "history_size": 5, "curv_c": 0.1}),
        ("ponos", {"c": 0.5, "c_p": 0.1, "delta": 0.5, "xi": 0.85, "eta_max": 10.0}),
        ("sls", {"c": 0.1, "beta": 0.9, "gamma": 2.0, "eta_max": 1.0}),
        ("mbcg_dp", {"cg_rule": "fr", "safeguard": "clipping", "sps_c": 1.0, "xi": 0.85}),
        ("ml_bfgs", {"lr": 0.02, "beta": 0.9, "update_freq": 5, "history_size": 5}),
        ("scg_adam", {"lr": 0.1, "gamma": 0.1, "delta": 0.01}),
        ("multibatch_lbfgs", {"lr": 1.0, "history_size": 10, "line_search": "armijo", "alpha_min": 1e-4}),
    ]

    summary_rows: list[dict[str, Any]] = []
    for prob_name, fn, init_vec, n_iters in [
        ("quadratic_cond50", quad_loss, torch.zeros(dim), 80),
        ("rosenbrock_2d", rosen_loss, torch.tensor([-1.2, 1.0]), 120),
    ]:
        for opt_name, ocfg in configs:
            if prob_name == "rosenbrock_2d" and opt_name in ("sgd", "ml_bfgs"):
                ocfg = dict(ocfg, lr=0.001)
            p = torch.nn.Parameter(init_vec.clone())

            class _Wrap(torch.nn.Module):
                def __init__(self, param: torch.nn.Parameter) -> None:
                    super().__init__()
                    self.p = param

            model = _Wrap(p)
            opt = build_optimizer(opt_name, model, ocfg)
            logger = MetricsLogger(metadata={"problem": prob_name, "optimizer": opt_name})
            init_val = float(fn(p).item())
            logger.log(iter=0, loss=init_val, step_size=0.0)

            uses_closure = opt_name in ("dlmlbfgs", "ponos", "sls", "mbcg_dp", "multibatch_lbfgs")
            for it in range(1, n_iters + 1):
                if uses_closure:

                    def cl(m=model, f=fn, o=opt) -> torch.Tensor:
                        o.zero_grad()
                        lv = f(m.p)
                        lv.backward()
                        return lv

                    if opt_name == "multibatch_lbfgs":
                        opt.step(closure=cl, eval_loss_closure=lambda m=model, f=fn: f(m.p), use_cached_overlap=False)
                    else:
                        opt.step(closure=cl, eval_loss_closure=lambda m=model, f=fn: f(m.p))
                    lr_used = opt.last_stats.step_size
                else:
                    opt.zero_grad()
                    lv = fn(model.p)
                    lv.backward()
                    opt.step()
                    lr_used = float(opt.param_groups[0].get("lr", 0.0))

                cur_val = float(fn(model.p).item())
                if not np.isfinite(cur_val):
                    cur_val = float("nan")
                    logger.log(iter=it, loss=cur_val, step_size=lr_used)
                    break
                logger.log(iter=it, loss=cur_val, step_size=lr_used)

            logger.save(out_dir, stem=f"{prob_name}_{opt_name}")
            final_val = float(fn(model.p).item())
            summary_rows.append(
                {
                    "problem": prob_name,
                    "optimizer": opt_name,
                    "seed": 42,
                    "init_loss": init_val,
                    "final_loss": final_val,
                    "ratio_final_to_init": final_val / max(init_val, 1e-12),
                    "wall_time_s": logger.elapsed,
                }
            )
            print(f"[sanity/{prob_name}] {opt_name:18s}: {init_val:.4e} -> {final_val:.4e} ({logger.elapsed:.3f}s)")

    _save_summary_table(summary_rows, out_dir, group_cols=["problem", "optimizer"])


# ---------------------------------------------------------------------------
# Wspólna funkcja uruchamiania zadań nadzorowanych
# ---------------------------------------------------------------------------
def _run_supervised_grid(
    suite_name: str,
    dataset_loader,
    model_builder,
    loss_name: str,
    optimizers: list[str],
    seeds: list[int],
    epochs: int,
    batch_size: int,
    l1_lambda: float,
    out_dir: Path,
    device: str = "cpu",
    preset_overrides: dict[str, dict[str, Any]] | None = None,
    dynamic_eps_kind: str = "hybrid",
    dynamic_var_subsample: int = 64,
    tag: str = "",
    skip_existing: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overrides = preset_overrides or {}

    for opt_name in optimizers:
        for seed in seeds:
            prefix = f"{tag}_{opt_name}_seed{seed}" if tag else f"{opt_name}_seed{seed}"
            csv_path = out_dir / f"{prefix}.csv"
            if skip_existing and csv_path.exists() and csv_path.stat().st_size > 0:
                df_cached = pd.read_csv(csv_path)
                if len(df_cached) >= epochs + 1:
                    last_r = df_cached.iloc[-1].to_dict()
                    tail_metrics = df_cached["test_metric"].iloc[1:].dropna()
                    best_m = (
                        float(tail_metrics.min())
                        if loss_name == "mse"
                        else float(tail_metrics.max())
                    ) if len(tail_metrics) > 0 else float("nan")
                    rows.append(
                        {
                            "task": tag or suite_name,
                            "optimizer": opt_name,
                            "seed": seed,
                            "final_train_loss": float(last_r["train_loss"]),
                            "final_test_loss": float(last_r["test_loss"]),
                            "final_test_metric": float(last_r["test_metric"]),
                            "best_test_metric": best_m,
                            "ifo_samples": float(last_r["ifo_samples"]),
                            "wall_time_s": float(last_r["wall_time_s"]),
                            "mean_step_size": float(last_r["mean_step_size"]),
                            "mean_backtracks": float(last_r["mean_backtracks"]),
                            "final_batch_size": float(last_r["batch_size"]),
                            "sparsity": float(last_r["sparsity"]),
                        }
                    )
                    print(f"[{suite_name}/{prefix}] CACHED (pominięto przeliczenie)")
                    continue

            set_seed(seed)
            train_ds, test_ds, meta = dataset_loader(seed)
            model = model_builder(meta)
            opt_cfg = dict(SUPERVISED_PRESETS.get(opt_name, {}))
            opt_cfg.update(overrides.get(opt_name, {}))

            eff_l1 = l1_lambda if opt_name == "prox_dlmlbfgs" else 0.0
            if opt_name == "prox_dlmlbfgs":
                opt_cfg["l1_lambda"] = l1_lambda
            if opt_name in ("ponos", "ponos_prec", "sls"):
                opt_cfg["batch_size"] = batch_size
                opt_cfg["dataset_size"] = len(train_ds)

            opt = build_optimizer(opt_name, model, opt_cfg)
            use_dyn = opt_name == "prox_dlmlbfgs"
            sup_cfg = SupervisedConfig(
                epochs=epochs,
                batch_size=batch_size,
                loss_name=loss_name,
                l1_lambda=eff_l1,
                use_dynamic_sampling=use_dyn,
                dynamic_eps_kind=dynamic_eps_kind,
                dynamic_var_subsample=dynamic_var_subsample,
                device=device,
                seed=seed,
            )
            trainer = SupervisedTrainer(model, opt, train_ds, test_ds, sup_cfg)
            recs = trainer.fit()
            trainer.logger.save(out_dir, stem=prefix)

            last = recs[-1]
            best_metric = (
                min(r["test_metric"] for r in recs[1:])
                if loss_name == "mse"
                else max(r["test_metric"] for r in recs[1:])
            )
            row = {
                "task": tag or suite_name,
                "optimizer": opt_name,
                "seed": seed,
                "final_train_loss": last["train_loss"],
                "final_test_loss": last["test_loss"],
                "final_test_metric": last["test_metric"],
                "best_test_metric": best_metric,
                "ifo_samples": last["ifo_samples"],
                "wall_time_s": last["wall_time_s"],
                "mean_step_size": last["mean_step_size"],
                "mean_backtracks": last["mean_backtracks"],
                "final_batch_size": last["batch_size"],
                "sparsity": last["sparsity"],
            }
            rows.append(row)
            print(
                f"[{suite_name}/{prefix}] train_loss={last['train_loss']:.4f} "
                f"test_metric={last['test_metric']:.4f} IFO={last['ifo_samples']} "
                f"time={last['wall_time_s']:.2f}s"
            )
    return rows


def _mnist_as_tensor_datasets(
    subset_size: int | None = None, device: str | None = None
) -> tuple[torch.utils.data.TensorDataset, torch.utils.data.TensorDataset]:
    """Ładuje MNIST jako znormalizowany TensorDataset (na GPU od razu w VRAM -> 0 kopii CPU->GPU)."""
    tr_ds, te_ds, _, _ = load_vision_dataset("mnist", data_dir="data", download=True, as_tensor=True, device=device)
    assert isinstance(tr_ds, torch.utils.data.TensorDataset)
    assert isinstance(te_ds, torch.utils.data.TensorDataset)
    if subset_size is not None and subset_size < len(tr_ds):
        x_tr, y_tr = tr_ds.tensors
        tr_ds = torch.utils.data.TensorDataset(x_tr[:subset_size], y_tr[:subset_size])
    return tr_ds, te_ds


def run_libsvm_suite(out_dir: Path, seeds: list[int], epochs: int, device: str) -> None:
    optimizers = ["sgd", "adam", "prox_dlmlbfgs", "dlmlbfgs", "ponos", "sls", "mbcg_dp", "ml_bfgs", "scg_adam"]
    all_rows: list[dict[str, Any]] = []
    # Reprodukcja sekcji 5.1 Zhang & Li (2025): ijcnn1 i w8a dla straty wypukłej i niewypukłej
    for ds_name in ["ijcnn1", "w8a"]:
        tr_cached, te_cached, dim = load_libsvm_dataset(ds_name, data_dir="data/libsvm", download=True)
        l1_lam = 0.01 / len(tr_cached)
        for loss_name in ["sigmoid_pm1", "logistic_pm1"]:
            tag = f"{ds_name}_{loss_name}"
            overrides = {
                "sgd": {"lr": 0.5, "momentum": 0.9},
                "adam": {"lr": 0.05},
                "scg_adam": {"lr": 0.05, "gamma": 0.1, "delta": 0.01},
                "ml_bfgs": {"lr": 0.2, "update_freq": 20, "history_size": 5, "momentum": 0.5, "max_step_norm": 10.0},
                "prox_dlmlbfgs": {"alpha_init": 5.0, "history_size": 5, "curv_c": 0.1, "fista_max_iters": 15},
            }
            rows = _run_supervised_grid(
                suite_name="libsvm",
                dataset_loader=lambda _s, tr=tr_cached, te=te_cached, d=dim: (tr, te, d),
                model_builder=lambda d: LinearBinaryClassifier(d, bias=False),
                loss_name=loss_name,
                optimizers=optimizers,
                seeds=seeds,
                epochs=epochs,
                batch_size=128,
                l1_lambda=l1_lam,
                out_dir=out_dir,
                device=device,
                preset_overrides=overrides,
                dynamic_eps_kind="geometric",
                dynamic_var_subsample=64,
                tag=tag,
            )
            all_rows.extend(rows)
    _save_summary_table(all_rows, out_dir, group_cols=["task", "optimizer"])


def run_regression_suite(out_dir: Path, seeds: list[int], epochs: int, device: str) -> None:
    optimizers = ["sgd", "adam", "adamw", "prox_dlmlbfgs", "dlmlbfgs", "ponos", "sls", "mbcg_dp", "ml_bfgs", "scg_adam"]
    overrides = {
        "sgd": {"lr": 0.01, "momentum": 0.9},
        "adam": {"lr": 1e-3},
        "adamw": {"lr": 1e-3, "weight_decay": 1e-3},
        "ml_bfgs": {"lr": 0.01, "sigma_l": 0.1, "update_freq": 20, "history_size": 10, "momentum": 0.5, "max_step_norm": 10.0},
        "prox_dlmlbfgs": {"alpha_init": 2.0, "history_size": 5, "curv_c": 0.1, "fista_max_iters": 15},
        "dlmlbfgs": {"alpha_init": 2.0, "history_size": 5, "curv_c": 0.1},
    }
    rows = _run_supervised_grid(
        suite_name="regression",
        dataset_loader=lambda s: load_regression_dataset("california_housing", seed=s),
        model_builder=lambda d: RegressionMLP(d, hidden_dims=(64, 64), activation="swish"),
        loss_name="mse",
        optimizers=optimizers,
        seeds=seeds,
        epochs=epochs,
        batch_size=128,
        l1_lambda=1e-4,
        out_dir=out_dir,
        device=device,
        preset_overrides=overrides,
        tag="california_housing",
    )
    _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])


def run_mnist_suite(
    out_dir: Path,
    seeds: list[int],
    epochs: int,
    device: str,
    subset_size: int | None = None,
    skip_existing: bool = True,
) -> None:
    tr_ds, te_full = _mnist_as_tensor_datasets(subset_size=subset_size, device=device)

    optimizers = ["sgd", "adam", "adamw", "prox_dlmlbfgs", "dlmlbfgs", "ponos", "sls", "mbcg_dp", "ml_bfgs", "scg_adam"]
    l1_lam = 0.01 / len(tr_ds)
    overrides = {
        "sgd": {"lr": 0.05, "momentum": 0.9},
        "adam": {"lr": 1e-3},
        "adamw": {"lr": 1e-3, "weight_decay": 1e-2},
        "ml_bfgs": {"lr": 0.05, "sigma_l": 0.1, "update_freq": 25, "history_size": 10, "momentum": 0.9, "max_step_norm": 10.0},
        "prox_dlmlbfgs": {"alpha_init": 5.0, "history_size": 5, "curv_c": 0.1, "fista_max_iters": 15},
    }
    rows = _run_supervised_grid(
        suite_name="mnist",
        dataset_loader=lambda _s: (tr_ds, te_full, 784),
        model_builder=lambda _d: MNISTSwishMLP(784, (128, 64), 10, activation="swish"),
        loss_name="cross_entropy",
        optimizers=optimizers,
        seeds=seeds,
        epochs=epochs,
        batch_size=128,
        l1_lambda=l1_lam,
        out_dir=out_dir,
        device=device,
        preset_overrides=overrides,
        dynamic_eps_kind="hybrid",
        dynamic_var_subsample=32,
        tag="mnist_mlp_swish",
        skip_existing=skip_existing,
    )
    _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])


def run_mnist_ablations_suite(
    out_dir: Path,
    seeds: list[int],
    epochs: int,
    device: str,
    subset_size: int | None = 12000,
    skip_existing: bool = True,
) -> None:
    """Ablacje na MNIST MLP: (1) wrażliwość na lr, (2) Swish vs ReLU, (3) L1 FISTA vs smooth."""
    tr_ds, te_full = _mnist_as_tensor_datasets(subset_size=subset_size, device=device)
    rows: list[dict[str, Any]] = []

    # 1. Wrażliwość na początkowy learning rate / alpha_init
    lr_grid = [0.001, 0.01, 0.1, 1.0, 5.0]
    for lr_val in lr_grid:
        for opt_name in ["sgd", "adam", "ponos", "mbcg_dp", "dlmlbfgs"]:
            ov: dict[str, dict[str, Any]] = {}
            if opt_name in ("sgd", "adam"):
                ov[opt_name] = {"lr": lr_val}
            elif opt_name == "ponos":
                ov[opt_name] = {"eta_max": max(lr_val, 0.1)}
            elif opt_name == "mbcg_dp":
                ov[opt_name] = {"alpha_max": max(lr_val, 0.1)}
            elif opt_name == "dlmlbfgs":
                ov[opt_name] = {"alpha_init": lr_val}
            r = _run_supervised_grid(
                suite_name="mnist_ablations",
                dataset_loader=lambda _s: (tr_ds, te_full, 784),
                model_builder=lambda _d: MNISTSwishMLP(784, (128, 64), 10, activation="swish"),
                loss_name="cross_entropy",
                optimizers=[opt_name],
                seeds=seeds[:1],
                epochs=epochs,
                batch_size=128,
                l1_lambda=0.0,
                out_dir=out_dir / "lr_sensitivity",
                device=device,
                preset_overrides=ov,
                tag=f"lr_{lr_val}",
                skip_existing=skip_existing,
            )
            for item in r:
                item["ablation"] = "lr_sensitivity"
                item["param_val"] = str(lr_val)
            rows.extend(r)

    # 2. Gładkość: Swish vs ReLU dla metod II rzędu i SLS
    for act in ["swish", "relu"]:
        r = _run_supervised_grid(
            suite_name="mnist_ablations",
            dataset_loader=lambda _s, a=act: (tr_ds, te_full, a),
            model_builder=lambda a: MNISTSwishMLP(784, (128, 64), 10, activation=a),
            loss_name="cross_entropy",
            optimizers=["adam", "dlmlbfgs", "ml_bfgs", "ponos", "mbcg_dp"],
            seeds=seeds,
            epochs=epochs,
            batch_size=128,
            l1_lambda=0.0,
            out_dir=out_dir / "swish_vs_relu",
            device=device,
            preset_overrides={"ml_bfgs": {"lr": 0.01, "sigma_l": 0.1, "momentum": 0.5, "max_step_norm": 10.0}},
            tag=f"act_{act}",
            skip_existing=skip_existing,
        )
        for item in r:
            item["ablation"] = "swish_vs_relu"
            item["param_val"] = act
        rows.extend(r)

    # 3. Regularyzacja proksymalna L1 (FISTA) vs brak regularyzacji
    for lam in [0.0, 1e-5, 1e-4]:
        opt_key = "prox_dlmlbfgs" if lam > 0 else "dlmlbfgs"
        r = _run_supervised_grid(
            suite_name="mnist_ablations",
            dataset_loader=lambda _s: (tr_ds, te_full, 784),
            model_builder=lambda _d: MNISTSwishMLP(784, (128, 64), 10, activation="swish"),
            loss_name="cross_entropy",
            optimizers=[opt_key],
            seeds=seeds,
            epochs=epochs,
            batch_size=128,
            l1_lambda=lam,
            out_dir=out_dir / "l1_prox",
            device=device,
            preset_overrides={"prox_dlmlbfgs": {"fista_max_iters": 15}},
            dynamic_var_subsample=32,
            tag=f"l1_{lam}",
            skip_existing=skip_existing,
        )
        for item in r:
            item["ablation"] = "l1_prox"
            item["param_val"] = str(lam)
        rows.extend(r)

    _save_summary_table(rows, out_dir, group_cols=["ablation", "param_val", "optimizer"])


def run_vision_cnn_suite(
    dataset_name: str,
    out_dir: Path,
    seeds: list[int],
    epochs: int,
    device: str,
    skip_existing: bool = True,
) -> None:
    tr_ds, te_ds, in_ch, n_cls = load_vision_dataset(
        dataset_name, data_dir="data", download=True, as_tensor=True, device=device
    )
    optimizers = ["sgd", "adam", "adamw", "ponos", "sls", "mbcg_dp", "ml_bfgs", "scg_adam", "dlmlbfgs"]
    overrides = {
        "sgd": {"lr": 0.05, "momentum": 0.9},
        "adam": {"lr": 1e-3},
        "adamw": {"lr": 1e-3, "weight_decay": 1e-2},
        "ml_bfgs": {"lr": 0.05, "update_freq": 30, "history_size": 10, "momentum": 0.9, "num_blocks": 2},
        "dlmlbfgs": {"alpha_init": 1.0, "history_size": 5, "curv_c": 0.1},
    }
    rows = _run_supervised_grid(
        suite_name=f"{dataset_name}_cnn",
        dataset_loader=lambda _s: (tr_ds, te_ds, (in_ch, n_cls)),
        model_builder=lambda meta: SmallCNN(
            in_channels=meta[0], num_classes=meta[1], activation="swish", use_group_norm=True
        ),
        loss_name="cross_entropy",
        optimizers=optimizers,
        seeds=seeds,
        epochs=epochs,
        batch_size=128,
        l1_lambda=0.0,
        out_dir=out_dir,
        device=device,
        preset_overrides=overrides,
        tag=f"{dataset_name}_cnn",
        skip_existing=skip_existing,
    )
    _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])


# ---------------------------------------------------------------------------
# Suite RL: CartPole, MountainCar, LunarLander, Atari
# ---------------------------------------------------------------------------
def _run_rl_grid(
    algo: str,
    env_id: str,
    optimizers: list[str],
    seeds: list[int],
    total_steps: int,
    out_dir: Path,
    device: str = "cpu",
    extra_cfg: dict[str, Any] | None = None,
    skip_existing: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    presets = RL_DQN_PRESETS if algo == "dqn" else RL_A2C_PRESETS
    extra = extra_cfg or {}

    for opt_name in optimizers:
        for seed in seeds:
            env_clean = env_id.replace("/", "_")
            stem = f"{algo}_{env_clean}_{opt_name}_seed{seed}"
            csv_path = out_dir / f"{stem}.csv"
            if skip_existing and csv_path.exists() and csv_path.stat().st_size > 0:
                df_c = pd.read_csv(csv_path)
                if not df_c.empty:
                    rets = df_c["episode_return"].to_numpy(dtype=float)
                    tail_n = max(1, min(20, len(rets) // 4 if len(rets) >= 4 else len(rets)))
                    mean_last = float(np.mean(rets[-tail_n:]))
                    best_ma = float(
                        pd.Series(rets).rolling(min(10, len(rets)), min_periods=1).mean().max()
                    )
                    rows.append(
                        {
                            "task": f"{algo}_{env_clean}",
                            "optimizer": opt_name,
                            "seed": seed,
                            "episodes": len(df_c),
                            "mean_last_return": mean_last,
                            "best_ma10_return": best_ma,
                            "ifo_samples": float(df_c["ifo_samples"].iloc[-1]),
                            "wall_time_s": float(df_c["wall_time_s"].iloc[-1]),
                        }
                    )
                    print(f"[{algo}/{env_clean}/{opt_name}/s{seed}] CACHED (pominięto przeliczenie)")
                    continue

            opt_cfg = dict(presets.get(opt_name, {}))
            if algo == "dqn":
                cfg = DQNConfig(
                    env_id=env_id,
                    optimizer_name=opt_name,
                    optimizer_cfg=opt_cfg,
                    total_steps=total_steps,
                    device=device,
                    seed=seed,
                    **extra,
                )
                trainer = DQNTrainer(cfg)
            else:
                cfg = A2CConfig(
                    env_id=env_id,
                    optimizer_name=opt_name,
                    optimizer_cfg=opt_cfg,
                    total_steps=total_steps,
                    device=device,
                    seed=seed,
                    **extra,
                )
                trainer = A2CTrainer(cfg)

            recs = trainer.train()
            trainer.logger.save(out_dir, stem=stem)

            returns = [r["episode_return"] for r in recs] if recs else [float("nan")]
            tail_n = max(1, min(20, len(returns) // 4 if len(returns) >= 4 else len(returns)))
            mean_last = float(np.mean(returns[-tail_n:]))
            best_ma = (
                float(pd.Series(returns).rolling(min(10, len(returns)), min_periods=1).mean().max())
                if recs
                else float("nan")
            )
            row = {
                "task": f"{algo}_{env_clean}",
                "optimizer": opt_name,
                "seed": seed,
                "episodes": len(recs),
                "mean_last_return": mean_last,
                "best_ma10_return": best_ma,
                "ifo_samples": trainer._ifo_samples,
                "wall_time_s": trainer.logger.elapsed,
            }
            rows.append(row)
            print(
                f"[{algo}/{env_clean}/{opt_name}/s{seed}] eps={len(recs)} "
                f"last_ret={mean_last:.1f} best_ma10={best_ma:.1f} "
                f"IFO={trainer._ifo_samples} time={trainer.logger.elapsed:.1f}s"
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Seryjny runner benchmarków pracy magisterskiej.")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=[
            "sanity",
            "libsvm",
            "regression",
            "mnist",
            "mnist_ablations",
            "fashion_cnn",
            "cifar10_cnn",
            "rl_cartpole",
            "rl_mountaincar",
            "rl_lunarlander",
            "rl_atari_smoke",
            "rl_atari",
            "rl_atari_breakout",
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Przelicz od nowa nawet jeśli istnieją zapisane pliki CSV (domyślnie auto-resume).",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out) / args.suite
    skip_existing = not args.overwrite

    if args.suite == "sanity":
        run_sanity_suite(out_dir)
    elif args.suite == "libsvm":
        run_libsvm_suite(out_dir, seeds=args.seeds, epochs=args.epochs or 15, device=device)
    elif args.suite == "regression":
        run_regression_suite(out_dir, seeds=args.seeds, epochs=args.epochs or 25, device=device)
    elif args.suite == "mnist":
        run_mnist_suite(
            out_dir,
            seeds=args.seeds,
            epochs=args.epochs or 15,
            device=device,
            subset_size=args.subset_size,
            skip_existing=skip_existing,
        )
    elif args.suite == "mnist_ablations":
        run_mnist_ablations_suite(
            out_dir,
            seeds=args.seeds,
            epochs=args.epochs or 10,
            device=device,
            subset_size=args.subset_size if args.subset_size is not None else 12000,
            skip_existing=skip_existing,
        )
    elif args.suite == "fashion_cnn":
        run_vision_cnn_suite(
            "fashion_mnist",
            out_dir,
            seeds=args.seeds,
            epochs=args.epochs or 20,
            device=device,
            skip_existing=skip_existing,
        )
    elif args.suite == "cifar10_cnn":
        run_vision_cnn_suite(
            "cifar10",
            out_dir,
            seeds=args.seeds,
            epochs=args.epochs or 25,
            device=device,
            skip_existing=skip_existing,
        )
    elif args.suite == "rl_cartpole":
        steps = args.total_steps or 20_000
        rows_dqn = _run_rl_grid(
            "dqn",
            "CartPole-v1",
            ["adam", "rmsprop", "scg_adam", "ml_bfgs", "ponos", "sls", "mbcg_dp", "multibatch_lbfgs", "dlmlbfgs"],
            seeds=args.seeds,
            total_steps=steps,
            out_dir=out_dir / "dqn",
            device=device,
            extra_cfg={"eps_decay_steps": int(steps * 0.45), "target_update_freq": 200},
            skip_existing=skip_existing,
        )
        _save_summary_table(rows_dqn, out_dir / "dqn", group_cols=["task", "optimizer"])

        rows_a2c = _run_rl_grid(
            "a2c",
            "CartPole-v1",
            ["adam", "rmsprop", "scg_adam", "ml_bfgs", "ponos", "sls", "dlmlbfgs"],
            seeds=args.seeds,
            total_steps=steps,
            out_dir=out_dir / "a2c",
            device=device,
            skip_existing=skip_existing,
        )
        _save_summary_table(rows_a2c, out_dir / "a2c", group_cols=["task", "optimizer"])
    elif args.suite == "rl_mountaincar":
        steps = args.total_steps or 30_000
        rows = _run_rl_grid(
            "dqn",
            "MountainCar-v0",
            ["adam", "rmsprop", "scg_adam", "ml_bfgs", "ponos", "mbcg_dp", "dlmlbfgs"],
            seeds=args.seeds,
            total_steps=steps,
            out_dir=out_dir,
            device=device,
            extra_cfg={
                "mountaincar_shaping": True,
                "eps_decay_steps": int(steps * 0.5),
                "target_update_freq": 250,
            },
            skip_existing=skip_existing,
        )
        _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])
    elif args.suite == "rl_lunarlander":
        steps = args.total_steps or 40_000
        rows = _run_rl_grid(
            "dqn",
            "LunarLander-v3",
            ["adam", "rmsprop", "scg_adam", "ml_bfgs", "ponos", "mbcg_dp", "dlmlbfgs"],
            seeds=args.seeds,
            total_steps=steps,
            out_dir=out_dir,
            device=device,
            extra_cfg={"eps_decay_steps": int(steps * 0.5), "target_update_freq": 400},
            skip_existing=skip_existing,
        )
        _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])
    elif args.suite == "rl_atari_smoke":
        rows = _run_rl_grid(
            "dqn",
            "ALE/Pong-v5",
            ["adam", "scg_adam", "ml_bfgs", "ponos"],
            seeds=[0],
            total_steps=args.total_steps or 600,
            out_dir=out_dir,
            device=device,
            extra_cfg={"learning_starts": 200, "batch_size": 16, "buffer_size": 1000, "target_update_freq": 50},
            skip_existing=skip_existing,
        )
        _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])
    elif args.suite in ("rl_atari", "rl_atari_breakout"):
        steps = args.total_steps or 400_000
        env_id = "ALE/Pong-v5" if args.suite == "rl_atari" else "ALE/Breakout-v5"
        rows = _run_rl_grid(
            "dqn",
            env_id,
            ["adam", "rmsprop", "scg_adam", "ml_bfgs", "ponos", "multibatch_lbfgs"],
            seeds=args.seeds,
            total_steps=steps,
            out_dir=out_dir,
            device=device,
            extra_cfg={
                "learning_starts": 10_000,
                "batch_size": 32,
                "buffer_size": 100_000,
                "eps_decay_steps": int(steps * 0.35),
                "target_update_freq": 1000,
            },
            skip_existing=skip_existing,
        )
        _save_summary_table(rows, out_dir, group_cols=["task", "optimizer"])

    meta_file = out_dir / "meta.json"
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps({"suite": args.suite, "seeds": args.seeds, "device": device}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
