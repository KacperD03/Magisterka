"""Skrypt CLI do uruchamiania eksperymentów uczenia nadzorowanego z plików YAML."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from stoch_opt.models.linear import LinearBinaryClassifier, RegressionMLP
from stoch_opt.models.vision import MNISTSwishMLP, SmallCNN
from stoch_opt.optimizers.factory import build_optimizer
from stoch_opt.tasks.supervised.datasets import (
    load_libsvm_dataset,
    load_regression_dataset,
    load_synthetic_binary,
    load_vision_dataset,
)
from stoch_opt.tasks.supervised.trainer import SupervisedConfig, SupervisedTrainer
from stoch_opt.utils.seed import set_seed


def build_task_and_model(cfg: dict[str, Any]):
    ds_name = cfg["dataset"].lower()
    data_dir = cfg.get("data_dir", "data")
    activation = cfg.get("activation", "swish")
    model_name = cfg.get("model", "auto").lower()
    seed = int(cfg.get("seed", 42))

    if ds_name == "synthetic_binary":
        tr, te, dim = load_synthetic_binary(seed=seed)
        model = LinearBinaryClassifier(dim, bias=cfg.get("bias", False))
        loss_name = cfg.get("loss_name", "logistic_pm1")
    elif ds_name in ("w8a", "ijcnn1", "rcv1.binary"):
        tr, te, dim = load_libsvm_dataset(ds_name, data_dir=Path(data_dir) / "libsvm")
        model = LinearBinaryClassifier(dim, bias=cfg.get("bias", False))
        loss_name = cfg.get("loss_name", "logistic_pm1")
    elif ds_name in ("california_housing", "synthetic_regression"):
        tr, te, dim = load_regression_dataset(ds_name, seed=seed)
        model = RegressionMLP(
            input_dim=dim,
            hidden_dims=tuple(cfg.get("hidden_dims", [64, 64])),
            activation=activation,
        )
        loss_name = cfg.get("loss_name", "mse")
    elif ds_name in ("mnist", "fashion_mnist", "cifar10"):
        tr, te, in_ch, n_cls = load_vision_dataset(
            ds_name, data_dir=data_dir, as_tensor=True, device=cfg.get("device")
        )
        if model_name in ("mlp", "auto") and ds_name == "mnist":
            model = MNISTSwishMLP(
                input_dim=784,
                hidden_dims=tuple(cfg.get("hidden_dims", [128, 64])),
                num_classes=n_cls,
                activation=activation,
            )
        else:
            model = SmallCNN(
                in_channels=in_ch,
                num_classes=n_cls,
                activation=activation,
                use_group_norm=cfg.get("use_group_norm", True),
                base_channels=int(cfg.get("base_channels", 32)),
            )
        loss_name = cfg.get("loss_name", "cross_entropy")
    else:
        raise ValueError(f"Nieznany zbiór danych: {ds_name}")

    return tr, te, model, loss_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Uruchamianie eksperymentów nadzorowanych (ML).")
    parser.add_argument("--config", type=str, required=True, help="Ścieżka do pliku YAML.")
    parser.add_argument("--optimizer", type=str, default=None, help="Nadpisz nazwę optymalizatora.")
    parser.add_argument("--seed", type=int, default=None, help="Nadpisz losowe ziarno.")
    parser.add_argument("--epochs", type=int, default=None, help="Nadpisz liczbę epok.")
    parser.add_argument("--device", type=str, default=None, help="Urządzenie (cpu / cuda).")
    parser.add_argument("--out", type=str, default="results/supervised", help="Katalog wyjściowy.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.optimizer is not None:
        if args.optimizer.lower().strip() != str(cfg.get("optimizer", "")).lower().strip():
            cfg["optimizer_cfg"] = {}
        cfg["optimizer"] = args.optimizer
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.device is not None:
        cfg["device"] = args.device

    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_ds, test_ds, model, loss_name = build_task_and_model(cfg)
    opt_name = cfg["optimizer"]
    opt_cfg = dict(cfg.get("optimizer_cfg", {}))

    l1_lambda = float(cfg.get("l1_lambda", 0.0))
    if cfg.get("l1_scale_by_n", False) and l1_lambda > 0.0:
        l1_lambda = l1_lambda / len(train_ds)
    if opt_name.lower() in ("prox_dlmlbfgs", "dmlbfgs", "smlbfgs"):
        opt_cfg.setdefault("l1_lambda", l1_lambda)
    if opt_name.lower() in ("ponos", "ponos_prec", "sls"):
        opt_cfg.setdefault("batch_size", int(cfg.get("batch_size", 128)))
        opt_cfg.setdefault("dataset_size", len(train_ds))

    optimizer = build_optimizer(opt_name, model, opt_cfg)
    sup_cfg = SupervisedConfig(
        epochs=int(cfg.get("epochs", 20)),
        batch_size=int(cfg.get("batch_size", 128)),
        loss_name=loss_name,
        l1_lambda=l1_lambda,
        use_dynamic_sampling=bool(cfg.get("use_dynamic_sampling", False)),
        dynamic_eps_kind=cfg.get("dynamic_eps_kind", "hybrid"),
        dynamic_eps_c=float(cfg.get("dynamic_eps_c", 100.0)),
        dynamic_eps_kappa=float(cfg.get("dynamic_eps_kappa", 0.001)),
        dynamic_eps_decay=float(cfg.get("dynamic_eps_decay", 0.999)),
        dynamic_max_batch=cfg.get("dynamic_max_batch"),
        dynamic_var_subsample=int(cfg.get("dynamic_var_subsample", 64)),
        device=device,
        seed=seed,
    )

    trainer = SupervisedTrainer(model, optimizer, train_ds, test_ds, sup_cfg)
    records = trainer.fit()

    stem = f"{cfg['dataset']}_{opt_name}_seed{seed}"
    json_path, csv_path = trainer.logger.save(args.out, stem=stem)
    last = records[-1]
    print(
        f"[{stem}] epoch={last['epoch']} train_loss={last['train_loss']:.5f} "
        f"test_metric={last['test_metric']:.4f} IFO={last['ifo_samples']} "
        f"time={last['wall_time_s']:.2f}s -> {csv_path} ({json_path})"
    )


if __name__ == "__main__":
    main()
