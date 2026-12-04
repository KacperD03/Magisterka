"""Jednolita pętla treningowa uczenia nadzorowanego dla wszystkich rodzin optymalizatorów.

Automatycznie dostosowuje protokół wywołania kroku do typu optymalizatora:
    - `MBCGDP`: 50% Data Persistency z `OverlapBatchSampler` (dwa pół-batchowe backward).
    - `ProxDLmLBFGS`: opcjonalny `DynamicBatchController` (estymacja wariancji S_k) + Armijo SLS.
    - `PoNoS` / `ArmijoSLS` / `MultiBatchLBFGS`: `step(closure, eval_loss_closure=...)`.
    - `mLBFGS` / `SCG` / `SGD` / `Adam` / `AdamW` / `RMSprop`: standardowy pojedynczy krok.

Rejestruje wszystkie 3 osie porównawcze wymagane w pracy magisterskiej:
    1. Epoki (sample efficiency),
    2. IFO — łączna liczba wywołań gradientów jednostkowych (koszt obliczeniowy),
    3. Wall-clock time w sekundach.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset

from stoch_opt.models.linear import convex_logistic_loss, nonconvex_sigmoid_loss
from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.sampling.dynamic_sampling import (
    DynamicBatchController,
    EpsilonSchedule,
    compute_per_sample_grads,
)
from stoch_opt.sampling.overlap_sampler import OverlapBatchSampler, collate_subset
from stoch_opt.utils.metrics import MetricsLogger
from stoch_opt.utils.params import collect_params, l1_norm_params

LossName = Literal["cross_entropy", "mse", "logistic_pm1", "sigmoid_pm1"]


@dataclass
class SupervisedConfig:
    epochs: int = 10
    batch_size: int = 128
    loss_name: LossName = "cross_entropy"
    l1_lambda: float = 0.0
    use_dynamic_sampling: bool = False
    dynamic_eps_kind: Literal["polynomial", "geometric", "hybrid"] = "hybrid"
    dynamic_eps_c: float = 100.0
    dynamic_eps_kappa: float = 0.001
    dynamic_eps_decay: float = 0.999
    dynamic_max_batch: int | None = None
    dynamic_var_subsample: int = 64
    device: str = "cpu"
    seed: int = 42


def make_loss_fns(
    loss_name: LossName,
) -> tuple[
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
]:
    """Zwraca parę `(loss_mean_fn, loss_per_sample_fn)`."""
    if loss_name == "cross_entropy":
        return (
            lambda out, y: F.cross_entropy(out, y.long(), reduction="mean"),
            lambda out, y: F.cross_entropy(out, y.long(), reduction="none"),
        )
    if loss_name == "mse":
        return (
            lambda out, y: F.mse_loss(out, y.to(out.dtype), reduction="mean"),
            lambda out, y: F.mse_loss(out, y.to(out.dtype), reduction="none"),
        )
    if loss_name == "logistic_pm1":
        return (
            lambda out, y: convex_logistic_loss(out, y, reduction="mean"),
            lambda out, y: convex_logistic_loss(out, y, reduction="none"),
        )
    if loss_name == "sigmoid_pm1":
        return (
            lambda out, y: nonconvex_sigmoid_loss(out, y, reduction="mean"),
            lambda out, y: nonconvex_sigmoid_loss(out, y, reduction="none"),
        )
    raise ValueError(f"Nieznana funkcja straty: {loss_name}")


def _iter_dataset_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 0,
):
    """Szybki zwektoryzowany iterator mini-batchy dla TensorDataset / SparseTensorDataset."""
    n = len(dataset)
    if hasattr(dataset, "tensors") and len(dataset.tensors) == 2:
        x_all, y_all = dataset.tensors
        if shuffle:
            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(n, generator=gen).to(x_all.device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                yield x_all[idx], y_all[idx]
        else:
            for start in range(0, n, batch_size):
                yield x_all[start : start + batch_size], y_all[start : start + batch_size]
        return

    if hasattr(dataset, "get_batch"):
        if shuffle:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                yield dataset.get_batch(perm[start : start + batch_size])
        else:
            for start in range(0, n, batch_size):
                yield dataset.get_batch(np.arange(start, min(start + batch_size, n)))
        return

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)
    yield from loader


@torch.no_grad()
def evaluate_supervised(
    model: nn.Module,
    dataset: Dataset,
    loss_name: LossName,
    l1_lambda: float = 0.0,
    batch_size: int = 2048,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Wyznacza dokładną stratę (gładką i złożoną z L1) oraz metrykę jakości (accuracy / MSE)."""
    model.eval()
    loss_mean_fn, _ = make_loss_fns(loss_name)

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    for x, y in _iter_dataset_batches(dataset, batch_size=batch_size, shuffle=False):
        x = x.to(device)
        y = y.to(device)
        out = model(x)
        bs = x.shape[0]
        total_loss += float(loss_mean_fn(out, y).item()) * bs
        if loss_name == "cross_entropy":
            preds = out.argmax(dim=-1)
            total_correct += int((preds == y.long()).sum().item())
        elif loss_name in ("logistic_pm1", "sigmoid_pm1"):
            preds = torch.where(out >= 0.0, 1.0, -1.0)
            total_correct += int((preds == y.to(out.dtype)).sum().item())
        total_n += bs

    smooth_loss = total_loss / max(total_n, 1)
    params = collect_params([{"params": list(model.parameters())}])
    reg_term = l1_lambda * l1_norm_params(params) if l1_lambda > 0.0 else 0.0

    # Rzadkość wag (odsetek parametrów bliskich zeru — przydatne przy ablacji L1)
    total_params = sum(p.numel() for p in params)
    near_zero = sum(int((p.detach().abs() < 1e-4).sum().item()) for p in params)
    sparsity = near_zero / max(total_params, 1)

    result = {
        "smooth_loss": smooth_loss,
        "total_loss": smooth_loss + reg_term,
        "sparsity": sparsity,
    }
    if loss_name == "mse":
        result["metric"] = smooth_loss  # MSE
    else:
        result["metric"] = total_correct / max(total_n, 1)  # Accuracy
    return result


class SupervisedTrainer:
    """Uniwersalny trainer nadzorowany z pełnym logowaniem epok, IFO i czasu zegarowego."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        train_dataset: Dataset,
        test_dataset: Dataset | None,
        config: SupervisedConfig,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> None:
        self.model = model.to(config.device)
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.cfg = config
        self.scheduler = scheduler
        self.device = torch.device(config.device)
        self.loss_mean_fn, self.loss_per_sample_fn = make_loss_fns(config.loss_name)

        self.dynamic_controller: DynamicBatchController | None = None
        if config.use_dynamic_sampling and isinstance(optimizer, ProxDLmLBFGS):
            n_total = len(train_dataset)
            eps_sched = EpsilonSchedule(
                kind=config.dynamic_eps_kind,
                c=config.dynamic_eps_c,
                kappa=config.dynamic_eps_kappa,
                decay=config.dynamic_eps_decay,
            )
            self.dynamic_controller = DynamicBatchController(
                initial_batch_size=config.batch_size,
                dataset_size=n_total,
                max_batch_size=config.dynamic_max_batch or n_total,
                eps_schedule=eps_sched,
            )

        self.logger = MetricsLogger(
            metadata={
                "optimizer": optimizer.__class__.__name__,
                "loss_name": config.loss_name,
                "batch_size": config.batch_size,
                "l1_lambda": config.l1_lambda,
                "use_dynamic_sampling": config.use_dynamic_sampling,
                "seed": config.seed,
            }
        )
        self._ifo_samples = 0
        self._forward_evals = 0
        self._global_step = 0

    def _run_epoch_mbcg_dp(self, epoch: int) -> dict[str, float]:
        assert isinstance(self.optimizer, MBCGDP)
        sampler = OverlapBatchSampler(
            dataset_size=len(self.train_dataset),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            drop_last=True,
            seed=self.cfg.seed + epoch,
        )
        steps_lr, steps_bt = [], []
        for ov_idx, new_idx in sampler:
            ov_batch = collate_subset(self.train_dataset, ov_idx, device=self.device)
            new_batch = collate_subset(self.train_dataset, new_idx, device=self.device)
            assert new_batch is not None
            x_new, y_new = new_batch

            if ov_batch is not None:
                x_ov, y_ov = ov_batch
                x_full = torch.cat([x_ov, x_new], dim=0)
                y_full = torch.cat([y_ov, y_new], dim=0)
                ov_w = len(ov_idx) / (len(ov_idx) + len(new_idx))

                def overlap_closure(x=x_ov, y=y_ov) -> torch.Tensor:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self.loss_mean_fn(self.model(x), y)
                    loss.backward()
                    return loss

            else:
                x_full, y_full = x_new, y_new
                ov_w = 0.0
                overlap_closure = None

            def new_closure(x=x_new, y=y_new) -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss_mean_fn(self.model(x), y)
                loss.backward()
                return loss

            def eval_full(x=x_full, y=y_full) -> torch.Tensor:
                return self.loss_mean_fn(self.model(x), y)

            self.optimizer.step(
                overlap_grad_closure=overlap_closure,
                new_grad_closure=new_closure,
                eval_loss_closure=eval_full,
                overlap_weight=ov_w,
            )
            st = self.optimizer.last_stats
            # 2 pół-batchowe backward = łącznie (|ov| + |new|) próbek w IFO
            self._ifo_samples += x_full.shape[0]
            self._forward_evals += st.forward_evals
            self._global_step += 1
            steps_lr.append(st.step_size)
            steps_bt.append(st.backtracks)

        return {
            "mean_step_size": float(np.mean(steps_lr)) if steps_lr else 0.0,
            "mean_backtracks": float(np.mean(steps_bt)) if steps_bt else 0.0,
            "batch_size": float(self.cfg.batch_size),
        }

    def _run_epoch_dynamic_prox(self, epoch: int) -> dict[str, float]:
        assert isinstance(self.optimizer, ProxDLmLBFGS)
        assert self.dynamic_controller is not None
        rng = np.random.default_rng(self.cfg.seed + epoch)
        n_total = len(self.train_dataset)
        samples_budget = 0
        steps_lr, steps_bt, batch_sizes = [], [], []

        while samples_budget < n_total:
            nk = min(self.dynamic_controller.batch_size, n_total)
            idx = rng.choice(n_total, size=nk, replace=False).tolist()
            batch = collate_subset(self.train_dataset, idx, device=self.device)
            assert batch is not None
            x_b, y_b = batch

            # Test wariancji (3.3 / 3.11) na podpróbce lub całej paczce
            ps_grads = compute_per_sample_grads(
                self.model,
                self.loss_per_sample_fn,
                x_b,
                y_b,
                max_samples=self.cfg.dynamic_var_subsample,
            )
            precond_grads = self.optimizer.apply_inv_hessian(ps_grads)
            s_k = DynamicBatchController.sample_variance(precond_grads)
            valid, new_nk, _ = self.dynamic_controller.check_and_update(
                s_k, current_batch_size=nk, step=self._global_step
            )
            self._ifo_samples += ps_grads.shape[0]

            if not valid and new_nk > nk:
                idx = rng.choice(n_total, size=min(new_nk, n_total), replace=False).tolist()
                batch = collate_subset(self.train_dataset, idx, device=self.device)
                assert batch is not None
                x_b, y_b = batch
                nk = x_b.shape[0]

            def closure(x=x_b, y=y_b) -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss_mean_fn(self.model(x), y)
                loss.backward()
                return loss

            def eval_loss(x=x_b, y=y_b) -> torch.Tensor:
                return self.loss_mean_fn(self.model(x), y)

            self.optimizer.step(
                closure=closure,
                eval_loss_closure=eval_loss,
                epoch_progress=self._global_step * nk / max(n_total, 1),
            )
            st = self.optimizer.last_stats
            self._ifo_samples += st.backward_evals * nk
            self._forward_evals += st.forward_evals
            self._global_step += 1
            samples_budget += nk
            steps_lr.append(st.step_size)
            steps_bt.append(st.backtracks)
            batch_sizes.append(nk)

        return {
            "mean_step_size": float(np.mean(steps_lr)) if steps_lr else 0.0,
            "mean_backtracks": float(np.mean(steps_bt)) if steps_bt else 0.0,
            "batch_size": float(np.mean(batch_sizes)) if batch_sizes else float(self.cfg.batch_size),
        }

    def _run_epoch_standard(self, epoch: int) -> dict[str, float]:
        n_total = len(self.train_dataset)
        uses_closure = isinstance(self.optimizer, (ProxDLmLBFGS, PoNoS, MultiBatchLBFGS))
        steps_lr, steps_bt = [], []

        for x_b, y_b in _iter_dataset_batches(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            seed=self.cfg.seed + epoch,
        ):
            x_b = x_b.to(self.device)
            y_b = y_b.to(self.device)
            bs = x_b.shape[0]

            if uses_closure:

                def closure(x=x_b, y=y_b) -> torch.Tensor:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self.loss_mean_fn(self.model(x), y)
                    loss.backward()
                    return loss

                def eval_loss(x=x_b, y=y_b) -> torch.Tensor:
                    return self.loss_mean_fn(self.model(x), y)

                if isinstance(self.optimizer, ProxDLmLBFGS):
                    self.optimizer.step(
                        closure=closure,
                        eval_loss_closure=eval_loss,
                        epoch_progress=self._global_step * bs / max(n_total, 1),
                    )
                else:
                    self.optimizer.step(closure=closure, eval_loss_closure=eval_loss)
                st = self.optimizer.last_stats
                self._ifo_samples += st.backward_evals * bs
                self._forward_evals += st.forward_evals
                steps_lr.append(st.step_size)
                steps_bt.append(st.backtracks)
            else:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss_mean_fn(self.model(x_b), y_b)
                loss.backward()
                self.optimizer.step()
                self._ifo_samples += bs
                self._forward_evals += 1
                lr_val = float(self.optimizer.param_groups[0].get("lr", 0.0))
                steps_lr.append(lr_val)
                steps_bt.append(0)

            self._global_step += 1

        return {
            "mean_step_size": float(np.mean(steps_lr)) if steps_lr else 0.0,
            "mean_backtracks": float(np.mean(steps_bt)) if steps_bt else 0.0,
            "batch_size": float(self.cfg.batch_size),
        }

    def fit(self) -> list[dict]:
        """Uruchamia pełny trening i zwraca historię logów ze wszystkich epok."""
        self.logger.reset_timer()

        # Epoka 0 (stan początkowy przed treningiem)
        tr_eval = evaluate_supervised(
            self.model, self.train_dataset, self.cfg.loss_name, self.cfg.l1_lambda, device=self.device
        )
        te_eval = (
            evaluate_supervised(
                self.model, self.test_dataset, self.cfg.loss_name, self.cfg.l1_lambda, device=self.device
            )
            if self.test_dataset is not None
            else {}
        )
        self.logger.log(
            epoch=0,
            ifo_samples=0,
            forward_evals=0,
            train_loss=tr_eval["total_loss"],
            train_smooth_loss=tr_eval["smooth_loss"],
            train_metric=tr_eval["metric"],
            test_loss=te_eval.get("total_loss"),
            test_metric=te_eval.get("metric"),
            sparsity=tr_eval["sparsity"],
            mean_step_size=0.0,
            mean_backtracks=0.0,
            batch_size=float(self.cfg.batch_size),
        )

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            if isinstance(self.optimizer, MBCGDP):
                ep_stats = self._run_epoch_mbcg_dp(epoch)
            elif self.dynamic_controller is not None:
                ep_stats = self._run_epoch_dynamic_prox(epoch)
            else:
                ep_stats = self._run_epoch_standard(epoch)

            if self.scheduler is not None:
                self.scheduler.step()

            tr_eval = evaluate_supervised(
                self.model,
                self.train_dataset,
                self.cfg.loss_name,
                self.cfg.l1_lambda,
                device=self.device,
            )
            te_eval = (
                evaluate_supervised(
                    self.model,
                    self.test_dataset,
                    self.cfg.loss_name,
                    self.cfg.l1_lambda,
                    device=self.device,
                )
                if self.test_dataset is not None
                else {}
            )
            self.logger.log(
                epoch=epoch,
                ifo_samples=self._ifo_samples,
                forward_evals=self._forward_evals,
                train_loss=tr_eval["total_loss"],
                train_smooth_loss=tr_eval["smooth_loss"],
                train_metric=tr_eval["metric"],
                test_loss=te_eval.get("total_loss"),
                test_metric=te_eval.get("metric"),
                sparsity=tr_eval["sparsity"],
                **ep_stats,
            )

        return self.logger.records
