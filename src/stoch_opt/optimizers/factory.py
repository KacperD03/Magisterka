"""Fabryka optymalizatorów łącząca wszystkie własne implementacje i baseline'y PyTorch."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.ml_bfgs import make_block_param_groups, mLBFGS
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import ArmijoSLS, PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.optimizers.scg import SCG

SUPPORTED_OPTIMIZERS = (
    # Baseline'y PyTorch
    "sgd",
    "adam",
    "adamw",
    "rmsprop",
    # Własne implementacje z artykułów
    "prox_dlmlbfgs",
    "dlmlbfgs",
    "dmlbfgs",
    "smlbfgs",
    "ponos",
    "ponos_prec",
    "sls",
    "mbcg_dp",
    "ml_bfgs",
    "scg_adam",
    "scg_amsgrad",
    "scg_rmsprop",
    "multibatch_lbfgs",
)


def build_optimizer(
    name: str,
    model: nn.Module,
    cfg: dict[str, Any] | None = None,
) -> Optimizer:
    """Tworzy instancję optymalizatora po nazwie i słowniku hiperparametrów."""
    key = name.lower().strip()
    c = dict(cfg or {})
    params = [p for p in model.parameters() if p.requires_grad]

    if key == "sgd":
        return torch.optim.SGD(
            params,
            lr=c.get("lr", 0.01),
            momentum=c.get("momentum", 0.9),
            weight_decay=c.get("weight_decay", 0.0),
        )
    if key == "adam":
        return torch.optim.Adam(
            params,
            lr=c.get("lr", 1e-3),
            betas=tuple(c.get("betas", (0.9, 0.999))),
            eps=c.get("eps", 1e-8),
            weight_decay=c.get("weight_decay", 0.0),
        )
    if key == "adamw":
        return torch.optim.AdamW(
            params,
            lr=c.get("lr", 1e-3),
            betas=tuple(c.get("betas", (0.9, 0.999))),
            eps=c.get("eps", 1e-8),
            weight_decay=c.get("weight_decay", 1e-2),
        )
    if key == "rmsprop":
        return torch.optim.RMSprop(
            params,
            lr=c.get("lr", 1e-3),
            alpha=c.get("alpha", 0.99),
            eps=c.get("eps", 1e-8),
            weight_decay=c.get("weight_decay", 0.0),
            momentum=c.get("momentum", 0.0),
        )

    # Rodzina Zhang & Li (2025)
    if key in ("prox_dlmlbfgs", "dlmlbfgs", "dmlbfgs", "smlbfgs"):
        if key == "dlmlbfgs":
            c.setdefault("l1_lambda", 0.0)
            c.setdefault("use_line_search", True)
        elif key == "dmlbfgs":
            c.setdefault("use_line_search", False)
            c.setdefault("vanishing_lr", False)
        elif key == "smlbfgs":
            c.setdefault("use_line_search", False)
            c.setdefault("vanishing_lr", True)
        return ProxDLmLBFGS(params, **c)

    # Rodzina PoNoS (Galli et al. 2023) & SLS (Vaswani et al. 2019)
    if key == "ponos":
        return PoNoS(params, **c)
    if key == "ponos_prec":
        c.setdefault("preconditioned", True)
        return PoNoS(params, **c)
    if key == "sls":
        return ArmijoSLS(params, **c)

    # MBCG-DP (Lapucci & Pucci 2026)
    if key == "mbcg_dp":
        return MBCGDP(params, **c)

    # mL-BFGS (Niu et al. 2023)
    if key == "ml_bfgs":
        num_blocks = int(c.pop("num_blocks", 1))
        param_groups = make_block_param_groups(model, num_blocks=num_blocks)
        return mLBFGS(param_groups, **c)

    # SCG (Sato, Izumi & Iiduka 2024)
    if key == "scg_adam":
        c.setdefault("variant", "adam")
        return SCG(params, **c)
    if key == "scg_amsgrad":
        c.setdefault("variant", "amsgrad")
        return SCG(params, **c)
    if key == "scg_rmsprop":
        c.setdefault("variant", "rmsprop")
        return SCG(params, **c)

    # Multi-Batch L-BFGS (Rafati & Marcia 2019 / Berahas & Takáč 2020)
    if key == "multibatch_lbfgs":
        return MultiBatchLBFGS(params, **c)

    raise ValueError(
        f"Nieznany optymalizator '{name}'. Dostępne: {', '.join(SUPPORTED_OPTIMIZERS)}"
    )
