"""Implementacje optymalizatorów PyTorch: Prox-DLmLBFGS, mL-BFGS, MBCG-DP, SCG, PoNoS/SLS, MultiBatchLBFGS."""

from stoch_opt.optimizers.factory import SUPPORTED_OPTIMIZERS, build_optimizer
from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.ml_bfgs import make_block_param_groups, mLBFGS
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import ArmijoSLS, PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.optimizers.scg import SCG

__all__ = [
    "MBCGDP",
    "SCG",
    "SUPPORTED_OPTIMIZERS",
    "ArmijoSLS",
    "MultiBatchLBFGS",
    "PoNoS",
    "ProxDLmLBFGS",
    "build_optimizer",
    "mLBFGS",
    "make_block_param_groups",
]
