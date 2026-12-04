"""Agent Advantage Actor-Critic (A2C) z wymiennym optymalizatorem.

Zaprojektowany do rzetelnego testowania optymalizatorów w reżimie on-policy RL:
    - Wspiera `Adam`, `RMSProp`, `SCG` (Sato et al. 2024), `mLBFGS` (Niu et al. 2023),
      `PoNoS` (automatycznie z wyłączonym krokiem Polaka, bo strata aktora może być ujemna),
      `ArmijoSLS`, `ProxDLmLBFGS`, `MBCGDP` oraz `MultiBatchLBFGS`.
    - Wykorzystuje uogólnioną estymację przewagi (GAE) oraz spójny bufor rolloutu podczas
      ewaluacji line search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from stoch_opt.models.rl_nets import ActorCriticCNN, ActorCriticMLP
from stoch_opt.optimizers.factory import build_optimizer
from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.tasks.rl.envs import make_env
from stoch_opt.utils.metrics import MetricsLogger
from stoch_opt.utils.seed import set_seed


@dataclass
class A2CConfig:
    env_id: str = "CartPole-v1"
    optimizer_name: str = "adam"
    optimizer_cfg: dict[str, Any] | None = None
    total_steps: int = 10_000
    rollout_steps: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    normalize_advantages: bool = True
    grad_clip_norm: float | None = 0.5
    activation: str = "swish"
    hidden_dims: tuple[int, ...] = (128, 128)
    device: str = "cpu"
    seed: int = 42


class A2CTrainer:
    """Modułowy trener A2C (on-policy) z wymiennym optymalizatorem PyTorch."""

    def __init__(self, config: A2CConfig) -> None:
        self.cfg = config
        self.device = torch.device(config.device)
        set_seed(config.seed)

        self.env = make_env(config.env_id)
        obs_space = self.env.observation_space
        act_space = self.env.action_space
        assert isinstance(act_space, gym.spaces.Discrete), "A2C wymaga dyskretnej przestrzeni akcji."

        self.num_actions = int(act_space.n)
        obs_shape = tuple(obs_space.shape)
        self.is_image = len(obs_shape) == 3

        if self.is_image:
            in_ch = obs_shape[0] if obs_shape[0] <= 4 else obs_shape[-1]
            self.model: nn.Module = ActorCriticCNN(
                in_channels=in_ch, num_actions=self.num_actions, activation=config.activation
            ).to(self.device)
        else:
            self.model = ActorCriticMLP(
                obs_dim=int(np.prod(obs_shape)),
                num_actions=self.num_actions,
                hidden_dims=config.hidden_dims,
                activation=config.activation,
            ).to(self.device)

        opt_cfg = dict(config.optimizer_cfg or {})
        # W A2C strata całkowita może przyjmować wartości ujemne -> dla PoNoS wyłączamy krok Polaka (f*=0)
        if config.optimizer_name.lower() in ("ponos", "ponos_prec"):
            opt_cfg.setdefault("use_polyak", False)

        self.optimizer = build_optimizer(config.optimizer_name, self.model, opt_cfg)
        self.logger = MetricsLogger(
            metadata={
                "algo": "A2C",
                "env_id": config.env_id,
                "optimizer": config.optimizer_name,
                "rollout_steps": config.rollout_steps,
                "seed": config.seed,
            }
        )
        self._ifo_samples = 0
        self._updates = 0

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if not self.is_image:
            return arr.reshape(-1)
        return arr

    def _a2c_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> torch.Tensor:
        logits, values = self.model(states)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        policy_loss = -(log_probs * advantages).mean()
        value_loss = F.mse_loss(values, returns)
        return policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy

    def _update_on_rollout(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[float, float, int]:
        self.model.train()
        n = states.shape[0]
        uses_closure = isinstance(
            self.optimizer, (ProxDLmLBFGS, PoNoS, MBCGDP, MultiBatchLBFGS)
        )

        if uses_closure:

            def closure() -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._a2c_loss(states, actions, returns, advantages)
                loss.backward()
                if self.cfg.grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                return loss

            def eval_l() -> torch.Tensor:
                return self._a2c_loss(states, actions, returns, advantages)

            if isinstance(self.optimizer, MBCGDP):
                loss_t = self.optimizer.step(closure=closure, eval_loss_closure=eval_l)
            else:
                loss_t = self.optimizer.step(closure=closure, eval_loss_closure=eval_l)
            st = self.optimizer.last_stats
            self._ifo_samples += st.backward_evals * n
            return float(loss_t.detach().item()), st.step_size, st.backtracks

        self.optimizer.zero_grad(set_to_none=True)
        loss_t = self._a2c_loss(states, actions, returns, advantages)
        loss_t.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()
        self._ifo_samples += n
        lr_val = float(self.optimizer.param_groups[0].get("lr", 0.0))
        return float(loss_t.detach().item()), lr_val, 0

    def train(self) -> list[dict]:
        """Uruchamia trening A2C na `total_steps` krokach środowiska."""
        self.logger.reset_timer()
        obs, _ = self.env.reset(seed=self.cfg.seed)
        obs = self._preprocess_obs(obs)

        ep_return = 0.0
        ep_len = 0
        episode_idx = 0
        step = 0
        recent_losses: list[float] = []
        recent_lrs: list[float] = []
        recent_bts: list[int] = []

        while step < self.cfg.total_steps:
            buf_obs: list[np.ndarray] = []
            buf_act: list[int] = []
            buf_rew: list[float] = []
            buf_val: list[float] = []
            buf_done: list[float] = []

            for _ in range(self.cfg.rollout_steps):
                if step >= self.cfg.total_steps:
                    break
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    logits, val = self.model(obs_t)
                    dist = Categorical(logits=logits)
                    action = int(dist.sample().item())

                next_obs_raw, reward, terminated, truncated, _ = self.env.step(action)
                next_obs = self._preprocess_obs(next_obs_raw)
                done_ep = bool(terminated or truncated)

                buf_obs.append(obs)
                buf_act.append(action)
                buf_rew.append(float(reward))
                buf_val.append(float(val.item()))
                buf_done.append(1.0 if terminated else 0.0)

                step += 1
                ep_return += float(reward)
                ep_len += 1
                obs = next_obs

                if done_ep:
                    episode_idx += 1
                    self.logger.log(
                        episode=episode_idx,
                        env_steps=step,
                        updates=self._updates,
                        ifo_samples=self._ifo_samples,
                        episode_return=ep_return,
                        episode_length=ep_len,
                        mean_loss=float(np.mean(recent_losses[-20:])) if recent_losses else None,
                        mean_step_size=float(np.mean(recent_lrs[-20:])) if recent_lrs else None,
                        mean_backtracks=float(np.mean(recent_bts[-20:])) if recent_bts else 0.0,
                    )
                    obs, _ = self.env.reset()
                    obs = self._preprocess_obs(obs)
                    ep_return = 0.0
                    ep_len = 0

            if not buf_obs:
                break

            # Wartość bootstrap dla ostatniego stanu
            with torch.no_grad():
                last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                _, last_val_t = self.model(last_obs_t)
                next_val = float(last_val_t.item())

            # Obliczenie GAE oraz zwrotów
            t_len = len(buf_rew)
            advantages = np.zeros(t_len, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(t_len)):
                non_term = 1.0 - buf_done[t]
                next_v = next_val if t == t_len - 1 else buf_val[t + 1]
                delta = buf_rew[t] + self.cfg.gamma * next_v * non_term - buf_val[t]
                gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * gae
                advantages[t] = gae
            returns = advantages + np.asarray(buf_val, dtype=np.float32)

            if self.cfg.normalize_advantages and t_len > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            states_t = torch.as_tensor(np.asarray(buf_obs), dtype=torch.float32, device=self.device)
            actions_t = torch.as_tensor(buf_act, dtype=torch.int64, device=self.device)
            returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
            adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

            loss_v, lr_v, bt_v = self._update_on_rollout(states_t, actions_t, returns_t, adv_t)
            self._updates += 1
            recent_losses.append(loss_v)
            recent_lrs.append(lr_v)
            recent_bts.append(bt_v)

        self.env.close()
        return self.logger.records
