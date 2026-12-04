"""Agent Deep Q-Learning (DQN / Double DQN) z wymiennym optymalizatorem (ML -> RL).

Obsługuje wszystkie zaimplementowane optymalizatory z kluczowymi adaptacjami do RL:
    1. Zamrożenie celów TD y_j = r_j + gamma * max Q_target(s'_j, a') podczas całego
       backtrackingu line search oraz obliczania pomocniczego gradientu krzywizny.
    2. Automatyczny reset historii krzywizny L-BFGS / kierunku CG / stanu Zhang-Hager
       w momencie synchronizacji sieci docelowej (target_update_freq), gdy zmienia się cel.
    3. Obsługa 50% nakładki bufora powtórek dla `MBCGDP` i `MultiBatchLBFGS`
       (oraz opcjonalny tryb strumieniowego bufora Rafati & Marcia 2019).
    4. Obsługa dynamicznego próbkowania w granicy N -> inf (z limitem `max_batch_size`)
       dla `ProxDLmLBFGS`.
    5. Opcjonalny reward shaping oparty na energii mechanicznej dla `MountainCar-v0`
       (rozwiązujący problem rzadkich nagród w czystym DQN).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stoch_opt.models.rl_nets import NatureCNN, QNetworkMLP
from stoch_opt.optimizers.factory import build_optimizer
from stoch_opt.optimizers.mbcg_dp import MBCGDP
from stoch_opt.optimizers.ml_bfgs import mLBFGS
from stoch_opt.optimizers.multibatch_lbfgs import MultiBatchLBFGS
from stoch_opt.optimizers.ponos import PoNoS
from stoch_opt.optimizers.prox_dlsqn import ProxDLmLBFGS
from stoch_opt.sampling.dynamic_sampling import DynamicBatchController, EpsilonSchedule
from stoch_opt.sampling.overlap_sampler import OverlapReplayBuffer, TransitionBatch
from stoch_opt.tasks.rl.envs import make_env
from stoch_opt.utils.metrics import MetricsLogger
from stoch_opt.utils.seed import set_seed


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    optimizer_name: str = "adam"
    optimizer_cfg: dict[str, Any] | None = None
    total_steps: int = 10_000
    learning_starts: int = 500
    train_freq: int = 4
    batch_size: int = 64
    buffer_size: int = 20_000
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 5_000
    target_update_freq: int = 250
    double_dqn: bool = True
    use_huber_loss: bool = True
    grad_clip_norm: float | None = 10.0
    activation: str = "swish"
    hidden_dims: tuple[int, ...] = (128, 128)
    reset_opt_on_target_sync: bool = True
    rafati_streaming_buffer: bool = False
    use_dynamic_sampling: bool = False
    dynamic_max_batch: int = 512
    mountaincar_shaping: bool = False
    device: str = "cpu"
    seed: int = 42


def _shape_mountaincar_reward(obs: np.ndarray, next_obs: np.ndarray, reward: float) -> float:
    """Łagodne kształtowanie nagrody wg energii potencjalnej/kinetycznej dla MountainCar-v0."""
    pos_prev, vel_prev = float(obs[0]), float(obs[1])
    pos_next, vel_next = float(next_obs[0]), float(next_obs[1])
    phi_prev = pos_prev + 10.0 * abs(vel_prev)
    phi_next = pos_next + 10.0 * abs(vel_next)
    return float(reward) + 0.5 * (phi_next - phi_prev)


class DQNTrainer:
    """Modułowy trener DQN/Double DQN gotowy do porównywania dowolnych optymalizatorów."""

    def __init__(self, config: DQNConfig) -> None:
        self.cfg = config
        self.device = torch.device(config.device)
        set_seed(config.seed)

        self.env = make_env(config.env_id)
        obs_space = self.env.observation_space
        act_space = self.env.action_space
        assert isinstance(act_space, gym.spaces.Discrete), "DQN wymaga dyskretnej przestrzeni akcji."

        self.num_actions = int(act_space.n)
        obs_shape = tuple(obs_space.shape)
        self.is_image = len(obs_shape) == 3

        if self.is_image:
            in_ch = obs_shape[0] if obs_shape[0] <= 4 else obs_shape[-1]
            self.q_net: nn.Module = NatureCNN(
                in_channels=in_ch, num_actions=self.num_actions, activation=config.activation
            ).to(self.device)
        else:
            self.q_net = QNetworkMLP(
                obs_dim=int(np.prod(obs_shape)),
                num_actions=self.num_actions,
                hidden_dims=config.hidden_dims,
                activation=config.activation,
            ).to(self.device)

        self.target_net = copy.deepcopy(self.q_net).to(self.device)
        self.target_net.eval()

        self.optimizer = build_optimizer(
            config.optimizer_name, self.q_net, config.optimizer_cfg
        )
        buf_cap = config.batch_size if config.rafati_streaming_buffer else config.buffer_size
        self.buffer = OverlapReplayBuffer(
            capacity=buf_cap,
            state_shape=obs_shape,
            state_dtype=np.uint8 if self.is_image else np.float32,
            seed=config.seed,
        )

        self.dynamic_ctrl: DynamicBatchController | None = None
        if config.use_dynamic_sampling and isinstance(self.optimizer, ProxDLmLBFGS):
            self.dynamic_ctrl = DynamicBatchController(
                initial_batch_size=config.batch_size,
                dataset_size=None,  # N -> inf w RL
                max_batch_size=config.dynamic_max_batch,
                eps_schedule=EpsilonSchedule(kind="polynomial", c=10.0, kappa=0.1),
            )

        self.logger = MetricsLogger(
            metadata={
                "algo": "DoubleDQN" if config.double_dqn else "DQN",
                "env_id": config.env_id,
                "optimizer": config.optimizer_name,
                "seed": config.seed,
            }
        )
        self._ifo_samples = 0
        self._updates = 0

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.is_image:
            return np.asarray(obs, dtype=np.uint8)
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def _epsilon(self, step: int) -> float:
        frac = min(1.0, step / max(self.cfg.eps_decay_steps, 1))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def _compute_td_targets(self, batch: TransitionBatch) -> torch.Tensor:
        """Oblicza zamrożone cele Bellmana y_j dla danej paczki przejść."""
        if self.cfg.double_dqn:
            best_actions = self.q_net(batch.next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(batch.next_states).gather(1, best_actions).squeeze(1)
        else:
            next_q = self.target_net(batch.next_states).max(dim=1).values
        return batch.rewards + self.cfg.gamma * (1.0 - batch.dones) * next_q

    def _td_loss(
        self, batch: TransitionBatch, td_targets: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        q_vals = self.q_net(batch.states).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        if self.cfg.use_huber_loss:
            return F.smooth_l1_loss(q_vals, td_targets, reduction=reduction)
        return F.mse_loss(q_vals, td_targets, reduction=reduction)

    def _maybe_reset_optimizer_state(self) -> None:
        if not self.cfg.reset_opt_on_target_sync:
            return
        if isinstance(self.optimizer, (ProxDLmLBFGS, MultiBatchLBFGS, mLBFGS)):
            self.optimizer.reset_curvature()
        elif isinstance(self.optimizer, MBCGDP):
            self.optimizer.reset_state()
        elif isinstance(self.optimizer, PoNoS):
            self.optimizer.reset_line_search_state()

    def _optimization_step(self) -> tuple[float, float, int]:
        """Wykonuje 1 krok aktualizacji wag sieci Q i zwraca `(loss, step_size, backtracks)`."""
        self.q_net.train()
        bs = self.dynamic_ctrl.batch_size if self.dynamic_ctrl is not None else self.cfg.batch_size
        bs = min(bs, len(self.buffer))

        if isinstance(self.optimizer, MBCGDP):
            ov_batch, new_batch = self.buffer.sample_overlapping(bs, device=self.device)
            new_targets = self._compute_td_targets(new_batch)

            if ov_batch is not None:
                ov_targets = self._compute_td_targets(ov_batch)
                full_batch = TransitionBatch.concat(ov_batch, new_batch)
                full_targets = torch.cat([ov_targets, new_targets], dim=0)
                ov_w = len(ov_batch) / len(full_batch)

                def ov_closure() -> torch.Tensor:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self._td_loss(ov_batch, ov_targets)
                    loss.backward()
                    return loss

            else:
                full_batch = new_batch
                full_targets = new_targets
                ov_w = 0.0
                ov_closure = None

            def new_closure() -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._td_loss(new_batch, new_targets)
                loss.backward()
                return loss

            def eval_full() -> torch.Tensor:
                return self._td_loss(full_batch, full_targets)

            loss_t = self.optimizer.step(
                overlap_grad_closure=ov_closure,
                new_grad_closure=new_closure,
                eval_loss_closure=eval_full,
                overlap_weight=ov_w,
            )
            st = self.optimizer.last_stats
            self._ifo_samples += len(full_batch)
            return float(loss_t.detach().item()), st.step_size, st.backtracks

        if isinstance(self.optimizer, MultiBatchLBFGS):
            if self.cfg.rafati_streaming_buffer:
                _, cur_batch = self.buffer.pop_all_as_overlap(device=self.device)
            else:
                _, cur_batch = self.buffer.sample_overlapping(bs, device=self.device)
            targets = self._compute_td_targets(cur_batch)

            def closure() -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._td_loss(cur_batch, targets)
                loss.backward()
                return loss

            def eval_l() -> torch.Tensor:
                return self._td_loss(cur_batch, targets)

            loss_t = self.optimizer.step(closure=closure, eval_loss_closure=eval_l)
            st = self.optimizer.last_stats
            self._ifo_samples += st.backward_evals * len(cur_batch)
            return float(loss_t.detach().item()), st.step_size, st.backtracks

        # Standardowe próbkowanie z bufora powtórek
        batch = self.buffer.sample(bs, device=self.device)
        targets = self._compute_td_targets(batch)

        if isinstance(self.optimizer, (ProxDLmLBFGS, PoNoS)):

            def closure() -> torch.Tensor:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._td_loss(batch, targets)
                loss.backward()
                if self.cfg.grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip_norm)
                return loss

            def eval_l() -> torch.Tensor:
                return self._td_loss(batch, targets)

            loss_t = self.optimizer.step(closure=closure, eval_loss_closure=eval_l)
            st = self.optimizer.last_stats
            self._ifo_samples += st.backward_evals * len(batch)
            return float(loss_t.detach().item()), st.step_size, st.backtracks

        # Optymalizatory 1-pass (Adam, RMSProp, SCG, mLBFGS, SGD)
        self.optimizer.zero_grad(set_to_none=True)
        loss_t = self._td_loss(batch, targets)
        loss_t.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()
        self._ifo_samples += len(batch)
        lr_val = float(self.optimizer.param_groups[0].get("lr", 0.0))
        return float(loss_t.detach().item()), lr_val, 0

    def train(self) -> list[dict]:
        """Uruchamia pętlę treningową DQN na `total_steps` krokach środowiska."""
        self.logger.reset_timer()
        obs, _ = self.env.reset(seed=self.cfg.seed)
        obs = self._preprocess_obs(obs)

        ep_return = 0.0
        ep_len = 0
        episode_idx = 0
        recent_losses: list[float] = []
        recent_lrs: list[float] = []
        recent_bts: list[int] = []

        for step in range(1, self.cfg.total_steps + 1):
            eps = self._epsilon(step)
            if np.random.random() < eps:
                action = int(self.env.action_space.sample())
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    action = int(self.q_net(obs_t).argmax(dim=1).item())

            next_obs_raw, reward, terminated, truncated, _ = self.env.step(action)
            next_obs = self._preprocess_obs(next_obs_raw)
            done_bootstrap = bool(terminated)
            done_episode = bool(terminated or truncated)

            train_reward = float(reward)
            if self.cfg.mountaincar_shaping and "MountainCar" in self.cfg.env_id:
                train_reward = _shape_mountaincar_reward(obs, next_obs, train_reward)

            self.buffer.push(obs, action, train_reward, next_obs, done_bootstrap)
            ep_return += float(reward)  # Logujemy ZAWSZE prawdziwy, niezmodyfikowany zwrot!
            ep_len += 1
            obs = next_obs

            # Krok optymalizacji
            ready_streaming = (
                self.cfg.rafati_streaming_buffer and len(self.buffer) >= self.cfg.batch_size
            )
            ready_standard = (
                not self.cfg.rafati_streaming_buffer
                and step >= self.cfg.learning_starts
                and step % self.cfg.train_freq == 0
                and len(self.buffer) >= self.cfg.batch_size
            )
            if ready_streaming or ready_standard:
                loss_v, lr_v, bt_v = self._optimization_step()
                self._updates += 1
                recent_losses.append(loss_v)
                recent_lrs.append(lr_v)
                recent_bts.append(bt_v)

                if self._updates % self.cfg.target_update_freq == 0:
                    self.target_net.load_state_dict(self.q_net.state_dict())
                    self._maybe_reset_optimizer_state()

            if done_episode:
                episode_idx += 1
                self.logger.log(
                    episode=episode_idx,
                    env_steps=step,
                    updates=self._updates,
                    ifo_samples=self._ifo_samples,
                    episode_return=ep_return,
                    episode_length=ep_len,
                    epsilon=eps,
                    mean_loss=float(np.mean(recent_losses[-50:])) if recent_losses else None,
                    mean_step_size=float(np.mean(recent_lrs[-50:])) if recent_lrs else None,
                    mean_backtracks=float(np.mean(recent_bts[-50:])) if recent_bts else 0.0,
                )
                obs, _ = self.env.reset()
                obs = self._preprocess_obs(obs)
                ep_return = 0.0
                ep_len = 0

        self.env.close()
        return self.logger.records
