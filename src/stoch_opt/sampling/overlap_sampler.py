"""Próbkowanie z trwałością danych (Data Persistency / 50% Overlap) dla ML i RL.

Implementacja oparta na:
- Lapucci & Pucci (2026), "Effectively Leveraging Momentum Terms in Stochastic Line
  Search Frameworks for Fast Optimization of Finite-Sum Problems" (sekcja 3.2, str. 8 i 12).
- Berahas & Takáč (2020) / Rafati & Marcia (2019), "Deep Reinforcement Learning via
  L-BFGS Optimization" (nakładka paczek O_k w DQN).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


class OverlapBatchSampler:
    """Sampler generujący kolejne pary indeksów (overlap_indices, new_indices) z 50% nakładką.

    Zgodnie z Lapucci & Pucci (2026, sekcja 3.2):
    - W każdej epoce zbiór indeksów jest tasowany i dzielony na rozłączne pół-paczki
      R_0, R_1, ..., R_{K-1} o rozmiarze `half_batch_size` (= batch_size // 2).
    - W iteracji j paczka ma postać B_j = R_{j-1} U R_j, przy czym:
      - na samym początku (jeśli brak poprzedniej połowy) `overlap_indices` jest puste (krok SGD),
      - w każdym kolejnym kroku `overlap_indices` to poprzednia nowa połowa R_{j-1},
        a `new_indices` to bieżąca nowa połowa R_j.
    - Zachowanie jawnego podziału na dwie połowy pozwala w `MBCG-DP` obliczyć
      grad(R_{j-1}) i grad(R_j) bez żadnych dodatkowych wywołań backward.
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        persist_across_epochs: bool = True,
        seed: int | None = None,
    ) -> None:
        if batch_size < 2 or batch_size % 2 != 0:
            raise ValueError("batch_size dla 50% nakładki musi być parzystą liczbą >= 2.")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.half_size = self.batch_size // 2
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.persist_across_epochs = persist_across_epochs
        self._rng = np.random.default_rng(seed)
        self._prev_half: list[int] | None = None

    def reset_state(self) -> None:
        self._prev_half = None

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.half_size
        return (self.dataset_size + self.half_size - 1) // self.half_size

    def __iter__(self) -> Iterator[tuple[list[int], list[int]]]:
        if self.shuffle:
            indices = self._rng.permutation(self.dataset_size).tolist()
        else:
            indices = list(range(self.dataset_size))

        halves: list[list[int]] = []
        for start in range(0, self.dataset_size, self.half_size):
            chunk = indices[start : start + self.half_size]
            if self.drop_last and len(chunk) < self.half_size:
                break
            halves.append(chunk)

        if not self.persist_across_epochs:
            self._prev_half = None

        for new_half in halves:
            overlap = [] if self._prev_half is None else self._prev_half
            yield overlap, new_half
            self._prev_half = new_half


def collate_subset(
    dataset: Dataset, indices: list[int], device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Buduje parę tensorów (X, y) dla podanej listy indeksów (szybka ścieżka dla TensorDataset / SparseTensorDataset)."""
    if not indices:
        return None
    if hasattr(dataset, "get_batch"):
        x_t, y_t = dataset.get_batch(indices)
    elif hasattr(dataset, "tensors") and len(dataset.tensors) == 2:
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=dataset.tensors[0].device)
        x_t = dataset.tensors[0][idx_t]
        y_t = dataset.tensors[1][idx_t]
    else:
        xs = []
        ys = []
        for idx in indices:
            x, y = dataset[idx]
            xs.append(x if isinstance(x, torch.Tensor) else torch.as_tensor(x))
            ys.append(y if isinstance(y, torch.Tensor) else torch.as_tensor(y))
        x_t = torch.stack(xs, dim=0)
        y_t = torch.stack(ys, dim=0)
    if device is not None:
        x_t = x_t.to(device)
        y_t = y_t.to(device)
    return x_t, y_t


@dataclass
class TransitionBatch:
    """Paczka przejść RL (s, a, r, s', done) w postaci tensorów PyTorch."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor

    def __len__(self) -> int:
        return int(self.states.shape[0])

    def to(self, device: torch.device | str) -> TransitionBatch:
        return TransitionBatch(
            states=self.states.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_states=self.next_states.to(device),
            dones=self.dones.to(device),
        )

    @staticmethod
    def concat(a: TransitionBatch | None, b: TransitionBatch) -> TransitionBatch:
        if a is None or len(a) == 0:
            return b
        return TransitionBatch(
            states=torch.cat([a.states, b.states], dim=0),
            actions=torch.cat([a.actions, b.actions], dim=0),
            rewards=torch.cat([a.rewards, b.rewards], dim=0),
            next_states=torch.cat([a.next_states, b.next_states], dim=0),
            dones=torch.cat([a.dones, b.dones], dim=0),
        )


class OverlapReplayBuffer:
    """Bufor powtórek RL wspierający zarówno standardowe próbkowanie, jak i 50% nakładkę (MBCG-DP / Multi-Batch L-BFGS).

    Obsługuje dwa tryby:
    1. Klasyczny Replay Buffer (`streaming_clear=False`): stała pojemność `capacity`,
       metoda `sample_overlapping(batch_size)` zwraca `(prev_half, new_half)` z 50% trwałością.
    2. Tryb Rafati & Marcia (2019) (`streaming_clear=True`): mały bufor doświadczeń D
       o pojemności b, opróżniany po każdym kroku optymalizacji z zachowaniem O_{k-1}.
    """

    def __init__(
        self,
        capacity: int,
        state_shape: tuple[int, ...],
        state_dtype: np.dtype = np.float32,
        seed: int | None = None,
    ) -> None:
        self.capacity = int(capacity)
        self.states = np.zeros((self.capacity, *state_shape), dtype=state_dtype)
        self.next_states = np.zeros((self.capacity, *state_shape), dtype=state_dtype)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._prev_overlap: TransitionBatch | None = None

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self._ptr] = state
        self.actions[self._ptr] = int(action)
        self.rewards[self._ptr] = float(reward)
        self.next_states[self._ptr] = next_state
        self.dones[self._ptr] = 1.0 if done else 0.0
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def clear(self) -> None:
        self._ptr = 0
        self._size = 0

    def reset_overlap(self) -> None:
        self._prev_overlap = None

    def _gather(self, indices: np.ndarray, device: torch.device | str) -> TransitionBatch:
        return TransitionBatch(
            states=torch.as_tensor(self.states[indices], dtype=torch.float32, device=device),
            actions=torch.as_tensor(self.actions[indices], dtype=torch.int64, device=device),
            rewards=torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device),
            next_states=torch.as_tensor(
                self.next_states[indices], dtype=torch.float32, device=device
            ),
            dones=torch.as_tensor(self.dones[indices], dtype=torch.float32, device=device),
        )

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> TransitionBatch:
        idx = self._rng.integers(0, self._size, size=min(batch_size, self._size))
        return self._gather(idx, device)

    def sample_overlapping(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> tuple[TransitionBatch | None, TransitionBatch]:
        """Zwraca parę (overlap_half, new_half) o rozmiarach ok. batch_size / 2."""
        half = max(1, batch_size // 2)
        new_half = self.sample(half, device=device)
        overlap = None if self._prev_overlap is None else self._prev_overlap.to(device)
        self._prev_overlap = new_half.to("cpu")
        return overlap, new_half

    def pop_all_as_overlap(
        self, device: torch.device | str = "cpu"
    ) -> tuple[TransitionBatch | None, TransitionBatch]:
        """Tryb Rafati & Marcia (2019): bieżąca zawartość D staje się O_k, a D jest opróżniane."""
        idx = np.arange(self._size)
        current = self._gather(idx, device)
        overlap = None if self._prev_overlap is None else self._prev_overlap.to(device)
        self._prev_overlap = current.to("cpu")
        self.clear()
        return overlap, current
