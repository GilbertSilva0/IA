"""Replay buffer determinístico e serializável para retomada fiel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TransitionBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


class ReplayBuffer:
    def __init__(
        self,
        state_dim: int = 16,
        action_dim: int = 1,
        capacity: int = 100_000,
        seed: int = 0,
    ) -> None:
        if state_dim <= 0 or action_dim <= 0 or capacity <= 0:
            raise ValueError("dimensões e capacidade devem ser positivas")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.next_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.truncated = np.empty((capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        state_array = np.asarray(state, dtype=np.float32)
        action_array = np.asarray(action, dtype=np.float32)
        next_state_array = np.asarray(next_state, dtype=np.float32)
        if state_array.shape != (self.state_dim,):
            raise ValueError(f"state deve ter shape ({self.state_dim},)")
        if next_state_array.shape != (self.state_dim,):
            raise ValueError(f"next_state deve ter shape ({self.state_dim},)")
        if action_array.shape != (self.action_dim,):
            raise ValueError(f"action deve ter shape ({self.action_dim},)")
        if not all(
            np.all(np.isfinite(value))
            for value in (state_array, action_array, next_state_array)
        ) or not np.isfinite(reward):
            raise ValueError("transição deve conter somente valores finitos")
        index = self.position
        self.states[index] = state_array
        self.actions[index] = action_array
        self.rewards[index, 0] = float(reward)
        self.next_states[index] = next_state_array
        self.terminated[index, 0] = float(terminated)
        self.truncated[index, 0] = float(truncated)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> TransitionBatch:
        if batch_size <= 0 or batch_size > self.size:
            raise ValueError("batch_size inválido para o conteúdo do replay")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return TransitionBatch(
            states=self.states[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_states=self.next_states[indices].copy(),
            terminated=self.terminated[indices].copy(),
            truncated=self.truncated[indices].copy(),
        )

    def state_dict(self, include_data: bool = True) -> dict[str, Any]:
        state: dict[str, Any] = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "capacity": self.capacity,
            "position": self.position,
            "size": self.size,
            "rng_state": self.rng.bit_generator.state,
            "data_included": include_data,
        }
        if include_data:
            # Só o prefixo válido é salvo; slots futuros não inicializados não
            # afetam amostragem nem retomada.
            state["states"] = self.states[: self.size].copy()
            state["actions"] = self.actions[: self.size].copy()
            state["rewards"] = self.rewards[: self.size].copy()
            state["next_states"] = self.next_states[: self.size].copy()
            state["terminated"] = self.terminated[: self.size].copy()
            state["truncated"] = self.truncated[: self.size].copy()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected = (self.state_dim, self.action_dim, self.capacity)
        observed = (state["state_dim"], state["action_dim"], state["capacity"])
        if observed != expected:
            raise ValueError(f"configuração de replay incompatível: {observed} != {expected}")
        if not state.get("data_included"):
            raise ValueError("checkpoint não contém dados do replay")
        size = int(state["size"])
        if not 0 <= size <= self.capacity:
            raise ValueError("tamanho inválido no checkpoint do replay")
        for name in (
            "states", "actions", "rewards", "next_states", "terminated", "truncated"
        ):
            target = getattr(self, name)
            values = np.asarray(state[name], dtype=np.float32)
            if values.shape != target[:size].shape:
                raise ValueError(f"shape incompatível para {name}: {values.shape}")
            target[:size] = values
        self.size = size
        self.position = int(state["position"])
        self.rng.bit_generator.state = state["rng_state"]
