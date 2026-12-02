"""Hiperparâmetros compartilhados pelas duas variantes DDPG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class DDPGConfig:
    state_dim: int = 16
    action_dim: int = 1
    action_limit: float = math.pi
    hidden_sizes: tuple[int, int] = (256, 256)
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 128
    replay_capacity: int = 100_000
    exploration_noise_start: float = 0.5
    exploration_noise_end: float = 0.05
    # Provisórios porque o artigo não os especifica.
    tau: float = 0.005
    warmup_steps: int = 256
    update_after_steps: int = 256
    update_frequency: int = 1
    gradient_steps: int = 1
    exploration_decay_steps: int = 100_000
    final_training_episodes: int = 2_000
    max_episode_steps: int = 600

    def __post_init__(self) -> None:
        if self.state_dim <= 0 or self.action_dim <= 0:
            raise ValueError("dimensões de estado e ação devem ser positivas")
        if len(self.hidden_sizes) != 2 or any(size <= 0 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes deve conter duas camadas positivas")
        if self.action_limit <= 0.0:
            raise ValueError("action_limit deve ser positivo")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma deve estar em (0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau deve estar em (0, 1]")
        if self.batch_size <= 0 or self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity deve comportar o batch")
        if self.exploration_noise_start < 0.0 or self.exploration_noise_end < 0.0:
            raise ValueError("limites de ruído não podem ser negativos")
        if self.exploration_noise_start < self.exploration_noise_end:
            raise ValueError("ruído inicial deve ser maior ou igual ao final")
        integer_fields = (
            self.warmup_steps,
            self.update_after_steps,
            self.update_frequency,
            self.gradient_steps,
            self.exploration_decay_steps,
            self.final_training_episodes,
            self.max_episode_steps,
        )
        if any(value <= 0 for value in integer_fields):
            raise ValueError("contadores DDPG devem ser positivos")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "DDPGConfig":
        data = dict(values)
        if "hidden_sizes" in data:
            data["hidden_sizes"] = tuple(int(value) for value in data["hidden_sizes"])
        return cls(**data)

    def noise_standard_deviation(self, environment_steps: int) -> float:
        fraction = min(max(environment_steps, 0) / self.exploration_decay_steps, 1.0)
        return self.exploration_noise_start + fraction * (
            self.exploration_noise_end - self.exploration_noise_start
        )
