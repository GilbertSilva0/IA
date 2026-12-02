"""Recompensa exploratória da Etapa 16, isolada dos protocolos v1/v2/v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import gymnasium as gym
import numpy as np


EXPERIMENTAL_REWARD_PROFILE = "stage16_navigation_obstacle_potential_v1"


@dataclass(frozen=True)
class ExperimentalRewardConfig:
    """Parâmetros do braço exploratório, sem reutilizar o shaping UVF."""

    profile_id: str = EXPERIMENTAL_REWARD_PROFILE
    gamma: float = 0.99
    goal_progress_scale: float = 1.0
    step_penalty: float = 0.01
    obstacle_safe_center_distance_m: float = 0.20
    obstacle_potential_scale: float = 0.50
    success_reward: float = 10.0
    collision_penalty: float = -10.0
    wall_collision_penalty: float = -10.0

    def __post_init__(self) -> None:
        numeric = tuple(
            value for name, value in asdict(self).items() if name != "profile_id"
        )
        if not self.profile_id.strip():
            raise ValueError("profile_id experimental não pode ser vazio")
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("configuração experimental deve conter valores finitos")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma experimental deve estar em (0, 1]")
        if self.goal_progress_scale < 0.0 or self.step_penalty < 0.0:
            raise ValueError("escalas de progresso e passo não podem ser negativas")
        if self.obstacle_safe_center_distance_m <= 0.0:
            raise ValueError("distância segura deve ser positiva")
        if self.obstacle_potential_scale < 0.0:
            raise ValueError("escala do potencial não pode ser negativa")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ExperimentalRewardConfig":
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                "campos experimentais desconhecidos: " + ", ".join(sorted(unknown))
            )
        return cls(**dict(values))


@dataclass(frozen=True)
class ExperimentalRewardBreakdown:
    goal_progress: float
    obstacle_potential: float
    step: float
    terminal: float
    previous_obstacle_distance_m: float
    current_obstacle_distance_m: float

    @property
    def total(self) -> float:
        return self.goal_progress + self.obstacle_potential + self.step + self.terminal


def obstacle_risk(distance_m: float, config: ExperimentalRewardConfig) -> float:
    """Risco quadrático normalizado, zero fora da zona de segurança."""

    if not math.isfinite(distance_m) or distance_m < 0.0:
        raise ValueError("distância ao obstáculo deve ser finita e não negativa")
    penetration = max(
        0.0,
        (config.obstacle_safe_center_distance_m - distance_m)
        / config.obstacle_safe_center_distance_m,
    )
    return penetration * penetration


def obstacle_potential(
    distance_m: float, config: ExperimentalRewardConfig
) -> float:
    """Potencial não positivo; maior risco produz valor mais negativo."""

    return -config.obstacle_potential_scale * obstacle_risk(distance_m, config)


def experimental_navigation_reward(
    *,
    previous_target_distance_m: float,
    current_target_distance_m: float,
    previous_obstacle_distance_m: float,
    current_obstacle_distance_m: float,
    termination_reason: str | None,
    config: ExperimentalRewardConfig,
) -> ExperimentalRewardBreakdown:
    """Calcula o reward exploratório sem duplicar o progresso da base original.

    O termo de obstáculo é ``gamma * Phi(s') - Phi(s)``. O wrapper substitui a
    recompensa produzida pelo ambiente; portanto o progresso original não é
    somado uma segunda vez. Não se reivindica invariância da política ótima.
    """

    values = (
        previous_target_distance_m,
        current_target_distance_m,
        previous_obstacle_distance_m,
        current_obstacle_distance_m,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("distâncias da recompensa devem ser finitas e não negativas")
    goal = config.goal_progress_scale * (
        previous_target_distance_m - current_target_distance_m
    )
    previous_potential = obstacle_potential(previous_obstacle_distance_m, config)
    current_potential = obstacle_potential(current_obstacle_distance_m, config)
    obstacle = config.gamma * current_potential - previous_potential
    terminal = 0.0
    if termination_reason in ("target_contact", "success"):
        terminal = config.success_reward
    elif termination_reason == "collision":
        terminal = config.collision_penalty
    elif termination_reason in ("out_of_bounds", "wall_collision"):
        terminal = config.wall_collision_penalty
    result = ExperimentalRewardBreakdown(
        goal_progress=goal,
        obstacle_potential=obstacle,
        step=-config.step_penalty,
        terminal=terminal,
        previous_obstacle_distance_m=previous_obstacle_distance_m,
        current_obstacle_distance_m=current_obstacle_distance_m,
    )
    if not math.isfinite(result.total):
        raise ValueError("recompensa experimental resultou em valor não finito")
    return result


def _target_distance(observation: np.ndarray) -> float:
    return math.hypot(float(observation[6]), float(observation[7]))


def _minimum_obstacle_distance(observation: np.ndarray) -> float:
    return min(
        math.hypot(float(observation[index]), float(observation[index + 1]))
        for index in (10, 12, 14)
    )


class ExperimentalRewardWrapper(gym.Wrapper[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    """Substitui somente o reward e preserva ação, estado, física e terminação."""

    def __init__(self, env: gym.Env, config: ExperimentalRewardConfig) -> None:
        super().__init__(env)
        self.experimental_reward_config = config
        self.config = env.unwrapped.config
        self._last_observation: np.ndarray | None = None

    @property
    def current_frame(self) -> Any:
        return self.env.unwrapped.current_frame

    @property
    def client(self) -> Any:
        return self.env.unwrapped.client

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._last_observation = np.asarray(observation, dtype=np.float32).copy()
        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._last_observation is None:
            raise RuntimeError("reset deve ser chamado antes de step")
        previous = self._last_observation
        next_observation, original_reward, terminated, truncated, original_info = (
            self.env.step(action)
        )
        current = np.asarray(next_observation, dtype=np.float32)
        reason = original_info.get("termination_reason") if terminated else None
        breakdown = experimental_navigation_reward(
            previous_target_distance_m=_target_distance(previous),
            current_target_distance_m=_target_distance(current),
            previous_obstacle_distance_m=_minimum_obstacle_distance(previous),
            current_obstacle_distance_m=_minimum_obstacle_distance(current),
            termination_reason=reason,
            config=self.experimental_reward_config,
        )
        info = dict(original_info)
        info.update(
            {
                "original_total_reward": float(original_reward),
                "original_base_reward": float(original_info["base_reward"]),
                "original_uvf_reward": float(original_info["uvf_reward"]),
                "reward_profile": self.experimental_reward_config.profile_id,
                "experimental_goal_progress_reward": breakdown.goal_progress,
                "experimental_obstacle_potential_reward": breakdown.obstacle_potential,
                "experimental_step_reward": breakdown.step,
                "experimental_terminal_reward": breakdown.terminal,
                "experimental_previous_obstacle_distance_m": (
                    breakdown.previous_obstacle_distance_m
                ),
                "experimental_current_obstacle_distance_m": (
                    breakdown.current_obstacle_distance_m
                ),
                # Compatibilidade com o loop DDPG existente: a recompensa
                # experimental completa ocupa o componente base e UVF fica zero.
                "base_reward": breakdown.total,
                "uvf_reward": 0.0,
                "uvf_enabled": False,
            }
        )
        self._last_observation = current.copy()
        return next_observation, breakdown.total, terminated, truncated, info

