"""Componentes de recompensa separados para comparação experimental."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .config import RewardConfig


@dataclass(frozen=True)
class RewardBreakdown:
    base: float
    uvf: float

    @property
    def total(self) -> float:
        return self.base + self.uvf


def base_reward(
    previous_distance: float,
    current_distance: float,
    termination_reason: str | None,
    config: RewardConfig,
) -> float:
    reward = config.progress_scale * (previous_distance - current_distance)
    reward -= config.base_step_penalty
    if termination_reason in ("target_contact", "success"):
        reward += config.success_reward
    elif termination_reason == "collision":
        reward += config.collision_penalty
    elif termination_reason in ("out_of_bounds", "wall_collision"):
        reward += config.out_of_bounds_penalty
    return reward


def uvf_reward(
    uvf_direction: tuple[float, float],
    robot_velocity: tuple[float, float],
    config: RewardConfig,
) -> float:
    """Shaping v2 ``beta * ((F_hat dot v) / vmax - c_rel)`` em SI.

    A direcao recebida e normalizada aqui, mesmo que o campo UVF ja prometa um
    vetor unitario. Isso torna a hipotese matematica explicita e impede que um
    erro de magnitude no campo altere silenciosamente a escala da recompensa.
    ``RewardConfig.legacy_uvf_v1()`` reproduz a Etapa 6 usando ``beta=1``.
    """

    values = (*uvf_direction, *robot_velocity, config.vmax_mps,
              config.uvf_beta, config.uvf_relative_step_penalty)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("recompensa UVF exige valores finitos")
    if config.vmax_mps <= 0.0:
        raise ValueError("vmax_mps deve ser positivo")
    if config.uvf_beta < 0.0 or config.uvf_relative_step_penalty < 0.0:
        raise ValueError("beta e penalidade relativa UVF nao podem ser negativos")
    if not config.uvf_reward_profile:
        raise ValueError("perfil da recompensa UVF deve ser identificado")
    direction_norm = math.hypot(*uvf_direction)
    if direction_norm <= 1e-12:
        raise ValueError("direcao UVF deve ter norma positiva")
    unit_x = uvf_direction[0] / direction_norm
    unit_y = uvf_direction[1] / direction_norm
    dot = (
        unit_x * robot_velocity[0]
        + unit_y * robot_velocity[1]
    )
    result = config.uvf_beta * (
        dot / config.vmax_mps - config.uvf_relative_step_penalty
    )
    if not math.isfinite(result):
        raise ValueError("recompensa UVF resultou em valor nao finito")
    return result

