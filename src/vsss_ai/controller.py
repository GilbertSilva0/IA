"""Controle de orientação para o chassi diferencial do FIRASim."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ControllerConfig


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class WheelCommand:
    left: float
    right: float
    heading_error: float
    forward_component: float
    turn_component: float


class OrientationController:
    """Transforma uma ação angular absoluta em duas velocidades de roda.

    Velocidades iguais e positivas movem o FIRASim para a frente. Para erro
    angular positivo, a roda direita recebe valor maior que a esquerda,
    produzindo rotação anti-horária; essa convenção é coberta por teste real.
    """

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()

    def command(
        self,
        current_heading: float,
        desired_heading: float,
        speed_scale: float = 1.0,
    ) -> WheelCommand:
        if not math.isfinite(current_heading) or not math.isfinite(desired_heading):
            raise ValueError("ângulos do controlador devem ser finitos")
        if not math.isfinite(speed_scale) or not 0.0 <= speed_scale <= 1.0:
            raise ValueError("speed_scale deve estar em [0, 1]")
        error = wrap_angle(desired_heading - current_heading)
        alignment = max(0.0, math.cos(error)) ** self.config.heading_slowdown_power
        forward = self.config.forward_wheel_speed * alignment * speed_scale
        turn = clamp(
            self.config.turn_gain * error,
            -self.config.max_turn_component,
            self.config.max_turn_component,
        )
        left = clamp(
            forward - turn,
            -self.config.max_wheel_speed,
            self.config.max_wheel_speed,
        )
        right = clamp(
            forward + turn,
            -self.config.max_wheel_speed,
            self.config.max_wheel_speed,
        )
        return WheelCommand(left, right, error, forward, turn)

