"""Univector Field clássico, independente do FHOBots.

Implementa o campo move-to-goal por duas espirais hiperbólicas e a composição
com o campo de repulsão do obstáculo mais próximo por peso gaussiano. A base é
Lim et al., *Evolutionary Univector Field-based Navigation with Collision
Avoidance for Mobile Robot* (IFAC 2008), especialmente as equações 2, 4, 5 e 6.

O FHOBots usa atração radial, repulsão radial e um termo tangencial heurístico;
portanto, não é matematicamente equivalente a esta formulação.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .config import UVFConfig


Vector = tuple[float, float]


@dataclass(frozen=True)
class UVFResult:
    direction: Vector
    move_to_goal_direction: Vector
    repulsive_direction: Vector | None
    gaussian_weight: float
    closest_obstacle_distance: float | None
    closest_obstacle_index: int | None
    virtual_obstacle: Vector | None
    obstacle_shift: Vector | None
    avoidance_direction: Vector | None


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def vector_from_angle(angle: float) -> Vector:
    return math.cos(angle), math.sin(angle)


def angle_of(vector: Vector) -> float:
    return math.atan2(vector[1], vector[0])


def normalize(vector: Vector, fallback: Vector = (1.0, 0.0)) -> Vector:
    magnitude = math.hypot(*vector)
    if not math.isfinite(magnitude) or magnitude <= 1e-12:
        return fallback
    return vector[0] / magnitude, vector[1] / magnitude


def rotate(vector: Vector, angle: float) -> Vector:
    cosine, sine = math.cos(angle), math.sin(angle)
    return (
        cosine * vector[0] - sine * vector[1],
        sine * vector[0] + cosine * vector[1],
    )


class UnivectorField:
    def __init__(self, config: UVFConfig | None = None) -> None:
        self.config = config or UVFConfig()
        if self.config.spiral_radius_m <= 0.0:
            raise ValueError("spiral_radius_m deve ser positivo")
        if self.config.spiral_smoothing_m < 0.0:
            raise ValueError("spiral_smoothing_m não pode ser negativo")
        if self.config.obstacle_sigma_m <= 0.0:
            raise ValueError("obstacle_sigma_m deve ser positivo")
        if self.config.obstacle_shift_gain_s < 0.0:
            raise ValueError("obstacle_shift_gain_s não pode ser negativo")

    def hyperbolic_spiral_angle(self, position: Vector, clockwise: bool) -> float:
        """Equação 2 no referencial em que a espiral está na origem."""

        rho = math.hypot(*position)
        theta = math.atan2(position[1], position[0])
        de = self.config.spiral_radius_m
        kr = self.config.spiral_smoothing_m
        # Eq. 2 do artigo: o sinal + representa CW e o sinal - representa CCW.
        sign = 1.0 if clockwise else -1.0
        if rho > de:
            offset = sign * (math.pi / 2.0) * (2.0 - ((de + kr) / (rho + kr)))
        else:
            offset = sign * (math.pi / 2.0) * math.sqrt(max(0.0, rho / de))
        return wrap_angle(theta + offset)

    def move_to_goal_angle(
        self,
        robot: Vector,
        target: Vector,
        target_heading: float | None = None,
    ) -> float:
        """Equação 4, rotacionada para uma postura final arbitrária."""

        heading = self.config.target_heading_rad if target_heading is None else target_heading
        translated_world = (robot[0] - target[0], robot[1] - target[1])
        x, y = rotate(translated_world, -heading)
        de = self.config.spiral_radius_m

        yl = y + de
        yr = y - de
        p_left = (x, y - de)
        p_right = (x, y + de)

        if -de <= y < de:
            clockwise = vector_from_angle(self.hyperbolic_spiral_angle(p_right, True))
            counterclockwise = vector_from_angle(
                self.hyperbolic_spiral_angle(p_left, False)
            )
            combined = (
                (yl * counterclockwise[0] - yr * clockwise[0]) / (2.0 * de),
                (yl * counterclockwise[1] - yr * clockwise[1]) / (2.0 * de),
            )
            local_angle = angle_of(normalize(combined))
        elif y < -de:
            local_angle = self.hyperbolic_spiral_angle(p_left, True)
        else:
            local_angle = self.hyperbolic_spiral_angle(p_right, False)
        return wrap_angle(local_angle + heading)

    @staticmethod
    def repulsive_angle(robot: Vector, obstacle: Vector) -> float:
        return math.atan2(robot[1] - obstacle[1], robot[0] - obstacle[0])

    def avoidance_direction(
        self, robot: Vector, virtual_obstacle: Vector, move_direction: Vector
    ) -> Vector:
        """Repulsão da Eq. 5 com extensão tangencial anti-mínimo-local.

        O lado tangencial afasta o robô do lado em que o obstáculo intercepta
        a direção move-to-goal. A componente radial continua positiva para
        preservar afastamento; a extensão é declarada, não atribuída ao artigo.
        """

        away = normalize(
            (robot[0] - virtual_obstacle[0], robot[1] - virtual_obstacle[1])
        )
        toward_obstacle = (
            virtual_obstacle[0] - robot[0],
            virtual_obstacle[1] - robot[1],
        )
        cross = (
            move_direction[0] * toward_obstacle[1]
            - move_direction[1] * toward_obstacle[0]
        )
        # Obstáculo à frente: remover a componente radial para trás evita que
        # a repulsão anule completamente o avanço ao alvo.
        repulsion = away
        obstacle_ahead = (
            toward_obstacle[0] * move_direction[0]
            + toward_obstacle[1] * move_direction[1]
        )
        backward = away[0] * move_direction[0] + away[1] * move_direction[1]
        if obstacle_ahead > 0.0 and backward < 0.0:
            repulsion = (
                away[0] - backward * move_direction[0],
                away[1] - backward * move_direction[1],
            )
        # Obstáculo à esquerda -> contorno pela direita (tangente CCW do away).
        tangent = (-away[1], away[0]) if cross >= 0.0 else (away[1], -away[0])
        return normalize(
            (
                self.config.obstacle_repulsion_gain * repulsion[0]
                + self.config.obstacle_tangential_gain * tangent[0],
                self.config.obstacle_repulsion_gain * repulsion[1]
                + self.config.obstacle_tangential_gain * tangent[1],
            )
        )

    def gaussian_weight(self, center_distance: float) -> float:
        """Peso gaussiano da equação 6; dentro de d_min, somente desvio."""

        if center_distance <= self.config.obstacle_min_distance_m:
            return 1.0
        normalized = (
            center_distance - self.config.obstacle_min_distance_m
        ) / self.config.obstacle_sigma_m
        return math.exp(-0.5 * normalized * normalized)

    def virtual_obstacle(
        self,
        robot: Vector,
        robot_velocity: Vector,
        obstacle: Vector,
        obstacle_velocity: Vector,
    ) -> tuple[Vector, Vector]:
        """Equação 5: obstáculo real somado ao shifting vector limitado por d."""

        shift = (
            self.config.obstacle_shift_gain_s * (obstacle_velocity[0] - robot_velocity[0]),
            self.config.obstacle_shift_gain_s * (obstacle_velocity[1] - robot_velocity[1]),
        )
        distance = math.dist(robot, obstacle)
        shift_norm = math.hypot(*shift)
        if shift_norm > distance and shift_norm > 0.0:
            scale = distance / shift_norm
            shift = shift[0] * scale, shift[1] * scale
        return (obstacle[0] + shift[0], obstacle[1] + shift[1]), shift

    def direction(
        self,
        robot: Vector,
        target: Vector,
        obstacles: Sequence[Vector] = (),
        target_heading: float | None = None,
        robot_velocity: Vector = (0.0, 0.0),
        obstacle_velocities: Sequence[Vector] | None = None,
    ) -> UVFResult:
        velocities = obstacle_velocities or [(0.0, 0.0)] * len(obstacles)
        if len(velocities) != len(obstacles):
            raise ValueError("obstacle_velocities deve corresponder aos obstáculos")
        values = (
            *robot,
            *target,
            *robot_velocity,
            *(value for point in obstacles for value in point),
            *(value for velocity in velocities for value in velocity),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("UVF recebeu coordenada não finita")

        move_angle = self.move_to_goal_angle(robot, target, target_heading)
        move_direction = vector_from_angle(move_angle)
        if not obstacles:
            return UVFResult(
                move_direction, move_direction, None, 0.0, None, None, None, None, None
            )

        virtual = [
            self.virtual_obstacle(robot, robot_velocity, obstacle, velocity)
            for obstacle, velocity in zip(obstacles, velocities)
        ]
        closest_index, (closest, shift) = min(
            enumerate(virtual), key=lambda item: math.dist(robot, item[1][0])
        )
        center_distance = math.dist(robot, closest)
        repulsive_angle = self.repulsive_angle(robot, closest)
        weight = self.gaussian_weight(center_distance)
        avoid_direction = self.avoidance_direction(robot, closest, move_direction)
        avoid_angle = angle_of(avoid_direction)

        # Interpolação circular da composição angular evita a descontinuidade
        # numérica em -pi/pi sem alterar os extremos definidos no artigo.
        delta = wrap_angle(avoid_angle - move_angle)
        composed_angle = wrap_angle(move_angle + weight * delta)
        repulsive_direction = vector_from_angle(repulsive_angle)
        return UVFResult(
            direction=vector_from_angle(composed_angle),
            move_to_goal_direction=move_direction,
            repulsive_direction=repulsive_direction,
            gaussian_weight=weight,
            closest_obstacle_distance=center_distance,
            closest_obstacle_index=closest_index,
            virtual_obstacle=closest,
            obstacle_shift=shift,
            avoidance_direction=avoid_direction,
        )

