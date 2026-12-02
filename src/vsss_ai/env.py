"""Ambiente Gymnasium de navegação de um robô VSSS no FIRASim."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from . import collision_geometry
from .config import (
    COLLISION_MODEL_V2_PHYSICAL,
    COLLISION_MODELS,
    EnvironmentConfig,
)
from .controller import OrientationController, WheelCommand
from .firasim_client import (
    BallState,
    FIRASimClient,
    FIRASimProtocolError,
    FIRASimTimeout,
    RobotPlacement,
    RobotState,
    WorldFrame,
    wrap_angle,
)
from .rewards import RewardBreakdown, base_reward, uvf_reward
from .uvf import UVFResult, UnivectorField


class ResetValidationError(RuntimeError):
    pass


def oriented_square_circle_contact(
    square_center: tuple[float, float],
    square_orientation: float,
    square_half_extent: float,
    circle_center: tuple[float, float],
    circle_radius: float,
    tolerance: float = 0.0,
) -> bool:
    """Detecta interseção entre quadrado orientado e círculo.

    O centro do círculo é transformado ao referencial local do quadrado. O
    ponto local mais próximo é obtido por clamp em cada eixo; há contato quando
    a distância desse ponto ao centro do círculo não excede raio+tolerância.
    """

    values = (
        *square_center,
        square_orientation,
        square_half_extent,
        *circle_center,
        circle_radius,
        tolerance,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("geometria de contato deve conter valores finitos")
    if square_half_extent <= 0.0:
        raise ValueError("semilado do quadrado deve ser positivo")
    if circle_radius <= 0.0:
        raise ValueError("raio do círculo deve ser positivo")
    if tolerance < 0.0:
        raise ValueError("tolerância de contato não pode ser negativa")

    delta_x = circle_center[0] - square_center[0]
    delta_y = circle_center[1] - square_center[1]
    cosine = math.cos(square_orientation)
    sine = math.sin(square_orientation)
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    closest_x = max(-square_half_extent, min(square_half_extent, local_x))
    closest_y = max(-square_half_extent, min(square_half_extent, local_y))
    separation_x = local_x - closest_x
    separation_y = local_y - closest_y
    effective_radius = circle_radius + tolerance
    return separation_x * separation_x + separation_y * separation_y <= effective_radius**2


@dataclass(frozen=True)
class ResetScenario:
    agent: RobotPlacement
    target: BallState
    obstacles: tuple[RobotPlacement, RobotPlacement, RobotPlacement]

    @classmethod
    def from_mapping(
        cls, data: dict[str, Any], config: EnvironmentConfig
    ) -> "ResetScenario":
        agent_data = data["agent"]
        target_data = data["target"]
        obstacle_data = data["obstacles"]
        if len(obstacle_data) != 3:
            raise ValueError("cenário explícito deve conter três obstáculos")
        agent = RobotPlacement(
            config.agent_id,
            config.agent_yellow,
            float(agent_data["x"]),
            float(agent_data["y"]),
            float(agent_data["orientation_rad"]),
            True,
        )
        obstacles = tuple(
            RobotPlacement(
                robot_id,
                config.obstacle_yellow,
                float(item["x"]),
                float(item["y"]),
                float(item.get("orientation_rad", 0.0)),
                True,
            )
            for robot_id, item in zip(config.obstacle_ids, obstacle_data)
        )
        return cls(
            agent=agent,
            target=BallState(float(target_data["x"]), float(target_data["y"])),
            obstacles=obstacles,  # type: ignore[arg-type]
        )


class VSSSNavigationEnv(gym.Env[np.ndarray, np.ndarray]):
    """Navegação até a bola com três adversários estacionários.

    Observação, nesta ordem (16 números): ``x, y, sin(theta), cos(theta), vx,
    vy, target_dx, target_dy, uvf_x, uvf_y`` e três pares ``obstacle_dx,
    obstacle_dy``. A ação tem shape ``(1,)`` e é um ângulo absoluto em radianos
    no intervalo ``[-pi, pi]``.
    """

    metadata = {"render_modes": []}

    NOMINAL_FIELD_LENGTH = 1.5
    NOMINAL_FIELD_WIDTH = 1.3
    TERMINATION_PRIORITY = (
        "collision",
        "out_of_bounds",
        "wall_collision",
        "target_contact",
    )

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        client: FIRASimClient | Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EnvironmentConfig()
        if self.config.collision_model not in COLLISION_MODELS:
            raise ValueError(f"collision_model desconhecido: {self.config.collision_model}")
        tolerance = self.config.collision_contact_tolerance_m
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("collision_contact_tolerance_m deve ser finito e não negativo")
        if not math.isfinite(self.config.field_wall_thickness_m) or self.config.field_wall_thickness_m <= 0.0:
            raise ValueError("field_wall_thickness_m deve ser finito e positivo")
        self.last_boundary_contact: str | None = None
        self.client = client or FIRASimClient(default_timeout=self.config.frame_timeout_s)
        self._owns_client = client is None
        self.controller = OrientationController(self.config.controller)
        self.uvf = UnivectorField(self.config.uvf)
        self._frame: WorldFrame | None = None
        self._steps = 0
        self._closed = False
        self.last_termination_reason: str | None = None
        # O transporte UDP e o relógio interno do FIRASim não são
        # deterministicamente controláveis por seed; declarar isso evita que a
        # API Gymnasium prometa uma propriedade que o simulador não oferece.
        self.spec = EnvSpec(
            id="VSSSNavigation-v0",
            entry_point="vsss_ai.env:VSSSNavigationEnv",
            max_episode_steps=self.config.max_steps,
            nondeterministic=True,
        )

        length, width = self.NOMINAL_FIELD_LENGTH, self.NOMINAL_FIELD_WIDTH
        low = np.array(
            [
                -length / 2, -width / 2, -1, -1, -np.inf, -np.inf,
                -length, -width, -1, -1,
                -length, -width, -length, -width, -length, -width,
            ],
            dtype=np.float32,
        )
        high = np.array(
            [
                length / 2, width / 2, 1, 1, np.inf, np.inf,
                length, width, 1, 1,
                length, width, length, width, length, width,
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-math.pi], dtype=np.float32),
            high=np.array([math.pi], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def current_frame(self) -> WorldFrame:
        if self._frame is None:
            raise RuntimeError("reset() deve ser chamado antes de acessar o quadro")
        return self._frame

    def _active_robot(self, frame: WorldFrame) -> RobotState:
        return frame.robot(self.config.agent_id, self.config.agent_yellow)

    def _obstacle_robots(self, frame: WorldFrame) -> tuple[RobotState, ...]:
        return tuple(
            frame.robot(robot_id, self.config.obstacle_yellow)
            for robot_id in self.config.obstacle_ids
        )

    def _uvf(self, frame: WorldFrame) -> UVFResult:
        robot = self._active_robot(frame)
        obstacles = self._obstacle_robots(frame)
        return self.uvf.direction(
            (robot.x, robot.y),
            (frame.ball.x, frame.ball.y),
            [(item.x, item.y) for item in obstacles],
            robot_velocity=(robot.vx, robot.vy),
            obstacle_velocities=[(item.vx, item.vy) for item in obstacles],
        )

    def _observation(self, frame: WorldFrame) -> np.ndarray:
        robot = self._active_robot(frame)
        obstacles = self._obstacle_robots(frame)
        uvf = self._uvf(frame).direction
        values = [
            robot.x,
            robot.y,
            math.sin(robot.orientation),
            math.cos(robot.orientation),
            robot.vx,
            robot.vy,
            frame.ball.x - robot.x,
            frame.ball.y - robot.y,
            uvf[0],
            uvf[1],
        ]
        for obstacle in obstacles:
            values.extend((obstacle.x - robot.x, obstacle.y - robot.y))
        observation = np.asarray(values, dtype=np.float32)
        if observation.shape != (16,) or not np.all(np.isfinite(observation)):
            raise FIRASimProtocolError("observação inválida ou não finita")
        return observation

    def _sample_point(self, length: float, width: float) -> tuple[float, float]:
        margin = self.config.sampling_margin_m
        return (
            float(self.np_random.uniform(-length / 2 + margin, length / 2 - margin)),
            float(self.np_random.uniform(-width / 2 + margin, width / 2 - margin)),
        )

    def _sample_scenario(self, frame: WorldFrame) -> ResetScenario:
        length = frame.field.length or self.NOMINAL_FIELD_LENGTH
        width = frame.field.width or self.NOMINAL_FIELD_WIDTH
        points: list[tuple[float, float]] = []
        for index in range(5):
            for _attempt in range(self.config.sampling_attempts):
                candidate = self._sample_point(length, width)
                minimum = (
                    self.config.sampling_min_target_distance_m
                    if index == 1
                    else self.config.sampling_min_robot_distance_m
                )
                if index == 1:
                    valid = math.dist(candidate, points[0]) >= minimum
                else:
                    valid = all(
                        math.dist(candidate, existing)
                        >= self.config.sampling_min_robot_distance_m
                        for existing in points
                    )
                if valid:
                    points.append(candidate)
                    break
            else:
                raise ResetValidationError("não foi possível amostrar cenário sem sobreposição")

        agent_xy, target_xy, *obstacle_points = points
        agent = RobotPlacement(
            self.config.agent_id,
            self.config.agent_yellow,
            *agent_xy,
            float(self.np_random.uniform(-math.pi, math.pi)),
            True,
        )
        obstacles = tuple(
            RobotPlacement(
                robot_id,
                self.config.obstacle_yellow,
                point[0],
                point[1],
                float(self.np_random.uniform(-math.pi, math.pi)),
                True,
            )
            for robot_id, point in zip(self.config.obstacle_ids, obstacle_points)
        )
        return ResetScenario(
            agent=agent,
            target=BallState(target_xy[0], target_xy[1]),
            obstacles=obstacles,  # type: ignore[arg-type]
        )

    def _placements(self, scenario: ResetScenario) -> list[RobotPlacement]:
        placements = [scenario.agent, *scenario.obstacles]
        # Os dois robôs azuis não controlados são desligados e colocados longe;
        # turn_on=false sozinho não remove seus corpos da física do FIRASim.
        if not self.config.agent_yellow:
            placements.extend(
                RobotPlacement(robot_id, False, -2.0 - robot_id, -2.0, 0.0, False)
                for robot_id in range(3)
                if robot_id != self.config.agent_id
            )
        return placements

    def _validate_scenario_geometry(
        self, scenario: ResetScenario, frame: WorldFrame
    ) -> None:
        length_half = frame.field.length / 2.0
        width_half = frame.field.width / 2.0
        margin = self.config.sampling_margin_m
        points = [
            (scenario.agent.x, scenario.agent.y),
            *[(item.x, item.y) for item in scenario.obstacles],
        ]
        for x, y in points:
            if abs(x) > length_half - margin or abs(y) > width_half - margin:
                raise ValueError(f"robô do cenário fora da margem segura: {(x, y)}")
        if abs(scenario.target.x) > length_half or abs(scenario.target.y) > width_half:
            raise ValueError("alvo do cenário fora do campo")
        for index, first in enumerate(points):
            for second in points[index + 1 :]:
                if math.dist(first, second) < self.config.sampling_min_robot_distance_m:
                    raise ValueError("cenário contém robôs inicialmente sobrepostos")
        expected_robots = (scenario.agent, *scenario.obstacles)
        synthetic = [
            RobotState(
                item.robot_id,
                item.yellow,
                item.x,
                item.y,
                item.orientation_rad,
                0.0,
                0.0,
                0.0,
            )
            for item in expected_robots
        ]
        for index, first in enumerate(synthetic):
            for second in synthetic[index + 1 :]:
                if self._oriented_squares_collide(first, second):
                    raise ValueError("cenário contém chassis inicialmente em colisão")
        if math.dist(points[0], (scenario.target.x, scenario.target.y)) < self.config.sampling_min_target_distance_m:
            raise ValueError("agente começa perto demais do alvo")

    @staticmethod
    def _angle_error(observed: float, expected: float) -> float:
        return abs(wrap_angle(observed - expected))

    def _reset_errors(
        self, frame: WorldFrame, scenario: ResetScenario
    ) -> dict[str, float]:
        errors: dict[str, float] = {}
        expected = (scenario.agent, *scenario.obstacles)
        for placement in expected:
            robot = frame.robot(placement.robot_id, placement.yellow)
            prefix = ("yellow" if placement.yellow else "blue") + str(placement.robot_id)
            errors[f"{prefix}_position"] = math.hypot(
                robot.x - placement.x, robot.y - placement.y
            )
            errors[f"{prefix}_orientation"] = self._angle_error(
                robot.orientation, placement.orientation_rad
            )
            errors[f"{prefix}_speed"] = robot.speed
            errors[f"{prefix}_angular_speed"] = abs(robot.angular_velocity)
        errors["ball_position"] = math.hypot(
            frame.ball.x - scenario.target.x, frame.ball.y - scenario.target.y
        )
        errors["ball_speed"] = math.hypot(frame.ball.vx, frame.ball.vy)
        return errors

    def _errors_acceptable(self, errors: dict[str, float]) -> bool:
        for name, value in errors.items():
            if name.endswith("_position") and value > self.config.reset_position_tolerance_m:
                return False
            if name.endswith("_orientation") and value > self.config.reset_orientation_tolerance_rad:
                return False
            if name.endswith("_angular_speed") and value > self.config.reset_angular_speed_tolerance_rps:
                return False
            elif name.endswith("_speed") and value > self.config.reset_speed_tolerance_mps:
                return False
        return True

    def _apply_and_validate_reset(
        self, scenario: ResetScenario
    ) -> tuple[WorldFrame, dict[str, Any]]:
        self.client.stop_all()
        placements = self._placements(scenario)
        deadline = time.monotonic() + self.config.reset_timeout_s
        next_replacement = 0.0
        consecutive = 0
        frames_checked = 0
        last_errors: dict[str, float] = {}
        reference = self.client.last_step

        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_replacement:
                self.client.stop_all()
                self.client.replace(placements, scenario.target)
                next_replacement = now + self.config.reset_resend_interval_s
            remaining = max(0.01, deadline - time.monotonic())
            try:
                frame = self.client.receive_frame(
                    after_step=reference,
                    timeout=min(self.config.frame_timeout_s, remaining),
                )
            except FIRASimTimeout:
                continue
            reference = frame.step
            frames_checked += 1
            try:
                last_errors = self._reset_errors(frame, scenario)
            except FIRASimProtocolError:
                consecutive = 0
                continue
            if self._errors_acceptable(last_errors):
                consecutive += 1
                if consecutive >= self.config.reset_required_frames:
                    return frame, {
                        "validated": True,
                        "frames_checked": frames_checked,
                        "consecutive_valid_frames": consecutive,
                        "errors": last_errors,
                    }
            else:
                consecutive = 0
        self.client.stop_all()
        raise ResetValidationError(
            "reset físico não estabilizou dentro do timeout; "
            f"últimos erros={last_errors}"
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("ambiente fechado")
        initial = self.client.receive_frame(timeout=self.config.frame_timeout_s)
        if not math.isclose(initial.field.length, self.NOMINAL_FIELD_LENGTH, abs_tol=0.05):
            raise FIRASimProtocolError(f"comprimento de campo inesperado: {initial.field.length}")
        if not math.isclose(initial.field.width, self.NOMINAL_FIELD_WIDTH, abs_tol=0.05):
            raise FIRASimProtocolError(f"largura de campo inesperada: {initial.field.width}")

        explicit = options.get("scenario") if options else None
        scenario = (
            ResetScenario.from_mapping(explicit, self.config)
            if explicit is not None
            else self._sample_scenario(initial)
        )
        self._validate_scenario_geometry(scenario, initial)
        frame, validation = self._apply_and_validate_reset(scenario)
        self._frame = frame
        self._steps = 0
        self.last_termination_reason = None
        observation = self._observation(frame)
        info = {
            "seed": seed,
            "scenario_id": options.get("scenario_id") if options else None,
            "scenario_category": options.get("scenario_category") if options else None,
            "frame_step": frame.step,
            "reset_validation": validation,
            "scenario": {
                "agent": asdict(scenario.agent),
                "target": asdict(scenario.target),
                "obstacles": [asdict(item) for item in scenario.obstacles],
            },
            "methodology": {
                "observation_dimension": 16,
                "action_low": -math.pi,
                "action_high": math.pi,
                "success_event": "oriented_square_circle_contact",
                "legacy_center_distance_m": self.config.legacy_center_success_distance_m,
                "termination_priority": list(self.TERMINATION_PRIORITY),
                "collision_model": self.config.collision_model,
                "collision_contact_tolerance_m": (
                    self.config.collision_contact_tolerance_m
                    if self.uses_physical_collision_model
                    else 0.0
                ),
            },
        }
        return observation, info

    def _target_contact(self, frame: WorldFrame) -> bool:
        robot = self._active_robot(frame)
        return oriented_square_circle_contact(
            square_center=(robot.x, robot.y),
            square_orientation=robot.orientation,
            square_half_extent=self.config.robot_radius_m,
            circle_center=(frame.ball.x, frame.ball.y),
            circle_radius=self.config.ball_radius_m,
            tolerance=self.config.target_contact_tolerance_m,
        )

    def _center_distance_lt_legacy_threshold(self, frame: WorldFrame) -> bool:
        robot = self._active_robot(frame)
        return (
            math.hypot(frame.ball.x - robot.x, frame.ball.y - robot.y)
            < self.config.legacy_center_success_distance_m
        )

    @property
    def uses_physical_collision_model(self) -> bool:
        return self.config.collision_model == COLLISION_MODEL_V2_PHYSICAL

    def _termination_reason(self, frame: WorldFrame) -> str | None:
        robot = self._active_robot(frame)
        self.last_boundary_contact = None
        physical = self.uses_physical_collision_model
        # Segurança tem prioridade sobre sucesso se eventos ocorrerem no mesmo
        # quadro. Isso impede premiar uma política que alcance a bola colidindo.
        for obstacle in self._obstacle_robots(frame):
            if (
                self._chassis_contact_v2(robot, obstacle)
                if physical
                else self._oriented_squares_collide(robot, obstacle)
            ):
                return "collision"
        if (
            abs(robot.x) > frame.field.length / 2.0
            or abs(robot.y) > frame.field.width / 2.0
        ):
            return "out_of_bounds"
        if physical:
            boundary = self._boundary_contact_v2(robot, frame)
            if boundary is not None:
                self.last_boundary_contact = boundary
                return "wall_collision"
        elif self._touches_wall(robot, frame):
            return "wall_collision"
        if self._target_contact(frame):
            return "target_contact"
        return None

    def _chassis_polygon(self, robot: RobotState) -> collision_geometry.Polygon:
        # No FIRASim, rodas só colidem com bola e chão (sslworld.cpp:326-348);
        # contra paredes e outros robôs, o corpo de colisão é o chassi.
        body = collision_geometry.RobotBodyGeometry(
            chassis_half_extent_m=self.config.robot_radius_m, include_wheels=False
        )
        return collision_geometry.robot_footprint(
            robot.x, robot.y, robot.orientation, body
        )[0]

    def _chassis_contact_v2(self, first: RobotState, second: RobotState) -> bool:
        """v2: contato entre chassis se a folga SAT for <= tolerância."""

        separation = collision_geometry.convex_separation(
            self._chassis_polygon(first), self._chassis_polygon(second)
        )
        return separation <= self.config.collision_contact_tolerance_m

    def _boundary_contact_v2(self, robot: RobotState, frame: WorldFrame) -> str | None:
        """v2: contato do chassi com paredes retas ou com as faces dos cantos.

        Fronteira ``n·p <= c``; folga ``c - max_v n·v`` do chassi. Contato se a
        folga for <= tolerância. A boca do gol continua sendo tratada como a
        fronteira retangular histórica (limite da tarefa, não parede física).
        """

        geometry = collision_geometry.FieldWallGeometry(
            length_m=frame.field.length,
            width_m=frame.field.width,
            wall_thickness_m=self.config.field_wall_thickness_m,
            goal_depth_m=frame.field.goal_depth or 0.10,
            goal_width_m=frame.field.goal_width or 0.40,
            include_corners=True,
        )
        gaps = collision_geometry.field_boundary_gaps(
            (self._chassis_polygon(robot),), geometry
        )
        name = min(gaps, key=gaps.get)
        if gaps[name] <= self.config.collision_contact_tolerance_m:
            return name
        return None

    def _touches_wall(self, robot: RobotState, frame: WorldFrame) -> bool:
        half = self.config.robot_radius_m
        cosine = abs(math.cos(robot.orientation))
        sine = abs(math.sin(robot.orientation))
        projected_half_extent = half * (cosine + sine)
        return (
            abs(robot.x) + projected_half_extent >= frame.field.length / 2.0
            or abs(robot.y) + projected_half_extent >= frame.field.width / 2.0
        )

    def _oriented_squares_collide(self, first: RobotState, second: RobotState) -> bool:
        """Teste SAT para os chassis quadrados do FIRASim (lado 2*raio)."""

        half = self.config.robot_radius_m
        delta = (second.x - first.x, second.y - first.y)

        def axes(heading: float) -> tuple[tuple[float, float], tuple[float, float]]:
            cosine, sine = math.cos(heading), math.sin(heading)
            return (cosine, sine), (-sine, cosine)

        first_axes = axes(first.orientation)
        second_axes = axes(second.orientation)
        # Distância máxima entre centros para dois quadrados ainda se tocarem.
        if math.hypot(*delta) > 2.0 * math.sqrt(2.0) * half:
            return False
        for axis in (*first_axes, *second_axes):
            center_projection = abs(delta[0] * axis[0] + delta[1] * axis[1])
            first_radius = half * sum(
                abs(candidate[0] * axis[0] + candidate[1] * axis[1])
                for candidate in first_axes
            )
            second_radius = half * sum(
                abs(candidate[0] * axis[0] + candidate[1] * axis[1])
                for candidate in second_axes
            )
            if center_projection > first_radius + second_radius:
                return False
        return True

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        frame_before = self.current_frame
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (1,) or not np.all(np.isfinite(action_array)):
            raise ValueError("ação deve ser um vetor finito com shape (1,)")
        if not self.action_space.contains(action_array):
            raise ValueError("ação angular fora do intervalo [-pi, pi]")
        desired_heading = float(action_array[0])
        robot_before = self._active_robot(frame_before)
        uvf_before = self._uvf(frame_before)
        speed_scale = max(
            self.config.controller.obstacle_min_speed_scale,
            1.0
            - uvf_before.gaussian_weight
            * (1.0 - self.config.controller.obstacle_min_speed_scale),
        )
        command: WheelCommand = self.controller.command(
            robot_before.orientation, desired_heading, speed_scale=speed_scale
        )
        frame_after = self.client.hold_wheels_until_frame(
            self.config.agent_id,
            command.left,
            command.right,
            yellow=self.config.agent_yellow,
            duration=self.config.control_interval_s,
            after_step=frame_before.step,
            timeout=self.config.frame_timeout_s,
        )
        if frame_after.step == frame_before.step:
            raise FIRASimProtocolError("step reutilizou quadro anterior")
        self._frame = frame_after
        self._steps += 1

        robot_after = self._active_robot(frame_after)
        previous_distance = math.hypot(
            frame_before.ball.x - robot_before.x,
            frame_before.ball.y - robot_before.y,
        )
        current_distance = math.hypot(
            frame_after.ball.x - robot_after.x,
            frame_after.ball.y - robot_after.y,
        )
        termination_reason = self._termination_reason(frame_after)
        terminated = termination_reason is not None
        truncated = not terminated and self._steps >= self.config.max_steps
        if truncated:
            termination_reason = "time_limit"
        self.last_termination_reason = termination_reason

        uvf_result = self._uvf(frame_after)
        base = base_reward(
            previous_distance,
            current_distance,
            termination_reason if terminated else None,
            self.config.reward,
        )
        shaped = (
            uvf_reward(
                uvf_result.direction,
                (robot_after.vx, robot_after.vy),
                self.config.reward,
            )
            if self.config.use_uvf_reward
            else 0.0
        )
        reward = RewardBreakdown(base, shaped)
        if terminated or truncated:
            self.client.send_wheels(
                self.config.agent_id, 0.0, 0.0, self.config.agent_yellow
            )

        info = {
            "frame_step": frame_after.step,
            "episode_step": self._steps,
            "termination_reason": termination_reason,
            "distance_to_target": current_distance,
            "success": termination_reason == "target_contact",
            "target_contact": self._target_contact(frame_after),
            "center_distance_lt_5cm": self._center_distance_lt_legacy_threshold(
                frame_after
            ),
            "collision": termination_reason == "collision",
            "wall_collision": termination_reason == "wall_collision",
            "collision_model": self.config.collision_model,
            "boundary_contact": (
                self.last_boundary_contact if termination_reason == "wall_collision" else None
            ),
            "base_reward": reward.base,
            "uvf_reward": reward.uvf,
            "uvf_enabled": self.config.use_uvf_reward,
            "uvf_direction": uvf_result.direction,
            "uvf_gaussian_weight": uvf_result.gaussian_weight,
            "uvf_closest_obstacle_index": uvf_result.closest_obstacle_index,
            "uvf_closest_obstacle_distance": uvf_result.closest_obstacle_distance,
            "uvf_virtual_obstacle": uvf_result.virtual_obstacle,
            "uvf_obstacle_shift": uvf_result.obstacle_shift,
            "uvf_avoidance_direction": uvf_result.avoidance_direction,
            "action_angle": desired_heading,
            "wheel_left": command.left,
            "wheel_right": command.right,
            "heading_error": command.heading_error,
            # Telemetria observacional: estes campos apenas expõem valores já
            # calculados pelo controlador para o comando enviado neste passo.
            "controller_forward_component": command.forward_component,
            "controller_turn_component": command.turn_component,
            "wheel_left_saturated": math.isclose(
                abs(command.left), self.config.controller.max_wheel_speed,
                rel_tol=0.0, abs_tol=1e-9,
            ),
            "wheel_right_saturated": math.isclose(
                abs(command.right), self.config.controller.max_wheel_speed,
                rel_tol=0.0, abs_tol=1e-9,
            ),
            "controller_speed_scale": speed_scale,
            "robot": {
                "x": robot_after.x,
                "y": robot_after.y,
                "orientation": robot_after.orientation,
                "vx": robot_after.vx,
                "vy": robot_after.vy,
            },
            "target": {"x": frame_after.ball.x, "y": frame_after.ball.y},
        }
        return self._observation(frame_after), reward.total, terminated, truncated, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.client.stop_all()
        finally:
            self.client.close()

