from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from vsss_ai.firasim_client import (
    BallState,
    FieldState,
    RobotState,
    WorldFrame,
)


def robot(
    robot_id: int,
    yellow: bool,
    x: float,
    y: float,
    orientation: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    angular_velocity: float = 0.0,
) -> RobotState:
    return RobotState(
        robot_id, yellow, x, y, orientation, vx, vy, angular_velocity
    )


def world(
    *,
    step: int = 16,
    agent: RobotState | None = None,
    ball: BallState | None = None,
    obstacles: tuple[RobotState, ...] | None = None,
) -> WorldFrame:
    return WorldFrame(
        step=step,
        received_monotonic=float(step),
        ball=ball or BallState(0.5, 0.0),
        blue=(agent or robot(0, False, -0.5, 0.0),),
        yellow=obstacles
        or (
            robot(0, True, 0.0, 0.4),
            robot(1, True, 0.0, -0.4),
            robot(2, True, 0.3, 0.3),
        ),
        field=FieldState(1.3, 1.5, 0.4, 0.1),
        goals_blue=0,
        goals_yellow=0,
    )


class FakeClient:
    def __init__(self, initial: WorldFrame | None = None) -> None:
        self.frame = initial or world()
        self.last_step = None
        self.closed = False
        self.last_command = None

    def receive_frame(self, **_kwargs):
        self.frame = replace(
            self.frame,
            step=self.frame.step + 16,
            received_monotonic=self.frame.received_monotonic + 0.016,
        )
        self.last_step = self.frame.step
        return self.frame

    def stop_all(self, *_args, **_kwargs):
        return 1

    def replace(self, placements, ball):
        blue = []
        yellow = []
        for item in placements:
            if not item.turn_on:
                continue
            state = robot(
                item.robot_id,
                item.yellow,
                item.x,
                item.y,
                item.orientation_rad,
            )
            (yellow if item.yellow else blue).append(state)
        self.frame = replace(
            self.frame,
            ball=ball,
            blue=tuple(blue),
            yellow=tuple(yellow),
        )
        return 1

    def hold_wheels_until_frame(self, robot_id, left, right, **_kwargs):
        self.last_command = (robot_id, left, right)
        return self.receive_frame()

    def send_wheels(self, robot_id, left, right, yellow=False):
        self.last_command = (robot_id, yellow, left, right)
        return 1

    def close(self):
        self.closed = True



RESERVED_FINAL_SCENARIOS = Path(__file__).resolve().parents[1] / "configs" / "independent_final_scenarios_v1.json"


def require_reserved_final_file() -> None:
    """Etapa 21: o conjunto final reservado é excluído do pacote de treinamento.

    Testes históricos que conferem seu hash rodam no notebook (arquivo
    presente) e são pulados explicitamente quando a cópia não o contém.
    """

    if not RESERVED_FINAL_SCENARIOS.exists():
        pytest.skip("conjunto final reservado ausente nesta cópia (excluído do pacote de treinamento)")
