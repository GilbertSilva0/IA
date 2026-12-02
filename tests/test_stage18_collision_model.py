"""Etapa 18: regressão do modelo de colisão física v2 e compatibilidade v1.

Os estados "em repouso" usam folgas medidas no FIRASim gráfico
(logs/stage18_environment_validation/probe_before_v1_legacy): contato físico
bloqueado com folga de 0,0002 a 0,043 mm, e passagens seguras sem contato com
folga mínima de 0,80 mm.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeClient, robot, world
from vsss_ai import collision_geometry as cg
from vsss_ai.config import (
    COLLISION_MODEL_V1_LEGACY,
    COLLISION_MODEL_V2_PHYSICAL,
    EnvironmentConfig,
)
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.firasim_client import BallState

ROOT = Path(__file__).resolve().parents[1]
H = 0.0375
FAR = (robot(0, True, -0.5, 0.45), robot(1, True, -0.5, -0.45), robot(2, True, 0.0, -0.45))


def make_env(model: str = COLLISION_MODEL_V2_PHYSICAL, **overrides) -> VSSSNavigationEnv:
    config = replace(EnvironmentConfig(), collision_model=model, **overrides)
    return VSSSNavigationEnv(config=config, client=FakeClient())


def both(frame):
    v1, v2 = make_env(COLLISION_MODEL_V1_LEGACY), make_env()
    result = (v1._termination_reason(frame), v2._termination_reason(frame), v2.last_boundary_contact)
    v1.close()
    v2.close()
    return result


def chassis_support(theta: float) -> float:
    return H * (abs(math.cos(theta)) + abs(math.sin(theta)))


# ---------------------------------------------------------------- paredes

@pytest.mark.parametrize("gap_mm", [0.0002, 0.01, 0.03, 0.043, 0.05])
@pytest.mark.parametrize("theta_deg", [0, 30, 60])
def test_resting_wall_contact_is_missed_by_v1_and_detected_by_v2(gap_mm, theta_deg):
    theta = math.radians(theta_deg)
    x = 0.75 - chassis_support(theta) - gap_mm / 1000.0
    frame = world(agent=robot(0, False, x, 0.38, theta), ball=BallState(-0.3, 0.0), obstacles=FAR)
    v1, v2, boundary = both(frame)
    assert v1 is None  # defeito histórico reproduzido
    assert v2 == "wall_collision"
    assert boundary == "wall_east"


@pytest.mark.parametrize("wall", ["east", "west", "north", "south"])
def test_all_four_walls_detected_in_v2(wall):
    gap = 0.00004
    positions = {
        "east": (0.75 - H - gap, 0.38, 0.0),
        "west": (-0.75 + H + gap, -0.38, math.pi),
        "north": (0.30, 0.65 - H - gap, math.pi / 2),
        "south": (-0.30, -0.65 + H + gap, -math.pi / 2),
    }
    x, y, theta = positions[wall]
    frame = world(agent=robot(0, False, x, y, theta), ball=BallState(0.0, 0.0), obstacles=FAR)
    _, v2, boundary = both(frame)
    assert v2 == "wall_collision"
    assert boundary == f"wall_{wall}"


@pytest.mark.parametrize("gap_mm", [0.5, 0.8, 1.0, 2.0, 10.0])
def test_safe_wall_proximity_is_not_a_collision(gap_mm):
    for theta in (0.0, math.radians(30), math.radians(80), math.pi / 2):
        x = 0.75 - chassis_support(theta) - gap_mm / 1000.0
        frame = world(agent=robot(0, False, x, 0.38, theta), ball=BallState(-0.3, 0.0), obstacles=FAR)
        v1, v2, _ = both(frame)
        assert v1 is None
        assert v2 is None


def test_wall_penetration_is_detected_by_both_models():
    x = 0.75 - H + 0.0003
    frame = world(agent=robot(0, False, x, 0.38, 0.0), ball=BallState(-0.3, 0.0), obstacles=FAR)
    v1, v2, _ = both(frame)
    assert v1 == v2 == "wall_collision"


def test_wheels_do_not_count_against_walls():
    # Rodas não colidem com paredes no FIRASim (sslworld.cpp:326); a raspagem
    # a 80° mostrou rodas 2-3,5 mm "dentro" da parede sem bloqueio.
    theta = math.pi / 2  # rodas apontam para leste/oeste
    x = 0.75 - H - 0.003  # roda estaria 2 mm além da face; chassi a 3 mm
    frame = world(agent=robot(0, False, x, 0.0 + 0.38, theta), ball=BallState(-0.3, 0.0), obstacles=FAR)
    _, v2, _ = both(frame)
    assert v2 is None


# ----------------------------------------------------------------- cantos

def test_corner_constant_matches_firasim_formula():
    assert cg.FieldWallGeometry().corner_line_constant_m == pytest.approx(1.3180366, abs=1e-6)


def corner_center(gap: float) -> tuple[float, float]:
    """Centro (quadrante NE) do chassi a 45° encostado no meio da face do canto."""

    c = cg.FieldWallGeometry().corner_line_constant_m
    x_mid = (0.75 + (c - 0.65)) / 2.0
    y_mid = c - x_mid
    offset = (H + gap) / math.sqrt(2.0)
    return x_mid - offset, y_mid - offset


@pytest.mark.parametrize("corner,sx,sy", [("ne", 1, 1), ("nw", -1, 1), ("se", 1, -1), ("sw", -1, -1)])
@pytest.mark.parametrize("gap_mm", [0.0002, 0.04])
def test_resting_corner_contact_is_missed_by_v1_and_detected_by_v2(corner, sx, sy, gap_mm):
    # chassi a 45° (face paralela ao canto): suporte normal = H
    x, y = corner_center(gap_mm / 1000.0)
    theta = math.atan2(sy, sx)
    frame = world(agent=robot(0, False, sx * x, sy * y, theta), ball=BallState(0.0, 0.0), obstacles=FAR)
    v1, v2, boundary = both(frame)
    assert v1 is None
    assert v2 == "wall_collision"
    assert boundary == f"corner_{corner}"


def test_measured_historical_corner_stuck_state_is_detected():
    # Etapa 17, checkpoint 20, obstructed-diagonal-up: preso por 590 passos.
    frame = world(agent=robot(0, False, -0.6866, -0.5784, -2.356), ball=BallState(0.5, 0.35), obstacles=FAR)
    v1, v2, boundary = both(frame)
    assert v1 is None
    assert v2 == "wall_collision" and boundary == "corner_sw"


def test_safe_corner_proximity_is_not_a_collision():
    x, y = corner_center(0.002)
    frame = world(agent=robot(0, False, x, y, math.pi / 4), ball=BallState(0.0, 0.0), obstacles=FAR)
    assert both(frame) == (None, None, None)


def test_goal_mouth_keeps_historical_virtual_boundary():
    frame = world(agent=robot(0, False, 0.72, 0.0, 0.0), ball=BallState(0.0, 0.3), obstacles=FAR)
    v1, v2, _ = both(frame)
    assert v1 == v2 == "wall_collision"


# ------------------------------------------------------------- obstáculos

def place_obstacle(phi: float, gap: float, dy: float = 0.0):
    distance = H + chassis_support(phi) + gap
    return robot(0, True, distance, dy, phi)


@pytest.mark.parametrize("phi_deg", [0, 15, 30, 45, 60, 90, 135])
@pytest.mark.parametrize("gap_mm", [0.0002, 0.017, 0.038])
def test_resting_obstacle_contact_is_missed_by_v1_and_detected_by_v2(phi_deg, gap_mm):
    obstacle = place_obstacle(math.radians(phi_deg), gap_mm / 1000.0)
    frame = world(
        agent=robot(0, False, 0.0, 0.0, 0.0),
        ball=BallState(0.4, 0.4),
        obstacles=(obstacle, robot(1, True, -0.5, -0.45), robot(2, True, 0.0, -0.45)),
    )
    v1, v2, _ = both(frame)
    assert v1 is None
    assert v2 == "collision"


@pytest.mark.parametrize("gap_mm", [0.5, 0.8, 1.0, 2.0, 5.0])
def test_safe_lateral_obstacle_pass_is_not_a_collision(gap_mm):
    obstacle = robot(0, True, 0.0, 2 * H + gap_mm / 1000.0, 0.0)
    frame = world(
        agent=robot(0, False, 0.0, 0.0, 0.0),
        ball=BallState(0.4, 0.4),
        obstacles=(obstacle, robot(1, True, -0.5, -0.45), robot(2, True, 0.4, -0.45)),
    )
    v1, v2, _ = both(frame)
    assert v1 is None and v2 is None


def test_wheel_overlap_between_robots_is_not_a_collision():
    # dy=0,083: chassis a 8 mm, rodas sobrepostas 2 mm; no FIRASim o agente
    # atravessou sem bloqueio (rodas não colidem com chassis).
    obstacle = robot(0, True, 0.0, 0.083, 0.0)
    frame = world(
        agent=robot(0, False, 0.0, 0.0, 0.0),
        ball=BallState(0.4, 0.4),
        obstacles=(obstacle, robot(1, True, -0.5, -0.45), robot(2, True, 0.4, -0.45)),
    )
    assert both(frame)[1] is None


def test_obstacle_overlap_is_detected_by_both_models():
    obstacle = place_obstacle(0.0, -0.0003)
    frame = world(
        agent=robot(0, False, 0.0, 0.0, 0.0),
        ball=BallState(0.4, 0.4),
        obstacles=(obstacle, robot(1, True, -0.5, -0.45), robot(2, True, 0.4, -0.45)),
    )
    v1, v2, _ = both(frame)
    assert v1 == v2 == "collision"


# ------------------------------------------------------------------- bola

def test_ball_contact_criterion_is_identical_in_v1_and_v2():
    rng = np.random.default_rng(18)
    v1, v2 = make_env(COLLISION_MODEL_V1_LEGACY), make_env()
    for _ in range(3000):
        theta = rng.uniform(-math.pi, math.pi)
        r = rng.uniform(0.05, 0.08)
        a = rng.uniform(-math.pi, math.pi)
        frame = world(
            agent=robot(0, False, 0.0, 0.0, theta),
            ball=BallState(r * math.cos(a), r * math.sin(a)),
            obstacles=FAR,
        )
        assert v1._target_contact(frame) == v2._target_contact(frame)
        assert v1._termination_reason(frame) == v2._termination_reason(frame)
    v1.close()
    v2.close()


def test_frontal_ball_contact_and_near_pass_in_v2():
    contact = world(agent=robot(0, False, 0.0, 0.0), ball=BallState(0.059, 0.0), obstacles=FAR)
    near = world(agent=robot(0, False, 0.0, 0.0), ball=BallState(0.0, 0.0709), obstacles=FAR)
    assert both(contact)[1] == "target_contact"
    assert both(near)[1] is None


def test_safety_priority_is_preserved_in_v2():
    env = make_env()
    obstacle_and_ball = world(
        agent=robot(0, False, 0.0, 0.0),
        ball=BallState(0.059, 0.0),
        obstacles=(place_obstacle(0.0, 0.00001), robot(1, True, 0.5, 0.5), robot(2, True, -0.5, -0.5)),
    )
    assert env._target_contact(obstacle_and_ball)
    assert env._termination_reason(obstacle_and_ball) == "collision"
    wall_and_ball = world(agent=robot(0, False, 0.75 - H - 0.00004, 0.38), ball=BallState(0.75 - H - 0.00004 - 0.059, 0.38), obstacles=FAR)
    assert env._target_contact(wall_and_ball)
    assert env._termination_reason(wall_and_ball) == "wall_collision"
    env.close()


# --------------------------------------------------- terminação/truncamento

def test_v2_step_terminates_on_resting_wall_contact_and_reports_boundary():
    frame = world(agent=robot(0, False, 0.75 - H - 0.00004, 0.38, 0.0), ball=BallState(-0.3, 0.0), obstacles=FAR)
    client = FakeClient(frame)
    env = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL, use_uvf_reward=False),
        client=client,
    )
    env._frame = frame
    _, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
    assert terminated and not truncated
    assert info["termination_reason"] == "wall_collision"
    assert info["boundary_contact"] == "wall_east"
    assert info["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    assert reward == pytest.approx(-10.01, abs=1e-6)
    assert client.last_command == (0, False, 0.0, 0.0)
    env.close()


def test_v2_free_motion_still_truncates_at_time_limit():
    config = replace(
        EnvironmentConfig(), collision_model=COLLISION_MODEL_V2_PHYSICAL, max_steps=1, use_uvf_reward=False
    )
    env = VSSSNavigationEnv(config=config, client=FakeClient())
    _, info = env.reset(seed=123)
    assert info["methodology"]["collision_model"] == COLLISION_MODEL_V2_PHYSICAL
    _, _, terminated, truncated, step_info = env.step(np.array([0.0], dtype=np.float32))
    assert not terminated and truncated
    assert step_info["termination_reason"] == "time_limit"
    assert step_info["boundary_contact"] is None
    env.close()


# --------------------------------------------------- compatibilidade histórica

def test_default_remains_historical_model():
    assert EnvironmentConfig().collision_model == COLLISION_MODEL_V1_LEGACY


def test_unknown_collision_model_is_rejected():
    with pytest.raises(ValueError):
        make_env("v3_unknown")
    with pytest.raises(ValueError):
        make_env(collision_contact_tolerance_m=-1e-4)


def _load_preserved_env():
    path = ROOT / "docs" / "stage18_artifacts" / "preservation" / "pre_stage18_source" / "env.py"
    name = "vsss_ai._stage18_preserved_env"
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "vsss_ai"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_v1_legacy_matches_preserved_pre_stage18_environment_exactly():
    preserved = _load_preserved_env()
    old = preserved.VSSSNavigationEnv(client=FakeClient())
    new = make_env(COLLISION_MODEL_V1_LEGACY)
    rng = np.random.default_rng(1818)
    disagreements = 0
    for _ in range(4000):
        ax, ay = rng.uniform(-0.76, 0.76), rng.uniform(-0.66, 0.66)
        obstacles = tuple(
            robot(i, True, ax + rng.uniform(-0.12, 0.12), ay + rng.uniform(-0.12, 0.12), rng.uniform(-math.pi, math.pi))
            for i in range(3)
        )
        frame = world(
            agent=robot(0, False, ax, ay, rng.uniform(-math.pi, math.pi)),
            ball=BallState(ax + rng.uniform(-0.08, 0.08), ay + rng.uniform(-0.08, 0.08)),
            obstacles=obstacles,
        )
        disagreements += old._termination_reason(frame) != new._termination_reason(frame)
    assert disagreements == 0
    old.close()
    new.close()
