from dataclasses import replace
import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from conftest import FakeClient, robot, world
from vsss_ai.config import EnvironmentConfig
from vsss_ai.env import VSSSNavigationEnv, oriented_square_circle_contact
from vsss_ai.firasim_client import BallState


def test_observation_has_exact_order_and_dimension():
    frame = world(
        agent=robot(0, False, -0.4, -0.2, orientation=np.pi / 2, vx=0.1, vy=-0.2),
        ball=BallState(0.2, 0.3),
    )
    env = VSSSNavigationEnv(client=FakeClient(frame))
    observation = env._observation(frame)
    assert observation.shape == (16,)
    assert observation.dtype == np.float32
    assert observation[:8] == pytest.approx(
        [-0.4, -0.2, 1.0, 0.0, 0.1, -0.2, 0.6, 0.5]
    )
    assert np.linalg.norm(observation[8:10]) == pytest.approx(1.0)
    env.close()


def test_collision_and_field_limits_are_detected():
    env = VSSSNavigationEnv(client=FakeClient())
    collision = world(
        agent=robot(0, False, 0.0, 0.0),
        obstacles=(
            robot(0, True, 0.07, 0.0),
            robot(1, True, 0.5, 0.5),
            robot(2, True, -0.5, -0.5),
        ),
    )
    assert env._termination_reason(collision) == "collision"
    outside = world(agent=robot(0, False, 0.76, 0.0))
    assert env._termination_reason(outside) == "out_of_bounds"
    env.close()


def test_oriented_square_collision_detects_corner_contact_beyond_circle_threshold():
    env = VSSSNavigationEnv(client=FakeClient())
    first = robot(0, False, 0.0, 0.0, orientation=0.0)
    rotated = robot(0, True, 0.085, 0.0, orientation=math.pi / 4.0)
    assert math.dist((first.x, first.y), (rotated.x, rotated.y)) > 0.075
    assert env._oriented_squares_collide(first, rotated)
    env.close()


def test_wall_contact_is_distinguished_from_out_of_bounds():
    env = VSSSNavigationEnv(client=FakeClient())
    frame = world(agent=robot(0, False, 0.72, 0.0, orientation=0.0))
    assert env._termination_reason(frame) == "wall_collision"
    env.close()


def test_legacy_center_distance_metric_is_preserved_but_not_termination_rule():
    env = VSSSNavigationEnv(client=FakeClient())
    legacy_true = world(agent=robot(0, False, 0.0, 0.0), ball=BallState(0.049, 0.0))
    edge = world(agent=robot(0, False, 0.0, 0.0), ball=BallState(0.05, 0.0))
    assert env._center_distance_lt_legacy_threshold(legacy_true)
    assert not env._center_distance_lt_legacy_threshold(edge)
    assert env._termination_reason(legacy_true) == "target_contact"
    assert env._termination_reason(edge) == "target_contact"
    env.close()


def test_square_circle_contact_front_and_lateral_faces():
    half = 0.0375
    radius = 0.0215
    nominal = half + radius
    assert oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (nominal, 0.0), radius
    )
    assert oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (0.0, nominal), radius
    )


def test_square_circle_contact_at_corner_of_oriented_chassis():
    half = 0.0375
    radius = 0.0215
    coordinate = half + radius / math.sqrt(2.0)
    assert oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (coordinate, coordinate), radius
    )
    projected_half = half * math.sqrt(2.0)
    assert oriented_square_circle_contact(
        (0.0, 0.0), math.pi / 4.0, half,
        (projected_half + radius, 0.0), radius,
    )


def test_square_circle_separation_and_numerical_tolerance():
    half = 0.0375
    radius = 0.0215
    nominal = half + radius
    assert not oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (nominal + 0.00005, 0.0), radius
    )
    assert oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (nominal + 0.00005, 0.0), radius, 0.0001
    )
    assert not oriented_square_circle_contact(
        (0.0, 0.0), 0.0, half, (nominal + 0.0002, 0.0), radius, 0.0001
    )


def test_safety_events_have_priority_over_simultaneous_target_contact():
    env = VSSSNavigationEnv(client=FakeClient())
    contact_and_obstacle = world(
        agent=robot(0, False, 0.0, 0.0),
        ball=BallState(0.059, 0.0),
        obstacles=(
            robot(0, True, 0.07, 0.0),
            robot(1, True, 0.5, 0.5),
            robot(2, True, -0.5, -0.5),
        ),
    )
    assert env._target_contact(contact_and_obstacle)
    assert env._termination_reason(contact_and_obstacle) == "collision"

    contact_and_wall = world(
        agent=robot(0, False, 0.72, 0.0),
        ball=BallState(0.661, 0.0),
    )
    assert env._target_contact(contact_and_wall)
    assert env._termination_reason(contact_and_wall) == "wall_collision"
    env.close()


def test_step_terminates_immediately_on_target_contact_and_stops_wheels():
    frame = world(
        agent=robot(0, False, 0.0, 0.0),
        ball=BallState(0.059, 0.0),
    )
    client = FakeClient(frame)
    env = VSSSNavigationEnv(client=client)
    env._frame = frame
    _, reward, terminated, truncated, info = env.step(
        np.array([0.0], dtype=np.float32)
    )
    assert terminated
    assert not truncated
    assert info["termination_reason"] == "target_contact"
    assert info["success"]
    assert info["target_contact"]
    assert not info["collision"]
    assert not info["center_distance_lt_5cm"]
    assert info["episode_step"] == 1
    assert reward > 9.0
    assert client.last_command == (0, False, 0.0, 0.0)
    env.close()


def test_gymnasium_reset_is_seeded_and_step_distinguishes_truncation():
    config = replace(EnvironmentConfig(), max_steps=1)
    env = VSSSNavigationEnv(config=config, client=FakeClient())
    observation, info = env.reset(seed=123)
    assert env.observation_space.contains(observation)
    assert info["reset_validation"]["validated"]
    next_observation, reward, terminated, truncated, step_info = env.step(
        np.array([0.0], dtype=np.float32)
    )
    assert env.observation_space.contains(next_observation)
    assert isinstance(reward, float)
    assert not terminated
    assert truncated
    assert step_info["termination_reason"] == "time_limit"
    env.close()


def test_same_seed_samples_same_reset_scenario():
    first = VSSSNavigationEnv(client=FakeClient())
    second = VSSSNavigationEnv(client=FakeClient())
    _, info_a = first.reset(seed=77)
    _, info_b = second.reset(seed=77)
    assert info_a["scenario"] == info_b["scenario"]
    first.close()
    second.close()


def test_explicit_scenario_is_reapplied_independently_of_sampling():
    scenario = {
        "agent": {"x": -0.5, "y": 0.0, "orientation_rad": 0.2},
        "target": {"x": 0.5, "y": 0.0},
        "obstacles": [
            {"x": -0.1, "y": 0.4, "orientation_rad": 0.0},
            {"x": 0.2, "y": -0.4, "orientation_rad": 0.1},
            {"x": 0.45, "y": 0.4, "orientation_rad": -0.1},
        ],
    }
    env = VSSSNavigationEnv(client=FakeClient())
    observation, info = env.reset(
        seed=999,
        options={"scenario": scenario, "scenario_id": "explicit-001"},
    )
    assert observation[0:2] == pytest.approx([-0.5, 0.0])
    assert info["scenario_id"] == "explicit-001"
    env.close()


def test_gymnasium_contract_checker_accepts_declared_nondeterminism():
    check_env(VSSSNavigationEnv(client=FakeClient()), skip_render_check=True)
