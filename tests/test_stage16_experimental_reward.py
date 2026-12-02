from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from vsss_ai.experimental_reward import (
    ExperimentalRewardConfig,
    ExperimentalRewardWrapper,
    experimental_navigation_reward,
)


CONFIG = ExperimentalRewardConfig()


def reward(
    *,
    previous_target: float = 1.0,
    current_target: float = 1.0,
    previous_obstacle: float = 0.30,
    current_obstacle: float = 0.30,
    reason: str | None = None,
):
    return experimental_navigation_reward(
        previous_target_distance_m=previous_target,
        current_target_distance_m=current_target,
        previous_obstacle_distance_m=previous_obstacle,
        current_obstacle_distance_m=current_obstacle,
        termination_reason=reason,
        config=CONFIG,
    )


def test_approaching_ball_is_positive_without_duplicate_progress() -> None:
    result = reward(previous_target=1.0, current_target=0.9)
    assert result.goal_progress == pytest.approx(0.1)
    assert result.obstacle_potential == pytest.approx(0.0)
    assert result.total == pytest.approx(0.09)


def test_moving_away_from_ball_is_penalized() -> None:
    result = reward(previous_target=0.9, current_target=1.0)
    assert result.goal_progress == pytest.approx(-0.1)
    assert result.total == pytest.approx(-0.11)


def test_entering_obstacle_danger_zone_is_penalized() -> None:
    result = reward(previous_obstacle=0.30, current_obstacle=0.10)
    assert result.obstacle_potential < 0.0
    assert result.total < -CONFIG.step_penalty


def test_leaving_obstacle_danger_zone_is_rewarded() -> None:
    result = reward(previous_obstacle=0.10, current_obstacle=0.30)
    assert result.obstacle_potential > 0.0
    assert result.total > 0.0


def test_lateral_motion_without_goal_or_obstacle_progress_only_costs_step() -> None:
    result = reward()
    assert result.total == pytest.approx(-CONFIG.step_penalty)


def test_safe_danger_safe_oscillation_cannot_create_discounted_positive_return() -> None:
    enter = reward(previous_obstacle=0.30, current_obstacle=0.10)
    leave = reward(previous_obstacle=0.10, current_obstacle=0.30)
    discounted = enter.total + CONFIG.gamma * leave.total
    assert enter.obstacle_potential + CONFIG.gamma * leave.obstacle_potential == pytest.approx(0.0)
    assert discounted < 0.0


def test_only_real_contact_receives_success_bonus() -> None:
    proximity_only = reward(previous_target=0.07, current_target=0.06)
    contact = reward(
        previous_target=0.07,
        current_target=0.06,
        reason="target_contact",
    )
    assert proximity_only.terminal == 0.0
    assert contact.terminal == CONFIG.success_reward
    assert contact.total - proximity_only.total == pytest.approx(CONFIG.success_reward)


def test_obstacle_collision_receives_terminal_penalty() -> None:
    result = reward(reason="collision")
    assert result.terminal == CONFIG.collision_penalty


@pytest.mark.parametrize("reason", ["wall_collision", "out_of_bounds"])
def test_wall_events_receive_terminal_penalty(reason: str) -> None:
    result = reward(reason=reason)
    assert result.terminal == CONFIG.wall_collision_penalty


def test_timeout_is_not_promoted_to_terminal_success_or_collision() -> None:
    result = reward(reason="time_limit")
    assert result.terminal == 0.0
    assert result.total == pytest.approx(-CONFIG.step_penalty)


def _observation(target_distance: float, obstacle_distance: float) -> np.ndarray:
    state = np.zeros(16, dtype=np.float32)
    state[3] = 1.0
    state[6] = target_distance
    state[8] = 1.0
    state[10] = obstacle_distance
    state[12] = 0.4
    state[14] = 0.5
    return state


class _OneStepEnv(gym.Env):
    def __init__(self) -> None:
        self.config = SimpleNamespace(control_interval_s=0.1)
        self.action_space = gym.spaces.Box(-np.pi, np.pi, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32)
        self.received_action: np.ndarray | None = None

    def reset(self, *, seed=None, options=None):
        return _observation(1.0, 0.30), {}

    def step(self, action):
        self.received_action = np.asarray(action).copy()
        info = {
            "base_reward": 0.09,
            "uvf_reward": 0.0,
            "termination_reason": None,
        }
        return _observation(0.9, 0.30), 0.09, False, False, info


def test_wrapper_preserves_action_and_replaces_not_adds_original_reward() -> None:
    base = _OneStepEnv()
    wrapped = ExperimentalRewardWrapper(base, CONFIG)
    wrapped.reset()
    action = np.array([0.25], dtype=np.float32)
    _, value, terminated, truncated, info = wrapped.step(action)
    assert np.array_equal(base.received_action, action)
    assert value == pytest.approx(0.09)
    assert value == pytest.approx(info["base_reward"] + info["uvf_reward"])
    assert info["original_total_reward"] == pytest.approx(0.09)
    assert info["reward_profile"] == CONFIG.profile_id
    assert not terminated and not truncated


def test_experimental_profile_loads_without_changing_legacy_template() -> None:
    from pathlib import Path

    from vsss_ai.experiment_config import load_experiment_profile

    root = Path(__file__).resolve().parents[1]
    experimental = load_experiment_profile(
        root / "configs" / "stage16_experimental_navigation_v1.json"
    )
    legacy = load_experiment_profile(root / "configs" / "stage8a_experiment_template_v1.json")
    assert experimental.execution.variant == "experimental"
    assert experimental.execution.episodes == 10
    assert experimental.experimental_reward == CONFIG
    assert legacy.execution.variant == "base"
    assert legacy.experimental_reward is None

