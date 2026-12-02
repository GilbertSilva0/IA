from dataclasses import asdict
import math

import pytest

from vsss_ai.config import RewardConfig, reward_config_from_checkpoint
from vsss_ai.rewards import base_reward, uvf_reward


def test_base_reward_is_separate_and_rewards_progress():
    config = RewardConfig(progress_scale=2.0, base_step_penalty=0.1)
    assert base_reward(1.0, 0.8, None, config) == pytest.approx(0.3)


def test_base_terminal_rewards_are_configurable():
    config = RewardConfig(success_reward=7.0, collision_penalty=-9.0)
    success = base_reward(0.1, 0.059, "target_contact", config)
    collision = base_reward(0.1, 0.1, "collision", config)
    assert success > 7.0
    assert collision == pytest.approx(-9.01)


def test_uvf_reward_is_normalized_dot_product_minus_step_penalty():
    config = RewardConfig(
        vmax_mps=0.5, uvf_beta=2.0, uvf_relative_step_penalty=0.1
    )
    assert uvf_reward((1.0, 0.0), (0.25, 0.0), config) == pytest.approx(0.8)
    assert uvf_reward((1.0, 0.0), (-0.25, 0.0), config) == pytest.approx(-1.2)


def test_uvf_aligned_perpendicular_opposite_and_stopped():
    config = RewardConfig()
    assert uvf_reward((1.0, 0.0), (0.5, 0.0), config) == pytest.approx(0.0099)
    assert uvf_reward((1.0, 0.0), (0.0, 0.5), config) == pytest.approx(-0.0001)
    assert uvf_reward((1.0, 0.0), (-0.5, 0.0), config) == pytest.approx(-0.0101)
    assert uvf_reward((1.0, 0.0), (0.0, 0.0), config) == pytest.approx(-0.0001)


def test_uvf_direction_is_normalized_inside_reward():
    direction = (math.cos(1.2), math.sin(1.2))
    value = uvf_reward(direction, (0.5 * direction[0], 0.5 * direction[1]), RewardConfig())
    assert value == pytest.approx(0.0099)
    assert uvf_reward((30.0, 40.0), (0.3, 0.4), RewardConfig()) == pytest.approx(0.0099)


def test_legacy_uvf_v1_remains_explicitly_reproducible():
    config = RewardConfig.legacy_uvf_v1()
    assert config.uvf_reward_profile == "uvf_v1_legacy_weight_1"
    assert uvf_reward((1.0, 0.0), (0.5, 0.0), config) == pytest.approx(0.99)
    assert uvf_reward((1.0, 0.0), (-0.5, 0.0), config) == pytest.approx(-1.01)


def test_uvf_reward_rejects_zero_nonfinite_and_overflow():
    with pytest.raises(ValueError):
        uvf_reward((0.0, 0.0), (0.1, 0.0), RewardConfig())
    with pytest.raises(ValueError):
        uvf_reward((1.0, 0.0), (math.nan, 0.0), RewardConfig())
    with pytest.raises(ValueError):
        uvf_reward((1.0, 0.0), (1e308, 0.0), RewardConfig(vmax_mps=1e-308))
    with pytest.raises(ValueError):
        uvf_reward((1.0, 0.0), (0.1, 0.0), RewardConfig(uvf_beta=math.inf))


def test_uvf_reward_handles_large_finite_values_without_nan():
    value = uvf_reward((3.0, 4.0), (1e100, -1e100), RewardConfig(vmax_mps=1e100))
    assert math.isfinite(value)
    assert value == pytest.approx(-0.0021)


def test_uvf_v2_theoretical_step_and_episode_bounds():
    config = RewardConfig()
    maximum = uvf_reward((1.0, 0.0), (config.vmax_mps, 0.0), config)
    minimum = uvf_reward((1.0, 0.0), (-config.vmax_mps, 0.0), config)
    assert maximum == pytest.approx(0.0099)
    assert minimum == pytest.approx(-0.0101)
    assert 600 * maximum == pytest.approx(5.94)
    assert 600 * minimum == pytest.approx(-6.06)
    discounted_steps = sum(0.99**step for step in range(600))
    assert discounted_steps * maximum == pytest.approx(0.9876190408016012)
    assert discounted_steps * minimum == pytest.approx(-1.007570940615775)


def test_terminal_base_rewards_are_unchanged_and_separate_from_uvf_v2():
    config = RewardConfig()
    shaping = uvf_reward((1.0, 0.0), (0.5, 0.0), config)
    success_base = base_reward(0.1, 0.1, "target_contact", config)
    collision_base = base_reward(0.1, 0.1, "collision", config)
    assert success_base == pytest.approx(9.99)
    assert collision_base == pytest.approx(-10.01)
    assert success_base + shaping == pytest.approx(9.9999)
    assert collision_base + shaping == pytest.approx(-10.0001)
    assert success_base - collision_base == pytest.approx(20.0)


def test_checkpoint_reward_profile_roundtrip_and_legacy_fallback():
    current = RewardConfig()
    assert reward_config_from_checkpoint(
        {"reward_config": asdict(current)}, use_uvf_reward=True
    ) == current
    legacy = reward_config_from_checkpoint({}, use_uvf_reward=True)
    assert legacy == RewardConfig.legacy_uvf_v1()
    assert reward_config_from_checkpoint({}, use_uvf_reward=False) == current

