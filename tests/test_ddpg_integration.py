from __future__ import annotations

from dataclasses import replace

import numpy as np

from conftest import FakeClient
from vsss_ai.config import EnvironmentConfig
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.training import train_episode, training_reset_seed
from vsss_ai.ddpg.variants import UVF_VARIANT
from vsss_ai.env import VSSSNavigationEnv


def test_training_episode_integrates_with_gymnasium_and_base_reward_only():
    env = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=2, use_uvf_reward=False),
        client=FakeClient(),
    )
    config = replace(
        DDPGConfig(), max_episode_steps=2, batch_size=2,
        replay_capacity=10, warmup_steps=2, update_after_steps=2,
    )
    agent = DDPGAgent(config, seed=0)
    replay = ReplayBuffer(16, 1, 10, seed=1)
    result = train_episode(env, agent, replay, episode=0, training_seed=0)
    assert result.steps == 2
    assert result.termination_reason == "time_limit"
    assert result.total_update_steps == 1
    assert len(replay) == 2
    assert replay.truncated[1, 0] == 1.0
    assert training_reset_seed(0, 0) == 10_000_000
    env.close()


def test_training_episode_with_uvf_uses_same_gymnasium_contract_and_finite_updates():
    env = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=2, use_uvf_reward=True),
        client=FakeClient(),
    )
    config = replace(
        DDPGConfig(), max_episode_steps=2, batch_size=2,
        replay_capacity=10, warmup_steps=2, update_after_steps=2,
    )
    agent = DDPGAgent(config, seed=0)
    replay = ReplayBuffer(16, 1, 10, seed=1)
    result = train_episode(
        env, agent, replay, episode=0, training_seed=0, variant=UVF_VARIANT
    )
    assert result.steps == 2
    assert result.uvf_reward_total == -0.0002
    assert result.total_reward == result.base_reward_total + result.uvf_reward_total
    assert result.total_update_steps == 1
    assert result.numerical_anomalies == 0
    assert np.isfinite(result.mean_actor_loss)
    assert np.isfinite(result.mean_critic_loss)
    env.close()


def test_environment_variants_differ_only_by_shaping_component():
    base = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=1, use_uvf_reward=False),
        client=FakeClient(),
    )
    shaped = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=1, use_uvf_reward=True),
        client=FakeClient(),
    )
    base.reset(seed=123)
    shaped.reset(seed=123)
    action = np.array([0.0], np.float32)
    _, base_total, base_terminated, base_truncated, base_info = base.step(action)
    _, shaped_total, shaped_terminated, shaped_truncated, shaped_info = shaped.step(action)
    assert base_info["base_reward"] == shaped_info["base_reward"]
    assert base_info["uvf_reward"] == 0.0
    assert shaped_info["uvf_reward"] == -0.0001
    assert shaped_total == base_total + shaped_info["uvf_reward"]
    assert (base_terminated, base_truncated) == (shaped_terminated, shaped_truncated)
    assert base.observation_space.shape == shaped.observation_space.shape == (16,)
    assert np.array_equal(base.action_space.low, shaped.action_space.low)
    assert np.array_equal(base.action_space.high, shaped.action_space.high)
    base.close()
    shaped.close()


class EvaluationEnv:
    def __init__(self):
        self.config = type("Config", (), {"control_interval_s": 0.1})()
        self.steps = 0

    def reset(self, *, seed, options):
        self.steps = 0
        return np.zeros(16, np.float32), {"reset_validation": {"validated": True}}

    def step(self, action):
        self.steps += 1
        info = {
            "frame_step": self.steps,
            "robot": {"x": 0.0, "y": 0.0, "orientation": 0.0},
            "target": {"x": 0.5, "y": 0.0},
            "base_reward": -0.01,
            "uvf_reward": 0.0,
            "distance_to_target": 0.5,
            "success": False,
            "target_contact": False,
            "center_distance_lt_5cm": False,
            "collision": False,
            "wall_collision": False,
            "termination_reason": "time_limit",
        }
        return np.zeros(16, np.float32), -0.01, False, True, info


def test_evaluation_is_deterministic_and_does_not_consume_training_state():
    from vsss_ai.ddpg.evaluation import evaluate_scenarios

    agent = DDPGAgent(seed=3)
    scenarios = [{"seed": 43000, "scenario_id": "fixed-00", "category": "clear"}]
    action_before = agent.select_action(np.zeros(16, np.float32), explore=False)
    episodes, trajectory = evaluate_scenarios(
        EvaluationEnv(), agent, scenarios, max_steps=1
    )
    action_after = agent.select_action(np.zeros(16, np.float32), explore=False)
    assert np.array_equal(action_before, action_after)
    assert episodes[0]["termination_reason"] == "time_limit"
    assert len(trajectory) == 1
    assert agent.environment_steps == 0
    assert agent.update_steps == 0
