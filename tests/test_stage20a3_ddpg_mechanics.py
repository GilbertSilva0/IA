"""Etapa 20A.3: testes pequenos, com resultados conhecidos, da mecânica DDPG."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from conftest import FakeClient, robot, world
from vsss_ai.config import EnvironmentConfig, RewardConfig
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.critic_warmup import discounted_returns
from vsss_ai.ddpg.networks import Critic
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.training import train_episode
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.firasim_client import BallState
from vsss_ai.rewards import base_reward, uvf_reward


class ConstantCritic(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, state, action):
        return torch.full((state.shape[0], 1), self.value)


def test_bellman_target_known_values():
    agent = DDPGAgent(DDPGConfig(batch_size=4, gamma=0.9), seed=0)
    agent.critic_target = ConstantCritic(5.0)
    replay = ReplayBuffer(16, 1, 10, seed=0)
    for reward, terminated, truncated in ((1.0, False, False), (10.0, True, False), (-0.01, False, True), (-10.0, True, False)):
        replay.add(np.zeros(16), np.zeros(1), reward, np.zeros(16), terminated, truncated)
    batch = replay.sample(4)
    target = agent.bellman_target(batch).numpy()[:, 0]
    expected = batch.rewards[:, 0] + 0.9 * (1 - batch.terminated[:, 0]) * 5.0
    assert target == pytest.approx(expected)
    assert sorted(target.tolist()) == pytest.approx(sorted([1.0 + 4.5, 10.0, -0.01 + 4.5, -10.0]))


def test_replay_keeps_rows_aligned_and_samples_without_replacement():
    replay = ReplayBuffer(16, 1, 100, seed=3)
    for i in range(50):
        replay.add(np.full(16, i), np.array([i / 100]), float(i), np.full(16, i + 0.5), i % 7 == 0, i % 11 == 0 and i % 7 != 0)
    batch = replay.sample(50)
    ids = batch.states[:, 0]
    assert len(set(ids.tolist())) == 50
    assert np.allclose(batch.actions[:, 0], ids / 100, atol=1e-6)
    assert np.allclose(batch.rewards[:, 0], ids)
    assert np.allclose(batch.next_states[:, 0], ids + 0.5)
    assert np.array_equal(batch.terminated[:, 0], (ids % 7 == 0).astype(np.float32))


def test_rewards_known_values():
    config = RewardConfig()
    assert base_reward(1.0, 0.9, None, config) == pytest.approx(0.1 - 0.01)
    assert base_reward(0.1, 0.06, "target_contact", config) == pytest.approx(0.04 - 0.01 + 10)
    assert base_reward(0.5, 0.52, "collision", config) == pytest.approx(-0.02 - 0.01 - 10)
    assert base_reward(0.5, 0.5, "wall_collision", config) == pytest.approx(-0.01 - 10)
    assert base_reward(0.5, 0.5, "time_limit", config) == pytest.approx(-0.01)
    # shaping v2: beta * ((F.v)/vmax - c); alinhado a 0,5 m/s -> 0,01*(1-0,01)
    assert uvf_reward((1.0, 0.0), (0.5, 0.0), config) == pytest.approx(0.01 * 0.99)
    assert uvf_reward((0.0, 2.0), (0.5, 0.0), config) == pytest.approx(-0.0001)


def test_time_limit_is_truncation_but_simultaneous_contact_is_termination():
    env = VSSSNavigationEnv(config=replace(EnvironmentConfig(), max_steps=1, use_uvf_reward=False),
                            client=FakeClient())
    env.reset(seed=1)
    _, _, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
    assert (terminated, truncated, info["termination_reason"]) == (False, True, "time_limit")
    frame = world(agent=robot(0, False, 0.0, 0.0), ball=BallState(0.059, 0.0))
    client = FakeClient(frame)
    env = VSSSNavigationEnv(config=replace(EnvironmentConfig(), max_steps=1, use_uvf_reward=False), client=client)
    env._frame = frame
    _, _, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
    assert (terminated, truncated, info["termination_reason"]) == (True, False, "target_contact")


def test_training_stores_the_executed_noisy_action():
    config = DDPGConfig(batch_size=2, warmup_steps=1, update_after_steps=1000, max_episode_steps=5)
    agent = DDPGAgent(config, seed=0)
    agent.environment_steps = 10  # após warm-up: ação do Actor + ruído
    env = VSSSNavigationEnv(config=replace(EnvironmentConfig(), max_steps=5, use_uvf_reward=False), client=FakeClient())
    replay = ReplayBuffer(16, 1, 100, seed=0)
    actions = []
    original_step = env.step

    def recording_step(action):
        actions.append(float(np.asarray(action)[0]))
        return original_step(action)

    env.step = recording_step
    train_episode(env, agent, replay, episode=0, training_seed=0)
    assert replay.actions[: len(replay), 0].tolist() == pytest.approx(actions)
    with torch.no_grad():
        deterministic = agent.actor(torch.as_tensor(replay.states[: len(replay)])).numpy()[:, 0]
    assert np.max(np.abs(deterministic - replay.actions[: len(replay), 0])) > 1e-3  # houve ruído


def test_critic_action_gradient_matches_finite_difference_in_float64():
    torch.manual_seed(0)
    critic = Critic(16, 1, (256, 256)).double()
    states = torch.randn(64, 16, dtype=torch.float64)
    actions = (torch.rand(64, 1, dtype=torch.float64) * 2 - 1) * math.pi
    actions.requires_grad_(True)
    grad = torch.autograd.grad(critic(states, actions).sum(), actions)[0]
    eps = 1e-6
    with torch.no_grad():
        fd = (critic(states, actions + eps) - critic(states, actions - eps)) / (2 * eps)
    assert torch.allclose(grad, fd, atol=1e-5)


def test_monte_carlo_equals_bellman_for_exact_values_on_a_chain():
    gamma = 0.99
    rewards = [-0.01, 0.02, -0.01, 10.0]
    returns = discounted_returns(rewards, gamma)
    for t in range(len(rewards) - 1):
        assert returns[t] == pytest.approx(rewards[t] + gamma * returns[t + 1])
    assert returns[-1] == pytest.approx(10.0)


def test_actor_and_critic_shapes_are_compatible():
    agent = DDPGAgent(DDPGConfig(), seed=0)
    states = torch.randn(8, 16)
    actions = agent.actor(states)
    assert actions.shape == (8, 1) and torch.all(actions.abs() <= math.pi)
    assert agent.critic(states, actions).shape == (8, 1)
