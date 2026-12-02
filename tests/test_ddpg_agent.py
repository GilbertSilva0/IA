from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from vsss_ai.ddpg.agent import DDPGAgent, soft_update
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.networks import Actor
from vsss_ai.ddpg.replay_buffer import ReplayBuffer, TransitionBatch
from vsss_ai.ddpg.seeding import seed_everything


def filled_replay(config: DDPGConfig, seed: int = 0) -> ReplayBuffer:
    replay = ReplayBuffer(config.state_dim, config.action_dim, 256, seed=seed)
    rng = np.random.default_rng(seed)
    for index in range(config.batch_size):
        state = rng.normal(size=16).astype(np.float32)
        action = rng.uniform(-np.pi, np.pi, size=1).astype(np.float32)
        replay.add(state, action, float(rng.normal()), state + 0.01,
                   index % 11 == 0, index % 13 == 0)
    return replay


def test_update_changes_actor_and_critic_and_produces_finite_metrics():
    seed_everything(4)
    config = replace(DDPGConfig(), batch_size=16)
    agent = DDPGAgent(config, seed=4)
    replay = filled_replay(config, 5)
    actor_before = [value.detach().clone() for value in agent.actor.parameters()]
    critic_before = [value.detach().clone() for value in agent.critic.parameters()]
    metrics = agent.update(replay)
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, agent.critic.parameters()))
    assert all(np.isfinite(value) for value in metrics.__dict__.values())
    assert agent.update_steps == 1


def test_soft_update_uses_requested_interpolation():
    source = Actor(hidden_sizes=(2, 2))
    target = Actor(hidden_sizes=(2, 2))
    with torch.no_grad():
        for value in source.parameters():
            value.fill_(1.0)
        for value in target.parameters():
            value.fill_(0.0)
    soft_update(source, target, 0.25)
    assert all(torch.allclose(value, torch.full_like(value, 0.25))
               for value in target.parameters())


def test_bellman_bootstraps_truncation_but_not_termination():
    config = replace(DDPGConfig(), batch_size=2)
    agent = DDPGAgent(config, seed=1)
    with torch.no_grad():
        for value in agent.actor_target.parameters():
            value.zero_()
        for value in agent.critic_target.parameters():
            value.zero_()
        agent.critic_target.output.bias.fill_(2.0)
    batch = TransitionBatch(
        states=np.zeros((2, 16), np.float32),
        actions=np.zeros((2, 1), np.float32),
        rewards=np.ones((2, 1), np.float32),
        next_states=np.zeros((2, 16), np.float32),
        terminated=np.array([[1.0], [0.0]], np.float32),
        truncated=np.array([[0.0], [1.0]], np.float32),
    )
    assert agent.bellman_target(batch).cpu().numpy().ravel() == pytest.approx(
        [1.0, 1.0 + 0.99 * 2.0]
    )


def test_seed_controls_initial_weights_noise_and_random_action():
    seed_everything(12)
    first = DDPGAgent(seed=12)
    seed_everything(12)
    second = DDPGAgent(seed=12)
    observation = np.linspace(-1, 1, 16, dtype=np.float32)
    assert np.array_equal(first.random_action(), second.random_action())
    assert np.array_equal(
        first.select_action(observation, explore=True),
        second.select_action(observation, explore=True),
    )
