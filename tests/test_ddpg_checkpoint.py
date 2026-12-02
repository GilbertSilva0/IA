from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import torch

from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import (
    CheckpointIntegrityError,
    build_from_checkpoint,
    discover_latest_valid_checkpoint,
    integrity_path,
    read_checkpoint,
    save_checkpoint,
)
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.seeding import seed_everything


def test_checkpoint_restores_agent_optimizers_replay_and_rng(tmp_path):
    seed_everything(21)
    config = replace(DDPGConfig(), batch_size=4, replay_capacity=20)
    agent = DDPGAgent(config, seed=21)
    replay = ReplayBuffer(16, 1, 20, seed=22)
    for index in range(8):
        state = np.full(16, index / 10, np.float32)
        replay.add(state, np.array([0.1], np.float32), 0.5, state + 0.1,
                   False, index == 7)
        agent.record_environment_step()
    agent.update(replay)
    path = tmp_path / "resume.pt"
    training_state = {"seed": 21, "next_episode": 2, "completed_episodes": 2}
    save_checkpoint(path, agent, replay, training_state)

    observation = np.zeros(16, np.float32)
    expected_action = agent.select_action(observation, explore=True)
    expected_sample = replay.sample(4).states
    expected_global = (random.random(), np.random.random(), torch.rand(1))

    restored, restored_replay, state, _ = build_from_checkpoint(path)
    assert state == training_state
    assert restored.environment_steps == agent.environment_steps
    assert restored.update_steps == agent.update_steps
    assert np.array_equal(
        restored.select_action(observation, explore=True), expected_action
    )
    assert np.array_equal(restored_replay.sample(4).states, expected_sample)
    actual_global = (random.random(), np.random.random(), torch.rand(1))
    assert expected_global[0] == actual_global[0]
    assert expected_global[1] == actual_global[1]
    assert torch.equal(expected_global[2], actual_global[2])


def test_resumed_update_matches_uninterrupted_update(tmp_path):
    seed_everything(8)
    config = replace(DDPGConfig(), batch_size=4, replay_capacity=20)
    agent = DDPGAgent(config, seed=8)
    replay = ReplayBuffer(16, 1, 20, seed=9)
    for index in range(8):
        state = np.full(16, index, np.float32)
        replay.add(state, np.array([0.2], np.float32), 1.0, state + 1,
                   False, False)
    path = tmp_path / "resume.pt"
    save_checkpoint(path, agent, replay, {"seed": 8, "next_episode": 0})
    restored, restored_replay, _, _ = build_from_checkpoint(path)
    expected = agent.update(replay)
    actual = restored.update(restored_replay)
    assert actual == expected
    for expected_value, actual_value in zip(
        agent.actor.parameters(), restored.actor.parameters()
    ):
        assert torch.equal(expected_value, actual_value)


def _small_components(seed: int = 31):
    config = replace(DDPGConfig(), batch_size=2, replay_capacity=8)
    return (
        DDPGAgent(config, seed=seed),
        ReplayBuffer(16, 1, 8, seed=seed + 1),
    )


def test_transactional_checkpoint_has_hash_and_boundary(tmp_path):
    agent, replay = _small_components()
    path = tmp_path / "episode_0002.pt"
    state = {
        "seed": 31,
        "completed_episodes": 2,
        "next_episode": 2,
        "episode_results": [{"episode": 0}, {"episode": 1}],
        "periodic_evaluations": [{"after_episode": 2}],
    }
    save_checkpoint(path, agent, replay, state)
    payload = read_checkpoint(
        path, require_integrity=True, require_episode_boundary=True
    )
    assert integrity_path(path).exists()
    assert payload["transaction"]["resume_eligible"]
    assert payload["training_state"] == state
    assert not list(tmp_path.glob("*.tmp"))


def test_discovery_falls_back_when_newest_checkpoint_is_corrupt(tmp_path):
    agent, replay = _small_components()
    first = tmp_path / "episode_0001.pt"
    newest = tmp_path / "episode_0002.pt"
    save_checkpoint(
        first,
        agent,
        replay,
        {"seed": 31, "completed_episodes": 1, "next_episode": 1},
    )
    save_checkpoint(
        newest,
        agent,
        replay,
        {"seed": 31, "completed_episodes": 2, "next_episode": 2},
    )
    newest.write_bytes(newest.read_bytes()[:-16] + b"corrupt")
    selected, rejected = discover_latest_valid_checkpoint(tmp_path)
    assert selected == first
    assert any(item["path"] == str(newest) for item in rejected)


def test_interruption_diagnostic_is_never_resume_candidate(tmp_path):
    agent, replay = _small_components()
    valid = tmp_path / "episode_0001.pt"
    diagnostic = tmp_path / "interrupted_diagnostic.pt"
    save_checkpoint(
        valid,
        agent,
        replay,
        {"seed": 31, "completed_episodes": 1, "next_episode": 1},
    )
    save_checkpoint(
        diagnostic,
        agent,
        replay,
        {"seed": 31, "completed_episodes": 1, "next_episode": 1},
        episode_boundary=False,
    )
    selected, rejected = discover_latest_valid_checkpoint(tmp_path)
    assert selected == valid
    assert any(item["path"] == str(diagnostic) for item in rejected)
    with np.testing.assert_raises(CheckpointIntegrityError):
        read_checkpoint(
            diagnostic, require_integrity=True, require_episode_boundary=True
        )


def test_boundary_rejects_duplicate_or_incomplete_metric_snapshots(tmp_path):
    agent, replay = _small_components()
    with np.testing.assert_raises(ValueError):
        save_checkpoint(
            tmp_path / "missing_episode.pt",
            agent,
            replay,
            {
                "seed": 31,
                "completed_episodes": 2,
                "next_episode": 2,
                "episode_results": [{"episode": 0}],
            },
        )
    with np.testing.assert_raises(ValueError):
        save_checkpoint(
            tmp_path / "duplicate_evaluation.pt",
            agent,
            replay,
            {
                "seed": 31,
                "completed_episodes": 0,
                "next_episode": 0,
                "periodic_evaluations": [
                    {"after_episode": 0},
                    {"after_episode": 0},
                ],
            },
        )
