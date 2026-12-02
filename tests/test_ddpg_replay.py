from __future__ import annotations

import numpy as np
import pytest

from vsss_ai.ddpg.replay_buffer import ReplayBuffer


def transition(index: int):
    state = np.full(16, index, dtype=np.float32)
    action = np.array([index / 10], dtype=np.float32)
    return state, action, float(index), state + 1, index % 2 == 0, index % 3 == 0


def test_replay_buffer_capacity_sampling_and_seed():
    first = ReplayBuffer(capacity=5, seed=7)
    second = ReplayBuffer(capacity=5, seed=7)
    for index in range(8):
        first.add(*transition(index))
        second.add(*transition(index))
    assert len(first) == 5
    assert first.position == 3
    sample_a = first.sample(4)
    sample_b = second.sample(4)
    for name in sample_a.__dict__:
        assert np.array_equal(getattr(sample_a, name), getattr(sample_b, name))
    assert set(np.unique(sample_a.terminated)).issubset({0.0, 1.0})
    assert set(np.unique(sample_a.truncated)).issubset({0.0, 1.0})


def test_replay_state_round_trip_includes_rng_and_data():
    replay = ReplayBuffer(capacity=10, seed=3)
    for index in range(6):
        replay.add(*transition(index))
    saved = replay.state_dict()
    expected = replay.sample(4)
    restored = ReplayBuffer(capacity=10, seed=999)
    restored.load_state_dict(saved)
    actual = restored.sample(4)
    for name in expected.__dict__:
        assert np.array_equal(getattr(expected, name), getattr(actual, name))


def test_replay_rejects_bad_shapes_and_nonfinite_values():
    replay = ReplayBuffer(capacity=5)
    with pytest.raises(ValueError):
        replay.add(np.zeros(15), np.zeros(1), 0.0, np.zeros(16), False, False)
    with pytest.raises(ValueError):
        replay.add(np.zeros(16), np.zeros(1), np.nan, np.zeros(16), False, False)
