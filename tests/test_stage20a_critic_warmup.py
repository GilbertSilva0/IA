"""Etapa 20A: aquecimento do Critic com Actor congelado."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tools import stage20a_critic_warmup as tool
from vsss_ai.config import COLLISION_MODEL_V2_PHYSICAL
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.critic_warmup import (
    FrozenActorViolation,
    bellman_targets,
    build_agent_with_frozen_actor,
    critic_only_update,
    discounted_returns,
    module_fingerprint,
)
from vsss_ai.ddpg.networks import Actor
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.imitation.behavior_cloning import load_supervised_actor
from vsss_ai.imitation.scenarios import assert_not_reserved

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs" / "stage20a_critic_warmup_protocol_v1.json").read_text(encoding="utf-8"))
CONFIG = DDPGConfig(batch_size=32)


def _replay(seed: int = 3, n: int = 200) -> ReplayBuffer:
    rng = np.random.default_rng(0)
    replay = ReplayBuffer(16, 1, 1000, seed=seed)
    for i in range(n):
        replay.add(rng.normal(size=16), rng.uniform(-math.pi, math.pi, size=1), float(rng.normal()),
                   rng.normal(size=16), terminated=(i % 25 == 24), truncated=(i % 50 == 10))
    return replay


def _supervised_actor_state(seed: int = 9) -> dict:
    torch.manual_seed(seed)
    return Actor(16, 1, (256, 256), math.pi).state_dict()


def test_only_critic_changes_and_actor_stays_bit_identical():
    agent = build_agent_with_frozen_actor(CONFIG, _supervised_actor_state(), seed=1)
    actor_before = module_fingerprint(agent.actor)
    actor_target_before = module_fingerprint(agent.actor_target)
    critic_before = module_fingerprint(agent.critic)
    target_before = copy.deepcopy(agent.critic_target.state_dict())
    replay = _replay()
    for _ in range(20):
        critic_only_update(agent, replay)
    assert module_fingerprint(agent.actor) == actor_before
    assert module_fingerprint(agent.actor_target) == actor_target_before
    assert module_fingerprint(agent.critic) != critic_before
    assert any(not torch.equal(v, target_before[k]) for k, v in agent.critic_target.state_dict().items())
    assert len(agent.actor_optimizer.state) == 0
    assert agent.update_steps == 20


def test_critic_update_equals_critic_half_of_historical_ddpg_update():
    state = _supervised_actor_state()
    warm = build_agent_with_frozen_actor(CONFIG, state, seed=4)
    reference = build_agent_with_frozen_actor(CONFIG, state, seed=4)
    reference.actor.requires_grad_(True)  # o update histórico precisa do grafo do Actor
    critic_only_update(warm, _replay(seed=7))
    reference.update(_replay(seed=7))  # mesmo lote (mesma seed do replay)
    for key, value in warm.critic.state_dict().items():
        assert torch.allclose(value, reference.critic.state_dict()[key], atol=1e-7)
    for key, value in warm.critic_target.state_dict().items():
        assert torch.allclose(value, reference.critic_target.state_dict()[key], atol=1e-7)


def test_unfrozen_actor_is_refused():
    agent = build_agent_with_frozen_actor(CONFIG, _supervised_actor_state(), seed=1)
    agent.actor.requires_grad_(True)
    with pytest.raises(FrozenActorViolation):
        critic_only_update(agent, _replay())


def test_discounted_returns():
    returns = discounted_returns([1.0, 0.0, 2.0], 0.5)
    assert returns.tolist() == pytest.approx([1.0 + 0.0 + 0.25 * 2.0, 1.0, 2.0])
    assert discounted_returns([], 0.99).size == 0


def test_terminated_removes_bootstrap_and_truncated_keeps_it():
    agent = build_agent_with_frozen_actor(CONFIG, _supervised_actor_state(), seed=2)
    replay = ReplayBuffer(16, 1, 10, seed=0)
    state = np.zeros(16, dtype=np.float32)
    replay.add(state, np.zeros(1), 10.0, state, terminated=True, truncated=False)
    replay.add(state, np.zeros(1), -0.01, state, terminated=False, truncated=True)
    targets = bellman_targets(agent, replay)
    with torch.no_grad():
        s = torch.as_tensor(state).unsqueeze(0)
        next_q = float(agent.critic_target(s, agent.actor_target(s)))
    assert targets[0] == pytest.approx(10.0)
    assert targets[1] == pytest.approx(-0.01 + agent.config.gamma * next_q, abs=1e-6)


def test_warmed_critic_is_compatible_with_existing_ddpg():
    agent = build_agent_with_frozen_actor(CONFIG, _supervised_actor_state(), seed=1)
    for _ in range(3):
        critic_only_update(agent, _replay())
    fresh = DDPGAgent(CONFIG, seed=0)
    fresh.critic.load_state_dict(agent.critic.state_dict())
    fresh.critic_target.load_state_dict(agent.critic_target.state_dict())
    fresh.actor.load_state_dict(agent.actor.state_dict())


def test_protocol_actor_checkpoint_and_environment():
    path = ROOT / PROTOCOL["actor"]["checkpoint"]
    if not path.exists():
        pytest.skip("checkpoint supervisionado ausente nesta cópia")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PROTOCOL["actor"]["sha256"]
    actor, contract, payload = load_supervised_actor(path, expected_contract="observation_16_uvf")
    assert contract.dimension == 16 and payload["architecture"]["hidden_sizes"] == [256, 256]
    _profile, config = tool.environment_config(PROTOCOL)
    assert config.collision_model == COLLISION_MODEL_V2_PHYSICAL
    assert config.use_uvf_reward is False and config.max_steps == 600


def test_protocol_budget_scenarios_and_no_final60():
    assert PROTOCOL["budget"]["max_physical_episodes"] == 20
    assert PROTOCOL["budget"]["max_critic_updates"] == 2000
    path = ROOT / PROTOCOL["scenarios"]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PROTOCOL["scenarios"]["sha256"]
    document = json.loads(path.read_text(encoding="utf-8"))
    assert_not_reserved(path, document)
    splits = [s["split"] for s in document["scenarios"]]
    assert len(splits) == 20 and splits.count("calibration_holdout") == 5
    assert all(not 63_000 <= s["seed"] <= 63_059 for s in document["scenarios"])


def test_calibration_helpers():
    q = np.array([1.0, 2.0, 3.0, 4.0])
    g = np.array([1.5, 2.5, 3.5, 4.5])
    result = tool._calibration(q, g)
    assert result["bias_mean_q_minus_g"] == pytest.approx(-0.5)
    assert result["spearman"] == pytest.approx(1.0)
    assert tool._calibration(np.array([]), np.array([]))["count"] == 0
