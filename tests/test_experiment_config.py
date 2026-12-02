from __future__ import annotations

import json
from pathlib import Path

import pytest

from vsss_ai.experiment_config import ExperimentConfigError, load_experiment_profile


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs" / "stage8a_experiment_template_v1.json"


def test_stage8a_template_is_valid_but_not_authorized() -> None:
    profile = load_experiment_profile(TEMPLATE)
    assert profile.ddpg.state_dim == 16
    assert profile.ddpg.action_dim == 1
    assert profile.ddpg.hidden_sizes == (256, 256)
    assert profile.ddpg.max_episode_steps == 600
    assert profile.ddpg.final_training_episodes == 100
    assert profile.environment.observation_normalization == "none"
    assert profile.execution.episodes == 100
    assert not profile.execution.execution_authorized
    assert profile.environment_config().reward == profile.reward


def test_profile_rejects_contract_changes_and_unknown_fields(tmp_path: Path) -> None:
    document = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    document["methodology_contract"]["observation_dimension"] = 15
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ExperimentConfigError, match="16 valores"):
        load_experiment_profile(invalid)

    document = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    document["ddpg"]["invented_parameter"] = 1
    invalid.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ExperimentConfigError, match="campos desconhecidos"):
        load_experiment_profile(invalid)


def test_profile_allows_requested_architecture_timeout_and_reward_changes(
    tmp_path: Path,
) -> None:
    document = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    document["profile_id"] = "test-64-timeout100"
    document["ddpg"]["hidden_sizes"] = [64, 64]
    document["ddpg"]["critic_learning_rate"] = 0.0003
    document["environment"]["max_steps"] = 100
    document["reward"]["base_step_penalty"] = 0.02
    document["execution"]["seed"] = 7
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    profile = load_experiment_profile(path)
    assert profile.ddpg.hidden_sizes == (64, 64)
    assert profile.ddpg.critic_learning_rate == pytest.approx(3e-4)
    assert profile.ddpg.max_episode_steps == 100
    assert profile.environment_config().max_steps == 100
    assert profile.reward.base_step_penalty == pytest.approx(0.02)
    assert profile.execution.seed == 7


def test_profile_refuses_unimplemented_observation_normalization(tmp_path: Path) -> None:
    document = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    document["environment"]["observation_normalization"] = "zscore"
    path = tmp_path / "invalid_normalization.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ExperimentConfigError, match="revisão científica"):
        load_experiment_profile(path)
