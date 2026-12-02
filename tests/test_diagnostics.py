"""Validação sintética da instrumentação Stage 15.

Os dados criados aqui testam contratos; não são resultados científicos.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from conftest import FakeClient
from tools.critic_calibration import (
    compute_exact_calibration,
    trajectory_coverage,
    validate_calibration_compatibility,
)
from vsss_ai.config import EnvironmentConfig
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.seeding import seed_everything
from vsss_ai.ddpg.training import train_episode
from vsss_ai.diagnostics.analysis import (
    DiagnosticDataError,
    analyze_transitions,
    angular_difference,
    distance_band,
    load_instrumented_run,
)
from vsss_ai.diagnostics.collector import (
    DiagnosticCollector,
    DiagnosticIdentity,
    TRANSITION_FIELDS,
    observe_action,
)
from vsss_ai.diagnostics.config import (
    DiagnosticsConfig,
    DiagnosticsConfigError,
    load_diagnostics_config,
)
from vsss_ai.diagnostics.probe import (
    ProbeSetError,
    create_probe_set,
    evaluate_probe_set,
    load_probe_set,
)
from vsss_ai.env import VSSSNavigationEnv


def _state(
    x: float = 0.0,
    y: float = 0.0,
    distance: float = 0.5,
    heading: float = 0.0,
) -> np.ndarray:
    return np.asarray(
        [
            x, y, math.sin(heading), math.cos(heading), 0.0, 0.0,
            distance, 0.0, 1.0, 0.0,
            0.30, 0.0, 0.0, 0.30, -0.30, 0.0,
        ],
        dtype=np.float32,
    )


def _info(*, reason: str = "time_limit") -> dict[str, Any]:
    return {
        "action_angle": 0.0,
        "base_reward": -0.01,
        "uvf_reward": 0.0,
        "heading_error": 0.0,
        "controller_forward_component": 18.0,
        "controller_turn_component": 0.0,
        "controller_speed_scale": 1.0,
        "wheel_left": 18.0,
        "wheel_right": 18.0,
        "wheel_left_saturated": False,
        "wheel_right_saturated": False,
        "termination_reason": reason,
        "success": reason == "target_contact",
        "target_contact": reason == "target_contact",
        "collision": reason == "collision",
        "wall_collision": reason == "wall_collision",
        "frame_step": 1,
    }


def _identity(
    *,
    collection_policy: str = "same_checkpoint_deterministic_actor",
) -> DiagnosticIdentity:
    return DiagnosticIdentity(
        run_id="synthetic-test",
        protocol_id="protocol-test",
        variant="ddpg_without_uvf_reward",
        training_seed=7,
        collection_policy=collection_policy,
        checkpoint_id="checkpoint-test",
        checkpoint_sha256="abc123",
        checkpoint_completed_episodes=3,
        source_hashes={"synthetic": "not-scientific-evidence"},
    )


def _config(
    path: Path,
    *,
    collection_policy: str = "same_checkpoint_deterministic_actor",
) -> DiagnosticsConfig:
    return DiagnosticsConfig(
        enabled=True,
        diagnostics_id="diagnostics-test",
        output_dir=path,
        protocol_id="protocol-test",
        collection_policy=collection_policy,
        flush_every_steps=1,
    )


def _nested_equal(first: Any, second: Any) -> bool:
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, np.ndarray):
        return isinstance(second, np.ndarray) and np.array_equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(
            _nested_equal(first[key], second[key]) for key in first
        )
    if isinstance(first, (list, tuple)):
        return type(first) is type(second) and len(first) == len(second) and all(
            _nested_equal(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def test_configuration_is_disabled_by_default_and_creates_nothing(tmp_path: Path) -> None:
    config = DiagnosticsConfig()
    assert not config.enabled
    assert config.output_dir is None
    assert list(tmp_path.iterdir()) == []


def test_strict_configuration_load_and_unknown_field_rejection(tmp_path: Path) -> None:
    path = tmp_path / "diagnostics.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "enabled": False,
                "diagnostics_id": "test",
                "output_dir": "output",
                "protocol_id": "p1",
                "collection_policy": "training_behavior_policy",
                "flush_every_steps": 10,
            }
        ),
        encoding="utf-8",
    )
    config = load_diagnostics_config(path)
    assert not config.enabled
    assert config.output_dir == (tmp_path / "output").resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    document["invented"] = True
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DiagnosticsConfigError, match="campos desconhecidos"):
        load_diagnostics_config(path)


def test_observed_gaussian_action_preserves_exact_action_and_rng() -> None:
    seed_everything(11)
    baseline = DDPGAgent(seed=11)
    seed_everything(99)
    instrumented = DDPGAgent(seed=99)
    instrumented.load_state_dict(baseline.state_dict())
    observation = np.linspace(-0.5, 0.5, 16, dtype=np.float32)

    for _ in range(32):
        expected = baseline.select_action(observation, explore=True)
        trace = observe_action(instrumented, observation, explore=True)
        assert np.array_equal(trace.executed_action, expected)
        assert trace.action_source == "actor_gaussian"
        assert np.array_equal(
            np.clip(trace.preclip_action, -math.pi, math.pi).astype(np.float32),
            trace.executed_action,
        )
    assert baseline.noise_rng.bit_generator.state == instrumented.noise_rng.bit_generator.state


def test_warmup_observation_preserves_uniform_action_and_rng() -> None:
    seed_everything(13)
    baseline = DDPGAgent(seed=13)
    seed_everything(14)
    instrumented = DDPGAgent(seed=14)
    instrumented.load_state_dict(baseline.state_dict())
    observation = _state()
    expected = baseline.random_action()
    trace = observe_action(instrumented, observation, explore=False, warmup=True)
    assert np.array_equal(trace.executed_action, expected)
    assert trace.raw_exploration_noise is None
    assert trace.action_source == "warmup_uniform"
    assert baseline.noise_rng.bit_generator.state == instrumented.noise_rng.bit_generator.state


def test_collector_writes_exact_schema_hashes_and_calibration_metadata(
    tmp_path: Path,
) -> None:
    seed_everything(2)
    agent = DDPGAgent(seed=2)
    observation = _state()
    trace = observe_action(agent, observation, explore=False)
    info = _info()
    info["action_angle"] = float(trace.executed_action[0])
    collector = DiagnosticCollector(_config(tmp_path / "run"), _identity())
    collector.record_transition(
        agent=agent,
        episode_index=0,
        step=1,
        scenario_id="development-00",
        category="development",
        observation=observation,
        action_trace=trace,
        next_observation=_state(x=0.01, distance=0.49),
        reward=-0.01,
        terminated=False,
        truncated=True,
        info=info,
        policy_environment_steps=0,
        policy_update_steps=0,
    )
    collector.close()

    rows, metadata, manifest = load_instrumented_run(tmp_path / "run")
    assert len(rows) == manifest["rows"] == 1
    assert set(rows[0]) == set(TRANSITION_FIELDS)
    assert rows[0]["state_0"] == "0.0"
    assert float(rows[0]["next_state_0"]) == pytest.approx(0.01)
    assert rows[0]["action_source"] == "actor_deterministic"
    assert metadata["state_semantics"] == "pre_action_state"
    assert metadata["action_semantics"] == "executed_action"
    assert metadata["exploration_noise"] == 0.0

    coverage = trajectory_coverage(rows)
    result = validate_calibration_compatibility(
        {
            "sha256": "abc123",
            "variant": "ddpg_without_uvf_reward",
            "seed": 7,
            "protocol_id": "protocol-test",
            "completed_episodes": 3,
        },
        metadata,
        coverage,
    )
    assert result.compatible, result.reasons
    exact = compute_exact_calibration(
        agent, rows, gamma=agent.config.gamma, upper_bound=11.985
    )
    assert exact["complete_trajectory_calibration"] is None
    assert exact["truncated_partial_comparison"]["samples"] == 1
    assert exact["truncated_bootstrapped_comparison"]["samples"] == 1


def test_manifest_detects_tampered_transition_file(tmp_path: Path) -> None:
    agent = DDPGAgent(seed=1)
    collector = DiagnosticCollector(_config(tmp_path / "run"), _identity())
    collector.close()
    path = tmp_path / "run" / "transitions.csv"
    path.write_text(path.read_text(encoding="utf-8") + "tamper", encoding="utf-8")
    with pytest.raises(DiagnosticDataError, match="tamanho diverge|SHA-256 diverge"):
        load_instrumented_run(tmp_path / "run")
    assert agent.update_steps == 0


def test_missing_diagnostic_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DiagnosticDataError, match="metadados diagnósticos inválidos"):
        load_instrumented_run(tmp_path / "missing")


def test_full_training_episode_is_equivalent_with_and_without_instrumentation(
    tmp_path: Path,
) -> None:
    config = replace(
        DDPGConfig(), max_episode_steps=3, batch_size=2,
        replay_capacity=10, warmup_steps=1, update_after_steps=2,
    )
    seed_everything(23)
    baseline_agent = DDPGAgent(config, seed=23)
    seed_everything(24)
    observed_agent = DDPGAgent(config, seed=24)
    observed_agent.load_state_dict(baseline_agent.state_dict())
    baseline_replay = ReplayBuffer(16, 1, 10, seed=91)
    observed_replay = ReplayBuffer(16, 1, 10, seed=91)
    baseline_env = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=3, use_uvf_reward=False),
        client=FakeClient(),
    )
    observed_env = VSSSNavigationEnv(
        config=replace(EnvironmentConfig(), max_steps=3, use_uvf_reward=False),
        client=FakeClient(),
    )
    collector = DiagnosticCollector(
        _config(tmp_path / "run", collection_policy="training_behavior_policy"),
        _identity(collection_policy="training_behavior_policy"),
    )

    baseline_result = train_episode(
        baseline_env, baseline_agent, baseline_replay,
        episode=0, training_seed=23,
    )
    observed_result = train_episode(
        observed_env, observed_agent, observed_replay,
        episode=0, training_seed=23, diagnostics=collector,
    )
    collector.close()
    baseline_env.close()
    observed_env.close()

    baseline_values = asdict(baseline_result)
    observed_values = asdict(observed_result)
    baseline_values.pop("wall_time_s")
    observed_values.pop("wall_time_s")
    assert baseline_values == observed_values
    assert _nested_equal(baseline_agent.state_dict(), observed_agent.state_dict())
    assert _nested_equal(baseline_replay.state_dict(), observed_replay.state_dict())
    rows, _metadata, _manifest = load_instrumented_run(tmp_path / "run")
    assert len(rows) == baseline_result.steps
    np.testing.assert_allclose(
        [float(row["executed_action_angle"]) for row in rows],
        baseline_replay.actions[: baseline_result.steps, 0],
        rtol=0,
        atol=0,
    )


def test_analysis_detects_stagnation_minimum_retreat_and_distance_bands(
    tmp_path: Path,
) -> None:
    agent = DDPGAgent(seed=4)
    collector = DiagnosticCollector(_config(tmp_path / "run"), _identity())
    states = [
        _state(distance=0.60),
        _state(x=0.001, distance=0.40),
        _state(x=0.0015, distance=0.15),
        _state(x=0.0016, distance=0.25),
    ]
    for index in range(3):
        trace = observe_action(agent, states[index], explore=False)
        info = _info(reason="time_limit" if index == 2 else "")
        info["action_angle"] = float(trace.executed_action[0])
        collector.record_transition(
            agent=agent,
            episode_index=0,
            step=index + 1,
            scenario_id="development-00",
            category="development",
            observation=states[index],
            action_trace=trace,
            next_observation=states[index + 1],
            reward=-0.01,
            terminated=False,
            truncated=index == 2,
            info=info,
            policy_environment_steps=0,
            policy_update_steps=0,
        )
    collector.close()
    rows, _metadata, _manifest = load_instrumented_run(tmp_path / "run")
    analysis = analyze_transitions(rows)
    episode = analysis["episodes"][0]
    assert episode["initial_distance_m"] == pytest.approx(0.60)
    assert episode["minimum_distance_m"] == pytest.approx(0.15)
    assert episode["final_distance_m"] == pytest.approx(0.25)
    assert episode["retreat_after_closest_m"] == pytest.approx(0.10)
    assert episode["approach_then_retreat_gt_5cm"]
    assert episode["stagnant_displacement_fraction_lt_1mm"] > 0
    assert distance_band(0.60) == "gt_50cm"
    assert distance_band(0.50) == "20_to_50cm"
    assert distance_band(0.15) == "10_to_20cm"
    assert distance_band(0.09) == "lt_10cm"


def test_circular_angle_difference_handles_pi_boundary() -> None:
    assert angular_difference(-math.pi + 0.1, math.pi - 0.1) == pytest.approx(0.2)


def test_probe_set_is_immutable_hashed_and_reward_protocol_specific(
    tmp_path: Path,
) -> None:
    path = tmp_path / "probe.json"
    probe = create_probe_set(
        path,
        protocol_id="protocol-test",
        variant="ddpg_without_uvf_reward",
        reward_profile="base-v1",
        source_scenario_set_id="authorized-development-v1",
        source_scenario_sha256="a" * 64,
        selection_rule="first transition from each predeclared development stratum",
        observations=[_state().tolist(), _state(distance=0.2).tolist()],
        actions=[[0.0], [0.5]],
        support_labels=["far-clear", "near-obstacle"],
    )
    loaded = load_probe_set(path)
    assert loaded.probe_set_id == probe.probe_set_id
    assert loaded.content_sha256 == probe.content_sha256
    with pytest.raises(ProbeSetError, match="imutável"):
        create_probe_set(
            path,
            protocol_id="protocol-test",
            variant="ddpg_without_uvf_reward",
            reward_profile="base-v1",
            source_scenario_set_id="authorized-development-v1",
            source_scenario_sha256="a" * 64,
            selection_rule="changed after observing results",
            observations=[_state().tolist()],
            actions=[[0.0]],
            support_labels=["changed"],
        )

    agent = DDPGAgent(seed=5)
    report = evaluate_probe_set(
        agent,
        loaded,
        checkpoint_identity={
            "variant": "ddpg_without_uvf_reward",
            "protocol_id": "protocol-test",
            "checkpoint_id": "test",
        },
        upper_bound=11.985,
    )
    assert report["samples"] == 2
    assert "q_online_mean" in report["statistics"]
    assert "não é calibração" in report["interpretation_limit"]


def test_probe_set_rejects_reserved_final_scenarios(tmp_path: Path) -> None:
    with pytest.raises(ProbeSetError, match="finais reservados"):
        create_probe_set(
            tmp_path / "probe.json",
            protocol_id="p",
            variant="base",
            reward_profile="base",
            source_scenario_set_id="independent_final_scenarios_v1",
            source_scenario_sha256="b" * 64,
            selection_rule="invalid",
            observations=[_state().tolist()],
            actions=[[0.0]],
            support_labels=["forbidden"],
        )
