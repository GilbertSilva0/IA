"""Testes da instrumentação offline de calibração do Critic.

Os dados deste módulo são deliberadamente sintéticos e validam apenas a
ferramenta. Eles não constituem evidência sobre o desempenho de nenhuma
política treinada.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from tools.critic_calibration import (
    CalibrationDataError,
    analyze_trajectory,
    angular_difference,
    base_return_upper_bound,
    bootstrap_mask,
    calibration_metrics,
    discounted_returns,
    inspect_checkpoint,
    load_trajectory_csv,
    one_step_td_targets,
    trajectory_coverage,
    uvf_return_upper_bound,
    validate_calibration_compatibility,
)
from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import save_checkpoint
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer


def _complete_coverage() -> dict[str, object]:
    return {
        "has_pre_action_state": True,
        "has_post_action_next_state": True,
        "has_executed_action": True,
    }


def _checkpoint_identity() -> dict[str, object]:
    return {
        "sha256": "abc123",
        "variant": "ddpg_without_uvf_reward",
        "seed": 7,
        "protocol_id": "protocol-a",
        "completed_episodes": 200,
    }


def _trajectory_identity() -> dict[str, object]:
    return {
        "state_semantics": "pre_action_state",
        "action_semantics": "executed_action",
        "continuation_policy": "same_checkpoint_deterministic_actor",
        "exploration_noise": 0.0,
        "checkpoint_sha256": "abc123",
        "variant": "ddpg_without_uvf_reward",
        "training_seed": 7,
        "protocol_id": "protocol-a",
        "after_episode": 200,
    }


def test_discounted_return_without_bootstrap() -> None:
    result = discounted_returns([1.0, 1.0, 1.0], 0.5)
    np.testing.assert_allclose(result, [1.75, 1.5, 1.0])


def test_discounted_return_with_boundary_bootstrap() -> None:
    result = discounted_returns([1.0, 1.0], 0.5, bootstrap_value=4.0)
    np.testing.assert_allclose(result, [2.5, 3.0])


def test_terminated_and_truncated_trajectories_remain_distinct() -> None:
    rows = [
        {
            "episode_index": "0",
            "step": "0",
            "reward": "1.0",
            "terminated": "false",
            "truncated": "false",
            "termination_reason": "running",
        },
        {
            "episode_index": "0",
            "step": "1",
            "reward": "2.0",
            "terminated": "true",
            "truncated": "false",
            "termination_reason": "success",
        },
        {
            "episode_index": "1",
            "step": "0",
            "reward": "3.0",
            "terminated": "false",
            "truncated": "true",
            "termination_reason": "time_limit",
        },
    ]

    analysis = analyze_trajectory(rows, gamma=0.5)

    assert analysis["aggregate"]["terminated_episodes"] == 1
    assert analysis["aggregate"]["truncated_episodes"] == 1
    assert analysis["episodes"][0]["observed_return_kind"] == "complete_trajectory_sample"
    assert analysis["episodes"][0]["observed_discounted_return_start"] == pytest.approx(2.0)
    assert analysis["episodes"][1]["observed_return_kind"] == "partial_until_truncation"
    assert analysis["episodes"][1]["observed_discounted_return_start"] == pytest.approx(3.0)


def test_bootstrap_mask_ignores_truncation_and_uses_only_terminated() -> None:
    np.testing.assert_array_equal(bootstrap_mask([False, True, False]), [1.0, 0.0, 1.0])
    targets = one_step_td_targets(
        rewards=[1.0, 1.0, 1.0],
        next_q=[10.0, 10.0, 10.0],
        terminated=[False, True, False],
        gamma=0.5,
    )
    np.testing.assert_allclose(targets, [6.0, 1.0, 6.0])


def test_circular_angle_difference_across_pi_boundary() -> None:
    difference = angular_difference(-math.pi + 0.1, math.pi - 0.1)
    assert difference == pytest.approx(0.2)
    assert angular_difference(math.pi - 0.1, -math.pi + 0.1) == pytest.approx(-0.2)


def test_base_reward_upper_bound_matches_field_diagonal_derivation() -> None:
    bound = base_return_upper_bound(
        field_length_m=1.5,
        field_width_m=1.3,
        success_reward=10.0,
        progress_scale=1.0,
    )
    assert bound == pytest.approx(10.0 + math.hypot(1.5, 1.3))
    assert bound == pytest.approx(11.9849433241)


def test_uvf_bound_is_explicitly_conditional_on_speed_limit() -> None:
    base = 11.9849433241
    assert uvf_return_upper_bound(
        base_upper_bound=base,
        gamma=0.99,
        horizon=600,
        beta=0.01,
        relative_step_penalty=0.01,
        vmax_mps=0.5,
        assumed_speed_limit_mps=None,
    ) is None

    conditional = uvf_return_upper_bound(
        base_upper_bound=base,
        gamma=0.99,
        horizon=600,
        beta=0.01,
        relative_step_penalty=0.01,
        vmax_mps=0.5,
        assumed_speed_limit_mps=0.5,
    )
    geometric_sum = (1.0 - 0.99**600) / (1.0 - 0.99)
    assert conditional == pytest.approx(base + 0.0099 * geometric_sum)


def test_calibration_metrics_use_q_minus_return_and_count_bound_violations() -> None:
    metrics = calibration_metrics(
        predicted_q=[1.0, 3.0],
        observed_return=[0.0, 1.0],
        upper_bound=2.0,
    )
    assert metrics["bias"] == pytest.approx(1.5)
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["rmse"] == pytest.approx(math.sqrt(2.5))
    assert metrics["q_above_upper_bound_count"] == 1
    assert metrics["q_above_upper_bound_fraction"] == pytest.approx(0.5)


def test_historical_trajectory_without_states_reports_missing_coverage() -> None:
    coverage = trajectory_coverage(
        [{"episode_index": "0", "step": "0", "reward": "0", "action_angle": "1"}]
    )
    assert coverage["has_pre_action_state"] is False
    assert coverage["has_post_action_next_state"] is False
    assert coverage["has_executed_action"] is False
    assert coverage["has_legacy_action"] is True


def test_compatibility_accepts_only_same_checkpoint_policy_and_protocol() -> None:
    result = validate_calibration_compatibility(
        _checkpoint_identity(), _trajectory_identity(), _complete_coverage()
    )
    assert result.compatible
    assert result.reasons == ()


@pytest.mark.parametrize(
    ("field", "value", "reason_fragment"),
    [
        ("protocol_id", "protocol-b", "protocol_id diverge"),
        ("exploration_noise", 0.2, "trajetória usa ruído"),
        ("checkpoint_sha256", "different", "hash do checkpoint diverge"),
        ("variant", "ddpg_with_uvf_reward", "variant diverge"),
    ],
)
def test_incompatible_metadata_is_not_aggregated(
    field: str, value: object, reason_fragment: str
) -> None:
    metadata = _trajectory_identity()
    metadata[field] = value
    result = validate_calibration_compatibility(
        _checkpoint_identity(), metadata, _complete_coverage()
    )
    assert not result.compatible
    assert any(reason_fragment in reason for reason in result.reasons)


def test_missing_csv_columns_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode_index", "step"])
        writer.writeheader()
        writer.writerow({"episode_index": 0, "step": 0})
    with pytest.raises(CalibrationDataError, match="colunas mínimas"):
        load_trajectory_csv(path)


def test_synthetic_checkpoint_integrity_and_identity_are_readable(tmp_path: Path) -> None:
    config = DDPGConfig(replay_capacity=128, batch_size=8)
    agent = DDPGAgent(config, seed=17, device="cpu")
    replay = ReplayBuffer(
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        capacity=config.replay_capacity,
        seed=17,
    )
    path = tmp_path / "synthetic.pt"
    save_checkpoint(
        path,
        agent,
        replay,
        {
            "seed": 17,
            "variant": "ddpg_without_uvf_reward",
            "run_id": "synthetic-only",
            "protocol_id": "test-protocol",
            "completed_episodes": 0,
            "next_episode": 0,
            "episode_results": [],
        },
    )

    info, _payload, loaded_agent = inspect_checkpoint(path)

    assert info["integrity_verified"] is True
    assert info["seed"] == 17
    assert info["protocol_id"] == "test-protocol"
    assert info["completed_episodes"] == 0
    assert info["sha256"]
    assert loaded_agent.config == config

