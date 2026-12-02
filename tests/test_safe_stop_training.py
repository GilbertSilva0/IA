from __future__ import annotations

import json
import sys

from ddpg import train
from vsss_ai.ddpg.checkpoint import read_checkpoint
from vsss_ai.ddpg.run_control import request_safe_stop
from vsss_ai.ddpg.training import EpisodeResult


class FakeTrainingEnvironment:
    def __init__(self, *, config):
        self.config = config
        self.closed = False

    def close(self):
        self.closed = True


def test_train_honors_safe_stop_at_completed_episode_boundary(tmp_path, monkeypatch):
    run = tmp_path / "stage7_base_seed0"

    def fake_train_episode(env, agent, replay, *, episode, training_seed, variant):
        agent.record_environment_step()
        request_safe_stop(run, requested_by="integration-test")
        return EpisodeResult(
            episode=episode,
            scenario_id="synthetic-boundary",
            reset_seed=10_000_000,
            total_reward=-0.01,
            steps=1,
            success=False,
            termination_reason="time_limit",
            collision=False,
            wall_collision=False,
            mean_actor_loss=None,
            mean_critic_loss=None,
            mean_q=None,
            mean_target_q=None,
            noise_start=0.5,
            noise_end=0.5,
            total_environment_steps=agent.environment_steps,
            total_update_steps=agent.update_steps,
            wall_time_s=0.01,
            base_reward_total=-0.01,
            uvf_reward_total=0.0,
        )

    monkeypatch.setattr(train, "VSSSNavigationEnv", FakeTrainingEnvironment)
    monkeypatch.setattr(train, "train_episode", fake_train_episode)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--episodes",
            "2",
            "--variant",
            "base",
            "--seed",
            "0",
            "--run-id",
            "stage7_base_seed0",
            "--output-dir",
            str(run),
            "--checkpoint-every",
            "100",
        ],
    )
    assert train.main() == 0
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "stopped_safely"
    assert summary["aggregate"]["episodes"] == 1
    assert not (run / "STOP_REQUESTED").exists()
    assert (run / "STOP_ACKNOWLEDGED_episode_0001.json").exists()
    checkpoint = run / "checkpoints" / "safe_stop_episode_0001.pt"
    payload = read_checkpoint(
        checkpoint, require_integrity=True, require_episode_boundary=True
    )
    assert payload["training_state"]["completed_episodes"] == 1
    assert payload["training_state"]["next_episode"] == 1
    assert payload["training_state"]["safe_stop_requested"]
    runtime = json.loads((run / "runtime.json").read_text(encoding="utf-8"))
    assert runtime["status"] == "stopped_safely"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--episodes",
            "3",
            "--variant",
            "base",
            "--seed",
            "0",
            "--recover",
            str(run),
            "--checkpoint-every",
            "100",
        ],
    )
    assert train.main() == 0
    resumed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert resumed["status"] == "stopped_safely"
    assert resumed["aggregate"]["episodes"] == 2
    assert [item["episode"] for item in resumed["episodes"]] == [0, 1]
    assert resumed["aggregate"]["environment_steps"] == 2
    resumed_checkpoint = run / "checkpoints" / "safe_stop_episode_0002.pt"
    resumed_payload = read_checkpoint(
        resumed_checkpoint, require_integrity=True, require_episode_boundary=True
    )
    assert resumed_payload["training_state"]["completed_episodes"] == 2
    assert len(resumed_payload["training_state"]["episode_results"]) == 2
