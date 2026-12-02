from __future__ import annotations

import json
import os

from vsss_ai.ddpg.run_control import (
    acknowledge_safe_stop,
    process_alive,
    read_run_status,
    request_safe_stop,
    write_runtime_status,
)


def test_safe_stop_request_is_atomic_idempotent_and_acknowledged(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    marker = request_safe_stop(run, requested_by="test")
    assert marker.exists()
    first = marker.read_bytes()
    assert request_safe_stop(run, requested_by="ignored") == marker
    assert marker.read_bytes() == first
    acknowledged = acknowledge_safe_stop(marker, completed_episodes=17)
    assert not marker.exists()
    assert acknowledged.name == "STOP_ACKNOWLEDGED_episode_0017.json"
    assert acknowledged.exists()
    assert not list(run.glob("*.tmp"))


def test_runtime_status_reports_progress_pid_and_latest_checkpoint(tmp_path):
    run = tmp_path / "run"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    write_runtime_status(run, status="running", pid=os.getpid(), run_id="test")
    (run / "summary.json").write_text(
        json.dumps(
            {
                "status": "running",
                "episodes": [
                    {"total_reward": 1.25},
                    {"total_reward": -0.5},
                ],
                "aggregate": {
                    "episodes": 2,
                    "successes": 1,
                    "obstacle_collisions": 1,
                    "wall_collisions": 0,
                    "timeouts": 0,
                    "environment_steps": 42,
                    "update_steps": 10,
                },
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    (checkpoints / "episode_0000.pt.sha256.json").write_text(
        json.dumps({"resume_eligible": True, "completed_episodes": 0}),
        encoding="utf-8",
    )
    (checkpoints / "episode_0002.pt.sha256.json").write_text(
        json.dumps({"resume_eligible": True, "completed_episodes": 2}),
        encoding="utf-8",
    )
    status = read_run_status(run)
    assert process_alive(os.getpid())
    assert status["process_alive"]
    assert status["episodes"] == 2
    assert status["environment_steps"] == 42
    assert status["update_steps"] == 10
    assert status["successes"] == 1
    assert status["failures"] == 1
    assert status["return_total"] == 0.75
    assert status["latest_episode_return"] == -0.5
    assert status["latest_checkpoint_episode"] == 2


def test_runtime_status_write_replaces_document_without_temporary_files(tmp_path):
    run = tmp_path / "run"
    first = write_runtime_status(run, status="running", pid=123)
    second = write_runtime_status(run, status="stopped_safely", completed_episodes=4)
    assert first == second
    document = json.loads(second.read_text(encoding="utf-8"))
    assert document["status"] == "stopped_safely"
    assert document["pid"] == 123
    assert document["completed_episodes"] == 4
    assert not list(run.glob("*.tmp"))
