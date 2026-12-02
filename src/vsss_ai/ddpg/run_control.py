"""Controle operacional de uma execução longa sem alterar sua ciência."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STOP_REQUEST_NAME = "STOP_REQUESTED"
RUNTIME_STATUS_NAME = "runtime.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        encoded = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        with temporary.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def request_safe_stop(run_directory: Path, *, requested_by: str = "user") -> Path:
    if not run_directory.is_dir():
        raise FileNotFoundError(f"diretório da execução não existe: {run_directory}")
    marker = run_directory / STOP_REQUEST_NAME
    if marker.exists():
        return marker
    _atomic_json(
        marker,
        {
            "schema_version": 1,
            "requested_utc": utc_now(),
            "requested_by": requested_by,
            "semantics": "stop at the next valid episode boundary",
        },
    )
    return marker


def acknowledge_safe_stop(marker: Path, *, completed_episodes: int) -> Path:
    acknowledged = marker.with_name(
        f"STOP_ACKNOWLEDGED_episode_{completed_episodes:04d}.json"
    )
    if marker.exists():
        os.replace(marker, acknowledged)
    return acknowledged


def write_runtime_status(run_directory: Path, **fields: Any) -> Path:
    path = run_directory / RUNTIME_STATUS_NAME
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    document = {
        **previous,
        **fields,
        "schema_version": 1,
        "updated_utc": utc_now(),
    }
    _atomic_json(path, document)
    return path


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def read_run_status(run_directory: Path) -> dict[str, Any]:
    runtime_path = run_directory / RUNTIME_STATUS_NAME
    summary_path = run_directory / "summary.json"
    runtime = (
        json.loads(runtime_path.read_text(encoding="utf-8"))
        if runtime_path.exists()
        else {}
    )
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    aggregate = summary.get("aggregate", {})
    episodes = list(summary.get("episodes", []))
    pid = int(runtime.get("pid", 0) or 0)
    sidecars: list[tuple[int, Path]] = []
    for sidecar in (run_directory / "checkpoints").glob("*.pt.sha256.json"):
        try:
            document = json.loads(sidecar.read_text(encoding="utf-8"))
            if document.get("resume_eligible"):
                sidecars.append((int(document["completed_episodes"]), sidecar))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    sidecars.sort(key=lambda item: (item[0], item[1].name))
    latest = sidecars[-1] if sidecars else None
    return {
        "run_directory": str(run_directory.resolve()),
        "pid": pid or None,
        "process_alive": process_alive(pid),
        "runtime_status": runtime.get("status", "unknown"),
        "episodes": int(aggregate.get("episodes", 0)),
        "environment_steps": int(aggregate.get("environment_steps", 0)),
        "update_steps": int(aggregate.get("update_steps", 0)),
        "successes": int(aggregate.get("successes", 0)),
        "failures": max(
            0,
            int(aggregate.get("episodes", 0)) - int(aggregate.get("successes", 0)),
        ),
        "obstacle_collisions": int(aggregate.get("obstacle_collisions", 0)),
        "wall_collisions": int(aggregate.get("wall_collisions", 0)),
        "timeouts": int(aggregate.get("timeouts", 0)),
        "return_total": float(sum(item.get("total_reward", 0.0) for item in episodes)),
        "latest_episode_return": (
            float(episodes[-1].get("total_reward", 0.0)) if episodes else None
        ),
        "latest_checkpoint_episode": latest[0] if latest else None,
        "latest_checkpoint_manifest": str(latest[1]) if latest else None,
        "stop_requested": (run_directory / STOP_REQUEST_NAME).exists(),
        "summary_status": summary.get("status"),
        "error": summary.get("error"),
        "updated_utc": runtime.get("updated_utc"),
    }
