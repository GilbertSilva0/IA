"""Coleta exata de transições sem alterar decisões ou RNG do DDPG."""

from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any, Mapping

import numpy as np
import torch

from vsss_ai.ddpg.agent import DDPGAgent

from .config import DiagnosticsConfig


DIAGNOSTICS_SCHEMA_VERSION = 2
STATE_DIMENSION = 16


class DiagnosticIntegrityError(ValueError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_commit(root: Path | None = None) -> str | None:
    directory = root or Path(__file__).resolve().parents[3]
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def repository_dirty(root: Path | None = None) -> bool | None:
    directory = root or Path(__file__).resolve().parents[3]
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def instrumentation_source_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    return {
        path.name: file_sha256(path)
        for path in sorted(directory.glob("*.py"))
    }


@dataclass(frozen=True)
class DiagnosticIdentity:
    run_id: str
    protocol_id: str
    variant: str
    training_seed: int
    collection_policy: str
    checkpoint_id: str
    checkpoint_sha256: str | None = None
    checkpoint_completed_episodes: int | None = None
    source_hashes: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "protocol_id", "variant", "collection_policy", "checkpoint_id"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} não pode ser vazio")
        if self.training_seed < 0:
            raise ValueError("training_seed deve ser não negativo")


@dataclass(frozen=True)
class ActionTrace:
    actor_action: np.ndarray
    executed_action: np.ndarray
    preclip_action: np.ndarray
    raw_exploration_noise: np.ndarray | None
    applied_action_delta: np.ndarray
    action_source: str
    noise_standard_deviation: float | None


def _clone_noise_rng(agent: DDPGAgent) -> np.random.Generator:
    clone = np.random.default_rng()
    clone.bit_generator.state = copy.deepcopy(agent.noise_rng.bit_generator.state)
    return clone


def observe_action(
    agent: DDPGAgent,
    observation: np.ndarray,
    *,
    explore: bool,
    warmup: bool = False,
) -> ActionTrace:
    """Produz a ação pelo caminho público existente e audita o mesmo sorteio.

    O clone do RNG é usado apenas para prever a amostra que o método original
    consumirá. O gerador do agente é avançado exatamente uma vez, como no caminho
    não instrumentado.
    """

    state = np.asarray(observation, dtype=np.float32)
    deterministic = agent.select_action(state, explore=False)
    if warmup:
        clone = _clone_noise_rng(agent)
        predicted = clone.uniform(
            -agent.config.action_limit,
            agent.config.action_limit,
            size=agent.config.action_dim,
        ).astype(np.float32)
        executed = agent.random_action()
        if not np.array_equal(predicted, executed):
            raise DiagnosticIntegrityError("auditoria do RNG warm-up divergiu da ação")
        return ActionTrace(
            actor_action=deterministic.copy(),
            executed_action=executed.copy(),
            preclip_action=executed.copy(),
            raw_exploration_noise=None,
            applied_action_delta=(executed - deterministic).astype(np.float32),
            action_source="warmup_uniform",
            noise_standard_deviation=None,
        )
    if explore:
        standard_deviation = agent.noise_standard_deviation()
        clone = _clone_noise_rng(agent)
        raw_noise = clone.normal(
            0.0, standard_deviation, size=agent.config.action_dim
        )
        # Preserva a promoção NumPy usada por DDPGAgent.select_action:
        # ação float32 + ruído float64, clipping e somente então cast float32.
        preclip = deterministic + raw_noise
        predicted = np.clip(
            preclip, -agent.config.action_limit, agent.config.action_limit
        ).astype(np.float32)
        executed = agent.select_action(state, explore=True)
        if not np.array_equal(predicted, executed):
            raise DiagnosticIntegrityError("auditoria do ruído divergiu da ação executada")
        return ActionTrace(
            actor_action=deterministic.copy(),
            executed_action=executed.copy(),
            preclip_action=preclip,
            raw_exploration_noise=raw_noise,
            applied_action_delta=(executed - deterministic).astype(np.float32),
            action_source="actor_gaussian",
            noise_standard_deviation=standard_deviation,
        )
    return ActionTrace(
        actor_action=deterministic.copy(),
        executed_action=deterministic.copy(),
        preclip_action=deterministic.copy(),
        raw_exploration_noise=np.zeros_like(deterministic),
        applied_action_delta=np.zeros_like(deterministic),
        action_source="actor_deterministic",
        noise_standard_deviation=0.0,
    )


def _state_columns(prefix: str) -> list[str]:
    return [f"{prefix}_{index}" for index in range(STATE_DIMENSION)]


LEGACY_TRANSITION_FIELDS = [
    "schema_version", "diagnostics_id", "run_id", "protocol_id", "variant",
    "training_seed", "checkpoint_id", "checkpoint_sha256",
    "checkpoint_completed_episodes", "episode_index", "scenario_id", "category",
    "step", "policy_environment_steps", "policy_update_steps",
    *_state_columns("state"),
    "actor_action_angle", "exploration_noise_angle_raw",
    "exploration_delta_applied", "action_preclip_angle", "executed_action_angle",
    "action_source", "noise_standard_deviation", "q_online_executed",
    "q_target_executed", "commanded_heading_angle", "heading_before_angle",
    "heading_after_angle", "heading_error", "ball_heading_before_angle",
    "uvf_heading_before_angle", "controller_forward_component",
    "controller_turn_component", "controller_speed_scale", "wheel_left",
    "wheel_right", "wheel_left_saturated", "wheel_right_saturated",
    "robot_x_before", "robot_y_before", "robot_x_after", "robot_y_after",
    "displacement_m", "movement_heading_angle", "distance_to_target_before",
    "distance_to_target_after", "minimum_obstacle_distance_before",
    "minimum_obstacle_distance_after", "wall_clearance_before_m",
    "wall_clearance_after_m", "reward", "base_reward", "uvf_reward",
    "terminated", "truncated", "termination_reason", "success", "target_contact",
    "collision", "wall_collision", "frame_step",
    *_state_columns("next_state"),
]

EXPERIMENTAL_REWARD_FIELDS = [
    "reward_profile",
    "original_total_reward", "original_base_reward", "original_uvf_reward",
    "experimental_goal_progress_reward",
    "experimental_obstacle_potential_reward", "experimental_step_reward",
    "experimental_terminal_reward",
    "experimental_previous_obstacle_distance_m",
    "experimental_current_obstacle_distance_m",
]
TRANSITION_FIELDS = [*LEGACY_TRANSITION_FIELDS, *EXPERIMENTAL_REWARD_FIELDS]


def _optional(mapping: Mapping[str, Any], name: str) -> Any:
    value = mapping.get(name)
    return "" if value is None else value


def _heading(state: np.ndarray) -> float:
    return math.atan2(float(state[2]), float(state[3]))


def _direction(y: float, x: float) -> float | None:
    if math.hypot(x, y) <= 1e-12:
        return None
    return math.atan2(y, x)


def _minimum_obstacle_distance(state: np.ndarray) -> float:
    return min(math.hypot(float(state[index]), float(state[index + 1])) for index in (10, 12, 14))


def _wall_clearance(state: np.ndarray, heading: float) -> float:
    projected = 0.0375 * (abs(math.cos(heading)) + abs(math.sin(heading)))
    return min(0.75 - abs(float(state[0])) - projected, 0.65 - abs(float(state[1])) - projected)


def _q_values(
    agent: DDPGAgent, state: np.ndarray, action: np.ndarray
) -> tuple[float, float]:
    with torch.no_grad():
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=agent.device
        ).unsqueeze(0)
        action_tensor = torch.as_tensor(
            action, dtype=torch.float32, device=agent.device
        ).unsqueeze(0)
        online = float(agent.critic(state_tensor, action_tensor).cpu().item())
        target = float(agent.critic_target(state_tensor, action_tensor).cpu().item())
    return online, target


class DiagnosticCollector:
    """Writer exclusivo de uma sessão diagnóstica versionada."""

    def __init__(
        self,
        config: DiagnosticsConfig,
        identity: DiagnosticIdentity,
        environment: Mapping[str, Any] | None = None,
    ) -> None:
        if not config.enabled or config.output_dir is None:
            raise ValueError("DiagnosticCollector exige configuração habilitada")
        if config.protocol_id != identity.protocol_id:
            raise ValueError("protocol_id da configuração diverge da identidade")
        if config.collection_policy != identity.collection_policy:
            raise ValueError("collection_policy diverge da identidade")
        self.config = config
        self.identity = identity
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.transitions_path = self.output_dir / "transitions.csv"
        self.metadata_path = self.output_dir / "trajectory_metadata.json"
        self.manifest_path = self.output_dir / "manifest.json"
        self._stream = self.transitions_path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._stream, fieldnames=TRANSITION_FIELDS)
        self._writer.writeheader()
        self._rows = 0
        self._closed = False
        deterministic = identity.collection_policy == "same_checkpoint_deterministic_actor"
        metadata = {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "diagnostics_id": config.diagnostics_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "repository_commit": repository_commit(),
            "repository_dirty": repository_dirty(),
            "instrumentation_source_hashes": instrumentation_source_hashes(),
            "run_id": identity.run_id,
            "protocol_id": identity.protocol_id,
            "variant": identity.variant,
            "training_seed": identity.training_seed,
            "checkpoint_id": identity.checkpoint_id,
            "checkpoint_sha256": identity.checkpoint_sha256,
            "after_episode": identity.checkpoint_completed_episodes,
            "state_semantics": "pre_action_state",
            "action_semantics": "executed_action",
            "continuation_policy": identity.collection_policy,
            "exploration_noise": 0.0 if deterministic else "variable",
            "collection_is_deterministic": deterministic,
            "source_hashes": dict(identity.source_hashes or {}),
            # Etapa 19A: identidade do ambiente (modelo de colisão etc.). None
            # quando o chamador é anterior à integração.
            "environment": dict(environment) if environment is not None else None,
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
        }
        self.metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @property
    def rows_written(self) -> int:
        return self._rows

    def record_transition(
        self,
        *,
        agent: DDPGAgent,
        episode_index: int,
        step: int,
        scenario_id: str,
        category: str,
        observation: np.ndarray,
        action_trace: ActionTrace,
        next_observation: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
        policy_environment_steps: int,
        policy_update_steps: int,
    ) -> None:
        if self._closed:
            raise RuntimeError("coletor já foi fechado")
        state = np.asarray(observation, dtype=np.float32)
        next_state = np.asarray(next_observation, dtype=np.float32)
        if state.shape != (STATE_DIMENSION,) or next_state.shape != (STATE_DIMENSION,):
            raise ValueError("estado diagnóstico deve ter 16 elementos")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(next_state)):
            raise ValueError("estado diagnóstico deve ser finito")
        if action_trace.executed_action.shape != (1,):
            raise ValueError("ação diagnóstica deve ter shape (1,)")
        if terminated and truncated:
            raise ValueError("transição não pode terminar e truncar simultaneamente")
        commanded = info.get("action_angle")
        if commanded is not None and not math.isclose(
            float(commanded), float(action_trace.executed_action[0]), abs_tol=1e-7
        ):
            raise DiagnosticIntegrityError("comando do ambiente diverge da ação executada")
        q_online, q_target = _q_values(agent, state, action_trace.executed_action)
        before_heading = _heading(state)
        after_heading = _heading(next_state)
        displacement_x = float(next_state[0] - state[0])
        displacement_y = float(next_state[1] - state[1])
        displacement = math.hypot(displacement_x, displacement_y)
        movement_heading = _direction(displacement_y, displacement_x)
        ball_heading = _direction(float(state[7]), float(state[6]))
        uvf_heading = _direction(float(state[9]), float(state[8]))
        raw_noise = (
            "" if action_trace.raw_exploration_noise is None
            else float(action_trace.raw_exploration_noise[0])
        )
        row: dict[str, Any] = {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "diagnostics_id": self.config.diagnostics_id,
            **asdict(self.identity),
            "source_hashes": None,
            "episode_index": episode_index,
            "scenario_id": scenario_id,
            "category": category,
            "step": step,
            "policy_environment_steps": policy_environment_steps,
            "policy_update_steps": policy_update_steps,
            "actor_action_angle": float(action_trace.actor_action[0]),
            "exploration_noise_angle_raw": raw_noise,
            "exploration_delta_applied": float(action_trace.applied_action_delta[0]),
            "action_preclip_angle": float(action_trace.preclip_action[0]),
            "executed_action_angle": float(action_trace.executed_action[0]),
            "action_source": action_trace.action_source,
            "noise_standard_deviation": (
                "" if action_trace.noise_standard_deviation is None
                else action_trace.noise_standard_deviation
            ),
            "q_online_executed": q_online,
            "q_target_executed": q_target,
            "commanded_heading_angle": _optional(info, "action_angle"),
            "heading_before_angle": before_heading,
            "heading_after_angle": after_heading,
            "heading_error": _optional(info, "heading_error"),
            "ball_heading_before_angle": "" if ball_heading is None else ball_heading,
            "uvf_heading_before_angle": "" if uvf_heading is None else uvf_heading,
            "controller_forward_component": _optional(info, "controller_forward_component"),
            "controller_turn_component": _optional(info, "controller_turn_component"),
            "controller_speed_scale": _optional(info, "controller_speed_scale"),
            "wheel_left": _optional(info, "wheel_left"),
            "wheel_right": _optional(info, "wheel_right"),
            "wheel_left_saturated": _optional(info, "wheel_left_saturated"),
            "wheel_right_saturated": _optional(info, "wheel_right_saturated"),
            "robot_x_before": float(state[0]),
            "robot_y_before": float(state[1]),
            "robot_x_after": float(next_state[0]),
            "robot_y_after": float(next_state[1]),
            "displacement_m": displacement,
            "movement_heading_angle": "" if movement_heading is None else movement_heading,
            "distance_to_target_before": math.hypot(float(state[6]), float(state[7])),
            "distance_to_target_after": math.hypot(float(next_state[6]), float(next_state[7])),
            "minimum_obstacle_distance_before": _minimum_obstacle_distance(state),
            "minimum_obstacle_distance_after": _minimum_obstacle_distance(next_state),
            "wall_clearance_before_m": _wall_clearance(state, before_heading),
            "wall_clearance_after_m": _wall_clearance(next_state, after_heading),
            "reward": float(reward),
            "base_reward": _optional(info, "base_reward"),
            "uvf_reward": _optional(info, "uvf_reward"),
            "reward_profile": _optional(info, "reward_profile"),
            "original_total_reward": _optional(info, "original_total_reward"),
            "original_base_reward": _optional(info, "original_base_reward"),
            "original_uvf_reward": _optional(info, "original_uvf_reward"),
            "experimental_goal_progress_reward": _optional(
                info, "experimental_goal_progress_reward"
            ),
            "experimental_obstacle_potential_reward": _optional(
                info, "experimental_obstacle_potential_reward"
            ),
            "experimental_step_reward": _optional(info, "experimental_step_reward"),
            "experimental_terminal_reward": _optional(
                info, "experimental_terminal_reward"
            ),
            "experimental_previous_obstacle_distance_m": _optional(
                info, "experimental_previous_obstacle_distance_m"
            ),
            "experimental_current_obstacle_distance_m": _optional(
                info, "experimental_current_obstacle_distance_m"
            ),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": _optional(info, "termination_reason"),
            "success": bool(info.get("success", False)),
            "target_contact": bool(info.get("target_contact", False)),
            "collision": bool(info.get("collision", False)),
            "wall_collision": bool(info.get("wall_collision", False)),
            "frame_step": _optional(info, "frame_step"),
        }
        for index, value in enumerate(state):
            row[f"state_{index}"] = float(value)
        for index, value in enumerate(next_state):
            row[f"next_state_{index}"] = float(value)
        filtered = {name: row.get(name, "") for name in TRANSITION_FIELDS}
        self._writer.writerow(filtered)
        self._rows += 1
        if self._rows % self.config.flush_every_steps == 0:
            self._stream.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._stream.flush()
        self._stream.close()
        self._closed = True
        manifest = {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "diagnostics_id": self.config.diagnostics_id,
            "closed_utc": datetime.now(timezone.utc).isoformat(),
            "rows": self._rows,
            "files": {
                self.transitions_path.name: {
                    "sha256": file_sha256(self.transitions_path),
                    "size_bytes": self.transitions_path.stat().st_size,
                },
                self.metadata_path.name: {
                    "sha256": file_sha256(self.metadata_path),
                    "size_bytes": self.metadata_path.stat().st_size,
                },
            },
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def __enter__(self) -> "DiagnosticCollector":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.close()
