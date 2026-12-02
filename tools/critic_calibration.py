#!/usr/bin/env python3
"""Calibração offline do Critic e diagnóstico de trajetórias DDPG.

A ferramenta é deliberadamente conservadora: só compara ``Q(s,a)`` com retorno
Monte Carlo quando o CSV contém o estado pré-ação completo, a ação executada e
metadados que vinculam a trajetória ao mesmo checkpoint/política determinística.
Logs históricos incompletos continuam úteis para diagnóstico de navegação, mas
não são silenciosamente convertidos em observações inventadas.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from vsss_ai.ddpg.agent import DDPGAgent  # noqa: E402
from vsss_ai.ddpg.checkpoint import (  # noqa: E402
    CheckpointIntegrityError,
    integrity_path,
    read_checkpoint,
)
from vsss_ai.ddpg.config import DDPGConfig  # noqa: E402
from vsss_ai.environment_identity import checkpoint_environment_identity  # noqa: E402


CALIBRATION_SCHEMA_VERSION = 1
DEFAULT_FIELD_LENGTH_M = 1.5
DEFAULT_FIELD_WIDTH_M = 1.3
DEFAULT_ROBOT_HALF_EXTENT_M = 0.0375


class CalibrationDataError(ValueError):
    """Dados insuficientes, inválidos ou cientificamente incompatíveis."""


@dataclass(frozen=True)
class CompatibilityResult:
    compatible: bool
    reasons: tuple[str, ...]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(root: Path = ROOT) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def wrap_angle(angle: float) -> float:
    """Envolve um ângulo em ``[-pi, pi]`` sem tratar headings como lineares."""

    if not math.isfinite(angle):
        raise CalibrationDataError("ângulo deve ser finito")
    return math.atan2(math.sin(angle), math.cos(angle))


def angular_difference(first: float, second: float) -> float:
    """Diferença circular assinada ``first-second`` em radianos."""

    return wrap_angle(first - second)


def discounted_returns(
    rewards: Sequence[float],
    gamma: float,
    *,
    bootstrap_value: float | None = None,
) -> np.ndarray:
    """Retornos descontados por sufixo.

    ``bootstrap_value=None`` significa somente a soma observada até a fronteira.
    Fornecer bootstrap cria uma estimativa dependente do estimador usado nessa
    fronteira; ela não é ground truth independente.
    """

    if not 0.0 <= gamma <= 1.0:
        raise CalibrationDataError("gamma deve estar em [0, 1]")
    values = np.asarray(rewards, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise CalibrationDataError("rewards deve ser vetor não vazio e finito")
    running = 0.0 if bootstrap_value is None else float(bootstrap_value)
    if not math.isfinite(running):
        raise CalibrationDataError("bootstrap deve ser finito")
    result = np.empty_like(values)
    for index in range(values.size - 1, -1, -1):
        running = float(values[index]) + gamma * running
        result[index] = running
    return result


def bootstrap_mask(terminated: Sequence[bool | float]) -> np.ndarray:
    """Máscara Gymnasium: somente ``terminated`` remove bootstrap."""

    values = np.asarray(terminated, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isin(values, (0.0, 1.0))):
        raise CalibrationDataError("terminated deve conter apenas 0/1")
    return 1.0 - values


def one_step_td_targets(
    rewards: Sequence[float],
    next_q: Sequence[float],
    terminated: Sequence[bool | float],
    gamma: float,
) -> np.ndarray:
    """Alvo TD de um passo; não é observação independente do valor verdadeiro."""

    reward_values = np.asarray(rewards, dtype=np.float64)
    next_values = np.asarray(next_q, dtype=np.float64)
    if reward_values.shape != next_values.shape or reward_values.ndim != 1:
        raise CalibrationDataError("reward e next_q devem ter o mesmo vetor 1D")
    if not np.all(np.isfinite(reward_values)) or not np.all(np.isfinite(next_values)):
        raise CalibrationDataError("reward e next_q devem ser finitos")
    return reward_values + gamma * bootstrap_mask(terminated) * next_values


def calibration_metrics(
    predicted_q: Sequence[float],
    observed_return: Sequence[float],
    *,
    upper_bound: float | None = None,
) -> dict[str, float | int | None]:
    """Métricas com erro definido como ``Q previsto - retorno observado``."""

    predicted = np.asarray(predicted_q, dtype=np.float64)
    observed = np.asarray(observed_return, dtype=np.float64)
    if predicted.shape != observed.shape or predicted.ndim != 1 or predicted.size == 0:
        raise CalibrationDataError("Q e retorno devem ser vetores 1D não vazios iguais")
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(observed)):
        raise CalibrationDataError("Q e retorno devem ser finitos")
    if upper_bound is not None and not math.isfinite(upper_bound):
        raise CalibrationDataError("limite superior deve ser finito")
    error = predicted - observed
    return {
        "samples": int(predicted.size),
        "mean_predicted_q": float(np.mean(predicted)),
        "mean_observed_return": float(np.mean(observed)),
        "mean_error_q_minus_return": float(np.mean(error)),
        "bias": float(np.mean(error)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "median_error": float(np.median(error)),
        "q_min": float(np.min(predicted)),
        "q_max": float(np.max(predicted)),
        "return_min": float(np.min(observed)),
        "return_max": float(np.max(observed)),
        "upper_bound": upper_bound,
        "q_above_upper_bound_count": (
            int(np.sum(predicted > upper_bound)) if upper_bound is not None else None
        ),
        "q_above_upper_bound_fraction": (
            float(np.mean(predicted > upper_bound)) if upper_bound is not None else None
        ),
    }


def base_return_upper_bound(
    *,
    field_length_m: float,
    field_width_m: float,
    success_reward: float,
    progress_scale: float,
) -> float:
    """Limite conservador do retorno base positivo.

    Para ``gamma<=1``, distâncias não negativas, penalidade por passo não
    negativa e um único terminal de sucesso, o progresso descontado é no máximo
    ``progress_scale*d0``. No campo, ``d0`` é limitado pela diagonal.
    """

    values = (field_length_m, field_width_m, success_reward, progress_scale)
    if not all(math.isfinite(item) for item in values):
        raise CalibrationDataError("parâmetros do limite devem ser finitos")
    if field_length_m <= 0 or field_width_m <= 0 or progress_scale < 0:
        raise CalibrationDataError("geometria deve ser positiva e escala não negativa")
    return progress_scale * math.hypot(field_length_m, field_width_m) + max(
        0.0, success_reward
    )


def uvf_return_upper_bound(
    *,
    base_upper_bound: float,
    gamma: float,
    horizon: int,
    beta: float,
    relative_step_penalty: float,
    vmax_mps: float,
    assumed_speed_limit_mps: float | None,
) -> float | None:
    """Limite condicional para recompensa UVF.

    Sem um limite assumido para a velocidade, o shaping por produto escalar não
    tem limite superior finito derivável da implementação.
    """

    if assumed_speed_limit_mps is None:
        return None
    values = (
        base_upper_bound,
        gamma,
        beta,
        relative_step_penalty,
        vmax_mps,
        assumed_speed_limit_mps,
    )
    if not all(math.isfinite(item) for item in values):
        raise CalibrationDataError("parâmetros UVF devem ser finitos")
    if not 0.0 <= gamma <= 1.0 or horizon <= 0 or beta < 0 or vmax_mps <= 0:
        raise CalibrationDataError("parâmetros UVF inválidos")
    if relative_step_penalty < 0 or assumed_speed_limit_mps < 0:
        raise CalibrationDataError("penalidade e limite de velocidade devem ser >=0")
    maximum_step = beta * (
        assumed_speed_limit_mps / vmax_mps - relative_step_penalty
    )
    if gamma == 1.0:
        discounted_steps = float(horizon)
    else:
        discounted_steps = (1.0 - gamma**horizon) / (1.0 - gamma)
    return base_upper_bound + max(0.0, maximum_step) * discounted_steps


def parse_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0", ""):
        return False
    raise CalibrationDataError(f"{field} deve ser booleano: {value!r}")


def parse_float(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise CalibrationDataError(f"{field} não é numérico: {value!r}") from error
    if not math.isfinite(result):
        raise CalibrationDataError(f"{field} deve ser finito")
    return result


def load_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CalibrationDataError(f"JSON inválido em {path}: {error}") from error
    if not isinstance(document, dict):
        raise CalibrationDataError(f"JSON raiz deve ser objeto: {path}")
    return document


def load_trajectory_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except OSError as error:
        raise CalibrationDataError(f"não foi possível ler trajetória: {error}") from error
    if not rows:
        raise CalibrationDataError("trajetória CSV vazia")
    required = {"episode_index", "step", "reward"}
    missing = required - set(rows[0])
    if missing:
        raise CalibrationDataError(
            "trajetória sem colunas mínimas: " + ", ".join(sorted(missing))
        )
    return rows


def vector_columns(prefix: str, dimension: int) -> tuple[str, ...]:
    return tuple(f"{prefix}_{index}" for index in range(dimension))


def has_columns(rows: Sequence[Mapping[str, Any]], names: Iterable[str]) -> bool:
    if not rows:
        return False
    available = set(rows[0])
    return all(name in available for name in names)


def extract_vectors(
    rows: Sequence[Mapping[str, Any]], prefix: str, dimension: int
) -> np.ndarray:
    names = vector_columns(prefix, dimension)
    if not has_columns(rows, names):
        raise CalibrationDataError(
            f"dados não contêm vetor completo {prefix}_0..{prefix}_{dimension - 1}"
        )
    values = [
        [parse_float(row[name], field=name) for name in names]
        for row in rows
    ]
    return np.asarray(values, dtype=np.float32)


def trajectory_coverage(
    rows: Sequence[Mapping[str, Any]], state_dim: int = 16
) -> dict[str, Any]:
    available = set(rows[0]) if rows else set()
    state_names = vector_columns("state", state_dim)
    next_state_names = vector_columns("next_state", state_dim)
    return {
        "rows": len(rows),
        "columns": sorted(available),
        "has_pre_action_state": all(name in available for name in state_names),
        "has_post_action_next_state": all(
            name in available for name in next_state_names
        ),
        "has_executed_action": "executed_action_angle" in available,
        "has_actor_action": "actor_action_angle" in available,
        "has_legacy_action": "action_angle" in available,
        "has_uvf_direction": {"uvf_x", "uvf_y"}.issubset(available),
        "has_wheel_commands": {"wheel_left", "wheel_right"}.issubset(available),
        "historical_geometry_timing": (
            "post_step" if {"robot_x", "robot_y"}.issubset(available) else None
        ),
    }


def _metadata_value(document: Mapping[str, Any], name: str) -> Any:
    if name in document:
        return document[name]
    calibration = document.get("calibration_metadata")
    if isinstance(calibration, Mapping):
        return calibration.get(name)
    return None


def validate_calibration_compatibility(
    checkpoint: Mapping[str, Any],
    trajectory_metadata: Mapping[str, Any],
    coverage: Mapping[str, Any],
) -> CompatibilityResult:
    """Exige comparabilidade de estado, ação, protocolo e política futura."""

    reasons: list[str] = []
    if not coverage.get("has_pre_action_state"):
        reasons.append("estado pré-ação completo state_0..state_15 ausente")
    if not coverage.get("has_post_action_next_state"):
        reasons.append("next_state_0..next_state_15 completo ausente")
    if not coverage.get("has_executed_action"):
        reasons.append("ação executada explícita ausente")

    semantics = _metadata_value(trajectory_metadata, "state_semantics")
    if semantics != "pre_action_state":
        reasons.append("state_semantics não confirma pre_action_state")
    action_semantics = _metadata_value(trajectory_metadata, "action_semantics")
    if action_semantics != "executed_action":
        reasons.append("action_semantics não confirma executed_action")
    continuation = _metadata_value(trajectory_metadata, "continuation_policy")
    if continuation != "same_checkpoint_deterministic_actor":
        reasons.append("política de continuação não é o mesmo Actor determinístico")

    noise = _metadata_value(trajectory_metadata, "exploration_noise")
    try:
        noise_value = float(noise)
    except (TypeError, ValueError):
        reasons.append("exploration_noise ausente ou inválido")
    else:
        if noise_value != 0.0:
            reasons.append("trajetória usa ruído; retorno segue outra política")

    expected_hash = checkpoint.get("sha256")
    observed_hash = _metadata_value(trajectory_metadata, "checkpoint_sha256")
    if not expected_hash or not observed_hash:
        reasons.append("hash do checkpoint não vincula trajetória e política")
    elif str(expected_hash) != str(observed_hash):
        reasons.append("hash do checkpoint diverge")

    pairs = (
        ("variant", checkpoint.get("variant"), _metadata_value(trajectory_metadata, "variant")),
        ("seed", checkpoint.get("seed"), _metadata_value(trajectory_metadata, "training_seed")),
        (
            "protocol_id",
            checkpoint.get("protocol_id"),
            _metadata_value(trajectory_metadata, "protocol_id"),
        ),
        (
            "after_episode",
            checkpoint.get("completed_episodes"),
            _metadata_value(trajectory_metadata, "after_episode"),
        ),
    )
    for name, expected, observed in pairs:
        if expected in (None, "unknown") or observed is None:
            reasons.append(f"{name} não identificado nos dois artefatos")
        elif str(expected) != str(observed):
            reasons.append(f"{name} diverge: {expected!r} != {observed!r}")
    return CompatibilityResult(not reasons, tuple(reasons))


def _protocol_id(training_state: Mapping[str, Any]) -> str:
    direct = training_state.get("protocol_id")
    if direct:
        return str(direct)
    profile = training_state.get("experiment_profile")
    if isinstance(profile, Mapping):
        return str(profile.get("profile_id") or "unknown")
    return "unknown"


def inspect_checkpoint(
    path: Path,
    *,
    device: str = "cpu",
    allow_missing_integrity: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], DDPGAgent]:
    """Valida integridade, carrega pesos e devolve metadados sem restaurar RNG."""

    resolved = path.resolve()
    manifest = integrity_path(resolved)
    if not manifest.exists() and not allow_missing_integrity:
        raise CheckpointIntegrityError(
            f"manifesto ausente; use --allow-missing-checkpoint-integrity apenas para legado: {manifest}"
        )
    payload = read_checkpoint(
        resolved,
        device,
        require_integrity=manifest.exists(),
    )
    config = DDPGConfig.from_mapping(payload["ddpg_config"])
    state = dict(payload["training_state"])
    agent = DDPGAgent(config, seed=int(state["seed"]), device=device)
    agent.load_state_dict(payload["agent"])
    agent.actor.eval()
    agent.critic.eval()
    info = {
        "path": str(resolved),
        "sha256": file_sha256(resolved),
        "size_bytes": resolved.stat().st_size,
        "integrity_manifest": str(manifest) if manifest.exists() else None,
        "integrity_verified": manifest.exists(),
        "schema_version": int(payload["schema_version"]),
        "variant": state.get("variant"),
        "seed": int(state["seed"]),
        "run_id": state.get("run_id"),
        "protocol_id": _protocol_id(state),
        "completed_episodes": int(
            state.get("completed_episodes", state.get("next_episode", 0))
        ),
        "environment_steps": int(agent.environment_steps),
        "update_steps": int(agent.update_steps),
        "ddpg_config": asdict(config),
        # Etapa 19A: legado sem metadados é identificado como v1_legacy inferido.
        "environment_identity": checkpoint_environment_identity(state),
    }
    return info, payload, agent


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["episode_index"]), []).append(row)
    result: list[tuple[str, list[Mapping[str, Any]]]] = []
    for episode_id, items in grouped.items():
        ordered = sorted(items, key=lambda item: int(item["step"]))
        observed_steps = [int(item["step"]) for item in ordered]
        expected_steps = list(range(observed_steps[0], observed_steps[0] + len(ordered)))
        if observed_steps != expected_steps:
            raise CalibrationDataError(f"episódio {episode_id} tem passos ausentes/duplicados")
        result.append((episode_id, ordered))
    result.sort(key=lambda item: int(item[0]))
    return result


def _mean_or_none(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _max_streak(flags: Sequence[bool]) -> int:
    maximum = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        maximum = max(maximum, current)
    return maximum


def analyze_trajectory(
    rows: Sequence[Mapping[str, Any]],
    *,
    gamma: float,
    field_length_m: float = DEFAULT_FIELD_LENGTH_M,
    field_width_m: float = DEFAULT_FIELD_WIDTH_M,
    robot_half_extent_m: float = DEFAULT_ROBOT_HALF_EXTENT_M,
) -> dict[str, Any]:
    """Diagnóstico geométrico sem reconstruir estado ausente."""

    episode_metrics: list[dict[str, Any]] = []
    for episode_id, episode_rows in _group_rows(rows):
        rewards = [parse_float(row["reward"], field="reward") for row in episode_rows]
        final = episode_rows[-1]
        terminated = parse_bool(final.get("terminated", False), field="terminated")
        truncated = parse_bool(final.get("truncated", False), field="truncated")
        if terminated and truncated:
            raise CalibrationDataError(f"episódio {episode_id} termina e trunca simultaneamente")
        return_kind = (
            "complete_trajectory_sample"
            if terminated
            else "partial_until_truncation"
            if truncated
            else "incomplete"
        )

        distances = (
            [parse_float(row["distance_to_target"], field="distance_to_target") for row in episode_rows]
            if "distance_to_target" in episode_rows[0]
            else []
        )
        positions = (
            [
                (
                    parse_float(row["robot_x"], field="robot_x"),
                    parse_float(row["robot_y"], field="robot_y"),
                )
                for row in episode_rows
            ]
            if {"robot_x", "robot_y"}.issubset(episode_rows[0])
            else []
        )
        displacements = [
            math.dist(positions[index - 1], positions[index])
            for index in range(1, len(positions))
        ]

        action_name = (
            "executed_action_angle"
            if "executed_action_angle" in episode_rows[0]
            else "action_angle"
            if "action_angle" in episode_rows[0]
            else None
        )
        actions = (
            [parse_float(row[action_name], field=action_name) for row in episode_rows]
            if action_name
            else []
        )
        action_deltas = [
            angular_difference(actions[index], actions[index - 1])
            for index in range(1, len(actions))
        ]
        alternating = [
            action_deltas[index] * action_deltas[index - 1] < 0.0
            and abs(action_deltas[index]) >= 0.25
            and abs(action_deltas[index - 1]) >= 0.25
            for index in range(1, len(action_deltas))
        ]

        actor_ball_errors: list[float] = []
        actor_uvf_errors: list[float] = []
        wall_clearances: list[float] = []
        for index, row in enumerate(episode_rows):
            if actions and positions and {"target_x", "target_y"}.issubset(row):
                target_angle = math.atan2(
                    parse_float(row["target_y"], field="target_y") - positions[index][1],
                    parse_float(row["target_x"], field="target_x") - positions[index][0],
                )
                actor_ball_errors.append(
                    abs(angular_difference(actions[index], target_angle))
                )
            if actions and {"uvf_x", "uvf_y"}.issubset(row):
                uvf_angle = math.atan2(
                    parse_float(row["uvf_y"], field="uvf_y"),
                    parse_float(row["uvf_x"], field="uvf_x"),
                )
                actor_uvf_errors.append(abs(angular_difference(actions[index], uvf_angle)))
            if positions:
                orientation = (
                    parse_float(row["robot_orientation"], field="robot_orientation")
                    if "robot_orientation" in row
                    else 0.0
                )
                projected = robot_half_extent_m * (
                    abs(math.cos(orientation)) + abs(math.sin(orientation))
                )
                wall_clearances.append(
                    min(
                        field_length_m / 2.0 - abs(positions[index][0]) - projected,
                        field_width_m / 2.0 - abs(positions[index][1]) - projected,
                    )
                )

        progress_flags = [
            distances[index - 1] - distances[index] <= 0.0005
            for index in range(1, len(distances))
        ]
        minimum_distance = min(distances) if distances else None
        closest_index = distances.index(minimum_distance) if distances else None
        metric = {
            "episode_index": int(episode_id),
            "scenario_id": final.get("scenario_id"),
            "category": final.get("category"),
            "steps": len(episode_rows),
            "termination_reason": final.get("termination_reason") or "incomplete",
            "terminated": terminated,
            "truncated": truncated,
            "observed_return_kind": return_kind,
            "observed_discounted_return_start": float(
                discounted_returns(rewards, gamma)[0]
            ),
            "minimum_distance_m": minimum_distance,
            "final_distance_m": distances[-1] if distances else None,
            "logged_initial_distance_m": distances[0] if distances else None,
            "retreat_after_closest_m": (
                distances[-1] - minimum_distance if distances else None
            ),
            "closest_step_in_logged_rows": (
                int(episode_rows[closest_index]["step"])
                if closest_index is not None
                else None
            ),
            "steps_within_20cm": (
                sum(distance <= 0.20 for distance in distances) if distances else None
            ),
            "steps_within_10cm": (
                sum(distance <= 0.10 for distance in distances) if distances else None
            ),
            "path_length_m": sum(displacements) if displacements else None,
            "net_displacement_m": (
                math.dist(positions[0], positions[-1]) if len(positions) >= 2 else None
            ),
            "stagnant_displacement_fraction_lt_1mm": (
                float(np.mean(np.asarray(displacements) < 0.001))
                if displacements
                else None
            ),
            "max_no_progress_streak_steps": (
                _max_streak(progress_flags) if progress_flags else None
            ),
            "mean_abs_action_change_rad": (
                _mean_or_none([abs(value) for value in action_deltas])
            ),
            "alternating_action_fraction": _mean_or_none(
                [float(flag) for flag in alternating]
            ),
            "mean_abs_action_ball_error_post_step_rad": _mean_or_none(
                actor_ball_errors
            ),
            "mean_abs_action_uvf_error_post_step_rad": _mean_or_none(
                actor_uvf_errors
            ),
            "minimum_wall_clearance_m": min(wall_clearances) if wall_clearances else None,
            "near_wall_steps_clearance_le_5cm": (
                sum(value <= 0.05 for value in wall_clearances)
                if wall_clearances
                else None
            ),
            "action_source": action_name,
            "geometry_timing": "post_step; action was selected from previous state in historical evaluator",
        }
        episode_metrics.append(metric)

    numeric_names = (
        "observed_discounted_return_start",
        "minimum_distance_m",
        "retreat_after_closest_m",
        "stagnant_displacement_fraction_lt_1mm",
        "max_no_progress_streak_steps",
        "mean_abs_action_change_rad",
        "alternating_action_fraction",
        "mean_abs_action_ball_error_post_step_rad",
        "mean_abs_action_uvf_error_post_step_rad",
        "minimum_wall_clearance_m",
    )
    aggregate: dict[str, Any] = {
        "episodes": len(episode_metrics),
        "terminated_episodes": sum(item["terminated"] for item in episode_metrics),
        "truncated_episodes": sum(item["truncated"] for item in episode_metrics),
        "episodes_within_20cm": sum(
            item["minimum_distance_m"] is not None and item["minimum_distance_m"] <= 0.20
            for item in episode_metrics
        ),
        "episodes_within_10cm": sum(
            item["minimum_distance_m"] is not None and item["minimum_distance_m"] <= 0.10
            for item in episode_metrics
        ),
        "termination_reasons": {},
    }
    for item in episode_metrics:
        reason = str(item["termination_reason"])
        aggregate["termination_reasons"][reason] = (
            aggregate["termination_reasons"].get(reason, 0) + 1
        )
    for name in numeric_names:
        values = [float(item[name]) for item in episode_metrics if item[name] is not None]
        aggregate[f"mean_{name}"] = _mean_or_none(values)
        aggregate[f"min_{name}"] = min(values) if values else None
        aggregate[f"max_{name}"] = max(values) if values else None
    return {"aggregate": aggregate, "episodes": episode_metrics}


def _pearson_or_none(first: Sequence[float], second: Sequence[float]) -> float | None:
    if len(first) < 2 or len(second) != len(first):
        return None
    if np.std(first) == 0.0 or np.std(second) == 0.0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def analyze_training_summary(
    document: Mapping[str, Any],
    *,
    upper_bound: float | None,
    block_size: int = 100,
) -> dict[str, Any]:
    episodes = document.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise CalibrationDataError("summary não contém episódios")
    blocks: list[dict[str, Any]] = []
    for start in range(0, len(episodes), block_size):
        subset = episodes[start : start + block_size]
        q_values = [float(item["mean_q"]) for item in subset if item.get("mean_q") is not None]
        returns = [float(item["total_reward"]) for item in subset]
        blocks.append(
            {
                "episode_start": start,
                "episode_end": start + len(subset) - 1,
                "episodes": len(subset),
                "mean_q": _mean_or_none(q_values),
                "max_mean_q": max(q_values) if q_values else None,
                "mean_return": float(np.mean(returns)),
                "success_rate": float(np.mean([bool(item["success"]) for item in subset])),
                "timeout_rate": float(
                    np.mean([item["termination_reason"] == "time_limit" for item in subset])
                ),
            }
        )
    all_q = [float(item["mean_q"]) for item in episodes if item.get("mean_q") is not None]
    all_returns = [float(item["total_reward"]) for item in episodes if item.get("mean_q") is not None]
    all_success = [float(bool(item["success"])) for item in episodes if item.get("mean_q") is not None]
    return {
        "identity": {
            "schema_version": document.get("schema_version"),
            "variant": document.get("variant"),
            "run_id": document.get("run_id"),
            "seed": document.get("seed"),
            "status": document.get("status"),
        },
        "episodes": len(episodes),
        "q_samples": len(all_q),
        "mean_q": _mean_or_none(all_q),
        "max_mean_q": max(all_q) if all_q else None,
        "mean_return": float(np.mean(all_returns)),
        "upper_bound": upper_bound,
        "q_above_upper_bound_count": (
            sum(value > upper_bound for value in all_q)
            if upper_bound is not None
            else None
        ),
        "q_above_upper_bound_fraction": (
            float(np.mean(np.asarray(all_q) > upper_bound))
            if upper_bound is not None and all_q
            else None
        ),
        "correlation_episode_mean_q_vs_return": _pearson_or_none(all_q, all_returns),
        "correlation_episode_mean_q_vs_success": _pearson_or_none(all_q, all_success),
        "blocks": blocks,
        "raw_mean_q": all_q,
        "raw_returns": all_returns,
    }


def _critic_values(agent: DDPGAgent, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
        action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=agent.device)
        return agent.critic(state_tensor, action_tensor).cpu().numpy().reshape(-1)


def _boundary_value(agent: DDPGAgent, state: np.ndarray) -> float:
    with torch.no_grad():
        tensor = torch.as_tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
        action = agent.actor(tensor)
        return float(agent.critic(tensor, action).cpu().item())


def compute_exact_calibration(
    agent: DDPGAgent,
    rows: Sequence[Mapping[str, Any]],
    *,
    gamma: float,
    upper_bound: float | None,
) -> dict[str, Any]:
    """Compara Q e retornos somente após validação externa de compatibilidade."""

    states = extract_vectors(rows, "state", agent.config.state_dim)
    next_states = extract_vectors(rows, "next_state", agent.config.state_dim)
    actions = np.asarray(
        [
            [parse_float(row["executed_action_angle"], field="executed_action_angle")]
            for row in rows
        ],
        dtype=np.float32,
    )
    predicted = _critic_values(agent, states, actions)
    index_by_identity = {id(row): index for index, row in enumerate(rows)}
    complete_indices: list[int] = []
    complete_returns: list[float] = []
    truncated_indices: list[int] = []
    truncated_partial: list[float] = []
    truncated_bootstrapped: list[float] = []
    for _, episode_rows in _group_rows(rows):
        rewards = [parse_float(row["reward"], field="reward") for row in episode_rows]
        final = episode_rows[-1]
        terminated = parse_bool(final.get("terminated", False), field="terminated")
        truncated = parse_bool(final.get("truncated", False), field="truncated")
        partial = discounted_returns(rewards, gamma)
        episode_indices = [index_by_identity[id(row)] for row in episode_rows]
        if terminated:
            complete_indices.extend(episode_indices)
            complete_returns.extend(partial.tolist())
        elif truncated:
            continuation = _boundary_value(agent, next_states[episode_indices[-1]])
            bootstrapped = discounted_returns(
                rewards, gamma, bootstrap_value=continuation
            )
            truncated_indices.extend(episode_indices)
            truncated_partial.extend(partial.tolist())
            truncated_bootstrapped.extend(bootstrapped.tolist())

    result: dict[str, Any] = {
        "q_distribution": {
            "samples": int(predicted.size),
            "mean": float(np.mean(predicted)),
            "minimum": float(np.min(predicted)),
            "maximum": float(np.max(predicted)),
        },
        "complete_trajectory_calibration": None,
        "truncated_partial_comparison": None,
        "truncated_bootstrapped_comparison": None,
        "notes": [
            "Retornos completos são amostras, não o valor esperado verdadeiro.",
            "Comparação truncada com bootstrap depende do próprio estimador e não é validação independente.",
        ],
    }
    if complete_indices:
        result["complete_trajectory_calibration"] = calibration_metrics(
            predicted[complete_indices], complete_returns, upper_bound=upper_bound
        )
    if truncated_indices:
        result["truncated_partial_comparison"] = calibration_metrics(
            predicted[truncated_indices], truncated_partial, upper_bound=upper_bound
        )
        result["truncated_bootstrapped_comparison"] = calibration_metrics(
            predicted[truncated_indices],
            truncated_bootstrapped,
            upper_bound=upper_bound,
        )
    result["_plot_predicted_q"] = predicted.tolist()
    result["_plot_complete_indices"] = complete_indices
    result["_plot_complete_returns"] = complete_returns
    return result


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_training(
    summary: Mapping[str, Any], output_dir: Path, label: str
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generated: list[str] = []
    blocks = summary["blocks"]
    x = [item["episode_end"] + 1 for item in blocks]
    q = [item["mean_q"] for item in blocks]
    success = [100.0 * item["success_rate"] for item in blocks]
    returns = [item["mean_return"] for item in blocks]

    figure, first = plt.subplots(figsize=(9, 5))
    second = first.twinx()
    first.plot(x, q, marker="o", color="tab:red", label="Q médio")
    second.plot(x, success, marker="s", color="tab:blue", label="sucesso (%)")
    first.set_xlabel("episódio final do bloco")
    first.set_ylabel("Q médio do batch", color="tab:red")
    second.set_ylabel("sucesso de treino (%)", color="tab:blue")
    first.grid(alpha=0.25)
    first.set_title(f"Q versus desempenho — blocos de 100\n{label}")
    path = output_dir / "historical_q_vs_success.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    generated.append(str(path))

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(x, q, marker="o", label="Q médio")
    axis.plot(x, returns, marker="s", label="retorno médio")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("episódio final do bloco")
    axis.set_title(f"Evolução de Q e retorno — blocos de 100\n{label}")
    axis.grid(alpha=0.25)
    axis.legend()
    path = output_dir / "historical_q_vs_return.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    generated.append(str(path))

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(summary["raw_mean_q"], bins=40, color="tab:red", alpha=0.8)
    if summary.get("upper_bound") is not None:
        axis.axvline(
            summary["upper_bound"],
            color="black",
            linestyle="--",
            label=f"limite={summary['upper_bound']:.3f}",
        )
        axis.legend()
    axis.set_xlabel("mean Q por episódio")
    axis.set_ylabel("episódios")
    axis.set_title(
        f"Distribuição histórica de Q — n={summary['q_samples']}\n{label}"
    )
    axis.grid(alpha=0.2)
    path = output_dir / "historical_q_distribution.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    generated.append(str(path))
    return generated


def _plot_trajectory(
    analysis: Mapping[str, Any], output_dir: Path, label: str
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = analysis["episodes"]
    x = [item["episode_index"] for item in episodes]
    minimum = [item["minimum_distance_m"] for item in episodes]
    stagnant = [item["stagnant_displacement_fraction_lt_1mm"] for item in episodes]
    action_error = [item["mean_abs_action_ball_error_post_step_rad"] for item in episodes]
    generated: list[str] = []

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(x, minimum, color="tab:green")
    axis.axhline(0.20, color="tab:orange", linestyle="--", label="20 cm")
    axis.axhline(0.10, color="tab:red", linestyle="--", label="10 cm")
    axis.set_xlabel("episódio de avaliação")
    axis.set_ylabel("distância mínima (m)")
    axis.set_title(f"Distância mínima até a bola — n={len(episodes)}\n{label}")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "trajectory_minimum_distance.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    generated.append(str(path))

    if all(value is not None for value in stagnant) and all(
        value is not None for value in action_error
    ):
        figure, first = plt.subplots(figsize=(9, 5))
        second = first.twinx()
        first.bar(x, [100.0 * value for value in stagnant], color="tab:gray", alpha=0.7)
        second.plot(x, action_error, color="tab:purple", marker="o")
        first.set_xlabel("episódio de avaliação")
        first.set_ylabel("deslocamentos <1 mm (%)")
        second.set_ylabel("erro ação–bola pós-passo (rad)")
        first.set_title(f"Estagnação e direção — n={len(episodes)}\n{label}")
        first.grid(axis="y", alpha=0.25)
        path = output_dir / "trajectory_stagnation_and_heading.png"
        figure.tight_layout()
        figure.savefig(path, dpi=180)
        plt.close(figure)
        generated.append(str(path))
    return generated


def _plot_calibration(
    calibration: Mapping[str, Any], output_dir: Path, label: str
) -> list[str]:
    indices = calibration.get("_plot_complete_indices", [])
    if not indices:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predicted = np.asarray(calibration["_plot_predicted_q"])[indices]
    observed = np.asarray(calibration["_plot_complete_returns"])
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(observed, predicted, s=12, alpha=0.6)
    low = float(min(np.min(observed), np.min(predicted)))
    high = float(max(np.max(observed), np.max(predicted)))
    axis.plot([low, high], [low, high], color="black", linestyle="--", label="Q=retorno")
    axis.set_xlabel("retorno Monte Carlo observado")
    axis.set_ylabel("Q(s,a) previsto")
    axis.set_title(
        f"Calibração em trajetórias terminadas — n={len(indices)}\n{label}"
    )
    axis.legend()
    axis.grid(alpha=0.25)
    path = output_dir / "q_vs_observed_return.png"
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return [str(path)]


def _clean_private_plot_fields(document: dict[str, Any]) -> None:
    calibration = document.get("calibration")
    if isinstance(calibration, dict):
        for name in list(calibration):
            if name.startswith("_plot_"):
                del calibration[name]
    historical = document.get("historical_training")
    if isinstance(historical, dict):
        historical.pop("raw_mean_q", None)
        historical.pop("raw_returns", None)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibração offline do Critic e diagnóstico de trajetórias"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--trajectory-metadata", type=Path)
    parser.add_argument("--training-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-missing-checkpoint-integrity", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not any((args.checkpoint, args.trajectory, args.training_summary)):
        parser.error("forneça checkpoint, trajetória e/ou summary")

    output_dir = args.output_dir.resolve()
    report_path = output_dir / "critic_calibration_report.json"
    if report_path.exists() and not args.overwrite:
        raise SystemExit(f"saída já existe; use --overwrite: {report_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_info: dict[str, Any] | None = None
    agent: DDPGAgent | None = None
    if args.checkpoint:
        checkpoint_info, _payload, agent = inspect_checkpoint(
            args.checkpoint,
            device=args.device,
            allow_missing_integrity=args.allow_missing_checkpoint_integrity,
        )

    summary_document: dict[str, Any] | None = None
    reward_config: dict[str, Any] = {}
    gamma = agent.config.gamma if agent else 0.99
    if args.training_summary:
        summary_document = load_json(args.training_summary.resolve())
        reward = summary_document.get("reward_config")
        if isinstance(reward, dict):
            reward_config = reward
        ddpg = summary_document.get("ddpg_config")
        if isinstance(ddpg, dict) and "gamma" in ddpg:
            gamma = float(ddpg["gamma"])

    success_reward = float(reward_config.get("success_reward", 10.0))
    progress_scale = float(reward_config.get("progress_scale", 1.0))
    base_bound = base_return_upper_bound(
        field_length_m=DEFAULT_FIELD_LENGTH_M,
        field_width_m=DEFAULT_FIELD_WIDTH_M,
        success_reward=success_reward,
        progress_scale=progress_scale,
    )
    use_uvf_reward = bool(
        (summary_document or {}).get("use_uvf_reward", False)
        or (checkpoint_info or {}).get("variant") == "ddpg_with_uvf_reward"
    )
    beta = float(reward_config.get("uvf_beta", 0.01))
    relative_penalty = float(reward_config.get("uvf_relative_step_penalty", 0.01))
    vmax = float(reward_config.get("vmax_mps", 0.5))
    conditional_uvf_bound = uvf_return_upper_bound(
        base_upper_bound=base_bound,
        gamma=gamma,
        horizon=(agent.config.max_episode_steps if agent else 600),
        beta=beta,
        relative_step_penalty=relative_penalty,
        vmax_mps=vmax,
        assumed_speed_limit_mps=vmax,
    )
    active_bound = conditional_uvf_bound if use_uvf_reward else base_bound

    report: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git_head(),
        "methodology": {
            "error_definition": "predicted_Q_minus_observed_return",
            "timeout_semantics": "truncated_preserves_bootstrap",
            "td_target_is_independent_ground_truth": False,
            "observed_returns_are_samples_not_expected_values": True,
            "cross_policy_comparison_forbidden": True,
        },
        "inputs": {},
        "checkpoint": checkpoint_info,
        "theoretical_bounds": {
            "base_upper_bound": base_bound,
            "derivation": "progress_scale*hypot(field_length,field_width)+max(0,success_reward)",
            "units": "discounted return",
            "uvf_upper_bound_without_speed_assumption": None,
            "uvf_conditional_upper_bound_assuming_speed_le_vmax": conditional_uvf_bound,
            "active_comparison_bound": active_bound,
            "active_bound_is_conditional": use_uvf_reward,
        },
        "historical_training": None,
        "trajectory": None,
        "calibration": {
            "status": "unavailable",
            "reasons": ["checkpoint e trajetória compatível não fornecidos"],
        },
        "generated_files": [],
    }

    if args.training_summary and summary_document is not None:
        summary_path = args.training_summary.resolve()
        report["inputs"]["training_summary"] = {
            "path": str(summary_path),
            "sha256": file_sha256(summary_path),
        }
        historical = analyze_training_summary(
            summary_document, upper_bound=active_bound
        )
        report["historical_training"] = historical
        phase_path = output_dir / "training_phase_metrics.csv"
        _write_csv(phase_path, historical["blocks"])
        report["generated_files"].append(str(phase_path))
        if not args.no_plots:
            label = (
                f"{historical['identity']['run_id']} | "
                f"{historical['identity']['variant']} | seed={historical['identity']['seed']}"
            )
            report["generated_files"].extend(
                _plot_training(historical, output_dir, label)
            )

    rows: list[dict[str, str]] | None = None
    metadata: dict[str, Any] = {}
    if args.trajectory:
        trajectory_path = args.trajectory.resolve()
        rows = load_trajectory_csv(trajectory_path)
        report["inputs"]["trajectory"] = {
            "path": str(trajectory_path),
            "sha256": file_sha256(trajectory_path),
        }
        metadata_path = args.trajectory_metadata
        if metadata_path is None:
            candidate = trajectory_path.with_suffix(".json")
            metadata_path = candidate if candidate.exists() else None
        if metadata_path is not None:
            metadata_path = metadata_path.resolve()
            metadata = load_json(metadata_path)
            report["inputs"]["trajectory_metadata"] = {
                "path": str(metadata_path),
                "sha256": file_sha256(metadata_path),
            }
        coverage = trajectory_coverage(
            rows, agent.config.state_dim if agent else 16
        )
        analysis = analyze_trajectory(rows, gamma=gamma)
        report["trajectory"] = {
            "metadata": metadata,
            "coverage": coverage,
            "analysis": analysis,
            "limitations": [
                "Geometria histórica é pós-passo, enquanto action_angle foi escolhido no estado anterior.",
                "Erro ação–bola/UVF histórico é diagnóstico aproximado, não par exato s_t,a_t.",
                "Retorno em timeout é somente soma observada até truncamento, não ground truth de Q.",
            ],
        }
        episode_path = output_dir / "trajectory_episode_metrics.csv"
        _write_csv(episode_path, analysis["episodes"])
        report["generated_files"].append(str(episode_path))
        if not args.no_plots:
            label = "trajetória histórica"
            if metadata:
                label = (
                    f"{metadata.get('variant', 'variant?')} | "
                    f"checkpoint={metadata.get('after_episode', '?')}"
                )
            report["generated_files"].extend(
                _plot_trajectory(analysis, output_dir, label)
            )

        if checkpoint_info and agent:
            compatibility = validate_calibration_compatibility(
                checkpoint_info, metadata, coverage
            )
            if compatibility.compatible:
                exact = compute_exact_calibration(
                    agent,
                    rows,
                    gamma=gamma,
                    upper_bound=active_bound,
                )
                report["calibration"] = {
                    "status": "available",
                    "compatibility": asdict(compatibility),
                    **exact,
                }
                if not args.no_plots:
                    report["generated_files"].extend(
                        _plot_calibration(
                            report["calibration"],
                            output_dir,
                            f"{checkpoint_info['run_id']} | {checkpoint_info['variant']} | seed={checkpoint_info['seed']}",
                        )
                    )
            else:
                report["calibration"] = {
                    "status": "unavailable",
                    "compatibility": asdict(compatibility),
                    "reasons": list(compatibility.reasons),
                }

    _clean_private_plot_fields(report)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "calibration_status": report["calibration"]["status"],
        "generated_files": len(report["generated_files"]),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
