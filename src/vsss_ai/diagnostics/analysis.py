"""Análise offline de transições instrumentadas."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .collector import (
    DIAGNOSTICS_SCHEMA_VERSION,
    LEGACY_TRANSITION_FIELDS,
    TRANSITION_FIELDS,
    file_sha256,
)


class DiagnosticDataError(ValueError):
    pass


def angular_difference(first: float, second: float) -> float:
    values = (first, second)
    if not all(math.isfinite(value) for value in values):
        raise DiagnosticDataError("ângulos devem ser finitos")
    return math.atan2(math.sin(first - second), math.cos(first - second))


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0", ""):
        return False
    raise DiagnosticDataError(f"{name} não é booleano: {value!r}")


def _number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise DiagnosticDataError(f"{name} não é numérico: {value!r}") from error
    if not math.isfinite(result):
        raise DiagnosticDataError(f"{name} deve ser finito")
    return result


def _optional_number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return _number(value, "valor opcional")


def load_instrumented_run(
    directory: str | Path,
) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    root = Path(directory).resolve()
    transition_path = root / "transitions.csv"
    metadata_path = root / "trajectory_metadata.json"
    manifest_path = root / "manifest.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DiagnosticDataError(f"metadados diagnósticos inválidos: {error}") from error
    for path in (transition_path, metadata_path):
        entry = manifest.get("files", {}).get(path.name)
        if not isinstance(entry, Mapping):
            raise DiagnosticDataError(f"manifesto não contém {path.name}")
        if int(entry.get("size_bytes", -1)) != path.stat().st_size:
            raise DiagnosticDataError(f"tamanho diverge para {path.name}")
        if str(entry.get("sha256")) != file_sha256(path):
            raise DiagnosticDataError(f"SHA-256 diverge para {path.name}")
    with transition_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != int(manifest.get("rows", -1)):
        raise DiagnosticDataError("quantidade de linhas diverge do manifesto")
    schema_version = int(metadata.get("schema_version", -1))
    if schema_version not in (1, DIAGNOSTICS_SCHEMA_VERSION):
        raise DiagnosticDataError("schema de metadados incompatível")
    required_fields = (
        LEGACY_TRANSITION_FIELDS if schema_version == 1 else TRANSITION_FIELDS
    )
    if rows:
        missing = set(required_fields) - set(rows[0])
        if missing:
            raise DiagnosticDataError(
                "schema incompleto: " + ", ".join(sorted(missing))
            )
        identities = {
            (
                row["run_id"], row["protocol_id"], row["variant"],
                row["training_seed"], row["checkpoint_id"], row["checkpoint_sha256"],
            )
            for row in rows
        }
        if len(identities) != 1:
            raise DiagnosticDataError("arquivo mistura identidades incompatíveis")
    return rows, metadata, manifest


def _groups(rows: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["episode_index"]), []).append(row)
    result: list[list[Mapping[str, Any]]] = []
    for episode_id, items in grouped.items():
        ordered = sorted(items, key=lambda item: int(item["step"]))
        steps = [int(item["step"]) for item in ordered]
        if steps != list(range(steps[0], steps[0] + len(steps))):
            raise DiagnosticDataError(f"episódio {episode_id} tem passos descontínuos")
        result.append(ordered)
    result.sort(key=lambda items: int(items[0]["episode_index"]))
    return result


def _max_streak(values: Sequence[bool]) -> int:
    maximum = current = 0
    for value in values:
        current = current + 1 if value else 0
        maximum = max(maximum, current)
    return maximum


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def distance_band(distance_m: float) -> str:
    if distance_m < 0:
        raise DiagnosticDataError("distância não pode ser negativa")
    if distance_m < 0.10:
        return "lt_10cm"
    if distance_m < 0.20:
        return "10_to_20cm"
    if distance_m <= 0.50:
        return "20_to_50cm"
    return "gt_50cm"


def _oriented_toward_wall(row: Mapping[str, Any], threshold_m: float = 0.10) -> bool:
    x = _number(row["robot_x_before"], "robot_x_before")
    y = _number(row["robot_y_before"], "robot_y_before")
    heading = _number(row["executed_action_angle"], "executed_action_angle")
    direction_x, direction_y = math.cos(heading), math.sin(heading)
    return (
        (0.75 - x <= threshold_m and direction_x > 0.5)
        or (0.75 + x <= threshold_m and direction_x < -0.5)
        or (0.65 - y <= threshold_m and direction_y > 0.5)
        or (0.65 + y <= threshold_m and direction_y < -0.5)
    )


def analyze_transitions(
    rows: Sequence[Mapping[str, Any]], *, upper_bound: float | None = None
) -> dict[str, Any]:
    if not rows:
        return {"aggregate": {"episodes": 0, "transitions": 0}, "episodes": []}
    episode_results: list[dict[str, Any]] = []
    all_actor_ball: list[float] = []
    all_actor_uvf: list[float] = []
    all_oscillation: list[float] = []
    all_q_online = [_number(row["q_online_executed"], "q_online_executed") for row in rows]
    all_q_target = [_number(row["q_target_executed"], "q_target_executed") for row in rows]
    band_events: dict[str, dict[str, int]] = {
        name: {"steps": 0, "collisions": 0, "timeouts": 0, "contacts": 0}
        for name in ("gt_50cm", "20_to_50cm", "10_to_20cm", "lt_10cm")
    }
    for episode_rows in _groups(rows):
        distances_before = [
            _number(row["distance_to_target_before"], "distance_to_target_before")
            for row in episode_rows
        ]
        distances_after = [
            _number(row["distance_to_target_after"], "distance_to_target_after")
            for row in episode_rows
        ]
        distances = [distances_before[0], *distances_after]
        actor_actions = [
            _number(row["actor_action_angle"], "actor_action_angle")
            for row in episode_rows
        ]
        executed = [
            _number(row["executed_action_angle"], "executed_action_angle")
            for row in episode_rows
        ]
        actor_ball = [
            abs(
                angular_difference(
                    actor,
                    _number(row["ball_heading_before_angle"], "ball_heading_before_angle"),
                )
            )
            for actor, row in zip(actor_actions, episode_rows, strict=True)
            if row["ball_heading_before_angle"] != ""
        ]
        actor_uvf = [
            abs(
                angular_difference(
                    actor,
                    _number(row["uvf_heading_before_angle"], "uvf_heading_before_angle"),
                )
            )
            for actor, row in zip(actor_actions, episode_rows, strict=True)
            if row["uvf_heading_before_angle"] != ""
        ]
        changes = [
            angular_difference(executed[index], executed[index - 1])
            for index in range(1, len(executed))
        ]
        alternating = [
            changes[index] * changes[index - 1] < 0
            and abs(changes[index]) >= 0.25
            and abs(changes[index - 1]) >= 0.25
            for index in range(1, len(changes))
        ]
        displacements = [
            _number(row["displacement_m"], "displacement_m") for row in episode_rows
        ]
        best = distances[0]
        no_new_minimum: list[bool] = []
        for distance in distances_after:
            improved = distance < best - 0.0005
            no_new_minimum.append(not improved)
            best = min(best, distance)
        final = episode_rows[-1]
        final_reason = str(final["termination_reason"] or "incomplete")
        path_length = float(sum(displacements))
        net_displacement = math.hypot(
            _number(final["robot_x_after"], "robot_x_after")
            - _number(episode_rows[0]["robot_x_before"], "robot_x_before"),
            _number(final["robot_y_after"], "robot_y_after")
            - _number(episode_rows[0]["robot_y_before"], "robot_y_before"),
        )
        ineffective = [
            forward > 1.0 and displacement < 0.001
            for row, displacement in zip(episode_rows, displacements, strict=True)
            if (forward := _optional_number(row["controller_forward_component"]))
            is not None
        ]
        stopped_for_misalignment = [
            abs(heading_error) >= math.pi / 2 and abs(forward) <= 1e-9
            for row in episode_rows
            if (heading_error := _optional_number(row["heading_error"])) is not None
            and (forward := _optional_number(row["controller_forward_component"]))
            is not None
        ]
        wheel_means = [
            (left + right) / 2.0
            for left, right in (
                (
                    _optional_number(row["wheel_left"]),
                    _optional_number(row["wheel_right"]),
                )
                for row in episode_rows
            )
            if left is not None and right is not None
        ]
        reversals = sum(
            wheel_means[index] * wheel_means[index - 1] < 0
            for index in range(1, len(wheel_means))
        )
        near_wall = [
            _number(row["wall_clearance_before_m"], "wall_clearance_before_m") <= 0.05
            for row in episode_rows
        ]
        near_obstacle = [
            _number(row["minimum_obstacle_distance_before"], "minimum_obstacle_distance_before") <= 0.15
            for row in episode_rows
        ]
        away_from_ball = [
            abs(
                angular_difference(
                    action,
                    _number(row["ball_heading_before_angle"], "ball_heading_before_angle"),
                )
            ) > math.pi / 2
            for action, row in zip(executed, episode_rows, strict=True)
            if row["ball_heading_before_angle"] != ""
        ]
        for row in episode_rows:
            band = distance_band(
                _number(row["distance_to_target_before"], "distance_to_target_before")
            )
            band_events[band]["steps"] += 1
            if _boolean(row["collision"], "collision"):
                band_events[band]["collisions"] += 1
            if str(row["termination_reason"]) == "time_limit":
                band_events[band]["timeouts"] += 1
            if _boolean(row["target_contact"], "target_contact"):
                band_events[band]["contacts"] += 1
        cumulative_turn = sum(abs(value) for value in changes)
        metric = {
            "episode_index": int(episode_rows[0]["episode_index"]),
            "scenario_id": episode_rows[0]["scenario_id"],
            "category": episode_rows[0]["category"],
            "steps": len(episode_rows),
            "termination_reason": final_reason,
            "terminated": _boolean(final["terminated"], "terminated"),
            "truncated": _boolean(final["truncated"], "truncated"),
            "initial_distance_m": distances[0],
            "minimum_distance_m": min(distances),
            "final_distance_m": distances[-1],
            "net_progress_m": distances[0] - distances[-1],
            "retreat_after_closest_m": distances[-1] - min(distances),
            "approach_then_retreat_gt_5cm": distances[-1] - min(distances) > 0.05,
            "max_steps_without_new_minimum": _max_streak(no_new_minimum),
            "near_wall_fraction": float(np.mean(near_wall)),
            "near_obstacle_fraction": float(np.mean(near_obstacle)),
            "stagnant_displacement_fraction_lt_1mm": float(
                np.mean(np.asarray(displacements) < 0.001)
            ),
            "ineffective_forward_command_fraction": _mean(
                [float(value) for value in ineffective]
            ),
            "zero_forward_due_misalignment_fraction": _mean(
                [float(value) for value in stopped_for_misalignment]
            ),
            "mean_abs_actor_ball_error_rad": _mean(actor_ball),
            "mean_abs_actor_uvf_error_rad": _mean(actor_uvf),
            "mean_abs_executed_action_change_rad": _mean(
                [abs(value) for value in changes]
            ),
            "alternating_action_fraction": _mean([float(value) for value in alternating]),
            "abrupt_heading_change_fraction": _mean(
                [float(abs(value) >= math.pi / 2) for value in changes]
            ),
            "action_near_pi_limit_fraction": float(
                np.mean([abs(abs(value) - math.pi) <= 0.05 for value in executed])
            ),
            "action_away_from_ball_fraction": _mean(
                [float(value) for value in away_from_ball]
            ),
            "action_toward_wall_fraction": float(
                np.mean([_oriented_toward_wall(row) for row in episode_rows])
            ),
            "wheel_direction_reversals": reversals,
            "wheel_saturation_fraction": float(
                np.mean([
                    _boolean(row["wheel_left_saturated"], "wheel_left_saturated")
                    or _boolean(row["wheel_right_saturated"], "wheel_right_saturated")
                    for row in episode_rows
                    if row["wheel_left_saturated"] != "" and row["wheel_right_saturated"] != ""
                ])
            ) if any(row["wheel_left_saturated"] != "" for row in episode_rows) else None,
            "path_length_m": path_length,
            "net_displacement_m": net_displacement,
            "path_to_net_ratio": path_length / max(net_displacement, 1e-6),
            "cumulative_abs_heading_change_rad": cumulative_turn,
            "circular_motion_indicator": (
                path_length / max(net_displacement, 1e-6) >= 3.0
                and cumulative_turn >= 2.0 * math.pi
            ),
            "target_contact": _boolean(final["target_contact"], "target_contact"),
        }
        episode_results.append(metric)
        all_actor_ball.extend(actor_ball)
        all_actor_uvf.extend(actor_uvf)
        all_oscillation.extend(abs(value) for value in changes)

    return {
        "aggregate": {
            "episodes": len(episode_results),
            "transitions": len(rows),
            "contacts": sum(item["target_contact"] for item in episode_results),
            "timeouts": sum(item["termination_reason"] == "time_limit" for item in episode_results),
            "collisions": sum(item["termination_reason"] in ("collision", "wall_collision", "out_of_bounds") for item in episode_results),
            "mean_minimum_distance_m": _mean([item["minimum_distance_m"] for item in episode_results]),
            "mean_net_progress_m": _mean([item["net_progress_m"] for item in episode_results]),
            "mean_abs_actor_ball_error_rad": _mean(all_actor_ball),
            "mean_abs_actor_uvf_error_rad": _mean(all_actor_uvf),
            "mean_abs_action_change_rad": _mean(all_oscillation),
            "q_online_mean": _mean(all_q_online),
            "q_online_min": min(all_q_online),
            "q_online_max": max(all_q_online),
            "q_target_mean": _mean(all_q_target),
            "q_online_above_upper_bound_count": (
                sum(value > upper_bound for value in all_q_online)
                if upper_bound is not None else None
            ),
            "q_upper_bound": upper_bound,
            "approach_then_retreat_episodes": sum(item["approach_then_retreat_gt_5cm"] for item in episode_results),
            "circular_motion_episodes": sum(item["circular_motion_indicator"] for item in episode_results),
            "distance_band_events": band_events,
        },
        "episodes": episode_results,
    }
