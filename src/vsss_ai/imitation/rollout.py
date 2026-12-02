"""Execução de episódios para demonstração, DAgger e avaliação (Etapa 19B).

Em todos os modos a ação enviada ao ambiente é exatamente a saída da política
que está sendo executada:

* ``expert``: o UVF clássico age; o rótulo é a própria ação executada;
* ``dagger``: o Actor aprendiz age; o UVF apenas ROTULA o estado visitado;
* ``evaluate``: a política age sozinha; o heading UVF é só telemetria.

Nunca há substituição (fallback) da ação da rede pela do UVF.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np

from ..env import VSSSNavigationEnv
from ..observation_contracts import OBSERVATION_14_NO_UVF, get_contract
from ..policy import UVFPolicy

MODES = ("expert", "dagger", "evaluate")
CONTRACT_14 = get_contract(OBSERVATION_14_NO_UVF)


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def run_episode(
    env: VSSSNavigationEnv,
    scenario: Mapping[str, Any],
    act: Callable[[np.ndarray], np.ndarray],
    *,
    mode: str,
    max_steps: int,
    base_row: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mode not in MODES:
        raise ValueError(mode)
    expert = UVFPolicy()
    observation, reset_info = env.reset(
        seed=int(scenario["seed"]),
        options={"scenario": scenario, "scenario_id": scenario["scenario_id"],
                 "scenario_category": scenario["category"]},
    )
    if reset_info["methodology"]["collision_model"] != env.config.collision_model:
        raise RuntimeError("modelo de colisão do reset diverge da configuração")
    rows: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    initial_distance = math.hypot(float(observation[6]), float(observation[7]))
    minimum_distance = initial_distance
    previous_action: float | None = None
    action_changes: list[float] = []
    stagnant = 0
    path_length = 0.0
    fallback_violations = 0
    terminated = truncated = False
    for step in range(1, max_steps + 1):
        frame = env.current_frame
        robot = env._active_robot(frame)
        obstacles = env._obstacle_robots(frame)
        uvf_field = env._uvf(frame).direction
        uvf_heading_field = math.atan2(uvf_field[1], uvf_field[0])
        expert_heading = float(expert.predict(observation)[0])
        policy_output = np.asarray(act(observation), dtype=np.float32).reshape(1)
        executed = policy_output  # sem fallback: a ação é a da política
        next_observation, reward, terminated, truncated, info = env.step(executed)
        # Verificação real: o heading recebido pelo ambiente é a saída da política.
        if float(info["action_angle"]) != float(policy_output[0]):
            fallback_violations += 1
        after = env._active_robot(env.current_frame)
        displacement = math.hypot(after.x - robot.x, after.y - robot.y)
        path_length += displacement
        stagnant += displacement < 1e-3
        distance_after = float(info["distance_to_target"])
        minimum_distance = min(minimum_distance, distance_after)
        action_value = float(executed[0])
        if previous_action is not None:
            action_changes.append(abs(_wrap(action_value - previous_action)))
        previous_action = action_value
        row: dict[str, Any] = {
            **base_row,
            "scenario_id": scenario["scenario_id"],
            "category": scenario["category"],
            "seed": int(scenario["seed"]),
            "step": step,
            "collision_model": info["collision_model"],
            "action_source": {"expert": "uvf_expert", "dagger": "learner_actor", "evaluate": "evaluated_policy"}[mode],
            "executed_action": action_value,
            "policy_output": float(policy_output[0]),
            "label_heading": expert_heading if mode in ("expert", "dagger") else "",
            "uvf_heading_from_observation": expert_heading,
            "uvf_heading_field_float64": uvf_heading_field,
            "wheel_left": info["wheel_left"],
            "wheel_right": info["wheel_right"],
            "heading_error": info["heading_error"],
            "controller_speed_scale": info["controller_speed_scale"],
            "robot_x": robot.x, "robot_y": robot.y, "robot_theta": robot.orientation,
            "robot_x_after": after.x, "robot_y_after": after.y, "robot_theta_after": after.orientation,
            "displacement_m": displacement,
            "ball_x": frame.ball.x, "ball_y": frame.ball.y,
            **{f"obstacle{k}_{a}": v for k, o in enumerate(obstacles)
               for a, v in (("x", o.x), ("y", o.y), ("theta", o.orientation))},
            "distance_to_target_before": math.hypot(frame.ball.x - robot.x, frame.ball.y - robot.y),
            "distance_to_target_after": distance_after,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "termination_reason": info["termination_reason"] or "",
            "boundary_contact": info.get("boundary_contact") or "",
            **{f"obs16_{i}": float(observation[i]) for i in range(16)},
            **{f"obs14_{i}": float(v) for i, v in enumerate(CONTRACT_14.project(observation))},
            **{f"next_obs16_{i}": float(next_observation[i]) for i in range(16)},
        }
        rows.append(row)
        observation = next_observation
        if terminated or truncated:
            break
    outcome = info.get("termination_reason") or "incomplete"
    for row in rows:
        row["episode_outcome"] = outcome
    final_distance = float(info.get("distance_to_target", math.nan))
    summary = {
        **{k: v for k, v in base_row.items()},
        "scenario_id": scenario["scenario_id"],
        "category": scenario["category"],
        "seed": int(scenario["seed"]),
        "collision_model": env.config.collision_model,
        "outcome": outcome,
        "success": outcome == "target_contact",
        "obstacle_collision": outcome == "collision",
        "wall_collision": outcome in ("wall_collision", "out_of_bounds"),
        "timeout": outcome == "time_limit",
        "steps": len(rows),
        "steps_to_contact": len(rows) if outcome == "target_contact" else None,
        "initial_distance_m": initial_distance,
        "minimum_distance_m": minimum_distance,
        "final_distance_m": final_distance,
        "net_progress_m": initial_distance - final_distance,
        "path_length_m": path_length,
        "mean_abs_action_change_rad": float(np.mean(action_changes)) if action_changes else 0.0,
        "stagnation_fraction": stagnant / max(1, len(rows)),
        "fallback_violations": fallback_violations,
    }
    return rows, summary
