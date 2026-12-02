"""Avaliação determinística do Actor nos cenários congelados."""

from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Sequence

from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.diagnostics.collector import DiagnosticCollector, observe_action

from .agent import DDPGAgent


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_scenarios(
    env: VSSSNavigationEnv,
    agent: DDPGAgent,
    scenarios: Sequence[dict[str, Any]],
    *,
    max_steps: int = 600,
    diagnostics: DiagnosticCollector | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executa sem ruído, gradientes, updates ou mutação do replay/agente."""

    actor_before = copy.deepcopy(agent.actor.state_dict())
    counters_before = (agent.environment_steps, agent.update_steps)
    noise_state_before = copy.deepcopy(agent.noise_rng.bit_generator.state)
    episodes: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []

    for episode_index, scenario in enumerate(scenarios):
        started = time.monotonic()
        total_reward = 0.0
        total_base_reward = 0.0
        total_uvf_reward = 0.0
        terminated = truncated = False
        info: dict[str, Any] = {}
        observation, reset_info = env.reset(
            seed=int(scenario["seed"]),
            options={
                "scenario": scenario,
                "scenario_id": scenario["scenario_id"],
                "scenario_category": scenario["category"],
            },
        )
        for step_index in range(max_steps):
            if diagnostics is not None:
                action_trace = observe_action(agent, observation, explore=False)
                action = action_trace.executed_action
            else:
                action = agent.select_action(observation, explore=False)
            next_observation, reward, terminated, truncated, info = env.step(action)
            reward_parts = (
                float(reward),
                float(info["base_reward"]),
                float(info["uvf_reward"]),
            )
            if not all(math.isfinite(value) for value in reward_parts):
                raise FloatingPointError("avaliacao recebeu recompensa nao finita")
            if not math.isclose(
                reward_parts[0], reward_parts[1] + reward_parts[2],
                rel_tol=1e-7, abs_tol=1e-9,
            ):
                raise RuntimeError("recompensa de avaliacao diverge de base + UVF")
            total_reward += reward
            total_base_reward += float(info["base_reward"])
            total_uvf_reward += float(info["uvf_reward"])
            if diagnostics is not None:
                diagnostics.record_transition(
                    agent=agent,
                    episode_index=episode_index,
                    step=step_index + 1,
                    scenario_id=str(scenario["scenario_id"]),
                    category=str(scenario["category"]),
                    observation=observation,
                    action_trace=action_trace,
                    next_observation=next_observation,
                    reward=float(reward),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    info=info,
                    policy_environment_steps=agent.environment_steps,
                    policy_update_steps=agent.update_steps,
                )
            trajectory.append(
                {
                    "episode_index": episode_index,
                    "scenario_id": scenario["scenario_id"],
                    "category": scenario["category"],
                    "seed": scenario["seed"],
                    "step": step_index + 1,
                    "frame_step": info["frame_step"],
                    "robot_x": info["robot"]["x"],
                    "robot_y": info["robot"]["y"],
                    "robot_orientation": info["robot"]["orientation"],
                    "target_x": info["target"]["x"],
                    "target_y": info["target"]["y"],
                    "action_angle": float(action[0]),
                    "reward": reward,
                    "base_reward": info["base_reward"],
                    "uvf_reward": info["uvf_reward"],
                    "distance_to_target": info["distance_to_target"],
                    "success": info["success"],
                    "target_contact": info["target_contact"],
                    "center_distance_lt_5cm": info["center_distance_lt_5cm"],
                    "collision": info["collision"],
                    "wall_collision": info["wall_collision"],
                    "terminated": terminated,
                    "truncated": truncated,
                    "termination_reason": info["termination_reason"],
                }
            )
            observation = next_observation
            if terminated or truncated:
                break
        reason = info.get("termination_reason", "incomplete")
        episodes.append(
            {
                "episode_index": episode_index,
                "scenario_id": scenario["scenario_id"],
                "category": scenario["category"],
                "seed": scenario["seed"],
                "success": reason == "target_contact",
                "termination_reason": reason,
                "collision": reason == "collision",
                "wall_collision": reason in ("wall_collision", "out_of_bounds"),
                "steps": step_index + 1,
                "approx_simulated_time_s": (step_index + 1)
                * env.config.control_interval_s,
                "total_reward": total_reward,
                "base_reward_total": total_base_reward,
                "uvf_reward_total": total_uvf_reward,
                "final_distance_m": info.get("distance_to_target"),
                "center_distance_lt_5cm": info.get("center_distance_lt_5cm", False),
                "wall_time_s": time.monotonic() - started,
                "reset_validation": reset_info["reset_validation"],
                "numerical_anomalies": 0,
            }
        )

    for name, value in actor_before.items():
        if not value.equal(agent.actor.state_dict()[name]):
            raise RuntimeError("avaliação modificou os pesos do Actor")
    if counters_before != (agent.environment_steps, agent.update_steps):
        raise RuntimeError("avaliação modificou contadores de treinamento")
    if noise_state_before != agent.noise_rng.bit_generator.state:
        raise RuntimeError("avaliação consumiu o RNG de exploração")
    return episodes, trajectory


def aggregate_episodes(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(episodes)
    successes = sum(bool(item["success"]) for item in episodes)
    collisions = sum(bool(item["collision"]) for item in episodes)
    walls = sum(bool(item["wall_collision"]) for item in episodes)
    timeouts = sum(item["termination_reason"] == "time_limit" for item in episodes)
    reasons = sorted({str(item["termination_reason"]) for item in episodes})
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "obstacle_collisions": collisions,
        "obstacle_collision_rate": collisions / total if total else 0.0,
        "wall_collisions": walls,
        "wall_collision_rate": walls / total if total else 0.0,
        "timeouts": timeouts,
        "timeout_rate": timeouts / total if total else 0.0,
        "numerical_anomalies": sum(
            int(item.get("numerical_anomalies", 0)) for item in episodes
        ),
        "termination_reasons": {
            reason: sum(item["termination_reason"] == reason for item in episodes)
            for reason in reasons
        },
    }
