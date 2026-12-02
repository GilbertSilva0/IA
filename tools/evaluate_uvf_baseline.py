#!/usr/bin/env python3
"""Avalia a política UVF pura no FIRASim real, sem aprendizado."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from vsss_ai.config import COLLISION_MODEL_V1_LEGACY, COLLISION_MODELS, EnvironmentConfig
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.environment_identity import environment_identity
from vsss_ai.policy import UVFPolicy


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = ROOT / "configs" / "evaluation_scenarios_v1.json"


def write_outputs(summary_path: Path, csv_path: Path, report: dict, rows: list[dict]) -> None:
    report["trajectory_csv"] = str(csv_path)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument(
        "--collision-model",
        default=COLLISION_MODEL_V1_LEGACY,
        choices=COLLISION_MODELS,
        help="Etapa 18: modelo de colisão; o padrão reproduz o ambiente histórico",
    )
    args = parser.parse_args()

    scenario_document = json.loads(args.scenarios.read_text(encoding="utf-8"))
    scenarios = scenario_document["scenarios"][args.start :]
    if args.limit is not None:
        scenarios = scenarios[: args.limit]
    if not scenarios:
        raise SystemExit("nenhum cenário selecionado")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.output_prefix or (ROOT / "logs" / f"uvf_baseline_{stamp}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(f"{prefix}.json")
    csv_path = Path(f"{prefix}.csv")

    config = replace(
        EnvironmentConfig(), max_steps=args.max_steps, collision_model=args.collision_model
    )
    policy = UVFPolicy()
    env = VSSSNavigationEnv(config=config)
    started_utc = datetime.now(timezone.utc)
    started_wall = time.monotonic()
    rows: list[dict] = []
    episodes: list[dict] = []
    report = {
        "schema_version": 2,
        "started_utc": started_utc.isoformat(),
        "completed": False,
        "policy": "UVFPolicy analytic baseline; no learning",
        "scenario_file": str(args.scenarios),
        "requested_episodes": len(scenarios),
        "max_steps": args.max_steps,
        "control_interval_s": config.control_interval_s,
        "methodology": {
            "observation_dimension": 16,
            "action_range": [-math.pi, math.pi],
            "success_event": "oriented_square_circle_contact",
            "success_termination_reason": "target_contact",
            "legacy_metric": "center_distance_lt_5cm",
            "termination_priority": list(VSSSNavigationEnv.TERMINATION_PRIORITY),
        },
        "environment_parameters": {
            "robot_half_extent_m": config.robot_radius_m,
            "ball_radius_m": config.ball_radius_m,
            "contact_tolerance_m": config.target_contact_tolerance_m,
            "legacy_center_success_distance_m": config.legacy_center_success_distance_m,
            "collision_model": config.collision_model,
            "collision_contact_tolerance_m": config.collision_contact_tolerance_m,
        },
        "environment_identity": environment_identity(config),
        "uvf_parameters": asdict(config.uvf),
        "controller_parameters": asdict(config.controller),
        "reward_parameters": asdict(config.reward),
        "episodes": episodes,
    }

    try:
        for episode_index, scenario in enumerate(scenarios):
            episode_started = time.monotonic()
            total_reward = 0.0
            min_distance = math.inf
            center_distance_lt_5cm_ever = False
            target_contact_observed = False
            low_speed_steps = 0
            heading_sign_changes = 0
            previous_heading_sign = 0
            reset_info = None
            info = {
                "termination_reason": None,
                "collision": False,
                "wall_collision": False,
                "success": False,
                "target_contact": False,
                "center_distance_lt_5cm": False,
            }
            terminated = truncated = False
            error = None
            initial_distance = math.dist(
                (scenario["agent"]["x"], scenario["agent"]["y"]),
                (scenario["target"]["x"], scenario["target"]["y"]),
            )
            try:
                observation, reset_info = env.reset(
                    seed=int(scenario["seed"]),
                    options={
                        "scenario": scenario,
                        "scenario_id": scenario["scenario_id"],
                        "scenario_category": scenario["category"],
                    },
                )
                for step_index in range(args.max_steps):
                    action = policy.predict(observation)
                    observation, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    min_distance = min(min_distance, info["distance_to_target"])
                    center_distance_lt_5cm_ever |= info["center_distance_lt_5cm"]
                    target_contact_observed |= info["target_contact"]
                    speed = math.hypot(info["robot"]["vx"], info["robot"]["vy"])
                    if speed < 0.02:
                        low_speed_steps += 1
                    sign = 1 if info["heading_error"] > 0.05 else -1 if info["heading_error"] < -0.05 else 0
                    if sign and previous_heading_sign and sign != previous_heading_sign:
                        heading_sign_changes += 1
                    if sign:
                        previous_heading_sign = sign
                    obstacle_states = env.current_frame.yellow
                    row = {
                        "episode_index": episode_index,
                        "scenario_id": scenario["scenario_id"],
                        "category": scenario["category"],
                        "seed": scenario["seed"],
                        "step": step_index + 1,
                        "simulated_time_s": (step_index + 1) * config.control_interval_s,
                        "frame_step": info["frame_step"],
                        "robot_x": info["robot"]["x"],
                        "robot_y": info["robot"]["y"],
                        "robot_orientation": info["robot"]["orientation"],
                        "robot_vx": info["robot"]["vx"],
                        "robot_vy": info["robot"]["vy"],
                        "target_x": info["target"]["x"],
                        "target_y": info["target"]["y"],
                        "action_angle": info["action_angle"],
                        "wheel_left": info["wheel_left"],
                        "wheel_right": info["wheel_right"],
                        "heading_error": info["heading_error"],
                        "controller_speed_scale": info["controller_speed_scale"],
                        "uvf_x": info["uvf_direction"][0],
                        "uvf_y": info["uvf_direction"][1],
                        "uvf_gaussian_weight": info["uvf_gaussian_weight"],
                        "uvf_closest_obstacle_index": info["uvf_closest_obstacle_index"],
                        "uvf_virtual_obstacle_x": info["uvf_virtual_obstacle"][0] if info["uvf_virtual_obstacle"] else None,
                        "uvf_virtual_obstacle_y": info["uvf_virtual_obstacle"][1] if info["uvf_virtual_obstacle"] else None,
                        "distance_to_target": info["distance_to_target"],
                        "success": info["success"],
                        "target_contact": info["target_contact"],
                        "center_distance_lt_5cm": info["center_distance_lt_5cm"],
                        "reward": reward,
                        "base_reward": info["base_reward"],
                        "uvf_reward": info["uvf_reward"],
                        "collision": info["collision"],
                        "wall_collision": info["wall_collision"],
                        "terminated": terminated,
                        "truncated": truncated,
                        "termination_reason": info["termination_reason"],
                    }
                    for obstacle_index, obstacle in enumerate(obstacle_states):
                        row[f"obstacle_{obstacle_index}_x"] = obstacle.x
                        row[f"obstacle_{obstacle_index}_y"] = obstacle.y
                    rows.append(row)
                    if terminated or truncated:
                        break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                try:
                    env.client.stop_all()
                except Exception:
                    pass

            steps = (step_index + 1) if reset_info is not None else 0
            reason = info.get("termination_reason") or ("error" if error else "incomplete")
            final_distance = info.get("distance_to_target", initial_distance)
            episode_report = {
                "episode_index": episode_index,
                "scenario_id": scenario["scenario_id"],
                "category": scenario["category"],
                "seed": scenario["seed"],
                "success": reason == "target_contact",
                "termination_reason": reason,
                "target_contact_observed": target_contact_observed,
                "center_distance_lt_5cm_ever": center_distance_lt_5cm_ever,
                "obstacle_collision": reason == "collision",
                "wall_collision": reason in ("wall_collision", "out_of_bounds"),
                "steps": steps,
                "approx_simulated_time_s": steps * config.control_interval_s,
                "wall_time_s": time.monotonic() - episode_started,
                "initial_distance_m": initial_distance,
                "final_distance_m": final_distance,
                "minimum_distance_m": None if math.isinf(min_distance) else min_distance,
                "total_reward": total_reward,
                "low_speed_steps": low_speed_steps,
                "heading_error_sign_changes": heading_sign_changes,
                "error": error,
                "scenario": scenario,
                "reset_validation": reset_info["reset_validation"] if reset_info else None,
                "uvf_parameters": report["uvf_parameters"],
                "controller_parameters": report["controller_parameters"],
            }
            episodes.append(episode_report)
            write_outputs(summary_path, csv_path, report, rows)
            print(
                f"[{episode_index + 1}/{len(scenarios)}] {scenario['scenario_id']} "
                f"reason={reason} steps={steps} final={final_distance:.3f}m",
                flush=True,
            )
    finally:
        report["client_stats"] = asdict(env.client.stats)
        env.close()

    report["completed"] = len(episodes) == len(scenarios)
    report["completed_episodes"] = len(episodes)
    report["wall_time_s"] = time.monotonic() - started_wall
    successful = sum(item["success"] for item in episodes)
    obstacle_collisions = sum(item["obstacle_collision"] for item in episodes)
    wall_collisions = sum(item["wall_collision"] for item in episodes)
    legacy_center_successes = sum(
        item["center_distance_lt_5cm_ever"] for item in episodes
    )
    report["aggregate"] = {
        "successes": successful,
        "success_rate": successful / len(episodes) if episodes else 0.0,
        "obstacle_collisions": obstacle_collisions,
        "obstacle_collision_rate": obstacle_collisions / len(episodes) if episodes else 0.0,
        "wall_collisions": wall_collisions,
        "wall_collision_rate": wall_collisions / len(episodes) if episodes else 0.0,
        "legacy_center_distance_lt_5cm_episodes": legacy_center_successes,
        "legacy_center_distance_lt_5cm_rate": (
            legacy_center_successes / len(episodes) if episodes else 0.0
        ),
        "termination_reasons": {
            reason: sum(item["termination_reason"] == reason for item in episodes)
            for reason in sorted({item["termination_reason"] for item in episodes})
        },
    }
    write_outputs(summary_path, csv_path, report, rows)
    print(json.dumps(report["aggregate"], indent=2), flush=True)
    print(f"summary: {summary_path}", flush=True)
    print(f"trajectory: {csv_path}", flush=True)
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

