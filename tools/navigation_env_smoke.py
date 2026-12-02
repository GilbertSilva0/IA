#!/usr/bin/env python3
"""Executa episódios curtos reais com política analítica UVF, sem treinamento."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vsss_ai.config import EnvironmentConfig
from vsss_ai.env import VSSSNavigationEnv


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=31000)
    args = parser.parse_args()
    if args.episodes != 5:
        raise SystemExit("o smoke oficial desta etapa deve usar exatamente 5 episódios")

    config = replace(EnvironmentConfig(), max_steps=args.max_steps)
    env = VSSSNavigationEnv(config=config)
    started = datetime.now(timezone.utc)
    rows: list[dict] = []
    summaries: list[dict] = []
    error: str | None = None
    try:
        for episode in range(args.episodes):
            seed = args.base_seed + episode
            observation, reset_info = env.reset(seed=seed)
            total_reward = 0.0
            terminated = truncated = False
            info = {"termination_reason": None, "collision": False}
            for step in range(args.max_steps):
                desired_angle = math.atan2(float(observation[9]), float(observation[8]))
                action = np.array([desired_angle], dtype=np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                robot = info["robot"]
                target = info["target"]
                rows.append(
                    {
                        "episode": episode,
                        "seed": seed,
                        "step": step + 1,
                        "frame_step": info["frame_step"],
                        "robot_x": robot["x"],
                        "robot_y": robot["y"],
                        "target_x": target["x"],
                        "target_y": target["y"],
                        "action_angle": info["action_angle"],
                        "wheel_left": info["wheel_left"],
                        "wheel_right": info["wheel_right"],
                        "reward": reward,
                        "base_reward": info["base_reward"],
                        "uvf_reward": info["uvf_reward"],
                        "distance_to_target": info["distance_to_target"],
                        "collision": info["collision"],
                        "terminated": terminated,
                        "truncated": truncated,
                        "termination_reason": info["termination_reason"],
                    }
                )
                if terminated or truncated:
                    break
            summaries.append(
                {
                    "episode": episode,
                    "seed": seed,
                    "steps": step + 1,
                    "total_reward": total_reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "termination_reason": info["termination_reason"],
                    "collision": info["collision"],
                    "reset_validation": reset_info["reset_validation"],
                }
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        client_stats = asdict(env.client.stats)
        env.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = ROOT / "logs" / f"navigation_env_smoke_{stamp}.csv"
    json_path = ROOT / "logs" / f"navigation_env_smoke_{stamp}.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "timestamp_utc": started.isoformat(),
        "success": error is None and len(summaries) == args.episodes,
        "error": error,
        "methodology": {
            "observation_dimension": 16,
            "angular_action_range": [-math.pi, math.pi],
            "policy": "direção UVF analítica; nenhum treinamento",
        },
        "smoke_configuration": {
            "episodes": args.episodes,
            "max_steps_override": args.max_steps,
            "production_max_steps": EnvironmentConfig().max_steps,
            "base_seed": args.base_seed,
        },
        "provisional_reward_config": asdict(config.reward),
        "client_stats": client_stats,
        "episodes": summaries,
        "csv": str(csv_path) if rows else None,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"evidence: {json_path}")
    if rows:
        print(f"steps: {csv_path}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

