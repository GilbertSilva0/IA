#!/usr/bin/env python3
"""Gera o conjunto fixo de cenários usado por UVF e futuros agentes DDPG."""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "configs" / "evaluation_scenarios_v1.json"


def make_scenarios() -> list[dict]:
    scenarios: list[dict] = []
    for index in range(30):
        seed = 43_000 + index
        rng = random.Random(seed)
        start_y = rng.uniform(-0.20, 0.20)
        target_y = rng.uniform(-0.20, 0.20)
        agent = {
            "x": -0.55,
            "y": start_y,
            "orientation_rad": rng.uniform(-math.pi, math.pi),
        }
        target = {"x": 0.55, "y": target_y}
        if index < 10:
            sign = 1.0 if index % 2 == 0 else -1.0
            obstacle_points = [(-0.25, 0.46 * sign), (0.10, -0.46 * sign), (0.40, 0.46 * sign)]
            category = "clear"
            scenario_id = f"clear-{index:02d}"
        else:
            xs = (-0.28, 0.02, 0.32)
            side = 0.10 if index % 2 == 0 else -0.10
            offsets = (side, side, side)
            obstacle_points = []
            for x, offset in zip(xs, offsets):
                fraction = (x + 0.55) / 1.10
                line_y = start_y + fraction * (target_y - start_y)
                obstacle_points.append((x, line_y + offset))
            category = "three_obstacles"
            scenario_id = f"obstructed-{index - 10:02d}"
        obstacles = [
            {
                "x": x,
                "y": y,
                # Orientação fixa torna a folga geométrica reaplicável; a
                # física ainda não é presumida determinística.
                "orientation_rad": 0.0 if index >= 10 else rng.uniform(-math.pi, math.pi),
            }
            for x, y in obstacle_points
        ]
        scenarios.append(
            {
                "scenario_id": scenario_id,
                "category": category,
                "seed": seed,
                "agent": agent,
                "target": target,
                "obstacles": obstacles,
            }
        )
    return scenarios


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    document = {
        "schema_version": 2,
        "generator": "generate_evaluation_scenarios.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "field": {"length_m": 1.5, "width_m": 1.3},
        "notes": [
            "Seeds reproduce scenario geometry only; FIRASim/ODE timing is not deterministic.",
            "All scenarios retain three yellow obstacle robots.",
            "clear keeps obstacles away from the nominal corridor; three_obstacles places three partial blockers on one side of it.",
        ],
        "scenarios": make_scenarios(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"wrote {len(document['scenarios'])} scenarios: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

