#!/usr/bin/env python3
"""Gera deterministicamente o benchmark final independente da Etapa 7B."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "configs" / "independent_final_scenarios_v1.json"


def make_scenarios() -> list[dict]:
    scenarios: list[dict] = []
    for index in range(60):
        seed = 63_000 + index
        rng = random.Random(seed)
        start_y = rng.uniform(-0.30, 0.30)
        target_y = rng.uniform(-0.30, 0.30)
        agent = {
            "x": -0.58,
            "y": start_y,
            "orientation_rad": rng.uniform(-math.pi, math.pi),
        }
        target = {"x": 0.58, "y": target_y}
        if index < 20:
            sign = 1.0 if index % 2 == 0 else -1.0
            points = [(-0.30, 0.48 * sign), (0.04, -0.48 * sign), (0.38, 0.48 * sign)]
            category = "clear_corridor"
        else:
            xs = (-0.30, 0.0, 0.30)
            if index < 40:
                side = 0.14 if index % 2 == 0 else -0.14
                offsets = (side, side, side)
                category = "same_side_partial_blockers"
            else:
                side = 0.16 if index % 2 == 0 else -0.16
                offsets = (side, -side, side)
                category = "alternating_slalom"
            points = []
            for x, offset in zip(xs, offsets):
                fraction = (x + 0.58) / 1.16
                line_y = start_y + fraction * (target_y - start_y)
                points.append((x, line_y + offset))
        obstacles = [
            {"x": x, "y": y, "orientation_rad": 0.0}
            for x, y in points
        ]
        scenarios.append(
            {
                "scenario_id": f"independent-{index:02d}",
                "category": category,
                "seed": seed,
                "agent": agent,
                "target": target,
                "obstacles": obstacles,
            }
        )
    return scenarios


def document() -> dict:
    return {
        "schema_version": 1,
        "benchmark_id": "stage7b-independent-final-v1",
        "generation_date": "2026-11-04",
        "generator": "tools/generate_independent_evaluation_scenarios.py",
        "selection_basis": "prospective geometry rules only; no pilot outcomes used",
        "field": {"length_m": 1.5, "width_m": 1.3},
        "seed_range": {"first": 63000, "last": 63059},
        "distribution": {
            "clear_corridor": 20,
            "same_side_partial_blockers": 20,
            "alternating_slalom": 20,
        },
        "usage_rules": {
            "training": "forbidden",
            "intermediate_validation": "forbidden",
            "hyperparameter_tuning": "forbidden",
            "checkpoint_selection": "forbidden",
            "final_evaluation": "exactly once per final episode-2000 checkpoint",
            "exploration_noise": 0.0,
            "max_steps": 600,
        },
        "metrics": [
            "target_contact success rate",
            "obstacle collision rate",
            "wall/out_of_bounds rate",
            "timeout rate",
            "steps and simulated time to target among successes",
            "final distance to target",
            "trajectory",
        ],
        "notes": [
            "Seeds reproduce geometry, not FIRASim/ODE timing.",
            "All cases retain three stationary yellow robot obstacles.",
            "The 12 validation and 30 historical benchmark seeds are disjoint.",
        ],
        "scenarios": make_scenarios(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote 60 independent scenarios: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
