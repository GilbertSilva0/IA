#!/usr/bin/env python3
"""Etapa 19B: verificações de integridade e qualidade de um conjunto de demonstrações."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--min-contacts", type=int, default=None)
    args = parser.parse_args()
    summary = json.loads((args.directory / "summary.json").read_text(encoding="utf-8"))
    path = args.directory / "transitions.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    checks: dict[str, bool] = {}
    problems: list[str] = []

    checks["status_completed"] = summary["status"] == "completed"
    expected = len(summary["scenario_ids"])
    episodes = defaultdict(list)
    for row in rows:
        episodes[(row["episode_index"], row["policy"])].append(row)
    checks["all_episodes_present"] = len(episodes) == expected == len(summary["episodes"])

    numeric = [k for k in rows[0] if k.startswith(("obs16_", "obs14_", "next_obs16_"))] + [
        "executed_action", "policy_output", "wheel_left", "wheel_right", "distance_to_target_after"]
    finite = all(math.isfinite(float(row[k])) for row in rows for k in numeric)
    checks["all_values_finite"] = finite

    consistent = True
    for (index, _policy), items in episodes.items():
        if len({r["scenario_id"] for r in items}) != 1:
            consistent = False
            problems.append(f"episódio {index} mistura cenários")
        steps = [int(r["step"]) for r in items]
        if steps != list(range(1, len(steps) + 1)):
            consistent = False
            problems.append(f"episódio {index} com passos fora de ordem")
        if items[0]["scenario_id"] != summary["scenario_ids"][int(index)]:
            consistent = False
            problems.append(f"episódio {index} não corresponde ao cenário selecionado")
        terminal = [r for r in items if r["terminated"] == "True" or r["truncated"] == "True"]
        if len(terminal) != 1 or terminal[0] is not items[-1]:
            consistent = False
            problems.append(f"episódio {index} sem término único no último passo")
    checks["rows_belong_to_their_scenario_and_episode"] = consistent

    mode = summary["mode"]
    labels = np.array([float(r["label_heading"]) for r in rows])
    if mode == "expert":
        checks["label_equals_executed_action"] = all(
            float(r["label_heading"]) == float(r["executed_action"]) for r in rows)
    else:
        obs = np.array([[float(r[f"obs16_{i}"]) for i in (8, 9)] for r in rows])
        recomputed = np.arctan2(obs[:, 1], obs[:, 0]).astype(np.float32)
        checks["label_equals_uvf_heading_of_visited_state"] = bool(
            np.allclose(recomputed, labels, atol=1e-6))
    checks["collision_model_v2_everywhere"] = all(r["collision_model"] == "v2_physical_contact" for r in rows)
    checks["no_fallback_violations"] = all(int(e["fallback_violations"]) == 0 for e in summary["episodes"])

    outcomes = Counter(e["outcome"] for e in summary["episodes"])
    contacts = outcomes.get("target_contact", 0)
    if args.min_contacts is not None:
        checks[f"contacts_at_least_{args.min_contacts}"] = contacts >= args.min_contacts

    bins = np.histogram(labels, bins=8, range=(-math.pi, math.pi))[0]
    obstacle_near = []
    for r in rows:
        x, y = float(r["robot_x"]), float(r["robot_y"])
        obstacle_near.append(min(math.hypot(float(r[f"obstacle{k}_x"]) - x, float(r[f"obstacle{k}_y"]) - y)
                                 for k in range(3)))
    obstacle_near = np.array(obstacle_near)
    report = {
        "directory": str(args.directory),
        "transitions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mode": mode,
        "episodes": len(episodes),
        "transitions": len(rows),
        "outcomes": dict(outcomes),
        "contacts": contacts,
        "by_category": {
            c: dict(Counter(e["outcome"] for e in summary["episodes"] if e["category"] == c))
            for c in sorted({e["category"] for e in summary["episodes"]})
        },
        "steps_per_episode": {"min": min(len(v) for v in episodes.values()),
                              "median": float(np.median([len(v) for v in episodes.values()])),
                              "max": max(len(v) for v in episodes.values())},
        "label_histogram_8_bins_from_minus_pi": bins.tolist(),
        "label_fraction_near_pi_cut": float(np.mean(np.abs(labels) > math.pi - 0.35)),
        "obstacle_coverage": {
            "fraction_steps_obstacle_center_lt_0_20m": float(np.mean(obstacle_near < 0.20)),
            "fraction_steps_obstacle_center_lt_0_15m": float(np.mean(obstacle_near < 0.15)),
            "min_obstacle_center_distance_m": float(obstacle_near.min()),
        },
        "split_counts_transitions": dict(Counter(r["split"] for r in rows)),
        "unique_scenarios": len({r["scenario_id"] for r in rows}),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "problems": problems,
    }
    output = args.directory / "validation_report.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
