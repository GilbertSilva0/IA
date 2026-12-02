#!/usr/bin/env python3
"""Etapa 19B: agrega avaliações físicas e aplica os critérios pré-registrados C1-C6."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CATEGORIES = ("clear_line", "blocked_line", "offset_target", "reverse_heading", "ball_near_wall")


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (center - half, center + half)


def aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {"episodes": 0}
    contacts = sum(bool(e["success"]) for e in episodes)
    steps_contact = [e["steps"] for e in episodes if e["success"]]
    return {
        "episodes": n,
        "contacts": contacts,
        "contact_rate": contacts / n,
        "contact_rate_wilson95": wilson(contacts, n),
        "obstacle_collisions": sum(bool(e["obstacle_collision"]) for e in episodes),
        "wall_collisions": sum(bool(e["wall_collision"]) for e in episodes),
        "collision_rate": sum(bool(e["obstacle_collision"]) or bool(e["wall_collision"]) for e in episodes) / n,
        "timeouts": sum(bool(e["timeout"]) for e in episodes),
        "timeout_rate": sum(bool(e["timeout"]) for e in episodes) / n,
        "mean_steps_to_contact": float(np.mean(steps_contact)) if steps_contact else None,
        "median_steps_to_contact": float(np.median(steps_contact)) if steps_contact else None,
        "mean_minimum_distance_m": float(np.mean([e["minimum_distance_m"] for e in episodes])),
        "mean_net_progress_m": float(np.mean([e["net_progress_m"] for e in episodes])),
        "mean_abs_action_change_rad": float(np.mean([e["mean_abs_action_change_rad"] for e in episodes])),
        "mean_stagnation_fraction": float(np.mean([e["stagnation_fraction"] for e in episodes])),
        "fallback_violations": sum(int(e["fallback_violations"]) for e in episodes),
    }


def criteria(candidate: list[dict], reference: list[dict]) -> dict[str, Any]:
    cand, ref = aggregate(candidate), aggregate(reference)
    result: dict[str, Any] = {}
    result["C1_contact_rate"] = {
        "candidate": cand["contact_rate"], "uvf": ref["contact_rate"],
        "threshold": 0.90 * ref["contact_rate"], "passed": cand["contact_rate"] >= 0.90 * ref["contact_rate"]}
    result["C2_collisions"] = {
        "candidate": cand["collision_rate"], "uvf": ref["collision_rate"],
        "threshold": ref["collision_rate"] + 0.10, "passed": cand["collision_rate"] <= ref["collision_rate"] + 0.10}
    result["C3_timeouts"] = {"candidate": cand["timeout_rate"], "threshold": 0.10,
                             "passed": cand["timeout_rate"] <= 0.10}
    blocked_c = aggregate([e for e in candidate if e["category"] == "blocked_line"])
    blocked_r = aggregate([e for e in reference if e["category"] == "blocked_line"])
    result["C4_blocked_line"] = {
        "candidate": blocked_c.get("contact_rate"), "uvf": blocked_r.get("contact_rate"),
        "threshold": 0.80 * blocked_r.get("contact_rate", 0.0),
        "passed": blocked_c.get("contact_rate", 0.0) >= 0.80 * blocked_r.get("contact_rate", 0.0)}
    result["C5_no_fallback"] = {"violations": cand["fallback_violations"], "passed": cand["fallback_violations"] == 0}
    per_category = {}
    consistent = True
    for category in CATEGORIES:
        c = aggregate([e for e in candidate if e["category"] == category])
        r = aggregate([e for e in reference if e["category"] == category])
        ok = c.get("contact_rate", 0.0) >= 0.50 * r.get("contact_rate", 0.0)
        consistent &= ok
        per_category[category] = {"candidate": c.get("contact_rate"), "uvf": r.get("contact_rate"), "passed": ok}
    result["C6_consistency"] = {"per_category": per_category, "passed": consistent}
    result["met"] = all(result[k]["passed"] for k in (
        "C1_contact_rate", "C2_collisions", "C3_timeouts", "C4_blocked_line", "C5_no_fallback", "C6_consistency"))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+", help="diretórios de avaliação (summary.json)")
    parser.add_argument("--candidate", default="bc14")
    parser.add_argument("--reference", default="uvf")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"saída já existe: {args.output}")
    by_policy: dict[str, list[dict]] = defaultdict(list)
    sources = []
    for run in args.runs:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        if summary["mode"] != "evaluate" or summary["status"] != "completed":
            raise SystemExit(f"{run} não é uma avaliação completa")
        if summary["environment_identity"]["collision_model"] != "v2_physical_contact":
            raise SystemExit(f"{run} não usa v2_physical_contact")
        sources.append({"run": str(run), "steps_sha256": summary.get("steps.csv_sha256"),
                        "policies": summary["policies"], "repetition": summary["repetition"]})
        for episode in summary["episodes"]:
            by_policy[episode["policy"]].append(episode)
    report: dict[str, Any] = {"sources": sources, "policies": {}}
    for policy, episodes in sorted(by_policy.items()):
        report["policies"][policy] = {
            "overall": aggregate(episodes),
            "by_category": {c: aggregate([e for e in episodes if e["category"] == c]) for c in CATEGORIES},
            "by_repetition": {str(r): aggregate([e for e in episodes if e["repetition"] == r])
                              for r in sorted({e["repetition"] for e in episodes})},
        }
    if args.candidate in by_policy and args.reference in by_policy:
        report["criteria"] = criteria(by_policy[args.candidate], by_policy[args.reference])
    per_scenario = defaultdict(dict)
    for policy, episodes in by_policy.items():
        for e in episodes:
            per_scenario[e["scenario_id"]].setdefault(policy, []).append(
                {"repetition": e["repetition"], "outcome": e["outcome"], "steps": e["steps"],
                 "minimum_distance_m": round(e["minimum_distance_m"], 4)})
    report["per_scenario"] = dict(sorted(per_scenario.items()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for policy, data in report["policies"].items():
        o = data["overall"]
        print(f"{policy:8s} n={o['episodes']:3d} contato={o['contacts']:3d} ({o['contact_rate']:.3f}) "
              f"obst={o['obstacle_collisions']} parede={o['wall_collisions']} timeout={o['timeouts']} "
              f"passos_contato={o['mean_steps_to_contact']} fallback={o['fallback_violations']}")
    if "criteria" in report:
        print(json.dumps({k: v["passed"] for k, v in report["criteria"].items() if isinstance(v, dict)}, indent=1),
              "met:", report["criteria"]["met"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
