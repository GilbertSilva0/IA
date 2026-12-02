#!/usr/bin/env python3
"""Etapa 20B: análise do piloto pareado (base vs base + shaping UVF).

Lê ``summary.json`` e ``evaluations/*.json`` de cada execução, aplica a regra de
seleção de checkpoint registrada em ``configs/stage20b_pilot_protocol_v1.json``
e compara as variantes cenário a cenário. Não treina nem avalia.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_run(run: Path) -> dict[str, Any]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    evaluations = []
    for path in sorted((run / "evaluations").glob("episode_*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        episodes = document["episodes"]
        n = len(episodes)
        contacts = sum(bool(e["success"]) for e in episodes)
        collisions = sum(bool(e["collision"]) or bool(e["wall_collision"]) for e in episodes)
        evaluations.append({"after_episode": document["after_episode"], "episodes": n,
                            "contact_rate": contacts / n if n else float("nan"),
                            "collision_rate": collisions / n if n else float("nan"),
                            "outcomes": {e["scenario_id"]: e["termination_reason"] for e in episodes}})
    return {"summary": summary, "evaluations": evaluations}


def select_checkpoint(evaluations: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Regra pré-registrada: maior contato; empate -> menor colisão; empate -> mais cedo."""

    if not evaluations:
        return None
    return sorted(evaluations, key=lambda e: (-e["contact_rate"], e["collision_rate"], e["after_episode"]))[0]


def describe(run: dict[str, Any]) -> dict[str, Any]:
    summary = run["summary"]
    episodes = summary.get("episodes", [])
    q = [e["mean_q"] for e in episodes if e.get("mean_q") is not None]
    blocks = []
    for start in range(0, len(episodes), 20):
        block = episodes[start:start + 20]
        blocks.append({"episodes": f"{start + 1}-{start + len(block)}",
                       "training_contact_rate": float(np.mean([e["success"] for e in block])),
                       "mean_q": float(np.mean([e["mean_q"] for e in block if e.get("mean_q") is not None]))
                       if any(e.get("mean_q") is not None for e in block) else None})
    initial = next((e for e in run["evaluations"] if e["after_episode"] == 0), None)
    return {"status": summary["status"], "episodes_completed": len(episodes),
            "environment_steps": summary["aggregate"]["environment_steps"],
            "update_steps": summary["aggregate"]["update_steps"],
            "initial_evaluation_before_actor_updates": initial,
            "evaluations": [{k: v for k, v in e.items() if k != "outcomes"} for e in run["evaluations"]],
            "training_blocks": blocks, "max_episode_mean_q": max(q) if q else None,
            "guard": summary.get("guard"), "recovery_events": summary.get("recovery_events"),
            "selected_checkpoint": {k: v for k, v in (select_checkpoint(run["evaluations"]) or {}).items() if k != "outcomes"},
            "collision_model": summary.get("environment_identity", {}).get("collision_model"),
            "initialization": summary.get("initialization")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--uvf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {"base": load_run(args.base), "uvf": load_run(args.uvf)}
    report: dict[str, Any] = {"variants": {name: describe(run) for name, run in runs.items()}}
    paired = []
    base_evals = {e["after_episode"]: e for e in runs["base"]["evaluations"]}
    for evaluation in runs["uvf"]["evaluations"]:
        other = base_evals.get(evaluation["after_episode"])
        if other is None:
            continue
        both = sorted(set(evaluation["outcomes"]) & set(other["outcomes"]))
        paired.append({"after_episode": evaluation["after_episode"], "scenarios": len(both),
                       "only_base_contact": sum(other["outcomes"][s] == "target_contact" != evaluation["outcomes"][s] for s in both),
                       "only_uvf_contact": sum(evaluation["outcomes"][s] == "target_contact" != other["outcomes"][s] for s in both)})
    report["paired_by_evaluation"] = paired
    report["caveat"] = "1 seed por variante: resultado exploratório, sem inferência estatística"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, data in report["variants"].items():
        print(name, data["status"], "inicial:", data["initial_evaluation_before_actor_updates"] and
              round(data["initial_evaluation_before_actor_updates"]["contact_rate"], 3),
              "selecionado:", data["selected_checkpoint"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
