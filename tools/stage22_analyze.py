#!/usr/bin/env python3
"""Etapa 22: aplica os critérios pré-registrados (seção 9) aos pilotos A/B/C.

Somente leitura. Usa as mesmas regras de registro e de seleção de checkpoint da
Etapa 21 (``tools/stage21_orchestrator.py``). Grava ``logs/stage22/stage22_results.json``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.stage21_orchestrator import evaluation_records, select_checkpoint  # noqa: E402

PROTOCOL = json.loads((ROOT / "configs" / "stage22_protocol_v1.json").read_text(encoding="utf-8"))
BASE = ROOT / "logs" / "stage22"
BOUND = float(PROTOCOL["guard"]["theoretical_return_bound"])
TOLERANCE = 0.10


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def _strip(record: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if record is None else {k: v for k, v in record.items() if k != "outcomes"}


def probe_summary(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "stage22_probe.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None

    def column(name: str) -> list[float]:
        return [float(r[name]) for r in rows if r.get(name) not in (None, "", "None")]

    summary: dict[str, Any] = {"episodes": len(rows)}
    for name in ("q1_mean", "q1_max", "q2_mean", "q_min_mean", "q_abs_gap_mean", "critic_grad_norm",
                 "actor_rl_grad_norm", "bc_loss_demonstrations", "deviation_from_bc16_mean_rad",
                 "deviation_from_bc16_p90_rad", "deviation_from_bc16_frac_gt_30deg", "periodicity_gap_mean",
                 "periodicity_gap_max", "dq_da_abs_at_plus_pi", "dq_da_abs_at_minus_pi", "actor_frac_near_pi"):
        values = column(name)
        if values:
            summary[name] = {"first": values[0], "last": values[-1], "max": max(values),
                             "last20_mean": _mean(values[-20:])}
    return summary


def analyze_run(run_dir: Path, target_episodes: int = 100) -> dict[str, Any]:
    if not (run_dir / "summary.json").exists():
        return {"present": False}
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = summary.get("episodes", [])
    q = [e["mean_q"] for e in episodes if e.get("mean_q") is not None]
    guard_events = (summary.get("guard") or {}).get("events") or []
    records = evaluation_records(run_dir)
    by_episode = {r["after_episode"]: r for r in records}
    initial, final = by_episode.get(0), by_episode.get(target_episodes)
    # Pré-registro 9.1/9.4: "concluir" = registrar os 100 episódios; uma guarda que
    # dispara no último episódio não torna a execução interrompida (ela é avaliada
    # por 9.2, que exige ausência de evento de guarda).
    completed = len(episodes) == target_episodes and summary.get("status") in ("completed", "stopped_safely")
    anomalies = int(summary["aggregate"].get("numerical_anomalies", 0))
    result: dict[str, Any] = {
        "present": True, "status": summary.get("status"), "episodes": len(episodes),
        "guard_events": guard_events, "numerical_anomalies": anomalies,
        "training_with_exploration": {k: summary["aggregate"][k] for k in (
            "successes", "obstacle_collisions", "wall_collisions", "timeouts", "environment_steps", "update_steps")},
        "q": {"max_episode_mean_q": max(q) if q else None, "last20_mean_q": _mean(q[-20:]),
              "fraction_episodes_above_bound": (sum(v > BOUND for v in q) / len(q)) if q else None,
              "per_episode": q},
        "evaluations": [_strip(r) for r in records],
        "initial_evaluation": _strip(initial), "final_evaluation": _strip(final),
        "last_available_evaluation": _strip(records[-1]) if records else None,
        "selected_checkpoint": _strip(select_checkpoint(records)),
        "probe": probe_summary(run_dir),
        "evaluation_episodes": sum(r["episodes"] for r in records),
        "_outcomes": {r["after_episode"]: r["outcomes"] for r in records},
    }
    interrupted = not completed
    c0 = initial["contact_rate"] if initial else None
    k0 = initial["collision_rate"] if initial else None
    s0 = initial["mean_steps_to_contact"] if initial else None
    preserved = bool(not interrupted and not guard_events and anomalies == 0 and final and c0 is not None
                     and final["contact_rate"] >= c0 - TOLERANCE and final["collision_rate"] <= k0 + TOLERANCE)
    improvement = bool(preserved and (
        (final["contact_rate"] >= c0 and final["collision_rate"] <= k0 and s0 and final["mean_steps_to_contact"]
         is not None and final["mean_steps_to_contact"] <= 0.90 * s0)
        or final["contact_rate"] >= c0 + TOLERANCE))
    eligible = bool(preserved and all(r["contact_rate"] >= c0 - TOLERANCE for r in records)
                    and result["q"]["last20_mean_q"] is not None and result["q"]["last20_mean_q"] <= BOUND
                    and not guard_events)
    result["classification"] = {
        "interrupted_9_1": interrupted, "preserved_9_2": preserved, "improvement_indication_9_3": improvement,
        "degraded_9_4": bool(completed and not preserved), "eligible_for_larger_campaign_9_6": eligible,
        "label": ("interrompida" if interrupted else "preservada com indício de melhoria" if improvement
                  else "preservada" if preserved else "degradada"),
        "reference": {"C0": c0, "K0": k0, "S0": s0},
    }
    return result


def overestimation_9_5(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    qa, qb = a["q"]["per_episode"], b["q"]["per_episode"]
    common = min(len(qa), len(qb))
    window_a, window_b = _mean(qa[max(0, common - 20):common]), _mean(qb[max(0, common - 20):common])
    a_q_guard = any("Q médio" in e["reason"] for e in a["guard_events"])
    b_q_guard = any("Q médio" in e["reason"] for e in b["guard_events"])
    reduced = bool((window_a and window_b is not None and window_b <= 0.75 * window_a) or (a_q_guard and not b_q_guard))
    return {"common_episodes": common, "A_last20_common_mean_q": window_a, "B_last20_common_mean_q": window_b,
            "A_stopped_by_q_guard": a_q_guard, "B_stopped_by_q_guard": b_q_guard, "td3_reduced_overestimation": reduced}


def paired(x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any] | None:
    episode_x = max(x["_outcomes"]) if x.get("_outcomes") else None
    episode_y = max(y["_outcomes"]) if y.get("_outcomes") else None
    if episode_x is None or episode_y is None:
        return None
    ox, oy = x["_outcomes"][episode_x], y["_outcomes"][episode_y]
    shared = sorted(set(ox) & set(oy))
    hit = lambda o, s: o[s] == "target_contact"  # noqa: E731
    return {"evaluation_x": episode_x, "evaluation_y": episode_y, "scenarios": len(shared),
            "only_x_contact": sum(hit(ox, s) and not hit(oy, s) for s in shared),
            "only_y_contact": sum(hit(oy, s) and not hit(ox, s) for s in shared),
            "both_contact": sum(hit(ox, s) and hit(oy, s) for s in shared)}


def main() -> int:
    variants = {letter: analyze_run(BASE / "runs" / f"{letter}_{info['name']}")
                for letter, info in PROTOCOL["variants"].items()}
    present = {k: v for k, v in variants.items() if v.get("present")}
    historical = {}
    for seed in (0, 1, 2):
        run = analyze_run(ROOT / "logs" / "stage21" / "runs" / f"base_seed{seed}", target_episodes=2000)
        if run.get("present"):
            historical[f"stage21_base_seed{seed}"] = {
                "episodes": run["episodes"], "guard_events": run["guard_events"],
                "initial_contact": (run["initial_evaluation"] or {}).get("contact_rate"),
                "last_evaluation": run["last_available_evaluation"], "q_max": run["q"]["max_episode_mean_q"],
                "q_per_episode_first100": run["q"]["per_episode"][:100]}
    comparisons: dict[str, Any] = {}
    if "A" in present and "B" in present:
        comparisons["overestimation_A_vs_B_9_5"] = overestimation_9_5(present["A"], present["B"])
    for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
        if x in present and y in present:
            comparisons[f"paired_{x}_vs_{y}"] = paired(present[x], present[y])
    for letter, run in present.items():
        outcomes = run["_outcomes"]
        if 0 in outcomes and len(outcomes) > 1:
            comparisons[f"paired_{letter}_last_vs_episode0"] = paired({"_outcomes": {max(outcomes): outcomes[max(outcomes)]}},
                                                                      {"_outcomes": {0: outcomes[0]}})
    eligible = [k for k in ("A", "B", "C") if present.get(k, {}).get("classification", {}).get("eligible_for_larger_campaign_9_6")]
    improved = [k for k in eligible if present[k]["classification"]["improvement_indication_9_3"]]
    if not eligible:
        recommendation = None
    elif improved and improved[0] != eligible[0] and not present[eligible[0]]["classification"]["improvement_indication_9_3"]:
        recommendation = improved[0]
    else:
        recommendation = eligible[0]
    budget = {k: v["episodes"] for k, v in present.items()}
    document = {
        "protocol_id": PROTOCOL["protocol_id"], "theoretical_return_bound": BOUND,
        "variants": {k: {kk: vv for kk, vv in v.items() if kk != "_outcomes"} for k, v in variants.items()},
        "comparisons": comparisons, "historical_stage21_base": historical,
        "eligible_9_6": eligible, "recommended_variant_9_6": recommendation,
        "budget": {"training_episodes": budget, "total": sum(budget.values()),
                   "evaluation_episodes": {k: v["evaluation_episodes"] for k, v in present.items()},
                   "max_total": PROTOCOL["budget"]["max_training_episodes_total"]},
    }
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "stage22_results.json").write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    table = {k: {"label": v["classification"]["label"], "episodes": v["episodes"],
                 "C0": v["classification"]["reference"]["C0"],
                 "final_contact": (v["final_evaluation"] or {}).get("contact_rate"),
                 "last_eval": (v["last_available_evaluation"] or {}).get("after_episode"),
                 "last_eval_contact": (v["last_available_evaluation"] or {}).get("contact_rate"),
                 "q_last20": v["q"]["last20_mean_q"], "q_max": v["q"]["max_episode_mean_q"]}
             for k, v in present.items()}
    print(json.dumps({"variants": table, "eligible": eligible, "recommended": recommendation,
                      "comparisons": comparisons}, indent=2, ensure_ascii=False, default=str))
    print(f"relatório: {BASE / 'stage22_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
