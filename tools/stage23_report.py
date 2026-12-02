#!/usr/bin/env python3
"""Etapa 23: consolidação automática dos resultados da campanha (somente leitura).

``generate`` grava em ``<estado>/results/``: summary.json, CSVs (execuções,
avaliações, blocos de treino, eventos da guarda, pares por seed, sonda dos
Critics), curvas PNG e report.md. ``pack`` gera o ZIP de resultados com
manifesto e o arquivo .sha256. Execuções interrompidas são rotuladas como tais;
campanhas sintéticas são marcadas em todos os artefatos.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

from tools.stage21_orchestrator import evaluation_records, select_checkpoint

TOLERANCE = 0.10
LIGHT_SUFFIXES = {".json", ".csv", ".png", ".jsonl", ".txt", ".log", ".md"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def mean_std(values: list[float]) -> dict[str, Any] | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": mean, "std": std, "values": values}


def _strip(record: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if record is None else {k: v for k, v in record.items() if k != "outcomes"}


def _probe_rows(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "stage22_probe.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def analyze_run(campaign: Any, run: dict[str, Any]) -> dict[str, Any]:
    from tools.stage23_orchestrator import run_state

    run_dir = campaign.run_dir(run)
    state = run_state(run_dir, run["episodes"])
    summary = _load(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {}
    episodes = summary.get("episodes", [])
    records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
    by_episode = {r["after_episode"]: r for r in records}
    initial = by_episode.get(0)
    final = by_episode.get(run["episodes"])
    last = records[-1] if records else None
    completed = len(episodes) == run["episodes"]
    guard_events = state.get("guard_events") or []
    anomalies = int((summary.get("aggregate") or {}).get("numerical_anomalies", 0))
    c0 = initial["contact_rate"] if initial else None
    k0 = initial["collision_rate"] if initial else None
    s0 = initial["mean_steps_to_contact"] if initial else None
    preserved = bool(completed and not guard_events and anomalies == 0 and final and c0 is not None
                     and final["contact_rate"] >= c0 - TOLERANCE and final["collision_rate"] <= k0 + TOLERANCE)
    improvement = bool(preserved and (
        (final["contact_rate"] >= c0 and final["collision_rate"] <= k0 and s0
         and final["mean_steps_to_contact"] is not None and final["mean_steps_to_contact"] <= 0.90 * s0)
        or final["contact_rate"] >= c0 + TOLERANCE))
    label = ("não iniciada" if state["state"] == "not_started" else
             "interrompida" if not completed else
             "preservada com indício de melhoria" if improvement else
             "preservada" if preserved else "degradada")
    not_executed_reason = None
    if not completed:
        not_executed_reason = {"stopped_by_guard": "parada científica da guarda (não retomada)",
                               "not_started": "não iniciada"}.get(state["state"], f"interrompida ({state['state']})")
    q = [e["mean_q"] for e in episodes if e.get("mean_q") is not None]
    size = int(campaign.protocol.get("report_block_episodes", 100))
    blocks = []
    for start in range(0, len(episodes), size):
        block = episodes[start:start + size]
        losses = [e["mean_critic_loss"] for e in block if e.get("mean_critic_loss") is not None]
        qs = [e["mean_q"] for e in block if e.get("mean_q") is not None]
        blocks.append({"run_key": run["run_key"], "first_episode": start + 1, "last_episode": start + len(block),
                       "training_contact_rate_with_exploration": sum(e["success"] for e in block) / len(block),
                       "obstacle_collisions": sum(e["collision"] for e in block),
                       "wall_collisions": sum(e["wall_collision"] for e in block),
                       "timeouts": sum(e["termination_reason"] == "time_limit" for e in block),
                       "mean_steps": sum(e["steps"] for e in block) / len(block),
                       "mean_return": sum(e["total_reward"] for e in block) / len(block),
                       "mean_critic_loss": _mean(losses), "mean_q": _mean(qs)})
    probe = _probe_rows(run_dir)
    probe_blocks = []
    for start in range(0, len(probe), size):
        block = probe[start:start + size]
        row = {"run_key": run["run_key"], "first_episode": start + 1, "last_episode": start + len(block)}
        for name in ("q1_mean", "q1_max", "q2_mean", "q_min_mean", "q_abs_gap_mean", "critic_grad_norm", "actor_rl_grad_norm",
                     "bc_loss_demonstrations", "deviation_from_bc16_mean_rad", "deviation_from_bc16_frac_gt_30deg",
                     "periodicity_gap_mean"):
            row[name] = _mean([_float(r.get(name)) for r in block])
        probe_blocks.append(row)
    early_aborts = sorted(p.name for p in run_dir.parent.glob(f"{run['run_key']}_early_abort_*")) if run_dir.parent.exists() else []
    return {
        "run_key": run["run_key"], "variant": run["variant"], "seed": run["seed"], "state": state["state"],
        "label": label, "planned_episodes": run["episodes"], "executed_episodes": len(episodes),
        "not_executed_episodes": run["episodes"] - len(episodes), "not_executed_reason": not_executed_reason,
        "guard_events": guard_events, "recovery_events": state.get("recovery_events", []),
        "early_aborts_preserved": early_aborts, "numerical_anomalies": anomalies,
        "training_with_exploration": {k: (summary.get("aggregate") or {}).get(k) for k in (
            "successes", "obstacle_collisions", "wall_collisions", "timeouts", "environment_steps", "update_steps")},
        "critic_updates": (summary.get("aggregate") or {}).get("update_steps"),
        "actor_updates": ((summary.get("aggregate") or {}).get("update_steps") or 0)
        // int((summary.get("algorithm") or {}).get("policy_delay", 2)),
        "q": {"max_episode_mean_q": max(q) if q else None, "last100_mean_q": _mean(q[-100:]),
              "last20_mean_q": _mean(q[-20:])},
        "evaluations": [_strip(r) for r in records], "evaluation_episodes": sum(r["episodes"] for r in records),
        "bc16_episode0": _strip(initial), "final_evaluation": _strip(final), "last_available_evaluation": _strip(last),
        "selected_checkpoint": _strip(select_checkpoint(records)),
        "classification": {"completed": completed, "preserved": preserved, "improvement_indication": improvement,
                           "reference": {"C0": c0, "K0": k0, "S0": s0}},
        "training_blocks": blocks, "probe_blocks": probe_blocks, "per_episode_q": q,
        "_outcomes_last": (last or {}).get("outcomes", {}),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def _plots(results: Path, runs: dict[str, dict[str, Any]], banner: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    style = {"base": "-", "uvf": "--"}
    specs = [
        ("training_contact.png", "Contato no treino (com exploração), blocos de 100 episódios",
         lambda r: ([b["last_episode"] for b in r["training_blocks"]],
                    [b["training_contact_rate_with_exploration"] for b in r["training_blocks"]]), "taxa de contato"),
        ("evaluation_contact.png", "Contato na avaliação determinística (20 cenários)",
         lambda r: ([e["after_episode"] for e in r["evaluations"]], [e["contact_rate"] for e in r["evaluations"]]),
         "taxa de contato"),
        ("evaluation_collisions.png", "Colisões na avaliação determinística (obstáculo + parede)",
         lambda r: ([e["after_episode"] for e in r["evaluations"]], [e["collision_rate"] for e in r["evaluations"]]),
         "taxa de colisão"),
        ("q_per_episode.png", "Q₁ médio por episódio (guarda: base 23,97; uvf 25,95)",
         lambda r: (list(range(1, len(r["per_episode_q"]) + 1)), r["per_episode_q"]), "Q médio"),
        ("deviation_from_bc16.png", "Desvio angular médio em relação ao BC16 (sonda)",
         lambda r: ([b["last_episode"] for b in r["probe_blocks"]],
                    [b["deviation_from_bc16_mean_rad"] for b in r["probe_blocks"]]), "rad"),
        ("q1_q2_probe.png", "Q₁ (contínuo) e Q₂ (tracejado fino) nos estados da sonda, média por bloco",
         lambda r: ([b["last_episode"] for b in r["probe_blocks"]], [b["q1_mean"] for b in r["probe_blocks"]]),
         "Q"),
        ("q_twin_gap.png", "|Q₁ − Q₂| médio nos estados da sonda",
         lambda r: ([b["last_episode"] for b in r["probe_blocks"]], [b["q_abs_gap_mean"] for b in r["probe_blocks"]]),
         "|Q₁ − Q₂|"),
        ("critic_grad_norm.png", "Norma do gradiente dos Critics (sonda, média por bloco)",
         lambda r: ([b["last_episode"] for b in r["probe_blocks"]], [b["critic_grad_norm"] for b in r["probe_blocks"]]),
         "norma"),
    ]
    for name, title, extract, ylabel in specs:
        figure, axis = plt.subplots(figsize=(9, 4.5))
        for run in runs.values():
            x, y = extract(run)
            if x:
                line, = axis.plot(x, y, style[run["variant"]], marker="." if len(x) < 40 else None,
                                  label=f"{run['run_key']} ({run['label']})")
                if name == "q1_q2_probe.png":
                    axis.plot(x, [b["q2_mean"] for b in run["probe_blocks"]], ":", color=line.get_color(), linewidth=1)
        axis.set_title(f"{banner}{title}")
        axis.set_xlabel("episódio")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(results / name, dpi=110)
        plt.close(figure)
        files.append(name)
    return files


def validation_verdict(runs: dict[str, dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    """Critérios pré-registrados da bateria de validação (bloco ``acceptance`` do protocolo)."""

    acceptance = protocol["acceptance"]
    tolerance = float(acceptance["contact_tolerance"])
    per_run = {}
    for key, run in runs.items():
        reference = run["classification"]["reference"]
        evaluations = run["evaluations"]
        checks = {
            "completed": run["classification"]["completed"],
            "no_guard_event": not run["guard_events"],
            "no_numerical_anomaly": run["numerical_anomalies"] == 0,
            "all_evaluations_within_tolerance": bool(evaluations) and reference["C0"] is not None
            and all(e["contact_rate"] >= reference["C0"] - tolerance for e in evaluations),
            "final_collision_within_tolerance": bool(run["final_evaluation"]) and reference["K0"] is not None
            and run["final_evaluation"]["collision_rate"] <= reference["K0"] + tolerance,
            "last20_q_within_theoretical_bound": run["q"]["last20_mean_q"] is not None
            and run["q"]["last20_mean_q"] <= float(acceptance["q_bound"][run["variant"]]),
        }
        per_run[key] = {"stable": all(checks.values()), "checks": checks, "label": run["label"],
                        "improvement_indication": run["classification"]["improvement_indication"]}
    consistency = {}
    for variant in ("base", "uvf"):
        labels = {runs[k]["label"] for k in runs if runs[k]["variant"] == variant}
        stable = {per_run[k]["stable"] for k in runs if runs[k]["variant"] == variant}
        consistency[variant] = {"labels": sorted(labels), "consistent_across_seeds": len(labels) == 1 and len(stable) == 1}
    all_stable = all(item["stable"] for item in per_run.values())
    return {
        "per_run": per_run, "consistency": consistency, "all_runs_stable": all_stable,
        "recommendation": ("ESTÁVEL: os critérios pré-registrados sustentam iniciar a campanha de 12.000 episódios "
                           "(decisão final do grupo)") if all_stable else
                          ("NÃO ESTÁVEL: ao menos uma execução falhou nos critérios; NÃO iniciar a campanha sem "
                           "decisão explícita do grupo"),
        "note": "preservação não é melhoria; 2 seeds por variante não permitem afirmar superioridade",
    }


def generate(campaign: Any) -> Path:
    from tools.stage23_orchestrator import campaign_status

    results = campaign.state_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    synthetic = campaign.synthetic
    banner = "[SINTÉTICO — NÃO CIENTÍFICO] " if synthetic else ""
    runs = {run["run_key"]: analyze_run(campaign, run) for run in campaign.runs}
    by_variant = {}
    for variant in ("base", "uvf"):
        items = [r for r in runs.values() if r["variant"] == variant]
        finals = [r["final_evaluation"] for r in items if r["final_evaluation"]]
        by_variant[variant] = {
            "runs": len(items), "completed_runs": sum(r["classification"]["completed"] for r in items),
            "interrupted_runs": sum(r["label"] == "interrompida" for r in items),
            "final_contact_rate": mean_std([f["contact_rate"] for f in finals]),
            "final_collision_rate": mean_std([f["collision_rate"] for f in finals]),
            "final_timeouts": mean_std([f["timeouts"] for f in finals]),
            "final_mean_steps_to_contact": mean_std([f["mean_steps_to_contact"] for f in finals
                                                     if f["mean_steps_to_contact"] is not None]),
            "selected_contact_rate": mean_std([r["selected_checkpoint"]["contact_rate"] for r in items
                                               if r["selected_checkpoint"]]),
            "bc16_episode0_contact_rate": mean_std([r["bc16_episode0"]["contact_rate"] for r in items
                                                    if r["bc16_episode0"]]),
            "note": "médias só sobre execuções com avaliação final (episódio planejado); interrompidas à parte",
        }
    pairs = []
    for seed in sorted({r["seed"] for r in runs.values()}):
        base = next((r for r in runs.values() if r["seed"] == seed and r["variant"] == "base"), None)
        uvf = next((r for r in runs.values() if r["seed"] == seed and r["variant"] == "uvf"), None)
        if not (base and uvf and base["_outcomes_last"] and uvf["_outcomes_last"]):
            continue
        common = sorted(set(base["_outcomes_last"]) & set(uvf["_outcomes_last"]))
        hit = lambda o, s: o[s] == "target_contact"  # noqa: E731
        pairs.append({
            "seed": seed, "base_evaluation_episode": base["last_available_evaluation"]["after_episode"],
            "uvf_evaluation_episode": uvf["last_available_evaluation"]["after_episode"],
            "both_final": bool(base["final_evaluation"] and uvf["final_evaluation"]),
            "base_contact": base["last_available_evaluation"]["contact_rate"],
            "uvf_contact": uvf["last_available_evaluation"]["contact_rate"],
            "uvf_minus_base_contact": uvf["last_available_evaluation"]["contact_rate"] - base["last_available_evaluation"]["contact_rate"],
            "scenarios": len(common), "only_base_contact": sum(hit(base["_outcomes_last"], s) and not hit(uvf["_outcomes_last"], s) for s in common),
            "only_uvf_contact": sum(hit(uvf["_outcomes_last"], s) and not hit(base["_outcomes_last"], s) for s in common)})
    status = campaign_status(campaign)
    planned = sum(r["planned_episodes"] for r in runs.values())
    executed = sum(r["executed_episodes"] for r in runs.values())
    guard_not_executed = sum(r["not_executed_episodes"] for r in runs.values() if r["state"] == "stopped_by_guard")
    document = {
        "SYNTHETIC": synthetic, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": campaign.protocol["protocol_id"], "campaign_state": status["campaign_state"],
        "campaign_reason": status["recorded_state"].get("reason"),
        "episodes": {"planned": planned, "executed": executed, "not_executed": planned - executed,
                     "not_executed_by_guard": guard_not_executed,
                     "not_executed_other": planned - executed - guard_not_executed,
                     "evaluation_episodes": sum(r["evaluation_episodes"] for r in runs.values())},
        "runs": {k: {kk: vv for kk, vv in v.items() if kk not in ("_outcomes_last", "per_episode_q")} for k, v in runs.items()},
        "by_variant": by_variant, "paired_by_seed": pairs,
        "validation_verdict": validation_verdict(runs, campaign.protocol) if campaign.protocol.get("acceptance") else None,
        "notes": ["avaliação determinística em 20 cenários de desenvolvimento; treino com exploração à parte",
                  "o Actor inicial BC16 recebe a direção UVF na observação 16D (ambas as variantes)",
                  f"n = {len({r['seed'] for r in runs.values()})} seeds por variante: resultados descritivos; "
                  "conjunto final reservado NÃO usado",
                  "execuções interrompidas não são contadas como completas"],
    }
    (results / "summary.json").write_text(json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    _write_csv(results / "runs.csv", [{
        "run_key": r["run_key"], "variant": r["variant"], "seed": r["seed"], "state": r["state"], "label": r["label"],
        "planned_episodes": r["planned_episodes"], "executed_episodes": r["executed_episodes"],
        "not_executed_episodes": r["not_executed_episodes"], "not_executed_reason": r["not_executed_reason"],
        "guard_events": len(r["guard_events"]), "C0": r["classification"]["reference"]["C0"],
        "final_contact": (r["final_evaluation"] or {}).get("contact_rate"),
        "last_eval_episode": (r["last_available_evaluation"] or {}).get("after_episode"),
        "last_eval_contact": (r["last_available_evaluation"] or {}).get("contact_rate"),
        "selected_episode": (r["selected_checkpoint"] or {}).get("after_episode"),
        "selected_contact": (r["selected_checkpoint"] or {}).get("contact_rate"),
        "max_episode_mean_q": r["q"]["max_episode_mean_q"], "last100_mean_q": r["q"]["last100_mean_q"],
        "synthetic": synthetic} for r in runs.values()])
    _write_csv(results / "evaluations.csv", [{"run_key": r["run_key"], "variant": r["variant"], "seed": r["seed"], **e}
                                             for r in runs.values() for e in r["evaluations"]])
    _write_csv(results / "training_blocks.csv", [b for r in runs.values() for b in r["training_blocks"]])
    _write_csv(results / "critic_probe_blocks.csv", [b for r in runs.values() for b in r["probe_blocks"]])
    _write_csv(results / "guard_events.csv", [{"run_key": r["run_key"], **e} for r in runs.values() for e in r["guard_events"]])
    _write_csv(results / "paired_by_seed.csv", pairs)
    plots = _plots(results, runs, banner)
    title = campaign.protocol.get("report_title", "Etapa 23 — Resultados da campanha TD3+BC online (base × uvf)")
    lines = [f"# {banner}{title}", ""]
    verdict = document["validation_verdict"]
    if verdict:
        lines += [f"**Veredito pré-registrado: {verdict['recommendation']}.** {verdict['note']}.", "",
                  "| Execução | Estável | Concluiu | Sem guarda | Avaliações ≥ C₀ − tol. | Colisão final ≤ K₀ + tol. | Q últimos 20 ≤ limite |",
                  "|---|---|---|---|---|---|---|"]
        for key, item in verdict["per_run"].items():
            c = item["checks"]
            yn = lambda v: "sim" if v else "**não**"  # noqa: E731
            lines.append(f"| {key} | {yn(item['stable'])} | {yn(c['completed'])} | {yn(c['no_guard_event'])} | "
                         f"{yn(c['all_evaluations_within_tolerance'])} | {yn(c['final_collision_within_tolerance'])} | "
                         f"{yn(c['last20_q_within_theoretical_bound'])} |")
        lines += ["", "Consistência entre seeds: " + "; ".join(
            f"{v}: {'consistente' if info['consistent_across_seeds'] else 'INCONSISTENTE'} ({', '.join(info['labels'])})"
            for v, info in verdict["consistency"].items()), ""]
    if synthetic:
        lines += ["> **CAMPANHA SINTÉTICA DE TESTE DA AUTOMAÇÃO. Estes números NÃO são resultados científicos.**", ""]
    lines += [f"Estado da campanha: **{status['campaign_state']}** — {status['recorded_state'].get('reason') or ''}", "",
              f"Episódios de treino: planejados {planned}, executados {executed}, não executados {planned - executed} "
              f"(por parada da guarda: {guard_not_executed}). Episódios de avaliação: {document['episodes']['evaluation_episodes']}.", "",
              "| # | Execução | Estado | Classificação | Episódios | C₀ | Contato última aval. (ep.) | Selecionado (ep., contato) | Guarda |",
              "|---|---|---|---|---|---|---|---|---|"]
    for run in campaign.runs:
        r = runs[run["run_key"]]
        last = r["last_available_evaluation"] or {}
        sel = r["selected_checkpoint"] or {}
        c0 = r["classification"]["reference"]["C0"]
        lines.append(f"| {run['order']} | {r['run_key']} | {r['state']} | {r['label']} | {r['executed_episodes']}/{r['planned_episodes']} | "
                     f"{'-' if c0 is None else f'{c0:.0%}'} | {'-' if not last else f'{last['contact_rate']:.0%} ({last['after_episode']})'} | "
                     f"{'-' if not sel else f'{sel['after_episode']}, {sel['contact_rate']:.0%}'} | {len(r['guard_events'])} |")
    lines += ["", "## Critics e Actor (último bloco da sonda; treino com exploração à parte)", "",
              "| Execução | Q₁ | Q₂ | \\|Q₁−Q₂\\| | Q médio últimos 20 ep. | Loss Critics (último bloco) | Atualizações Critic / Actor | Desvio do BC16 (rad) |",
              "|---|---|---|---|---|---|---|---|"]
    num = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    for run in campaign.runs:
        r = runs[run["run_key"]]
        probe = r["probe_blocks"][-1] if r["probe_blocks"] else {}
        block = r["training_blocks"][-1] if r["training_blocks"] else {}
        lines.append(f"| {r['run_key']} | {num(probe.get('q1_mean'), 2)} | {num(probe.get('q2_mean'), 2)} | "
                     f"{num(probe.get('q_abs_gap_mean'))} | {num(r['q']['last20_mean_q'], 2)} | {num(block.get('mean_critic_loss'))} | "
                     f"{r['critic_updates'] or 0} / {r['actor_updates']} | {num(probe.get('deviation_from_bc16_mean_rad'))} |")
    lines += ["", "## Treino com exploração (totais)", "",
              "| Execução | Contatos | Colisões obst. | Colisões parede | Timeouts | Passos |", "|---|---|---|---|---|---|"]
    for run in campaign.runs:
        t = runs[run["run_key"]]["training_with_exploration"]
        lines.append(f"| {run['run_key']} | {t.get('successes')} | {t.get('obstacle_collisions')} | {t.get('wall_collisions')} | "
                     f"{t.get('timeouts')} | {t.get('environment_steps')} |")
    lines += ["", "## Avaliações determinísticas (contato / colisões / timeouts / passos até o contato)", ""]
    for run in campaign.runs:
        r = runs[run["run_key"]]
        cells = [f"ep {e['after_episode']}: {e['contact_rate']:.0%} / {e['obstacle_collisions'] + e['wall_collisions']} / "
                 f"{e['timeouts']} / {num(e['mean_steps_to_contact'], 1)}" for e in r["evaluations"]]
        lines.append(f"- **{r['run_key']}**: " + ("; ".join(cells) if cells else "sem avaliações"))
    lines += ["", "## Por variante (só execuções com avaliação final)", "", "| Variante | Completas | Interrompidas | Contato final (média ± dp) | Colisão final | Contato selecionado |", "|---|---|---|---|---|---|"]
    fmt = lambda s: "-" if not s else f"{s['mean']:.3f} ± {s['std']:.3f} (n={s['n']})"  # noqa: E731
    for variant, info in by_variant.items():
        lines.append(f"| {variant} | {info['completed_runs']} | {info['interrupted_runs']} | {fmt(info['final_contact_rate'])} | "
                     f"{fmt(info['final_collision_rate'])} | {fmt(info['selected_contact_rate'])} |")
    lines += ["", "## Pares por seed (última avaliação disponível)", "", "| Seed | Base | UVF | UVF − base | Só base | Só UVF | Ambas finais |", "|---|---|---|---|---|---|---|"]
    for p in pairs:
        lines.append(f"| {p['seed']} | {p['base_contact']:.0%} | {p['uvf_contact']:.0%} | {p['uvf_minus_base_contact']:+.0%} | "
                     f"{p['only_base_contact']} | {p['only_uvf_contact']} | {'sim' if p['both_final'] else 'não'} |")
    lines += ["", "## Notas", ""] + [f"- {n}" for n in document["notes"]] + ["", "Curvas: " + ", ".join(plots), ""]
    report = results / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def pack(campaign: Any, *, with_checkpoints: bool = False) -> Path:
    state_dir = campaign.state_dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"results_stage23{'_SYNTHETIC' if campaign.synthetic else ''}_{stamp}.zip"
    archive_path = state_dir / name
    chosen: set[Path] = set()
    if with_checkpoints:
        for run in campaign.runs:
            run_dir = campaign.run_dir(run)
            checkpoints = run_dir / "checkpoints"
            records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
            selected = select_checkpoint(records)
            names = ["episode_0000.pt", "final.pt"] + ([f"episode_{selected['after_episode']:04d}.pt"] if selected else [])
            chosen |= {checkpoints / n for n in names if (checkpoints / n).exists()}
    files = []
    for path in sorted(p for p in state_dir.rglob("*") if p.is_file()):
        if path.name.startswith("results_stage23") or path.name.endswith(".tmp") or path.name == "campaign.lock":
            continue
        light = path.suffix in LIGHT_SUFFIXES or path.name.endswith(".sha256.json")
        if light or path in chosen:
            files.append(path)
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "SYNTHETIC": campaign.synthetic,
                "protocol_id": campaign.protocol["protocol_id"],
                "mode": "selected_checkpoints" if with_checkpoints else "light",
                "files": [{"path": p.relative_to(state_dir).as_posix(), "size_bytes": p.stat().st_size, "sha256": _sha256(p)}
                          for p in files]}
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(state_dir).as_posix())
        archive.writestr("RESULTS_MANIFEST.sha256.json", json.dumps(manifest, indent=2))
    digest = _sha256(archive_path)
    Path(str(archive_path) + ".sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return archive_path


def verify_pack(archive_path: Path) -> list[str]:
    """Confere o .sha256 do ZIP e o SHA-256 de cada arquivo do manifesto interno."""

    problems = []
    expected = Path(str(archive_path) + ".sha256").read_text(encoding="utf-8").split()[0]
    if _sha256(archive_path) != expected:
        problems.append("SHA-256 do ZIP difere do arquivo .sha256")
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("RESULTS_MANIFEST.sha256.json"))
        for entry in manifest["files"]:
            if hashlib.sha256(archive.read(entry["path"])).hexdigest() != entry["sha256"]:
                problems.append(f"conteúdo divergente: {entry['path']}")
    return problems
