#!/usr/bin/env python3
"""Etapa 24C: relatório do DDPG original (piloto e campanha), somente leitura.

``generate`` grava em ``<estado>/results/``: summary.json, runs.csv,
evaluations.csv, training_blocks.csv, gráficos PNG e report.md. No piloto,
calcula os critérios P1-P6 e o veredito pré-registrados
(docs/STAGE24C_DDPG_PREREGISTRATION.md, seção 8). ``pack`` gera o ZIP com
manifesto interno e .sha256. Campanhas sintéticas são marcadas em tudo.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
import zipfile
from pathlib import Path
from typing import Any

from tools.stage21_orchestrator import evaluation_records, select_checkpoint
from tools.stage23_report import LIGHT_SUFFIXES, _sha256, verify_pack  # noqa: F401  (verify_pack reexportado)

ROBOT_HALF_EXTENT_M = 0.0375
BALL_RADIUS_M = 0.0215
GAP_THRESHOLD_M = 0.05
UPDATE_AFTER_STEPS = 256


def _load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def mean_std(values: list[float | None]) -> dict[str, Any] | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"n": len(values), "mean": statistics.fmean(values),
            "std_ddof1": statistics.stdev(values) if len(values) > 1 else None}


def square_circle_gap(rx: float, ry: float, theta: float, bx: float, by: float) -> float:
    """Folga entre o chassi (quadrado orientado) e a superfície da bola; 0 ou menos = contato."""

    dx, dy = bx - rx, by - ry
    cosine, sine = math.cos(-theta), math.sin(-theta)
    lx, ly = dx * cosine - dy * sine, dx * sine + dy * cosine
    cx = min(max(lx, -ROBOT_HALF_EXTENT_M), ROBOT_HALF_EXTENT_M)
    cy = min(max(ly, -ROBOT_HALF_EXTENT_M), ROBOT_HALF_EXTENT_M)
    return math.hypot(lx - cx, ly - cy) - BALL_RADIUS_M


def gap_metrics(csv_path: Path) -> dict[str, Any]:
    """Métrica secundária de 5 cm, a partir da trajetória de uma avaliação."""

    per_episode: dict[str, dict[str, float]] = {}
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                rx, ry, th = float(row["robot_x"]), float(row["robot_y"]), float(row["robot_orientation"])
                bx, by = float(row["target_x"]), float(row["target_y"])
            except (KeyError, TypeError, ValueError):
                continue
            item = per_episode.setdefault(row["scenario_id"], {"min_gap": math.inf, "min_center": math.inf})
            item["min_gap"] = min(item["min_gap"], max(0.0, square_circle_gap(rx, ry, th, bx, by)))
            item["min_center"] = min(item["min_center"], math.hypot(bx - rx, by - ry))
    if not per_episode:
        return {"episodes": 0, "within_5cm_gap": None, "within_5cm_gap_rate": None, "mean_min_gap_m": None,
                "center_distance_lt_5cm": None}
    gaps = [v["min_gap"] for v in per_episode.values()]
    centers = [v["min_center"] for v in per_episode.values()]
    within = sum(g <= GAP_THRESHOLD_M for g in gaps)
    return {"episodes": len(gaps), "within_5cm_gap": within, "within_5cm_gap_rate": within / len(gaps),
            "mean_min_gap_m": _mean(gaps), "mean_min_center_distance_m": _mean(centers),
            "center_distance_lt_5cm": sum(c < 0.05 for c in centers)}


def weights_changed(run_dir: Path) -> dict[str, Any]:
    """P3: Actor e Critic do checkpoint inicial (aleatório) x último checkpoint de fronteira."""

    from vsss_ai.ddpg.checkpoint import read_checkpoint

    checkpoints = run_dir / "checkpoints"
    initial = checkpoints / "episode_0000.pt"
    candidates = sorted((p for p in checkpoints.glob("*.pt") if p.name != "episode_0000.pt"
                         and not p.name.startswith("interrupted_diagnostic")), key=lambda p: p.stat().st_mtime) \
        if checkpoints.exists() else []
    if not initial.exists() or not candidates:
        return {"available": False}
    first = read_checkpoint(initial)["agent"]
    last_path = candidates[-1]
    last = read_checkpoint(last_path)["agent"]

    def distance(name: str) -> float:
        return float(sum(float((last[name][k].float() - first[name][k].float()).abs().sum()) for k in first[name]))

    return {"available": True, "compared": [initial.name, last_path.name],
            "actor_l1_change": distance("actor"), "critic_l1_change": distance("critic")}


def analyze_run(campaign: Any, run: dict[str, Any]) -> dict[str, Any]:
    from tools.stage23_orchestrator import run_state

    run_dir = campaign.run_dir(run)
    state = run_state(run_dir, run["episodes"])
    summary = _load(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {}
    episodes = summary.get("episodes", [])
    aggregate = summary.get("aggregate") or {}
    records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
    for record in records:
        trajectory = run_dir / "evaluations" / f"episode_{record['after_episode']:04d}.csv"
        document = _load(run_dir / "evaluations" / f"episode_{record['after_episode']:04d}.json")
        record["numerical_anomalies"] = int(document.get("aggregate", {}).get("numerical_anomalies", 0))
        record["secondary_5cm"] = gap_metrics(trajectory) if trajectory.exists() else None
    by_episode = {r["after_episode"]: r for r in records}
    completed = len(episodes) == run["episodes"]
    guard_events = state.get("guard_events") or []
    q = [e["mean_q"] for e in episodes if e.get("mean_q") is not None]
    successes = [bool(e["success"]) for e in episodes]
    block = int(campaign.protocol.get("evaluation_every_episodes", 100))
    blocks = []
    for start in range(0, len(episodes), block):
        part = episodes[start:start + block]
        steps_success = [e["steps"] for e in part if e["success"]]
        blocks.append({
            "run_key": run["run_key"], "first_episode": start + 1, "last_episode": start + len(part),
            "training_contact_rate_with_exploration": sum(e["success"] for e in part) / len(part),
            "obstacle_collisions": sum(e["collision"] for e in part), "wall_collisions": sum(e["wall_collision"] for e in part),
            "timeouts": sum(e["termination_reason"] == "time_limit" for e in part),
            "mean_steps": _mean([e["steps"] for e in part]), "mean_steps_to_contact": _mean(steps_success),
            "mean_return": _mean([e["total_reward"] for e in part]),
            "mean_base_component": _mean([e.get("base_reward_total", 0.0) for e in part]),
            "mean_uvf_component": _mean([e.get("uvf_reward_total", 0.0) for e in part]),
            "mean_q": _mean([e["mean_q"] for e in part if e.get("mean_q") is not None]),
            "mean_actor_loss": _mean([e["mean_actor_loss"] for e in part if e.get("mean_actor_loss") is not None]),
            "mean_critic_loss": _mean([e["mean_critic_loss"] for e in part if e.get("mean_critic_loss") is not None]),
        })
    env_steps = aggregate.get("environment_steps")
    update_steps = aggregate.get("update_steps")
    anomalies = int(aggregate.get("numerical_anomalies", 0)) + sum(r["numerical_anomalies"] for r in records)
    finite = all(v is None or math.isfinite(v) for e in episodes
                 for v in (e.get("mean_q"), e.get("mean_actor_loss"), e.get("mean_critic_loss")))
    weights = weights_changed(run_dir) if not campaign.synthetic else {"available": False, "synthetic": True}
    if run["variant"] == "base":
        reward_ok = bool(episodes) and all(e.get("uvf_reward_total", 0.0) == 0.0 for e in episodes)
    else:
        reward_ok = bool(episodes) and all(round(e.get("base_reward_total", 0.0), 9) in (-10.0, 0.0, 10.0) for e in episodes) \
            and any(e.get("uvf_reward_total", 0.0) != 0.0 for e in episodes)
    first100 = successes[:100]
    second100 = successes[100:200]
    eval0 = by_episode.get(0)
    later = [r for r in records if r["after_episode"] > 0]
    criteria = {
        "P1_completed": bool(completed and not guard_events and summary.get("status") == "completed"),
        "P2_numeric": bool(anomalies == 0 and finite and episodes),
        "P3_real_updates": bool(env_steps is not None and update_steps == max(0, env_steps - (UPDATE_AFTER_STEPS - 1))
                                and weights.get("available") and weights["actor_l1_change"] > 0
                                and weights["critic_l1_change"] > 0),
        "P4_reward": reward_ok,
        "P5_q_bound": bool(q and _mean(q[-20:]) is not None and _mean(q[-20:]) <= run["q_bound"]),
        "P6a_training_contact": bool(len(second100) == 100 and
                                     sum(second100) / 100 >= sum(first100) / 100 + 0.05),
        "P6b_deterministic_contact": bool(eval0 and later and
                                          max(r["contact_rate"] for r in later) >= eval0["contact_rate"] + 0.10),
    }
    criteria["P6_evolution"] = criteria["P6a_training_contact"] or criteria["P6b_deterministic_contact"]
    selected = select_checkpoint(records)
    last = records[-1] if records else None
    strip = lambda r: {k: v for k, v in r.items() if k != "outcomes"} if r else None  # noqa: E731
    return {
        "run_key": run["run_key"], "variant": run["variant"], "seed": run["seed"], "state": state["state"],
        "status": summary.get("status"), "planned_episodes": run["episodes"], "executed_episodes": len(episodes),
        "guard_events": guard_events, "recovery_events": state.get("recovery_events", []),
        "numerical_anomalies": anomalies, "environment_steps": env_steps, "update_steps": update_steps,
        "training_with_exploration": {k: aggregate.get(k) for k in ("successes", "obstacle_collisions", "wall_collisions",
                                                                   "timeouts")},
        "q": {"bound": run["q_bound"], "max_episode_mean_q": max(q) if q else None, "last20_mean_q": _mean(q[-20:]),
              "first20_mean_q": _mean(q[:20])},
        "weights": weights, "criteria": criteria,
        "evaluations": [strip(r) for r in records], "evaluation_episodes": sum(r["episodes"] for r in records),
        "initial_evaluation": strip(eval0), "last_evaluation": strip(last), "selected_checkpoint": strip(selected),
        "training_blocks": blocks, "per_episode_q": q,
        "per_episode_actor_loss": [e.get("mean_actor_loss") for e in episodes],
        "per_episode_critic_loss": [e.get("mean_critic_loss") for e in episodes],
        "per_episode_success": successes,
    }


def pilot_verdict(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    core = ("P1_completed", "P2_numeric", "P3_real_updates", "P4_reward", "P5_q_bound")
    failed = {key: [c for c in core if not r["criteria"][c]] for key, r in runs.items()}
    core_ok = all(not f for f in failed.values()) and len(runs) == 2
    evolution = [key for key, r in runs.items() if r["criteria"]["P6_evolution"]]
    if not core_ok:
        verdict = "NAO_APROVADO"
    elif evolution:
        verdict = "APTO_PARA_REVISAO_DA_CAMPANHA"
    else:
        verdict = "FUNCIONAL_SEM_SINAL_DE_APRENDIZADO"
    return {"verdict": verdict, "failed_core_criteria": failed, "evolution_signal_in": evolution,
            "note": "porta de funcionamento; não compara recompensas nem sustenta superioridade (1 seed, 20 cenários)"}


def uvf_reference(state_dir: Path) -> dict[str, Any] | None:
    path = state_dir / "uvf_reference" / "uvf_classic.json"
    if not path.exists():
        return None
    document = _load(path)
    episodes = document.get("episodes", [])
    reasons = [e.get("termination_reason") for e in episodes]
    n = len(episodes)
    gaps = gap_metrics(path.with_suffix(".csv")) if path.with_suffix(".csv").exists() else None
    return {"episodes": n, "contact_rate": reasons.count("target_contact") / n if n else None,
            "obstacle_collisions": reasons.count("collision"),
            "wall_collisions": reasons.count("wall_collision") + reasons.count("out_of_bounds"),
            "timeouts": reasons.count("time_limit"), "secondary_5cm": gaps}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                             for k, v in row.items()})


def _moving(values: list[float], window: int) -> list[float]:
    out, acc = [], []
    for value in values:
        acc.append(value)
        if len(acc) > window:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def _plots(results: Path, runs: dict[str, dict[str, Any]], banner: str, window: int) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []

    def figure(name: str, title: str, series: list[tuple[str, list[float], list[float]]], ylabel: str) -> None:
        fig, axis = plt.subplots(figsize=(8, 4.2))
        for label, xs, ys in series:
            if ys:
                axis.plot(xs, ys, label=label, linewidth=1.2)
        axis.set_title(f"{title}{banner}", fontsize=10)
        axis.set_xlabel("episódio de treino")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        if any(ys for _, _, ys in series):
            axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / name, dpi=110)
        plt.close(fig)
        written.append(name)

    def per_episode(key: str, transform=None) -> list[tuple[str, list[float], list[float]]]:
        series = []
        for run_key, run in runs.items():
            values = [v if v is not None else math.nan for v in run[key]]
            values = transform(values) if transform else values
            series.append((run_key, list(range(1, len(values) + 1)), values))
        return series

    figure("training_contact.png", f"Contato no treino (média móvel {window})",
           per_episode("per_episode_success", lambda v: _moving([float(x) for x in v], window)), "taxa de contato")
    figure("q_per_episode.png", "Q médio por episódio", per_episode("per_episode_q"), "Q")
    figure("actor_loss.png", "Perda do Actor (−Q)", per_episode("per_episode_actor_loss"), "perda")
    figure("critic_loss.png", "Perda do Critic (MSE)", per_episode("per_episode_critic_loss"), "perda")
    for name, key, label in (("evaluation_contact.png", "contact_rate", "taxa de contato"),
                             ("evaluation_collisions.png", "collision_rate", "taxa de colisão (adv.+parede)")):
        figure(name, f"Avaliação determinística: {label}",
               [(k, [e["after_episode"] for e in r["evaluations"]], [e[key] for e in r["evaluations"]]) for k, r in runs.items()],
               label)
    figure("evaluation_steps_to_contact.png", "Avaliação: passos até o contato (só sucessos)",
           [(k, [e["after_episode"] for e in r["evaluations"]],
             [e["mean_steps_to_contact"] if e["mean_steps_to_contact"] is not None else math.nan for e in r["evaluations"]])
            for k, r in runs.items()], "passos")
    return written


def generate(campaign: Any) -> Path:
    results = campaign.state_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    protocol = campaign.protocol
    banner = "  [SINTÉTICO — não científico]" if campaign.synthetic else ""
    runs = {run["run_key"]: analyze_run(campaign, run) for run in campaign.runs}
    verdict = pilot_verdict(runs) if protocol.get("kind") == "pilot" else None
    by_variant: dict[str, dict[str, Any]] = {}
    for variant in ("base", "uvf"):
        group = [r for r in runs.values() if r["variant"] == variant]
        by_variant[variant] = {
            "runs": [r["run_key"] for r in group],
            "last_evaluation_contact": mean_std([(r["last_evaluation"] or {}).get("contact_rate") for r in group]),
            "selected_checkpoint_contact": mean_std([(r["selected_checkpoint"] or {}).get("contact_rate") for r in group]),
            "last_evaluation_collision": mean_std([(r["last_evaluation"] or {}).get("collision_rate") for r in group]),
            "last20_mean_q": mean_std([r["q"]["last20_mean_q"] for r in group]),
        }
    paired = []
    for seed in sorted({r["seed"] for r in runs.values()}):
        pair = {r["variant"]: r for r in runs.values() if r["seed"] == seed}
        if len(pair) == 2:
            b, u = (pair["base"]["last_evaluation"] or {}), (pair["uvf"]["last_evaluation"] or {})
            paired.append({"seed": seed, "base_last_contact": b.get("contact_rate"), "uvf_last_contact": u.get("contact_rate"),
                           "difference_uvf_minus_base": (u["contact_rate"] - b["contact_rate"])
                           if b.get("contact_rate") is not None and u.get("contact_rate") is not None else None})
    document = {
        "SYNTHETIC": campaign.synthetic, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": protocol["protocol_id"], "kind": protocol.get("kind"),
        "planned_training_episodes": sum(r["planned_episodes"] for r in runs.values()),
        "executed_training_episodes": sum(r["executed_episodes"] for r in runs.values()),
        "evaluation_episodes": sum(r["evaluation_episodes"] for r in runs.values()),
        "pilot_verdict": verdict, "by_variant": by_variant, "paired_by_seed": paired,
        "uvf_classic_reference": uvf_reference(campaign.state_dir),
        "runs": {k: {kk: vv for kk, vv in r.items() if not kk.startswith("per_episode")} for k, r in runs.items()},
    }
    (results / "summary.json").write_text(json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n",
                                          encoding="utf-8")
    _write_csv(results / "runs.csv", [{k: v for k, v in r.items() if k not in ("evaluations", "training_blocks")
                                       and not k.startswith("per_episode")} for r in runs.values()])
    _write_csv(results / "evaluations.csv", [{"run_key": k, **e} for k, r in runs.items() for e in r["evaluations"]])
    _write_csv(results / "training_blocks.csv", [b for r in runs.values() for b in r["training_blocks"]])
    _write_csv(results / "paired_by_seed.csv", paired)
    plots = _plots(results, runs, banner, int(protocol.get("evaluation_every_episodes", 20)))

    lines = [f"# Etapa 24C — {'piloto' if protocol.get('kind') == 'pilot' else 'campanha'} DDPG original{banner}", "",
             f"Protocolo `{protocol['protocol_id']}`. Gerado em {document['generated_utc']}.", "",
             f"Episódios de treino: {document['executed_training_episodes']} de {document['planned_training_episodes']} "
             f"planejados; avaliações determinísticas: {document['evaluation_episodes']} episódios (contados à parte).", ""]
    if verdict:
        lines += [f"## Veredito pré-registrado: **{verdict['verdict']}**", "", verdict["note"], "",
                  "| Execução | P1 | P2 | P3 | P4 | P5 | P6a | P6b |", "|---|---|---|---|---|---|---|---|"]
        for key, r in runs.items():
            c = r["criteria"]
            lines.append(f"| {key} | " + " | ".join("sim" if c[n] else "não" for n in (
                "P1_completed", "P2_numeric", "P3_real_updates", "P4_reward", "P5_q_bound",
                "P6a_training_contact", "P6b_deterministic_contact")) + " |")
        lines.append("")
    lines += ["## Execuções", "", "| Execução | Estado | Episódios | Atualizações | Q últimos 20 (limite) | Guarda |",
              "|---|---|---|---|---|---|"]
    for key, r in runs.items():
        q20 = r["q"]["last20_mean_q"]
        lines.append(f"| {key} | {r['state']} | {r['executed_episodes']}/{r['planned_episodes']} | {r['update_steps']} | "
                     f"{q20 if q20 is None else round(q20, 3)} ({r['q']['bound']}) | {len(r['guard_events'])} |")
    lines += ["", "## Avaliações determinísticas (20 cenários de desenvolvimento)", "",
              "| Execução | Ep. | Contato | Colisões adv. | Parede | Timeouts | Passos até contato | Folga ≤ 5 cm |",
              "|---|---|---|---|---|---|---|---|"]
    for key, r in runs.items():
        for e in r["evaluations"]:
            gap = (e.get("secondary_5cm") or {}).get("within_5cm_gap")
            steps = e["mean_steps_to_contact"]
            gap_text = "—" if gap is None else "%d/%d" % (gap, e["episodes"])
            steps_text = "—" if steps is None else str(round(steps, 1))
            lines.append(f"| {key} | {e['after_episode']} | {e['contact_rate']:.2f} | {e['obstacle_collisions']} | "
                         f"{e['wall_collisions']} | {e['timeouts']} | {steps_text} | {gap_text} |")
    reference = document["uvf_classic_reference"]
    if reference:
        lines += ["", f"UVF clássico nos mesmos cenários (v2, sem aprendizado): contato {reference['contact_rate']:.2f}, "
                      f"colisões {reference['obstacle_collisions']}, parede {reference['wall_collisions']}, "
                      f"timeouts {reference['timeouts']}."]
    lines += ["", "## Por variante (média ± desvio-padrão amostral entre seeds)", ""]
    for variant, values in by_variant.items():
        lines.append(f"- {variant}: {json.dumps(values, ensure_ascii=False)}")
    lines += ["", "Retorno acumulado não é comparável entre variantes (escalas diferentes; pré-registro, seção 4).",
              "Sucesso = contato físico; a folga ≤ 5 cm é só métrica secundária.", "",
              "Gráficos: " + ", ".join(plots)]
    report = results / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def pack(campaign: Any, *, with_checkpoints: bool = False) -> Path:
    state_dir = campaign.state_dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = "results_stage24c_pilot" if campaign.protocol.get("kind") == "pilot" else "results_stage24c"
    archive_path = state_dir / f"{prefix}{'_SYNTHETIC' if campaign.synthetic else ''}_{stamp}.zip"
    chosen: set[Path] = set()
    if with_checkpoints:
        for run in campaign.runs:
            run_dir = campaign.run_dir(run)
            records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
            selected = select_checkpoint(records)
            names = ["episode_0000.pt", "final.pt"] + ([f"episode_{selected['after_episode']:04d}.pt"] if selected else [])
            chosen |= {run_dir / "checkpoints" / n for n in names if (run_dir / "checkpoints" / n).exists()}
    files = [p for p in sorted(state_dir.rglob("*")) if p.is_file()
             and not p.name.startswith("results_stage24c") and not p.name.endswith(".tmp") and p.name != "campaign.lock"
             and (p.suffix in LIGHT_SUFFIXES or p.name.endswith(".sha256.json") or p in chosen)]
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "SYNTHETIC": campaign.synthetic,
                "protocol_id": campaign.protocol["protocol_id"], "mode": "selected_checkpoints" if with_checkpoints else "light",
                "files": [{"path": p.relative_to(state_dir).as_posix(), "size_bytes": p.stat().st_size, "sha256": _sha256(p)}
                          for p in files]}
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(state_dir).as_posix())
        archive.writestr("RESULTS_MANIFEST.sha256.json", json.dumps(manifest, indent=2))
    Path(str(archive_path) + ".sha256").write_text(f"{_sha256(archive_path)}  {archive_path.name}\n", encoding="utf-8")
    return archive_path
