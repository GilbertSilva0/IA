#!/usr/bin/env python3
"""Etapa 21: orquestração do piloto (relatório/porta) e das 6 execuções definitivas.

Subcomandos:
  pilot-report  resume o piloto 20B e aplica a porta pré-registrada (G1-G5)
  plan          mostra o que 'run' faria (nada é executado)
  run           executa sequencialmente as 6 execuções (exige porta aprovada ou
                decisão explícita e --i-authorize-stage21-training)
  status        tabela de acompanhamento das 6 execuções
  stop          pede parada segura da execução ativa e impede a próxima
  summary       relatório consolidado (curvas, avaliações, pares, média/desvio)
  freeze        congela os checkpoints selecionados (pré-requisito da avaliação final)

Reutiliza ddpg/train.py (checkpoints atômicos, retomada íntegra, guarda) e
tools/stage20b_prepare_initialization.py (aquecimento equivalente do Critic).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs" / "stage21_definitive_protocol_v1.json"
PILOT_PROTOCOL_PATH = ROOT / "configs" / "stage20b_pilot_protocol_v1.json"
STATE_DIR = ROOT / "logs" / "stage21"
GATE_PATH = STATE_DIR / "pilot_gate.json"
OVERRIDE_PATH = STATE_DIR / "PILOT_OVERRIDE_DECISION.json"
ORCHESTRATOR_STOP = STATE_DIR / "STOP_ORCHESTRATOR"
PILOT_RUNS = ROOT / "logs" / "stage20b_pilot"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


# ------------------------------------------------------------- leitura de execuções

def evaluation_records(run_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted((run_dir / "evaluations").glob("episode_*.json")):
        document = load_json(path)
        episodes = document["episodes"]
        n = len(episodes)
        reasons = [e["termination_reason"] for e in episodes]
        steps = [e["steps"] for e in episodes if e["termination_reason"] == "target_contact"]
        records.append({
            "after_episode": int(document["after_episode"]), "episodes": n,
            "contact_rate": reasons.count("target_contact") / n if n else math.nan,
            "obstacle_collisions": reasons.count("collision"),
            "wall_collisions": reasons.count("wall_collision") + reasons.count("out_of_bounds"),
            "timeouts": reasons.count("time_limit"),
            "collision_rate": (reasons.count("collision") + reasons.count("wall_collision") + reasons.count("out_of_bounds")) / n if n else math.nan,
            "mean_steps_to_contact": sum(steps) / len(steps) if steps else None,
            "outcomes": {e["scenario_id"]: e["termination_reason"] for e in episodes},
        })
    return records


def select_checkpoint(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Regra pré-registrada (20B/21): maior contato; menor colisão; mais cedo."""

    if not records:
        return None
    return sorted(records, key=lambda r: (-r["contact_rate"], r["collision_rate"], r["after_episode"]))[0]


def latest_checkpoint(run_dir: Path) -> str | None:
    candidates = sorted((run_dir / "checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime)
    return candidates[-1].name if candidates else None


def run_state(run_dir: Path, episodes_target: int) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        has_checkpoint = (run_dir / "checkpoints").exists() and any((run_dir / "checkpoints").glob("*.pt"))
        return {"state": "interrupted_before_first_summary" if has_checkpoint else "not_started", "episodes": 0}
    summary = load_json(summary_path)
    guard_events = (summary.get("guard") or {}).get("events") or []
    episodes = len(summary.get("episodes", []))
    status = summary.get("status")
    if status == "completed" and episodes >= episodes_target:
        state = "completed"
    elif guard_events:
        state = "stopped_by_guard"
    elif status == "stopped_safely":
        state = "stopped_by_request"
    elif status == "failed":
        state = "failed"
    else:
        state = "interrupted"  # 'running' sem processo: queda de energia, kill etc.
    return {"state": state, "status": status, "episodes": episodes, "guard_events": guard_events,
            "recovery_events": summary.get("recovery_events", [])}


# ------------------------------------------------------------------ pilot-report

def pilot_report(_args: argparse.Namespace) -> int:
    protocol = load_json(PROTOCOL_PATH)
    pilot = load_json(PILOT_PROTOCOL_PATH)
    report: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).isoformat(), "variants": {},
                              "gate_rule": protocol["pilot_gate"]}
    failures: list[str] = []
    for variant in ("base", "uvf"):
        run_dir = PILOT_RUNS / f"run_{variant}"
        if not (run_dir / "summary.json").exists():
            failures.append(f"{variant}: piloto não executado")
            report["variants"][variant] = {"present": False}
            continue
        summary = load_json(run_dir / "summary.json")
        guard_limit = load_json(ROOT / pilot["variants"][variant]["guard"])["max_episode_mean_q"]
        records = evaluation_records(run_dir)
        initial = next((r for r in records if r["after_episode"] == 0), None)
        last = next((r for r in records if r["after_episode"] == 100), None)
        q_values = [e["mean_q"] for e in summary.get("episodes", []) if e.get("mean_q") is not None]
        state = run_state(run_dir, 100)
        criteria = {
            "G1_completed": state["state"] == "completed",
            "G2_no_guard": not state.get("guard_events"),
            "G3_numeric": summary["aggregate"].get("numerical_anomalies", 0) == 0,
            "G4_no_large_degradation": bool(initial and last and last["contact_rate"] >= initial["contact_rate"] - 0.20),
            "G5_q_bound": bool(q_values) and max(q_values) <= guard_limit,
        }
        failures += [f"{variant}:{name}" for name, ok in criteria.items() if not ok]
        report["variants"][variant] = {
            "present": True, "state": state, "criteria": criteria,
            "initial_evaluation_episode0": {k: v for k, v in (initial or {}).items() if k != "outcomes"},
            "final_evaluation_episode100": {k: v for k, v in (last or {}).items() if k != "outcomes"},
            "contact_change_vs_episode0": (last["contact_rate"] - initial["contact_rate"]) if initial and last else None,
            "all_evaluations": [{k: v for k, v in r.items() if k != "outcomes"} for r in records],
            "selected_checkpoint": {k: v for k, v in (select_checkpoint(records) or {}).items() if k != "outcomes"},
            "q": {"max_episode_mean_q": max(q_values) if q_values else None,
                  "last20_mean_q": sum(q_values[-20:]) / len(q_values[-20:]) if q_values else None,
                  "guard_limit": guard_limit},
            "training": {k: summary["aggregate"][k] for k in ("episodes", "successes", "obstacle_collisions",
                                                              "wall_collisions", "timeouts", "environment_steps",
                                                              "update_steps")},
        }
    report["failed_criteria"] = failures
    report["approved"] = not failures
    report["bc16_reference"] = "episódio 0 de cada variante = BC16 (mesmo Actor) com Critic aquecido; métricas acima"
    write_json(GATE_PATH, report)
    print(json.dumps({"approved": report["approved"], "failed_criteria": failures,
                      "variants": {v: {k: d.get(k) for k in ("criteria", "contact_change_vs_episode0", "selected_checkpoint")}
                                   for v, d in report["variants"].items()}}, indent=2, ensure_ascii=False, default=str))
    print(f"relatório: {GATE_PATH}")
    return 0


def gate_allows_training() -> tuple[bool, str]:
    if not GATE_PATH.exists():
        return False, "rode 'pilot-report' primeiro"
    gate = load_json(GATE_PATH)
    if gate.get("approved"):
        return True, "piloto aprovado pela porta pré-registrada"
    if not OVERRIDE_PATH.exists():
        return False, f"piloto NÃO aprovado ({gate['failed_criteria']}); decisão explícita exigida em {OVERRIDE_PATH}"
    decision = load_json(OVERRIDE_PATH)
    required = {"decided_by", "date", "justification", "acknowledged_failed_criteria"}
    if not required <= set(decision) or not str(decision.get("justification", "")).strip():
        return False, f"decisão incompleta: campos obrigatórios {sorted(required)}"
    if sorted(decision["acknowledged_failed_criteria"]) != sorted(gate["failed_criteria"]):
        return False, "a decisão deve listar exatamente os critérios reprovados no pilot_gate.json"
    return True, f"piloto não aprovado; prosseguindo por decisão explícita de {decision['decided_by']}"


# ---------------------------------------------------------------------- plan/run

def verify_hashes(protocol: dict[str, Any]) -> list[str]:
    problems = []
    checks = [(protocol["actor"]["checkpoint"], protocol["actor"]["sha256"]),
              (protocol["warmup_dataset"]["path"], protocol["warmup_dataset"]["sha256"]),
              (protocol["evaluation"]["scenarios"], protocol["evaluation"]["scenarios_sha256"])]
    for run in protocol["runs"]:
        checks += [(run["profile"], run["profile_sha256"]), (run["guard"], run["guard_sha256"])]
    for relative, expected in checks:
        path = ROOT / relative
        if not path.exists():
            problems.append(f"ausente: {relative}")
        elif sha256(path) != expected:
            problems.append(f"hash divergente: {relative}")
    return problems


def run_commands(run: dict[str, Any], protocol: dict[str, Any], device: str, python: str) -> dict[str, list[str]]:
    init_dir, run_dir = ROOT / run["init_dir"], ROOT / run["run_dir"]
    evaluation = str(ROOT / protocol["evaluation"]["scenarios"])
    return {
        "prepare": [python, str(ROOT / "tools" / "stage20b_prepare_initialization.py"), "--protocol", str(PROTOCOL_PATH),
                    "--profile", str(ROOT / run["profile"]), "--output-dir", str(init_dir),
                    "--warmup-seed", str(run["warmup_seed"])],
        "start": [python, str(ROOT / "ddpg" / "train.py"), "--experiment-config", str(ROOT / run["profile"]),
                  "--run-id", run["run_id"], "--output-dir", str(run_dir),
                  "--init-actor", str(ROOT / protocol["actor"]["checkpoint"]),
                  "--init-critic", str(init_dir / "critic_init.pt"), "--init-replay", str(init_dir / "replay_init.npz"),
                  "--guard-config", str(ROOT / run["guard"]), "--evaluate-initial",
                  "--evaluation-scenarios", evaluation, "--allow-long-training", "--device", device],
        "resume": [python, str(ROOT / "ddpg" / "train.py"), "--recover", str(run_dir), "--episodes", str(run["episodes"]),
                   "--variant", run["variant"], "--seed", str(run["seed"]), "--checkpoint-every", "100",
                   "--evaluation-frequency", "100", "--evaluation-scenarios", evaluation,
                   "--allow-long-training", "--device", device],
    }


def decide(run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    run_dir = ROOT / run["run_dir"]
    init_ready = (ROOT / run["init_dir"] / "critic_init.pt").exists()
    state = run_state(run_dir, run["episodes"])
    if state["state"] == "completed":
        return "skip_completed", state
    if state["state"] == "stopped_by_guard":
        return "skip_stopped_by_guard", state
    if state["state"] == "not_started":
        return ("start" if init_ready else "prepare_then_start"), state
    if state["state"] == "interrupted_before_first_summary":
        # Parou antes do 1º episódio (ex.: durante a avaliação inicial): a
        # retomada perderia a referência BC16 do episódio 0. O diretório parcial
        # é preservado com outro nome e a execução recomeça do zero.
        return ("restart_after_early_abort" if init_ready else "prepare_then_start"), state
    return "resume", state


def plan(args: argparse.Namespace) -> int:
    protocol = load_json(PROTOCOL_PATH)
    allowed, reason = gate_allows_training()
    rows = []
    for run in protocol["runs"]:
        action, state = decide(run)
        rows.append({"order": run["order"], "run_id": run["run_id"], "action": action, "state": state["state"],
                     "episodes": f"{state.get('episodes', 0)}/{run['episodes']}"})
    print(json.dumps({"gate_allows_training": allowed, "gate_reason": reason,
                      "hash_problems": verify_hashes(protocol), "runs": rows}, indent=2, ensure_ascii=False))
    return 0


def run_all(args: argparse.Namespace) -> int:
    if not args.i_authorize_stage21_training:
        raise SystemExit("confirmação ausente: --i-authorize-stage21-training")
    protocol = load_json(PROTOCOL_PATH)
    allowed, reason = gate_allows_training()
    print(reason, flush=True)
    if not allowed:
        raise SystemExit(1)
    problems = verify_hashes(protocol)
    if problems:
        raise SystemExit(f"integridade reprovada: {problems}")
    if not args.skip_environment_check:
        check = subprocess.run([sys.executable, str(ROOT / "tools" / "remote_environment_check.py"), "--with-firasim",
                                "--network-updates", "50", "--output", str(STATE_DIR / "environment_check.json")],
                               cwd=ROOT)
        if check.returncode != 0:
            raise SystemExit("verificação do ambiente/FIRASim reprovada; veja logs/stage21/environment_check.json")
    ORCHESTRATOR_STOP.unlink(missing_ok=True)
    journal = STATE_DIR / "orchestrator_journal.jsonl"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    for run in protocol["runs"]:
        if ORCHESTRATOR_STOP.exists():
            print("parada do orquestrador solicitada; nenhuma nova execução iniciada", flush=True)
            return 0
        action, state = decide(run)
        commands = run_commands(run, protocol, args.device, sys.executable)
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "run_id": run["run_id"],
                                     "action": action, "state": state}, ensure_ascii=False, default=str) + "\n")
        print(f"[{run['order']}/6] {run['run_id']}: {action} ({state['state']}, {state.get('episodes', 0)} episódios)", flush=True)
        if action.startswith("skip"):
            continue
        if action == "restart_after_early_abort" or (action == "prepare_then_start" and (ROOT / run["run_dir"]).exists()):
            run_dir = ROOT / run["run_dir"]
            preserved = run_dir.with_name(run_dir.name + "_early_abort_" + time.strftime("%Y%m%d_%H%M%S"))
            run_dir.rename(preserved)
            print(f"diretório parcial preservado em {preserved}", flush=True)
            action = "start" if action == "restart_after_early_abort" else action
        if action == "prepare_then_start":
            if not (ROOT / run["init_dir"] / "critic_init.pt").exists():
                if subprocess.run(commands["prepare"], cwd=ROOT).returncode != 0:
                    raise SystemExit(f"aquecimento falhou em {run['run_id']}")
            action = "start"
        result = subprocess.run(commands[action], cwd=ROOT)
        after = run_state(ROOT / run["run_dir"], run["episodes"])
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "run_id": run["run_id"],
                                     "returncode": result.returncode, "state_after": after}, ensure_ascii=False, default=str) + "\n")
        if result.returncode != 0:
            raise SystemExit(f"{run['run_id']} terminou com código {result.returncode}; use 'run' de novo para retomar")
        if after["state"] == "stopped_by_request":
            print("parada segura solicitada; orquestrador encerrado (use 'run' para retomar)", flush=True)
            return 0
        if after["state"] == "stopped_by_guard":
            print(f"GUARDA interrompeu {run['run_id']}: {after['guard_events']}; seguindo para a próxima execução", flush=True)
    print("todas as execuções processadas; rode 'summary'", flush=True)
    return 0


# ----------------------------------------------------------------- status/stop

def status(_args: argparse.Namespace) -> int:
    protocol = load_json(PROTOCOL_PATH)
    print(f"{'execução':20s} {'estado':24s} {'ep.':>9s} {'passos':>8s} {'contato':>7s} {'adv.':>5s} {'parede':>6s} "
          f"{'tmout':>5s} {'retorno20':>9s} {'c.loss':>8s} {'Q':>7s} {'últ. checkpoint'}")
    for run in protocol["runs"]:
        run_dir = ROOT / run["run_dir"]
        state = run_state(run_dir, run["episodes"])
        runtime = load_json(run_dir / "runtime.json") if (run_dir / "runtime.json").exists() else {}
        if (run_dir / "summary.json").exists():
            summary = load_json(run_dir / "summary.json")
            episodes = summary["episodes"]
            aggregate = summary["aggregate"]
            last = episodes[-20:]
            ret = sum(e["total_reward"] for e in last) / len(last) if last else math.nan
            losses = [e["mean_critic_loss"] for e in last if e.get("mean_critic_loss") is not None]
            qs = [e["mean_q"] for e in last if e.get("mean_q") is not None]
            line = (f"{len(episodes):>4d}/{run['episodes']:<4d} {aggregate['environment_steps']:>8d} "
                    f"{aggregate['successes']:>7d} {aggregate['obstacle_collisions']:>5d} {aggregate['wall_collisions']:>6d} "
                    f"{aggregate['timeouts']:>5d} {ret:>9.3f} {(sum(losses) / len(losses) if losses else math.nan):>8.4f} "
                    f"{(sum(qs) / len(qs) if qs else math.nan):>7.2f}")
        else:
            line = f"{0:>4d}/{run['episodes']:<4d} {'-':>8s} {'-':>7s} {'-':>5s} {'-':>6s} {'-':>5s} {'-':>9s} {'-':>8s} {'-':>7s}"
        label = state["state"] + ("*" if runtime.get("status") == "running" else "")
        print(f"{run['run_id']:20s} {label:24s} {line} {latest_checkpoint(run_dir) or '-'}")
    print("(* runtime.json indica 'running'; se nenhum processo estiver ativo, a execução foi interrompida e 'run' a retoma)")
    return 0


def stop(_args: argparse.Namespace) -> int:
    from vsss_ai.ddpg.run_control import request_safe_stop

    protocol = load_json(PROTOCOL_PATH)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ORCHESTRATOR_STOP.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    active = [run for run in protocol["runs"]
              if (ROOT / run["run_dir"] / "runtime.json").exists()
              and load_json(ROOT / run["run_dir"] / "runtime.json").get("status") in ("running", "stopping_safely")]
    for run in active:
        print(request_safe_stop(ROOT / run["run_dir"], requested_by="stage21_orchestrator stop"))
    print(f"parada solicitada; execuções ativas: {[r['run_id'] for r in active] or 'nenhuma'}")
    return 0


# ---------------------------------------------------------------- summary/freeze

def summary(_args: argparse.Namespace) -> int:
    protocol = load_json(PROTOCOL_PATH)
    runs: dict[str, Any] = {}
    for run in protocol["runs"]:
        run_dir = ROOT / run["run_dir"]
        state = run_state(run_dir, run["episodes"])
        records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
        blocks = []
        if (run_dir / "summary.json").exists():
            episodes = load_json(run_dir / "summary.json")["episodes"]
            for start in range(0, len(episodes), 100):
                block = episodes[start:start + 100]
                losses = [e["mean_critic_loss"] for e in block if e.get("mean_critic_loss") is not None]
                qs = [e["mean_q"] for e in block if e.get("mean_q") is not None]
                blocks.append({"episodes": f"{start + 1}-{start + len(block)}",
                               "training_contact_rate_with_exploration": sum(e["success"] for e in block) / len(block),
                               "obstacle_collisions": sum(e["collision"] for e in block),
                               "wall_collisions": sum(e["wall_collision"] for e in block),
                               "timeouts": sum(e["termination_reason"] == "time_limit" for e in block),
                               "mean_return": sum(e["total_reward"] for e in block) / len(block),
                               "mean_critic_loss": sum(losses) / len(losses) if losses else None,
                               "mean_q": sum(qs) / len(qs) if qs else None})
        initial = next((r for r in records if r["after_episode"] == 0), None)
        selected = select_checkpoint(records)
        final = max(records, key=lambda r: r["after_episode"]) if records else None
        runs[run["run_id"]] = {
            "variant": run["variant"], "seed": run["seed"], "state": state,
            "deterministic_evaluations": [{k: v for k, v in r.items() if k != "outcomes"} for r in records],
            "bc16_episode0": {k: v for k, v in (initial or {}).items() if k != "outcomes"},
            "selected_checkpoint": {k: v for k, v in (selected or {}).items() if k != "outcomes"},
            "final_evaluation": {k: v for k, v in (final or {}).items() if k != "outcomes"},
            "retention_vs_bc16_selected": (selected["contact_rate"] - initial["contact_rate"]) if selected and initial else None,
            "retention_vs_bc16_final": (final["contact_rate"] - initial["contact_rate"]) if final and initial else None,
            "training_blocks": blocks, "_outcomes_final": (final or {}).get("outcomes", {}),
        }
    by_variant: dict[str, Any] = {}
    for variant in ("base", "uvf"):
        values = [r["selected_checkpoint"].get("contact_rate") for r in runs.values()
                  if r["variant"] == variant and r["selected_checkpoint"]]
        finals = [r["final_evaluation"].get("contact_rate") for r in runs.values()
                  if r["variant"] == variant and r["final_evaluation"]]

        def mean_std(xs):
            if not xs:
                return None
            mean = sum(xs) / len(xs)
            std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
            return {"n": len(xs), "mean": mean, "std": std, "values": xs}
        by_variant[variant] = {"selected_contact_rate": mean_std(values), "final_contact_rate": mean_std(finals)}
    pairs = []
    for seed in (0, 1, 2):
        base, uvf = runs.get(f"stage21_base_seed{seed}"), runs.get(f"stage21_uvf_seed{seed}")
        if base and uvf and base["_outcomes_final"] and uvf["_outcomes_final"]:
            common = sorted(set(base["_outcomes_final"]) & set(uvf["_outcomes_final"]))
            pairs.append({"seed": seed, "scenarios": len(common),
                          "only_base_contact": sum(base["_outcomes_final"][s] == "target_contact" != uvf["_outcomes_final"][s] for s in common),
                          "only_uvf_contact": sum(uvf["_outcomes_final"][s] == "target_contact" != base["_outcomes_final"][s] for s in common)})
    for item in runs.values():
        item.pop("_outcomes_final", None)
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "protocol_id": protocol["protocol_id"],
              "runs": runs, "by_variant": by_variant, "paired_final_evaluation_by_seed": pairs,
              "notes": ["avaliações determinísticas no conjunto de desenvolvimento; treino com exploração reportado à parte",
                        "não afirmar melhoria sem comparar com o episódio 0 (BC16) e entre seeds",
                        "conjunto final reservado NÃO usado"]}
    write_json(STATE_DIR / "stage21_summary.json", report)
    print(json.dumps({"by_variant": by_variant, "paired_final_evaluation_by_seed": pairs,
                      "states": {k: v["state"]["state"] for k, v in runs.items()}}, indent=2, ensure_ascii=False))
    print(f"relatório: {STATE_DIR / 'stage21_summary.json'}")
    return 0


def freeze(args: argparse.Namespace) -> int:
    protocol = load_json(PROTOCOL_PATH)
    path = STATE_DIR / "stage21_freeze.json"
    if path.exists():
        raise SystemExit(f"congelamento já existe (não sobrescrevo): {path}")
    selections = []
    for run in protocol["runs"]:
        run_dir = ROOT / run["run_dir"]
        records = evaluation_records(run_dir) if (run_dir / "evaluations").exists() else []
        selected = select_checkpoint(records)
        if selected is None:
            raise SystemExit(f"{run['run_id']} sem avaliações; não há o que congelar")
        checkpoint = run_dir / "checkpoints" / f"episode_{selected['after_episode']:04d}.pt"
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint selecionado ausente: {checkpoint}")
        selections.append({"run_id": run["run_id"], "variant": run["variant"], "seed": run["seed"],
                           "selected_after_episode": selected["after_episode"],
                           "checkpoint": str(checkpoint.relative_to(ROOT)), "sha256": sha256(checkpoint),
                           "bc16_reference_checkpoint": str((run_dir / "checkpoints" / "episode_0000.pt").relative_to(ROOT)),
                           "development_contact_rate": selected["contact_rate"]})
    write_json(path, {"frozen_utc": datetime.now(timezone.utc).isoformat(), "protocol_id": protocol["protocol_id"],
                      "selection_rule": protocol["checkpoint_selection_rule"], "frozen_by": args.frozen_by,
                      "selections": selections})
    print(f"congelado: {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pilot-report")
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--i-authorize-stage21-training", action="store_true")
    r.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    r.add_argument("--skip-environment-check", action="store_true", help="somente para testes sem FIRASim")
    sub.add_parser("status")
    sub.add_parser("stop")
    sub.add_parser("summary")
    f = sub.add_parser("freeze")
    f.add_argument("--frozen-by", required=True)
    args = parser.parse_args()
    return {"pilot-report": pilot_report, "plan": plan, "run": run_all, "status": status, "stop": stop,
            "summary": summary, "freeze": freeze}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
