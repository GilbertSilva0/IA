#!/usr/bin/env python3
"""Etapa 19B: coleta de demonstrações UVF, rodadas DAgger e avaliação física.

Modos:
  expert    UVF clássico age e rotula (demonstrações).
  dagger    Actor aprendiz age; UVF só rotula os estados visitados.
  evaluate  políticas (uvf e/ou checkpoints supervisionados) agem sozinhas,
            intercaladas por cenário; nenhuma substituição de ação.

O ambiente é sempre construído a partir de
configs/stage19b_actor_pretraining_environment_v1.json (v2_physical_contact).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vsss_ai.config import COLLISION_MODEL_V2_PHYSICAL
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.environment_identity import code_version, environment_identity
from vsss_ai.experiment_config import load_environment_profile
from vsss_ai.imitation.behavior_cloning import ActorPolicy, load_supervised_actor
from vsss_ai.imitation.rollout import run_episode
from vsss_ai.imitation.scenarios import CATEGORIES, assert_not_reserved
from vsss_ai.observation_contracts import CONTRACTS
from vsss_ai.policy import UVFPolicy

ROOT = Path(__file__).resolve().parents[1]
ENV_PROFILE = ROOT / "configs" / "stage19b_actor_pretraining_environment_v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(scenarios: list[dict], rule: str) -> list[dict]:
    if rule == "all":
        return scenarios
    if rule == "pilot":
        return [s for s in scenarios if s.get("pilot")]
    if rule == "non-pilot":
        return [s for s in scenarios if not s.get("pilot")]
    if rule.startswith("dagger-round:"):
        k = int(rule.split(":", 1)[1])
        if not 1 <= k <= 3:
            raise SystemExit("rodadas DAgger permitidas: 1 a 3")
        chosen = []
        for category in CATEGORIES:
            items = [s for s in scenarios if s["category"] == category]
            chosen += items[8 * (k - 1) : 8 * k]
        return chosen
    raise SystemExit(f"regra de seleção desconhecida: {rule}")


class StreamingCsv:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream = None
        self.writer = None

    def write(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if self.writer is None:
            self.stream = self.path.open("x", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.stream, fieldnames=list(rows[0]))
            self.writer.writeheader()
        self.writer.writerows(rows)
        self.stream.flush()

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("expert", "dagger", "evaluate"), required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--select", default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--learner", type=Path, help="checkpoint supervisionado (modo dagger)")
    parser.add_argument("--policy", action="append", default=[],
                        help="modo evaluate: 'uvf' ou NOME=checkpoint.pt (repetível; ordem preservada)")
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--round", type=int, default=0, help="rótulo da rodada DAgger")
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    document = json.loads(args.scenarios.read_text(encoding="utf-8"))
    assert_not_reserved(args.scenarios, document)
    scenarios = select(document["scenarios"], args.select)
    if not scenarios:
        raise SystemExit("nenhum cenário selecionado")
    if args.mode == "evaluate" and any(s.get("split") != "evaluation" for s in scenarios):
        raise SystemExit("avaliação só aceita cenários com split=evaluation")
    if args.mode != "evaluate" and any(s.get("split") not in ("train", "validation") for s in scenarios):
        raise SystemExit("coleta só aceita cenários de treino/validação")

    profile = load_environment_profile(ENV_PROFILE)
    config = profile.environment_config(use_uvf_reward=False)
    config = replace(config, max_steps=args.max_steps)
    if config.collision_model != COLLISION_MODEL_V2_PHYSICAL:
        raise SystemExit("Etapa 19B exige v2_physical_contact")

    policies: list[tuple[str, Any, dict[str, Any]]] = []
    if args.mode == "expert":
        policies.append(("uvf_expert", UVFPolicy(), {"kind": "uvf_analytic"}))
    elif args.mode == "dagger":
        if args.learner is None:
            raise SystemExit("modo dagger exige --learner")
        actor, contract, payload = load_supervised_actor(args.learner)
        policies.append(("learner", ActorPolicy(actor, contract, "learner"),
                         {"kind": "supervised_actor", "checkpoint": str(args.learner),
                          "sha256": sha256(args.learner), "observation_contract": contract.name}))
    else:
        if not args.policy:
            raise SystemExit("modo evaluate exige ao menos uma --policy")
        for spec in args.policy:
            if spec == "uvf":
                policies.append(("uvf", UVFPolicy(), {"kind": "uvf_analytic"}))
                continue
            name, checkpoint = spec.split("=", 1)
            actor, contract, payload = load_supervised_actor(Path(checkpoint))
            policies.append((name, ActorPolicy(actor, contract, name),
                             {"kind": "supervised_actor", "checkpoint": checkpoint,
                              "sha256": sha256(Path(checkpoint)), "observation_contract": contract.name,
                              "best_epoch": payload["best_epoch"]}))

    args.output_dir.mkdir(parents=True)
    row_file = StreamingCsv(args.output_dir / ("steps.csv" if args.mode == "evaluate" else "transitions.csv"))
    episode_file = StreamingCsv(args.output_dir / "episodes.csv")
    started = datetime.now(timezone.utc).isoformat()
    env = VSSSNavigationEnv(config=config)
    episodes: list[dict[str, Any]] = []
    status = "running"
    try:
        for index, scenario in enumerate(scenarios):
            for name, policy, _meta in policies:
                base = {
                    "dataset_mode": args.mode,
                    "role": {"expert": "expert", "dagger": "dagger", "evaluate": "evaluation"}[args.mode],
                    "policy": name,
                    "repetition": args.repetition,
                    "dagger_round": args.round,
                    "split": scenario.get("split", ""),
                    "episode_index": index,
                }
                rows, summary = run_episode(env, scenario, policy.predict, mode=args.mode,
                                            max_steps=args.max_steps, base_row=base)
                row_file.write(rows)
                episode_file.write([summary])
                episodes.append(summary)
                print(f"[{len(episodes)}] {name:10s} {scenario['scenario_id']:34s} {summary['outcome']:15s} "
                      f"steps={summary['steps']:3d} dmin={summary['minimum_distance_m']:.3f}", flush=True)
        status = "completed"
    except BaseException as error:  # preserva o que já foi coletado
        status = f"interrupted: {type(error).__name__}: {error}"
        raise
    finally:
        env.close()
        row_file.close()
        episode_file.close()
        report = {
            "schema_version": 1,
            "tool": "tools/stage19b_rollouts.py",
            "mode": args.mode,
            "status": status,
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "scenario_file": str(args.scenarios),
            "scenario_file_sha256": sha256(args.scenarios),
            "selection": args.select,
            "scenario_ids": [s["scenario_id"] for s in scenarios],
            "max_steps": args.max_steps,
            "repetition": args.repetition,
            "dagger_round": args.round,
            "environment_profile": str(ENV_PROFILE.relative_to(ROOT)),
            "environment_profile_sha256": sha256(ENV_PROFILE),
            "environment_identity": environment_identity(config),
            "observation_contracts": {name: c.metadata() for name, c in CONTRACTS.items()},
            "policies": {name: meta for name, _p, meta in policies},
            "code_version": code_version(ROOT),
            "episodes": episodes,
        }
        for name in ("transitions.csv", "steps.csv", "episodes.csv"):
            path = args.output_dir / name
            if path.exists():
                report[f"{name}_sha256"] = sha256(path)
        (args.output_dir / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
