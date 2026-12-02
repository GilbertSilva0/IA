#!/usr/bin/env python3
"""Gera os conjuntos de cenários da Etapa 19B (antes de qualquer coleta).

* demonstrações: 200 cenários (40 por categoria), divididos POR CENÁRIO em
  treino (32/categoria) e validação (8/categoria); piloto = 4 por categoria;
* avaliação física: 40 cenários (8 por categoria), seeds disjuntas;
* reserva DAgger: 120 cenários (24 por categoria), seeds disjuntas.

Nenhum cenário do conjunto final reservado é lido ou usado.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vsss_ai.imitation.scenarios import CATEGORIES, generate_set, stratified_split

ROOT = Path(__file__).resolve().parents[1]


def seed_range(scenarios: list) -> dict:
    seeds = [s["seed"] for s in scenarios]
    return {"first": min(seeds), "last": max(seeds)}


def write(path: Path, document: dict) -> None:
    if path.exists():
        raise SystemExit(f"arquivo já existe (não sobrescrevo): {path}")
    path.write_bytes((json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    common = {
        "schema_version": 1,
        "reserved_final_scenarios_used": False,
        "categories": list(CATEGORIES),
        "generator": "tools/stage19b_generate_scenarios.py + src/vsss_ai/imitation/scenarios.py",
        "reset_rules": "margem 0,15 m (robôs), 0,25 m robô-robô e bola-obstáculo, 0,35 m agente-bola",
    }
    demonstrations = generate_set("s19b-demo", 1_910_000, 40)
    split = stratified_split(demonstrations, validation_per_category=8, seed=19_021)
    pilot = []
    for category in CATEGORIES:
        pilot += [s["scenario_id"] for s in demonstrations if s["category"] == category][:4]
    for scenario in demonstrations:
        scenario["split"] = split[scenario["scenario_id"]]
        scenario["pilot"] = scenario["scenario_id"] in pilot
    write(ROOT / "configs" / "stage19b_demonstration_scenarios_v1.json", {
        **common,
        "suite_id": "stage19b_demonstration_scenarios_v1",
        "purpose": "Demonstrações UVF para Behavior Cloning; divisão por cenário.",
        "seed_range": seed_range(demonstrations),
        "split_rule": "estratificada por categoria, 8 cenários de validação por categoria, seed 19021",
        "pilot_rule": "os 4 primeiros cenários de cada categoria (20 no total)",
        "scenarios": demonstrations,
    })
    evaluation = generate_set("s19b-eval", 1_920_000, 8)
    for scenario in evaluation:
        scenario["split"] = "evaluation"
    write(ROOT / "configs" / "stage19b_evaluation_scenarios_v1.json", {
        **common,
        "suite_id": "stage19b_evaluation_scenarios_v1",
        "purpose": "Avaliação física de desenvolvimento; nunca usada em demonstrações ou DAgger.",
        "seed_range": seed_range(evaluation),
        "scenarios": evaluation,
    })
    dagger = generate_set("s19b-dagger", 1_930_000, 24)
    for scenario in dagger:
        scenario["split"] = "train"
    write(ROOT / "configs" / "stage19b_dagger_scenarios_v1.json", {
        **common,
        "suite_id": "stage19b_dagger_scenarios_v1",
        "purpose": "Cenários para rodadas DAgger (estados do aprendiz rotulados pelo UVF); somente treino.",
        "seed_range": seed_range(dagger),
        "round_chunks": "rodada k (1-3) usa os cenários de índice [8(k-1), 8k) de cada categoria (40 por rodada)",
        "scenarios": dagger,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
