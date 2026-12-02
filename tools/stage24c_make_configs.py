#!/usr/bin/env python3
"""Etapa 24C: gera (ou confere) os perfis e protocolos do DDPG original.

Determinístico: os blocos científicos vêm do template DDPG da Etapa 19A (ambiente
v2, inicialização aleatória, 256 passos aleatórios iniciais), conferido por SHA-256.
Só a recompensa difere entre as variantes (pré-registro, seção 4):

* base: progresso d(t-1)-d(t), -0,01 por passo, terminais ±10;
* uvf:  Eq. 2 literal (F̂·v)/vmax - c (beta = 1, c = 0,01) SUBSTITUI o progresso
        (progress_scale = 0, base_step_penalty = 0), terminais ±10.

Uso:
  python tools/stage24c_make_configs.py --write   grava (recusa sobrescrever conteúdo diferente)
  python tools/stage24c_make_configs.py --check   confere que os arquivos são exatamente os gerados
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION = "docs/STAGE24C_DDPG_PREREGISTRATION.md"
TEMPLATE = "configs/stage19a_ddpg_base_v2env_template_v1.json"
TEMPLATE_SHA256 = "6bd6287f275fee5b5ceb95efe092d9e948b7de9a20238199fadd06317103b0a3"
EVALUATION = "configs/stage20b_pilot_evaluation_scenarios_v1.json"
EVALUATION_SHA256 = "103b7db5bb75a3980aec16b19604e605dd5dac986bdc5a86dc8f691c62afc16f"
GUARD_BASE = "configs/stage20b_guard_base_v1.json"
GUARD_BASE_SHA256 = "a454b97cdb3b253454d8ffd98e906eadbdfe037c1ccd241f5965d217b6ac2a66"
GUARD_UVF = "configs/stage24c_guard_uvf_eq2_v1.json"
UVF_PROFILE_NAME = "uvf_eq2_replaces_progress_v1"
FIELD_DIAGONAL_M = math.hypot(1.5, 1.3)
GAMMA = 0.99
SUCCESS = 10.0
Q_BOUND = {"base": round(FIELD_DIAGONAL_M + SUCCESS, 5),             # 11,98494
           "uvf": round((1.0 - 0.01) / (1.0 - GAMMA) + SUCCESS, 5)}  # 109,0
CAMPAIGN_ORDER = [("base", 0), ("uvf", 0), ("uvf", 1), ("base", 1), ("base", 2), ("uvf", 2)]  # Etapa 7A
REWARD_IDENTITY = {
    "base": "ddpg_base_progress_v1: progress_scale*(d_prev-d)-0.01, terminais +10/-10/-10",
    "uvf": f"ddpg_uvf_eq2_v1: (F_hat.v)/vmax - c, vmax=0.5, c=0.01, beta=1, sem progresso, terminais +10/-10/-10 ({UVF_PROFILE_NAME})",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(relative: str) -> str:
    return sha256_bytes((ROOT / relative).read_bytes())


def dumps(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def reward_block(variant: str) -> dict[str, Any]:
    block = {
        "success_reward": SUCCESS, "collision_penalty": -10.0, "out_of_bounds_penalty": -10.0,
        "progress_scale": 1.0, "base_step_penalty": 0.01,
        "uvf_reward_profile": UVF_PROFILE_NAME, "uvf_beta": 1.0, "uvf_relative_step_penalty": 0.01, "vmax_mps": 0.5,
    }
    if variant == "uvf":
        block.update({"progress_scale": 0.0, "base_step_penalty": 0.0})
    return block


def profile(template: dict[str, Any], variant: str, seed: int, *, pilot: bool) -> dict[str, Any]:
    kind = "piloto de validação (200 episódios)" if pilot else "execução definitiva (2.000 episódios)"
    reward_text = ("recompensa base: progresso até a bola, -0,01 por passo e terminais ±10"
                   if variant == "base" else
                   "recompensa UVF: Eq. 2 (F̂·v)/vmax - c (beta 1, c 0,01) no lugar do progresso, terminais ±10")
    document = {
        "schema_version": 1,
        "profile_id": f"stage24c-{'pilot-' if pilot else ''}ddpg-{variant}-seed{seed}-v1",
        "description": (f"Etapa 24C, {kind}: DDPG original (1 Actor, 1 Critic, sem TD3/BC), {reward_text}, "
                        f"seed {seed}, inicialização aleatória reprodutível. Blocos científicos do template 19A; "
                        "ver docs/STAGE24C_DDPG_PREREGISTRATION.md."),
        "methodology_contract": copy.deepcopy(template["methodology_contract"]),
        "environment_contract": copy.deepcopy(template["environment_contract"]),
        "ddpg": copy.deepcopy(template["ddpg"]),
        "environment": copy.deepcopy(template["environment"]),
        "reward": reward_block(variant),
        "execution": {
            "variant": variant, "seed": seed,
            "episodes": 200 if pilot else 2000,
            "checkpoint_every": 20 if pilot else 100,
            "evaluation_frequency": 20 if pilot else 100,
            "execution_authorized": pilot,
        },
    }
    assert "algorithm" not in document
    return document


def guard_uvf() -> dict[str, Any]:
    return {
        "max_episode_mean_q": round(2 * Q_BOUND["uvf"], 4),
        "consecutive_q_violations": 5,
        "max_contact_rate_drop": 0.3,
        "consecutive_evaluation_violations": 2,
        "rule": ("Etapa 24C, variante UVF (Eq. 2 no lugar do progresso): 2x o limite superior teórico "
                 "0,99/(1-0,99)+10 = 109; queda de 30 p.p. vs avaliação inicial (inerte com política aleatória)"),
    }


def build() -> dict[str, bytes]:
    for relative, expected in ((TEMPLATE, TEMPLATE_SHA256), (GUARD_BASE, GUARD_BASE_SHA256),
                               (EVALUATION, EVALUATION_SHA256)):
        if sha256_file(relative) != expected:
            raise SystemExit(f"SHA-256 de {relative} difere do registrado")
    template = json.loads((ROOT / TEMPLATE).read_text(encoding="utf-8"))
    if template["ddpg"]["warmup_steps"] != 256 or "algorithm" in template:
        raise SystemExit("template 19A inesperado")
    files: dict[str, bytes] = {GUARD_UVF: dumps(guard_uvf())}
    guard_sha = {"base": GUARD_BASE_SHA256, "uvf": sha256_bytes(files[GUARD_UVF])}
    guard_path = {"base": GUARD_BASE, "uvf": GUARD_UVF}
    prereg = {"path": PREREGISTRATION, "sha256": sha256_file(PREREGISTRATION)}
    common = {
        "schema_version": 1,
        "preregistration": prereg,
        "algorithm": "ddpg_original (DDPGAgent: 1 Actor, 1 Critic, redes-alvo; sem TD3, sem BC)",
        "initialization": "aleatória reprodutível: seed_everything(seed) antes de construir as redes; sem --init-*",
        "reference_template": {"path": TEMPLATE, "sha256": sha256_file(TEMPLATE),
                               "blocks_equal": ["methodology_contract", "environment_contract", "ddpg", "environment"]},
        "reward_identities": REWARD_IDENTITY,
        "reward_difference": "integral no termo denso (progresso x Eq. 2); custo por passo 0,01 e terminais iguais",
        "q_theoretical_bound": Q_BOUND,
        "success_criterion": "oriented_square_circle_contact_v1 (contato físico v2)",
        "secondary_metrics": ["menor folga chassi-bola nas avaliações e fração com folga <= 0,05 m (só relatório)",
                              "menor distância entre centros"],
        "evaluation": {"scenarios": EVALUATION, "scenarios_sha256": EVALUATION_SHA256, "deterministic": True,
                       "initial_evaluation": "antes do primeiro episódio (pesos aleatórios iniciais)", "max_steps": 600},
        "uvf_reference": {"enabled": True, "policy": "UVF clássico (tools/evaluate_uvf_baseline.py)",
                          "collision_model": "v2_physical_contact", "scenarios": EVALUATION},
        "training_reset_seed_rule": "10000000 + 100000*seed + episódio (igual nas duas variantes da seed)",
        "guard_policy": "Q médio do episódio > 2x limite teórico por 5 episódios -> parada segura; NÃO retomada",
        "checkpoint_selection_rule": ("entre as avaliações: maior taxa de contato; empate -> menor taxa de colisão "
                                      "(adversário+parede); empate -> episódio mais cedo; o checkpoint final também é relatado"),
        "operational_policy": {"max_recovery_attempts_without_progress": 3,
                               "early_abort_rule": "falha antes do primeiro checkpoint posterior ao ep. 0: diretório preservado e execução recomeçada",
                               "resume": "último checkpoint íntegro; episódios posteriores arquivados, nunca contados duas vezes"},
        "prohibitions": {"td3": False, "twin_critics": False, "behavior_cloning": False, "imitation_regularization": False,
                         "bc16_initialization": False, "reuse_stage23_state": False, "final60_use": False,
                         "parallel_firasim_instances": False, "resume_guard_stopped_run": False},
    }

    def runs(pilot: bool) -> list[dict[str, Any]]:
        order = [("base", 0), ("uvf", 0)] if pilot else CAMPAIGN_ORDER
        result = []
        for index, (variant, seed) in enumerate(order, start=1):
            prefix = "stage24c_pilot_ddpg" if pilot else "stage24c_ddpg"
            path = f"configs/{prefix}_{variant}_seed{seed}_v1.json"
            files[path] = dumps(profile(template, variant, seed, pilot=pilot))
            run = {"order": index, "run_key": f"{'pilot_' if pilot else ''}ddpg_{variant}_seed{seed}",
                   "run_id": f"stage24c_{'pilot_' if pilot else ''}ddpg_{variant}_seed{seed}",
                   "variant": variant, "seed": seed, "episodes": 200 if pilot else 2000,
                   "profile": path, "profile_sha256": sha256_bytes(files[path]),
                   "guard": guard_path[variant], "guard_sha256": guard_sha[variant], "q_bound": Q_BOUND[variant]}
            result.append(run)
        return result

    campaign_runs = runs(False)
    pilot_runs = runs(True)
    for run in pilot_runs:
        source = next(r for r in campaign_runs if (r["variant"], r["seed"]) == (run["variant"], run["seed"]))
        run.update({"definitive_source_profile": source["profile"], "definitive_source_sha256": source["profile_sha256"]})
    campaign = {
        **common, "protocol_id": "stage24c-ddpg-original-base-vs-uvf-12k-v1", "kind": "campaign",
        "status": "prepared_blocked_until_pilot_review",
        "authorization": ("perfis com execution_authorized=false; autorizar exige veredito do piloto, decisão explícita "
                          "do grupo, novo registro dos hashes e confirmação da política da guarda"),
        "seeds": {"training": [0, 1, 2]}, "runs": campaign_runs,
        "checkpoint_every": 100, "evaluation_every_episodes": 100,
        "budget": {"planned_training_episodes": 12000, "per_run": 2000, "evaluation_episodes_counted_separately": True},
        "final_evaluation": {"status": "não executar nesta etapa; exige checkpoints congelados e autorização própria",
                             "reserved_final60_used": False},
    }
    campaign_path = "configs/stage24c_ddpg_protocol_v1.json"
    files[campaign_path] = dumps(campaign)
    pilot = {
        **common, "protocol_id": "stage24c-ddpg-pilot-validation-400-v1", "kind": "pilot",
        "status": "preregistered_not_executed",
        "seeds": {"training": [0]}, "runs": pilot_runs,
        "checkpoint_every": 20, "evaluation_every_episodes": 20,
        "budget": {"planned_training_episodes": 400, "per_run": 200, "evaluation_episodes_counted_separately": True},
        "definitive_protocol": {"path": campaign_path, "sha256": sha256_bytes(files[campaign_path])},
        "criteria": {
            "P1": "completed com 200 episódios, sem parada pela guarda",
            "P2": "0 anomalias numéricas (treino e avaliações); perdas e Q finitos",
            "P3": "atualizações = passos - 255; Actor e Critic diferentes entre episode_0000.pt e o checkpoint final",
            "P4": "base: shaping total 0 em todo episódio; uvf: termo base de cada episódio em {-10,0,+10} e shaping != 0",
            "P5": "média do Q dos últimos 20 episódios <= limite teórico da variante",
            "P6": "(a) contato no treino ep.101-200 >= ep.1-100 + 0,05, ou (b) max contato determinístico ep.20-200 >= ep.0 + 0,10",
        },
        "verdicts": {
            "APTO_PARA_REVISAO_DA_CAMPANHA": "P1-P5 nas duas variantes e P6 em pelo menos uma",
            "FUNCIONAL_SEM_SINAL_DE_APRENDIZADO": "P1-P5 nas duas, P6 em nenhuma",
            "NAO_APROVADO": "qualquer P1-P5 reprovado",
        },
        "meaning": "porta de funcionamento e integridade; NÃO compara recompensas nem sustenta superioridade",
    }
    files["configs/stage24c_pilot_protocol_v1.json"] = dumps(pilot)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = build()
    problems = []
    for relative, content in files.items():
        path = ROOT / relative
        if args.check:
            if not path.exists():
                problems.append(f"ausente: {relative}")
            elif path.read_bytes() != content:
                problems.append(f"diverge do gerado: {relative}")
            continue
        if path.exists() and path.read_bytes() != content:
            raise SystemExit(f"recuso sobrescrever conteúdo diferente: {relative}")
        path.write_bytes(content)
    print(json.dumps({"files": {k: sha256_bytes(v) for k, v in files.items()}, "problems": problems},
                     indent=2, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
