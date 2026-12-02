#!/usr/bin/env python3
"""Etapa 23: verificação física curta no FIRASim real, SEM aprendizado por reforço.

Orçamento: 2 cenários de desenvolvimento x 2 variantes = 4 episódios determinísticos
com o Actor BC16 carregado no agente TD3+BC da campanha (nenhuma atualização de
rede, nenhum replay, nenhum checkpoint de treino). Verifica, no simulador real:
  * observação de 16 valores e ação angular em (-π, π);
  * modelo de colisão v2_physical_contact;
  * recompensa por passo = base + shaping, com shaping == 0 na variante base e
    != 0 na variante uvf, e base idêntica à fórmula de vsss_ai.rewards;
  * o agente da campanha (TD3+BC) age exatamente como o BC16 congelado.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from stage23_orchestrator import DEFAULT_PROTOCOL, load_json, resolve  # noqa: E402
from vsss_ai.ddpg.critic_warmup import module_fingerprint  # noqa: E402
from vsss_ai.ddpg.initialization import apply_actor_initialization, reward_identity  # noqa: E402
from vsss_ai.ddpg.td3 import make_agent  # noqa: E402
from vsss_ai.env import VSSSNavigationEnv  # noqa: E402
from vsss_ai.experiment_config import load_experiment_profile  # noqa: E402
from vsss_ai.imitation.behavior_cloning import load_supervised_actor  # noqa: E402

SCENARIOS_USED = 2


def main() -> int:
    protocol = load_json(DEFAULT_PROTOCOL)
    scenarios = load_json(resolve(protocol["evaluation"]["scenarios"]))["scenarios"][:SCENARIOS_USED]
    bc16, _contract, _ = load_supervised_actor(resolve(protocol["actor"]["checkpoint"]), expected_contract="observation_16_uvf")
    bc16.eval()
    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "budget_episodes": SCENARIOS_USED * 2,
              "reinforcement_learning_updates": 0, "variants": {}}
    problems = []
    for run in [r for r in protocol["runs"] if r["seed"] == 0]:
        profile = load_experiment_profile(resolve(run["profile"]))
        env_config = profile.environment_config()
        agent = make_agent(profile.ddpg, profile.algorithm, seed=run["seed"], root=ROOT)
        apply_actor_initialization(agent, resolve(protocol["actor"]["checkpoint"]))
        fingerprint_before = module_fingerprint(agent.actor)
        env = VSSSNavigationEnv(config=env_config)
        episodes = []
        try:
            for scenario in scenarios:
                observation, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
                steps, base_total, uvf_total, max_mismatch, max_policy_gap = 0, 0.0, 0.0, 0.0, 0.0
                reason = None
                while True:
                    if observation.shape != (16,):
                        problems.append(f"{run['variant']}: observação com shape {observation.shape}")
                    action = agent.select_action(observation, explore=False)
                    with torch.no_grad():
                        reference = bc16(torch.as_tensor(observation[None, :], dtype=torch.float32)).numpy()[0]
                    max_policy_gap = max(max_policy_gap, float(np.abs(action - reference).max()))
                    if not (-math.pi <= float(action[0]) <= math.pi):
                        problems.append(f"{run['variant']}: ação fora de [-π, π]")
                    observation, reward, terminated, truncated, step_info = env.step(action)
                    steps += 1
                    base_total += float(step_info["base_reward"])
                    uvf_total += float(step_info["uvf_reward"])
                    max_mismatch = max(max_mismatch, abs(reward - step_info["base_reward"] - step_info["uvf_reward"]))
                    if bool(step_info["uvf_enabled"]) != env_config.use_uvf_reward:
                        problems.append(f"{run['variant']}: uvf_enabled diverge do perfil")
                    if terminated or truncated:
                        reason = step_info.get("termination_reason")
                        break
                episodes.append({"scenario_id": scenario["scenario_id"], "steps": steps, "termination_reason": reason,
                                 "base_reward_total": base_total, "uvf_reward_total": uvf_total,
                                 "max_abs_reward_minus_components": max_mismatch,
                                 "max_abs_action_gap_vs_bc16": max_policy_gap,
                                 "collision_model": info["methodology"]["collision_model"]})
        finally:
            env.close()
        if module_fingerprint(agent.actor) != fingerprint_before:
            problems.append(f"{run['variant']}: Actor mudou durante a verificação")
        for episode in episodes:
            if episode["collision_model"] != "v2_physical_contact":
                problems.append(f"{run['variant']}: modelo de colisão {episode['collision_model']}")
            if episode["max_abs_reward_minus_components"] > 1e-6:
                problems.append(f"{run['variant']}: recompensa != base + shaping")
            if episode["max_abs_action_gap_vs_bc16"] > 1e-6:
                problems.append(f"{run['variant']}: agente TD3+BC difere do BC16")
            if run["variant"] == "base" and episode["uvf_reward_total"] != 0.0:
                problems.append("base: recebeu shaping UVF")
            if run["variant"] == "uvf" and episode["uvf_reward_total"] == 0.0:
                problems.append("uvf: shaping UVF ausente")
        report["variants"][run["variant"]] = {"profile": run["profile"], "reward_identity": reward_identity(env_config),
                                              "episodes": episodes}
    report["problems"] = problems
    report["ok"] = not problems
    output = ROOT / "logs" / "stage23_physical_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
