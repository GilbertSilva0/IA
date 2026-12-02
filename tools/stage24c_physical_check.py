#!/usr/bin/env python3
"""Etapa 24C: verificação física curta no FIRASim real, SEM aprendizado por reforço.

Orçamento: 2 cenários de desenvolvimento x 2 variantes = 4 episódios determinísticos
com o DDPG da seed 0 recém-inicializado (pesos aleatórios reprodutíveis), sem
atualização de rede, sem replay e sem checkpoint de treino. Verifica no simulador:
  * observação de 16 valores, ação em [-π, π], colisão v2_physical_contact;
  * recompensa por passo recomposta de forma independente:
      base: (d_anterior - d_atual) - 0,01 + terminal, shaping = 0
      uvf:  componente base = só o terminal; shaping = (F̂·v)/0,5 - 0,01 (Eq. 2)
  * Actor e Critic não mudam; nenhuma atualização.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from tools.stage23_orchestrator import load_json, resolve  # noqa: E402
from vsss_ai.ddpg.critic_warmup import module_fingerprint  # noqa: E402
from vsss_ai.ddpg.seeding import seed_everything  # noqa: E402
from vsss_ai.ddpg.td3 import make_agent  # noqa: E402
from vsss_ai.env import VSSSNavigationEnv  # noqa: E402
from vsss_ai.experiment_config import load_experiment_profile  # noqa: E402

PROTOCOL = ROOT / "configs" / "stage24c_pilot_protocol_v1.json"
SCENARIOS_USED = 2
TERMINAL = {"target_contact": 10.0, "collision": -10.0, "out_of_bounds": -10.0, "wall_collision": -10.0}


def expected_components(variant: str, previous_distance: float, info: dict, terminated: bool) -> tuple[float, float]:
    terminal = TERMINAL.get(info["termination_reason"], 0.0) if terminated else 0.0
    if variant == "base":
        return (previous_distance - info["distance_to_target"]) - 0.01 + terminal, 0.0
    fx, fy = info["uvf_direction"]
    norm = math.hypot(fx, fy)
    vx, vy = info["robot"]["vx"], info["robot"]["vy"]
    return terminal, ((fx / norm) * vx + (fy / norm) * vy) / 0.5 - 0.01


def main() -> int:
    protocol = load_json(PROTOCOL)
    scenarios = load_json(resolve(protocol["evaluation"]["scenarios"]))["scenarios"][:SCENARIOS_USED]
    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "budget_episodes": SCENARIOS_USED * 2,
              "reinforcement_learning_updates": 0, "initialization": "aleatória (seed do perfil)", "variants": {}}
    problems: list[str] = []
    for run in protocol["runs"]:
        variant = run["variant"]
        profile = load_experiment_profile(resolve(run["profile"]))
        env_config = profile.environment_config()
        seed_everything(run["seed"])
        agent = make_agent(profile.ddpg, profile.algorithm, seed=run["seed"], root=ROOT)
        if type(agent).__name__ != "DDPGAgent":
            problems.append(f"{variant}: agente {type(agent).__name__} (esperado DDPGAgent)")
        fingerprints = (module_fingerprint(agent.actor), module_fingerprint(agent.critic))
        env = VSSSNavigationEnv(config=env_config)
        episodes = []
        try:
            for scenario in scenarios:
                observation, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
                previous_distance = math.hypot(float(observation[6]), float(observation[7]))
                steps, base_total, uvf_total, max_error = 0, 0.0, 0.0, 0.0
                reason = None
                while True:
                    if observation.shape != (16,):
                        problems.append(f"{variant}: observação com shape {observation.shape}")
                    action = agent.select_action(observation, explore=False)
                    if not -math.pi <= float(action[0]) <= math.pi:
                        problems.append(f"{variant}: ação fora de [-π, π]")
                    observation, reward, terminated, truncated, step_info = env.step(action)
                    steps += 1
                    expected_base, expected_uvf = expected_components(variant, previous_distance, step_info, terminated)
                    max_error = max(max_error, abs(step_info["base_reward"] - expected_base),
                                    abs(step_info["uvf_reward"] - expected_uvf),
                                    abs(reward - step_info["base_reward"] - step_info["uvf_reward"]))
                    previous_distance = step_info["distance_to_target"]
                    base_total += float(step_info["base_reward"])
                    uvf_total += float(step_info["uvf_reward"])
                    if terminated or truncated:
                        reason = step_info.get("termination_reason")
                        break
                episodes.append({"scenario_id": scenario["scenario_id"], "steps": steps, "termination_reason": reason,
                                 "base_reward_total": base_total, "uvf_reward_total": uvf_total,
                                 "max_abs_error_vs_independent_formula": max_error,
                                 "collision_model": info["methodology"]["collision_model"]})
        finally:
            env.close()
        if (module_fingerprint(agent.actor), module_fingerprint(agent.critic)) != fingerprints or agent.update_steps:
            problems.append(f"{variant}: redes mudaram durante a verificação")
        for episode in episodes:
            if episode["collision_model"] != "v2_physical_contact":
                problems.append(f"{variant}: modelo de colisão {episode['collision_model']}")
            # 1e-5: a distância inicial vem da observação float32
            if episode["max_abs_error_vs_independent_formula"] > 1e-5:
                problems.append(f"{variant}: recompensa difere da fórmula pré-registrada "
                                f"({episode['max_abs_error_vs_independent_formula']:.2e})")
            if variant == "base" and episode["uvf_reward_total"] != 0.0:
                problems.append("base: recebeu termo UVF")
            if variant == "uvf" and round(episode["base_reward_total"], 9) not in (-10.0, 0.0, 10.0):
                problems.append("uvf: componente base contém algo além do terminal")
        report["variants"][variant] = {"profile": run["profile"], "episodes": episodes}
    report["problems"] = problems
    report["ok"] = not problems
    output = ROOT / "logs" / f"stage24c_physical_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"relatório: {output}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
