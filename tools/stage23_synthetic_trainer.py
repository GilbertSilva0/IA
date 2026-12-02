#!/usr/bin/env python3
"""Treinador SINTÉTICO para testar a automação da Etapa 23 (nunca científico).

Executa o ``ddpg/train.py`` real (mesmos argumentos, checkpoints atômicos,
retomada, guarda, sonda e o TD3+BC real) substituindo apenas o FIRASim por um
ambiente falso. Comportamentos controlados por variáveis de ambiente:

  STAGE23_SYNTH_UPDATES=N        atualizações reais do agente por episódio (padrão 0)
  STAGE23_SYNTH_SLEEP=S          segundos de espera por episódio (testes de persistência)
  STAGE23_SYNTH_GUARD=run_key    Q explode nessa execução -> parada científica pela guarda
  STAGE23_SYNTH_CRASH=run_key:E  falha operacional (erro de comunicação) após o episódio E, uma vez
  STAGE23_SYNTH_KILL=run_key:E   morte abrupta do processo (SIGKILL, como queda de energia), uma vez
  STAGE23_SYNTH_ALWAYS_CRASH=run_key:E  falha em toda tentativa (testa o estado BLOCKED)
  STAGE23_SYNTH_MARKERS=dir      onde registrar que CRASH/KILL já ocorreram (obrigatório se usados)
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddpg import train  # noqa: E402
from vsss_ai.ddpg.training import EpisodeResult  # noqa: E402


def _run_key() -> str:
    argv = sys.argv
    for flag in ("--output-dir", "--recover"):
        if flag in argv:
            return Path(argv[argv.index(flag) + 1]).name
    return "unknown"


RUN_KEY = _run_key()


def _once(kind: str, episode: int) -> bool:
    spec = os.environ.get(f"STAGE23_SYNTH_{kind}", "")
    if not spec:
        return False
    key, _, at = spec.partition(":")
    if key != RUN_KEY or episode + 1 != int(at):
        return False
    markers = Path(os.environ["STAGE23_SYNTH_MARKERS"])
    marker = markers / f"{kind.lower()}_{key}_{at}"
    if marker.exists():
        return False
    markers.mkdir(parents=True, exist_ok=True)
    marker.write_text("1\n", encoding="utf-8")
    return True


class FakeEnv:
    def __init__(self, *, config):
        self.config = config

    def close(self):
        pass


def fake_episode(env, agent, replay, *, episode, training_seed, variant, **_):
    rng = np.random.default_rng([training_seed, episode])
    state = rng.normal(size=16).astype(np.float32)
    action = agent.select_action(state, explore=True)
    replay.add(state, action, -0.01, rng.normal(size=16), False, False)
    agent.record_environment_step()
    metrics = [agent.update(replay) for _ in range(int(os.environ.get("STAGE23_SYNTH_UPDATES", "0")))]
    if _once("KILL", episode):
        os.kill(os.getpid(), signal.SIGKILL)
    if _once("CRASH", episode):
        raise ConnectionError("SINTÉTICO: falha de comunicação com o simulador")
    always = os.environ.get("STAGE23_SYNTH_ALWAYS_CRASH", "")
    if always and always.partition(":")[0] == RUN_KEY and episode + 1 == int(always.partition(":")[2]):
        raise ConnectionError("SINTÉTICO: falha persistente do simulador")
    time.sleep(float(os.environ.get("STAGE23_SYNTH_SLEEP", "0")))
    exploding = os.environ.get("STAGE23_SYNTH_GUARD") == RUN_KEY
    success = (episode % 7) != 3
    return EpisodeResult(
        episode=episode, scenario_id=f"synthetic-{training_seed}-{episode}", reset_seed=episode, total_reward=10.0 if success else -10.0,
        steps=30, success=success, termination_reason="target_contact" if success else "wall_collision",
        collision=False, wall_collision=not success,
        mean_actor_loss=float(np.mean([m.actor_loss for m in metrics])) if metrics else None,
        mean_critic_loss=float(np.mean([m.critic_loss for m in metrics])) if metrics else None,
        mean_q=1e3 if exploding else (float(np.mean([m.mean_q for m in metrics])) if metrics else 3.0),
        mean_target_q=None, noise_start=agent.noise_standard_deviation(), noise_end=agent.noise_standard_deviation(),
        total_environment_steps=agent.environment_steps, total_update_steps=agent.update_steps, wall_time_s=0.0)


def fake_evaluation(env, agent, scenarios, *, max_steps, diagnostics=None):
    episodes = []
    for index, scenario in enumerate(scenarios):
        success = index % 10 != 9
        episodes.append({"scenario_id": scenario["scenario_id"], "success": success, "collision": False,
                         "wall_collision": not success, "termination_reason": "target_contact" if success else "wall_collision",
                         "steps": 35 + index})
    return episodes, [{"step": 1}]


if __name__ == "__main__":
    train.VSSSNavigationEnv = FakeEnv
    train.train_episode = fake_episode
    train.evaluate_scenarios = fake_evaluation
    raise SystemExit(train.main())
