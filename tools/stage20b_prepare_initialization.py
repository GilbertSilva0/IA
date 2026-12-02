#!/usr/bin/env python3
"""Etapa 20B (fase 0): aquece o Critic de UMA variante para o piloto pareado.

Procedimento idêntico entre variantes: mesmo Actor BC16 congelado, mesma seed,
mesmas transições (split ``warmup_train`` do dataset portátil) na mesma ordem,
mesmo número de atualizações e mesma metade-Critic de ``DDPGAgent.update``.
Somente a recompensa difere (base ou base + shaping UVF, conforme o perfil).

Saídas: ``critic_init.pt`` e ``replay_init.npz`` (com manifestos SHA-256) para
``ddpg/train.py --init-critic/--init-replay``, e ``report.json``. O Critic NÃO é
declarado calibrado; a calibração é apenas reportada.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from vsss_ai.ddpg.critic_warmup import (
    build_agent_with_frozen_actor,
    critic_only_update,
    discounted_returns,
    module_fingerprint,
    q_values,
)
from vsss_ai.ddpg.initialization import (
    CRITIC_INIT_KIND,
    REPLAY_INIT_KIND,
    ddpg_config_signature,
    file_sha256,
    reward_identity,
)
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.environment_identity import code_version
from vsss_ai.experiment_config import load_experiment_profile
from vsss_ai.imitation.behavior_cloning import load_supervised_actor

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "stage20b_pilot_protocol_v1.json"


def _manifest(path: Path) -> str:
    sha = file_sha256(path)
    Path(str(path) + ".sha256.json").write_text(json.dumps({"path": path.name, "sha256": sha}, indent=2) + "\n",
                                                encoding="utf-8")
    return sha


def _verify(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise SystemExit(f"SHA-256 de {path} difere do protocolo")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, help="padrão: protocolo")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL,
                        help="protocolo que define Actor, dataset e orçamento (padrão: piloto 20B)")
    parser.add_argument("--warmup-seed", type=int,
                        help="seed do aquecimento; se omitida, a do protocolo (Etapa 21: uma por seed pareada)")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    warm = protocol["critic_initialization"]
    updates = int(args.updates if args.updates is not None else warm["critic_updates"])
    if updates > warm["critic_updates"]:
        raise SystemExit("atualizações acima do orçamento do protocolo")
    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    actor_path = ROOT / protocol["actor"]["checkpoint"]
    dataset_path = ROOT / protocol["warmup_dataset"]["path"]
    _verify(actor_path, protocol["actor"]["sha256"])
    _verify(dataset_path, protocol["warmup_dataset"]["sha256"])
    profile = load_experiment_profile(args.profile)
    env_config = profile.environment_config()
    if env_config.collision_model != "v2_physical_contact":
        raise SystemExit("piloto exige v2_physical_contact")
    variant_reward = reward_identity(env_config)
    actor, _contract, _ = load_supervised_actor(actor_path, expected_contract="observation_16_uvf")
    seed = int(args.warmup_seed if args.warmup_seed is not None else warm["seed"])
    agent = build_agent_with_frozen_actor(profile.ddpg, actor.state_dict(), seed=seed)
    fingerprint = module_fingerprint(agent.actor)
    if fingerprint != protocol["actor"]["weights_fingerprint"]:
        raise SystemExit("impressão digital do Actor difere do protocolo")

    with np.load(dataset_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        reward_key = "reward_uvf" if env_config.use_uvf_reward else "reward_base"
        if meta["rewards"]["uvf" if env_config.use_uvf_reward else "base"] != variant_reward:
            raise SystemExit("recompensa do dataset não corresponde à variante")
        arrays = {k: data[k] for k in data.files if k != "metadata_json"}
    train = arrays["split"] == "warmup_train"
    replay = ReplayBuffer(16, 1, agent.config.replay_capacity, seed=seed + 1)
    for i in np.flatnonzero(train):
        replay.add(arrays["states"][i], arrays["actions"][i], float(arrays[reward_key][i]),
                   arrays["next_states"][i], bool(arrays["terminated"][i]), bool(arrays["truncated"][i]))
    history = []
    started = time.monotonic()
    window = []
    for update in range(1, updates + 1):
        metrics = critic_only_update(agent, replay)
        if not all(math.isfinite(v) for v in metrics.__dict__.values()):
            raise SystemExit(f"valor não finito na atualização {update}; nada foi salvo")
        window.append(metrics)
        if update % 1000 == 0 or update == updates:
            q = q_values(agent, replay.states[: len(replay)], replay.actions[: len(replay), 0])
            history.append({"update": update, "critic_loss": float(np.mean([m.critic_loss for m in window])),
                            "abs_td": float(np.mean([m.mean_abs_td for m in window])),
                            "replay_q_mean": float(q.mean()), "replay_q_max": float(q.max()),
                            "replay_q_min": float(q.min())})
            window = []
            print(json.dumps(history[-1]), flush=True)
    elapsed = time.monotonic() - started
    if module_fingerprint(agent.actor) != fingerprint:
        raise SystemExit("Actor alterado durante o aquecimento")

    # Calibração REPORTADA (não é critério de liberação): episódios determinísticos da 20A.2.
    calibration = {}
    final = arrays["split"] == "stage20a2_final_calibration"
    q_all, g_all = [], []
    for key in sorted(set(arrays["episode_key"][final].tolist())):
        idx = np.flatnonzero(final & (arrays["episode_key"] == key))
        idx = idx[np.argsort(arrays["step"][idx])]
        q = q_values(agent, arrays["states"][idx], arrays["actions"][idx, 0])
        g = discounted_returns(arrays[reward_key][idx], agent.config.gamma)
        q_all.append(q)
        g_all.append(g)
        calibration[key] = {"steps": int(idx.size), "bias": float(np.mean(q - g))}
    q_cat, g_cat = np.concatenate(q_all), np.concatenate(g_all)
    calibration["overall"] = {"bias_mean_q_minus_g": float(np.mean(q_cat - g_cat)),
                              "mae": float(np.mean(np.abs(q_cat - g_cat))), "n": int(q_cat.size)}

    args.output_dir.mkdir(parents=True)
    critic_path = args.output_dir / "critic_init.pt"
    torch.save({
        "kind": CRITIC_INIT_KIND, "schema_version": 1,
        "critic_state_dict": agent.critic.state_dict(), "critic_target_state_dict": agent.critic_target.state_dict(),
        "critic_optimizer_state_dict": agent.critic_optimizer.state_dict(),
        "critic_updates": agent.update_steps, "seed": seed, "actor_fingerprint": fingerprint,
        "actor_checkpoint_sha256": protocol["actor"]["sha256"], "reward_identity": variant_reward,
        "ddpg_config_signature": ddpg_config_signature(agent.config),
        "warmup_dataset_sha256": protocol["warmup_dataset"]["sha256"],
        "profile_id": profile.profile_id, "protocol_id": protocol["protocol_id"],
        "calibration_note": "não calibrado pelos critérios das Etapas 20A/20A.2; aquecimento equivalente entre variantes",
    }, critic_path)
    critic_sha = _manifest(critic_path)
    replay_path = args.output_dir / "replay_init.npz"
    size = len(replay)
    np.savez_compressed(
        replay_path, states=replay.states[:size], actions=replay.actions[:size], rewards=replay.rewards[:size, 0],
        next_states=replay.next_states[:size], terminated=replay.terminated[:size, 0].astype(bool),
        truncated=replay.truncated[:size, 0].astype(bool),
        metadata_json=np.asarray(json.dumps({"kind": REPLAY_INIT_KIND, "reward_identity": variant_reward,
                                             "sources": meta["sources"], "transitions": size,
                                             "warmup_dataset_sha256": protocol["warmup_dataset"]["sha256"]})),
    )
    replay_sha = _manifest(replay_path)
    report = {"protocol_id": protocol["protocol_id"], "profile": str(args.profile), "profile_id": profile.profile_id,
              "reward_identity": variant_reward, "seed": seed, "updates": agent.update_steps,
              "transitions": size, "elapsed_s": elapsed, "device_for_updates": "cpu",
              "history": history, "reported_calibration_stage20a2_final": calibration,
              "actor_fingerprint": fingerprint, "critic_init_sha256": critic_sha, "replay_init_sha256": replay_sha,
              "code_version": code_version(ROOT)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("reward_identity", "updates", "transitions", "elapsed_s",
                                             "critic_init_sha256", "replay_init_sha256")}, indent=2))
    print(json.dumps(calibration["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
