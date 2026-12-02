#!/usr/bin/env python3
"""Etapa 20A: coleta com Actor 16D congelado e aquecimento/diagnóstico do Critic.

  collect  FIRASim gráfico, v2_physical_contact, Actor determinístico sem ruído
  warmup   treino exclusivo do Critic (offline) + calibração contra Monte Carlo

Os orçamentos e critérios vêm de configs/stage20a_critic_warmup_protocol_v1.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vsss_ai.config import COLLISION_MODEL_V2_PHYSICAL
from vsss_ai.ddpg.critic_warmup import (
    bellman_targets,
    build_agent_with_frozen_actor,
    critic_only_update,
    discounted_returns,
    module_fingerprint,
    q_values,
)
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.env import VSSSNavigationEnv
from vsss_ai.environment_identity import code_version, environment_identity
from vsss_ai.experiment_config import load_experiment_profile
from vsss_ai.imitation.behavior_cloning import ActorPolicy, load_supervised_actor
from vsss_ai.imitation.rollout import run_episode
from vsss_ai.imitation.scenarios import assert_not_reserved
from vsss_ai.observation_contracts import OBSERVATION_16_UVF

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs" / "stage20a_critic_warmup_protocol_v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol() -> dict[str, Any]:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def load_frozen_actor(protocol: dict[str, Any]):
    path = ROOT / protocol["actor"]["checkpoint"]
    if sha256(path) != protocol["actor"]["sha256"]:
        raise SystemExit("checkpoint do Actor difere do registrado no protocolo")
    actor, contract, payload = load_supervised_actor(path, expected_contract=OBSERVATION_16_UVF)
    actor.requires_grad_(False)
    return actor, contract, payload


def environment_config(protocol: dict[str, Any]):
    profile_path = ROOT / protocol["environment"]["profile"]
    if sha256(profile_path) != protocol["environment"]["profile_sha256"]:
        raise SystemExit("perfil de ambiente difere do protocolo")
    profile = load_experiment_profile(profile_path)
    config = profile.environment_config()
    if config.collision_model != COLLISION_MODEL_V2_PHYSICAL or config.use_uvf_reward:
        raise SystemExit("Etapa 20A exige v2_physical_contact e recompensa base")
    return profile, config


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------ collect

def collect(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    scenario_path = ROOT / protocol["scenarios"]["path"]
    if sha256(scenario_path) != protocol["scenarios"]["sha256"]:
        raise SystemExit("arquivo de cenários difere do protocolo")
    document = json.loads(scenario_path.read_text(encoding="utf-8"))
    assert_not_reserved(scenario_path, document)
    scenarios = document["scenarios"]
    if len(scenarios) > protocol["budget"]["max_physical_episodes"]:
        raise SystemExit("orçamento de episódios físicos excedido")
    actor, contract, _ = load_frozen_actor(protocol)
    fingerprint_before = module_fingerprint(actor)
    _profile, config = environment_config(protocol)
    policy = ActorPolicy(actor, contract, "bc16_frozen")
    args.output_dir.mkdir(parents=True)
    env = VSSSNavigationEnv(config=config)
    rows: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    started = datetime.now(timezone.utc).isoformat()
    try:
        for index, scenario in enumerate(scenarios):
            base = {"policy": "bc16_frozen", "split": scenario["split"], "episode_index": index,
                    "repetition": 1, "dagger_round": 0, "role": "critic_warmup_collection",
                    "dataset_mode": "frozen_actor"}
            episode_rows, summary = run_episode(env, scenario, policy.predict, mode="evaluate",
                                                max_steps=config.max_steps, base_row=base)
            rows += episode_rows
            episodes.append(summary)
            print(f"[{index + 1}] {scenario['scenario_id']:32s} {scenario['split']:20s} {summary['outcome']:15s} "
                  f"steps={summary['steps']}", flush=True)
    finally:
        env.close()
    fingerprint_after = module_fingerprint(actor)
    write_csv(args.output_dir / "transitions.csv", rows)
    write_csv(args.output_dir / "episodes.csv", episodes)
    report = {
        "schema_version": 1, "tool": "tools/stage20a_critic_warmup.py collect",
        "protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha256(PROTOCOL),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "environment_identity": environment_identity(config),
        "actor_checkpoint_sha256": protocol["actor"]["sha256"],
        "actor_fingerprint_before": fingerprint_before, "actor_fingerprint_after": fingerprint_after,
        "actor_unchanged": fingerprint_before == fingerprint_after,
        "fallback_violations": sum(e["fallback_violations"] for e in episodes),
        "episodes": episodes, "transitions": len(rows),
        "transitions_sha256": sha256(args.output_dir / "transitions.csv"),
        "code_version": code_version(ROOT),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                                                  encoding="utf-8")
    if not report["actor_unchanged"] or report["fallback_violations"]:
        raise SystemExit("integridade do Actor/ação violada durante a coleta")
    return 0


# ------------------------------------------------------------------- warmup

def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return math.nan
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"count": 0}
    return {"count": int(values.size), "mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max()), "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95))}


def _calibration(q: np.ndarray, g: np.ndarray) -> dict[str, float]:
    if q.size == 0:
        return {"count": 0}
    error = q - g
    return {"count": int(q.size), "mean_q": float(q.mean()), "mean_return": float(g.mean()),
            "bias_mean_q_minus_g": float(error.mean()), "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "spearman": _spearman(q, g),
            "fraction_q_gt_g": float(np.mean(error > 0))}


def _episodes_from_csv(path: Path) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[row["episode_index"]].append(row)
    episodes = []
    for index in sorted(grouped, key=int):
        items = sorted(grouped[index], key=lambda r: int(r["step"]))
        if [int(r["step"]) for r in items] != list(range(1, len(items) + 1)):
            raise SystemExit(f"episódio {index} com passos inconsistentes")
        if any(r["collision_model"] != COLLISION_MODEL_V2_PHYSICAL for r in items):
            raise SystemExit("transição fora do modelo v2")
        episodes.append({
            "index": int(index), "scenario_id": items[0]["scenario_id"], "category": items[0]["category"],
            "split": items[0]["split"], "outcome": items[-1]["episode_outcome"],
            "states": np.array([[float(r[f"obs16_{i}"]) for i in range(16)] for r in items], dtype=np.float32),
            "next_states": np.array([[float(r[f"next_obs16_{i}"]) for i in range(16)] for r in items], dtype=np.float32),
            "actions": np.array([float(r["executed_action"]) for r in items], dtype=np.float32),
            "rewards": np.array([float(r["reward"]) for r in items], dtype=np.float64),
            "terminated": np.array([r["terminated"] == "True" for r in items]),
            "truncated": np.array([r["truncated"] == "True" for r in items]),
            "displacement": np.array([float(r["displacement_m"]) for r in items]),
        })
    return episodes


def warmup(args: argparse.Namespace) -> int:
    protocol = load_protocol()
    if args.output_dir.exists():
        raise SystemExit(f"saída já existe (não sobrescrevo): {args.output_dir}")
    collection = json.loads((args.collection / "summary.json").read_text(encoding="utf-8"))
    if collection["protocol_sha256"] != sha256(PROTOCOL):
        raise SystemExit("coleta feita com outro protocolo")
    if sha256(args.collection / "transitions.csv") != collection["transitions_sha256"]:
        raise SystemExit("transitions.csv alterado após a coleta")
    if collection["environment_identity"]["collision_model"] != COLLISION_MODEL_V2_PHYSICAL:
        raise SystemExit("coleta não usou v2_physical_contact")
    profile, _config = environment_config(protocol)
    seed = int(protocol["budget"]["seeds"][0])
    max_updates = int(protocol["budget"]["max_critic_updates"])
    if args.updates > max_updates:
        raise SystemExit("orçamento de atualizações excedido")
    actor, _contract, _ = load_frozen_actor(protocol)
    agent = build_agent_with_frozen_actor(profile.ddpg, actor.state_dict(), seed=seed)
    gamma = agent.config.gamma
    fingerprint_before = module_fingerprint(agent.actor)
    target_fingerprint_before = module_fingerprint(agent.actor_target)
    if fingerprint_before != collection["actor_fingerprint_before"]:
        raise SystemExit("Actor do aquecimento difere do Actor da coleta")

    episodes = _episodes_from_csv(args.collection / "transitions.csv")
    for episode in episodes:  # ações registradas = ações do Actor congelado
        with torch.no_grad():
            predicted = agent.actor(torch.as_tensor(episode["states"])).numpy()[:, 0]
        if np.max(np.abs(predicted - episode["actions"])) > 1e-5:
            raise SystemExit("ação registrada difere da ação do Actor congelado")
    train = [e for e in episodes if e["split"] == "critic_train"]
    holdout = [e for e in episodes if e["split"] == "calibration_holdout"]
    replay = ReplayBuffer(16, 1, agent.config.replay_capacity, seed=seed + 1)
    for episode in train:
        for t in range(len(episode["rewards"])):
            replay.add(episode["states"][t], episode["actions"][t:t + 1], episode["rewards"][t],
                       episode["next_states"][t], bool(episode["terminated"][t]), bool(episode["truncated"][t]))
    size = len(replay)
    all_states, all_actions = replay.states[:size], replay.actions[:size, 0]
    hold_states = np.concatenate([e["states"] for e in holdout])
    hold_actions = np.concatenate([e["actions"] for e in holdout])
    bound = protocol["calibration"]["base_reward_return_bounds"]["upper"]

    history: list[dict[str, Any]] = []
    interrupted: str | None = None
    explosion_streak = 0
    window = []
    for update in range(1, args.updates + 1):
        metrics = critic_only_update(agent, replay)
        window.append(metrics)
        if not all(math.isfinite(v) for v in metrics.__dict__.values()):
            interrupted = f"valor não finito na atualização {update}"
            break
        if update % protocol["critic_training"]["logging_every_updates"] == 0 or update == args.updates:
            q_all = q_values(agent, all_states, all_actions)
            targets = bellman_targets(agent, replay)
            q_hold = q_values(agent, hold_states, hold_actions)
            record = {
                "update": update,
                "batch_critic_loss_mean": float(np.mean([m.critic_loss for m in window])),
                "batch_abs_td_mean": float(np.mean([m.mean_abs_td for m in window])),
                "replay_q": _stats(q_all), "replay_bellman_target": _stats(targets),
                "replay_abs_td": _stats(np.abs(q_all - targets)),
                "holdout_q": _stats(q_hold),
                "fraction_q_above_bound": float(np.mean(np.concatenate([q_all, q_hold]) > bound)),
            }
            window = []
            history.append(record)
            print(f"upd {update:5d} loss={record['batch_critic_loss_mean']:.4f} Q[{record['replay_q']['min']:.2f},"
                  f"{record['replay_q']['mean']:.2f},{record['replay_q']['max']:.2f}] |TD|={record['replay_abs_td']['mean']:.3f} "
                  f"holdQ={record['holdout_q']['mean']:.2f}", flush=True)
            if not all(math.isfinite(x) for x in (record["replay_q"]["max"], record["holdout_q"]["max"])):
                interrupted = f"Q não finito na atualização {update}"
                break
            peak = max(record["replay_q"]["max"], record["holdout_q"]["max"])
            explosion_streak = explosion_streak + 1 if peak > 5 * bound else 0
            if explosion_streak >= 2:
                interrupted = f"explosão persistente de Q (> {5 * bound:.1f}) na atualização {update}"
                break
        if module_fingerprint(agent.actor) != fingerprint_before:
            interrupted = f"Actor alterado na atualização {update}"
            break
    fingerprint_after = module_fingerprint(agent.actor)
    target_fingerprint_after = module_fingerprint(agent.actor_target)

    # ---------------- calibração contra retornos Monte Carlo da mesma política
    calibration: dict[str, Any] = {}
    scatter: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, group in (("in_sample", train), ("out_of_sample", holdout)):
        q_term, g_term, rows = [], [], []
        truncated_records = []
        for episode in group:
            q = q_values(agent, episode["states"], episode["actions"])
            g = discounted_returns(episode["rewards"], gamma)
            steps_left = np.arange(len(g), 0, -1)
            if episode["terminated"][-1]:
                q_term.append(q)
                g_term.append(g)
                for t in range(len(g)):
                    rows.append((episode["outcome"], int(steps_left[t]), bool(episode["displacement"][t] < 1e-3),
                                 float(q[t]), float(g[t])))
            else:
                truncated_records.append({"scenario_id": episode["scenario_id"], "steps": len(g),
                                          "mean_q": float(q.mean()), "observed_partial_return_t0": float(g[0])})
        q_cat = np.concatenate(q_term) if q_term else np.array([])
        g_cat = np.concatenate(g_term) if g_term else np.array([])
        scatter[name] = (q_cat, g_cat)
        by_outcome, by_horizon, by_stagnation = {}, {}, {}
        for outcome in sorted({r[0] for r in rows}):
            sel = [r for r in rows if r[0] == outcome]
            by_outcome[outcome] = _calibration(np.array([r[3] for r in sel]), np.array([r[4] for r in sel]))
        for label, low, high in (("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), (">20", 21, 10**9)):
            sel = [r for r in rows if low <= r[1] <= high]
            by_horizon[label] = _calibration(np.array([r[3] for r in sel]), np.array([r[4] for r in sel]))
        for label, flag in (("stagnant", True), ("moving", False)):
            sel = [r for r in rows if r[2] == flag]
            by_stagnation[label] = _calibration(np.array([r[3] for r in sel]), np.array([r[4] for r in sel]))
        terminal_steps = {}
        for outcome in sorted({r[0] for r in rows}):
            sel = [r for r in rows if r[0] == outcome and r[1] == 1]
            terminal_steps[outcome] = {"q_last_step": [round(r[3], 4) for r in sel],
                                       "observed_last_reward": [round(r[4], 4) for r in sel]}
        calibration[name] = {"terminated_episodes": len(q_term), "overall": _calibration(q_cat, g_cat),
                             "by_outcome": by_outcome, "by_steps_to_terminal": by_horizon,
                             "by_stagnation": by_stagnation, "last_step_q_vs_reward": terminal_steps,
                             "truncated_episodes": truncated_records}

    deltas = [-math.pi / 2, -0.5, -0.25, 0.0, 0.25, 0.5, math.pi / 2, math.pi]
    sensitivity = {}
    for delta in deltas:
        shifted = np.arctan2(np.sin(hold_actions + delta), np.cos(hold_actions + delta)).astype(np.float32)
        sensitivity[f"{delta:+.3f}"] = float(q_values(agent, hold_states, shifted).mean())
    q_actor_mean = sensitivity["+0.000"]
    best_delta = max(sensitivity, key=sensitivity.get)

    final_q = np.concatenate([q_values(agent, all_states, all_actions), q_values(agent, hold_states, hold_actions)])
    q_at_1500 = next((h["replay_q"]["mean"] for h in history if h["update"] == 1500), math.nan)
    q_at_end = history[-1]["replay_q"]["mean"] if history else math.nan
    oos = calibration["out_of_sample"]["overall"]
    criteria = {
        "S1_numerical": interrupted is None and bool(np.all(np.isfinite(final_q))),
        "S2_bias": abs(oos.get("bias_mean_q_minus_g", math.inf)) <= 1.5,
        "S3_rank": oos.get("spearman", -1) >= 0.5,
        "S4_bound": float(np.mean(final_q > bound)) <= 0.05 and float(final_q.max()) <= 2 * bound,
        "S5_no_growth": abs(q_at_end - q_at_1500) <= 1.0,
        "S6_actor_unchanged": fingerprint_before == fingerprint_after == collection["actor_fingerprint_after"]
        and target_fingerprint_before == target_fingerprint_after,
    }
    args.output_dir.mkdir(parents=True)
    critic_path = args.output_dir / "warmed_critic.pt"
    torch.save({
        "kind": "stage20a_warmed_critic", "schema_version": 1,
        "critic_state_dict": agent.critic.state_dict(), "critic_target_state_dict": agent.critic_target.state_dict(),
        "critic_optimizer_state_dict": agent.critic_optimizer.state_dict(),
        "ddpg_config": {k: v for k, v in agent.config.__dict__.items()},
        "critic_update_steps": agent.update_steps, "seed": seed,
        "actor_checkpoint_sha256": protocol["actor"]["sha256"], "actor_fingerprint": fingerprint_after,
        "reward": protocol["environment"]["reward"], "environment_identity": collection["environment_identity"],
        "protocol_sha256": sha256(PROTOCOL), "collection_transitions_sha256": collection["transitions_sha256"],
        "calibrated_claim": "ver STAGE20A; aquecido somente sobre ações determinísticas do Actor congelado",
    }, critic_path)
    critic_sha = sha256(critic_path)
    (args.output_dir / "warmed_critic.pt.sha256.json").write_text(
        json.dumps({"path": critic_path.name, "sha256": critic_sha}, indent=2) + "\n", encoding="utf-8")
    terminated_flags = np.concatenate([e["terminated"] for e in train])
    truncated_flags = np.concatenate([e["truncated"] for e in train])
    report = {
        "schema_version": 1, "tool": "tools/stage20a_critic_warmup.py warmup",
        "protocol_sha256": sha256(PROTOCOL), "collection": str(args.collection),
        "seed": seed, "updates_requested": args.updates, "updates_executed": agent.update_steps,
        "interrupted": interrupted,
        "data": {"train_episodes": len(train), "holdout_episodes": len(holdout), "train_transitions": size,
                 "holdout_transitions": int(hold_states.shape[0]),
                 "terminal_fraction": float(terminated_flags.mean()), "timeout_fraction": float(truncated_flags.mean()),
                 "train_outcomes": {o: sum(e["outcome"] == o for e in train) for o in {e["outcome"] for e in train}},
                 "holdout_outcomes": {o: sum(e["outcome"] == o for e in holdout) for o in {e["outcome"] for e in holdout}}},
        "hyperparameters": {"critic_learning_rate": agent.config.critic_learning_rate, "gamma": gamma,
                            "tau": agent.config.tau, "batch_size": agent.config.batch_size,
                            "hidden_sizes": list(agent.config.hidden_sizes)},
        "history": history, "calibration": calibration,
        "action_sensitivity_holdout_mean_q": sensitivity,
        "action_sensitivity_summary": {"q_at_actor_action": q_actor_mean, "argmax_delta": best_delta,
                                       "q_range_over_deltas": max(sensitivity.values()) - min(sensitivity.values())},
        "final_q": _stats(final_q), "fraction_final_q_above_bound": float(np.mean(final_q > bound)),
        "q_mean_at_1500": q_at_1500, "q_mean_at_end": q_at_end,
        "actor": {"fingerprint_before": fingerprint_before, "fingerprint_after": fingerprint_after,
                  "actor_target_fingerprint_before": target_fingerprint_before,
                  "actor_target_fingerprint_after": target_fingerprint_after,
                  "requires_grad_any": any(p.requires_grad for p in agent.actor.parameters()),
                  "actor_optimizer_steps": len(agent.actor_optimizer.state)},
        "criteria": criteria, "all_criteria_met": all(criteria.values()),
        "critic_checkpoint_sha256": critic_sha, "code_version": code_version(ROOT),
    }
    (args.output_dir / "warmup_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                                                        encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        updates = [h["update"] for h in history]
        axes[0].plot(updates, [h["batch_critic_loss_mean"] for h in history], label="perda do Critic (média por janela)")
        axes[0].plot(updates, [h["replay_abs_td"]["mean"] for h in history], label="|TD| médio no replay")
        axes[0].set_yscale("log"); axes[0].set_xlabel("atualizações do Critic"); axes[0].legend()
        axes[1].plot(updates, [h["replay_q"]["mean"] for h in history], label="Q médio (replay)")
        axes[1].fill_between(updates, [h["replay_q"]["p05"] for h in history], [h["replay_q"]["p95"] for h in history], alpha=0.2)
        axes[1].plot(updates, [h["holdout_q"]["mean"] for h in history], label="Q médio (fora da amostra)")
        axes[1].axhline(bound, color="red", linestyle="--", label="limite superior do retorno")
        axes[1].set_xlabel("atualizações do Critic"); axes[1].legend()
        for name, color in (("in_sample", "tab:blue"), ("out_of_sample", "tab:orange")):
            q, g = scatter[name]
            axes[2].scatter(g, q, s=6, alpha=0.5, color=color, label=name)
        lims = [-11, 12]
        axes[2].plot(lims, lims, color="gray", linestyle="--")
        axes[2].set_xlabel("retorno Monte Carlo observado G"); axes[2].set_ylabel("Q(s,a) do Critic"); axes[2].legend()
        figure.tight_layout()
        figure.savefig(args.output_dir / "critic_warmup_diagnostics.png", dpi=110)
    except ImportError:
        pass
    print(json.dumps({"criteria": criteria, "interrupted": interrupted,
                      "out_of_sample": calibration["out_of_sample"]["overall"],
                      "in_sample": calibration["in_sample"]["overall"],
                      "action_sensitivity": report["action_sensitivity_summary"]}, indent=2, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--output-dir", type=Path, required=True)
    w = sub.add_parser("warmup")
    w.add_argument("--collection", type=Path, required=True)
    w.add_argument("--output-dir", type=Path, required=True)
    w.add_argument("--updates", type=int, default=2000)
    args = parser.parse_args()
    return collect(args) if args.command == "collect" else warmup(args)


if __name__ == "__main__":
    raise SystemExit(main())
