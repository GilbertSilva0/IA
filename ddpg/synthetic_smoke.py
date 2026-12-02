#!/usr/bin/env python3
"""Smoke matematico sem FIRASim: update, checkpoint e retomada."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from vsss_ai.ddpg.agent import DDPGAgent
from vsss_ai.ddpg.checkpoint import build_from_checkpoint, save_checkpoint
from vsss_ai.ddpg.config import DDPGConfig
from vsss_ai.ddpg.replay_buffer import ReplayBuffer
from vsss_ai.ddpg.seeding import seed_everything
from vsss_ai.ddpg.variants import reward_variant
from vsss_ai.config import RewardConfig
from vsss_ai.rewards import uvf_reward


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("base", "uvf"), default="base")
    args = parser.parse_args()
    variant = reward_variant(args.variant)
    if args.output.exists():
        raise SystemExit(f"saida ja existe: {args.output}")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    seed_everything(args.seed)
    config = DDPGConfig()
    reward_config = RewardConfig()
    agent = DDPGAgent(config, seed=args.seed)
    replay = ReplayBuffer(seed=args.seed + 1)
    generator = np.random.default_rng(args.seed + 2)
    for index in range(256):
        state = generator.normal(size=16).astype(np.float32)
        action = generator.uniform(-np.pi, np.pi, size=1).astype(np.float32)
        next_state = (state + generator.normal(0, 0.01, 16)).astype(np.float32)
        base = float(-np.linalg.norm(state[:2]))
        shaping = (
            uvf_reward((float(state[8]), float(state[9])),
                       (float(state[4]), float(state[5])), reward_config)
            if variant.use_uvf_reward and np.linalg.norm(state[8:10]) > 1e-12
            else 0.0
        )
        replay.add(state, action, base + shaping, next_state,
                   index % 31 == 0, index % 47 == 0)
        agent.record_environment_step()
    metrics = [agent.update(replay) for _ in range(3)]
    checkpoint = args.output / "synthetic_checkpoint.pt"
    state = {"run_id": "synthetic", "seed": args.seed,
             "completed_episodes": 0, "next_episode": 0,
             "variant": variant.experiment_id,
             "use_uvf_reward": variant.use_uvf_reward,
             "reward_config": asdict(reward_config)}
    save_checkpoint(checkpoint, agent, replay, state)
    restored_agent, restored_replay, _, _ = build_from_checkpoint(checkpoint)
    probe = generator.normal(size=16).astype(np.float32)
    action_equal = np.array_equal(
        agent.select_action(probe, explore=False),
        restored_agent.select_action(probe, explore=False),
    )
    report = {
        "seed": args.seed,
        "variant": variant.experiment_id,
        "use_uvf_reward": variant.use_uvf_reward,
        "reward_config": asdict(reward_config),
        "transitions": len(replay),
        "updates": agent.update_steps,
        "actor_losses": [item.actor_loss for item in metrics],
        "critic_losses": [item.critic_loss for item in metrics],
        "mean_q": [item.mean_q for item in metrics],
        "finite_metrics": all(
            np.isfinite(value)
            for item in metrics
            for value in (item.actor_loss, item.critic_loss, item.mean_q)
        ),
        "checkpoint_action_exact": bool(action_equal),
        "checkpoint_replay_size": len(restored_replay),
        "checkpoint": str(checkpoint),
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["finite_metrics"] and action_equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
