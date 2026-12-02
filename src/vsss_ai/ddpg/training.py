"""Loop de treino DDPG, independente do transporte do ambiente."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .agent import DDPGAgent, UpdateMetrics
from .replay_buffer import ReplayBuffer
from .variants import BASE_VARIANT, RewardVariant
from vsss_ai.diagnostics.collector import DiagnosticCollector, observe_action


@dataclass(frozen=True)
class EpisodeResult:
    episode: int
    scenario_id: str
    reset_seed: int
    total_reward: float
    steps: int
    success: bool
    termination_reason: str
    collision: bool
    wall_collision: bool
    mean_actor_loss: float | None
    mean_critic_loss: float | None
    mean_q: float | None
    mean_target_q: float | None
    noise_start: float
    noise_end: float
    total_environment_steps: int
    total_update_steps: int
    wall_time_s: float
    base_reward_total: float = 0.0
    uvf_reward_total: float = 0.0
    numerical_anomalies: int = 0
    minimum_distance_m: float | None = None


def training_reset_seed(training_seed: int, episode: int) -> int:
    """Namespace separado das seeds 43000--43029 da avaliacao congelada."""

    if training_seed < 0 or episode < 0:
        raise ValueError("seed e episodio devem ser nao negativos")
    return 10_000_000 + training_seed * 100_000 + episode


def train_episode(
    env: Any,
    agent: DDPGAgent,
    replay: ReplayBuffer,
    *,
    episode: int,
    training_seed: int,
    variant: RewardVariant = BASE_VARIANT,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    diagnostics: DiagnosticCollector | None = None,
) -> EpisodeResult:
    started = time.monotonic()
    reset_seed = training_reset_seed(training_seed, episode)
    scenario_id = f"train-seed{training_seed}-episode{episode:05d}"
    observation, _ = env.reset(
        seed=reset_seed,
        options={
            "scenario_id": scenario_id,
            "scenario_category": "random_training",
        },
    )
    total_reward = 0.0
    base_reward_total = 0.0
    uvf_reward_total = 0.0
    numerical_anomalies = 0
    minimum_distance_m = float("inf")
    updates: list[UpdateMetrics] = []
    noise_start = agent.noise_standard_deviation()
    info: dict[str, Any] = {}

    for step in range(agent.config.max_episode_steps):
        warmup = agent.environment_steps < agent.config.warmup_steps
        if diagnostics is not None:
            action_trace = observe_action(
                agent, observation, explore=not warmup, warmup=warmup
            )
            action = action_trace.executed_action
        elif warmup:
            action = agent.random_action()
        else:
            action = agent.select_action(observation, explore=True)
        next_observation, reward, terminated, truncated, info = env.step(action)
        minimum_distance_m = min(
            minimum_distance_m, float(info["distance_to_target"])
        )
        base_component = float(info["base_reward"])
        uvf_component = float(info["uvf_reward"])
        reported_uvf_enabled = bool(info["uvf_enabled"])
        numeric_values = (reward, base_component, uvf_component, *next_observation)
        if not all(np.isfinite(value) for value in numeric_values):
            numerical_anomalies += 1
            raise FloatingPointError("transicao DDPG contem valor nao finito")
        if reported_uvf_enabled != variant.use_uvf_reward:
            raise RuntimeError("variante de recompensa diverge do ambiente")
        if not variant.use_uvf_reward and uvf_component != 0.0:
            raise RuntimeError("DDPG base recebeu reward shaping UVF")
        expected_reward = base_component + uvf_component
        if not np.isclose(reward, expected_reward, rtol=1e-7, atol=1e-9):
            raise RuntimeError("recompensa total diverge de base + UVF")
        if diagnostics is not None:
            diagnostics.record_transition(
                agent=agent,
                episode_index=episode,
                step=step + 1,
                scenario_id=scenario_id,
                category="random_training",
                observation=observation,
                action_trace=action_trace,
                next_observation=next_observation,
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info,
                policy_environment_steps=agent.environment_steps,
                policy_update_steps=agent.update_steps,
            )
        replay.add(
            observation, action, reward, next_observation, terminated, truncated
        )
        agent.record_environment_step()
        total_reward += float(reward)
        base_reward_total += base_component
        uvf_reward_total += uvf_component
        observation = next_observation

        if (
            agent.environment_steps >= agent.config.update_after_steps
            and len(replay) >= agent.config.batch_size
            and agent.environment_steps % agent.config.update_frequency == 0
        ):
            for _ in range(agent.config.gradient_steps):
                metrics = agent.update(replay)
                if not all(np.isfinite(value) for value in metrics.__dict__.values()):
                    numerical_anomalies += 1
                    raise FloatingPointError("update DDPG produziu metrica nao finita")
                updates.append(metrics)

        if on_step is not None:
            on_step(
                {
                    "episode": episode,
                    "step": step + 1,
                    "action": float(action[0]),
                    "reward": float(reward),
                    "base_reward": base_component,
                    "uvf_reward": uvf_component,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "termination_reason": info.get("termination_reason"),
                    "distance_to_target": float(info["distance_to_target"]),
                    "minimum_distance_m": minimum_distance_m,
                }
            )
        if terminated or truncated:
            break
    else:
        raise RuntimeError("ambiente nao truncou no limite configurado")

    def mean(name: str) -> float | None:
        if not updates:
            return None
        return float(np.mean([getattr(item, name) for item in updates]))

    reason = str(info.get("termination_reason", "unknown"))
    return EpisodeResult(
        episode=episode,
        scenario_id=scenario_id,
        reset_seed=reset_seed,
        total_reward=total_reward,
        steps=step + 1,
        success=reason == "target_contact",
        termination_reason=reason,
        collision=reason == "collision",
        wall_collision=reason in ("wall_collision", "out_of_bounds"),
        mean_actor_loss=mean("actor_loss"),
        mean_critic_loss=mean("critic_loss"),
        mean_q=mean("mean_q"),
        mean_target_q=mean("mean_target_q"),
        noise_start=noise_start,
        noise_end=agent.noise_standard_deviation(),
        total_environment_steps=agent.environment_steps,
        total_update_steps=agent.update_steps,
        wall_time_s=time.monotonic() - started,
        base_reward_total=base_reward_total,
        uvf_reward_total=uvf_reward_total,
        numerical_anomalies=numerical_anomalies,
        minimum_distance_m=(
            minimum_distance_m if np.isfinite(minimum_distance_m) else None
        ),
    )
