"""Sonda de diagnóstico somente leitura da Etapa 22.

Mede, por episódio, grandezas que o ``episodes.csv`` histórico não registra:
Q₁/Q₂, normas de gradiente, desvio angular em relação ao BC16, perda de BC nas
demonstrações e a descontinuidade do Critic entre a = +π e a = −π.

Garantias (verificadas em testes):
* nenhum passo de otimizador e nenhum ``.grad`` alterado (usa ``torch.autograd.grad``);
* o RNG global do torch é isolado com ``torch.random.fork_rng`` (o alvo suavizado
  do TD3 sorteia ruído); o RNG do replay e o de exploração não são consumidos;
* amostragem dos estados por um gerador próprio e determinístico.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from .agent import DDPGAgent
from .replay_buffer import ReplayBuffer, TransitionBatch
from .td3 import Demonstrations, TD3Agent, periodic_action_loss, wrap_angle_tensor

PROBE_STATES = 512
NEAR_PI_RAD = 0.1

PROBE_FIELDS = (
    "episode", "probe_states", "q1_mean", "q1_max", "q2_mean", "q_min_mean", "q_abs_gap_mean",
    "critic_grad_norm", "actor_rl_grad_norm", "bc_loss_demonstrations",
    "deviation_from_bc16_mean_rad", "deviation_from_bc16_p90_rad", "deviation_from_bc16_frac_gt_30deg",
    "periodicity_gap_mean", "periodicity_gap_max", "dq_da_abs_at_plus_pi", "dq_da_abs_at_minus_pi",
    "actor_frac_near_pi",
)


def _grad_norm(loss: torch.Tensor, parameters: list[nn.Parameter]) -> float:
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
    total = sum(float(g.pow(2).sum()) for g in gradients if g is not None)
    return math.sqrt(total)


def periodicity_gap(critic: nn.Module, states: torch.Tensor) -> tuple[np.ndarray, float, float]:
    """|Q(s, +π) − Q(s, −π)| e |∂Q/∂a| em ±π (mesma direção física)."""

    plus = torch.full((states.shape[0], 1), math.pi, requires_grad=True)
    minus = torch.full((states.shape[0], 1), -math.pi, requires_grad=True)
    q_plus = critic(states, plus)
    q_minus = critic(states, minus)
    grad_plus, = torch.autograd.grad(q_plus.sum(), plus)
    grad_minus, = torch.autograd.grad(q_minus.sum(), minus)
    gap = (q_plus - q_minus).abs().detach().cpu().numpy()[:, 0]
    return gap, float(grad_plus.abs().mean()), float(grad_minus.abs().mean())


def probe_agent(
    agent: DDPGAgent,
    replay: ReplayBuffer,
    *,
    reference_actor: nn.Module,
    demonstrations: Demonstrations | None,
    seed: int,
    episode: int,
) -> dict[str, Any]:
    size = len(replay)
    rng = np.random.default_rng([seed, episode])
    index = rng.choice(size, size=min(PROBE_STATES, size), replace=False)
    batch = TransitionBatch(
        replay.states[index], replay.actions[index], replay.rewards[index],
        replay.next_states[index], replay.terminated[index], replay.truncated[index],
    )
    row: dict[str, Any] = {name: None for name in PROBE_FIELDS}
    row.update({"episode": episode, "probe_states": int(index.size)})
    with torch.random.fork_rng(devices=[]):
        tensors = agent._tensor_batch(batch)
        states, actions = tensors["states"], tensors["actions"]
        target = agent.bellman_target(batch)
        q1 = agent.critic(states, actions)
        row["q1_mean"], row["q1_max"] = float(q1.detach().mean()), float(q1.detach().max())
        critic_params = list(agent.critic.parameters())
        critic_loss = nn.functional.mse_loss(q1, target)
        if isinstance(agent, TD3Agent):
            q2 = agent.critic_2(states, actions)
            row["q2_mean"] = float(q2.detach().mean())
            row["q_min_mean"] = float(torch.min(q1, q2).detach().mean())
            row["q_abs_gap_mean"] = float((q1 - q2).abs().detach().mean())
            critic_loss = critic_loss + nn.functional.mse_loss(q2, target)
            critic_params += list(agent.critic_2.parameters())
        row["critic_grad_norm"] = _grad_norm(critic_loss, critic_params)
        policy = agent.actor(states)
        row["actor_rl_grad_norm"] = _grad_norm(-agent.critic(states, policy).mean(), list(agent.actor.parameters()))
        with torch.no_grad():
            reference = reference_actor(states)
            deviation = wrap_angle_tensor(policy.detach() - reference).abs().cpu().numpy()[:, 0]
            row["deviation_from_bc16_mean_rad"] = float(deviation.mean())
            row["deviation_from_bc16_p90_rad"] = float(np.percentile(deviation, 90))
            row["deviation_from_bc16_frac_gt_30deg"] = float(np.mean(deviation > math.radians(30)))
            row["actor_frac_near_pi"] = float(
                np.mean(np.abs(policy.detach().cpu().numpy()[:, 0]) > math.pi - NEAR_PI_RAD))
            if demonstrations is not None:
                demo_states = torch.as_tensor(demonstrations.states)
                demo_actions = torch.as_tensor(demonstrations.actions)
                row["bc_loss_demonstrations"] = float(periodic_action_loss(agent.actor(demo_states), demo_actions))
        gap, grad_plus, grad_minus = periodicity_gap(agent.critic, states)
        row["periodicity_gap_mean"], row["periodicity_gap_max"] = float(gap.mean()), float(gap.max())
        row["dq_da_abs_at_plus_pi"], row["dq_da_abs_at_minus_pi"] = grad_plus, grad_minus
    return row
