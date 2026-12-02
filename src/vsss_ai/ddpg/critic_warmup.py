"""Aquecimento do Critic com Actor congelado (Etapa 20A).

Reutiliza ``DDPGAgent`` sem modificá-lo. A atualização aqui é exatamente a
metade do Critic de ``DDPGAgent.update``: alvo de Bellman do próprio agente
(``bellman_target``), MSE, passo do otimizador do Critic e ``soft_update`` da
rede-alvo do Critic. Nenhum gradiente, otimizador ou soft update toca o Actor.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .agent import DDPGAgent, soft_update
from .config import DDPGConfig
from .replay_buffer import ReplayBuffer


class FrozenActorViolation(RuntimeError):
    pass


def module_fingerprint(module: nn.Module) -> str:
    """SHA-256 dos tensores do ``state_dict`` em ordem de chave."""

    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_agent_with_frozen_actor(
    config: DDPGConfig, actor_state: Mapping[str, torch.Tensor], *, seed: int
) -> DDPGAgent:
    """Agente DDPG padrão; Actor e Actor-alvo recebem os pesos supervisionados.

    O Critic é novo (inicialização padrão da arquitetura DDPG) e o Critic-alvo
    é sua cópia, como em ``DDPGAgent.__init__``.
    """

    torch.manual_seed(seed)
    agent = DDPGAgent(config, seed=seed)
    agent.actor.load_state_dict(actor_state)
    agent.actor_target.load_state_dict(actor_state)
    agent.critic_target.load_state_dict(agent.critic.state_dict())
    agent.actor.requires_grad_(False)
    agent.actor_target.requires_grad_(False)
    agent.actor.eval()
    agent.actor_target.eval()
    return agent


@dataclass(frozen=True)
class CriticUpdateMetrics:
    critic_loss: float
    mean_q: float
    mean_target_q: float
    mean_abs_td: float


def critic_only_update(agent: DDPGAgent, replay: ReplayBuffer) -> CriticUpdateMetrics:
    """Metade-Critic de ``DDPGAgent.update``; o Actor não é tocado."""

    if any(parameter.requires_grad for parameter in agent.actor.parameters()):
        raise FrozenActorViolation("Actor precisa estar congelado")
    batch = replay.sample(agent.config.batch_size)
    tensors = agent._tensor_batch(batch)
    target_q = agent.bellman_target(batch)
    predicted_q = agent.critic(tensors["states"], tensors["actions"])
    critic_loss = nn.functional.mse_loss(predicted_q, target_q)
    agent.critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    agent.critic_optimizer.step()
    soft_update(agent.critic, agent.critic_target, agent.config.tau)
    agent.update_steps += 1
    return CriticUpdateMetrics(
        critic_loss=float(critic_loss.detach()),
        mean_q=float(predicted_q.detach().mean()),
        mean_target_q=float(target_q.detach().mean()),
        mean_abs_td=float((predicted_q - target_q).detach().abs().mean()),
    )


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """``G_t = sum_k gamma^k r_{t+k}`` até o fim da trajetória registrada."""

    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * running
        returns[index] = running
    return returns


def q_values(agent: DDPGAgent, states: np.ndarray, actions: np.ndarray, *, target: bool = False) -> np.ndarray:
    network = agent.critic_target if target else agent.critic
    with torch.no_grad():
        return network(
            torch.as_tensor(states, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32).reshape(-1, 1),
        ).numpy()[:, 0]


def bellman_targets(agent: DDPGAgent, replay: ReplayBuffer) -> np.ndarray:
    """Alvo de Bellman (com a rede-alvo atual) para todo o conteúdo do replay."""

    size = len(replay)
    with torch.no_grad():
        next_states = torch.as_tensor(replay.next_states[:size])
        next_q = agent.critic_target(next_states, agent.actor_target(next_states)).numpy()[:, 0]
    return replay.rewards[:size, 0] + agent.config.gamma * (1.0 - replay.terminated[:size, 0]) * next_q
