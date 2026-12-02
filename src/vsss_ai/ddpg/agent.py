"""Agente Deep Deterministic Policy Gradient em PyTorch."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import DDPGConfig
from .networks import Actor, Critic
from .replay_buffer import ReplayBuffer, TransitionBatch


@dataclass(frozen=True)
class UpdateMetrics:
    actor_loss: float
    critic_loss: float
    mean_q: float
    mean_target_q: float


def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau deve estar em [0, 1]")
    with torch.no_grad():
        for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters(), strict=True
        ):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)


class DDPGAgent:
    def __init__(
        self,
        config: DDPGConfig | None = None,
        *,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.config = config or DDPGConfig()
        self.device = torch.device(device)
        self.actor = Actor(
            self.config.state_dim,
            self.config.action_dim,
            self.config.hidden_sizes,
            self.config.action_limit,
        ).to(self.device)
        self.critic = Critic(
            self.config.state_dim,
            self.config.action_dim,
            self.config.hidden_sizes,
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.actor_target.requires_grad_(False)
        self.critic_target.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_learning_rate
        )
        self.noise_rng = np.random.default_rng(seed)
        self.environment_steps = 0
        self.update_steps = 0

    def noise_standard_deviation(self) -> float:
        return self.config.noise_standard_deviation(self.environment_steps)

    def select_action(self, observation: np.ndarray, *, explore: bool) -> np.ndarray:
        state = np.asarray(observation, dtype=np.float32)
        if state.shape != (self.config.state_dim,) or not np.all(np.isfinite(state)):
            raise ValueError(f"observação deve ser finita com shape ({self.config.state_dim},)")
        was_training = self.actor.training
        self.actor.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
            action = self.actor(tensor).cpu().numpy()[0]
        self.actor.train(was_training)
        if explore:
            action = action + self.noise_rng.normal(
                0.0, self.noise_standard_deviation(), size=self.config.action_dim
            )
        return np.clip(
            action, -self.config.action_limit, self.config.action_limit
        ).astype(np.float32)

    def random_action(self) -> np.ndarray:
        return self.noise_rng.uniform(
            -self.config.action_limit,
            self.config.action_limit,
            size=self.config.action_dim,
        ).astype(np.float32)

    def record_environment_step(self) -> None:
        self.environment_steps += 1

    def _tensor_batch(self, batch: TransitionBatch) -> dict[str, torch.Tensor]:
        return {
            name: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for name, value in batch.__dict__.items()
        }

    def bellman_target(self, batch: TransitionBatch) -> torch.Tensor:
        tensors = self._tensor_batch(batch)
        with torch.no_grad():
            next_actions = self.actor_target(tensors["next_states"])
            next_q = self.critic_target(tensors["next_states"], next_actions)
            # Gymnasium: truncamento por limite de tempo preserva bootstrap;
            # somente terminated elimina o valor futuro.
            return tensors["rewards"] + self.config.gamma * (
                1.0 - tensors["terminated"]
            ) * next_q

    def update(self, replay: ReplayBuffer) -> UpdateMetrics:
        if len(replay) < self.config.batch_size:
            raise ValueError("replay ainda não contém um batch completo")
        batch = replay.sample(self.config.batch_size)
        tensors = self._tensor_batch(batch)
        target_q = self.bellman_target(batch)

        predicted_q = self.critic(tensors["states"], tensors["actions"])
        critic_loss = nn.functional.mse_loss(predicted_q, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_actions = self.actor(tensors["states"])
        actor_loss = -self.critic(tensors["states"], actor_actions).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        soft_update(self.actor, self.actor_target, self.config.tau)
        soft_update(self.critic, self.critic_target, self.config.tau)
        self.update_steps += 1
        return UpdateMetrics(
            actor_loss=float(actor_loss.detach().cpu()),
            critic_loss=float(critic_loss.detach().cpu()),
            mean_q=float(predicted_q.detach().mean().cpu()),
            mean_target_q=float(target_q.detach().mean().cpu()),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "noise_rng_state": self.noise_rng.bit_generator.state,
            "environment_steps": self.environment_steps,
            "update_steps": self.update_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic_target.load_state_dict(state["critic_target"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self._optimizer_to_device(self.actor_optimizer)
        self._optimizer_to_device(self.critic_optimizer)
        self.noise_rng.bit_generator.state = state["noise_rng_state"]
        self.environment_steps = int(state["environment_steps"])
        self.update_steps = int(state["update_steps"])

    def _optimizer_to_device(self, optimizer: torch.optim.Optimizer) -> None:
        """Garante portabilidade de checkpoints entre CPU e CUDA."""

        for optimizer_state in optimizer.state.values():
            for name, value in optimizer_state.items():
                if isinstance(value, torch.Tensor):
                    optimizer_state[name] = value.to(self.device)
