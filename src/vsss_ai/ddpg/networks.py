"""Redes Actor e Critic da arquitetura DDPG congelada para a Etapa 5."""

from __future__ import annotations

import torch
from torch import nn


def _linear_stack(input_dim: int, hidden_sizes: tuple[int, int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = input_dim
    for size in hidden_sizes:
        layers.extend((nn.Linear(current, size), nn.ReLU()))
        current = size
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(
        self,
        state_dim: int = 16,
        action_dim: int = 1,
        hidden_sizes: tuple[int, int] = (256, 256),
        action_limit: float = torch.pi,
    ) -> None:
        super().__init__()
        self.backbone = _linear_stack(state_dim, hidden_sizes)
        self.output = nn.Linear(hidden_sizes[-1], action_dim)
        self.action_limit = float(action_limit)
        nn.init.uniform_(self.output.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.output.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.output(self.backbone(state))) * self.action_limit


class Critic(nn.Module):
    def __init__(
        self,
        state_dim: int = 16,
        action_dim: int = 1,
        hidden_sizes: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.backbone = _linear_stack(state_dim + action_dim, hidden_sizes)
        self.output = nn.Linear(hidden_sizes[-1], 1)
        nn.init.uniform_(self.output.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.output.bias, -3e-3, 3e-3)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if state.shape[:-1] != action.shape[:-1]:
            raise ValueError("estado e ação devem compartilhar dimensões de batch")
        return self.output(self.backbone(torch.cat((state, action), dim=-1)))
