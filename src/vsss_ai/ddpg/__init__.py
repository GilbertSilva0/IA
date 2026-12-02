"""Infraestrutura DDPG compartilhada pelas variantes base e UVF."""

from .agent import DDPGAgent, UpdateMetrics
from .config import DDPGConfig
from .networks import Actor, Critic
from .replay_buffer import ReplayBuffer, TransitionBatch
from .variants import BASE_VARIANT, UVF_VARIANT, RewardVariant

__all__ = [
    "Actor",
    "Critic",
    "DDPGAgent",
    "DDPGConfig",
    "ReplayBuffer",
    "TransitionBatch",
    "UpdateMetrics",
    "RewardVariant",
    "BASE_VARIANT",
    "UVF_VARIANT",
]
