from __future__ import annotations

import math

import torch

from vsss_ai.ddpg.networks import Actor, Critic


def test_actor_and_critic_dimensions_and_action_bounds():
    actor = Actor()
    critic = Critic()
    states = torch.randn(7, 16)
    actions = actor(states)
    assert actions.shape == (7, 1)
    assert torch.all(actions <= math.pi)
    assert torch.all(actions >= -math.pi)
    assert critic(states, actions).shape == (7, 1)
    linear_layers = [item for item in actor.modules() if isinstance(item, torch.nn.Linear)]
    assert [(item.in_features, item.out_features) for item in linear_layers] == [
        (16, 256), (256, 256), (256, 1)
    ]
