"""Políticas analíticas usadas como baselines, sem aprendizado."""

from __future__ import annotations

import math

import numpy as np


class UVFPolicy:
    """Converte os componentes UVF da observação na ação angular acadêmica."""

    observation_dimension = 16
    action_low = -math.pi
    action_high = math.pi

    def predict(self, observation: np.ndarray) -> np.ndarray:
        state = np.asarray(observation, dtype=np.float32)
        if state.shape != (self.observation_dimension,):
            raise ValueError("observação da política UVF deve ter shape (16,)")
        direction = state[8:10]
        if not np.all(np.isfinite(direction)):
            raise ValueError("direção UVF não finita")
        magnitude = float(np.linalg.norm(direction))
        if magnitude <= 1e-8:
            raise ValueError("direção UVF degenerada")
        angle = math.atan2(float(direction[1]), float(direction[0]))
        return np.array([angle], dtype=np.float32)

