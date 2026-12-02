"""Contratos explícitos de observação (Etapa 19B).

``observation_16_uvf`` é exatamente o vetor histórico produzido por
``VSSSNavigationEnv._observation``. ``observation_14_no_uvf`` remove somente
os índices 8 e 9 (componentes da direção UVF) e preserva a ordem dos demais.
Nenhum contrato normaliza valores.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

OBSERVATION_16_UVF = "observation_16_uvf"
OBSERVATION_14_NO_UVF = "observation_14_no_uvf"
UVF_INDICES = (8, 9)

# Ordem e semântica conferidas em env.py (_observation, docstring da classe).
ELEMENTS_16: tuple[dict[str, str], ...] = (
    {"name": "robot_x", "meaning": "posição x do agente (referencial global do campo)", "unit": "m"},
    {"name": "robot_y", "meaning": "posição y do agente (referencial global do campo)", "unit": "m"},
    {"name": "sin_theta", "meaning": "seno da orientação global do agente", "unit": "1"},
    {"name": "cos_theta", "meaning": "cosseno da orientação global do agente", "unit": "1"},
    {"name": "robot_vx", "meaning": "velocidade x do agente (visão)", "unit": "m/s"},
    {"name": "robot_vy", "meaning": "velocidade y do agente (visão)", "unit": "m/s"},
    {"name": "target_dx", "meaning": "bola.x - agente.x (global)", "unit": "m"},
    {"name": "target_dy", "meaning": "bola.y - agente.y (global)", "unit": "m"},
    {"name": "uvf_x", "meaning": "componente x da direção unitária do UVF", "unit": "1"},
    {"name": "uvf_y", "meaning": "componente y da direção unitária do UVF", "unit": "1"},
    {"name": "obstacle_0_dx", "meaning": "obstáculo0.x - agente.x (global)", "unit": "m"},
    {"name": "obstacle_0_dy", "meaning": "obstáculo0.y - agente.y (global)", "unit": "m"},
    {"name": "obstacle_1_dx", "meaning": "obstáculo1.x - agente.x (global)", "unit": "m"},
    {"name": "obstacle_1_dy", "meaning": "obstáculo1.y - agente.y (global)", "unit": "m"},
    {"name": "obstacle_2_dx", "meaning": "obstáculo2.x - agente.x (global)", "unit": "m"},
    {"name": "obstacle_2_dy", "meaning": "obstáculo2.y - agente.y (global)", "unit": "m"},
)


@dataclass(frozen=True)
class ObservationContract:
    name: str
    source_indices: tuple[int, ...]

    @property
    def dimension(self) -> int:
        return len(self.source_indices)

    @property
    def includes_uvf_heading(self) -> bool:
        return all(index in self.source_indices for index in UVF_INDICES)

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "source": "VSSSNavigationEnv._observation (16 valores)",
            "source_indices": list(self.source_indices),
            "elements": [ELEMENTS_16[index] for index in self.source_indices],
            "normalization": "none",
            "dtype": "float32",
        }

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.definition(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def metadata(self) -> dict[str, Any]:
        return {**self.definition(), "definition_sha256": self.sha256}

    def project(self, observation16: np.ndarray) -> np.ndarray:
        values = np.asarray(observation16, dtype=np.float32)
        if values.shape[-1] != 16:
            raise ValueError("a projeção exige a observação histórica de 16 valores")
        return np.ascontiguousarray(values[..., list(self.source_indices)], dtype=np.float32)


CONTRACTS: dict[str, ObservationContract] = {
    OBSERVATION_16_UVF: ObservationContract(OBSERVATION_16_UVF, tuple(range(16))),
    OBSERVATION_14_NO_UVF: ObservationContract(
        OBSERVATION_14_NO_UVF, tuple(index for index in range(16) if index not in UVF_INDICES)
    ),
}


def get_contract(name: str) -> ObservationContract:
    try:
        return CONTRACTS[name]
    except KeyError as error:
        raise ValueError(f"contrato de observação desconhecido: {name!r}") from error


class ObservationContractWrapper(gym.ObservationWrapper):
    """Expõe ao agente somente os elementos do contrato; o ambiente não muda."""

    def __init__(self, env: gym.Env, contract: ObservationContract) -> None:
        super().__init__(env)
        self.contract = contract
        base = env.observation_space
        indices = list(contract.source_indices)
        self.observation_space = spaces.Box(
            low=base.low[indices], high=base.high[indices], dtype=np.float32
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self.contract.project(observation)
