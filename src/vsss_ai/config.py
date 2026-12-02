"""Configurações explícitas e provisórias do ambiente.

Os valores de recompensa e controle ainda não são hiperparâmetros acadêmicos
definitivos. Eles existem para tornar o ambiente executável e testável antes
do protocolo experimental e do treinamento DDPG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


UVF_REWARD_PROFILE_V1_LEGACY = "uvf_v1_legacy_weight_1"
UVF_REWARD_PROFILE_V2_BETA = "uvf_v2_beta_0_01"

# Etapa 18: modelos de detecção de colisão física.
# v1_legacy reproduz bit a bit os protocolos históricos (Etapas 1-17).
# v2_physical_contact corrige contatos não detectados (tolerância zero e cantos).
COLLISION_MODEL_V1_LEGACY = "v1_legacy"
COLLISION_MODEL_V2_PHYSICAL = "v2_physical_contact"
COLLISION_MODELS = (COLLISION_MODEL_V1_LEGACY, COLLISION_MODEL_V2_PHYSICAL)


@dataclass(frozen=True)
class RewardConfig:
    success_reward: float = 10.0
    collision_penalty: float = -10.0
    out_of_bounds_penalty: float = -10.0
    progress_scale: float = 1.0
    base_step_penalty: float = 0.01
    # Adaptação experimental própria: beta multiplica todo o componente UVF.
    # O perfil legado permanece construível para reproduzir Etapas 5/6.
    uvf_reward_profile: str = UVF_REWARD_PROFILE_V2_BETA
    uvf_beta: float = 0.01
    uvf_relative_step_penalty: float = 0.01
    vmax_mps: float = 0.5

    @classmethod
    def legacy_uvf_v1(cls, **overrides: Any) -> "RewardConfig":
        values: dict[str, Any] = {
            "uvf_reward_profile": UVF_REWARD_PROFILE_V1_LEGACY,
            "uvf_beta": 1.0,
            "uvf_relative_step_penalty": 0.01,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RewardConfig":
        return cls(**dict(values))


def reward_config_from_checkpoint(
    training_state: Mapping[str, Any], *, use_uvf_reward: bool
) -> RewardConfig:
    """Restaura a escala registrada; UVF antigo sem metadado usa o perfil v1."""

    stored = training_state.get("reward_config")
    if stored is not None:
        if not isinstance(stored, Mapping):
            raise ValueError("reward_config do checkpoint deve ser um mapeamento")
        return RewardConfig.from_mapping(stored)
    if use_uvf_reward:
        return RewardConfig.legacy_uvf_v1()
    return RewardConfig()


@dataclass(frozen=True)
class ControllerConfig:
    forward_wheel_speed: float = 18.0
    turn_gain: float = 8.0
    max_turn_component: float = 18.0
    max_wheel_speed: float = 24.0
    heading_slowdown_power: float = 1.0
    obstacle_min_speed_scale: float = 0.20


@dataclass(frozen=True)
class UVFConfig:
    spiral_radius_m: float = 0.0755485
    spiral_smoothing_m: float = 0.0691405
    # δ=4,57 cm e Ko=0,12 são os valores otimizados informados no artigo.
    obstacle_sigma_m: float = 0.0457
    obstacle_shift_gain_s: float = 0.12
    # Extensão explícita para evitar mínimos locais com vários obstáculos.
    obstacle_repulsion_gain: float = 1.0
    obstacle_tangential_gain: float = 2.0
    # O artigo usa dmin=3,48 cm para robô de 7,5 cm. No perfil Parsian ativo
    # do FIRASim, o robô é um quadrado de semilado 3,75 cm; contato entre
    # cantos pode ocorrer até 2*sqrt(2)*0,0375 = 10,61 cm entre centros.
    obstacle_min_distance_m: float = 0.107
    target_heading_rad: float = 0.0


@dataclass(frozen=True)
class EnvironmentConfig:
    agent_id: int = 0
    agent_yellow: bool = False
    obstacle_ids: tuple[int, int, int] = (0, 1, 2)
    obstacle_yellow: bool = True
    # "Radius" é o semilado do PBox no perfil ativo config/Parsian.ini.
    robot_radius_m: float = 0.0375
    ball_radius_m: float = 0.0215
    # Métrica histórica preservada somente para relatório; não termina episódio.
    legacy_center_success_distance_m: float = 0.05
    # Folga numérica de 0,1 mm no teste quadrado-círculo.
    target_contact_tolerance_m: float = 0.0001
    max_steps: int = 600
    control_interval_s: float = 0.10
    frame_timeout_s: float = 2.0
    reset_timeout_s: float = 6.0
    reset_resend_interval_s: float = 0.10
    reset_required_frames: int = 3
    reset_position_tolerance_m: float = 0.025
    reset_orientation_tolerance_rad: float = 0.08
    reset_speed_tolerance_mps: float = 0.035
    reset_angular_speed_tolerance_rps: float = 0.35
    # 0,15 m supera o raio circunscrito do chassi Parsian (0,0375*sqrt(2)).
    sampling_margin_m: float = 0.15
    sampling_min_robot_distance_m: float = 0.25
    sampling_min_target_distance_m: float = 0.35
    sampling_attempts: int = 10_000
    use_uvf_reward: bool = True
    # Etapa 18. O padrão preserva o ambiente histórico; experimentos novos
    # devem selecionar explicitamente COLLISION_MODEL_V2_PHYSICAL.
    collision_model: str = COLLISION_MODEL_V1_LEGACY
    # Somente v2. 0,2 mm = média geométrica entre a maior folga de contato em
    # repouso medida no FIRASim (0,043 mm; histórico 0,05 mm) e a menor folga
    # sem contato medida em passagem segura (0,80 mm). Ver STAGE18.
    collision_contact_tolerance_m: float = 0.0002
    # Espessura das paredes do FIRASim (Divisão B); define a face dos cantos.
    field_wall_thickness_m: float = 0.025
    reward: RewardConfig = field(default_factory=RewardConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    uvf: UVFConfig = field(default_factory=UVFConfig)

