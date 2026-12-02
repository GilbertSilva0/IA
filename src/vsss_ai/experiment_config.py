"""Perfis JSON estritos para experimentos DDPG posteriores ao protocolo v1.

O carregador não altera os padrões históricos. Ele apenas materializa as
dataclasses já usadas pelo projeto quando ``--experiment-config`` é fornecido.
Geometria, estado de 16 valores e ação angular permanecem invariantes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .config import (
    COLLISION_MODEL_V1_LEGACY,
    COLLISION_MODEL_V2_PHYSICAL,
    COLLISION_MODELS,
    EnvironmentConfig,
    RewardConfig,
)
from .ddpg.config import DDPGConfig
from .ddpg.td3 import AlgorithmConfig, AlgorithmConfigError
from .environment_identity import VALIDATED_V2_TOLERANCE_M, environment_identity
from .experimental_reward import ExperimentalRewardConfig


class ExperimentConfigError(ValueError):
    pass


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ExperimentConfigError(f"{name} deve ser um objeto JSON")
    return dict(value)


def _strict_keys(values: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ExperimentConfigError(
            f"campos desconhecidos em {name}: {', '.join(sorted(unknown))}"
        )


@dataclass(frozen=True)
class TunableEnvironmentConfig:
    max_steps: int = 600
    control_interval_s: float = 0.1
    observation_normalization: str = "none"
    # Etapa 19A: ausente nos perfis históricos -> v1_legacy (comportamento
    # histórico). Perfis novos declaram v2_physical_contact explicitamente.
    collision_model: str = COLLISION_MODEL_V1_LEGACY
    collision_contact_tolerance_m: float | None = None

    def __post_init__(self) -> None:
        if self.collision_model not in COLLISION_MODELS:
            raise ExperimentConfigError(
                f"environment.collision_model desconhecido: {self.collision_model!r}"
            )
        tolerance = self.collision_contact_tolerance_m
        if self.collision_model == COLLISION_MODEL_V1_LEGACY and tolerance is not None:
            raise ExperimentConfigError(
                "collision_contact_tolerance_m só se aplica a v2_physical_contact"
            )
        if self.collision_model == COLLISION_MODEL_V2_PHYSICAL and tolerance is not None:
            if not isinstance(tolerance, (int, float)) or not math.isclose(
                float(tolerance), VALIDATED_V2_TOLERANCE_M, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ExperimentConfigError(
                    "collision_contact_tolerance_m difere do valor validado fisicamente "
                    f"na Etapa 18 ({VALIDATED_V2_TOLERANCE_M} m)"
                )
        if self.max_steps <= 0:
            raise ExperimentConfigError("environment.max_steps deve ser positivo")
        if not math.isfinite(self.control_interval_s) or self.control_interval_s <= 0:
            raise ExperimentConfigError(
                "environment.control_interval_s deve ser finito e positivo"
            )
        if self.observation_normalization != "none":
            raise ExperimentConfigError(
                "somente observation_normalization='none' está implementado; "
                "normalização exige revisão científica separada"
            )

    def collision_overrides(self) -> dict[str, Any]:
        overrides: dict[str, Any] = {"collision_model": self.collision_model}
        if self.collision_model == COLLISION_MODEL_V2_PHYSICAL:
            overrides["collision_contact_tolerance_m"] = VALIDATED_V2_TOLERANCE_M
        return overrides


@dataclass(frozen=True)
class ExperimentExecutionConfig:
    variant: str = "base"
    seed: int = 0
    episodes: int = 100
    checkpoint_every: int = 100
    evaluation_frequency: int = 100
    execution_authorized: bool = False

    def __post_init__(self) -> None:
        if self.variant not in ("base", "uvf", "experimental"):
            raise ExperimentConfigError(
                "execution.variant deve ser 'base', 'uvf' ou 'experimental'"
            )
        if self.seed < 0:
            raise ExperimentConfigError("execution.seed deve ser não negativo")
        if self.episodes <= 0 or self.checkpoint_every <= 0:
            raise ExperimentConfigError(
                "episodes e checkpoint_every devem ser positivos"
            )
        if self.evaluation_frequency < 0:
            raise ExperimentConfigError(
                "evaluation_frequency não pode ser negativo"
            )


@dataclass(frozen=True)
class ExperimentProfile:
    profile_id: str
    description: str
    ddpg: DDPGConfig
    environment: TunableEnvironmentConfig
    reward: RewardConfig
    execution: ExperimentExecutionConfig
    source_path: Path
    experimental_reward: ExperimentalRewardConfig | None = None
    environment_contract: Mapping[str, Any] | None = None
    # Etapa 22: ausente nos perfis históricos -> DDPG histórico, sem alteração.
    algorithm: AlgorithmConfig | None = None

    def environment_config(self) -> EnvironmentConfig:
        return replace(
            EnvironmentConfig(),
            max_steps=self.environment.max_steps,
            control_interval_s=self.environment.control_interval_s,
            use_uvf_reward=self.execution.variant == "uvf",
            reward=self.reward,
            **self.environment.collision_overrides(),
        )

    def normalized(self) -> dict[str, Any]:
        document = self._normalized_historical()
        if self.algorithm is not None:
            document["algorithm"] = asdict(self.algorithm)
        return document

    def _normalized_historical(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "profile_id": self.profile_id,
            "description": self.description,
            "ddpg": asdict(self.ddpg),
            "environment": asdict(self.environment),
            "reward": asdict(self.reward),
            "execution": asdict(self.execution),
            "experimental_reward": (
                asdict(self.experimental_reward)
                if self.experimental_reward is not None
                else None
            ),
            "source_path": str(self.source_path),
            "source_sha256": hashlib.sha256(self.source_path.read_bytes()).hexdigest(),
            "environment_contract": (
                dict(self.environment_contract) if self.environment_contract is not None else None
            ),
        }


def _reward_config(values: Mapping[str, Any]) -> RewardConfig:
    allowed = set(RewardConfig.__dataclass_fields__)
    _strict_keys(values, allowed, "reward")
    try:
        config = RewardConfig.from_mapping(values)
    except TypeError as exc:
        raise ExperimentConfigError(f"reward inválido: {exc}") from exc
    numeric = (
        config.success_reward,
        config.collision_penalty,
        config.out_of_bounds_penalty,
        config.progress_scale,
        config.base_step_penalty,
        config.uvf_beta,
        config.uvf_relative_step_penalty,
        config.vmax_mps,
    )
    if not all(math.isfinite(value) for value in numeric):
        raise ExperimentConfigError("reward contém valor não finito")
    if config.progress_scale < 0 or config.base_step_penalty < 0:
        raise ExperimentConfigError(
            "progress_scale e base_step_penalty não podem ser negativos"
        )
    if config.uvf_beta < 0 or config.uvf_relative_step_penalty < 0:
        raise ExperimentConfigError("parâmetros UVF não podem ser negativos")
    if config.vmax_mps <= 0:
        raise ExperimentConfigError("vmax_mps deve ser positivo")
    return config


def load_experiment_profile(path: str | Path) -> ExperimentProfile:
    source = Path(path).resolve()
    try:
        document = _mapping(json.loads(source.read_text(encoding="utf-8")), "raiz")
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentConfigError(f"não foi possível ler {source}: {exc}") from exc
    allowed_root = {
        "schema_version", "profile_id", "description", "methodology_contract",
        "ddpg", "environment", "reward", "execution", "experimental_reward",
        "environment_contract", "algorithm",
    }
    _strict_keys(document, allowed_root, "raiz")
    if document.get("schema_version") != 1:
        raise ExperimentConfigError("schema_version suportado é 1")
    profile_id = document.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ExperimentConfigError("profile_id deve ser uma string não vazia")
    description = document.get("description", "")
    if not isinstance(description, str):
        raise ExperimentConfigError("description deve ser string")

    contract = _mapping(document.get("methodology_contract", {}), "methodology_contract")
    _strict_keys(
        contract,
        {"observation_dimension", "action_dimension", "action_semantics"},
        "methodology_contract",
    )
    if contract.get("observation_dimension") != 16:
        raise ExperimentConfigError("observação acadêmica deve permanecer com 16 valores")
    if contract.get("action_dimension") != 1:
        raise ExperimentConfigError("ação acadêmica deve permanecer unidimensional")
    if contract.get("action_semantics") != "absolute_heading_radians":
        raise ExperimentConfigError("ação deve permanecer um heading absoluto em radianos")

    environment = _tunable_environment(document.get("environment", {}))

    execution_values = _mapping(document.get("execution", {}), "execution")
    _strict_keys(
        execution_values,
        {
            "variant", "seed", "episodes", "checkpoint_every",
            "evaluation_frequency", "execution_authorized",
        },
        "execution",
    )
    try:
        execution = ExperimentExecutionConfig(**execution_values)
    except TypeError as exc:
        raise ExperimentConfigError(f"execution inválido: {exc}") from exc

    ddpg_values = _mapping(document.get("ddpg", {}), "ddpg")
    tunable_ddpg = {
        "hidden_sizes", "actor_learning_rate", "critic_learning_rate", "gamma",
        "batch_size", "replay_capacity", "exploration_noise_start",
        "exploration_noise_end", "tau", "warmup_steps", "update_after_steps",
        "update_frequency", "gradient_steps", "exploration_decay_steps",
    }
    _strict_keys(ddpg_values, tunable_ddpg, "ddpg")
    try:
        ddpg = DDPGConfig.from_mapping(ddpg_values)
    except (TypeError, ValueError) as exc:
        raise ExperimentConfigError(f"ddpg inválido: {exc}") from exc
    ddpg = replace(
        ddpg,
        state_dim=16,
        action_dim=1,
        action_limit=math.pi,
        final_training_episodes=execution.episodes,
        max_episode_steps=environment.max_steps,
    )

    reward = _reward_config(_mapping(document.get("reward", {}), "reward"))
    experimental_values = document.get("experimental_reward")
    experimental_reward = None
    if experimental_values is not None:
        try:
            experimental_reward = ExperimentalRewardConfig.from_mapping(
                _mapping(experimental_values, "experimental_reward")
            )
        except (TypeError, ValueError) as exc:
            raise ExperimentConfigError(f"experimental_reward inválido: {exc}") from exc
    if execution.variant == "experimental" and experimental_reward is None:
        raise ExperimentConfigError(
            "variante experimental exige bloco experimental_reward"
        )
    if execution.variant != "experimental" and experimental_reward is not None:
        raise ExperimentConfigError(
            "experimental_reward só pode ser usado pela variante experimental"
        )
    if experimental_reward is not None and not math.isclose(
        experimental_reward.gamma, ddpg.gamma, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ExperimentConfigError(
            "gamma do potencial experimental deve coincidir com ddpg.gamma"
        )
    algorithm = None
    if "algorithm" in document:
        try:
            algorithm = AlgorithmConfig.from_mapping(_mapping(document["algorithm"], "algorithm"))
        except AlgorithmConfigError as exc:
            raise ExperimentConfigError(str(exc)) from exc
        if execution.variant == "experimental":
            raise ExperimentConfigError("algorithm não se combina com a variante experimental")
    profile = ExperimentProfile(
        profile_id=profile_id,
        description=description,
        ddpg=ddpg,
        environment=environment,
        reward=reward,
        execution=execution,
        source_path=source,
        experimental_reward=experimental_reward,
        algorithm=algorithm,
    )
    contract_values = document.get("environment_contract")
    if contract_values is not None:
        contract_mapping = _mapping(contract_values, "environment_contract")
        validate_environment_contract(contract_mapping, profile.environment_config())
        profile = replace(profile, environment_contract=contract_mapping)
    return profile


ENVIRONMENT_KEYS = {
    "max_steps", "control_interval_s", "observation_normalization",
    "collision_model", "collision_contact_tolerance_m",
}
ENVIRONMENT_CONTRACT_KEYS = {
    "environment_version", "collision_model", "collision_contact_tolerance_m",
    "corner_faces_modeled", "success_criterion", "timeout_semantics",
    "termination_priority", "notes",
}


def _tunable_environment(values: Any) -> TunableEnvironmentConfig:
    environment_values = _mapping(values, "environment")
    _strict_keys(environment_values, ENVIRONMENT_KEYS, "environment")
    try:
        return TunableEnvironmentConfig(**environment_values)
    except TypeError as exc:
        raise ExperimentConfigError(f"environment inválido: {exc}") from exc


def validate_environment_contract(
    contract: Mapping[str, Any], config: EnvironmentConfig
) -> None:
    """Confere que o contrato declarado no perfil descreve o ambiente real."""

    _strict_keys(contract, ENVIRONMENT_CONTRACT_KEYS, "environment_contract")
    identity = environment_identity(config)
    expected = {
        "environment_version": identity["environment_version"],
        "collision_model": identity["collision_model"],
        "corner_faces_modeled": identity["corner_faces_modeled"],
        "success_criterion": identity["success_criterion"]["id"],
        "timeout_semantics": identity["timeout_semantics"],
        "termination_priority": identity["termination_priority"],
    }
    for key, value in expected.items():
        if key in contract and contract[key] != value:
            raise ExperimentConfigError(
                f"environment_contract.{key}={contract[key]!r} diverge do ambiente "
                f"configurado ({value!r})"
            )
    if "collision_contact_tolerance_m" in contract and not math.isclose(
        float(contract["collision_contact_tolerance_m"]),
        identity["collision_contact_tolerance_m"],
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ExperimentConfigError(
            "environment_contract.collision_contact_tolerance_m diverge do ambiente"
        )


@dataclass(frozen=True)
class EnvironmentProfile:
    """Perfil somente de ambiente, para experimentos não-DDPG (Etapa 19B)."""

    profile_id: str
    environment: TunableEnvironmentConfig
    environment_contract: Mapping[str, Any]
    source_path: Path
    document: Mapping[str, Any]

    def environment_config(self, *, use_uvf_reward: bool = False) -> EnvironmentConfig:
        return replace(
            EnvironmentConfig(),
            max_steps=self.environment.max_steps,
            control_interval_s=self.environment.control_interval_s,
            use_uvf_reward=use_uvf_reward,
            **self.environment.collision_overrides(),
        )


def load_environment_profile(path: str | Path) -> EnvironmentProfile:
    """Carrega um perfil de ambiente com contrato obrigatório e validado."""

    source = Path(path).resolve()
    try:
        document = _mapping(json.loads(source.read_text(encoding="utf-8")), "raiz")
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentConfigError(f"não foi possível ler {source}: {exc}") from exc
    if document.get("schema_version") != 1:
        raise ExperimentConfigError("schema_version suportado é 1")
    profile_id = document.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ExperimentConfigError("profile_id deve ser uma string não vazia")
    environment = _tunable_environment(document.get("environment"))
    if "environment_contract" not in document:
        raise ExperimentConfigError("perfil de ambiente exige environment_contract")
    contract = _mapping(document["environment_contract"], "environment_contract")
    profile = EnvironmentProfile(profile_id, environment, contract, source, document)
    validate_environment_contract(contract, profile.environment_config())
    return profile
