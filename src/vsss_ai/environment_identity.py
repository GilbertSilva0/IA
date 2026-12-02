"""Identidade científica do ambiente (Etapa 19A).

Concentra em um só lugar:

* a descrição registrável do ambiente efetivamente usado (modelo de colisão,
  tolerância, critério de sucesso, semântica de término/truncamento);
* a leitura dessa identidade a partir de checkpoints, inclusive legados que
  não a registravam (reconhecidos explicitamente como ``v1_legacy`` inferido);
* a regra de compatibilidade checkpoint × avaliação, que recusa diferenças
  silenciosas e só admite avaliação cruzada com autorização explícita;
* a versão do código (commit, worktree e hashes das fontes científicas).

Nada aqui altera o comportamento do ambiente.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Mapping

from .config import (
    COLLISION_MODEL_V1_LEGACY,
    COLLISION_MODEL_V2_PHYSICAL,
    COLLISION_MODELS,
    EnvironmentConfig,
)

IDENTITY_SCHEMA_VERSION = 1
ENVIRONMENT_VERSIONS = {
    COLLISION_MODEL_V1_LEGACY: "vsss_navigation_env_v1_legacy",
    COLLISION_MODEL_V2_PHYSICAL: "vsss_navigation_env_v2_physical_contact_stage18",
}
# Valor fisicamente validado na Etapa 18; perfis não podem escolher outro.
VALIDATED_V2_TOLERANCE_M = 0.0002
SUCCESS_CRITERION_ID = "oriented_square_circle_contact_v1"
TIMEOUT_SEMANTICS_ID = "truncated_at_max_steps_with_bootstrap_v1"
TERMINATION_PRIORITY = ("collision", "out_of_bounds", "wall_collision", "target_contact")

ORIGIN_RECORDED = "recorded"
ORIGIN_LEGACY_INFERRED = "legacy_checkpoint_without_collision_metadata"

SCIENTIFIC_SOURCES = (
    "src/vsss_ai/env.py",
    "src/vsss_ai/config.py",
    "src/vsss_ai/collision_geometry.py",
    "src/vsss_ai/controller.py",
    "src/vsss_ai/rewards.py",
    "src/vsss_ai/uvf.py",
    "src/vsss_ai/experimental_reward.py",
    "src/vsss_ai/ddpg/agent.py",
    "src/vsss_ai/ddpg/networks.py",
    "src/vsss_ai/ddpg/training.py",
)

ROOT = Path(__file__).resolve().parents[2]


class EnvironmentCompatibilityError(RuntimeError):
    """Checkpoint e ambiente de avaliação divergem sem autorização explícita."""


def environment_identity(config: EnvironmentConfig) -> dict[str, Any]:
    """Descrição registrável do ambiente efetivamente instanciado."""

    if config.collision_model not in COLLISION_MODELS:
        raise ValueError(f"collision_model desconhecido: {config.collision_model}")
    physical = config.collision_model == COLLISION_MODEL_V2_PHYSICAL
    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "metadata_origin": ORIGIN_RECORDED,
        "environment_version": ENVIRONMENT_VERSIONS[config.collision_model],
        "collision_model": config.collision_model,
        # No v1 a comparação é estrita: tolerância efetiva zero e sem cantos.
        "collision_contact_tolerance_m": (
            float(config.collision_contact_tolerance_m) if physical else 0.0
        ),
        "corner_faces_modeled": physical,
        "field_wall_thickness_m": float(config.field_wall_thickness_m) if physical else None,
        "robot_half_extent_m": float(config.robot_radius_m),
        "success_criterion": {
            "id": SUCCESS_CRITERION_ID,
            "ball_radius_m": float(config.ball_radius_m),
            "contact_tolerance_m": float(config.target_contact_tolerance_m),
            "body": "chassis_square",
        },
        "termination_priority": list(TERMINATION_PRIORITY),
        "timeout_semantics": TIMEOUT_SEMANTICS_ID,
        "max_steps": int(config.max_steps),
        "control_interval_s": float(config.control_interval_s),
        "observation_dimension": 16,
        "action_semantics": "absolute_heading_radians",
    }


def legacy_environment_identity() -> dict[str, Any]:
    """Identidade atribuída a checkpoints anteriores à Etapa 19A."""

    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "metadata_origin": ORIGIN_LEGACY_INFERRED,
        "environment_version": ENVIRONMENT_VERSIONS[COLLISION_MODEL_V1_LEGACY],
        "collision_model": COLLISION_MODEL_V1_LEGACY,
        "collision_contact_tolerance_m": 0.0,
        "corner_faces_modeled": False,
        "note": (
            "checkpoint sem metadados de colisão: anterior à Etapa 19A, "
            "portanto treinado no ambiente v1_legacy; não se presume v2"
        ),
    }


def checkpoint_environment_identity(training_state: Mapping[str, Any]) -> dict[str, Any]:
    """Lê a identidade de um ``training_state``; legados viram v1 inferido."""

    stored = training_state.get("environment_identity")
    if stored is None:
        return legacy_environment_identity()
    if not isinstance(stored, Mapping):
        raise EnvironmentCompatibilityError("environment_identity do checkpoint é inválida")
    model = stored.get("collision_model")
    if model not in COLLISION_MODELS:
        raise EnvironmentCompatibilityError(
            f"checkpoint declara collision_model desconhecido: {model!r}"
        )
    return dict(stored)


def environment_overrides_from_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Campos de ``EnvironmentConfig`` que reproduzem a regra de colisão registrada."""

    model = identity["collision_model"]
    overrides: dict[str, Any] = {"collision_model": model}
    if model == COLLISION_MODEL_V2_PHYSICAL:
        overrides["collision_contact_tolerance_m"] = float(
            identity["collision_contact_tolerance_m"]
        )
        if identity.get("field_wall_thickness_m") is not None:
            overrides["field_wall_thickness_m"] = float(identity["field_wall_thickness_m"])
    return overrides


def _collision_signature(identity: Mapping[str, Any]) -> tuple[Any, ...]:
    model = identity["collision_model"]
    if model == COLLISION_MODEL_V1_LEGACY:
        return (model,)
    return (
        model,
        round(float(identity["collision_contact_tolerance_m"]), 12),
        round(float(identity.get("field_wall_thickness_m") or 0.0), 12),
    )


def check_evaluation_compatibility(
    checkpoint_identity: Mapping[str, Any],
    evaluation_config: EnvironmentConfig,
    *,
    allow_cross_environment: bool,
) -> dict[str, Any]:
    """Compara a regra de colisão do treino com a da avaliação.

    Diferença sem autorização gera ``EnvironmentCompatibilityError``. Com
    autorização, o resultado é marcado como avaliação cruzada.
    """

    evaluation_identity = environment_identity(evaluation_config)
    same = _collision_signature(checkpoint_identity) == _collision_signature(evaluation_identity)
    if not same and not allow_cross_environment:
        raise EnvironmentCompatibilityError(
            "ambiente de avaliação diverge do checkpoint: treino="
            f"{checkpoint_identity['collision_model']} "
            f"(tolerância {checkpoint_identity.get('collision_contact_tolerance_m')}), "
            f"avaliação={evaluation_identity['collision_model']} "
            f"(tolerância {evaluation_identity['collision_contact_tolerance_m']}); "
            "use --allow-cross-environment somente para avaliação cruzada declarada"
        )
    return {
        "checkpoint_environment": dict(checkpoint_identity),
        "evaluation_environment": evaluation_identity,
        "collision_rule_matches_training": same,
        "cross_environment_evaluation": not same,
        "cross_environment_explicitly_authorized": bool(allow_cross_environment and not same),
        "checkpoint_identity_inferred_from_legacy": (
            checkpoint_identity.get("metadata_origin") == ORIGIN_LEGACY_INFERRED
        ),
    }


def _git(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def code_version(root: Path | None = None) -> dict[str, Any]:
    """Commit, estado do worktree e SHA-256 das fontes científicas."""

    base = root or ROOT
    hashes: dict[str, str | None] = {}
    for relative in SCIENTIFIC_SOURCES:
        path = base / relative
        hashes[relative] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        )
    status = _git("status", "--porcelain")
    return {
        "repository_commit": _git("rev-parse", "HEAD"),
        "repository_dirty": None if status is None else bool(status),
        "scientific_source_sha256": hashes,
    }
