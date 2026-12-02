"""Checkpoints transacionais do agente, replay e estados aleatórios."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch

from .agent import DDPGAgent
from .config import DDPGConfig
from .replay_buffer import ReplayBuffer
from .seeding import capture_global_rng_state, restore_global_rng_state
from .td3 import TD3Agent, algorithm_from_payload, make_agent


CHECKPOINT_SCHEMA_VERSION = 2


class CheckpointIntegrityError(ValueError):
    """O arquivo não é um checkpoint íntegro e retomável."""


def runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "device_cuda_available": str(torch.cuda.is_available()),
    }


def integrity_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.sha256.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_replace_bytes(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    encoded = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_replace_bytes(path, lambda stream: stream.write(encoded))


def save_checkpoint(
    path: Path,
    agent: DDPGAgent,
    replay: ReplayBuffer,
    training_state: dict[str, Any],
    *,
    include_replay: bool = True,
    episode_boundary: bool = True,
) -> None:
    """Grava payload e manifesto de integridade por substituição atômica.

    Somente snapshots com ``episode_boundary=True`` podem ser usados em retomada.
    Um diagnóstico de interrupção pode conter um episódio parcial e é deliberadamente
    marcado como não retomável.
    """

    completed = int(training_state.get("completed_episodes", 0))
    next_episode = int(training_state.get("next_episode", completed))
    if episode_boundary and completed != next_episode:
        raise ValueError("checkpoint de fronteira exige completed_episodes == next_episode")
    episode_results = training_state.get("episode_results")
    if episode_boundary and episode_results is not None and len(episode_results) != completed:
        raise ValueError("snapshot de métricas deve conter exatamente os episódios concluídos")
    evaluations = training_state.get("periodic_evaluations", [])
    evaluation_episodes = [item.get("after_episode") for item in evaluations]
    if episode_boundary and len(evaluation_episodes) != len(set(evaluation_episodes)):
        raise ValueError("snapshot de métricas contém avaliações periódicas duplicadas")
    checkpoint_id = uuid.uuid4().hex
    transaction = {
        "checkpoint_id": checkpoint_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "episode_boundary": bool(episode_boundary),
        "resume_eligible": bool(episode_boundary),
        "completed_episodes": completed,
    }
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "transaction": transaction,
        "ddpg_config": asdict(agent.config),
        "agent": agent.state_dict(),
        "replay": replay.state_dict(include_data=include_replay),
        "training_state": training_state,
        "global_rng_state": capture_global_rng_state(),
        "versions": runtime_versions(),
    }
    if isinstance(agent, TD3Agent):
        # Etapa 22: só agentes TD3 gravam esta chave; o payload histórico não muda.
        payload["algorithm_config"] = asdict(agent.algorithm)
    _atomic_replace_bytes(path, lambda stream: torch.save(payload, stream))
    manifest = {
        "schema_version": 1,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_id": checkpoint_id,
        "path": path.name,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "episode_boundary": bool(episode_boundary),
        "resume_eligible": bool(episode_boundary),
        "completed_episodes": completed,
    }
    _atomic_json(integrity_path(path), manifest)


def _verify_integrity(path: Path, *, required: bool) -> dict[str, Any] | None:
    manifest_path = integrity_path(path)
    if not manifest_path.exists():
        if required:
            raise CheckpointIntegrityError(f"manifesto de integridade ausente: {manifest_path}")
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointIntegrityError(f"manifesto de integridade inválido: {error}") from error
    if int(manifest.get("size_bytes", -1)) != path.stat().st_size:
        raise CheckpointIntegrityError("tamanho do checkpoint difere do manifesto")
    if str(manifest.get("sha256")) != _sha256(path):
        raise CheckpointIntegrityError("SHA-256 do checkpoint difere do manifesto")
    return manifest


def read_checkpoint(
    path: Path,
    device: str | torch.device = "cpu",
    *,
    require_integrity: bool = False,
    require_episode_boundary: bool = False,
) -> dict[str, Any]:
    manifest = _verify_integrity(path, required=require_integrity)
    try:
        # O payload sempre entra pela CPU. Redes e estados dos otimizadores são
        # transferidos explicitamente por DDPGAgent.load_state_dict(). Isso mantém
        # torch_cpu RNG como CPU ByteTensor e permite migrar checkpoints entre
        # hosts CPU/CUDA sem alterar a configuração científica persistida.
        payload = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
    except Exception as error:
        raise CheckpointIntegrityError(f"checkpoint ilegível: {error}") from error
    schema = payload.get("schema_version")
    if schema not in (1, CHECKPOINT_SCHEMA_VERSION):
        raise CheckpointIntegrityError("versão de checkpoint DDPG incompatível")
    transaction = payload.get("transaction")
    if schema == CHECKPOINT_SCHEMA_VERSION:
        if not isinstance(transaction, dict):
            raise CheckpointIntegrityError("metadados transacionais ausentes")
        if manifest and transaction.get("checkpoint_id") != manifest.get("checkpoint_id"):
            raise CheckpointIntegrityError("identificador do payload difere do manifesto")
    if require_episode_boundary:
        if schema == 1:
            raise CheckpointIntegrityError("checkpoint legado não comprova fronteira de episódio")
        if not transaction.get("episode_boundary") or not transaction.get("resume_eligible"):
            raise CheckpointIntegrityError("checkpoint não é uma fronteira retomável")
        state = payload.get("training_state", {})
        if int(state.get("completed_episodes", -1)) != int(state.get("next_episode", -2)):
            raise CheckpointIntegrityError("contadores de episódio não formam uma fronteira")
    return payload


def discover_latest_valid_checkpoint(
    directory: Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[Path, list[dict[str, str]]]:
    """Seleciona o checkpoint íntegro mais avançado e informa rejeições."""

    candidates: list[tuple[int, Path]] = []
    rejected: list[dict[str, str]] = []
    for path in sorted(directory.glob("*.pt")):
        try:
            payload = read_checkpoint(
                path,
                device,
                require_integrity=True,
                require_episode_boundary=True,
            )
            completed = int(payload["training_state"]["completed_episodes"])
            candidates.append((completed, path))
        except (CheckpointIntegrityError, OSError, KeyError, TypeError, ValueError) as error:
            rejected.append({"path": str(path), "reason": str(error)})
    if not candidates:
        raise CheckpointIntegrityError(f"nenhum checkpoint retomável em {directory}")
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return candidates[-1][1], rejected


def build_from_checkpoint(
    path: Path,
    *,
    device: str | torch.device = "cpu",
    restore_rng: bool = True,
    require_integrity: bool = False,
    require_episode_boundary: bool = False,
) -> tuple[DDPGAgent, ReplayBuffer, dict[str, Any], dict[str, Any]]:
    payload = read_checkpoint(
        path,
        device,
        require_integrity=require_integrity,
        require_episode_boundary=require_episode_boundary,
    )
    config = DDPGConfig.from_mapping(payload["ddpg_config"])
    training_seed = int(payload["training_state"]["seed"])
    # Demonstrações (td3_bc_online) são restauradas do próprio estado do agente.
    agent = make_agent(config, algorithm_from_payload(payload), seed=training_seed,
                       device=device, load_demonstrations=False)
    replay = ReplayBuffer(
        config.state_dim,
        config.action_dim,
        config.replay_capacity,
        seed=training_seed + 1,
    )
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    if restore_rng:
        restore_global_rng_state(payload["global_rng_state"])
    return agent, replay, dict(payload["training_state"]), payload


def load_agent_for_evaluation(
    path: Path, *, device: str | torch.device = "cpu"
) -> tuple[DDPGAgent, dict[str, Any], dict[str, Any]]:
    """Carrega somente o agente; não restaura replay nem RNG global."""

    payload = read_checkpoint(path, device)
    config = DDPGConfig.from_mapping(payload["ddpg_config"])
    training_state = dict(payload["training_state"])
    agent = make_agent(config, algorithm_from_payload(payload), seed=int(training_state["seed"]),
                       device=device, load_demonstrations=False)
    agent.load_state_dict(payload["agent"])
    return agent, training_state, payload
