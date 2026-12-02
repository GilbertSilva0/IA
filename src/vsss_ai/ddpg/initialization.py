"""Inicialização verificada e guarda de segurança para pilotos DDPG (Etapa 20A.3).

Tudo aqui é opt-in: sem ``--init-*`` e sem ``--guard-config``, ``ddpg/train.py``
mantém o comportamento histórico.

* Actor: checkpoint supervisionado (Etapa 19B), SHA-256 e contrato verificados.
* Critic: arquivo gerado por ``tools/stage20b_prepare_initialization.py``;
  precisa declarar o mesmo Actor (impressão digital), a mesma recompensa da
  variante e a mesma configuração DDPG.
* Replay: ``.npz`` gerado pela mesma ferramenta, com recompensa da variante.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ..config import EnvironmentConfig
from .agent import DDPGAgent
from .config import DDPGConfig
from .critic_warmup import module_fingerprint
from .replay_buffer import ReplayBuffer

CRITIC_INIT_KIND = "stage20b_critic_initialization"
REPLAY_INIT_KIND = "stage20b_replay_initialization"


class InitializationError(ValueError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reward_identity(config: EnvironmentConfig) -> str:
    """Identifica a recompensa efetiva da variante (base ou base + shaping)."""

    if config.use_uvf_reward:
        return f"base_plus_uvf_shaping:{config.reward.uvf_reward_profile}:beta={config.reward.uvf_beta}"
    return "base_original"


def ddpg_config_signature(config: DDPGConfig) -> str:
    values = asdict(config)
    for transient in ("final_training_episodes",):
        values.pop(transient, None)
    canonical = json.dumps(values, sort_keys=True, default=list)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _verify_manifest(path: Path) -> str:
    manifest = Path(str(path) + ".sha256.json")
    if not manifest.exists():
        raise InitializationError(f"manifesto ausente: {manifest}")
    expected = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
    actual = file_sha256(path)
    if actual != expected:
        raise InitializationError(f"SHA-256 de {path.name} difere do manifesto")
    return actual


def apply_actor_initialization(agent: DDPGAgent, path: Path) -> dict[str, Any]:
    from ..imitation.behavior_cloning import actor_state_for_ddpg_initialization

    sha = _verify_manifest(path)
    state = actor_state_for_ddpg_initialization(
        path, state_dim=agent.config.state_dim, hidden_sizes=agent.config.hidden_sizes,
        action_limit=agent.config.action_limit,
    )
    agent.actor.load_state_dict(state)
    agent.actor_target.load_state_dict(state)
    return {"path": str(path), "sha256": sha, "actor_fingerprint": module_fingerprint(agent.actor)}


def apply_critic_initialization(
    agent: DDPGAgent, path: Path, *, env_config: EnvironmentConfig, actor_fingerprint: str
) -> dict[str, Any]:
    sha = _verify_manifest(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("kind") != CRITIC_INIT_KIND:
        raise InitializationError("arquivo não é uma inicialização de Critic da Etapa 20B")
    if payload["actor_fingerprint"] != actor_fingerprint:
        raise InitializationError("Critic foi aquecido para outro Actor")
    if payload["reward_identity"] != reward_identity(env_config):
        raise InitializationError(
            f"Critic aquecido com recompensa {payload['reward_identity']!r}, variante usa {reward_identity(env_config)!r}"
        )
    if payload["ddpg_config_signature"] != ddpg_config_signature(agent.config):
        raise InitializationError("configuração DDPG do Critic aquecido diverge do perfil")
    agent.critic.load_state_dict(payload["critic_state_dict"])
    agent.critic_target.load_state_dict(payload["critic_target_state_dict"])
    agent.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
    return {"path": str(path), "sha256": sha, "critic_updates": payload["critic_updates"],
            "reward_identity": payload["reward_identity"], "warmup_seed": payload["seed"],
            "calibration_note": payload.get("calibration_note")}


def apply_replay_initialization(
    replay: ReplayBuffer, path: Path, *, env_config: EnvironmentConfig
) -> dict[str, Any]:
    sha = _verify_manifest(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        if meta.get("kind") != REPLAY_INIT_KIND:
            raise InitializationError("arquivo não é uma inicialização de replay da Etapa 20B")
        if meta["reward_identity"] != reward_identity(env_config):
            raise InitializationError("replay pré-preenchido usa recompensa de outra variante")
        if len(replay) != 0:
            raise InitializationError("replay deve estar vazio antes do pré-preenchimento")
        for i in range(data["rewards"].shape[0]):
            replay.add(data["states"][i], data["actions"][i], float(data["rewards"][i]),
                       data["next_states"][i], bool(data["terminated"][i]), bool(data["truncated"][i]))
    return {"path": str(path), "sha256": sha, "transitions": len(replay),
            "reward_identity": meta["reward_identity"], "sources": meta.get("sources")}


@dataclass(frozen=True)
class GuardConfig:
    """Limites de interrupção segura definidos antes da execução."""

    max_episode_mean_q: float
    consecutive_q_violations: int
    max_contact_rate_drop: float
    consecutive_evaluation_violations: int

    @classmethod
    def from_path(cls, path: Path) -> "GuardConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        config = cls(**{k: values[k] for k in cls.__dataclass_fields__})
        if config.consecutive_q_violations <= 0 or config.consecutive_evaluation_violations <= 0:
            raise InitializationError("contagens da guarda devem ser positivas")
        return config


class TrainingGuard:
    def __init__(self, config: GuardConfig, *, baseline_contact_rate: float | None, state: Mapping[str, Any] | None = None):
        self.config = config
        self.baseline_contact_rate = baseline_contact_rate
        state = dict(state or {})
        self.q_streak = int(state.get("q_streak", 0))
        self.evaluation_streak = int(state.get("evaluation_streak", 0))
        self.events: list[dict[str, Any]] = list(state.get("events", []))

    def state(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "baseline_contact_rate": self.baseline_contact_rate,
                "q_streak": self.q_streak, "evaluation_streak": self.evaluation_streak, "events": self.events}

    def after_episode(self, episode: int, mean_q: float | None) -> str | None:
        if mean_q is None:
            return None
        if not math.isfinite(mean_q) or mean_q > self.config.max_episode_mean_q:
            self.q_streak += 1
        else:
            self.q_streak = 0
        if self.q_streak >= self.config.consecutive_q_violations:
            reason = (f"Q médio de episódio acima de {self.config.max_episode_mean_q} por "
                      f"{self.q_streak} episódios consecutivos (episódio {episode + 1})")
            self.events.append({"episode": episode + 1, "reason": reason})
            return reason
        return None

    def after_evaluation(self, episode: int, contact_rate: float) -> str | None:
        if self.baseline_contact_rate is None:
            return None
        if contact_rate < self.baseline_contact_rate - self.config.max_contact_rate_drop:
            self.evaluation_streak += 1
        else:
            self.evaluation_streak = 0
        if self.evaluation_streak >= self.config.consecutive_evaluation_violations:
            reason = (f"contato determinístico {contact_rate:.3f} abaixo do inicial "
                      f"{self.baseline_contact_rate:.3f} - {self.config.max_contact_rate_drop} em "
                      f"{self.evaluation_streak} avaliações consecutivas (episódio {episode + 1})")
            self.events.append({"episode": episode + 1, "reason": reason})
            return reason
        return None
