"""Etapa 22: TD3 e TD3 com regularização por demonstrações (adaptação online).

Estudos complementares de estabilidade. **Não** são o DDPG original do artigo:

* ``td3`` (Fujimoto et al., 2018): dois Critics, alvo pelo mínimo, atualização
  atrasada do Actor e suavização da política-alvo.
* ``td3_bc_online``: ``td3`` + termo supervisionado periódico no objetivo do
  Actor, inspirado no TD3+BC (Fujimoto & Gu, 2021). O TD3+BC publicado é
  offline; aqui o termo de Q usa o replay online e o termo de BC usa um
  minibatch separado das demonstrações do UVF especialista (ver
  ``docs/STAGE22_PREREGISTRATION.md``).

``DDPGAgent`` não é modificado; o perfil sem bloco ``algorithm`` (ou com
``name == "ddpg"``) continua usando exatamente o código histórico.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .agent import DDPGAgent, UpdateMetrics, soft_update
from .config import DDPGConfig
from .networks import Critic
from .replay_buffer import ReplayBuffer, TransitionBatch

ALGORITHM_NAMES = ("ddpg", "td3", "td3_bc_online")
TWIN_CRITIC_INIT_KIND = "stage22_twin_critic_initialization"


class AlgorithmConfigError(ValueError):
    pass


@dataclass(frozen=True)
class AlgorithmConfig:
    """Bloco ``algorithm`` dos perfis da Etapa 22 (ausente = DDPG histórico)."""

    name: str = "ddpg"
    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    bc_alpha: float = 2.5
    demo_batch_size: int = 128
    demo_seed: int = 2203
    demonstration_sources: tuple[str, ...] = ()
    demonstration_sha256: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in ALGORITHM_NAMES:
            raise AlgorithmConfigError(f"algorithm.name deve ser um de {ALGORITHM_NAMES}")
        if self.policy_delay <= 0 or self.demo_batch_size <= 0 or self.demo_seed < 0:
            raise AlgorithmConfigError("policy_delay, demo_batch_size e demo_seed inválidos")
        numeric = (self.target_policy_noise, self.target_noise_clip, self.bc_alpha)
        if not all(math.isfinite(v) and v >= 0.0 for v in numeric):
            raise AlgorithmConfigError("ruído-alvo, corte e alpha devem ser finitos e não negativos")
        if len(self.demonstration_sources) != len(self.demonstration_sha256):
            raise AlgorithmConfigError("cada fonte de demonstração exige seu SHA-256")
        if self.name == "td3_bc_online" and not self.demonstration_sources:
            raise AlgorithmConfigError("td3_bc_online exige demonstration_sources")
        if self.name != "td3_bc_online" and self.demonstration_sources:
            raise AlgorithmConfigError("demonstrações só se aplicam a td3_bc_online")

    @property
    def twin_critics(self) -> bool:
        return self.name in ("td3", "td3_bc_online")

    @property
    def uses_demonstrations(self) -> bool:
        return self.name == "td3_bc_online"

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "AlgorithmConfig":
        data = dict(values)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise AlgorithmConfigError(f"campos desconhecidos em algorithm: {', '.join(sorted(unknown))}")
        for key in ("demonstration_sources", "demonstration_sha256"):
            if key in data:
                data[key] = tuple(str(item) for item in data[key])
        try:
            return cls(**data)
        except TypeError as error:
            raise AlgorithmConfigError(f"algorithm inválido: {error}") from error

    def signature(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def critic_signature(self) -> str:
        """Somente o que afeta a atualização dos Critics (aquecimento)."""

        values = {"twin_critics": self.twin_critics, "policy_delay": self.policy_delay,
                  "target_policy_noise": self.target_policy_noise,
                  "target_noise_clip": self.target_noise_clip}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()


def periodic_action_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``2(1 - cos(pred - target))``: distância de corda ao quadrado.

    Periódica em 2π (±π são o mesmo heading) e ≈ Δ² para Δ pequeno, a mesma
    escala da MSE do TD3+BC. Nunca usa diferença angular linear.
    """

    return (2.0 * (1.0 - torch.cos(predicted - target))).mean()


@dataclass
class Demonstrations:
    states: np.ndarray
    actions: np.ndarray
    sources: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.states = np.ascontiguousarray(self.states, dtype=np.float32)
        self.actions = np.ascontiguousarray(self.actions, dtype=np.float32).reshape(-1, 1)
        if self.states.ndim != 2 or self.states.shape[1] != 16 or self.states.shape[0] != self.actions.shape[0]:
            raise ValueError("demonstrações devem ter estados (N, 16) e ações (N, 1)")
        if self.states.shape[0] == 0 or not (np.all(np.isfinite(self.states)) and np.all(np.isfinite(self.actions))):
            raise ValueError("demonstrações vazias ou não finitas")
        if np.any(np.abs(self.actions) > math.pi + 1e-6):
            raise ValueError("ações de demonstração fora de [-π, π]")

    def __len__(self) -> int:
        return int(self.states.shape[0])


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_demonstrations_for_algorithm(algorithm: AlgorithmConfig, root: Path) -> Demonstrations:
    """Mesmas transições de *treino* que produziram o BC16 (Etapa 19B)."""

    from ..imitation.behavior_cloning import load_demonstrations

    paths = [root / source for source in algorithm.demonstration_sources]
    for path, expected in zip(paths, algorithm.demonstration_sha256, strict=True):
        if _file_sha256(path) != expected:
            raise AlgorithmConfigError(f"SHA-256 de {path} difere do perfil")
    dataset = load_demonstrations(paths).subset("train")
    return Demonstrations(dataset.observations16, dataset.labels, [str(p) for p in algorithm.demonstration_sources])


class TD3Agent(DDPGAgent):
    """TD3 sobre a infraestrutura do ``DDPGAgent`` (mesmas redes e replay)."""

    def __init__(
        self,
        config: DDPGConfig | None = None,
        algorithm: AlgorithmConfig | None = None,
        *,
        seed: int = 0,
        device: str | torch.device = "cpu",
        demonstrations: Demonstrations | None = None,
    ) -> None:
        super().__init__(config, seed=seed, device=device)
        self.algorithm = algorithm or AlgorithmConfig(name="td3")
        if not self.algorithm.twin_critics:
            raise AlgorithmConfigError("TD3Agent exige algorithm.name td3 ou td3_bc_online")
        self.critic_2 = Critic(self.config.state_dim, self.config.action_dim, self.config.hidden_sizes).to(self.device)
        self.critic_2_target = copy.deepcopy(self.critic_2).to(self.device)
        self.critic_2_target.requires_grad_(False)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=self.config.critic_learning_rate)
        self.demonstrations = demonstrations
        self.demo_rng = np.random.default_rng(self.algorithm.demo_seed)
        self.last_actor_loss = 0.0
        self.last_bc_loss: float | None = None
        self.last_q_scale: float | None = None
        self.actor_updates = 0

    # ------------------------------------------------------------------ alvo
    def smoothed_target_actions(self, next_states: torch.Tensor) -> torch.Tensor:
        actions = self.actor_target(next_states)
        noise = (torch.randn_like(actions) * self.algorithm.target_policy_noise).clamp(
            -self.algorithm.target_noise_clip, self.algorithm.target_noise_clip
        )
        return (actions + noise).clamp(-self.config.action_limit, self.config.action_limit)

    def bellman_target(self, batch: TransitionBatch) -> torch.Tensor:
        tensors = self._tensor_batch(batch)
        with torch.no_grad():
            next_actions = self.smoothed_target_actions(tensors["next_states"])
            next_q = torch.min(
                self.critic_target(tensors["next_states"], next_actions),
                self.critic_2_target(tensors["next_states"], next_actions),
            )
            # Truncamento por tempo mantém bootstrap; só terminated o elimina.
            return tensors["rewards"] + self.config.gamma * (1.0 - tensors["terminated"]) * next_q

    # ------------------------------------------------------------- atualização
    def critic_step(self, batch: TransitionBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tensors = self._tensor_batch(batch)
        target_q = self.bellman_target(batch)
        q1 = self.critic(tensors["states"], tensors["actions"])
        q2 = self.critic_2(tensors["states"], tensors["actions"])
        loss_1 = nn.functional.mse_loss(q1, target_q)
        loss_2 = nn.functional.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.critic_2_optimizer.zero_grad(set_to_none=True)
        (loss_1 + loss_2).backward()  # parâmetros disjuntos: gradientes independentes
        self.critic_optimizer.step()
        self.critic_2_optimizer.step()
        return q1.detach(), target_q.detach(), loss_1.detach(), loss_2.detach()

    def soft_update_critic_targets(self) -> None:
        soft_update(self.critic, self.critic_target, self.config.tau)
        soft_update(self.critic_2, self.critic_2_target, self.config.tau)

    def actor_objective(self, states: torch.Tensor) -> tuple[torch.Tensor, float | None, float | None]:
        q = self.critic(states, self.actor(states))
        if not self.algorithm.uses_demonstrations:
            return -q.mean(), None, None
        if self.demonstrations is None:
            raise RuntimeError("td3_bc_online sem demonstrações carregadas")
        q_scale = q.abs().mean().detach().clamp_min(1e-6)
        lam = self.algorithm.bc_alpha / q_scale
        size = min(self.algorithm.demo_batch_size, len(self.demonstrations))
        index = self.demo_rng.choice(len(self.demonstrations), size=size, replace=False)
        demo_states = torch.as_tensor(self.demonstrations.states[index], device=self.device)
        demo_actions = torch.as_tensor(self.demonstrations.actions[index], device=self.device)
        bc_loss = periodic_action_loss(self.actor(demo_states), demo_actions)
        return -lam * q.mean() + bc_loss, float(bc_loss.detach().cpu()), float(q_scale.cpu())

    def update(self, replay: ReplayBuffer) -> UpdateMetrics:
        if len(replay) < self.config.batch_size:
            raise ValueError("replay ainda não contém um batch completo")
        batch = replay.sample(self.config.batch_size)
        q1, target_q, loss_1, loss_2 = self.critic_step(batch)
        self.update_steps += 1
        if self.update_steps % self.algorithm.policy_delay == 0:
            states = torch.as_tensor(batch.states, dtype=torch.float32, device=self.device)
            actor_loss, bc_loss, q_scale = self.actor_objective(states)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            soft_update(self.actor, self.actor_target, self.config.tau)
            self.soft_update_critic_targets()
            self.last_actor_loss = float(actor_loss.detach().cpu())
            self.last_bc_loss, self.last_q_scale = bc_loss, q_scale
            self.actor_updates += 1
        return UpdateMetrics(
            # Em passos sem atualização do Actor repete-se a última perda calculada.
            actor_loss=self.last_actor_loss,
            critic_loss=float(((loss_1 + loss_2) / 2.0).cpu()),
            mean_q=float(q1.mean().cpu()),
            mean_target_q=float(target_q.mean().cpu()),
        )

    def critic_only_update(self, replay: ReplayBuffer) -> dict[str, float]:
        """Metade-Critic do TD3 (aquecimento com Actor congelado)."""

        if any(parameter.requires_grad for parameter in self.actor.parameters()):
            raise RuntimeError("Actor precisa estar congelado no aquecimento")
        q1, target_q, loss_1, loss_2 = self.critic_step(replay.sample(self.config.batch_size))
        self.update_steps += 1
        if self.update_steps % self.algorithm.policy_delay == 0:
            self.soft_update_critic_targets()
        return {"critic_loss": float(loss_1.cpu()), "critic_2_loss": float(loss_2.cpu()),
                "mean_q": float(q1.mean().cpu()), "mean_target_q": float(target_q.mean().cpu()),
                "mean_abs_td": float((q1 - target_q).abs().mean().cpu())}

    # -------------------------------------------------------------- estado
    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state.update({
            "algorithm": asdict(self.algorithm),
            "critic_2": self.critic_2.state_dict(),
            "critic_2_target": self.critic_2_target.state_dict(),
            "critic_2_optimizer": self.critic_2_optimizer.state_dict(),
            "demo_rng_state": self.demo_rng.bit_generator.state,
            "last_actor_loss": self.last_actor_loss,
            "actor_updates": self.actor_updates,
            "demonstrations": None if self.demonstrations is None else {
                "states": self.demonstrations.states, "actions": self.demonstrations.actions,
                "sources": list(self.demonstrations.sources)},
        })
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        stored = AlgorithmConfig.from_mapping(state["algorithm"])
        if stored != self.algorithm:
            raise AlgorithmConfigError("configuração do algoritmo no checkpoint difere da do agente")
        super().load_state_dict(state)
        self.critic_2.load_state_dict(state["critic_2"])
        self.critic_2_target.load_state_dict(state["critic_2_target"])
        self.critic_2_optimizer.load_state_dict(state["critic_2_optimizer"])
        self._optimizer_to_device(self.critic_2_optimizer)
        self.demo_rng.bit_generator.state = state["demo_rng_state"]
        self.last_actor_loss = float(state["last_actor_loss"])
        self.actor_updates = int(state["actor_updates"])
        demos = state.get("demonstrations")
        self.demonstrations = None if demos is None else Demonstrations(
            np.asarray(demos["states"]), np.asarray(demos["actions"]), list(demos["sources"]))


def make_agent(
    config: DDPGConfig,
    algorithm: AlgorithmConfig | None,
    *,
    seed: int,
    device: str | torch.device = "cpu",
    root: Path | None = None,
    load_demonstrations: bool = True,
) -> DDPGAgent:
    """Agente histórico para ``ddpg``/ausente; ``TD3Agent`` caso contrário."""

    if algorithm is None or not algorithm.twin_critics:
        return DDPGAgent(config, seed=seed, device=device)
    demonstrations = None
    if algorithm.uses_demonstrations and load_demonstrations:
        if root is None:
            raise ValueError("root é necessário para carregar demonstrações")
        demonstrations = load_demonstrations_for_algorithm(algorithm, root)
    return TD3Agent(config, algorithm, seed=seed, device=device, demonstrations=demonstrations)


def algorithm_from_payload(payload: Mapping[str, Any]) -> AlgorithmConfig | None:
    values = payload.get("algorithm_config")
    return None if values is None else AlgorithmConfig.from_mapping(values)


def build_twin_agent_with_frozen_actor(
    config: DDPGConfig, algorithm: AlgorithmConfig, actor_state: Mapping[str, torch.Tensor], *, seed: int
) -> TD3Agent:
    """Análogo de ``critic_warmup.build_agent_with_frozen_actor`` para dois Critics."""

    torch.manual_seed(seed)
    agent = TD3Agent(config, algorithm, seed=seed)
    agent.actor.load_state_dict(actor_state)
    agent.actor_target.load_state_dict(actor_state)
    agent.critic_target.load_state_dict(agent.critic.state_dict())
    agent.critic_2_target.load_state_dict(agent.critic_2.state_dict())
    agent.actor.requires_grad_(False)
    agent.actor_target.requires_grad_(False)
    agent.actor.eval()
    agent.actor_target.eval()
    return agent


def apply_twin_critic_initialization(
    agent: TD3Agent, path: Path, *, reward_identity_value: str, actor_fingerprint: str, ddpg_signature: str
) -> dict[str, Any]:
    """Carrega os dois Critics aquecidos por ``tools/stage22_prepare_initialization.py``."""

    manifest = Path(str(path) + ".sha256.json")
    if not manifest.exists():
        raise AlgorithmConfigError(f"manifesto ausente: {manifest}")
    sha = _file_sha256(path)
    if json.loads(manifest.read_text(encoding="utf-8"))["sha256"] != sha:
        raise AlgorithmConfigError(f"SHA-256 de {Path(path).name} difere do manifesto")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("kind") != TWIN_CRITIC_INIT_KIND:
        raise AlgorithmConfigError("arquivo não é uma inicialização de dois Critics da Etapa 22")
    checks = {
        "actor_fingerprint": actor_fingerprint,
        "reward_identity": reward_identity_value,
        "ddpg_config_signature": ddpg_signature,
        "critic_algorithm_signature": agent.algorithm.critic_signature(),
    }
    for key, expected in checks.items():
        if payload[key] != expected:
            raise AlgorithmConfigError(f"inicialização incompatível: {key} difere")
    agent.critic.load_state_dict(payload["critic_state_dict"])
    agent.critic_target.load_state_dict(payload["critic_target_state_dict"])
    agent.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
    agent.critic_2.load_state_dict(payload["critic_2_state_dict"])
    agent.critic_2_target.load_state_dict(payload["critic_2_target_state_dict"])
    agent.critic_2_optimizer.load_state_dict(payload["critic_2_optimizer_state_dict"])
    return {"path": str(path), "sha256": sha, "critic_updates": payload["critic_updates"],
            "reward_identity": payload["reward_identity"], "warmup_seed": payload["seed"],
            "kind": TWIN_CRITIC_INIT_KIND, "calibration_note": payload.get("calibration_note")}


def wrap_angle_tensor(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))
