"""Behavior Cloning do Actor a partir de demonstrações UVF (Etapa 19B).

Aprendizado SUPERVISIONADO (imitação). Não envolve recompensa, Critic nem
aprendizado por reforço. A rede é a mesma classe ``Actor`` do DDPG
(``pi * tanh``), para permitir inicialização futura do DDPG.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from ..ddpg.networks import Actor
from ..observation_contracts import ObservationContract, get_contract

SUPERVISED_CHECKPOINT_KIND = "stage19b_supervised_actor"
SUPERVISED_CHECKPOINT_SCHEMA = 1


@dataclass(frozen=True)
class BCConfig:
    """Configuração pré-registrada (configs/stage19b_protocol_v1.json)."""

    hidden_sizes: tuple[int, int] = (256, 256)
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 300
    early_stopping_patience: int = 30
    seed: int = 1902
    loss: str = "mean(1 - cos(theta_pred - theta_expert))"
    selection_rule: str = "menor perda de validação; empate -> época mais cedo"

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.max_epochs <= 0 or self.early_stopping_patience <= 0:
            raise ValueError("batch_size, max_epochs e patience devem ser positivos")
        if not (0.0 < self.learning_rate < 1.0):
            raise ValueError("learning_rate inválida")


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def circular_error(predicted, target) -> np.ndarray:
    """|erro| angular em [0, pi]; trata ±pi como o mesmo heading."""

    return np.abs(wrap_angle(np.asarray(predicted, dtype=np.float64) - np.asarray(target, dtype=np.float64)))


def circular_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``mean(1 - cos(pred - target))``: contínua e periódica em 2pi.

    Compatível com o Actor ``pi*tanh``: a saída está em (-pi, pi) e o cosseno
    torna ``+pi`` e ``-pi`` equivalentes, sem descontinuidade na perda.
    """

    return (1.0 - torch.cos(predicted - target)).mean()


@dataclass
class SupervisedDataset:
    observations16: np.ndarray
    labels: np.ndarray
    scenario_ids: np.ndarray
    categories: np.ndarray
    splits: np.ndarray
    sources: list[str] = field(default_factory=list)

    def subset(self, split: str) -> "SupervisedDataset":
        mask = self.splits == split
        return SupervisedDataset(
            self.observations16[mask], self.labels[mask], self.scenario_ids[mask],
            self.categories[mask], self.splits[mask], list(self.sources),
        )

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_demonstrations(
    paths: Sequence[Path], *, successful_expert_only: bool = True
) -> SupervisedDataset:
    """Lê CSVs de demonstração. Rótulo = ``label_heading`` (heading do UVF).

    Transições de especialista só entram se o episódio terminou em contato
    real (regra pré-registrada). Transições DAgger (estados do aprendiz
    rotulados pelo UVF) entram todas, pois o rótulo não depende do desfecho.
    """

    observations, labels, scenarios, categories, splits = [], [], [], [], []
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["split"] not in ("train", "validation"):
                    raise ValueError(f"split inválido em {path}: {row['split']}")
                if (
                    successful_expert_only
                    and row["role"] == "expert"
                    and row["episode_outcome"] != "target_contact"
                ):
                    continue
                obs = np.array([float(row[f"obs16_{i}"]) for i in range(16)], dtype=np.float32)
                label = float(row["label_heading"])
                if not np.all(np.isfinite(obs)) or not math.isfinite(label) or abs(label) > math.pi + 1e-6:
                    raise ValueError(f"demonstração inválida em {path}")
                observations.append(obs)
                labels.append(label)
                scenarios.append(row["scenario_id"])
                categories.append(row["category"])
                splits.append(row["split"])
    if not labels:
        raise ValueError("nenhuma demonstração utilizável")
    dataset = SupervisedDataset(
        np.stack(observations), np.asarray(labels, dtype=np.float32), np.asarray(scenarios),
        np.asarray(categories), np.asarray(splits), [str(p) for p in paths],
    )
    leaked = set(dataset.scenario_ids[dataset.splits == "train"]) & set(
        dataset.scenario_ids[dataset.splits == "validation"]
    )
    if leaked:
        raise ValueError(f"vazamento: cenários em treino e validação: {sorted(leaked)[:5]}")
    return dataset


def build_actor(contract: ObservationContract, config: BCConfig) -> Actor:
    return Actor(contract.dimension, 1, tuple(config.hidden_sizes), math.pi)


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


def angular_metrics(predicted: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    errors = circular_error(predicted, labels)
    return {
        "count": int(errors.size),
        "loss_1_minus_cos": float(np.mean(1.0 - np.cos(errors))) if errors.size else math.nan,
        "mean_error_rad": float(np.mean(errors)) if errors.size else math.nan,
        "median_error_rad": float(np.median(errors)) if errors.size else math.nan,
        "p90_error_rad": float(np.percentile(errors, 90)) if errors.size else math.nan,
        "p99_error_rad": float(np.percentile(errors, 99)) if errors.size else math.nan,
        "fraction_error_gt_30deg": float(np.mean(errors > math.radians(30))) if errors.size else math.nan,
        "fraction_error_gt_90deg": float(np.mean(errors > math.pi / 2)) if errors.size else math.nan,
    }


def predict(actor: Actor, contract: ObservationContract, observations16: np.ndarray) -> np.ndarray:
    actor.eval()
    with torch.no_grad():
        inputs = torch.as_tensor(contract.project(observations16))
        return actor(inputs).numpy()[:, 0]


@dataclass
class TrainingResult:
    actor: Actor
    history: list[dict[str, float]]
    best_epoch: int
    stopped_epoch: int
    update_steps: int
    best_update_steps: int
    wall_time_s: float
    train_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    validation_by_category: dict[str, dict[str, float]]


def train_behavior_cloning(
    dataset: SupervisedDataset, contract: ObservationContract, config: BCConfig
) -> TrainingResult:
    """Treino supervisionado determinístico com early stopping na validação."""

    previous = torch.are_deterministic_algorithms_enabled()
    try:
        return _train(dataset, contract, config)
    finally:
        torch.use_deterministic_algorithms(previous)


def _train(dataset: SupervisedDataset, contract: ObservationContract, config: BCConfig) -> TrainingResult:
    _seed_everything(config.seed)
    train = dataset.subset("train")
    validation = dataset.subset("validation")
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("treino e validação precisam conter exemplos")
    actor = build_actor(contract, config)
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    x_train = torch.as_tensor(contract.project(train.observations16))
    y_train = torch.as_tensor(train.labels)
    x_val = torch.as_tensor(contract.project(validation.observations16))
    y_val = torch.as_tensor(validation.labels)
    rng = np.random.default_rng(config.seed)
    best_loss = math.inf
    best_state = None
    best_epoch = 0
    best_updates = 0
    patience = 0
    updates = 0
    history: list[dict[str, float]] = []
    started = time.monotonic()
    epoch = 0
    for epoch in range(1, config.max_epochs + 1):
        actor.train()
        order = rng.permutation(len(train))
        running = 0.0
        for start in range(0, len(order), config.batch_size):
            index = torch.as_tensor(order[start : start + config.batch_size])
            loss = circular_loss(actor(x_train[index])[:, 0], y_train[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            running += loss.item() * len(index)
        actor.eval()
        with torch.no_grad():
            val_loss = float(circular_loss(actor(x_val)[:, 0], y_val))
            train_loss = float(circular_loss(actor(x_train)[:, 0], y_train))
        history.append(
            {"epoch": epoch, "updates": updates, "train_loss": train_loss,
             "train_loss_running": running / len(train), "validation_loss": val_loss}
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            best_epoch = epoch
            best_updates = updates
            patience = 0
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break
    assert best_state is not None
    actor.load_state_dict(best_state)
    wall = time.monotonic() - started
    train_pred = predict(actor, contract, train.observations16)
    val_pred = predict(actor, contract, validation.observations16)
    by_category = {}
    for category in sorted(set(validation.categories.tolist())):
        mask = validation.categories == category
        by_category[category] = angular_metrics(val_pred[mask], validation.labels[mask])
    return TrainingResult(
        actor=actor, history=history, best_epoch=best_epoch, stopped_epoch=epoch,
        update_steps=updates, best_update_steps=best_updates, wall_time_s=wall,
        train_metrics=angular_metrics(train_pred, train.labels),
        validation_metrics=angular_metrics(val_pred, validation.labels),
        validation_by_category=by_category,
    )


# ---------------------------------------------------------------- checkpoints

def save_supervised_actor(
    path: Path,
    result: TrainingResult,
    *,
    contract: ObservationContract,
    config: BCConfig,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"checkpoint já existe (não sobrescrevo): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": SUPERVISED_CHECKPOINT_KIND,
        "schema_version": SUPERVISED_CHECKPOINT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_method": "behavior_cloning_supervised_imitation",
        "is_reinforcement_learning": False,
        "critic_included": False,
        "actor_state_dict": result.actor.state_dict(),
        "architecture": {
            "class": "vsss_ai.ddpg.networks.Actor",
            "state_dim": contract.dimension,
            "action_dim": 1,
            "hidden_sizes": list(config.hidden_sizes),
            "activation": "ReLU",
            "output": "pi * tanh",
            "action_limit": math.pi,
            "action_semantics": "absolute_heading_radians",
        },
        "observation_contract": contract.metadata(),
        "bc_config": asdict(config),
        "best_epoch": result.best_epoch,
        "stopped_epoch": result.stopped_epoch,
        "update_steps_total": result.update_steps,
        "update_steps_at_best": result.best_update_steps,
        "history": result.history,
        "train_metrics": result.train_metrics,
        "validation_metrics": result.validation_metrics,
        "validation_by_category": result.validation_by_category,
        "metadata": dict(metadata),
    }
    torch.save(payload, path)
    manifest = {
        "kind": SUPERVISED_CHECKPOINT_KIND,
        "path": path.name,
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "observation_contract": contract.name,
        "observation_contract_sha256": contract.sha256,
    }
    path.with_name(path.name + ".sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


class SupervisedCheckpointError(ValueError):
    pass


def load_supervised_actor(path: Path, *, expected_contract: str | None = None) -> tuple[Actor, ObservationContract, dict]:
    """Carrega e valida; recusa contrato/dimensão incompatíveis e hash divergente."""

    path = Path(path)
    manifest_path = path.with_name(path.name + ".sha256.json")
    if not manifest_path.exists():
        raise SupervisedCheckpointError("manifesto de integridade ausente")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["sha256"] != file_sha256(path):
        raise SupervisedCheckpointError("SHA-256 do checkpoint supervisionado difere do manifesto")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("kind") != SUPERVISED_CHECKPOINT_KIND:
        raise SupervisedCheckpointError("arquivo não é um checkpoint supervisionado da Etapa 19B")
    stored = payload["observation_contract"]
    contract = get_contract(stored["name"])
    if stored["definition_sha256"] != contract.sha256:
        raise SupervisedCheckpointError("definição do contrato de observação mudou desde o treino")
    if expected_contract is not None and stored["name"] != expected_contract:
        raise SupervisedCheckpointError(
            f"contrato incompatível: checkpoint={stored['name']}, esperado={expected_contract}"
        )
    architecture = payload["architecture"]
    if architecture["state_dim"] != contract.dimension:
        raise SupervisedCheckpointError("dimensão da rede diverge do contrato")
    actor = Actor(contract.dimension, 1, tuple(architecture["hidden_sizes"]), architecture["action_limit"])
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()
    return actor, contract, payload


def actor_state_for_ddpg_initialization(
    path: Path, *, state_dim: int, hidden_sizes: Sequence[int], action_limit: float = math.pi
) -> dict[str, torch.Tensor]:
    """Pesos do Actor para inicializar um DDPG futuro; recusa incompatibilidades.

    Não há conversão entre 16 e 14 dimensões. O Critic não é fornecido.
    """

    actor, contract, payload = load_supervised_actor(path)
    architecture = payload["architecture"]
    if contract.dimension != state_dim:
        raise SupervisedCheckpointError(
            f"DDPG com state_dim={state_dim} não pode usar Actor {contract.name} ({contract.dimension}D)"
        )
    if tuple(architecture["hidden_sizes"]) != tuple(hidden_sizes):
        raise SupervisedCheckpointError("hidden_sizes do DDPG diverge do Actor supervisionado")
    if not math.isclose(architecture["action_limit"], action_limit):
        raise SupervisedCheckpointError("action_limit diverge")
    return {key: value.clone() for key, value in actor.state_dict().items()}


class ActorPolicy:
    """Política determinística: somente a rede escolhe o heading."""

    def __init__(self, actor: Actor, contract: ObservationContract, name: str) -> None:
        self.actor = actor
        self.contract = contract
        self.name = name
        self.actor.eval()

    def predict(self, observation16: np.ndarray) -> np.ndarray:
        projected = self.contract.project(np.asarray(observation16, dtype=np.float32)[None, :])
        with torch.no_grad():
            output = self.actor(torch.as_tensor(projected)).numpy()[0]
        return output.astype(np.float32)
