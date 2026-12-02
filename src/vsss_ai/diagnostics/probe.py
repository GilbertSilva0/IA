"""Probe sets fixos e versionados para acompanhar o Critic."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from vsss_ai.ddpg.agent import DDPGAgent


class ProbeSetError(ValueError):
    pass


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


@dataclass(frozen=True)
class ProbeSet:
    probe_set_id: str
    protocol_id: str
    variant: str
    reward_profile: str
    source_scenario_set_id: str
    source_scenario_sha256: str
    selection_rule: str
    observations: np.ndarray
    actions: np.ndarray
    support_labels: tuple[str, ...]
    content_sha256: str


def create_probe_set(
    path: str | Path,
    *,
    protocol_id: str,
    variant: str,
    reward_profile: str,
    source_scenario_set_id: str,
    source_scenario_sha256: str,
    selection_rule: str,
    observations: Sequence[Sequence[float]],
    actions: Sequence[Sequence[float]],
    support_labels: Sequence[str],
    reserved_final_scenarios_used: bool = False,
) -> ProbeSet:
    destination = Path(path).resolve()
    if destination.exists():
        raise ProbeSetError(f"probe set é imutável e já existe: {destination}")
    forbidden = ("independent_final", "final60", "final_60")
    if reserved_final_scenarios_used or any(
        token in source_scenario_set_id.lower() for token in forbidden
    ):
        raise ProbeSetError("cenários finais reservados não podem originar probe set")
    if re.fullmatch(r"[0-9a-fA-F]{64}", source_scenario_sha256) is None:
        raise ProbeSetError("source_scenario_sha256 deve conter 64 dígitos hexadecimais")
    states = np.asarray(observations, dtype=np.float32)
    action_values = np.asarray(actions, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 16 or states.shape[0] == 0:
        raise ProbeSetError("observações devem ter shape (N,16), N>0")
    if action_values.shape != (states.shape[0], 1):
        raise ProbeSetError("ações devem ter shape (N,1)")
    if len(support_labels) != states.shape[0]:
        raise ProbeSetError("support_labels deve identificar todas as amostras")
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(action_values)):
        raise ProbeSetError("probe set deve conter apenas valores finitos")
    if np.any(np.abs(action_values) > math.pi):
        raise ProbeSetError("ações do probe set estão fora de [-pi,pi]")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "variant": variant,
        "reward_profile": reward_profile,
        "source_scenario_set_id": source_scenario_set_id,
        "source_scenario_sha256": source_scenario_sha256,
        "selection_rule": selection_rule,
        "reserved_final_scenarios_used": False,
        "sample_count": int(states.shape[0]),
        "state_dimension": 16,
        "action_dimension": 1,
        "support_labels": list(support_labels),
        "observations": states.tolist(),
        "actions": action_values.tolist(),
    }
    digest = hashlib.sha256(_canonical(payload)).hexdigest()
    document = {
        "probe_set_id": f"probe-v1-{digest[:16]}",
        "content_sha256": digest,
        "probe": payload,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return load_probe_set(destination)


def load_probe_set(path: str | Path) -> ProbeSet:
    source = Path(path).resolve()
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
        payload = document["probe"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ProbeSetError(f"probe set inválido: {error}") from error
    digest = hashlib.sha256(_canonical(payload)).hexdigest()
    if document.get("content_sha256") != digest:
        raise ProbeSetError("hash de conteúdo do probe set diverge")
    if document.get("probe_set_id") != f"probe-v1-{digest[:16]}":
        raise ProbeSetError("identificador do probe set diverge do conteúdo")
    if payload.get("reserved_final_scenarios_used") is not False:
        raise ProbeSetError("probe set não comprova exclusão dos cenários finais")
    states = np.asarray(payload["observations"], dtype=np.float32)
    actions = np.asarray(payload["actions"], dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 16 or actions.shape != (states.shape[0], 1):
        raise ProbeSetError("dimensões incompatíveis no probe set")
    return ProbeSet(
        probe_set_id=str(document["probe_set_id"]),
        protocol_id=str(payload["protocol_id"]),
        variant=str(payload["variant"]),
        reward_profile=str(payload["reward_profile"]),
        source_scenario_set_id=str(payload["source_scenario_set_id"]),
        source_scenario_sha256=str(payload["source_scenario_sha256"]),
        selection_rule=str(payload["selection_rule"]),
        observations=states,
        actions=actions,
        support_labels=tuple(str(value) for value in payload["support_labels"]),
        content_sha256=digest,
    )


def evaluate_probe_set(
    agent: DDPGAgent,
    probe_set: ProbeSet,
    *,
    checkpoint_identity: Mapping[str, Any],
    upper_bound: float | None = None,
) -> dict[str, Any]:
    variant = checkpoint_identity.get("variant")
    protocol = checkpoint_identity.get("protocol_id")
    if variant != probe_set.variant:
        raise ProbeSetError("variante do checkpoint diverge do probe set")
    if protocol != probe_set.protocol_id:
        raise ProbeSetError("protocolo do checkpoint diverge do probe set")
    with torch.no_grad():
        states = torch.as_tensor(
            probe_set.observations, dtype=torch.float32, device=agent.device
        )
        actions = torch.as_tensor(
            probe_set.actions, dtype=torch.float32, device=agent.device
        )
        online = agent.critic(states, actions).cpu().numpy().reshape(-1)
        target = agent.critic_target(states, actions).cpu().numpy().reshape(-1)
    records = [
        {
            "sample_index": index,
            "support_label": probe_set.support_labels[index],
            "q_online": float(online[index]),
            "q_target": float(target[index]),
            "online_minus_target": float(online[index] - target[index]),
            "online_above_upper_bound": (
                bool(online[index] > upper_bound) if upper_bound is not None else None
            ),
        }
        for index in range(len(online))
    ]
    return {
        "schema_version": 1,
        "probe_set_id": probe_set.probe_set_id,
        "probe_set_sha256": probe_set.content_sha256,
        "checkpoint": dict(checkpoint_identity),
        "samples": len(records),
        "upper_bound": upper_bound,
        "statistics": {
            "q_online_mean": float(np.mean(online)),
            "q_online_std": float(np.std(online)),
            "q_online_min": float(np.min(online)),
            "q_online_max": float(np.max(online)),
            "q_target_mean": float(np.mean(target)),
            "q_target_std": float(np.std(target)),
            "mean_online_minus_target": float(np.mean(online - target)),
            "online_above_upper_bound_count": (
                int(np.sum(online > upper_bound)) if upper_bound is not None else None
            ),
        },
        "records": records,
        "interpretation_limit": (
            "Estabilidade no probe set não é calibração contra retorno verdadeiro."
        ),
    }
