"""Configuração estrita e independente da instrumentação científica."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


class DiagnosticsConfigError(ValueError):
    pass


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DiagnosticsConfigError(f"{name} deve ser objeto JSON")
    return dict(value)


def _strict(values: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise DiagnosticsConfigError(
            f"campos desconhecidos em {name}: {', '.join(sorted(unknown))}"
        )


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Configuração que não faz parte dos hiperparâmetros do agente."""

    enabled: bool = False
    diagnostics_id: str = "disabled"
    output_dir: Path | None = None
    protocol_id: str = "unknown"
    collection_policy: str = "training_behavior_policy"
    flush_every_steps: int = 100
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.diagnostics_id.strip():
            raise DiagnosticsConfigError("diagnostics_id não pode ser vazio")
        if not self.protocol_id.strip():
            raise DiagnosticsConfigError("protocol_id não pode ser vazio")
        allowed = {
            "training_behavior_policy",
            "same_checkpoint_deterministic_actor",
        }
        if self.collection_policy not in allowed:
            raise DiagnosticsConfigError(
                f"collection_policy deve ser uma de {sorted(allowed)}"
            )
        if self.flush_every_steps <= 0:
            raise DiagnosticsConfigError("flush_every_steps deve ser positivo")
        if self.enabled and self.output_dir is None:
            raise DiagnosticsConfigError("instrumentação habilitada exige output_dir")


def load_diagnostics_config(path: str | Path) -> DiagnosticsConfig:
    source = Path(path).resolve()
    try:
        document = _mapping(json.loads(source.read_text(encoding="utf-8")), "raiz")
    except (OSError, json.JSONDecodeError) as error:
        raise DiagnosticsConfigError(f"configuração inválida em {source}: {error}") from error
    _strict(
        document,
        {
            "schema_version",
            "enabled",
            "diagnostics_id",
            "output_dir",
            "protocol_id",
            "collection_policy",
            "flush_every_steps",
        },
        "raiz",
    )
    if document.get("schema_version") != 1:
        raise DiagnosticsConfigError("schema_version suportado é 1")
    enabled = document.get("enabled", False)
    if not isinstance(enabled, bool):
        raise DiagnosticsConfigError("enabled deve ser booleano")
    output_value = document.get("output_dir")
    output = None
    if output_value is not None:
        if not isinstance(output_value, str) or not output_value.strip():
            raise DiagnosticsConfigError("output_dir deve ser string não vazia")
        candidate = Path(output_value)
        output = candidate.resolve() if candidate.is_absolute() else (source.parent / candidate).resolve()
    try:
        return DiagnosticsConfig(
            enabled=enabled,
            diagnostics_id=str(document.get("diagnostics_id", "disabled")),
            output_dir=output,
            protocol_id=str(document.get("protocol_id", "unknown")),
            collection_policy=str(
                document.get("collection_policy", "training_behavior_policy")
            ),
            flush_every_steps=int(document.get("flush_every_steps", 100)),
            source_path=source,
        )
    except (TypeError, ValueError) as error:
        if isinstance(error, DiagnosticsConfigError):
            raise
        raise DiagnosticsConfigError(f"configuração inválida: {error}") from error
