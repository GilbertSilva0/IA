"""Instrumentação científica opt-in para o DDPG.

O pacote é uma camada observadora: não contém política, recompensa, controlador
ou regra de atualização. A ausência de um coletor mantém o caminho histórico.
"""

from .collector import (
    ActionTrace,
    DiagnosticCollector,
    DiagnosticIdentity,
    observe_action,
)
from .config import DiagnosticsConfig, DiagnosticsConfigError, load_diagnostics_config

__all__ = [
    "ActionTrace",
    "DiagnosticCollector",
    "DiagnosticIdentity",
    "DiagnosticsConfig",
    "DiagnosticsConfigError",
    "load_diagnostics_config",
    "observe_action",
]
