#!/usr/bin/env python3
"""Consulta, solicita parada segura e verifica checkpoints de uma run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vsss_ai.ddpg.checkpoint import discover_latest_valid_checkpoint
from vsss_ai.ddpg.run_control import read_run_status, request_safe_stop


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "stop", "verify-checkpoint"):
        child = subparsers.add_parser(command)
        child.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    run_directory: Path = args.run_directory.resolve()
    if args.command == "stop":
        marker = request_safe_stop(run_directory)
        print(f"parada solicitada: {marker}")
        print("o processo encerrará após persistir a próxima fronteira de episódio")
        return 0
    if args.command == "verify-checkpoint":
        selected, rejected = discover_latest_valid_checkpoint(
            run_directory / "checkpoints"
        )
        print(
            json.dumps(
                {
                    "selected_checkpoint": str(selected),
                    "rejected_candidates": rejected,
                },
                indent=2,
            )
        )
        return 0
    print(json.dumps(read_run_status(run_directory), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
