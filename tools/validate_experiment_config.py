#!/usr/bin/env python3
"""Valida e normaliza um perfil experimental sem iniciar o FIRASim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vsss_ai.experiment_config import load_experiment_profile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    profile = load_experiment_profile(args.config)
    print(json.dumps(profile.normalized(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
