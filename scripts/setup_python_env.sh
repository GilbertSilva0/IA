#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
# Wheel CPU oficial: evita instalar as bibliotecas CUDA, desnecessarias neste host.
"$ROOT/.venv/bin/pip" install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt" -e "$ROOT"

echo "Python: $ROOT/.venv/bin/python"

