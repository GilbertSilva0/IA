#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT/logs/runtime"
PID_FILE="$RUNTIME_DIR/firasim_stage7d.pid"
LOG_FILE="$RUNTIME_DIR/firasim_stage7d.log"
BINARY="$ROOT/third_party/FIRASim/bin/FIRASim"

mkdir -p "$RUNTIME_DIR"
if [[ ! -x "$BINARY" ]]; then
  echo "FIRASim não encontrado ou não executável: $BINARY" >&2
  exit 1
fi
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "FIRASim já está ativo: PID $(cat "$PID_FILE")"
  exit 0
fi
existing="$(pgrep -f "$BINARY" | head -n 1 || true)"
if [[ -n "$existing" ]]; then
  printf '%s\n' "$existing" > "$PID_FILE"
  echo "FIRASim existente adotado: PID $existing"
  exit 0
fi

nohup "$ROOT/scripts/run_firasim.sh" --headless >"$LOG_FILE" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
sleep 3
if ! kill -0 "$pid" 2>/dev/null; then
  echo "FIRASim encerrou durante a inicialização" >&2
  tail -n 50 "$LOG_FILE" >&2 || true
  exit 1
fi
echo "FIRASim iniciado: PID $pid"
echo "log: $LOG_FILE"
