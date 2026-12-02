#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT/logs/external_training_queue"
PID_FILE="$RUNTIME_DIR/firasim_gui.pid"
LOG_FILE="$RUNTIME_DIR/firasim_gui.log"
BINARY="$ROOT/third_party/FIRASim/bin/FIRASim"
PYTHON="$ROOT/.venv/bin/python"

mkdir -p "$RUNTIME_DIR"
if [[ ! -x "$BINARY" ]]; then
  echo "FIRASim ausente ou não executável: $BINARY" >&2
  exit 1
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "ambiente Python ausente: $PYTHON" >&2
  exit 1
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "sessão gráfica ausente: DISPLAY e WAYLAND_DISPLAY não definidos" >&2
  exit 1
fi

matches=()
while IFS= read -r candidate; do
  [[ -n "$candidate" ]] || continue
  candidate_exe="$(readlink -f "/proc/$candidate/exe" 2>/dev/null || true)"
  if [[ "$candidate_exe" == "$(readlink -f "$BINARY")" ]]; then
    matches+=("$candidate")
  fi
done < <(pgrep -x FIRASim || true)
if ((${#matches[@]} > 1)); then
  echo "múltiplas instâncias FIRASim detectadas: ${matches[*]}" >&2
  exit 1
fi
if ((${#matches[@]} == 1)); then
  existing="${matches[0]}"
  command_line="$(tr '\0' ' ' < "/proc/$existing/cmdline")"
  if [[ "$command_line" == *"--headless"* || "$command_line" == *" -H"* ]]; then
    echo "FIRASim headless já está ativo; a fila gráfica não pode adotá-lo" >&2
    exit 1
  fi
  printf '%s\n' "$existing" > "$PID_FILE"
  "$PYTHON" "$ROOT/tools/firasim_gui_diagnostics.py" --pid-file "$PID_FILE"
  echo "FIRASim gráfico existente validado: PID $existing"
  exit 0
fi

nohup "$BINARY" >"$LOG_FILE" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"

validated=false
for _attempt in 1 2 3 4 5 6 7 8 9 10; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "FIRASim gráfico encerrou durante a inicialização" >&2
    tail -n 100 "$LOG_FILE" >&2 || true
    exit 1
  fi
  if "$PYTHON" "$ROOT/tools/firasim_gui_diagnostics.py" \
      --pid-file "$PID_FILE" --window-only >/dev/null 2>&1; then
    validated=true
    break
  fi
  sleep 1
done
if [[ "$validated" != true ]]; then
  echo "processo iniciou, mas nenhuma janela FIRASim visível foi validada" >&2
  kill -TERM "$pid" 2>/dev/null || true
  tail -n 100 "$LOG_FILE" >&2 || true
  exit 1
fi

"$PYTHON" "$ROOT/tools/firasim_gui_diagnostics.py" --pid-file "$PID_FILE" \
  --output "$RUNTIME_DIR/firasim_gui_diagnostic.json"
echo "FIRASim gráfico iniciado e validado: PID $pid"
echo "log: $LOG_FILE"
