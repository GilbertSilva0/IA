#!/usr/bin/env bash
# Etapa 23 — comando único de operação da campanha TD3+BC online (6 x 2.000 episódios).
# Nada treina sem 'start' e a confirmação SIM (ou --yes).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

usage() {
  cat <<'EOF'
uso: bash scripts/stage23_campaign.sh COMANDO [opções]

  check                 preflight completo do computador -> READY ou NOT_READY
  firasim               abre (ou adota) UMA janela do FIRASim
  start [--yes]         preflight rápido + confirmação + inicia a campanha em segundo plano
  resume [--yes]        igual a start; retoma do ponto salvo (o mesmo comando serve)
  status                estado da campanha e tabela das 6 execuções (detecta queda operacional)
  watch                 status a cada 60 s (Ctrl+C sai só do watch)
  logs                  acompanha o log do supervisor (Ctrl+C sai só do log)
  stop                  parada segura: termina o episódio atual, salva checkpoint, não inicia outra
  summary               gera o relatório consolidado em logs/stage23/results/
  pack-results [--with-checkpoints]   ZIP de resultados + .sha256

opções de start/resume: --device cpu|cuda (padrão cpu), --yes (sem pergunta)
EOF
}

state_dir_from_args() {
  local previous="" value="$ROOT/logs/stage23"
  for argument in "$@"; do
    [[ "$previous" == "--state-dir" ]] && value="$argument"
    previous="$argument"
  done
  echo "$value"
}

is_wsl() { [[ -n "${WSL_DISTRO_NAME:-}" ]] || grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; }

lock_held() {  # 0 = supervisor ativo (trava exclusiva presa)
  local lock="$1/campaign.lock"
  [[ -f "$lock" ]] || return 1
  if flock -n -s "$lock" true 2>/dev/null; then return 1; fi
  return 0
}

start_windows_keepalive() {
  # Mantém a instância WSL viva e impede suspensão por ociosidade enquanto o supervisor roda.
  local state="$1" script
  script="$(wslpath -w "$ROOT/scripts/stage23_keepalive_windows.ps1")"
  local inner="Start-Process powershell.exe -WindowStyle Minimized -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"$script\" -Distro \"$WSL_DISTRO_NAME\" -LinuxRoot \"$ROOT\" -StateDir \"$state\"'"
  local encoded
  encoded="$(printf '%s' "$inner" | iconv -t UTF-16LE | base64 -w0)"
  if powershell.exe -NoProfile -EncodedCommand "$encoded" >/dev/null 2>&1; then
    echo "WSL: processo de manutenção do Windows iniciado (janela minimizada 'stage23 keepalive')."
  else
    echo "AVISO: não foi possível iniciar a manutenção no Windows; mantenha um terminal do Ubuntu aberto." >&2
  fi
}

launch() {
  local yes=false device=cpu synthetic=false keepalive=true
  local passthrough=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --yes) yes=true ;;
      --device) device="${2:?valor ausente}"; shift ;;
      --synthetic) synthetic=true; passthrough+=("$1") ;;
      --no-keepalive) keepalive=false ;;
      *) passthrough+=("$1") ;;
    esac
    shift
  done
  local state
  state="$(state_dir_from_args "${passthrough[@]+"${passthrough[@]}"}")"
  mkdir -p "$state"
  if lock_held "$state"; then
    echo "A campanha JÁ está em execução (supervisor ativo). Use: bash scripts/stage23_campaign.sh status" >&2
    exit 3
  fi
  if [[ "$synthetic" != true ]]; then
    echo "== preflight rápido (integridade, dependências, FIRASim, energia, escrita) =="
    if ! "$PY" tools/stage23_preflight.py --quick < /dev/null; then
      echo "NOT_READY: corrija os itens acima antes de iniciar." >&2
      exit 1
    fi
    "$PY" tools/stage23_orchestrator.py plan "${passthrough[@]+"${passthrough[@]}"}" < /dev/null
    local protocol_id
    protocol_id="$("$PY" tools/stage23_orchestrator.py validate "${passthrough[@]+"${passthrough[@]}"}" < /dev/null | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(d["protocol_id"], "(%d execuções, %d episódios de treino)" % (d["runs"], d["planned_training_episodes"]))')"
    if [[ "$yes" != true ]]; then
      local answer=""
      read -r -p "Iniciar/retomar ${protocol_id}, sem novas perguntas? digite SIM: " answer || true
      answer="${answer%$'\r'}"
      [[ "$answer" == "SIM" ]] || { echo "cancelado (resposta: '${answer}')"; exit 1; }
    fi
  fi
  local inhibit=()
  if ! is_wsl && command -v systemd-inhibit >/dev/null 2>&1 && [[ "$synthetic" != true ]]; then
    inhibit=(systemd-inhibit --what=sleep:idle --who=academic_ai --why="Etapa 23 em treinamento" --mode=block)
  fi
  setsid nohup "${inhibit[@]+"${inhibit[@]}"}" "$PY" tools/stage23_orchestrator.py supervise \
    --i-authorize-stage23-campaign --device "$device" "${passthrough[@]+"${passthrough[@]}"}" \
    >> "$state/supervisor.log" 2>&1 < /dev/null &
  local pid=$!
  for _ in $(seq 1 30); do
    lock_held "$state" && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if ! lock_held "$state"; then
    echo "O supervisor não iniciou. Últimas linhas de $state/supervisor.log:" >&2
    tail -n 30 "$state/supervisor.log" >&2 || true
    exit 1
  fi
  echo "Campanha em execução em segundo plano (PID $pid). Pode fechar este terminal."
  if is_wsl && [[ "$keepalive" == true ]]; then
    start_windows_keepalive "$state"
  fi
  local wrapper="${STAGE23_WRAPPER:-scripts/stage23_campaign.sh}"
  echo "Acompanhar:  bash $wrapper status   |   watch   |   logs"
  echo "Parar:       bash $wrapper stop"
}

command="${1:-}"; shift || true
case "$command" in
  check) exec "$PY" tools/stage23_preflight.py "$@" ;;
  firasim) exec bash scripts/start_external_firasim_gui.sh ;;
  start|resume) launch "$@" ;;
  status) exec "$PY" tools/stage23_orchestrator.py status "$@" ;;
  watch) while true; do clear; "$PY" tools/stage23_orchestrator.py status "$@" || true; sleep 60; done ;;
  logs) exec tail -n 50 -f "$(state_dir_from_args "$@")/supervisor.log" ;;
  stop) exec "$PY" tools/stage23_orchestrator.py stop "$@" ;;
  summary) exec "$PY" tools/stage23_orchestrator.py summary "$@" ;;
  pack-results) exec "$PY" tools/stage23_orchestrator.py pack "$@" ;;
  _wait-supervisor)
    # Usado pela manutenção do Windows: espera o supervisor aparecer (até 2 min) e terminar.
    state="$(state_dir_from_args "$@")"
    for _ in $(seq 1 24); do lock_held "$state" && break; sleep 5; done
    while lock_held "$state"; do sleep 30; done ;;
  *) usage; exit 2 ;;
esac
