#!/usr/bin/env bash
# Etapa 24C — DDPG original (base x UVF) no notebook. Piloto: --pilot. Campanha: sem --pilot
# (bloqueada até a revisão do piloto: perfis com execution_authorized=false).
# Nada treina sem 'start' e a confirmação SIM (ou --yes).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
ORCH="tools/stage24c_orchestrator.py"
cd "$ROOT"

usage() {
  cat <<'EOF'
uso: bash scripts/stage24c_ddpg.sh COMANDO [--pilot] [opções]

  check                 integridade, equivalência base x uvf, autorização, disco, trava do simulador
  physical-check        verificação curta no FIRASim real, SEM aprendizado (4 episódios)
  firasim               abre (ou adota) UMA janela do FIRASim
  start [--yes]         verificações + confirmação SIM + supervisor em segundo plano
  resume [--yes]        igual a start; retoma do ponto salvo
  status | watch | logs | stop
  summary               relatório em <estado>/results/
  pack-results [--with-checkpoints]

--pilot: piloto de validação (2 x 200 episódios, logs/stage24c_ddpg_pilot)
sem --pilot: campanha (6 x 2.000, logs/stage24c_ddpg) — recusada enquanto não autorizada
EOF
}

state_dir_from_args() {
  local previous="" value="$ROOT/logs/stage24c_ddpg" argument
  for argument in "$@"; do
    [[ "$argument" == "--pilot" ]] && value="$ROOT/logs/stage24c_ddpg_pilot"
  done
  for argument in "$@"; do
    [[ "$previous" == "--state-dir" ]] && value="$argument"
    previous="$argument"
  done
  echo "$value"
}

is_wsl() { [[ -n "${WSL_DISTRO_NAME:-}" ]] || grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; }

lock_held() {
  local lock="$1"
  [[ -f "$lock" ]] || return 1
  if flock -n -s "$lock" true 2>/dev/null; then return 1; fi
  return 0
}

check() {
  local ok=true free_gb validation authorized
  echo "== integridade, equivalência e autorização =="
  validation="$("$PY" "$ORCH" validate "$@" < /dev/null)" || ok=false
  echo "$validation"
  authorized="$(printf '%s' "$validation" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["authorized_to_run"])' 2>/dev/null || echo False)"
  free_gb=$(df -Pk "$ROOT" | awk 'NR==2 {printf "%d", $4/1024/1024}')
  echo "espaço livre: ${free_gb} GB"
  if (( free_gb < 10 )); then echo "FALHA: menos de 10 GB livres"; ok=false; fi
  if lock_held "$ROOT/logs/.stage23_simulator.lock"; then
    echo "FALHA: outra campanha (Etapa 23 ou 24C) está usando o FIRASim"; ok=false
  fi
  [[ -x "$ROOT/third_party/FIRASim/bin/FIRASim" ]] || { echo "FALHA: FIRASim ausente"; ok=false; }
  [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || { echo "FALHA: sessão gráfica ausente (WSLg)"; ok=false; }
  if ! $ok; then echo "NOT_READY"; return 1; fi
  if [[ "$authorized" != "True" ]]; then
    echo "VALID_BUT_NOT_AUTHORIZED: configuração íntegra, mas os perfis não estão autorizados (campanha aguarda a revisão do piloto)"
    return 1
  fi
  echo "READY (lógico; a comunicação com o FIRASim é conferida por physical-check e pelo supervisor)"; return 0
}

start_windows_keepalive() {
  local state="$1" script inner encoded
  script="$(wslpath -w "$ROOT/scripts/stage23_keepalive_windows.ps1")"
  inner="Start-Process powershell.exe -WindowStyle Minimized -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"$script\" -Distro \"$WSL_DISTRO_NAME\" -LinuxRoot \"$ROOT\" -StateDir \"$state\"'"
  encoded="$(printf '%s' "$inner" | iconv -t UTF-16LE | base64 -w0)"
  if powershell.exe -NoProfile -EncodedCommand "$encoded" >/dev/null 2>&1 < /dev/null; then
    echo "WSL: janela de manutenção do Windows iniciada (minimizada)."
  else
    echo "AVISO: não foi possível iniciar a manutenção no Windows; mantenha um terminal do Ubuntu aberto." >&2
  fi
}

launch() {
  local yes=false device=cpu synthetic=false keepalive=true passthrough=()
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
  if lock_held "$state/campaign.lock"; then
    echo "JÁ está em execução (supervisor ativo). Use status." >&2
    exit 3
  fi
  if [[ "$synthetic" != true ]]; then
    local validation
    validation="$("$PY" "$ORCH" validate "${passthrough[@]+"${passthrough[@]}"}" < /dev/null)" || {
      echo "$validation"; echo "NOT_READY: integridade/equivalência reprovada." >&2; exit 1; }
    if ! printf '%s' "$validation" | "$PY" -c 'import json,sys; sys.exit(0 if json.load(sys.stdin)["authorized_to_run"] else 1)'; then
      echo "$validation"; echo "BLOQUEADO: perfis não autorizados (a campanha exige a revisão do piloto)." >&2; exit 1
    fi
    "$PY" "$ORCH" plan "${passthrough[@]+"${passthrough[@]}"}" < /dev/null
    if [[ "$yes" != true ]]; then
      local answer=""
      read -r -p "Iniciar/retomar $(printf '%s' "$validation" | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(d["protocol_id"], "(%d execuções, %d episódios de treino)" % (d["runs"], d["planned_training_episodes"]))')? digite SIM: " answer || true
      answer="${answer%$'\r'}"
      [[ "$answer" == "SIM" ]] || { echo "cancelado (resposta: '${answer}')"; exit 1; }
    fi
  fi
  mkdir -p "$state"
  setsid nohup "$PY" "$ORCH" supervise --i-authorize-stage24c-ddpg --device "$device" \
    "${passthrough[@]+"${passthrough[@]}"}" >> "$state/supervisor.log" 2>&1 < /dev/null &
  local pid=$!
  for _ in $(seq 1 30); do
    lock_held "$state/campaign.lock" && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if ! lock_held "$state/campaign.lock"; then
    echo "O supervisor não iniciou. Últimas linhas de $state/supervisor.log:" >&2
    tail -n 30 "$state/supervisor.log" >&2 || true
    exit 1
  fi
  echo "Em execução em segundo plano (PID $pid). Pode fechar este terminal."
  if is_wsl && [[ "$keepalive" == true && "$synthetic" != true ]]; then start_windows_keepalive "$state"; fi
}

command="${1:-}"; shift || true
case "$command" in
  check) check "$@" ;;
  physical-check) exec "$PY" tools/stage24c_physical_check.py "$@" ;;
  firasim) exec bash scripts/start_external_firasim_gui.sh ;;
  start|resume) launch "$@" ;;
  status) exec "$PY" "$ORCH" status "$@" ;;
  watch) while true; do clear; "$PY" "$ORCH" status "$@" || true; sleep 60; done ;;
  logs) exec tail -n 50 -f "$(state_dir_from_args "$@")/supervisor.log" ;;
  stop) exec "$PY" "$ORCH" stop "$@" ;;
  summary) exec "$PY" "$ORCH" summary "$@" ;;
  pack-results) exec "$PY" "$ORCH" pack "$@" ;;
  *) usage; exit 2 ;;
esac
