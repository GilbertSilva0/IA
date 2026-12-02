#!/usr/bin/env bash
# Etapa 23 — bateria de validação (TD3+BC base x UVF, seeds 0 e 1, 4 x 100 episódios).
# Mesmos comandos de scripts/stage23_campaign.sh, com protocolo e diretório próprios
# (logs/stage23_validation_400). Não altera nem inicia a campanha de 12.000 episódios.
# Executar SOMENTE no computador autorizado para treinamento, com o FIRASim real.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARGS=(--protocol "$ROOT/configs/stage23_validation400_protocol_v1.json" --state-dir "$ROOT/logs/stage23_validation_400")
export STAGE23_WRAPPER="scripts/stage23_validation400.sh"   # mensagens do start apontam para este script
command="${1:-}"; shift || true
case "$command" in
  check|firasim) exec bash "$ROOT/scripts/stage23_campaign.sh" "$command" "$@" ;;
  start|resume|status|watch|logs|stop|summary|pack-results)
    exec bash "$ROOT/scripts/stage23_campaign.sh" "$command" "${ARGS[@]}" "$@" ;;
  *)
    echo "uso: bash scripts/stage23_validation400.sh check|firasim|start|resume|status|watch|logs|stop|summary|pack-results"
    exit 2 ;;
esac
