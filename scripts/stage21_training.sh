#!/usr/bin/env bash
# Etapa 21 — comando único de operação no computador de destino.
# Nada treina sem comando explícito com confirmação.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
DEVICE="${DEVICE:-cpu}"
cd "$ROOT"

usage() {
  cat <<'EOF'
uso: bash scripts/stage21_training.sh COMANDO [argumentos]

Verificação
  check-offline        Python, pacotes, hashes, redes CPU/CUDA, binário FIRASim
  firasim              inicia e valida UMA instância gráfica do FIRASim
  check                check-offline + FIRASim (janela, quadros, passo do ambiente v2)
  tests                executa a suíte automatizada

Piloto (100 episódios por variante, fora do orçamento de 12.000)
  pilot-prepare                         aquece os Critics do piloto (base e uvf)
  pilot-train base|uvf                  treina uma variante do piloto (pede confirmação)
  pilot-report                          resumo do piloto + porta pré-registrada (G1-G5)

Treinamento definitivo (6 execuções x 2.000 episódios, sequencial)
  plan                 mostra o que será feito (não executa nada)
  run                  executa/retoma as 6 execuções (exige porta aprovada ou decisão explícita)
  status               tabela de acompanhamento
  stop                 parada segura da execução ativa e do orquestrador
  summary              relatório consolidado em logs/stage21/stage21_summary.json

Resultados
  pack-results [--with-checkpoints|--all-checkpoints]   ZIP para devolver ao notebook

Variável: DEVICE=cpu|cuda (padrão cpu; escolha pelo resultado de 'check')
EOF
}

command="${1:-}"; shift || true
case "$command" in
  check-offline) exec bash scripts/stage20b_pilot.sh check-offline ;;
  firasim) exec bash scripts/stage20b_pilot.sh firasim ;;
  check) exec bash scripts/stage20b_pilot.sh check ;;
  tests) exec "$PY" -m pytest -q ;;
  pilot-prepare) exec bash scripts/stage20b_pilot.sh prepare ;;
  pilot-train)
    v="${1:-}"
    case "$v" in base|uvf) ;; *) echo "variante deve ser base ou uvf" >&2; exit 2 ;; esac
    read -r -p "Iniciar o PILOTO $v (100 episódios)? digite SIM: " answer
    [[ "$answer" == "SIM" ]] || { echo "cancelado"; exit 1; }
    DEVICE="$DEVICE" exec bash scripts/stage20b_pilot.sh train "$v" --i-authorize-stage20b-pilot ;;
  pilot-report) exec "$PY" tools/stage21_orchestrator.py pilot-report ;;
  plan) exec "$PY" tools/stage21_orchestrator.py plan ;;
  run)
    "$PY" tools/stage21_orchestrator.py plan
    read -r -p "Iniciar/retomar o TREINAMENTO DEFINITIVO (até 12.000 episódios)? digite SIM: " answer
    [[ "$answer" == "SIM" ]] || { echo "cancelado"; exit 1; }
    exec "$PY" tools/stage21_orchestrator.py run --i-authorize-stage21-training --device "$DEVICE" ;;
  status) exec "$PY" tools/stage21_orchestrator.py status ;;
  stop) exec "$PY" tools/stage21_orchestrator.py stop ;;
  summary) exec "$PY" tools/stage21_orchestrator.py summary ;;
  pack-results) exec "$PY" tools/stage21_pack_results.py "$@" ;;
  *) usage; exit 2 ;;
esac
