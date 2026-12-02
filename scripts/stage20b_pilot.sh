#!/usr/bin/env bash
# Etapa 20B — operação do piloto DDPG pareado no computador de destino.
# Nada é iniciado sem comando explícito. Treino exige a confirmação literal
# --i-authorize-stage20b-pilot.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
RUNS="$ROOT/logs/stage20b_pilot"
ACTOR="$ROOT/logs/stage19b_bc/training/bc16_round0/actor_best.pt"
EVAL="$ROOT/configs/stage20b_pilot_evaluation_scenarios_v1.json"
DEVICE="${DEVICE:-cpu}"
cd "$ROOT"

usage() {
  cat <<'EOF'
uso: bash scripts/stage20b_pilot.sh COMANDO [VARIANTE] [opções]
  check-offline            verifica Python, pacotes, integridade, redes CPU/CUDA, binário FIRASim
  firasim                  inicia e valida UMA instância gráfica do FIRASim
  check                    check-offline + FIRASim (janela, quadros, passo do ambiente v2)
  prepare                  fase 0: aquece Critics base e uvf de forma equivalente (20.000 atualizações cada)
  train base|uvf --i-authorize-stage20b-pilot   piloto: 100 episódios (perfil), avaliação inicial e a cada 20
  resume base|uvf          retoma do último checkpoint íntegro (mesmos argumentos científicos)
  stop base|uvf            pede parada segura (termina o episódio atual e salva checkpoint)
  status base|uvf          mostra runtime.json e o agregado do summary.json
  analyze                  compara base vs uvf e aplica a regra de seleção pré-registrada
variáveis: DEVICE=cpu|cuda (padrão cpu; escolha pelo resultado de "check")
EOF
}

variant_arg() {
  case "${1:-}" in base|uvf) echo "$1" ;; *) echo "variante deve ser base ou uvf" >&2; exit 2 ;; esac
}

command="${1:-}"; shift || true
case "$command" in
  check-offline) exec "$PY" tools/remote_environment_check.py ;;
  check) exec "$PY" tools/remote_environment_check.py --with-firasim ;;
  firasim) exec bash scripts/start_external_firasim_gui.sh ;;
  prepare)
    for v in base uvf; do
      "$PY" tools/stage20b_prepare_initialization.py \
        --profile "configs/stage20b_pilot_${v}_v1.json" --output-dir "$RUNS/init_${v}"
    done ;;
  train)
    v="$(variant_arg "${1:-}")"; shift || true
    if [[ "${1:-}" != "--i-authorize-stage20b-pilot" ]]; then
      echo "confirmação ausente: use --i-authorize-stage20b-pilot" >&2; exit 2
    fi
    [[ -f "$RUNS/init_${v}/critic_init.pt" ]] || { echo "rode 'prepare' antes" >&2; exit 2; }
    exec "$PY" ddpg/train.py --experiment-config "configs/stage20b_pilot_${v}_v1.json" \
      --run-id "stage20b_pilot_${v}_seed2002" --output-dir "$RUNS/run_${v}" \
      --init-actor "$ACTOR" --init-critic "$RUNS/init_${v}/critic_init.pt" \
      --init-replay "$RUNS/init_${v}/replay_init.npz" \
      --guard-config "configs/stage20b_guard_${v}_v1.json" \
      --evaluate-initial --evaluation-scenarios "$EVAL" \
      --allow-long-training --device "$DEVICE" ;;
  resume)
    v="$(variant_arg "${1:-}")"
    exec "$PY" ddpg/train.py --recover "$RUNS/run_${v}" --episodes 100 --variant "$v" --seed 2002 \
      --checkpoint-every 20 --evaluation-frequency 20 --evaluation-scenarios "$EVAL" \
      --allow-long-training --device "$DEVICE" ;;
  stop)
    v="$(variant_arg "${1:-}")"
    "$PY" -c "from pathlib import Path; from vsss_ai.ddpg.run_control import request_safe_stop; print(request_safe_stop(Path('$RUNS/run_${v}'), requested_by='stage20b_pilot.sh'))" ;;
  status)
    v="$(variant_arg "${1:-}")"
    cat "$RUNS/run_${v}/runtime.json"; echo
    "$PY" -c "import json; s=json.load(open('$RUNS/run_${v}/summary.json')); print(s['status'], json.dumps(s['aggregate'], indent=1))" ;;
  analyze)
    exec "$PY" tools/stage20b_analyze_pilot.py --base "$RUNS/run_base" --uvf "$RUNS/run_uvf" \
      --output "$RUNS/pilot_analysis.json" ;;
  *) usage; exit 2 ;;
esac
