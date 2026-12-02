#!/usr/bin/env bash
# Baixa FIRASim e dependências nos commits validados (docs/FIRASIM_ENVIRONMENT_REPORT.md).
# third_party/ não é versionado neste repositório; o FIRASim é usado SEM modificações.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/third_party"

obter() {
  local nome="$1" url="$2" commit="$3" destino="$ROOT/third_party/$1"
  if [[ -d "$destino/.git" ]]; then
    echo "$nome já existe em $destino (commit $(git -C "$destino" rev-parse --short HEAD))"
  else
    git clone "$url" "$destino"
  fi
  git -C "$destino" checkout --quiet "$commit"
  echo "$nome em $commit"
}

obter FIRASim   https://github.com/VSSSLeague/FIRASim.git   8955749cb4c4f5e4f6fb3db89903742624ad3314
obter vartypes  https://github.com/jpfeltracco/vartypes.git 5853b6df05f801e8f2b9684b57731d056b383b86
obter VSSSProto https://github.com/VSSSLeague/VSSSProto.git 41ac52f70be64d29995db0bfb374ff5a3d262242
obter FIRAClient https://github.com/VSSSLeague/FIRAClient.git 5a1353d7725970589ccf123300636baf1bf8e6f4

echo "Próximo passo: bash scripts/build_firasim.sh"
