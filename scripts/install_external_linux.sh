#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_SYSTEM=false
DEVICE=auto
SKIP_FIRASIM=false
CHECK_ONLY=false
FIRASIM_REPOSITORY="https://github.com/VSSSLeague/FIRASim.git"
FIRASIM_COMMIT="8955749cb4c4f5e4f6fb3db89903742624ad3314"
VARTYPES_REPOSITORY="https://github.com/jpfeltracco/vartypes.git"
VARTYPES_COMMIT="5853b6df05f801e8f2b9684b57731d056b383b86"

usage() {
  cat <<'EOF'
Uso: bash scripts/install_external_linux.sh [opções]
  --install-system       instala pacotes apt com sudo (alteração explícita)
  --device auto|cpu|cuda seleciona a wheel do PyTorch (padrão: auto)
  --skip-firasim         não baixa/compila o FIRASim
  --check-only           somente diagnostica pré-requisitos
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-system) INSTALL_SYSTEM=true ;;
    --device) DEVICE="${2:?valor ausente}"; shift ;;
    --skip-firasim) SKIP_FIRASIM=true ;;
    --check-only) CHECK_ONLY=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "opção desconhecida: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
case "$DEVICE" in auto|cpu|cuda) ;; *) echo "device inválido: $DEVICE" >&2; exit 2 ;; esac

if [[ ! -r /etc/os-release ]]; then
  echo "Linux não identificado (/etc/os-release ausente)" >&2
  exit 1
fi
# shellcheck disable=SC1091
source /etc/os-release
echo "Sistema: ${PRETTY_NAME:-$ID}"
if [[ "${ID:-}" != "ubuntu" && "$INSTALL_SYSTEM" == true ]]; then
  echo "instalação automática de sistema é suportada somente no Ubuntu" >&2
  exit 1
fi

packages=(
  git build-essential cmake ninja-build
  qtbase5-dev qt5-qmake libqt5opengl5-dev
  libgl1-mesa-dev libglu1-mesa-dev
  libprotobuf-dev protobuf-compiler
  libode-dev libboost-dev
  x11-utils mesa-utils
  python3 python3-venv python3-pip
)
if [[ "$INSTALL_SYSTEM" == true ]]; then
  sudo apt-get update
  sudo apt-get install -y "${packages[@]}"
fi

required=(git cmake ninja protoc python3)
missing=()
for command in "${required[@]}"; do
  command -v "$command" >/dev/null 2>&1 || missing+=("$command")
done
if ((${#missing[@]})); then
  echo "pré-requisitos ausentes: ${missing[*]}" >&2
  echo "execute novamente com --install-system no Ubuntu" >&2
  exit 1
fi
python_version="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')"
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,12) else 1)'; then
  echo "Python >=3.12 requerido; encontrado $python_version" >&2
  exit 1
fi
if [[ "$CHECK_ONLY" == true ]]; then
  echo "pré-requisitos básicos presentes"
  exit 0
fi

clone_at_commit() {
  local repository=$1 destination=$2 commit=$3
  if [[ -d "$destination/.git" ]]; then
    actual="$(git -C "$destination" rev-parse HEAD)"
    if [[ "$actual" != "$commit" ]]; then
      echo "repositório existente em revisão incorreta: $destination ($actual)" >&2
      exit 1
    fi
    return
  fi
  if [[ -e "$destination" ]]; then
    echo "destino existe, mas não é clone Git: $destination" >&2
    exit 1
  fi
  git clone "$repository" "$destination"
  git -C "$destination" checkout --detach "$commit"
}

if [[ "$SKIP_FIRASIM" != true ]]; then
  mkdir -p "$ROOT/third_party"
  clone_at_commit "$VARTYPES_REPOSITORY" "$ROOT/third_party/vartypes" "$VARTYPES_COMMIT"
  clone_at_commit "$FIRASIM_REPOSITORY" "$ROOT/third_party/FIRASim" "$FIRASIM_COMMIT"

  local_prefix="$ROOT/.local"
  cmake -S "$ROOT/third_party/vartypes" -B "$ROOT/build/vartypes" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DVARTYPES_BUILD_STATIC=ON \
    -DCMAKE_INSTALL_PREFIX="$local_prefix"
  cmake --build "$ROOT/build/vartypes" --parallel
  cmake --install "$ROOT/build/vartypes"
  cmake -S "$ROOT/third_party/FIRASim" -B "$ROOT/build/firasim" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$local_prefix"
  cmake --build "$ROOT/build/firasim" --parallel
  mkdir -p "$ROOT/protocol/generated"
  protoc -I "$ROOT/third_party/FIRASim/msg" \
    --python_out="$ROOT/protocol/generated" \
    "$ROOT/third_party/FIRASim/msg/common.proto" \
    "$ROOT/third_party/FIRASim/msg/command.proto" \
    "$ROOT/third_party/FIRASim/msg/replacement.proto" \
    "$ROOT/third_party/FIRASim/msg/packet.proto"
fi

python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip setuptools wheel

selected_device=$DEVICE
if [[ "$selected_device" == auto ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    selected_device=cuda
  else
    selected_device=cpu
  fi
fi
if [[ "$selected_device" == cpu ]]; then
  "$ROOT/.venv/bin/pip" install "torch==2.12.1" \
    --index-url "${PYTORCH_CPU_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
else
  # No WSL2 o driver vem do Windows. Este script deliberadamente não instala driver.
  # PYTORCH_CUDA_INDEX_URL permite apontar a wheel aprovada para o host de destino.
  if [[ -n "${PYTORCH_CUDA_INDEX_URL:-}" ]]; then
    "$ROOT/.venv/bin/pip" install "torch==2.12.1" --index-url "$PYTORCH_CUDA_INDEX_URL"
  else
    "$ROOT/.venv/bin/pip" install "torch==2.12.1"
  fi
fi
"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements-external.txt"
"$ROOT/.venv/bin/pip" install --no-deps -e "$ROOT"

"$ROOT/.venv/bin/python" "$ROOT/tools/external_diagnostics.py" --device "$selected_device"
echo "Instalação concluída. Nenhum treinamento foi iniciado."
