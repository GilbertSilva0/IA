#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cmake -S "$ROOT/third_party/vartypes" -B "$ROOT/build/vartypes" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVARTYPES_BUILD_STATIC=ON
cmake --build "$ROOT/build/vartypes" --parallel
cmake --install "$ROOT/build/vartypes" --prefix "$HOME/.local"

HOME="$HOME/.local" cmake --fresh \
  -S "$ROOT/third_party/FIRASim" \
  -B "$ROOT/build/firasim" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build/firasim" --parallel

protoc -I "$ROOT/third_party/FIRASim/msg" \
  --python_out="$ROOT/protocol/generated" \
  "$ROOT/third_party/FIRASim/msg/common.proto" \
  "$ROOT/third_party/FIRASim/msg/command.proto" \
  "$ROOT/third_party/FIRASim/msg/replacement.proto" \
  "$ROOT/third_party/FIRASim/msg/packet.proto"

echo "FIRASim: $ROOT/third_party/FIRASim/bin/FIRASim"

