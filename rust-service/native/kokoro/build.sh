#!/usr/bin/env bash
set -euo pipefail
: "${LIBTORCH_ROOT:?point to the CUDA-enabled LibTorch root}"
output=${1:?provide the output executable path}
here=$(cd -- "$(dirname -- "$0")" && pwd)
torch=$(realpath "$LIBTORCH_ROOT")
"${CXX:-g++}" -std=c++17 -O2 -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
  "$here/worker.cc" -L"$torch/lib" -Wl,-rpath,"$torch/lib" \
  -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -ldl -o "$output"
dependencies=$(ldd "$output")
if grep -Eq 'not found|libpython' <<<"$dependencies"; then
  printf '%s\n' "$dependencies" >&2
  exit 1
fi
