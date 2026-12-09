#!/usr/bin/env bash
set -euo pipefail

# Focused source-level guard for the native server framing contract. A CUDA
# runtime is not required for this test; build.sh performs the full check when
# LIBTORCH_ROOT is available.
here=$(cd -- "$(dirname -- "$0")" && pwd)
worker=$here/worker.cc

grep -F 'std::string_view(argv[1]) == "--server"' "$worker" >/dev/null
grep -F 'uint32_t payload_length' "$worker" >/dev/null
grep -F 'uint64_t pcm_length' "$worker" >/dev/null
grep -F 'kMaxServerPayload' "$worker" >/dev/null
grep -F 'flush()' "$worker" >/dev/null

if [[ -n ${LIBTORCH_ROOT:-} ]]; then
  "${CXX:-g++}" -std=c++17 -fsyntax-only \
    -I"$LIBTORCH_ROOT/include" \
    -I"$LIBTORCH_ROOT/include/torch/csrc/api/include" "$worker"
fi
