#!/usr/bin/env bash
# Build from staged, checksum-pinned native artifacts; does not download anything.
set -euo pipefail

: "${CT2_ARCHIVE:?path to CTranslate2 v4.7.1 source tarball}"
: "${CT2_LIB:?path to the pinned libctranslate2-5a650b64.so.4.7.1}"
: "${CUDNN_LIB_DIR:?path to CUDA 12 cuDNN 9 library directory}"
: "${CUBLAS_LIB_DIR:?path to CUDA 12 cuBLAS library directory}"

here=$(cd -- "$(dirname -- "$0")" && pwd)
build="$here/../../target/native-whisper"
if [[ -n ${SILERO_MODEL:-}${ORT_HEADER:-}${ORT_WHEEL:-} ]]; then
  : "${SILERO_MODEL:?path to the pinned Faster-Whisper v1.2.1 silero_vad_v6.onnx}"
  : "${ORT_HEADER:?path to the ONNX Runtime 1.22.0 C API header}"
  : "${ORT_WHEEL:?path to the pinned ONNX Runtime GPU 1.22.0 x86-64 wheel}"
  build="$build-vad"
fi
mkdir -p "$build"
export TMPDIR="$build"
ct2_lib=$(realpath "$CT2_LIB")
cudnn=$(realpath "$CUDNN_LIB_DIR")
cublas=$(realpath "$CUBLAS_LIB_DIR")
printf '%s  %s\n' \
  64beb499c1e33500a691dfbe10cc5def7b914413c7f7c2830b0e0d8d544a9f7e "$CT2_ARCHIVE" \
  f67d1930f3f832e7530b3d8c8bb18fcadf9ae7e5f68032a1f4efc5b5acedb56c "$ct2_lib" |
  sha256sum --check --strict
tar -xzf "$CT2_ARCHIVE" -C "$build"

export LD_LIBRARY_PATH="$(dirname "$ct2_lib"):$cudnn:$cublas"
flags=()
libraries=()
if [[ -n ${SILERO_MODEL:-} ]]; then
  mkdir -p "$build/ort"
  cp -- "$ORT_HEADER" "$build/ort/onnxruntime_c_api.h"
  cp -- "$SILERO_MODEL" "$build/ort/silero_vad_v6.onnx"
  printf '%s  %s\n' \
    4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2 "$build/ort/silero_vad_v6.onnx" \
    d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae "$build/ort/onnxruntime_c_api.h" \
    d30c1512f22b1f01bacb4f177d49cbefd23e0f4bef56066f1282992d133e6ff8 "$ORT_WHEEL" |
    sha256sum --check --strict
  xxd -i -n silero_graph "$build/ort/silero_vad_v6.onnx" > "$build/ort/silero_graph.inc"
  unzip -jo "$ORT_WHEEL" \
    'onnxruntime/capi/libonnxruntime.so.1.22.0' \
    'onnxruntime/capi/libonnxruntime_providers_shared.so' \
    'onnxruntime/capi/libonnxruntime_providers_cuda.so' -d "$build/ort"
  ln -sfn libonnxruntime.so.1.22.0 "$build/ort/libonnxruntime.so.1"
  flags=(-DWITH_SILERO_VAD -isystem "$build/ort")
  libraries=("$build/ort/libonnxruntime.so.1.22.0" '-Wl,-rpath,$ORIGIN/ort')
fi
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra \
  -isystem "$build/CTranslate2-4.7.1/include" "${flags[@]}" \
  "$here/worker.cc" "$ct2_lib" "${libraries[@]}" \
  -Wl,-rpath-link,"$cudnn:$cublas" -pthread -lz -o "$build/whisper-worker"
deps=$(ldd "$build/whisper-worker")
if [[ -n ${SILERO_MODEL:-} ]]; then
  deps+=$'\n'$(ldd "$build/ort/libonnxruntime_providers_cuda.so")
fi
printf '%s\n' "$deps"
if grep -Eq 'not found|libpython' <<<"$deps"; then
  echo 'Refusing unresolved or Python-linked executable.' >&2
  exit 1
fi
printf 'Worker: %s\n' "$(realpath "$build/whisper-worker")"
printf 'Set LD_LIBRARY_PATH to %s\n' "$LD_LIBRARY_PATH"
