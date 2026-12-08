#!/usr/bin/env bash
# Throwaway probe. Run from repo root:
# CT2_SOURCE=... CT2_LIB=... CUDNN_LIB_DIR=... bash spikes/whisper/run-smoke.sh
# Use headers from the same CT2 release as the shared library; see FINDINGS.txt.
# Build shared CT2 with WITH_CUDA=ON WITH_CUDNN=ON WITH_MKL=OFF OPENMP_RUNTIME=COMP.
# Set CUDA_ARCH_LIST for the target (8.9 for this laptop); with CUDA 12.0 use g++-12.
# Set CUDNN_INCLUDE_DIR and CUDNN_LIBRARIES in CMake for an unpacked cuDNN SDK.
# CT2_LIB is the path to the exact matching libctranslate2.so.
# Default model is the immutable cached multilingual base snapshot, not large-v3.
# Set WHISPER_MODEL=large-v3 to use the pinned large-v3 snapshot instead.
# Optionally set GPU_INDEX, BEAM (1..5) and pass a raw n_mels x 3000 float32 file.
set -euo pipefail

: "${CT2_SOURCE:?set path to the pinned CTranslate2 source checkout}"
: "${CT2_LIB:?set path to the pinned native libctranslate2.so}"
: "${CUDNN_LIB_DIR:?set path to the cuDNN 9 library directory}"
here=$(dirname "$0")
work="$here/.work"
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
case ${WHISPER_MODEL:-base} in
  base) model="$hub/models--Systran--faster-whisper-base/snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66" ;;
  large-v3) model="$hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478" ;;
  *) echo 'WHISPER_MODEL must be base or large-v3.' >&2; exit 2 ;;
esac
gpu=${GPU_INDEX:-0}
[[ -r "$model/model.bin" && -r "$model/config.json" ]] || {
  echo "Pinned snapshot is not cached at $model; no model will be downloaded." >&2
  exit 1
}

mkdir -p "$work"
export TMPDIR="$(realpath "$work")"
export LD_LIBRARY_PATH="$(dirname "$(realpath "$CT2_LIB")"):$(realpath "$CUDNN_LIB_DIR")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${CXX:-c++}" -std=c++17 -I"$CT2_SOURCE/include" "$here/smoke.cc" "$CT2_LIB" \
  -Wl,-rpath-link,"$(realpath "$CUDNN_LIB_DIR")" -pthread -o "$work/smoke"
deps=$(ldd "$work/smoke")
printf '%s\n' "$deps"
if grep -Eq 'not found|libpython' <<<"$deps"; then
  echo 'Refusing unresolved or Python-linked executable.' >&2
  exit 1
fi

# Hold the shared repository lock across preflight and the CUDA process.
exec {gpu_lock}<"$here/../.."
if ! flock -n "$gpu_lock"; then
  echo 'Skipping GPU smoke: repository GPU lock is held or unavailable.' >&2
  exit 1
fi
query=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
IFS=', ' read -r uuid free util <<<"$query"
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ ! $uuid =~ ^GPU- || ! $free =~ ^[0-9]+$ || ! $util =~ ^[0-9]+$ ||
      -n $apps ]] || (( free < 3072 || util > 10 )); then
  echo "Skipping GPU smoke: $query; active compute PIDs: $apps" >&2
  exit 1
fi
echo "GPU smoke preflight: $query; no active compute PIDs"
CUDA_VISIBLE_DEVICES="$uuid" exec timeout 45 "$work/smoke" "$model" "${BEAM:-1}" "$@"
