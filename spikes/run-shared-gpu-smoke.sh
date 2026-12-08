#!/usr/bin/env bash
# Run after the individual Kokoro and Whisper probes have been built.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
: "${WHISPER_LIBRARY_PATH:?set paths to CT2, cuDNN, and cuBLAS for the Whisper probe}"
scratch="$PWD/spikes/kokoro/.scratch"
ct2="$PWD/spikes/whisper/.work/smoke"
model="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478"
gpu=${GPU_INDEX:-0}
[[ -x "$ct2" && -x "$scratch/libtorch-prototype" && -r "$model/model.bin" ]]
whisper_deps=$(LD_LIBRARY_PATH="$WHISPER_LIBRARY_PATH" ldd "$ct2")
kokoro_deps=$(ldd "$scratch/libtorch-prototype")
if grep -Eq 'not found|libpython' <<<"$whisper_deps"$'\n'"$kokoro_deps"; then
  echo 'Refusing inference with unresolved libraries or a Python dependency.' >&2
  exit 1
fi

exec 9<.
flock -n 9 || { echo 'GPU qualification lock is busy.' >&2; exit 1; }
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
IFS=', ' read -r before free < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits)
if [[ -n "$apps" || ! "$free" =~ ^[0-9]+$ ]] || (( free < 6500 )); then
  echo "Need at least 6500 MiB free and no active compute processes; found ${free:-unknown} MiB and PIDs: $apps" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$uuid"
samples=$(mktemp)
cleanup() {
  if [[ -n ${whisper_pid:-} ]]; then
    kill "$whisper_pid" 2>/dev/null || true
    wait "$whisper_pid" 2>/dev/null || true
  fi
  if [[ -n ${sampler_pid:-} ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  rm -f -- "$samples"
}
trap cleanup EXIT
nvidia-smi -i "$gpu" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits -lms 100 > "$samples" &
sampler_pid=$!
coproc WHISPER {
  WHISPER_SMOKE_HOLD=1 LD_LIBRARY_PATH="$WHISPER_LIBRARY_PATH" exec timeout 60 "$ct2" "$model" 1
}
whisper_pid=$WHISPER_PID
exec {whisper_input}>&"${WHISPER[1]}" {whisper_output}<&"${WHISPER[0]}"
until [[ ${line:-} == resident ]]; do
  if ! IFS= read -r -t 45 -u "$whisper_output" line; then
    echo 'Whisper did not complete inference and remain resident.' >&2
    exit 1
  fi
  printf 'Whisper: %s\n' "$line"
done
timeout 30 "$scratch/libtorch-prototype" "$scratch/kokoro-trace.pt" \
  "$scratch/af_heart.bin" "$scratch/shared-gpu.pcm"
printf '\n' >&"$whisper_input"
wait "$whisper_pid"
unset whisper_pid
kill "$sampler_pid"
wait "$sampler_pid" || true
unset sampler_pid
awk -F, -v before="$before" '
  NF == 2 && $1 ~ /^[0-9]+$/ && $2 ~ /^ *[0-9]+$/ {
    if (!count++ || $2 < min) min = $2 + 0
    if ($1 > peak) peak = $1 + 0
  }
  END {
    if (!count) exit 1
    printf "GPU memory: %d MiB used before, %d MiB peak used, %d MiB minimum free (%d samples)\n",
           before, peak, min, count
  }' "$samples"
