#!/usr/bin/env bash
# Smoke only: needs the pinned offline Kokoro snapshot and .scratch/af_heart.bin.
# Python is used to export the graph, never by the native executable.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
here="$PWD/spikes/kokoro"
scratch="$here/.scratch"
python="${KOKORO_EXPORT_PYTHON:-$PWD/.venv/bin/python}"
torch="${LIBTORCH_ROOT:-$PWD/.venv/lib/python3.11/site-packages/torch}"
voice="$scratch/af_heart.bin"
graph="$scratch/kokoro-trace.pt"
probe="$scratch/libtorch-prototype"
out="$scratch/libtorch-smoke.pcm"
printf '%s  %s\n' d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b "$voice" | sha256sum -c -
"${CXX:-g++}" -std=c++17 -O1 -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
  "$here/libtorch-prototype.cc" -L"$torch/lib" -Wl,-rpath,"$torch/lib" \
  -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -o "$probe"
deps=$(ldd "$probe")
if grep -Eq 'libpython|not found' <<<"$deps"; then
  printf '%s\n' "$deps" >&2
  exit 1
fi

exec 9<.
flock -n 9 || { echo 'GPU qualification lock is busy.' >&2; exit 1; }
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free_mib >= 3072 )) || { echo "Only $free_mib MiB free; refusing CUDA run." >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=0
HF_HUB_OFFLINE=1 timeout 60 "$python" "$here/export-libtorch-prototype.py" "$graph"
timeout 45 "$probe" "$graph" "$voice" "$out"
ffprobe -v error -f s16le -sample_rate 24000 -ch_layout mono \
  -show_entries format=duration -of default=noprint_wrappers=1 "$out"
