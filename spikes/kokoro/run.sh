#!/usr/bin/env bash
# Qualification run only: fetch/provision assets first, then run offline.
set -euo pipefail
cd -- "$(dirname -- "$0")"
scratch="$PWD/.scratch"
cd "$scratch"
sha256sum -c <<'HASHES'
d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae  ort.h
77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34  tokenizer.json
d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b  af_heart.bin
ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a  model_fp16.onnx
d30c1512f22b1f01bacb4f177d49cbefd23e0f4bef56066f1282992d133e6ff8  ort-full.whl
HASHES
mkdir -p ort
unzip -jo ort-full.whl \
    'onnxruntime/capi/libonnxruntime.so.1.22.0' \
    'onnxruntime/capi/libonnxruntime_providers_shared.so' \
    'onnxruntime/capi/libonnxruntime_providers_cuda.so' -d ort
TMPDIR="$scratch" cc -std=c11 -Wall -Wextra -Werror -O2 -I. ../probe.c -ldl -lm -o probe
token_ids=$(node ../frontend.mjs demo tokenizer.json)
read -r -a ids <<< "$token_ids"
export CUDA_VISIBLE_DEVICES=0
exec 9<../../..
flock -n 9 || { echo 'GPU qualification lock is busy' >&2; exit 1; }
free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free_mib >= 3072 )) || { echo "Only $free_mib MiB free; refusing CUDA run" >&2; exit 1; }
nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,memory.free --format=csv
# In a second terminal, sample physical VRAM or use nvidia-smi dmon.
timeout 45s ./probe "$scratch/ort/libonnxruntime.so.1.22.0" model_fp16.onnx \
    af_heart.bin "${WAV_OUT:-smoke.wav}" "${SPEED:-1}" "${ids[@]}"
