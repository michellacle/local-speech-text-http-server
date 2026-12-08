#!/usr/bin/env bash
# Local preview provisioning only. It does not download models or start a service.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
root=$PWD
assets=$(realpath -m -- "${1:?provide the preview asset directory}")
python="${KOKORO_EXPORT_PYTHON:-$root/.venv/bin/python}"
export LIBTORCH_ROOT="${LIBTORCH_ROOT:-$root/.venv/lib/python3.11/site-packages/torch}"
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
repo="$hub/models--hexgrad--Kokoro-82M"
revision=f3ff3571791e39611d31c381e3a41a3af07b4987
test "$(cat "$repo/refs/main")" = "$revision"
snapshot="$repo/snapshots/$revision"
tokenizer="$root/spikes/kokoro/.scratch/tokenizer.json"
sha256sum -c <<HASHES
5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f  $snapshot/config.json
496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4  $snapshot/kokoro-v1_0.pth
6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3  $snapshot/voices/af_alloy.pt
77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34  $tokenizer
HASHES
mkdir -p "$assets"
bash rust-service/native/kokoro/build.sh "$assets/kokoro-worker"
"$python" rust-service/native/kokoro/export-voice.py "$snapshot/voices/af_alloy.pt" "$assets/af_alloy.bin"
HF_HUB_CACHE="$hub" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  flock -n . timeout 90 "$python" spikes/kokoro/export-libtorch-prototype.py "$assets/kokoro-trace.pt"
cp -- "$tokenizer" "$assets/tokenizer.json"
