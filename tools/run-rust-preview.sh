#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export TTS_SST_KOKORO_WORKER="$root/kokoro/kokoro-worker"
export TTS_SST_KOKORO_GRAPH="$root/kokoro/kokoro-trace.pt"
export TTS_SST_KOKORO_TOKENIZER="$root/kokoro/tokenizer.json"
export TTS_SST_KOKORO_VOICES="$root/kokoro"
export TTS_SST_WHISPER_WORKER="$root/whisper/whisper-worker"
export TTS_SST_WHISPER_MODEL="$root/whisper/model"
exec "$root/tts-sst-rust" "$@"
