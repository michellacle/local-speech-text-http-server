#!/usr/bin/env bash
# Stage a local preview from trusted, already provisioned build outputs.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  printf 'Usage: %s NEW_DIRECTORY SERVICE_BINARY KOKORO_ASSET_DIRECTORY\n' "$0" >&2
  exit 2
fi
out=$1
server=$2
kokoro=$3
: "${TTS_SST_WHISPER_WORKER:?set to the built Whisper worker}"
: "${TTS_SST_WHISPER_MODEL:?set to the verified Whisper snapshot}"
whisper_dir=$(dirname -- "$(realpath -- "$TTS_SST_WHISPER_WORKER")")
here=$(cd -- "$(dirname -- "$0")" && pwd)

binaries=("$server" "$kokoro/kokoro-worker" "$TTS_SST_WHISPER_WORKER")
if [[ -f $kokoro/jf_alpha.bin ]]; then
  binaries+=("$kokoro/japanese/japanese-trace")
  test -s "$kokoro/japanese/unidic/sys.dic" && \
    test -s "$kokoro/japanese/tables/cutlet-kana.tsv" && \
    test -s "$kokoro/japanese/tables/ja_words.txt" || {
      printf 'Missing dictionary or tables for the Japanese voice.\n' >&2
      exit 1
    }
fi
if [[ -f $kokoro/zf_xiaobei.bin ]]; then
  binaries+=("$kokoro/mandarin/kokoro-mandarin")
  (cd "$kokoro/mandarin/data" && sha256sum --check --strict \
    "$here/../rust-service/native/kokoro/mandarin/data.sha256")
fi
for binary in "${binaries[@]}"; do
  if [[ ! -f $binary || ! -x $binary ]]; then
    printf 'Not an executable file: %s\n' "$binary" >&2
    exit 1
  fi
  dependencies=$(ldd "$binary")
  if grep -Eq 'not found|libpython' <<<"$dependencies"; then
    printf 'Cannot stage %s: unresolved or Python-linked libraries\n%s\n' "$binary" "$dependencies" >&2
    exit 1
  fi
done
for asset in kokoro-trace.pt tokenizer.json af_alloy.bin; do
  test -s "$kokoro/$asset" || { printf 'Missing asset: %s\n' "$kokoro/$asset" >&2; exit 1; }
done
bash "$here/../rust-service/native/whisper/verify-model.sh" "$TTS_SST_WHISPER_MODEL"

umask 077
mkdir -- "$out"
mkdir -- "$out/kokoro" "$out/whisper"
install -m 700 -- "$server" "$out/tts-sst-rust"
install -m 700 -- "$kokoro/kokoro-worker" "$out/kokoro/kokoro-worker"
install -m 700 -- "$TTS_SST_WHISPER_WORKER" "$out/whisper/whisper-worker"
install -m 600 -- "$kokoro/kokoro-trace.pt" "$kokoro/tokenizer.json" "$kokoro/"*.bin "$out/kokoro/"
if [[ -f $kokoro/jf_alpha.bin ]]; then
  mkdir -- "$out/kokoro/japanese"
  install -m 700 -- "$kokoro/japanese/japanese-trace" "$out/kokoro/japanese/"
  for asset in unidic tables; do
    ln -s -- "$(realpath -- "$kokoro/japanese/$asset")" "$out/kokoro/japanese/$asset"
  done
fi
if [[ -f $kokoro/zf_xiaobei.bin ]]; then
  mkdir -- "$out/kokoro/mandarin"
  install -m 700 -- "$kokoro/mandarin/kokoro-mandarin" "$out/kokoro/mandarin/"
  ln -s -- "$(realpath -- "$kokoro/mandarin/data")" "$out/kokoro/mandarin/data"
fi
if [[ -f $whisper_dir/ort/libonnxruntime.so.1.22.0 ]]; then
  mkdir -- "$out/whisper/ort"
  install -m 600 -- \
    "$whisper_dir/ort/libonnxruntime.so.1.22.0" \
    "$whisper_dir/ort/libonnxruntime_providers_shared.so" \
    "$whisper_dir/ort/libonnxruntime_providers_cuda.so" "$out/whisper/ort/"
  ln -s -- libonnxruntime.so.1.22.0 "$out/whisper/ort/libonnxruntime.so.1"
fi
ln -s -- "$(realpath -- "$TTS_SST_WHISPER_MODEL")" "$out/whisper/model"
install -m 700 -- "$here/run-rust-preview.sh" "$out/run"
printf 'Staged local preview in %s. Launch with %s/run using the worker library environment.\n' "$out" "$out"
