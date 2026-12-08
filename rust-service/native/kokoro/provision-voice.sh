#!/usr/bin/env bash
# Add one pinned voice; no GPU or graph export.
set -euo pipefail
assets=$(realpath -m -- "${1:?provide the preview asset directory}")
voice=${2:?provide a voice name}
source=${3:-}
case "$voice" in
  ef_dora)
    source_hash=d9d69b0f8a2b87a345f269d89639f89dfbd1a6c9da0c498ae36dd34afcf35530
    bin_hash=f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532 ;;
  ff_siwis)
    source_hash=8073bf2d2c4b9543a90f2f0fd2144de4ed157e2d4b79ddeb0d5123066171fbc9
    bin_hash=a35f5675ad08948e326ae75fd0ea16ba5d0042e4f76b5f3d1df77d0a48c54861 ;;
  hf_alpha)
    source_hash=06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044
    bin_hash=040be6a4425411cc01fda5fd06693c76bfa78572632852bc8cda9c99232ffb56 ;;
  if_sara)
    source_hash=6c0b253b955fe32f1a1a86006aebe83d050ea95afd0e7be15182f087deedbf55
    bin_hash=409b69248798fcdc2542330c76953d230710f19b057e59cb82fdc3c4cf71265c ;;
  jf_alpha)
    source_hash=1bf4c9dc69e45ee46183b071f4db766349aac5592acbcfeaf051018048a5d787
    bin_hash=56b479360aad9f367aeb8cef908f9201cf48b4555e488c5f4590c9dfcd978bb6 ;;
  pf_dora)
    source_hash=07e4ff987c5d5a8c3995efd15cc4f0db7c4c15e881b198d8ab7f67ecf51f5eb7
    bin_hash=3da7b5b2d91847ebf5646f57631af6ececae3c29a89cd300f06edf9aa6cfe9ee ;;
  zf_xiaobei)
    source_hash=9b76be63dab4f4f96962030acc0126a9aee9728608fbbe115e2b58a2bd504df6
    bin_hash=5dde6e1c9c4f12c8b327bc29c0cee361a23b52b952c04636858ba637ec66e640 ;;
  *) printf 'Unknown pinned voice: %s\n' "$voice" >&2; exit 2 ;;
esac
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../../.." && pwd)
python="${KOKORO_EXPORT_PYTHON:-$root/.venv/bin/python}"
revision=f3ff3571791e39611d31c381e3a41a3af07b4987
mkdir -p -- "$assets"
stage="$assets/.$voice-stage"
mkdir -- "$stage"
trap 'rm -f -- "$stage/$voice.pt" "$stage/$voice.bin"; rmdir -- "$stage"' EXIT
if [[ -n "$source" ]]; then
  cp -- "$source" "$stage/$voice.pt"
else
  curl --fail --location --silent --show-error --retry 2 --max-time 60 \
    "https://huggingface.co/hexgrad/Kokoro-82M/resolve/$revision/voices/$voice.pt" \
    -o "$stage/$voice.pt"
fi
printf '%s  %s\n' "$source_hash" "$stage/$voice.pt" | sha256sum -c -
"$python" "$here/export-voice.py" "$stage/$voice.pt" "$stage/$voice.bin"
printf '%s  %s\n' "$bin_hash" "$stage/$voice.bin" | sha256sum -c -
mv -- "$stage/$voice.bin" "$assets/$voice.bin"
