#!/usr/bin/env bash
# Run with a Python environment containing export-requirements.txt.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
sources=$(realpath -- "${1:?provide the staged license directory}")
output=$(realpath -m -- "${2:?provide a new output directory}")
python="${KOKORO_EXPORT_PYTHON:-$here/../../../../.venv/bin/python}"
[[ ! -e "$output" && ! -L "$output" ]]
stage="$output.stage"
mkdir -- "$stage"
trap 'rm -r -- "$stage"' EXIT
"$python" "$here/export-data.py" "$stage/assets" \
  "$sources/JIEBA-LICENSE" "$sources/IPA-LICENSE" \
  "$sources/PINYIN-DATA-LICENSE" "$sources/PHRASE-DATA-LICENSE"
(
  cd -- "$stage/assets"
  sha256sum -c "$here/data.sha256"
)
mv -T -- "$stage/assets" "$output"
