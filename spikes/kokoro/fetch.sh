#!/usr/bin/env bash
# Provisioning only; no network access is needed by run.sh.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p .scratch
cd .scratch
exec 9<.
flock -n 9 || { echo 'Another Kokoro asset fetch is running.' >&2; exit 1; }
base=https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231
fetch() {
    local url=$1 file=$2 digest=$3
    if [[ -f "$file" ]]; then
        printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
        return
    fi
    if [[ -f "$file.partial" ]] && printf '%s  %s\n' "$digest" "$file.partial" | sha256sum -c --status -; then
        mv -- "$file.partial" "$file"
        return
    fi
    curl -fsSL --continue-at - --connect-timeout 15 --max-time "${FETCH_SECONDS:-1800}" "$url" -o "$file.partial"
    if ! printf '%s  %s\n' "$digest" "$file.partial" | sha256sum -c -; then
        echo "Checksum mismatch: remove $PWD/$file.partial before retrying." >&2
        return 1
    fi
    mv -- "$file.partial" "$file"
}
fetch https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/include/onnxruntime/core/session/onnxruntime_c_api.h ort.h d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae
fetch "$base/tokenizer.json" tokenizer.json 77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34
fetch "$base/voices/af_heart.bin" af_heart.bin d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b
fetch "$base/onnx/model_fp16.onnx" model_fp16.onnx ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a
fetch https://files.pythonhosted.org/packages/4a/10/cd3e7e289f7b46eb93e38b5c90139f735bf1ea7f03d4b17ceb0e998e5bb6/onnxruntime_gpu-1.22.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl ort-full.whl d30c1512f22b1f01bacb4f177d49cbefd23e0f4bef56066f1282992d133e6ff8
