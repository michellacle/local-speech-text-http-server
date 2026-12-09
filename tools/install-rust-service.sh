#!/usr/bin/env bash
# Install the already-built Rust preview alongside the Python service.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
ASSETS=${1:-/home/gpus/rust-tts-assets}
WHISPER_MODEL=${TTS_SST_WHISPER_MODEL_ASSET:-$ASSETS/whisper/model}
INSTALL_DIR=/opt/tts_sst_rust
SERVICE=tts_sst_rust
HEALTH_URL=${TTS_SST_RUST_HEALTH_URL:-http://127.0.0.1:18881/v1/models}

[[ $EUID -eq 0 ]] || { echo "Run as root: sudo bash $0 [asset-directory]" >&2; exit 1; }
command -v espeak-ng >/dev/null || { echo "Missing system dependency: espeak-ng" >&2; exit 1; }
[[ -x "$ROOT/rust-service/target/release/tts-sst-rust" ]] || {
  echo "Missing release binary; run cargo build --locked --release --manifest-path rust-service/Cargo.toml" >&2
  exit 1
}
for required in \
  "$ASSETS/kokoro-worker" \
  "$ASSETS/kokoro-trace.pt" \
  "$ASSETS/tokenizer.json" \
  "$ASSETS/af_alloy.bin" \
  "$ASSETS/whisper/whisper-worker" \
  "$WHISPER_MODEL"; do
  [[ -e $required ]] || { echo "Missing Rust asset: $required" >&2; exit 1; }
done

install -d -o tts_sst -g tts_sst -m 0750 "$INSTALL_DIR"
install -d -o tts_sst -g tts_sst -m 0750 "$INSTALL_DIR/kokoro" "$INSTALL_DIR/whisper" "$INSTALL_DIR/whisper/lib"
install -o tts_sst -g tts_sst -m 0750 "$ROOT/rust-service/target/release/tts-sst-rust" "$INSTALL_DIR/tts-sst-rust"
install -o tts_sst -g tts_sst -m 0750 "$ASSETS/kokoro-worker" "$INSTALL_DIR/kokoro/kokoro-worker"
install -o tts_sst -g tts_sst -m 0600 "$ASSETS/kokoro-trace.pt" "$ASSETS/tokenizer.json" "$ASSETS/"*.bin "$INSTALL_DIR/kokoro/"
install -o tts_sst -g tts_sst -m 0750 "$ASSETS/whisper/whisper-worker" "$INSTALL_DIR/whisper/whisper-worker"
ln -sfn "$(realpath -- "$WHISPER_MODEL")" "$INSTALL_DIR/whisper/model"
install -o tts_sst -g tts_sst -m 0640 "$ASSETS/whisper/lib/"* "$INSTALL_DIR/whisper/lib/"
chown -R tts_sst:tts_sst "$INSTALL_DIR"
install -o root -g root -m 0644 "$ROOT/tts-sst-rust.service" "/etc/systemd/system/$SERVICE.service"
systemctl daemon-reload
systemctl enable "$SERVICE"
systemctl restart "$SERVICE"

for _ in $(seq 1 30); do
  if curl -fsS "$HEALTH_URL" >/dev/null; then
    echo "Rust service is serving via $HEALTH_URL"
    exit 0
  fi
  sleep 1
done
systemctl status "$SERVICE" --no-pager || true
exit 1
