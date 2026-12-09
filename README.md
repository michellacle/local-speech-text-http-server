# local speech-text API server

> **Alpha Release** — This project is under active development. APIs and configuration may change between versions.

An OpenAI-compatible Text-to-Speech and Speech-to-Text server for local AI inference. Drop-in replacement for OpenAI's `/v1/audio/speech` and `/v1/audio/transcriptions` endpoints, powered by [Kokoro](https://github.com/hexgrad/kokoro) (TTS) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (STT) running on GPU.

Built for use with [OpenClaw](https://github.com/OpenClaw).

## Rust migration

See [the migration battle plan](RUST-MIGRATION.md). Python is still the service
implementation. The offline smoke runner uses Node.js 22+ (development only):

```bash
node --test tests/replay.test.mjs
node tools/replay.mjs http://127.0.0.1:8880 http://127.0.0.1:8880
```

Run the second command against a healthy CUDA-backed Python server first, then
replace the second URL with a candidate URL. The runner sends model and voice discovery,
silent transcription, WAV synthesis, and a blank-input failure. It reports JSON
and HTTP differences and checks that synthesis returns a nonempty 24 kHz
mono PCM16 WAV; it does not certify model quality or measure performance. Exit
codes: `0` for passed smoke checks, `1` for failed checks or differences, `2` for
usage, transport, or parsing failures.

The Rust preview exposes all eight routes. Native inference is opt-in and is
not yet a drop-in replacement. Discovery can be compared without models loaded:

```bash
cargo run --locked --manifest-path rust-service/Cargo.toml
node tools/replay.mjs http://127.0.0.1:8880 http://127.0.0.1:18881 --case models
node tools/replay.mjs http://127.0.0.1:8880 http://127.0.0.1:18881 --case voices
```

To enable native speech on the local CUDA qualification machine after staging
the [reference assets](RUST-MIGRATION.md#reproducing-the-python-smoke-baseline)
and the [pinned tokenizer](spikes/kokoro/fetch.sh):

```bash
assets="$PWD/spikes/kokoro/.scratch/preview-assets"
bash rust-service/native/kokoro/provision-preview.sh "$assets"
TTS_SST_KOKORO_WORKER="$assets/kokoro-worker" \
TTS_SST_KOKORO_GRAPH="$assets/kokoro-trace.pt" \
TTS_SST_KOKORO_VOICES="$assets" \
TTS_SST_KOKORO_TOKENIZER="$assets/tokenizer.json" \
cargo run --locked --manifest-path rust-service/Cargo.toml
```

The provisioning step uses Python to export the pinned model and default
`alloy` voice; the running preview uses Rust, LibTorch CUDA, eSpeak NG, and
FFmpeg without launching Python. The Kokoro and Whisper native workers are
persistent server processes: the first request pays model startup cost, while
later requests reuse the resident CUDA model. Run the replay `--case tts-wav` against it.
All six audio formats are implemented. The preview synthesizes long requests
in chunks, up to the 4,096-character request limit. English is available with
provisioned English voices. To enable the optional Spanish (`ef_dora`), French
(`ff_siwis`), Hindi (`hf_alpha`), Italian (`if_sara`), or Brazilian
Portuguese (`pf_dora`) voices, follow the
[Kokoro provisioning instructions](rust-service/native/kokoro/USAGE.txt).
The optional Japanese (`jf_alpha`) and Mandarin (`zf_xiaobei`) voices support
bounded single-window requests. See [Japanese provisioning](rust-service/native/kokoro/JAPANESE-USAGE.txt)
and [Mandarin provisioning](rust-service/native/kokoro/USAGE.txt).
Neither frontend is a full replacement for Misaki.
The preview binds to loopback port 18881 by default (`TTS_SST_RUST_ADDR`
overrides it). `/health` intentionally returns HTTP 503 for this unqualified
preview, even when its CUDA kernel probe passes. Keep clients on Python.

For transcription, build the pinned [CTranslate2 worker](rust-service/native/whisper/build.sh)
using the [native library versions](spikes/whisper/FINDINGS.txt). Run
[verify-model.sh](rust-service/native/whisper/verify-model.sh) on the model,
set `TTS_SST_WHISPER_WORKER` and `TTS_SST_WHISPER_MODEL` to the executable and
verified local `large-v3` snapshot, and expose the worker's native libraries
through `LD_LIBRARY_PATH`. The preview accepts explicit language codes from
the pinned model and handles up to 120 seconds of audio. It rejects long
uploads when it cannot find a safe window boundary rather than returning
partial text. The optional [Silero-enabled build](rust-service/native/whisper/USAGE.txt)
runs the pinned Faster-Whisper VAD model on CUDA with filtering enabled by
default. Set `STT_BEAM_SIZE` to 1–5 (default: 1) and optionally enable
`STT_CONDITION_ON_PREVIOUS_TEXT=true` for multi-window decoding. Sampling
fallback is bounded; full Faster-Whisper decoding parity is not established.

To stage a local runnable copy, set the Whisper variables and loader path as
above, then run:

```bash
cargo build --locked --manifest-path rust-service/Cargo.toml
bash tools/stage-rust-preview.sh rust-service/target/local-preview \
  rust-service/target/debug/tts-sst-rust "$assets"
rust-service/target/local-preview/run
```

Use a fresh destination directory. This is a host-local preview, not a portable
or systemd package: keep the verified Whisper snapshot, any provisioned
Japanese and Mandarin frontend data, native libraries, and system audio tools
available. Staging runs no model inference and leaves the Python deployment
untouched.

On this 8 GiB GPU, capture the Python response first, stop the reference to
release VRAM, then run the Rust candidate alone:

```bash
node tools/replay.mjs --capture http://127.0.0.1:8880 baseline.json
# Stop the qualification instance of Python and start Rust with both workers configured.
node tools/replay.mjs --compare http://127.0.0.1:18881 baseline.json
```

To rerun the six checked-in Python characterization cases without recapturing
a baseline, run these commands against the isolated Python reference and then
against the Rust preview. Set `url` to the service under test; on a shared GPU,
stop the first instance before starting the second.

```bash
url=http://127.0.0.1:18881
fixtures=tests/fixtures/replay
node tools/replay.mjs --compare "$url" "$fixtures/python-core.json"
node tools/replay.mjs --compare "$url" "$fixtures/python-stt.json" \
  --stt-wav "$fixtures/synthetic-en.wav"
```

Use `--stt-wav FILE` on both commands to replay a specific WAV instead of the
default cases. Add `--stt-language es` for explicit Spanish or
`--stt-language auto` to omit the language field; the default is `en`.
For a custom synthesis request, use `--tts-json FILE` on both commands.
The file is sent unchanged and must specify nonempty `input` and
`"response_format": "wav"`; set `voice` and `speed` as needed.
The replay reports word edits relative to Python, ignoring case and standalone
punctuation for that metric. The exact JSON comparison still controls the exit
code. This metric is not an error rate against a human transcript. Snapshots
can contain transcripts; keep new captures out of version control unless
the input and output are approved for sharing. The checked-in audio is a
synthetic pangram generated by the pinned Python TTS service.

## Features

- **OpenAI API compatible** — works with any client that targets the OpenAI audio endpoints
- **Text-to-Speech** via Kokoro with 50+ voices across 9 languages
- **Speech-to-Text** via faster-whisper (Whisper large-v3) with automatic language detection
- **GPU accelerated** — both TTS and STT run on CUDA
- **Multiple output formats** — MP3, WAV, FLAC, Opus, AAC, PCM

## Supported Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Home page with status, logs, and GPU info |
| `/v1/audio/speech` | POST | Generate speech from text |
| `/v1/audio/transcriptions` | POST | Transcribe audio to text |
| `/v1/audio/voices` | GET | List available voices |
| `/v1/models` | GET | List available models |
| `/health` | GET | Health check |
| `/api/logs` | GET | Last 100 log lines (JSON) |
| `/api/metrics` | GET | 72-hour rolling TTS/STT performance summary (JSON) |
| `/metrics` | GET | Prometheus-compatible 72-hour rolling metrics |
| `/api/nvidia-smi` | GET | GPU status (JSON) |

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support
- ~4 GB VRAM (Kokoro + Whisper large-v3 in float16)

## Installation

```bash
git clone https://github.com/michel-dance/cacique_tts_sst
cd tts-server
pip install -r requirements.txt
```

## Usage

```bash
python server.py
```

The server starts on `http://0.0.0.0:8880`.

### TTS Example

```bash
curl -X POST http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from OpenClaw!", "voice": "alloy"}' \
  -o speech.mp3
```

### STT Example

```bash
curl -X POST http://localhost:8880/v1/audio/transcriptions \
  -F file=@recording.wav \
  -F model=whisper-1
```

## Systemd Service (Ubuntu)

Use `install.sh` to install the server as a system daemon. Run from the repository root:

```bash
sudo bash install.sh
```

This installs the server to `/opt/tts_sst`, creates a dedicated service user, sets up a Python virtual environment, and registers a `tts_sst` systemd service.

### Managing the Service

```bash
# Start the service
sudo systemctl start tts_sst

# Stop the service
sudo systemctl stop tts_sst

# Restart the service (after config/code changes)
sudo systemctl restart tts_sst

# Enable auto-start on boot
sudo systemctl enable tts_sst

# Disable auto-start on boot
sudo systemctl disable tts_sst

# Check service status
sudo systemctl status tts_sst

# View live logs
sudo journalctl -u tts_sst -f

# View recent logs
sudo journalctl -u tts_sst -e --no-pager
```

### Reinstalling After Code Changes

If you modify `server.py` or `requirements.txt`, re-run the installer to update the deployed files:

```bash
sudo bash install.sh
```

Then restart the service to pick up the changes:

```bash
sudo systemctl restart tts_sst
```

## Voice Mapping

Standard OpenAI voice names are mapped to Kokoro voices:

| OpenAI Voice | Kokoro Voice |
|---|---|
| alloy | af_alloy |
| echo | am_echo |
| fable | bm_fable |
| nova | af_nova |
| onyx | am_onyx |
| shimmer | af_sky |

You can also use any Kokoro voice name directly (e.g. `af_heart`, `am_adam`). See `/v1/audio/voices` for the full list.

## Supported Languages

American English, British English, Spanish, French, Hindi, Italian, Japanese, Portuguese, Mandarin Chinese.

## License

Alpha software — released by OpenClaw for local AI inference use.
