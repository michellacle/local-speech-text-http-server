# TTS/STT Rust migration battle plan

## Objective and scope

Ship a Python-free Linux/NVIDIA CUDA service that replaces all eight current
endpoints: speech, transcription, voices, models, health, dashboard, logs, and
GPU diagnostics. Pinned native libraries and offline model conversion are
allowed; a Python interpreter or worker in the deployment is not. Keep GPU-only
inference and the pinned Python reference intact. Apple Silicon qualification is
out of scope for the first release.

The [rewrite field guide](https://thinksmart.life/research/posts/rust-mission-critical-rewrite-field-guide/)
recommends pinning the interface, running both implementations against identical
inputs, and migrating in reversible slices. [GitHub Scientist](https://github.com/github/scientist/blob/main/lib/scientist/experiment.rb#L219-L263)
illustrates comparing both paths while returning only the control result. Start
offline here; live shadowing is optional.

## Freeze and characterize Python

1. Record the baseline Git revision (reviewed at `cd49bdc`), exact Python
   packages, model and voice revisions or hashes, CUDA/driver versions, GPU,
   FFmpeg build, and effective configuration. Keep a runnable reference for
   replay and rollback.
2. Exercise the public HTTP seam first. Cover request defaults, validation,
   status codes, stable headers and response fields, voice/model discovery,
   working dashboard panels, logs, and GPU diagnostics. Include an OpenClaw
   smoke test.
3. Preserve observed quirks by default. For example, transcription returns
   ordinary JSON unless `response_format` is `verbose_json`. Record each
   approved exception with its reason and a regression test. Test dynamic
   diagnostics for shape and truthfulness, not identical live values.
4. Keep fast contract tests separate from real GPU qualification. Controlled
   GPU failures can test HTTP behavior but are not evidence of model parity.

## Replay and acceptance

Version cases with stable IDs, parameters, and fixture hashes. Send the same
JSON or multipart request to either service. Start with repeated Python vs.
Python runs to verify the comparator and measure normal variation. Build a
representative corpus and keep a holdout for qualification.

| Layer | Acceptance |
| --- | --- |
| HTTP and operations | Exact client-visible status codes, stable response fields, required headers and error shapes. Live backend names and telemetry must remain truthful. |
| STT | Compare to both human transcripts and Python. Report word or character error rates as appropriate by language and fixture type, language detection, silence and unwanted text, duration and `verbose_json` metadata. Keep raw diffs alongside normalized scores. |
| TTS | Decode all six output formats (MP3, WAV, FLAC, Opus, AAC, PCM), check integrity, duration, and clipping/silence. Smoke-test every advertised voice, and review pronunciation, intelligibility, and voice on a fixed listening set. Don't use compressed byte equality as the quality gate. |
| Performance | Benchmark independently on the same GPU with matched workload and cold/warm conditions. Measure startup, tail latency, throughput, peak VRAM, and concurrency. |

Include multilingual text and speech, accents and noise, silence, punctuation,
numbers, long and malformed requests, and boundary values. Agree quantitative
budgets from repeated Python measurements and client needs before promoting
Rust. Reports must show rejected cases, approved differences, and missing
coverage.

## Backend feasibility gates

Run one time-boxed spike per model before committing to production service design.
* **Kokoro:** prove Python-free CUDA inference with pinned model and voice assets,
  including text normalization, phonemization, voices, speed, and chunking.
* **Whisper:** evaluate native CTranslate2 with the existing `large-v3`
  CUDA/FP16 reference first. Verify decoding, VAD, beam size, conditioning,
  language detection, and metadata. Matching weights alone is not parity.

Run both without a Python interpreter or worker, check actual GPU placement,
and replay a representative subset. If either spike misses the agreed bar,
stop and review the trade-off. Do not quietly swap models, drop languages, add
CPU inference fallback, or relax acceptance thresholds.

## Implementation order

Keep the existing deployment usable after every slice:

1. Pin and smoke-test the Python deployment.
2. Add regression tests for request validation, defaults, and discovery.
3. Add speech, transcription, dashboard, and operational fixtures.
4. Add a backend-agnostic runner and Python-vs-Python comparison report.
5. Run the two isolated inference spikes and record go/no-go results.
6. Add a separate Rust service; move discovery and validation first.
7. Wire TTS with WAV/PCM, then FLAC and the compressed formats. Initially retain
   the FFmpeg process boundary used to avoid compressed-encoder crashes.
8. Wire STT multipart handling and both JSON response shapes.
9. Port health, logs, GPU diagnostics, and dashboard. Preserve observable GPU
   failure semantics without copying the unbounded stuck-probe-thread behavior.
10. Package Rust alongside Python. Verify Python-free cold startup with
    pre-provisioned assets, no runtime downloads, missing-GPU startup failure,
    bounded GPU/worker failure and recovery, and deployment rollback.

## Rollout

Promote only after all eight endpoints pass, quality and performance budgets
hold, and rollback has been rehearsed. If needed, sample approved traffic in an
isolated live shadow: Python remains the sole responder, and the candidate does
not retain raw audio or transcripts by default.

Canary one noncritical Linux deployment manually. Roll back to the pinned Python
deployment on an unapproved contract difference, a quality or latency breach, or
failure to recover within the agreed window. Retain the reference afterwards.

For the locomotive program, transfer the evidence-gathering method, not a safety
claim. Compatibility on observed requests is not a substitute for
hazard-specific verification and a separate safety case.

## Feasibility checkpoint: 2026-12-08

**No-go for the full service port at this checkpoint.** The initial spikes
timed out staging dependencies. The follow-up ran native Whisper on the
intended `large-v3` weights and established a working Python reference.
Kokoro's candidate graph did not pass strict CUDA session initialization.

- [Kokoro](spikes/kokoro/RESULTS.txt): The native probe rejected a CPU-only
  runtime as intended. Once assets were staged and verified, ONNX Runtime
  1.22.0 loaded CUDA but rejected the candidate FP16 graph because some nodes
  were assigned to the CPU execution provider. No waveform rendered. Raw
  eSpeak did not match any of the five measured Misaki-wrapper fixtures.
- [Whisper](spikes/whisper/FINDINGS.txt): The native CTranslate2 4.7.1 probe
  ran both `base` and checksum-verified `large-v3` on CUDA in FP16 without
  Python. This exercised encoding and token generation, not the service's
  VAD, decoding, metadata, or speech quality.
- The [offline runner](tools/replay.mjs) passed all four cases against the
  real GPU-backed Python service twice per case, with no differences. Python
  started with `HF_HUB_OFFLINE=1` and returned HTTP 200 from `/health`.

### Reproducing the Python smoke baseline

The smoke run used Python 3.11.15, PyTorch 2.12.1+cu130, the package versions
in [requirements-reference.lock](requirements-reference.lock), and an RTX
4070 Laptop GPU, driver 595.84. Kokoro used `hexgrad/Kokoro-82M` revision
`f3ff3571791e39611d31c381e3a41a3af07b4987` with `config.json`,
`kokoro-v1_0.pth`, and `voices/af_alloy.pt`; Whisper used
`Systran/faster-whisper-large-v3` revision
`edaa852ec7e145841d8ffdb056a99866b5f0a478`. For offline startup the hub
cache's `main` refs pointed to these snapshots. The Python process used
PyTorch's cuDNN 9.20.0.48 and exposed CUDA 12 cuBLAS 12.8.4.1 to
CTranslate2 through the dynamic loader path. Do not override PyTorch's cuDNN
with the older cuDNN used for the standalone native probes. The replay used
the service's default settings with only the loopback host and port changed.

### Models selected for this computer

Keep **Whisper large-v3 via CTranslate2 CUDA FP16** and **Kokoro-82M via
native LibTorch CUDA**. Both ran on this RTX 4070 Laptop GPU in separate
Python-free inference processes. The [LibTorch prototype](spikes/kokoro/run-libtorch-prototype.sh)
rendered non-silent audio at two token lengths and two speeds and refused to
run with CUDA hidden. Python was used only to export the model. This is
evidence to keep the original weights rather than accept a model change; it
does not qualify the traced model or native frontend for release.

### Shared GPU smoke and Rust discovery

The [shared GPU smoke](spikes/run-shared-gpu-smoke.sh) kept the native
`large-v3` worker resident after inference while Kokoro synthesized four short
outputs. Over 50 samples at 100 ms intervals, the RTX 4070 Laptop GPU peaked
at 4,490 MiB used, with 3,318 MiB minimum reported free. This checks
co-residency for the smoke inputs, not peak memory under production load.

### Short English speech through Rust

The [Rust preview](rust-service/) starts separately and serves `GET /v1/models`,
`GET /v1/audio/voices`, and `POST /v1/audio/speech`. On the pinned CUDA
machine, the same English request produced valid mono 24 kHz WAV in Python
and Rust (3.750 seconds vs. 3.725 seconds). The HTTP contract matched for that
fixture and the blank-input case. The Python reference recognizer returned
the expected sentence for both waveforms. Rust also returned decodable output for
PCM, FLAC, MP3, Opus, and AAC. These are format checks, not a listening test
or a guarantee of pronunciation parity.

The preview uses eSpeak NG with Kokoro symbol normalization for short English
input and a per-request native LibTorch worker. It needs a provisioned voice
pack and does not yet match Misaki, long-text chunking, or the full validation
contract. `/health` checks CUDA through the native worker but deliberately
returns 503 while the preview is unqualified. Keep the Python deployment
unchanged. Before promotion, qualify the trace and multilingual frontend,
expand the transcription comparison, and measure quality, warm latency,
and VRAM under sustained load.

### Integrated Rust preview

The dashboard, log tail, GPU diagnostics, and native `large-v3` transcription
are now wired. The preview returns a deliberately non-ready health response.
On this RTX 4070, keeping Python resident while the Rust Whisper worker loaded
another `large-v3` caused CUDA OOM. Running the same requests sequentially
with fingerprinted reference snapshots cleared that failure without changing
GPU settings or falling back to CPU.

The sequential run matched discovery, blank speech, the WAV response
contract, silence transcription, and the exact English transcript for
"The quick brown fox jumps over the lazy dog." Rust's WAV was 25 ms shorter.
The five core reference responses and the voiced STT response and synthetic
input are preserved in [tests/fixtures/replay](tests/fixtures/replay). Use the
[README replay commands](README.md#rust-migration) to run the same
characterization cases against either implementation. A fresh sequential
run from those files passed all six cases on both services; Python matched
its captured WAV duration and Rust remained 25 ms shorter.
This is a smoke result, not release parity. Remaining release gates include
multilingual corpus quality, long-form input, Faster-Whisper VAD and decoding
parity, worker recovery, sustained load, and a rehearsed rollback. No deployment
has been switched.

Both opt-in CUDA transcription tests passed on the integrated router. In a
separate smoke run, five rounds of one concurrent TTS/STT pair all returned
HTTP 200, valid mono 24 kHz WAV, and the exact English transcript. On this
host, end-to-end latency was 1.92-1.97 s for TTS and 3.42-3.49 s for STT.
GPU memory peaked at 4,145 MiB used, with 3,664 MiB minimum reported free
(100 ms sampling). These figures include worker startup on every request
and do not establish sustained throughput or warm latency.

A 31-second upload returned HTTP 422 with the preview's explicit length
limit. The next short upload returned HTTP 200 with the expected transcript
and `verbose_json` metadata (`en`, probability `1.0`, duration `3.75` s).
This verifies recovery after a rejected upload, not a worker crash or
compatibility with the Python service's long-audio path.

### Explicit multilingual transcription

The Rust route now accepts explicit language codes from the pinned Whisper
vocabulary. On a short synthetic Spanish fixture, both versions transcribed
the same words, including accents. Python returned "Buenos días, la biblioteca
está cerca de la estación." Rust returned "Buenos días. La biblioteca está
cerca de la estación." This is an exact-response mismatch, not release
parity: the replay correctly exits 1 even when the normalized word edit
count is zero. The English, Spanish, and digital-silence CUDA tests passed.

The Spanish fixture can be regenerated locally. Pass the same generated WAV
and `--stt-language es` to both snapshot commands:

```bash
espeak-ng --stdout -v es 'Buenos días. La biblioteca está cerca de la estación.' \
  | ffmpeg -nostdin -v error -i pipe:0 -c:a pcm_s16le spanish.wav
```

### Bounded long-audio transcription

The 30-second upload limit described in the earlier checkpoint has been
raised to 120 seconds of decoded audio. For nonfinal windows, the native
worker commits closed Whisper timestamp segments before the right edge and
retries the remainder. If the worker cannot advance safely or exhausts its
16-window budget, the request returns HTTP 422 rather than partial text.
At this checkpoint, the worker did not implement Silero VAD or
Faster-Whisper decoding parity.

A 36-second CUDA fixture preserved both English phrases exactly once, even
though the second phrase started at 28.5 seconds. Sequential live replay of
the same fixture matched Python's exact transcript (17 words, zero edits).
A separate test verified HTTP 422 one sample above the 120-second cap. This
does not qualify continuous speech, noisy audio, or long recordings across
languages.

### CUDA Silero voice activity detection

The optional [Silero-enabled worker](rust-service/native/whisper/USAGE.txt)
embeds the checksum-verified Faster-Whisper 1.2.1 graph and runs it on CUDA
with CPU fallback disabled. It uses the reference default segmentation
settings and reports the original decoded duration. Filtering defaults on in
this build and can be disabled with `STT_VAD_FILTER=false`.

All six CUDA transcription tests passed with this build, including speech
after 34 seconds of non-speech and empty output for 120 seconds of digital
silence. With both final workers configured, all six frozen short Python
replay cases still matched, and both CUDA synthesis tests passed. Timestamp
restoration, decoding fallbacks, and broad corpus parity are not established.

### Configurable Whisper beam size

The Rust worker honors `STT_BEAM_SIZE` for every decoding window. It defaults
to 1, accepts 1–5, and rejects invalid settings with HTTP 503 before inference.
At beam 3, Rust and pinned Faster-Whisper returned the same words and duration
for a 38.1-second continuous-speech fixture, with one comma difference.
### Bounded sampling fallback and previous-text conditioning

The native worker now allows up to six decoding attempts per window.
Optional previous-text conditioning defaults off, carries up to 223
committed tokens, and resets after a fallback above temperature 0.5.
Beam 3 with conditioning matched Python's text and duration on one
38.1-second fixture; that run stayed at temperature zero. A separate
repetition fixture exercised sampling, but not every repetition was
reliably preserved. These runs do not establish stochastic decoding parity.

Successful Rust transcription now records the CUDA backend, language,
confidence, decoded duration, and inference time in the dashboard log.
The HTTP regression verifies that the transcript itself is not logged.

### Long English synthesis

The Rust speech route now splits long phoneme sequences into bounded Kokoro
chunks, favoring sentence breaks, and loads the CUDA graph once per request.
The short-input path is unchanged. A long English HTTP fixture produced
additional WAV samples for its final sentences, and native Whisper recovered
those sentences from a separate FLAC check. A 4,096-character request at 0.25x
speed produced 779.45 seconds of decodable WAV. This checks against
truncation, not Misaki frontend or sentence-boundary quality parity.

### Spanish synthesis

The optional `ef_dora` voice uses the same pinned Kokoro weights and a native
eSpeak frontend that follows the Python wrapper's Spanish IPA and punctuation
conventions. [Provisioning](rust-service/native/kokoro/USAGE.txt) verifies both
the source voice and the exported bytes; local and online provisioning
produced identical assets.

On two Spanish requests with punctuation and accents, both Python and Rust
returned 24 kHz mono WAV. Whisper returned matching transcripts for the
corresponding WAV pairs; their duration differences were 25 ms and 0 ms.
These are fixture-level checks, not a listening evaluation or a claim of
Misaki parity.

### French and Italian synthesis

The preview also supports the optional, checksum-pinned `ff_siwis` and
`if_sara` voices. Two fixtures per language produced 24 kHz mono WAVs with
matching durations and Whisper transcripts in sequential Python and Rust runs.
The recognizer rendered "deux croissants" as "de croissants" and "gnocchi" as
"nocchi" on both versions. The comparison does not distinguish synthesis
errors from recognition errors and does not establish pronunciation parity.

### Hindi and Brazilian Portuguese synthesis

The optional, checksum-pinned `hf_alpha` and `pf_dora` voices use the native
eSpeak frontend. For two fixtures per language, the normalized phonemes
matched pinned Misaki and the Python and Rust WAV durations matched: 5.050 s
and 3.950 s for Hindi, and 3.575 s and 3.450 s for Brazilian Portuguese.
The Hindi recognition discrepancy documented in the
[worker notes](rust-service/native/kokoro/USAGE.txt) occurred in both
versions, so these comparisons do not establish pronunciation parity.
Japanese and Mandarin were not yet enabled at this checkpoint.

### Japanese frontend feasibility

The pinned `jf_alpha` voice was verified, and native MeCab loaded full
UniDic 3.1.0. Four Japanese fixtures succeeded against the pinned Python
HTTP reference. MeCab supplies readings, but does not reproduce Misaki's
Cutlet frontend: number and width normalization, word grouping, kana
mapping, and punctuation still need a native implementation. System eSpeak
misread kanji in the trial. No native token or waveform comparison passed;
the Rust preview still rejected `jf_alpha` at that checkpoint. See the
[worker notes](rust-service/native/kokoro/USAGE.txt) for the feasibility results.

The follow-up implemented a bounded native Cutlet-compatible frontend.
It matched Python's raw phonemes and model token IDs in 16 fixtures.
Sequential CUDA replay for five `jf_alpha` requests matched the WAV
contract and duration, including parentheses, which require selecting the
voice style row before vocabulary filtering. Unsupported Japanese inputs,
including decimal notation, return HTTP 422. The opt-in frontend is not
full Japanese parity; see [supported inputs and provisioning](rust-service/native/kokoro/JAPANESE-USAGE.txt).

### Mandarin frontend feasibility

The pinned Python model uses Misaki's legacy Mandarin frontend, without tone
sandhi. The pinned `zf_xiaobei` voice passed checksum verification, and four
Python requests produced 24 kHz mono WAV. Native Jieba matched the fixture
segmentation after reference number expansion, but character-by-character
pinyin chose the wrong readings for `银行行长` and `重庆`; eSpeak also failed
to produce compatible phonemes. A native frontend needs contextual phrase
lookup, reference-compatible number expansion, and Misaki's legacy
pinyin-to-IPA mapping.

The follow-up implemented those steps in a Rust phonemizer and enabled
`zf_xiaobei` as an opt-in voice. The frontend matched all 14 reference fixture
phoneme streams byte for byte. Five exact-request Python-to-Rust CUDA HTTP
replays matched the status, headers, 24 kHz mono PCM WAV format, and
duration: 2.950, 3.400, 3.275, 4.000, and 5.200 s. The route uses the raw
phoneme count for voice style selection before filtering out-of-vocabulary
symbols. An all-out-of-vocabulary input and a request exceeding 510 raw
phonemes both returned HTTP 422. These tests do not establish waveform,
pronunciation, or unrestricted Mandarin parity.

For repeatable voice comparisons, the replay tool accepts a custom WAV
synthesis request with `--tts-json FILE`. It fingerprints the unchanged
request body before replay. A sequential French smoke case matched the WAV
contract and duration (2.700 s) on both services; the replay does not
compare individual samples or assess pronunciation.

**Cutover decision: no-go.** Keep Python authoritative while locale coverage,
representative quality, and production qualification remain open. The
verified Rust build is a loopback preview, not a drop-in replacement.

### Isolated recovery, rollback, and mixed load

On a separate loopback port (`18882`), a controlled nonzero exit from the
configured Kokoro worker returned HTTP 500. After replacing that executable
with the real worker, the next request synthesized audio without restarting
Rust. All six short replay cases passed after recovery. The dashboard log
records synthesis format, voice, size, and time without logging the input text.
A nonzero exit is not evidence of recovery from a driver reset or hung GPU.

The rollback rehearsal stopped the isolated Rust process, started the pinned
Python reference offline on the same port, and waited for Python health
before replaying the five default cases against the original snapshot. All
five passed without changing the client URL. This did not exercise systemd
or modify the installed service; repeat against the intended deployment
mechanism before a canary.

In a separate 77-second run, 20 consecutive pairs of overlapping short TTS
and STT requests all returned valid 24 kHz mono WAV and the exact expected
transcript, respectively. Nearest-rank p95 latency was 2.33 s for TTS and
3.82 s for STT. Peak sampled use was 4,145 MiB (3,664 MiB minimum reported
free, sampled at 100 ms). This checks repeated mixed traffic at concurrency
two; it does not set a production load budget or establish warm latency.

### Host-local staging

The staging script collects the Rust service, trusted Kokoro assets, and
native workers into a fresh directory and links the verified local Whisper
snapshot. A clean-environment start from outside the checkout matched all
six short Python replay cases. Process tracing observed the Rust executable,
native workers, and shell/audio tools, with no Python interpreter launched.
The repeat with optional Japanese and Mandarin assets also passed all six
frozen core cases, a Japanese WAV smoke request, and the five Mandarin replays.
Staging verified Mandarin data against its checksum manifest; the launcher
links the local language data rather than packaging it for redistribution.
The preview still relies on the staged native library paths and GPU driver;
this is not a portable systemd package or a production release.

### Local verification and remaining release gates

After the Mandarin integration, Rust formatting, Clippy with warnings denied,
and the default Rust suite passed. The speech and transcription integration
suites passed all 22 tests with optional cases enabled, using the staged
workers under the GPU lock. The Node replay suite passed all eight tests.
The temporary qualification services were stopped; the installed Python
service was not changed.

Before a canary, approve a representative corpus and holdout with human STT
transcripts and TTS listening judgments, and set quality and latency budgets
from repeated reference runs. Test the full voice catalog, broader decode
behavior, and the real client on the intended deployment. Package the required
native libraries and assets and verify readiness, cold startup, sustained
traffic, and rollback there. The local rollback rehearsal does not satisfy
that deployment gate.
