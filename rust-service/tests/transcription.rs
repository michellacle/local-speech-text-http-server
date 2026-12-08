use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::Value;
use tower::ServiceExt;
use tts_sst_rust::transcription::{Config, router_with_config};

async fn submit(app: Router, body: Vec<u8>) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    "multipart/form-data; boundary=stt-test-boundary",
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn transcription_requires_a_file_part() {
    let (status, _) = submit(
        router_with_config(None),
        b"--stt-test-boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--stt-test-boundary--\r\n".to_vec(),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

fn audio_upload(wav: &[u8], fields: &str) -> Vec<u8> {
    let mut body = fields.as_bytes().to_vec();
    body.extend_from_slice(b"--stt-test-boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
    body.extend_from_slice(wav);
    body.extend_from_slice(b"\r\n--stt-test-boundary--\r\n");
    body
}

#[tokio::test]
#[ignore = "requires pinned CUDA worker/model, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_transcribes_short_english_speech() {
    let wav = spoken_wav("en-us", "The quick brown fox jumps over the lazy dog.");
    let app = configured_cuda_router().merge(tts_sst_rust::operations::router());
    let (status, body) = submit(
        app.clone(),
        audio_upload(
            &wav,
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        body["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("quick brown fox jumps over the lazy dog"),
        "{body}"
    );
    assert_eq!(body["language"], "en");
    assert_eq!(body["language_probability"], 1.0);
    assert!((2.0..5.0).contains(&body["duration"].as_f64().unwrap()));
    let logs = app
        .oneshot(Request::get("/api/logs").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(logs.status(), StatusCode::OK);
    let logs = to_bytes(logs.into_body(), 8192).await.unwrap();
    let logs = String::from_utf8(logs.to_vec()).unwrap();
    assert!(logs.contains("STT: backend=cuda lang=en"), "{logs}");
    assert!(!logs.contains("quick brown fox"), "{logs}");
}

#[tokio::test]
#[ignore = "requires pinned CUDA worker/model, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_transcribes_spanish_with_an_explicit_language() {
    let wav = spoken_wav(
        "es",
        "Buenos días. La biblioteca está cerca de la estación.",
    );
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &wav,
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nes\r\n--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        body["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("la biblioteca está cerca de la estación"),
        "{body}"
    );
    assert_eq!(body["language"], "es");
    assert_eq!(body["language_probability"], 1.0);
}

fn spoken_wav(voice: &str, text: &str) -> Vec<u8> {
    let mut audio = std::process::Command::new("espeak-ng")
        .args(["--stdout", "-v", voice, text])
        .output()
        .unwrap();
    assert!(audio.status.success());
    // eSpeak's pipe uses placeholder sizes; finalize the WAV as an upload.
    assert_eq!(&audio.stdout[36..40], b"data");
    finalize_wav(&mut audio.stdout);
    audio.stdout
}

fn finalize_wav(wav: &mut [u8]) {
    let len = wav.len() as u32;
    wav[4..8].copy_from_slice(&(len - 8).to_le_bytes());
    wav[40..44].copy_from_slice(&(len - 44).to_le_bytes());
}

fn configured_cuda_router() -> Router {
    router_with_config(Some(Config {
        worker: std::env::var_os("TTS_SST_WHISPER_WORKER").unwrap().into(),
        model: std::env::var_os("TTS_SST_WHISPER_MODEL").unwrap().into(),
    }))
}

#[tokio::test]
#[ignore = "requires CUDA worker, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_preserves_the_closing_phrase_after_repetitive_speech() {
    let text = "The lighthouse is white. ".repeat(15) + "The last boat carries a blue umbrella.";
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &spoken_wav("en-us", &text),
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let text = body["text"].as_str().unwrap().to_lowercase();
    let normalized = text.replace("light house", "lighthouse");
    assert!(normalized.contains("lighthouse"), "{body}");
    assert!(
        normalized
            .find("last boat")
            .zip(normalized.find("blue umbrella"))
            .is_some_and(|(boat, umbrella)| boat < umbrella),
        "{body}"
    );
}

#[tokio::test]
#[ignore = "requires CUDA worker, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_transcribes_continuous_speech_across_multiple_windows() {
    let wav = spoken_wav(
        "en-us",
        "The library opens at nine on Saturday. Our first visitor is a baker who brings two small \
         loaves of bread. She reads the local newspaper and asks about the new bus timetable. \
         The next visitor wants to borrow a book about coastal birds. We find one with \
         illustrations of gulls, herons, and puffins. In the afternoon, a group of children uses \
         the meeting room to build a model bridge. They measure each plank carefully and discover \
         that the shorter beams carry more weight. Before closing, the volunteer checks the \
         windows, puts the chairs away, and leaves a blue umbrella next to the front door.",
    );
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &wav,
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["duration"].as_f64().unwrap() > 30.0, "{body}");
    let text = body["text"].as_str().unwrap().to_lowercase();
    for phrase in ["local newspaper", "more weight", "blue umbrella"] {
        assert_eq!(text.matches(phrase).count(), 1, "{body}");
    }
}

#[tokio::test]
#[ignore = "requires native worker, model directory and FFmpeg; no GPU is needed"]
async fn transcription_rejects_out_of_budget_beam_configuration() {
    // The child owns the override; don't mutate this test process's environment.
    if std::env::var_os("TTS_SST_TEST_INVALID_BEAM_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "transcription_rejects_out_of_budget_beam_configuration",
            ])
            .env("TTS_SST_TEST_INVALID_BEAM_CHILD", "1")
            .env("STT_BEAM_SIZE", "6")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(&silent_wav(16_000), ""),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
}

#[tokio::test]
#[ignore = "requires pinned CUDA worker/model, FFmpeg and the repository's GPU lock"]
async fn cuda_returns_empty_text_for_silence() {
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(&silent_wav(16_000), ""),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, serde_json::json!({"text": ""}));
}

fn silent_wav(samples: usize) -> Vec<u8> {
    const HEADER: &[u8] = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\x00\x7d\0\0\x02\0\x10\0data\0\0\0\0";
    let mut wav = HEADER.to_vec();
    wav.resize(wav.len() + 2 * samples, 0);
    finalize_wav(&mut wav);
    wav
}

#[tokio::test]
#[ignore = "requires VAD-enabled CUDA worker, FFmpeg and the repository's GPU lock"]
async fn cuda_vad_accepts_silence_at_the_full_duration_limit() {
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &silent_wav(120 * 16_000),
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nes\r\n--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body,
        serde_json::json!({
            "text": "", "language": "es", "language_probability": 1.0, "duration": 120.0
        })
    );
}

#[tokio::test]
#[ignore = "requires VAD-enabled CUDA worker, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_vad_preserves_speech_after_long_nonspeech() {
    const RATE: usize = 22_050;
    let speech = spoken_wav(
        "es",
        "Buenos días. La biblioteca está cerca de la estación.",
    );
    let mut wav = speech[..44].to_vec();
    // Nonzero stationary tone, not digital silence: the legacy zero skip
    // cannot reach the speech at the end from the first Whisper window.
    for i in 0..(34 * RATE) {
        let phase = std::f64::consts::TAU * 440.0 * (i % RATE) as f64 / RATE as f64;
        wav.extend_from_slice(&((phase.sin() * 256.0) as i16).to_le_bytes());
    }
    wav.extend_from_slice(&speech[44..]);
    finalize_wav(&mut wav);
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &wav,
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nes\r\n--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        body["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("la biblioteca está cerca de la estación"),
        "{body}"
    );
    assert_eq!(body["language"], "es");
    assert_eq!(body["language_probability"], 1.0);
    assert!((35.0..40.0).contains(&body["duration"].as_f64().unwrap()));
}

#[tokio::test]
async fn transcription_rejects_audio_one_sample_over_the_duration_limit() {
    let app = router_with_config(Some(Config {
        worker: "/bin/false".into(),
        model: env!("CARGO_MANIFEST_DIR").into(),
    }));
    let (status, body) = submit(app, audio_upload(&silent_wav(120 * 16_000 + 1), "")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(body["detail"], "Audio exceeds the 120-second limit.");
}

#[tokio::test]
#[ignore = "requires pinned CUDA worker/model, espeak-ng, FFmpeg and the repository's GPU lock"]
async fn cuda_transcribes_speech_across_the_thirty_second_boundary() {
    const RATE: usize = 22_050;
    let mut wav = spoken_wav("en-us", "The blue umbrella is on the kitchen table.");
    let across = spoken_wav("en-us", "The quick brown fox jumps over the lazy dog.");
    // Begin at 28.5 s, so 30 s falls inside this utterance.
    wav.resize(44 + 57 * RATE, 0);
    wav.extend_from_slice(&across[44..]);
    wav.resize(44 + 36 * RATE * 2, 0);
    finalize_wav(&mut wav);
    let (status, body) = submit(
        configured_cuda_router(),
        audio_upload(
            &wav,
            "--stt-test-boundary\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let text = body["text"].as_str().unwrap().to_lowercase();
    assert_eq!(
        text.matches("the blue umbrella is on the kitchen table")
            .count(),
        1,
        "{body}"
    );
    assert_eq!(
        text.matches("the quick brown fox jumps over the lazy dog")
            .count(),
        1,
        "{body}"
    );
    assert_eq!(body["language"], "en");
    assert_eq!(body["duration"], 36.0);
}
