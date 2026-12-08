use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode, header},
};
use serde_json::json;
use tower::ServiceExt;

#[tokio::test]
async fn blank_speech_is_rejected_before_accessing_inference() {
    let response = tts_sst_rust::router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":" \n "}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"detail":"Input text must not be empty."})
    );
}

#[tokio::test]
async fn schema_errors_take_precedence_over_blank_text_errors() {
    let response = tts_sst_rust::router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"input":" ","speed":5}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 422);
}

#[tokio::test]
#[ignore = "requires staged Kokoro CUDA assets, espeak-ng and the repository's GPU lock"]
async fn cuda_speech_includes_the_end_of_long_english_text() {
    let app = configured_cuda_router();
    let sentence = "A lantern glows beside the garden gate. ";
    let prefix = sentence.repeat(11);
    let ending = "We found a silver key near the house. It opened a small blue box. \
                  Inside sat a tiny fox made of gold.";
    let complete = wav_sample_count(app.clone(), &format!("{prefix}{ending}"), "alloy").await;
    let start = wav_sample_count(app.clone(), &prefix, "alloy").await;
    let end = wav_sample_count(app.clone(), ending, "alloy").await;
    assert!(
        complete > start + end / 2 && complete < start + end * 2,
        "the WAV should grow by about the duration of the ending: {complete} vs {start} + {end} samples"
    );
    eprintln!("WAV samples: full {complete}, prefix {start}, ending {end}");
    let response = app
        .oneshot(Request::get("/api/logs").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let logs = String::from_utf8(body.to_vec()).unwrap();
    assert!(
        logs.contains("TTS: backend=cuda voice=af_alloy format=wav"),
        "{logs}"
    );
    assert!(!logs.contains("silver key"), "{logs}");
}

#[tokio::test]
#[ignore = "requires the provisioned ef_dora voice and the repository's GPU lock"]
async fn cuda_speech_renders_spanish_with_accents_and_punctuation() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "¡Hola! ¿Cómo estás? El niño come paella, bebe café y escucha música.",
        "ef_dora",
    )
    .await;
    assert!(
        (4 * 24_000..10 * 24_000).contains(&samples),
        "{samples} samples"
    );
}

#[tokio::test]
#[ignore = "requires the provisioned if_sara voice and the repository's GPU lock"]
async fn cuda_speech_renders_italian() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "Perché Giulia sceglie gli gnocchi? Oggi prepariamo il caffè.",
        "if_sara",
    )
    .await;
    assert!(
        (2 * 24_000..10 * 24_000).contains(&samples),
        "{samples} samples"
    );
}

#[tokio::test]
#[ignore = "requires the provisioned ff_siwis voice and the repository's GPU lock"]
async fn cuda_speech_renders_french() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "Les enfants mangent du pain dans le jardin. Demain, nous irons à Lyon.",
        "ff_siwis",
    )
    .await;
    assert!(
        (2 * 24_000..10 * 24_000).contains(&samples),
        "{samples} samples"
    );
}

#[tokio::test]
#[ignore = "requires the provisioned hf_alpha voice and the repository's GPU lock"]
async fn cuda_speech_renders_hindi_devanagari() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "नमस्ते! आज हम दिल्ली के बाज़ार में ताज़े फल खरीदेंगे।",
        "hf_alpha",
    )
    .await;
    assert!(
        (2 * 24_000..10 * 24_000).contains(&samples),
        "{samples} samples"
    );
}

#[tokio::test]
#[ignore = "requires the provisioned pf_dora voice and the repository's GPU lock"]
async fn cuda_speech_renders_brazilian_portuguese() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "Olá! João comprou pão, queijo e café para o café da manhã.",
        "pf_dora",
    )
    .await;
    assert!(
        (2 * 24_000..10 * 24_000).contains(&samples),
        "{samples} samples"
    );
}

fn configured_cuda_router() -> Router {
    fn asset(name: &str) -> std::path::PathBuf {
        std::env::var_os(name).expect(name).into()
    }
    tts_sst_rust::router_with_speech(Some(tts_sst_rust::SpeechConfig {
        worker: asset("TTS_SST_KOKORO_WORKER"),
        graph: asset("TTS_SST_KOKORO_GRAPH"),
        voices: asset("TTS_SST_KOKORO_VOICES"),
        tokenizer: asset("TTS_SST_KOKORO_TOKENIZER"),
    }))
}

#[tokio::test]
#[ignore = "requires the provisioned Japanese frontend, jf_alpha voice and the repository's GPU lock"]
async fn cuda_speech_renders_japanese_with_parentheses() {
    let samples = wav_sample_count(
        configured_cuda_router(),
        "これは（テスト）です。",
        "jf_alpha",
    )
    .await;
    assert!((24_000..5 * 24_000).contains(&samples), "{samples} samples");
}

#[tokio::test]
#[ignore = "requires the provisioned Mandarin frontend, zf_xiaobei voice and the repository's GPU lock"]
async fn cuda_speech_renders_mandarin_contextual_readings() {
    let samples = wav_sample_count(configured_cuda_router(), "银行行长行走。", "zf_xiaobei").await;
    assert!((24_000..5 * 24_000).contains(&samples), "{samples} samples");
}

#[tokio::test]
#[ignore = "requires the provisioned Japanese frontend and jf_alpha voice"]
async fn japanese_speech_rejects_unsupported_decimal_input() {
    let response = configured_cuda_router()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"input":"今日は3.5個です。","voice":"jf_alpha","response_format":"wav"})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"detail":"Unsupported Japanese input."})
    );
}

async fn wav_sample_count(app: Router, input: &str, voice: &str) -> usize {
    let response = app
        .oneshot(
            Request::post("/v1/audio/speech")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"input": input, "voice": voice, "response_format": "wav"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let content_type = response.headers()[header::CONTENT_TYPE].clone();
    let wav = axum::body::to_bytes(response.into_body(), 9 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&wav));
    assert_eq!(content_type, "audio/wav");
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[22..24], &1u16.to_le_bytes());
    assert_eq!(&wav[24..28], &24_000u32.to_le_bytes());
    assert_eq!(&wav[34..36], &16u16.to_le_bytes());
    assert_eq!(&wav[36..40], b"data");
    let data = &wav[44..];
    assert_eq!(&wav[40..44], &(data.len() as u32).to_le_bytes());
    assert_eq!(data.len() % 2, 0);
    assert!(data.chunks_exact(2).any(|s| s != [0, 0]));
    data.len() / 2
}
