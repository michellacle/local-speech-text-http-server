use axum::{Json, Router, routing::get};
use serde_json::{Value, json};

mod health;
pub mod metrics;
pub mod operations;
mod speech;
pub mod transcription;

pub fn router() -> Router {
    router_with_speech(None)
}

pub fn router_with_speech(config: Option<speech::Config>) -> Router {
    router_with_speech_and_readiness(config, false)
}

pub fn router_with_speech_and_readiness(
    config: Option<speech::Config>,
    advertise_ready: bool,
) -> Router {
    let worker = config.as_ref().map(|config| config.worker.clone());
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/audio/voices", get(list_voices))
        .merge(speech::router(config))
        .merge(health::router_with_readiness(worker, advertise_ready))
        .merge(operations::router())
        .merge(transcription::router())
}

pub use speech::Config as SpeechConfig;
async fn list_voices() -> Json<Value> {
    Json(json!({
        "openai_mapped": {
            "alloy": "af_alloy", "echo": "am_echo", "fable": "bm_fable",
            "nova": "af_nova", "onyx": "am_onyx", "shimmer": "af_sky"
        },
        "kokoro_voices": [
            "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
            "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
            "am_michael", "am_onyx", "am_puck", "am_santa",
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
            "ef_dora", "em_alex", "em_santa", "ff_siwis",
            "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara", "im_nicola",
            "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo",
            "pf_dora", "pm_alex", "pm_santa",
            "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
            "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"
        ]
    }))
}

async fn list_models() -> Json<Value> {
    let data: Vec<_> = ["kokoro", "tts-1", "tts-1-hd", "whisper-1"]
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "local"}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}
