use axum::{body::Body, http::Request};
use serde_json::{Value, json};
use tower::ServiceExt;

#[tokio::test]
async fn clients_discover_the_same_models_as_the_python_service() {
    let response = tts_sst_rust::router()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "application/json");
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let actual: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        actual,
        json!({
            "object": "list",
            "data": [
                {"id": "kokoro", "object": "model", "created": 0, "owned_by": "local"},
                {"id": "tts-1", "object": "model", "created": 0, "owned_by": "local"},
                {"id": "tts-1-hd", "object": "model", "created": 0, "owned_by": "local"},
                {"id": "whisper-1", "object": "model", "created": 0, "owned_by": "local"}
            ]
        }),
    );
}

#[tokio::test]
async fn clients_discover_openai_aliases_and_multilingual_voices() {
    let response = tts_sst_rust::router()
        .oneshot(
            Request::get("/v1/audio/voices")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "application/json");
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let catalog: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        catalog["openai_mapped"],
        json!({"alloy":"af_alloy","echo":"am_echo","fable":"bm_fable",
               "nova":"af_nova","onyx":"am_onyx","shimmer":"af_sky"})
    );
    let voices = catalog["kokoro_voices"].as_array().unwrap();
    for voice in [
        "af_alloy",
        "bm_fable",
        "ef_dora",
        "jf_alpha",
        "jf_nezumi",
        "zf_xiaobei",
    ] {
        assert!(voices.contains(&json!(voice)), "missing voice {voice}");
    }
}
