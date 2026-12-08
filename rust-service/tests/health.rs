use axum::{body::Body, http::Request};
use serde_json::Value;
use tower::ServiceExt;

#[tokio::test]
async fn an_unconfigured_preview_does_not_claim_readiness() {
    let response = tts_sst_rust::router()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), 503);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let report: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(report["status"], "preview");
    assert_eq!(report["gpu"]["available"], false);
}
