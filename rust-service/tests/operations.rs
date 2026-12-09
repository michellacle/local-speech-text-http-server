#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/operations.rs"]
mod operations;

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::process::Command;
use tower::ServiceExt;

#[tokio::test]
async fn dashboard_links_the_api_and_refreshes_operational_panels() {
    let html = get(operations::router(), "/", "text/html; charset=utf-8").await;
    for marker in [
        "Kokoro TTS + Whisper STT Server",
        "/v1/audio/speech",
        "/v1/audio/transcriptions",
        "/v1/models",
        "fetch('/health')",
        "fetch('/v1/audio/voices')",
        "fetch('/api/logs')",
        "fetch('/api/nvidia-smi')",
        "onclick=\"fetchLogs()\"",
        "onclick=\"fetchNvidiaSmi()\"",
        "setInterval(fetchLogs, 5000)",
        "setInterval(fetchNvidiaSmi, 5000)",
    ] {
        assert!(html.contains(marker), "dashboard is missing {marker}");
    }
}

#[tokio::test]
async fn clients_see_only_the_latest_hundred_recorded_log_lines_in_order() {
    let router = operations::router();
    assert_eq!(
        get_json(router.clone(), "/api/logs").await,
        json!({"logs": []})
    );
    for i in 0..101 {
        operations::record_log(format!("line {i:03}"));
    }
    operations::record_log("line <final>");
    let expected: Vec<_> = (2..101)
        .map(|i| format!("line {i:03}"))
        .chain(["line <final>".into()])
        .collect();
    assert_eq!(
        get_json(router, "/api/logs").await,
        json!({"logs": expected})
    );
}

#[tokio::test]
async fn gpu_diagnostics_explain_when_nvidia_smi_is_missing() {
    let router = operations::router_with_probe(
        || Command::new("/proc/self/nvidia-smi"),
        Duration::from_secs(2),
    );
    assert_eq!(
        get_json(router, "/api/nvidia-smi").await,
        json!({"error": "nvidia-smi not found (no NVIDIA driver installed)"})
    );
}

#[tokio::test]
async fn gpu_diagnostics_return_stdout_even_on_nonzero_exit() {
    let router = operations::router_with_probe(
        || {
            let mut command = Command::new("sh");
            command.args([
                "-c",
                "printf 'GPU diagnostic\\n'; printf 'stderr only\\n' >&2; exit 1",
            ]);
            command
        },
        Duration::from_secs(2),
    );
    assert_eq!(
        get_json(router, "/api/nvidia-smi").await,
        json!({"output": "GPU diagnostic\n"})
    );
}

#[tokio::test]
async fn gpu_diagnostics_bound_the_output_of_a_noisy_tool() {
    let router = operations::router_with_probe(|| Command::new("yes"), Duration::from_secs(2));
    assert_eq!(
        get_json(router, "/api/nvidia-smi").await,
        json!({"error": "nvidia-smi output exceeds 256 KiB"})
    );
}

#[tokio::test]
async fn gpu_diagnostics_return_an_error_instead_of_waiting_for_a_stalled_tool() {
    let router = operations::router_with_probe(
        || {
            let mut command = Command::new("sleep");
            command.arg("30");
            command
        },
        Duration::from_millis(50),
    );
    let body = tokio::time::timeout(Duration::from_secs(2), get_json(router, "/api/nvidia-smi"))
        .await
        .expect("the request must finish before the probe exits");
    assert_eq!(body, json!({"error": "nvidia-smi timed out"}));
}

async fn get_json(router: Router, path: &str) -> Value {
    serde_json::from_str(&get(router, path, "application/json").await).unwrap()
}

async fn get(router: Router, path: &str, content_type: &str) -> String {
    let response = router
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], content_type);
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(body.to_vec()).unwrap()
}
