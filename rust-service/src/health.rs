use axum::{Json, Router, extract::State, http::StatusCode, routing::get};
use serde_json::{Value, json};
use std::{path::PathBuf, process::Stdio, sync::Arc, time::Duration};
use tokio::sync::Semaphore;

#[derive(Clone)]
struct Probe {
    worker: Option<PathBuf>,
    advertise_ready: bool,
    slot: Arc<Semaphore>,
}

pub fn router_with_readiness(worker: Option<PathBuf>, advertise_ready: bool) -> Router {
    Router::new()
        .route("/health", get(health))
        .with_state(Probe {
            worker,
            advertise_ready,
            slot: Arc::new(Semaphore::new(1)),
        })
}

async fn health(State(probe): State<Probe>) -> (StatusCode, Json<Value>) {
    let (available, detail) = if let Some(worker) = probe.worker {
        let Ok(_permit) = probe.slot.try_acquire() else {
            return report(
                false,
                "CUDA kernel probe already running",
                probe.advertise_ready,
            );
        };
        match tokio::time::timeout(
            Duration::from_secs(5),
            tokio::process::Command::new(worker)
                .arg("--health")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .status(),
        )
        .await
        {
            Ok(Ok(status)) if status.success() => (true, "CUDA kernel probe passed"),
            Ok(_) => (false, "CUDA kernel probe failed"),
            Err(_) => (false, "CUDA kernel probe timed out"),
        }
    } else {
        (false, "CUDA kernel probe is not configured")
    };
    report(available, detail, probe.advertise_ready)
}

fn report(available: bool, detail: &str, advertise_ready: bool) -> (StatusCode, Json<Value>) {
    let ready = advertise_ready && available;
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({
            "status": if ready { "ok" } else { "preview" },
            "ready": ready,
            "gpu": {"available": available, "detail": detail}
        })),
    )
}
