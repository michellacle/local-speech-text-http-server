use axum::{Json, Router, extract::State, http::{StatusCode, header}, response::{IntoResponse, Html, Response}, routing::get};
use serde::Serialize;
use serde_json::json;
use std::{
    collections::VecDeque,
    io,
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{io::AsyncReadExt, process::Command, sync::Semaphore, time::timeout};

const LOG_TAIL: usize = 100;
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(10);
const NVIDIA_SMI_MAX_OUTPUT: usize = 256 * 1024;
static LOGS: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

pub fn router() -> Router {
    router_with_probe(|| Command::new("nvidia-smi"), NVIDIA_SMI_TIMEOUT)
}

#[derive(Clone)]
struct Probe {
    command: fn() -> Command,
    deadline: Duration,
    slot: Arc<Semaphore>,
}

pub(super) fn router_with_probe(command: fn() -> Command, deadline: Duration) -> Router {
    Router::new()
        .route("/", get(dashboard))
        .route("/api/logs", get(logs))
        .route("/api/metrics", get(metrics_json))
        .route("/metrics", get(metrics_prometheus))
        .route("/api/nvidia-smi", get(nvidia_smi))
        .with_state(Probe {
            command,
            deadline,
            slot: Arc::new(Semaphore::new(1)),
        })
}

async fn dashboard() -> Html<&'static str> {
    Html(include_str!("../assets/dashboard.html"))
}

/// Store one formatted service log line in the process-wide dashboard buffer.
pub fn record_log(line: impl AsRef<str>) {
    let mut logs = LOGS.lock().unwrap_or_else(|error| error.into_inner());
    if logs.len() == LOG_TAIL {
        logs.pop_front();
    }
    logs.push_back(line.as_ref().to_owned());
}

#[derive(Serialize)]
struct Logs {
    logs: Vec<String>,
}

async fn logs() -> Json<Logs> {
    Json(Logs {
        logs: LOGS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .iter()
            .cloned()
            .collect(),
    })
}

async fn metrics_json() -> Json<serde_json::Value> {
    let snapshot = crate::metrics::snapshot();
    Json(json!({
        "window_seconds": snapshot.window_seconds,
        "tts": summary_json(&snapshot.tts),
        "stt": summary_json(&snapshot.stt),
    }))
}

async fn metrics_prometheus() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        crate::metrics::prometheus(),
    )
        .into_response()
}

fn summary_json(summary: &crate::metrics::MetricSummary) -> serde_json::Value {
    json!({
        "requests": summary.requests,
        "successes": summary.successes,
        "failures": summary.failures,
        "audio_seconds": summary.audio_seconds,
        "processing_seconds": summary.processing_seconds,
        "output_bytes": summary.bytes,
        "average_latency_seconds": summary.average_latency_seconds,
        "average_realtime_factor": summary.average_realtime_factor,
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum Diagnostics {
    Output { output: String },
    Error { error: String },
}

async fn nvidia_smi(State(probe): State<Probe>) -> Json<Diagnostics> {
    let error = |error: &str| {
        Json(Diagnostics::Error {
            error: error.into(),
        })
    };
    let Ok(_permit) = probe.slot.try_acquire() else {
        return error("nvidia-smi is already running");
    };
    match timeout(probe.deadline, run_probe((probe.command)())).await {
        Err(_) => error("nvidia-smi timed out"),
        Ok(Err(err)) if err.kind() == io::ErrorKind::NotFound => {
            error("nvidia-smi not found (no NVIDIA driver installed)")
        }
        Ok(Err(err)) => error(&err.to_string()),
        Ok(Ok(output)) => Json(Diagnostics::Output { output }),
    }
}

async fn run_probe(mut command: Command) -> io::Result<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let mut output = Vec::new();
    child
        .stdout
        .take()
        .expect("stdout is piped")
        .take(NVIDIA_SMI_MAX_OUTPUT as u64 + 1)
        .read_to_end(&mut output)
        .await?;
    if output.len() > NVIDIA_SMI_MAX_OUTPUT {
        return Err(io::Error::other("nvidia-smi output exceeds 256 KiB"));
    }
    // Like the reference endpoint, return stdout even on a nonzero exit.
    child.wait().await?;
    Ok(String::from_utf8_lossy(&output).into_owned())
}

#[cfg(test)]
mod tests {
    use super::super::metrics::{MetricKind, Metrics};

    #[test]
    fn rolling_metrics_report_average_latency_and_realtime_factor() {
        let metrics = Metrics::new_for_test();
        metrics.record(MetricKind::Tts, true, 2.0, 10.0, 100);
        metrics.record(MetricKind::Tts, true, 4.0, 20.0, 200);

        let snapshot = metrics.snapshot();
        let tts = &snapshot.tts;
        assert_eq!(tts.requests, 2);
        assert_eq!(tts.successes, 2);
        assert_eq!(tts.failures, 0);
        assert!((tts.average_latency_seconds - 3.0).abs() < f64::EPSILON);
        assert!((tts.average_realtime_factor - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn prometheus_output_exposes_tts_and_stt_rolling_metrics() {
        let metrics = Metrics::new_for_test();
        metrics.record(MetricKind::Tts, true, 1.0, 5.0, 10);
        metrics.record(MetricKind::Stt, true, 0.5, 2.0, 0);

        let output = metrics.prometheus();
        assert!(output.contains("tts_rolling_average_latency_seconds 1"));
        assert!(output.contains("stt_rolling_average_latency_seconds 0.5"));
        assert!(output.contains("tts_rolling_realtime_factor 5"));
        assert!(output.contains("stt_rolling_realtime_factor 4"));
    }
}
