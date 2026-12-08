use axum::{Json, Router, extract::State, response::Html, routing::get};
use serde::Serialize;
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
