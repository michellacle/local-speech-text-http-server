use std::{
    collections::VecDeque,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

const DEFAULT_WINDOW: Duration = Duration::from_secs(72 * 60 * 60);

#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum MetricKind {
    Tts,
    Stt,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Event {
    kind: MetricKind,
    success: bool,
    latency_seconds: f64,
    audio_seconds: f64,
    bytes: usize,
    recorded_at: u64,
}

#[derive(Clone, Debug, Default)]
pub struct MetricSummary {
    pub requests: u64,
    pub successes: u64,
    pub failures: u64,
    pub audio_seconds: f64,
    pub processing_seconds: f64,
    pub bytes: u64,
    pub average_latency_seconds: f64,
    pub average_realtime_factor: f64,
}

#[derive(Clone, Debug, Default)]
pub struct MetricSnapshot {
    pub tts: MetricSummary,
    pub stt: MetricSummary,
    pub window_seconds: u64,
}

pub struct Metrics {
    events: Mutex<VecDeque<Event>>,
    window: Duration,
    persist_path: Option<PathBuf>,
}

impl Metrics {
    pub fn new() -> Self {
        let window = DEFAULT_WINDOW;
        let persist_path = std::env::var_os("TTS_SST_METRICS_PATH").map(PathBuf::from);
        let mut events = VecDeque::new();
        if let Some(path) = &persist_path {
            if let Ok(contents) = fs::read_to_string(path) {
                for line in contents.lines() {
                    if let Ok(event) = serde_json::from_str::<Event>(line) {
                        events.push_back(event);
                    }
                }
            }
        }
        prune(&mut events, now_seconds(), window);
        Self {
            events: Mutex::new(events),
            window,
            persist_path,
        }
    }

    #[cfg(test)]
    pub fn new_for_test() -> Self {
        Self {
            events: Mutex::new(VecDeque::new()),
            window: DEFAULT_WINDOW,
            persist_path: None,
        }
    }

    pub fn record(
        &self,
        kind: MetricKind,
        success: bool,
        latency_seconds: f64,
        audio_seconds: f64,
        bytes: usize,
    ) {
        let now = now_seconds();
        let mut events = self.events.lock().unwrap_or_else(|error| error.into_inner());
        prune(&mut events, now, self.window);
        events.push_back(Event {
            kind,
            success,
            latency_seconds,
            audio_seconds,
            bytes,
            recorded_at: now,
        });
        if let Some(path) = &self.persist_path {
            if let Ok(line) = serde_json::to_string(events.back().expect("event was appended")) {
                if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(file, "{line}");
                }
            }
        }
    }

    pub fn snapshot(&self) -> MetricSnapshot {
        let now = now_seconds();
        let mut events = self.events.lock().unwrap_or_else(|error| error.into_inner());
        prune(&mut events, now, self.window);
        if let Some(path) = &self.persist_path {
            persist_events(path, &events);
        }
        let mut snapshot = MetricSnapshot {
            window_seconds: self.window.as_secs(),
            ..MetricSnapshot::default()
        };
        for event in events.iter().copied() {
            let summary = match event.kind {
                MetricKind::Tts => &mut snapshot.tts,
                MetricKind::Stt => &mut snapshot.stt,
            };
            summary.requests += 1;
            if event.success {
                summary.successes += 1;
            } else {
                summary.failures += 1;
            }
            summary.audio_seconds += event.audio_seconds;
            summary.processing_seconds += event.latency_seconds;
            summary.bytes += event.bytes as u64;
        }
        finish_summary(&mut snapshot.tts);
        finish_summary(&mut snapshot.stt);
        snapshot
    }

    pub fn prometheus(&self) -> String {
        let snapshot = self.snapshot();
        let mut output = String::new();
        output.push_str("# HELP tts_window_seconds Rolling metrics window.\n# TYPE tts_window_seconds gauge\n");
        output.push_str(&format!("tts_window_seconds {}\n", snapshot.window_seconds));
        render_prometheus(&mut output, "tts", &snapshot.tts);
        render_prometheus(&mut output, "stt", &snapshot.stt);
        output
    }
}

fn global() -> &'static Metrics {
    static METRICS: OnceLock<Metrics> = OnceLock::new();
    METRICS.get_or_init(Metrics::new)
}

pub fn record_tts(success: bool, latency_seconds: f64, audio_seconds: f64, bytes: usize) {
    global().record(MetricKind::Tts, success, latency_seconds, audio_seconds, bytes);
}

pub fn record_stt(success: bool, latency_seconds: f64, audio_seconds: f64, bytes: usize) {
    global().record(MetricKind::Stt, success, latency_seconds, audio_seconds, bytes);
}

pub fn snapshot() -> MetricSnapshot {
    global().snapshot()
}

pub fn prometheus() -> String {
    global().prometheus()
}

fn persist_events(path: &PathBuf, events: &VecDeque<Event>) {
    let Ok(mut file) = fs::File::create(path) else {
        return;
    };
    for event in events {
        if let Ok(line) = serde_json::to_string(event) {
            let _ = writeln!(file, "{line}");
        }
    }
}

fn prune(events: &mut VecDeque<Event>, now: u64, window: Duration) {
    let cutoff = now.saturating_sub(window.as_secs());
    while events.front().is_some_and(|event| event.recorded_at < cutoff) {
        events.pop_front();
    }
}

fn finish_summary(summary: &mut MetricSummary) {
    if summary.requests == 0 {
        return;
    }
    let count = summary.requests as f64;
    summary.average_latency_seconds = summary.processing_seconds / count;
    if summary.processing_seconds > 0.0 {
        summary.average_realtime_factor = summary.audio_seconds / summary.processing_seconds;
    }
}

fn render_prometheus(output: &mut String, prefix: &str, summary: &MetricSummary) {
    output.push_str(&format!(
        "{prefix}_requests_total {}\n{prefix}_successes_total {}\n{prefix}_failures_total {}\n",
        summary.requests, summary.successes, summary.failures
    ));
    output.push_str(&format!(
        "{prefix}_audio_seconds_total {}\n{prefix}_processing_seconds_total {}\n{prefix}_output_bytes_total {}\n",
        summary.audio_seconds, summary.processing_seconds, summary.bytes
    ));
    output.push_str(&format!(
        "{prefix}_rolling_average_latency_seconds {}\n{prefix}_rolling_average_audio_seconds {}\n{prefix}_rolling_realtime_factor {}\n",
        summary.average_latency_seconds,
        if summary.requests == 0 { 0.0 } else { summary.audio_seconds / summary.requests as f64 },
        summary.average_realtime_factor
    ));
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
