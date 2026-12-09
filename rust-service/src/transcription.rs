use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State, multipart::MultipartRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::json;
use std::{
    io,
    path::PathBuf,
    process::{ExitStatus, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::Semaphore,
    time::timeout,
};

const UPLOAD_LIMIT: usize = 25 * 1024 * 1024;
const SAMPLE_RATE: usize = 16_000;
const MAX_SECONDS: usize = 120;
const MAX_PCM_BYTES: usize = SAMPLE_RATE * MAX_SECONDS * 4;

#[derive(Clone)]
pub struct Config {
    pub worker: PathBuf,
    pub model: PathBuf,
}

#[derive(Clone)]
struct Transcription {
    config: Option<Config>,
    slot: Arc<Semaphore>,
}

pub fn router() -> Router {
    router_with_config(
        std::env::var_os("TTS_SST_WHISPER_WORKER")
            .zip(std::env::var_os("TTS_SST_WHISPER_MODEL"))
            .filter(|(worker, model)| !worker.is_empty() && !model.is_empty())
            .map(|(worker, model)| Config {
                worker: worker.into(),
                model: model.into(),
            }),
    )
}

pub fn router_with_config(config: Option<Config>) -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(transcribe))
        .layer(DefaultBodyLimit::max(UPLOAD_LIMIT))
        .with_state(Transcription {
            config,
            slot: Arc::new(Semaphore::new(1)),
        })
}

fn error(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({"detail": detail}))).into_response()
}

async fn transcribe(
    State(state): State<Transcription>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(err) => return error(err.status(), "Expected multipart/form-data."),
    };
    let Ok(_slot) = state.slot.try_acquire() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "Native STT is busy.");
    };
    let upload = match timeout(Duration::from_secs(30), parse_upload(multipart)).await {
        Ok(Ok(upload)) => upload,
        Ok(Err((status, detail))) => return error(status, detail),
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "Audio upload timed out."),
    };
    let Some(config) = state.config else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Native STT is not configured.",
        );
    };
    let worker = match tokio::fs::canonicalize(config.worker).await {
        Ok(path) if path.is_file() => path,
        _ => {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Native STT worker is unavailable.",
            );
        }
    };
    let model = match tokio::fs::canonicalize(config.model).await {
        Ok(path) if path.is_dir() => path,
        _ => {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Local Whisper model is unavailable.",
            );
        }
    };
    let mut decoder = Command::new("ffmpeg");
    decoder.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "pipe",
        "-format_whitelist",
        "wav,mp3,flac,ogg,mov,matroska,aac",
        "-threads",
        "1",
        "-i",
        "pipe:0",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]);
    let pcm = match run(&mut decoder, &upload.file, MAX_PCM_BYTES, 15).await {
        Ok(pcm) if !pcm.is_empty() && pcm.len() % 4 == 0 => pcm,
        Err(ProcessFailure::Io(err)) if err.kind() == io::ErrorKind::NotFound => {
            return error(StatusCode::SERVICE_UNAVAILABLE, "FFmpeg is unavailable.");
        }
        Err(ProcessFailure::OutputLimit) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                &format!("Audio exceeds the {MAX_SECONDS}-second limit."),
            );
        }
        _ => return error(StatusCode::UNPROCESSABLE_ENTITY, "Could not decode audio."),
    };
    let duration = (pcm.len() / 4) as f64 / SAMPLE_RATE as f64;
    let start = Instant::now();
    let mut inference = Command::new(worker);
    inference
        .arg(model)
        .arg(upload.language.unwrap_or_default());
    let long = pcm.len() > SAMPLE_RATE * 30 * 4;
    let result = match run(&mut inference, &pcm, 64 * 1024, if long { 120 } else { 60 }).await {
        Ok(result) => result,
        Err(ProcessFailure::TimedOut) => {
            return error(StatusCode::GATEWAY_TIMEOUT, "Native STT timed out.");
        }
        Err(ProcessFailure::Exit(status)) if long && status.code() == Some(3) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Could not safely segment long audio; try a shorter upload.",
            );
        }
        Err(ProcessFailure::Exit(status)) if status.code() == Some(4) => {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Native STT beam configuration is invalid.",
            );
        }
        Err(_) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Native STT inference failed.",
            );
        }
    };
    let result = String::from_utf8_lossy(&result);
    let mut fields = result.splitn(3, '\n');
    let language = fields.next().filter(|lang| language_code(lang));
    let probability = fields
        .next()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|prob| (0.0..=1.0).contains(prob));
    let (Some(language), Some(language_probability), Some(text)) =
        (language, probability, fields.next())
    else {
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Invalid native STT response.",
        );
    };
    let elapsed = start.elapsed().as_secs_f64();
    crate::metrics::record_stt(true, elapsed, duration, 0);
    crate::operations::record_log(format!(
        "STT: backend=cuda lang={language} prob={language_probability:.2} duration={duration:.1}s elapsed={elapsed:.2}s"
    ));
    if upload.verbose {
        Json(json!({"text": text, "language": language, "language_probability": language_probability, "duration": duration})).into_response()
    } else {
        Json(json!({"text": text})).into_response()
    }
}

struct Upload {
    file: axum::body::Bytes,
    language: Option<String>,
    verbose: bool,
}

fn language_code(value: &str) -> bool {
    (2..=3).contains(&value.len()) && value.bytes().all(|c| c.is_ascii_lowercase())
}

fn supported_language(value: &str) -> bool {
    // Language tokens in the pinned large-v3 tokenizer.
    const CODES: &str = "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms \
        cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu \
        is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo \
        ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue";
    language_code(value) && CODES.split_ascii_whitespace().any(|code| code == value)
}

async fn parse_upload(mut multipart: Multipart) -> Result<Upload, (StatusCode, &'static str)> {
    let mut file = None;
    let mut language = None;
    let mut verbose = false;
    let invalid = (
        StatusCode::UNPROCESSABLE_ENTITY,
        "Invalid transcription form.",
    );
    let invalid_upload =
        |err: axum::extract::multipart::MultipartError| (err.status(), "Invalid multipart upload.");
    while let Some(field) = multipart.next_field().await.map_err(invalid_upload)? {
        match field.name() {
            Some("file") if file.is_none() && field.file_name().is_some() => {
                file = Some(field.bytes().await.map_err(invalid_upload)?);
            }
            Some("file") => return Err(invalid),
            Some("language") => {
                let text = field.text().await.map_err(invalid_upload)?;
                if !text.is_empty() {
                    if !supported_language(&text) {
                        return Err((
                            StatusCode::UNPROCESSABLE_ENTITY,
                            "Unsupported Whisper language code.",
                        ));
                    }
                    language = Some(text);
                }
            }
            Some("response_format") => {
                verbose = field.text().await.map_err(invalid_upload)? == "verbose_json";
            }
            // `model` is a compatibility field; weights are fixed on the server.
            _ => {}
        }
    }
    let file = file.filter(|bytes| !bytes.is_empty()).ok_or((
        StatusCode::UNPROCESSABLE_ENTITY,
        "Missing or empty audio file.",
    ))?;
    Ok(Upload {
        file,
        language,
        verbose,
    })
}

enum ProcessFailure {
    Io(io::Error),
    OutputLimit,
    Exit(ExitStatus),
    TimedOut,
}

impl From<io::Error> for ProcessFailure {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

async fn run(
    command: &mut Command,
    input: &[u8],
    cap: usize,
    seconds: u64,
) -> Result<Vec<u8>, ProcessFailure> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    timeout(Duration::from_secs(seconds), async move {
        let write = async move {
            match stdin.write_all(input).await {
                // The process status or output limit explains an early exit.
                Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
                result => result.map_err(ProcessFailure::from),
            }
        };
        let read = async move {
            let mut bytes = Vec::new();
            stdout
                .take((cap + 1) as u64)
                .read_to_end(&mut bytes)
                .await?;
            if bytes.len() > cap {
                return Err(ProcessFailure::OutputLimit);
            }
            Ok(bytes)
        };
        let wait = async { child.wait().await.map_err(ProcessFailure::from) };
        let ((), bytes, status) = tokio::try_join!(write, read, wait)?;
        if status.success() {
            Ok(bytes)
        } else {
            Err(ProcessFailure::Exit(status))
        }
    })
    .await
    .map_err(|_| ProcessFailure::TimedOut)?
}
