use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use crate::worker::{TtsRequest, TtsWorkerManager};
use serde::Deserialize;
use serde_json::json;
use std::{
    fmt::Write,
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::Semaphore,
    time::timeout,
};

#[derive(Clone)]
pub struct Config {
    pub worker: PathBuf,
    pub graph: PathBuf,
    pub voices: PathBuf,
    pub tokenizer: PathBuf,
}

#[derive(Clone)]
struct Speech {
    config: Option<Config>,
    slot: Arc<Semaphore>,
    worker: TtsWorkerManager,
}

#[derive(Deserialize)]
struct Request {
    input: String,
    #[serde(default = "default_voice")]
    voice: String,
    #[serde(default = "default_format")]
    response_format: String,
    #[serde(default = "default_speed")]
    speed: f32,
}

fn default_voice() -> String {
    "alloy".into()
}
fn default_format() -> String {
    "mp3".into()
}
fn default_speed() -> f32 {
    1.0
}

pub fn router(config: Option<Config>) -> Router {
    Router::new()
        .route("/v1/audio/speech", post(synthesize))
        .with_state(Speech {
            config,
            slot: Arc::new(Semaphore::new(1)),
            worker: TtsWorkerManager::default(),
        })
}

fn error(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({"detail": detail}))).into_response()
}

async fn synthesize(State(state): State<Speech>, Json(request): Json<Request>) -> Response {
    if request.input.chars().count() > 4096 || !(0.25..=4.0).contains(&request.speed) {
        return error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Input length or speed is out of range.",
        );
    }
    let (content_type, encoder) = match request.response_format.as_str() {
        "wav" => ("audio/wav", None),
        "pcm" => ("audio/pcm", None),
        "flac" => ("audio/flac", Some(("flac", "flac"))),
        "mp3" => ("audio/mpeg", Some(("libmp3lame", "mp3"))),
        "opus" => ("audio/ogg", Some(("libopus", "ogg"))),
        "aac" => ("audio/aac", Some(("aac", "adts"))),
        _ => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Unsupported response format.",
            );
        }
    };
    if request.input.trim().is_empty() {
        return error(StatusCode::BAD_REQUEST, "Input text must not be empty.");
    }
    let Some(config) = state.config else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Native TTS is not configured.",
        );
    };
    let voice = match request.voice.as_str() {
        "alloy" => "af_alloy",
        "echo" => "am_echo",
        "fable" => "bm_fable",
        "nova" => "af_nova",
        "onyx" => "am_onyx",
        "shimmer" => "af_sky",
        name => name,
    };
    if !voice.bytes().all(|c| c.is_ascii_lowercase() || c == b'_') {
        return error(StatusCode::BAD_REQUEST, "Unknown voice.");
    }
    let language = match voice {
        "ef_dora" => "es",
        "ff_siwis" => "fr-fr",
        "hf_alpha" => "hi",
        "if_sara" => "it",
        "pf_dora" => "pt-br",
        "jf_alpha" => "ja",
        "zf_xiaobei" => "zh",
        name if name.starts_with('a') => "en-us",
        name if name.starts_with('b') => "en-gb",
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "This voice is not supported by the native preview.",
            );
        }
    };
    let voice_file = config.voices.join(format!("{voice}.bin"));
    if !tokio::fs::metadata(&voice_file)
        .await
        .is_ok_and(|metadata| metadata.is_file())
    {
        return error(StatusCode::BAD_REQUEST, "Voice asset is not provisioned.");
    }
    let Ok(_permit) = state.slot.try_acquire() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "Speech worker is busy.");
    };
    let start = Instant::now();
    match timeout(
        Duration::from_secs(30),
        render(&config, &state.worker, &request, &voice_file, language, encoder),
    )
    .await
    {
        Ok(Ok((bytes, audio_seconds))) => {
            crate::metrics::record_tts(true, start.elapsed().as_secs_f64(), audio_seconds, bytes.len());
            crate::operations::record_log(format!(
                "TTS: backend=cuda voice={voice} format={} bytes={} elapsed={:.2}s",
                request.response_format,
                bytes.len(),
                start.elapsed().as_secs_f64(),
            ));
            (
                [
                    (header::CONTENT_TYPE, content_type.to_owned()),
                    (
                        header::CONTENT_DISPOSITION,
                        format!("inline; filename=\"speech.{}\"", request.response_format),
                    ),
                ],
                bytes,
            )
                .into_response()
        }
        Ok(Err(err)) => {
            eprintln!("Native speech failed: {err}");
            if matches!(language, "ja" | "zh")
                && err
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|err| err.kind() == std::io::ErrorKind::InvalidInput)
            {
                let detail = if language == "ja" {
                    "Unsupported Japanese input."
                } else {
                    "Unsupported Mandarin input."
                };
                return error(StatusCode::UNPROCESSABLE_ENTITY, detail);
            }
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Native TTS synthesis failed.",
            )
        }
        Err(_) => {
            eprintln!("Native speech exceeded its deadline");
            state.worker.reset().await;
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Native TTS synthesis timed out.",
            )
        }
    }
}

type RenderError = Box<dyn std::error::Error + Send + Sync>;

async fn espeak_ipa(config: &Config, input: &str, language: &str) -> Result<String, RenderError> {
    const PUNCTUATION: &str = ";:,.!?¡¿—…\"«»“”(){}[]\n";
    // Like Misaki/phonemizer, remove punctuation before G2P and restore
    // it between the resulting spans. Send all spans in one invocation.
    let mut spans = Vec::new();
    let mut packet = String::new();
    let input = input.replace('\0', " ");
    for piece in input.trim().split_inclusive(|c| PUNCTUATION.contains(c)) {
        let span = piece.trim_end_matches(|c| PUNCTUATION.contains(c));
        let marks = &piece[span.len()..];
        if !span.trim().is_empty() {
            packet.push_str(span.trim());
            packet.push('\0');
        }
        spans.push((span, marks));
    }
    if packet.is_empty() {
        return Err("Input has no text to phonemize".into());
    }
    let mut frontend = Command::new(&config.worker);
    // The system eSpeak 1.51 C API names its French (France) voice "fr".
    frontend.args([
        "--espeak-ipa",
        if language == "fr-fr" { "fr" } else { language },
    ]);
    let output = String::from_utf8(run(frontend, packet.as_bytes(), 256 * 1024).await?)?;
    let mut pronunciations = output.lines();
    let mut ipa = String::new();
    for (span, marks) in spans {
        if span.starts_with(char::is_whitespace) && !ipa.ends_with([' ', '\n']) {
            ipa.push(' ');
        }
        if !span.trim().is_empty() {
            let spoken = pronunciations.next().ok_or("missing eSpeak phoneme span")?;
            let spoken = spoken.replace('\u{361}', "^");
            let mut spoken = strip_language_flags(&spoken);
            for (source, token) in [
                ("a^ɪ", "I"),
                ("a^ʊ", "W"),
                ("d^z", "ʣ"),
                ("d^ʒ", "ʤ"),
                ("e^ɪ", "A"),
                ("o^ʊ", "O"),
                ("ə^ʊ", "Q"),
                ("s^s", "S"),
                ("t^s", "ʦ"),
                ("t^ʃ", "ʧ"),
                ("ɔ^ɪ", "Y"),
            ] {
                spoken = spoken.replace(source, token);
            }
            ipa.push_str(
                &spoken
                    .replace(['^', '-', '_'], "")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        if span.ends_with(char::is_whitespace) && !ipa.ends_with([' ', '\n']) {
            ipa.push(' ');
        }
        for mark in marks.chars() {
            match mark {
                // The reference acoustic vocabulary drops these marks.
                '¡' | '¿' | '{' | '}' | '[' | ']' => {}
                '«' => ipa.push('“'),
                '»' => ipa.push('”'),
                mark => ipa.push(mark),
            }
        }
    }
    if pronunciations.next().is_some() {
        return Err("unexpected eSpeak phoneme span".into());
    }
    Ok(ipa.trim().to_owned())
}

fn strip_language_flags(mut phonemes: &str) -> String {
    let mut result = String::new();
    while let Some((before, rest)) = phonemes.split_once('(') {
        result.push_str(before);
        if let Some((flag, after)) = rest.split_once(')')
            && !flag.is_empty()
            && flag
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'^' | b'-'))
        {
            phonemes = after;
        } else {
            result.push('(');
            phonemes = rest;
        }
    }
    result.push_str(phonemes);
    result
}

async fn english_ipa(input: &str, language: &str) -> Result<String, RenderError> {
    let mut frontend = Command::new("espeak-ng");
    frontend.args(["-q", "--ipa", "-v", language, "--stdin"]);
    let ipa = String::from_utf8(run(frontend, input.as_bytes(), 256 * 1024).await?)?;
    // Keep eSpeak's clause boundaries for long requests. A newline still
    // becomes exactly one space token when it falls inside an utterance.
    let mut ipa = ipa
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    // Kokoro uses single tokens for English diphthongs and affricates.
    for (source, token) in [
        ("aɪ", "I"),
        ("aʊ", "W"),
        ("eɪ", "A"),
        ("oʊ", "O"),
        ("əʊ", "Q"),
        ("ɔɪ", "Y"),
        ("dʒ", "ʤ"),
        ("tʃ", "ʧ"),
    ] {
        ipa = ipa.replace(source, token);
    }
    if language == "en-us" {
        ipa = ipa.replace('ɚ', "əɹ").replace('ː', "");
    }
    if let Some(punctuation @ ('.' | '!' | '?')) = input.trim_end().chars().last() {
        ipa.push(punctuation);
    }
    Ok(ipa)
}

async fn render(
    config: &Config,
    persistent_worker: &TtsWorkerManager,
    request: &Request,
    voice: &std::path::Path,
    language: &str,
    encoder: Option<(&str, &str)>,
) -> Result<(Vec<u8>, f64), RenderError> {
    const MAX_TOKENS: usize = 510;
    let style_from_raw = matches!(language, "ja" | "zh");
    let use_espeak_wrapper = !style_from_raw && !matches!(language, "en-us" | "en-gb");
    let ipa = if language == "ja" {
        let assets = config.voices.join("japanese");
        let mut frontend = Command::new(assets.join("japanese-trace"));
        frontend
            .arg(assets.join("unidic"))
            .arg(assets.join("tables"));
        String::from_utf8(
            run_with_rejection(frontend, request.input.as_bytes(), 4096, Some(2)).await?,
        )?
        .trim_end_matches('\n')
        .to_owned()
    } else if language == "zh" {
        let assets = config.voices.join("mandarin");
        let mut frontend = Command::new(assets.join("kokoro-mandarin"));
        frontend.arg(assets.join("data"));
        String::from_utf8(
            run_with_rejection(frontend, request.input.as_bytes(), 256 * 1024, Some(2)).await?,
        )?
    } else if use_espeak_wrapper {
        espeak_ipa(config, &request.input, language).await?
    } else {
        english_ipa(&request.input, language).await?
    };
    let raw_count = ipa.chars().count();
    if style_from_raw && !(1..=MAX_TOKENS).contains(&raw_count) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "phoneme length exceeds the frontend's single-window limit",
        )
        .into());
    }
    let tokenizer: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&config.tokenizer).await?)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .ok_or("invalid tokenizer")?;
    let mut ids = Vec::new();
    let mut clause_ends = Vec::new();
    for c in ipa.chars() {
        let c = if c == '\n' {
            if clause_ends.last() != Some(&ids.len()) {
                clause_ends.push(ids.len());
            }
            ' '
        } else {
            c
        };
        if let Some(id) = vocab.get(&c.to_string()).and_then(|v| v.as_u64()) {
            ids.push(id);
            if use_espeak_wrapper && matches!(c, '.' | '!' | '?' | ',' | ';' | ':') {
                clause_ends.push(ids.len());
            }
        } else if !style_from_raw {
            return Err(format!("Unsupported phoneme U+{:04X}", u32::from(c)).into());
        }
    }
    if ids.is_empty() {
        if style_from_raw {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "frontend produced no model phonemes",
            )
            .into());
        }
        return Err("Preview requires recognized phoneme tokens".into());
    }
    let long = ids.len() > MAX_TOKENS;
    let mut token_stream = String::new();
    if long {
        let space = vocab
            .get(" ")
            .and_then(|v| v.as_u64())
            .ok_or("missing space token")?;
        let mut start = 0;
        while start < ids.len() {
            let limit = (start + MAX_TOKENS).min(ids.len());
            let end = if limit == ids.len() {
                limit
            } else {
                let nearest_clause = clause_ends.partition_point(|&i| i <= limit);
                nearest_clause
                    .checked_sub(1)
                    .map(|i| clause_ends[i])
                    .filter(|&i| i >= start + MAX_TOKENS * 3 / 4)
                    .or_else(|| (start + 1..=limit).rev().find(|&i| ids[i] == space))
                    .unwrap_or(limit)
            };
            for id in &ids[start..end] {
                write!(token_stream, "{id} ")?;
            }
            token_stream.push_str("0\n");
            start = end;
            while ids.get(start) == Some(&space) {
                start += 1;
            }
        }
    } else {
        if style_from_raw {
            token_stream.push_str(&format!("--style-length {} ", raw_count));
        }
        for id in &ids {
            write!(token_stream, "{id} ")?;
        }
        token_stream.push_str("0\n");
    }
    let pcm = persistent_worker
        .request(
            &config.worker,
            &config.graph,
            &TtsRequest {
                voice: voice.to_string_lossy().into_owned(),
                speed: request.speed,
                tokens: token_stream,
            },
        )
        .await?;
    if pcm.is_empty() || pcm.len() % 2 != 0 {
        return Err("worker returned invalid PCM".into());
    }
    let audio_seconds = pcm.len() as f64 / (24_000.0 * 2.0);
    if request.response_format == "pcm" {
        return Ok((pcm, audio_seconds));
    }
    if let Some((codec, container)) = encoder {
        let mut ffmpeg = Command::new("ffmpeg");
        ffmpeg.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            codec,
            "-f",
            container,
            "pipe:1",
        ]);
        let max_encoded = if long {
            (24_000 * 2 * if long { 30 * 60 } else { 180 }) + 1024 * 1024
        } else {
            12 * 1024 * 1024
        };
        return Ok((run(ffmpeg, &pcm, max_encoded).await?, audio_seconds));
    }
    let size = u32::try_from(pcm.len())?;
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&size.checked_add(36).ok_or("WAV too large")?.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0\xc0]\0\0\x80\xbb\0\0\x02\0\x10\0data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.extend_from_slice(&pcm);
    Ok((wav, audio_seconds))
}

async fn run(command: Command, input: &[u8], max_output: u64) -> std::io::Result<Vec<u8>> {
    run_with_rejection(command, input, max_output, None).await
}

async fn run_with_rejection(
    mut command: Command,
    input: &[u8],
    max_output: u64,
    rejection: Option<i32>,
) -> std::io::Result<Vec<u8>> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("missing child stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| std::io::Error::other("missing child stdout"))?;
    let read = async move {
        let mut bytes = Vec::new();
        stdout.take(max_output + 1).read_to_end(&mut bytes).await?;
        if bytes.len() as u64 > max_output {
            return Err(std::io::Error::other("subprocess output limit exceeded"));
        }
        Ok(bytes)
    };
    let (_, output, status) = tokio::try_join!(
        async move { stdin.write_all(input).await },
        read,
        child.wait()
    )?;
    if !status.success() {
        if rejection.is_some() && status.code() == rejection {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "frontend rejected input",
            ));
        }
        return Err(std::io::Error::other(format!(
            "subprocess exited with {}",
            status
        )));
    }
    Ok(output)
}
