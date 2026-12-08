use std::{path::PathBuf, str::FromStr};
use tts_sst_rust::SpeechConfig;

fn speech_config() -> Result<Option<SpeechConfig>, std::env::VarError> {
    if std::env::var_os("TTS_SST_KOKORO_WORKER").is_none() {
        return Ok(None);
    }
    let path = |name| std::env::var(name).map(PathBuf::from);
    Ok(Some(SpeechConfig {
        worker: path("TTS_SST_KOKORO_WORKER")?,
        graph: path("TTS_SST_KOKORO_GRAPH")?,
        voices: path("TTS_SST_KOKORO_VOICES")?,
        tokenizer: path("TTS_SST_KOKORO_TOKENIZER")?,
    }))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let address = match std::env::var("TTS_SST_RUST_ADDR") {
        Ok(address) => address,
        Err(std::env::VarError::NotPresent) => String::from("127.0.0.1:18881"),
        Err(error) => return Err(error.into()),
    };
    let address = std::net::SocketAddr::from_str(&address)?;
    if !address.ip().is_loopback() {
        return Err("the unqualified Rust preview may only listen on loopback".into());
    }
    let speech = speech_config()?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    let message = format!(
        "Rust migration preview listening on {}",
        listener.local_addr()?
    );
    eprintln!("{message}");
    tts_sst_rust::operations::record_log(message);
    axum::serve(listener, tts_sst_rust::router_with_speech(speech)).await?;
    Ok(())
}
