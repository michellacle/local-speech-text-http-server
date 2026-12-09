use std::{
    io,
    path::Path,
    process::Stdio,
    sync::Arc,
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
};

const MAX_TTS_PCM: u64 = 24_000 * 2 * 180;
const MAX_STT_RESPONSE: u32 = 64 * 1024;

#[derive(Clone)]
pub(crate) struct TtsWorkerManager {
    inner: Arc<Mutex<Option<TtsWorker>>>,
}

struct TtsWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

pub(crate) struct TtsRequest {
    pub voice: String,
    pub speed: f32,
    pub tokens: String,
}

impl Default for TtsWorkerManager {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
        }
    }
}

impl TtsWorkerManager {
    pub(crate) async fn request(
        &self,
        worker: &Path,
        graph: &Path,
        request: &TtsRequest,
    ) -> io::Result<Vec<u8>> {
        let mut slot = self.inner.lock().await;
        if slot.is_none() {
            *slot = Some(TtsWorker::spawn(worker, graph).await?);
        }
        let result = slot.as_mut().expect("worker was initialized").request(request).await;
        if result.is_err() {
            if let Some(mut dead) = slot.take() {
                let _ = dead.child.kill().await;
            }
        }
        result
    }

    pub(crate) async fn reset(&self) {
        let mut slot = self.inner.lock().await;
        if let Some(mut worker) = slot.take() {
            let _ = worker.child.kill().await;
        }
    }
}

impl TtsWorker {
    async fn spawn(worker: &Path, graph: &Path) -> io::Result<Self> {
        let mut child = Command::new(worker)
            .arg("--server")
            .arg(graph)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| io::Error::other("missing TTS worker stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| io::Error::other("missing TTS worker stdout"))?;
        Ok(Self { child, stdin, stdout })
    }

    async fn request(&mut self, request: &TtsRequest) -> io::Result<Vec<u8>> {
        let frame = frame_tts_request(request);
        self.stdin.write_all(&frame).await?;
        self.stdin.flush().await?;
        let length = self.stdout.read_u64_le().await?;
        if length > MAX_TTS_PCM {
            return Err(io::Error::other("TTS worker response exceeds limit"));
        }
        let mut output = vec![0; length as usize];
        self.stdout.read_exact(&mut output).await?;
        Ok(output)
    }
}

#[derive(Clone)]
pub(crate) struct SttWorkerManager {
    inner: Arc<Mutex<Option<SttWorker>>>,
}

struct SttWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Default for SttWorkerManager {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
        }
    }
}

impl SttWorkerManager {
    pub(crate) async fn request(
        &self,
        worker: &Path,
        model: &Path,
        language: &str,
        pcm: &[u8],
    ) -> io::Result<Vec<u8>> {
        let mut slot = self.inner.lock().await;
        if slot.is_none() {
            *slot = Some(SttWorker::spawn(worker, model).await?);
        }
        let result = slot
            .as_mut()
            .expect("worker was initialized")
            .request(language, pcm)
            .await;
        if result.is_err() {
            if let Some(mut dead) = slot.take() {
                let _ = dead.child.kill().await;
            }
        }
        result
    }

    pub(crate) async fn reset(&self) {
        let mut slot = self.inner.lock().await;
        if let Some(mut worker) = slot.take() {
            let _ = worker.child.kill().await;
        }
    }
}

impl SttWorker {
    async fn spawn(worker: &Path, model: &Path) -> io::Result<Self> {
        let mut child = Command::new(worker)
            .arg("--server")
            .arg(model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| io::Error::other("missing STT worker stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| io::Error::other("missing STT worker stdout"))?;
        Ok(Self { child, stdin, stdout })
    }

    async fn request(&mut self, language: &str, pcm: &[u8]) -> io::Result<Vec<u8>> {
        let language = language.as_bytes();
        let pcm_len = u64::try_from(pcm.len()).map_err(|_| io::Error::other("PCM too large"))?;
        let language_len = u32::try_from(language.len()).map_err(|_| io::Error::other("language too long"))?;
        self.stdin.write_u32_le(language_len).await?;
        self.stdin.write_all(language).await?;
        self.stdin.write_u64_le(pcm_len).await?;
        self.stdin.write_all(pcm).await?;
        self.stdin.flush().await?;
        let length = self.stdout.read_u32_le().await?;
        if length > MAX_STT_RESPONSE {
            return Err(io::Error::other("STT worker response exceeds limit"));
        }
        let mut output = vec![0; length as usize];
        self.stdout.read_exact(&mut output).await?;
        Ok(output)
    }
}

fn frame_tts_request(request: &TtsRequest) -> Vec<u8> {
    let payload = format!("{}\n{}\n{}", request.voice, request.speed, request.tokens);
    let payload = payload.as_bytes();
    let length = u32::try_from(payload.len()).expect("TTS request frame is bounded");
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&length.to_le_bytes());
    frame.extend_from_slice(payload);
    frame
}

#[cfg(test)]
mod tests {
    use super::{TtsRequest, frame_tts_request};

    #[test]
    fn tts_request_frame_preserves_voice_speed_and_token_stream() {
        let request = TtsRequest {
            voice: "/assets/af_alloy.bin".into(),
            speed: 1.25,
            tokens: "1 2 3 0\n".into(),
        };
        let frame = frame_tts_request(&request);
        let length = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        assert_eq!(length, frame.len() - 4);
        let payload = String::from_utf8(frame[4..].to_vec()).unwrap();
        assert_eq!(payload, "/assets/af_alloy.bin\n1.25\n1 2 3 0\n");
    }
}
