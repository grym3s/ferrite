//! Unix Domain Socket daemon + client for the ferrited binary IPC protocol.
//!
//! Pure `std`: one accept thread, one reader thread and one writer thread
//! per connection, no async runtime. Frames are the length-prefixed binary
//! frames from [`crate::protocol`] — zero JSON parsing on the hot path.

use std::collections::HashSet;
use std::io;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::protocol::{
    self, EngineStats, FrameKind, ProtocolError, ProtoResult, SamplingParams, decode_delta,
    decode_submit_with_params, decode_token_batch_into, decode_token_request, encode_delta,
    encode_submit_with_params, encode_token_batch, encode_token_request, read_frame, write_frame,
};

/// Token generator: given the prompt, stream completion tokens into `sink`.
/// `sink(token)` returns false when the request was cancelled or the peer
/// vanished — the generator must stop promptly then. The engine plugs its
/// real decode loop in here; tests use mocks.
pub type Generator = Arc<dyn Fn(&[u32], &mut dyn FnMut(u32) -> bool) + Send + Sync + 'static>;

/// Token generator that also receives per-request [`SamplingParams`].
pub type GeneratorWithParams =
    Arc<dyn Fn(&[u32], SamplingParams, &mut dyn FnMut(u32) -> bool) + Send + Sync>;

/// Token generator that receives per-request [`SamplingParams`] and streams
/// batches of committed tokens into `sink` (`TokenBatch` when `len > 1`,
/// `TokenDelta` when `len == 1`).
pub type BatchGeneratorWithParams =
    Arc<dyn Fn(&[u32], SamplingParams, &mut dyn FnMut(&[u32]) -> bool) + Send + Sync>;

fn default_generator(prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool) {
    for &t in prompt.iter().rev() {
        if !sink(t) {
            return;
        }
    }
}

/// In-process IPC daemon bound to a UDS path. Dropping it removes the
/// socket file; `shutdown` joins the accept thread first.
pub struct FerriteIpcServer {
    path: PathBuf,
    running: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl FerriteIpcServer {
    /// Bind with the default mock generator (reverses the prompt tokens).
    pub fn bind(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::with_generator(path, Arc::new(default_generator))
    }

    /// Bind with a caller-supplied token generator.
    pub fn with_generator(path: impl AsRef<Path>, generator: Generator) -> io::Result<Self> {
        let gen_with_params: GeneratorWithParams =
            Arc::new(move |prompt, _params, sink| generator(prompt, sink));
        Self::with_generator_with_params(path, gen_with_params)
    }

    /// Bind with a caller-supplied token generator that receives per-request [`SamplingParams`].
    pub fn with_generator_with_params(
        path: impl AsRef<Path>,
        generator: GeneratorWithParams,
    ) -> io::Result<Self> {
        let batch_gen: BatchGeneratorWithParams = Arc::new(move |prompt, params, sink| {
            let mut single_sink = |t: u32| sink(std::slice::from_ref(&t));
            generator(prompt, params, &mut single_sink);
        });
        Self::with_batch_generator_with_params(path, batch_gen)
    }

    /// Bind with a caller-supplied batched token generator that receives per-request [`SamplingParams`].
    pub fn with_batch_generator_with_params(
        path: impl AsRef<Path>,
        generator: BatchGeneratorWithParams,
    ) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        // A stale socket file from a dead daemon would block bind().
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path)?;
        let running = Arc::new(AtomicBool::new(true));
        let accept_running = running.clone();
        let stats = Arc::new(Mutex::new(EngineStats::default()));
        let accept_stats = stats.clone();
        let accept_thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if !accept_running.load(Ordering::Relaxed) {
                    break;
                }
                match stream {
                    Ok(stream) => {
                        let generator_fn = generator.clone();
                        let stats = accept_stats.clone();
                        std::thread::spawn(move || handle_connection(stream, generator_fn, stats));
                    }
                    Err(e) => {
                        if !accept_running.load(Ordering::Relaxed) {
                            break;
                        }
                        if e.kind() != io::ErrorKind::Interrupted {
                            break;
                        }
                    }
                }
            }
        });
        Ok(FerriteIpcServer { path, running, accept_thread: Some(accept_thread) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Stop accepting, wake the accept loop with a self-connect, join it.
    pub fn shutdown(mut self) -> io::Result<()> {
        self.running.store(false, Ordering::Relaxed);
        let _ = UnixStream::connect(&self.path);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
        Ok(())
    }
}

impl Drop for FerriteIpcServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Server-side reply sender for one active request, supporting single-token
/// and batched frame emission over the connection writer channel.
pub struct ReplySender {
    seq: u64,
    tx: Sender<Vec<u8>>,
    cancelled: Arc<Mutex<HashSet<u64>>>,
    stats: Arc<Mutex<EngineStats>>,
    sent: AtomicU32,
    status: AtomicU8,
}

impl ReplySender {
    fn new(
        seq: u64,
        tx: Sender<Vec<u8>>,
        cancelled: Arc<Mutex<HashSet<u64>>>,
        stats: Arc<Mutex<EngineStats>>,
    ) -> Self {
        Self {
            seq,
            tx,
            cancelled,
            stats,
            sent: AtomicU32::new(0),
            status: AtomicU8::new(0),
        }
    }

    /// Send a single generated token (`FrameKind::TokenDelta`).
    pub fn send(&self, tok: u32) -> Result<(), ()> {
        self.send_batch(std::slice::from_ref(&tok))
    }

    /// Send a batch of generated tokens in one frame (`TokenDelta` if `len == 1`,
    /// `TokenBatch` if `len > 1`), checking cancellation and updating stats once.
    pub fn send_batch(&self, tokens: &[u32]) -> Result<(), ()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.cancelled.lock().unwrap().remove(&self.seq) {
            self.status.store(1, Ordering::Relaxed);
            return Err(());
        }
        let res = if tokens.len() == 1 {
            send(&self.tx, FrameKind::TokenDelta, self.seq, &encode_delta(tokens[0]))
        } else {
            send(&self.tx, FrameKind::TokenBatch, self.seq, &encode_token_batch(tokens))
        };
        if res.is_err() {
            return Err(());
        }
        self.sent.fetch_add(tokens.len() as u32, Ordering::Relaxed);
        self.stats.lock().unwrap().completion_tokens += tokens.len() as u64;
        Ok(())
    }

    fn finish(&self) -> (u8, u32) {
        (self.status.load(Ordering::Relaxed), self.sent.load(Ordering::Relaxed))
    }
}

fn handle_connection(
    stream: UnixStream,
    generator: BatchGeneratorWithParams,
    stats: Arc<Mutex<EngineStats>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let Ok(write_half) = stream.try_clone() else { return };
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let writer = std::thread::spawn(move || {
        let mut w = write_half;
        use std::io::Write;
        for bytes in rx {
            if w.write_all(&bytes).is_err() {
                break;
            }
        }
    });
    let cancelled: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));

    loop {
        let (header, payload) = match read_frame(&mut &stream) {
            Ok(v) => v,
            Err(ProtocolError::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(_) => break,
        };
        let kind = match header.kind() {
            Ok(k) => k,
            Err(_) => continue,
        };
        let seq = header.seq_id;
        match kind {
            FrameKind::Ping => {
                if send(&tx, FrameKind::Pong, seq, &[]).is_err() {
                    break;
                }
            }
            FrameKind::Stats => {
                let snapshot = *stats.lock().unwrap();
                if send(&tx, FrameKind::Stats, seq, &snapshot.encode()).is_err() {
                    break;
                }
            }
            FrameKind::Cancel => {
                cancelled.lock().unwrap().insert(seq);
            }
            FrameKind::SubmitTokens | FrameKind::SubmitWithParams => {
                let (params, tokens) = if kind == FrameKind::SubmitWithParams {
                    let Ok(v) = decode_submit_with_params(&payload) else { continue };
                    v
                } else {
                    let Ok(tokens) = decode_token_request(&payload) else { continue };
                    (SamplingParams::default(), tokens)
                };
                {
                    let mut s = stats.lock().unwrap();
                    s.requests += 1;
                    s.prompt_tokens += tokens.len() as u64;
                }
                let cancelled = cancelled.clone();
                let stats = stats.clone();
                let tx = tx.clone();
                let generator_fn = generator.clone();
                std::thread::spawn(move || {
                    let reply = ReplySender::new(seq, tx.clone(), cancelled, stats);
                    {
                        let mut sink = |batch: &[u32]| -> bool { reply.send_batch(batch).is_ok() };
                        generator_fn(&tokens, params, &mut sink);
                    }
                    let (status, sent) = reply.finish();
                    let mut fin = Vec::with_capacity(5);
                    fin.push(status);
                    fin.extend_from_slice(&sent.to_le_bytes());
                    let _ = send(&tx, FrameKind::Finish, seq, &fin);
                });
            }
            FrameKind::Pong | FrameKind::TokenDelta | FrameKind::TokenBatch | FrameKind::Finish => {
                // Server never expects server->client kinds inbound; ignore.
            }
        }
    }
    drop(tx);
    let _ = writer.join();
}

fn send(tx: &Sender<Vec<u8>>, kind: FrameKind, seq: u64, payload: &[u8]) -> Result<(), mpsc::SendError<Vec<u8>>> {
    let mut buf = Vec::with_capacity(protocol::HEADER_LEN + payload.len());
    let header = protocol::FrameHeader::new(kind, payload.len() as u32, seq);
    buf.extend_from_slice(&header.encode());
    buf.extend_from_slice(payload);
    tx.send(buf)
}

/// Client handle to one daemon connection.
pub struct FerriteClient {
    stream: UnixStream,
    seq: AtomicU64,
}

impl FerriteClient {
    pub fn connect(path: impl AsRef<Path>) -> io::Result<Self> {
        let stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(Duration::from_secs(600)))?;
        Ok(FerriteClient { stream, seq: AtomicU64::new(1) })
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    /// Send `Ping`, block for the matching `Pong`, return round-trip time.
    pub fn ping(&mut self) -> ProtoResult<Duration> {
        let seq = self.next_seq();
        let start = std::time::Instant::now();
        write_frame(&mut self.stream, FrameKind::Ping, seq, &[])?;
        loop {
            let (header, _) = read_frame(&mut self.stream)?;
            if header.kind()? == FrameKind::Pong && header.seq_id == seq {
                return Ok(start.elapsed());
            }
        }
    }

    /// Request `Stats` and decode the reply.
    pub fn stats(&mut self) -> ProtoResult<EngineStats> {
        let seq = self.next_seq();
        write_frame(&mut self.stream, FrameKind::Stats, seq, &[])?;
        loop {
            let (header, payload) = read_frame(&mut self.stream)?;
            if header.kind()? == FrameKind::Stats && header.seq_id == seq {
                return EngineStats::decode(&payload);
            }
        }
    }

    /// Submit a prompt and receive one streaming handle for its deltas.
    pub fn submit(&mut self, tokens: &[u32]) -> ProtoResult<StreamHandle> {
        let seq = self.next_seq();
        write_frame(&mut self.stream, FrameKind::SubmitTokens, seq, &encode_token_request(tokens))?;
        Ok(StreamHandle {
            stream: self.stream.try_clone()?,
            seq,
            pending: Vec::new(),
            pending_idx: 0,
        })
    }

    /// Submit a prompt with explicit [`SamplingParams`] and receive a streaming handle.
    pub fn submit_with_params(&mut self, tokens: &[u32], params: SamplingParams) -> ProtoResult<StreamHandle> {
        let seq = self.next_seq();
        write_frame(
            &mut self.stream,
            FrameKind::SubmitWithParams,
            seq,
            &encode_submit_with_params(tokens, params),
        )?;
        Ok(StreamHandle {
            stream: self.stream.try_clone()?,
            seq,
            pending: Vec::new(),
            pending_idx: 0,
        })
    }

    /// Cancel the request identified by `seq` (the handle's `seq()`).
    pub fn cancel(&mut self, seq: u64) -> ProtoResult<()> {
        write_frame(&mut self.stream, FrameKind::Cancel, seq, &[])
    }
}

/// Streaming reader for one submitted request. Yields tokens until `Finish`.
pub struct StreamHandle {
    stream: UnixStream,
    seq: u64,
    pending: Vec<u32>,
    pending_idx: usize,
}

impl StreamHandle {
    /// The correlation id of this request (pass to `FerriteClient::cancel`).
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Block for the next token; `None` means the stream finished.
    pub fn next_token(&mut self) -> ProtoResult<Option<u32>> {
        if self.pending_idx < self.pending.len() {
            let tok = self.pending[self.pending_idx];
            self.pending_idx += 1;
            return Ok(Some(tok));
        }
        loop {
            let (header, payload) = read_frame(&mut self.stream)?;
            if header.seq_id != self.seq {
                continue;
            }
            match header.kind()? {
                FrameKind::TokenDelta => return Ok(Some(decode_delta(&payload)?)),
                FrameKind::TokenBatch => {
                    self.pending.clear();
                    self.pending_idx = 0;
                    decode_token_batch_into(&payload, &mut self.pending)?;
                    if self.pending.is_empty() {
                        continue;
                    }
                    self.pending_idx = 1;
                    return Ok(Some(self.pending[0]));
                }
                FrameKind::Finish => return Ok(None),
                _ => continue,
            }
        }
    }

    /// Drain every remaining token of this stream.
    pub fn collect_tokens(&mut self) -> ProtoResult<Vec<u32>> {
        let mut out = Vec::new();
        while let Some(t) = self.next_token()? {
            out.push(t);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_generator_streams_single_multi_and_empty_batches() {
        let dir = std::env::temp_dir().join(format!(
            "ferrite-uds-batch-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("ferrited.sock");

        let batch_gen: BatchGeneratorWithParams = Arc::new(|_prompt, _params, sink| {
            assert!(sink(&[100])); // single token -> TokenDelta
            assert!(sink(&[])); // empty -> no-op
            assert!(sink(&[101, 102, 103, 104])); // multi-token -> TokenBatch
            assert!(sink(&[105, 106])); // second batch
        });
        let server = FerriteIpcServer::with_batch_generator_with_params(&sock, batch_gen).unwrap();
        let mut client = FerriteClient::connect(server.path()).unwrap();

        let mut stream = client.submit(&[1, 2, 3]).unwrap();
        assert_eq!(stream.next_token().unwrap(), Some(100));
        assert_eq!(stream.next_token().unwrap(), Some(101));
        assert_eq!(stream.collect_tokens().unwrap(), vec![102, 103, 104, 105, 106]);

        let stats = client.stats().unwrap();
        assert_eq!(stats.requests, 1);
        assert_eq!(stats.completion_tokens, 7);
        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
