//! Unix Domain Socket daemon + client for the ferrited binary IPC protocol.
//!
//! Pure `std`: one accept thread, one reader thread and one writer thread
//! per connection, no async runtime. Frames are the length-prefixed binary
//! frames from [`crate::protocol`] — zero JSON parsing on the hot path.

use std::collections::HashMap;
use std::io;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::protocol::{
    self, EngineStats, FINISH_BAD_REQUEST, FINISH_CANCELLED, FINISH_OK, FinishInfo, FrameKind,
    ProtoResult, ProtocolError, SamplingParams, decode_delta, decode_finish, decode_prefill_meta,
    decode_submit_with_params, decode_token_batch_into, decode_token_request, encode_delta,
    encode_finish, encode_prefill_meta, encode_submit_with_params, encode_token_batch,
    encode_token_request, read_frame, write_frame,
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

/// Token generator that receives per-request [`SamplingParams`] and a
/// [`ReplySender`] so the caller can poll cancellation during prefill and
/// report explicit `FinishInfo` status + detail.
pub type ReplyGenerator = Arc<dyn Fn(&[u32], SamplingParams, &ReplySender) + Send + Sync>;

/// Control-plane JSON handler for `FrameKind::TttControl` (live FP8 Micro-TTT
/// status, online adaptation, reset, and adapter persistence).
pub type TttHandler = Arc<dyn Fn(&[u8]) -> Vec<u8> + Send + Sync>;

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
        let reply_gen: ReplyGenerator = Arc::new(move |prompt, params, reply| {
            let mut sink = |batch: &[u32]| -> bool { reply.send_batch(batch).is_ok() };
            generator(prompt, params, &mut sink);
        });
        Self::with_reply_generator(path, reply_gen)
    }

    /// Bind with a caller-supplied [`ReplyGenerator`] that receives `(&[u32], SamplingParams, &ReplySender)`.
    pub fn with_reply_generator(
        path: impl AsRef<Path>,
        generator: ReplyGenerator,
    ) -> io::Result<Self> {
        Self::with_reply_and_ttt_handler(path, generator, None)
    }

    /// Bind with a caller-supplied [`ReplyGenerator`] and an optional [`TttHandler`]
    /// for live FP8 Micro-TTT control frames (`FrameKind::TttControl`).
    pub fn with_reply_and_ttt_handler(
        path: impl AsRef<Path>,
        generator: ReplyGenerator,
        ttt_handler: Option<TttHandler>,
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
                        let ttt_fn = ttt_handler.clone();
                        let stats = accept_stats.clone();
                        std::thread::spawn(move || {
                            handle_connection(stream, generator_fn, ttt_fn, stats)
                        });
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

/// Cheap, lock-free handle to poll whether a request was cancelled via
/// `FrameKind::Cancel` or UDS disconnect.
#[derive(Clone)]
pub struct CancelToken {
    req_cancelled: Arc<AtomicBool>,
    conn_closed: Arc<AtomicBool>,
}

impl CancelToken {
    /// Returns a token that is never cancelled (for unit tests).
    pub fn never() -> Self {
        Self {
            req_cancelled: Arc::new(AtomicBool::new(false)),
            conn_closed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns `true` when this request was cancelled by `FrameKind::Cancel`
    /// or the underlying UDS connection closed.
    pub fn is_cancelled(&self) -> bool {
        self.req_cancelled.load(Ordering::Acquire) || self.conn_closed.load(Ordering::Acquire)
    }
}

/// Server-side reply sender for one active request, supporting single-token
/// and batched frame emission over the connection writer channel.
pub struct ReplySender {
    seq: u64,
    tx: Sender<Vec<u8>>,
    req_cancelled: Arc<AtomicBool>,
    conn_closed: Arc<AtomicBool>,
    stats: Arc<Mutex<EngineStats>>,
    sent: AtomicU32,
    status: AtomicU8,
    detail: Mutex<String>,
}

impl ReplySender {
    fn new(
        seq: u64,
        tx: Sender<Vec<u8>>,
        req_cancelled: Arc<AtomicBool>,
        conn_closed: Arc<AtomicBool>,
        stats: Arc<Mutex<EngineStats>>,
    ) -> Self {
        Self {
            seq,
            tx,
            req_cancelled,
            conn_closed,
            stats,
            sent: AtomicU32::new(0),
            status: AtomicU8::new(FINISH_OK),
            detail: Mutex::new(String::new()),
        }
    }

    /// Returns a lock-free [`CancelToken`] that flips synchronously when
    /// `FrameKind::Cancel` arrives on the UDS socket or the peer disconnects.
    pub fn cancel_token(&self) -> CancelToken {
        CancelToken {
            req_cancelled: self.req_cancelled.clone(),
            conn_closed: self.conn_closed.clone(),
        }
    }

    /// Returns `true` when this request was cancelled by `FrameKind::Cancel`
    /// or the underlying UDS connection closed.
    pub fn is_cancelled(&self) -> bool {
        self.req_cancelled.load(Ordering::Acquire) || self.conn_closed.load(Ordering::Acquire)
    }

    /// Set the `Finish` status code and human-readable detail emitted when
    /// this request completes.
    pub fn set_finish(&self, status: u8, detail: impl Into<String>) {
        self.status.store(status, Ordering::Relaxed);
        *self.detail.lock().unwrap() = detail.into();
    }

    /// Send a single generated token (`FrameKind::TokenDelta`).
    pub fn send(&self, tok: u32) -> Result<(), ()> {
        self.send_batch(std::slice::from_ref(&tok))
    }

    /// Send a batch of generated tokens in one frame (`TokenDelta` if `len == 1`,
    /// `TokenBatch` if `len > 1`), checking cancellation and UDS disconnect
    /// even when `tokens.is_empty()`.
    pub fn send_batch(&self, tokens: &[u32]) -> Result<(), ()> {
        if self.is_cancelled() {
            self.status.store(FINISH_CANCELLED, Ordering::Relaxed);
            return Err(());
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let res = if tokens.len() == 1 {
            send(&self.tx, FrameKind::TokenDelta, self.seq, &encode_delta(tokens[0]))
        } else {
            send(&self.tx, FrameKind::TokenBatch, self.seq, &encode_token_batch(tokens))
        };
        if res.is_err() {
            self.status.store(FINISH_CANCELLED, Ordering::Relaxed);
            return Err(());
        }
        self.sent.fetch_add(tokens.len() as u32, Ordering::Relaxed);
        self.stats.lock().unwrap().completion_tokens += tokens.len() as u64;
        Ok(())
    }

    /// Send prefix-cache metadata (`FrameKind::PrefillMeta`) once before the
    /// first generated token. Does not count toward sent tokens or stats.
    pub fn send_prefill_meta(&self, cached_tokens: u32) -> Result<(), ()> {
        if self.is_cancelled() {
            self.status.store(FINISH_CANCELLED, Ordering::Relaxed);
            return Err(());
        }
        if send(&self.tx, FrameKind::PrefillMeta, self.seq, &encode_prefill_meta(cached_tokens))
            .is_err()
        {
            self.status.store(FINISH_CANCELLED, Ordering::Relaxed);
            return Err(());
        }
        Ok(())
    }

    fn finish(&self) -> (u8, u32, String) {
        (
            self.status.load(Ordering::Relaxed),
            self.sent.load(Ordering::Relaxed),
            self.detail.lock().unwrap().clone(),
        )
    }
}

fn handle_connection(
    stream: UnixStream,
    generator: ReplyGenerator,
    ttt_handler: Option<TttHandler>,
    stats: Arc<Mutex<EngineStats>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let Ok(write_half) = stream.try_clone() else { return };
    let conn_closed = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let writer_closed = conn_closed.clone();
    let writer = std::thread::spawn(move || {
        let mut w = write_half;
        use std::io::Write;
        for bytes in rx {
            if w.write_all(&bytes).is_err() {
                writer_closed.store(true, Ordering::Release);
                break;
            }
        }
        writer_closed.store(true, Ordering::Release);
    });
    let active_cancels: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));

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
                if let Some(flag) = active_cancels.lock().unwrap().get(&seq) {
                    flag.store(true, Ordering::Release);
                }
            }
            FrameKind::SubmitTokens | FrameKind::SubmitWithParams => {
                let (params, tokens) = if kind == FrameKind::SubmitWithParams {
                    match decode_submit_with_params(&payload) {
                        Ok(v) => v,
                        Err(_) => {
                            let fin = encode_finish(FINISH_BAD_REQUEST, 0, "malformed submit_with_params payload");
                            if send(&tx, FrameKind::Finish, seq, &fin).is_err() {
                                break;
                            }
                            continue;
                        }
                    }
                } else {
                    match decode_token_request(&payload) {
                        Ok(tokens) => (SamplingParams::default(), tokens),
                        Err(_) => {
                            let fin = encode_finish(FINISH_BAD_REQUEST, 0, "malformed submit_tokens payload");
                            if send(&tx, FrameKind::Finish, seq, &fin).is_err() {
                                break;
                            }
                            continue;
                        }
                    }
                };
                {
                    let mut s = stats.lock().unwrap();
                    s.requests += 1;
                    s.prompt_tokens += tokens.len() as u64;
                }
                let req_cancelled = Arc::new(AtomicBool::new(false));
                active_cancels
                    .lock()
                    .unwrap()
                    .insert(seq, req_cancelled.clone());
                let active_cancels = active_cancels.clone();
                let conn_closed = conn_closed.clone();
                let stats = stats.clone();
                let tx = tx.clone();
                let generator_fn = generator.clone();
                std::thread::spawn(move || {
                    let reply = ReplySender::new(seq, tx.clone(), req_cancelled, conn_closed, stats);
                    generator_fn(&tokens, params, &reply);
                    let (status, sent, detail) = reply.finish();
                    active_cancels.lock().unwrap().remove(&seq);
                    let fin = encode_finish(status, sent, &detail);
                    let _ = send(&tx, FrameKind::Finish, seq, &fin);
                });
            }
            FrameKind::TttControl => {
                let handler = ttt_handler.clone();
                let tx = tx.clone();
                std::thread::spawn(move || {
                    let reply = match handler {
                        Some(f) => f(&payload),
                        None => protocol::TttReply::error(
                            503,
                            "live micro-TTT control not enabled on this daemon",
                        )
                        .encode(),
                    };
                    let _ = send(&tx, FrameKind::TttControl, seq, &reply);
                });
            }
            FrameKind::Pong | FrameKind::TokenDelta | FrameKind::TokenBatch
            | FrameKind::Finish | FrameKind::PrefillMeta => {
                // Server never expects server->client kinds inbound; ignore.
            }
        }
    }
    conn_closed.store(true, Ordering::Release);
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
            finish: None,
            cached_tokens: 0,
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
            finish: None,
            cached_tokens: 0,
        })
    }

    /// Cancel the request identified by `seq` (the handle's `seq()`).
    pub fn cancel(&mut self, seq: u64) -> ProtoResult<()> {
        write_frame(&mut self.stream, FrameKind::Cancel, seq, &[])
    }

    /// Send a JSON live Micro-TTT control payload (`FrameKind::TttControl`) and
    /// wait for the matching JSON reply frame.
    pub fn ttt_control(&mut self, request_json: &[u8]) -> ProtoResult<Vec<u8>> {
        let seq = self.next_seq();
        write_frame(&mut self.stream, FrameKind::TttControl, seq, request_json)?;
        loop {
            let (header, payload) = read_frame(&mut self.stream)?;
            if header.kind()? == FrameKind::TttControl && header.seq_id == seq {
                return Ok(payload);
            }
        }
    }
}

/// Streaming reader for one submitted request. Yields tokens until `Finish`.
pub struct StreamHandle {
    stream: UnixStream,
    seq: u64,
    pending: Vec<u32>,
    pending_idx: usize,
    finish: Option<FinishInfo>,
    cached_tokens: u32,
}

impl StreamHandle {
    /// The correlation id of this request (pass to `FerriteClient::cancel`).
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Configure the underlying UDS socket read timeout for this stream.
    pub fn set_read_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(timeout)
    }

    /// Metadata from the terminal `FrameKind::Finish` frame once received.
    pub fn finish_info(&self) -> Option<&FinishInfo> {
        self.finish.as_ref()
    }

    /// Prefix-cache hit count from the `FrameKind::PrefillMeta` frame, or `0`
    /// when the daemon sent none. Populated transparently by `next_token`.
    pub fn cached_tokens(&self) -> u32 {
        self.cached_tokens
    }

    /// Block for the next token; `None` means the stream finished.
    pub fn next_token(&mut self) -> ProtoResult<Option<u32>> {
        if self.pending_idx < self.pending.len() {
            let tok = self.pending[self.pending_idx];
            self.pending_idx += 1;
            return Ok(Some(tok));
        }
        if self.finish.is_some() {
            return Ok(None);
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
                FrameKind::Finish => {
                    let info = decode_finish(&payload)?;
                    self.finish = Some(info);
                    return Ok(None);
                }
                FrameKind::PrefillMeta => {
                    self.cached_tokens = decode_prefill_meta(&payload)?;
                    continue;
                }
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
        assert_eq!(
            stream.finish_info(),
            Some(&FinishInfo {
                status: FINISH_OK,
                sent: 7,
                detail: String::new(),
            })
        );
        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disconnect_triggers_cancel_even_with_empty_batches_and_prefill_poll() {
        use std::sync::mpsc;

        let dir = std::env::temp_dir().join(format!(
            "ferrite-uds-disconnect-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("ferrited.sock");

        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<bool>();
        let gen_fn: ReplyGenerator = Arc::new(move |_prompt, _params, reply| {
            let _ = entered_tx.send(());
            let mut saw_cancel = false;
            for _ in 0..200 {
                // Empty send_batch must detect disconnect/cancel too!
                if reply.is_cancelled() || reply.send_batch(&[]).is_err() {
                    saw_cancel = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = done_tx.send(saw_cancel);
        });
        let server = FerriteIpcServer::with_reply_generator(&sock, gen_fn).unwrap();
        let mut client = FerriteClient::connect(server.path()).unwrap();
        let stream = client.submit(&[1, 2, 3]).unwrap();

        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        // Drop both client and stream -> closes the UDS connection!
        drop(stream);
        drop(client);

        let saw_cancel = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(saw_cancel, "UDS disconnect must trigger is_cancelled and empty send_batch Err");
        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reply_generator_propagates_finish_status_and_detail() {
        use crate::protocol::{FINISH_BAD_REQUEST, FINISH_ERROR, FINISH_LENGTH};

        let dir = std::env::temp_dir().join(format!(
            "ferrite-uds-finish-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("ferrited.sock");

        let gen_fn: ReplyGenerator = Arc::new(|prompt, _params, reply| {
            if prompt.is_empty() {
                reply.set_finish(FINISH_BAD_REQUEST, "empty prompt");
                return;
            }
            if prompt[0] == 999 {
                let _ = reply.send(10);
                reply.set_finish(FINISH_ERROR, "slot failed");
                return;
            }
            let _ = reply.send_prefill_meta(2);
            let _ = reply.send_batch(&[1, 2, 3]);
            reply.set_finish(FINISH_LENGTH, "");
        });
        let server = FerriteIpcServer::with_reply_generator(&sock, gen_fn).unwrap();
        let mut client = FerriteClient::connect(server.path()).unwrap();

        let mut s1 = client.submit(&[]).unwrap();
        s1.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        assert_eq!(s1.collect_tokens().unwrap(), Vec::<u32>::new());
        assert_eq!(s1.cached_tokens(), 0, "no PrefillMeta frame sent");
        assert_eq!(
            s1.finish_info(),
            Some(&FinishInfo {
                status: FINISH_BAD_REQUEST,
                sent: 0,
                detail: "empty prompt".to_string(),
            })
        );

        let mut s2 = client.submit(&[999]).unwrap();
        assert_eq!(s2.collect_tokens().unwrap(), vec![10]);
        assert_eq!(
            s2.finish_info(),
            Some(&FinishInfo {
                status: FINISH_ERROR,
                sent: 1,
                detail: "slot failed".to_string(),
            })
        );

        let mut s3 = client.submit(&[1, 2]).unwrap();
        assert_eq!(s3.collect_tokens().unwrap(), vec![1, 2, 3]);
        assert_eq!(s3.cached_tokens(), 2, "PrefillMeta read transparently before tokens");
        assert_eq!(
            s3.finish_info(),
            Some(&FinishInfo {
                status: FINISH_LENGTH,
                sent: 3,
                detail: String::new(),
            })
        );

        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ttt_control_roundtrips_over_uds() {
        use crate::protocol::{TTT_ACTION_ADAPT, TttReply, TttRequest};

        let dir = std::env::temp_dir().join(format!(
            "ferrite-uds-ttt-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("ferrited.sock");

        let gen_fn: ReplyGenerator = Arc::new(|_prompt, _params, reply| {
            let _ = reply.send(1);
        });
        let ttt_fn: TttHandler = Arc::new(|payload| {
            let req = TttRequest::decode(payload).unwrap();
            assert_eq!(req.action, TTT_ACTION_ADAPT);
            assert_eq!(req.prompt_ids, vec![10, 20]);
            assert_eq!(req.target_ids, vec![30]);
            TttReply {
                ok: true,
                enabled: true,
                active: true,
                aql_resident: true,
                http_status: 200,
                rank: 16,
                hidden: 2048,
                steps_run: 25,
                matched_after: 1,
                target_tokens: 1,
                ..TttReply::default()
            }
            .encode()
        });
        let server = FerriteIpcServer::with_reply_and_ttt_handler(&sock, gen_fn, Some(ttt_fn)).unwrap();
        let mut client = FerriteClient::connect(server.path()).unwrap();
        let req = TttRequest {
            action: TTT_ACTION_ADAPT,
            prompt_ids: vec![10, 20],
            target_ids: vec![30],
            ..TttRequest::default()
        };
        let raw_rep = client.ttt_control(&req.encode()).unwrap();
        let rep = TttReply::decode(&raw_rep).unwrap();
        assert!(rep.ok && rep.enabled && rep.active && rep.aql_resident);
        assert_eq!(rep.rank, 16);
        assert_eq!(rep.steps_run, 25);
        assert_eq!(rep.matched_after, 1);

        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
