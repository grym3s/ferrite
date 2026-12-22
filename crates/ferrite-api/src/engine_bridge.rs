//! Engine bridge: the `FerriteEngine` worker thread + `Generator` factory that
//! wires the Wave 3 engine runner into the `ferrite-api` IPC daemon (Wave 4).
//!
//! The engine is single-threaded bookkeeping (`step_once` takes `&mut self`),
//! so the bridge owns it on one dedicated worker thread. Each `SubmitTokens`
//! gets its own generator call: the call submits the prompt to the engine and
//! relays the request's generated tokens into the UDS `sink` until the
//! request finishes. Concurrent requests share one engine (continuous
//! batching); a cancelled stream drops its relay and the worker stops
//! scheduling that request.
//!
//! No HTTP/JSON here (ADR 0001): `ferrite-runtime` and `ferrite-weights` are
//! zero-HTTP core crates, so this module keeps `ferrite-api` pure.

use std::sync::mpsc;
use std::thread;

use ferrite_runtime::{EngineError, ExecutionBackend, PriorityBand, FerriteEngine, RequestId};

use crate::uds::Generator;

/// Default generation budget per request. Protocol v1 `SubmitTokens` carries
/// prompt token ids only — no max-tokens field — so the daemon picks the
/// budget; `ferrite-compat`'s HTTP shim caps streams client-side via
/// `max_tokens`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 64;

/// Priority band for every bridged request (FIFO within the band).
const BRIDGE_PRIORITY: PriorityBand = 0;

/// Message from a per-request generator thread to the engine worker.
enum EngineCmd {
    /// Submit a prompt; `reply` streams this request's generated tokens.
    Submit { prompt: Vec<u32>, reply: mpsc::Sender<u32> },
}

/// Build the [`Generator`] that bridges a fresh engine into `FerriteIpcServer`,
/// spawning the engine worker on a dedicated thread.
///
/// The worker thread runs until every `Sender` clone is dropped (server
/// drop). Each generator call blocks its caller thread (the UDS
/// per-request thread) until the request finishes or the sink reports
/// cancel/peer-gone. Requires `B: Send` — the dry-run backend qualifies;
/// the live `gfx1201` backend holds raw HIP handles and is `!Send`, so the
/// `ferrited --live-gpu` path uses [`engine_generator_split`] and runs the
/// worker on the main thread instead.
pub fn engine_generator<B: ExecutionBackend + Send + 'static>(engine: FerriteEngine<B>) -> Generator {
    let (generator, worker) = engine_generator_split(engine);
    thread::spawn(move || worker.run());
    generator
}

/// The engine half of [`engine_generator_split`]: call [`EngineWorker::run`]
/// on the thread that owns the engine (the live backend is `!Send`).
pub struct EngineWorker<B: ExecutionBackend> {
    engine: FerriteEngine<B>,
    cmd_rx: mpsc::Receiver<EngineCmd>,
}

impl<B: ExecutionBackend> EngineWorker<B> {
    /// Run the engine loop on the calling thread until every generator
    /// `Sender` clone is dropped.
    pub fn run(self) {
        engine_worker(self.engine, self.cmd_rx);
    }
}

/// Split the bridge into a `Generator` (Send+Sync: it only captures the
/// command `Sender`) and an [`EngineWorker`] the caller runs wherever the
/// engine may live. This is the seam for `!Send` backends.
pub fn engine_generator_split<B: ExecutionBackend>(
    engine: FerriteEngine<B>,
) -> (Generator, EngineWorker<B>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCmd>();
    let generator: Generator = std::sync::Arc::new(move |prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
        let (reply_tx, reply_rx) = mpsc::channel::<u32>();
        if cmd_tx
            .send(EngineCmd::Submit { prompt: prompt.to_vec(), reply: reply_tx })
            .is_err()
        {
            return; // worker gone
        }
        for token in reply_rx {
            if !sink(token) {
                return; // cancelled or peer gone: drop the relay sender
            }
        }
    });
    (generator, EngineWorker { engine, cmd_rx })
}

/// The engine worker: owns the engine, multiplexes all live requests, and
/// routes each produced token to its request's reply channel.
fn engine_worker<B: ExecutionBackend>(
    mut engine: FerriteEngine<B>,
    cmd_rx: mpsc::Receiver<EngineCmd>,
) {
    // Live requests: (RequestId, reply sender), in submission order.
    let mut live: Vec<(RequestId, mpsc::Sender<u32>)> = Vec::new();
    loop {
        // 1. Drain pending commands (non-blocking while requests run).
        while let Ok(cmd) = cmd_rx.try_recv() {
            let EngineCmd::Submit { prompt, reply } = cmd;
            let req = engine.submit_request(prompt, DEFAULT_MAX_NEW_TOKENS, BRIDGE_PRIORITY);
            live.push((req, reply));
        }

        // 2. One engine step; route every produced token to its request.
        let outcome = match engine.step_once() {
            Ok(Some(outcome)) => Some(outcome),
            Ok(None) => {
                if live.is_empty() {
                    // Idle: block for the next command instead of spinning.
                    // The worker ends when every `Sender` clone is dropped
                    // (server + generator threads gone).
                    match cmd_rx.recv() {
                        Ok(EngineCmd::Submit { prompt, reply }) => {
                            let req = engine.submit_request(prompt, DEFAULT_MAX_NEW_TOKENS, BRIDGE_PRIORITY);
                            live.push((req, reply));
                        }
                        Err(_) => return,
                    }
                    continue;
                }
                // Nothing schedulable this tick (KV pressure): retry softly.
                None
            }
            Err(EngineError::EmptyBatch) => None,
            Err(e) => {
                eprintln!("ferrited: engine step failed: {e}");
                None
            }
        };
        let Some(outcome) = outcome else {
            if !live.is_empty() {
                thread::sleep(std::time::Duration::from_millis(1));
            }
            continue;
        };

        // `StepOutcome.tokens` is ordered like the step's batch rows:
        // decode rows first, then prefill rows (engine contract).
        let Some(batch) = engine.last_batch() else { continue };
        let mut row_reqs: Vec<RequestId> = Vec::with_capacity(outcome.tokens.len());
        row_reqs.extend(batch.decode.iter().map(|r| r.req));
        row_reqs.extend(batch.prefill.iter().map(|r| r.req));
        for (&req, &token) in row_reqs.iter().zip(outcome.tokens.iter()) {
            let Some(pos) = live.iter().position(|(r, _)| *r == req) else { continue };
            let (_, reply) = &live[pos];
            if reply.send(token).is_err() {
                // Generator gone (cancel / peer vanished): stop relaying.
                live.remove(pos);
            }
        }

        // 3. Drop requests that finished or lost their relay.
        live.retain(|(req, _)| {
            engine
                .scheduler
                .phase(*req)
                .map(|p| p != ferrite_runtime::RequestPhase::Finished)
                .unwrap_or(false)
        });
    }
}