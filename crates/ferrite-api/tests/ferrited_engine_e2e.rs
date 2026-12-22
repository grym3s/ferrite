//! End-to-end integration: wire `FerriteIpcServer` directly to
//! `FerriteEngine<DryRunBackend>` through the engine bridge on a temp UDS
//! socket, drive `Ping` + `SubmitTokens -> TokenDelta* -> Finish` through
//! `FerriteClient`, verify the exact generated token count and the daemon
//! `Stats` counters, then clean up the socket.

use std::path::PathBuf;

use ferrite_api::engine_bridge::{DEFAULT_MAX_NEW_TOKENS, engine_generator};
use ferrite_api::{FerriteClient, FerriteIpcServer};
use ferrite_runtime::{DryRunBackend, EngineConfig, Qwen4ModelConfig, FerriteEngine, SchedulerConfig};

/// Temp socket dir; removes itself (and the socket) on drop.
struct TempSock(PathBuf);

impl TempSock {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ferrite-api-e2e-{}-{}-{}",
            std::process::id(),
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempSock(dir.join("ferrited.sock"))
    }
}

impl Drop for TempSock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
    }
}

/// Tiny deterministic config (same shape as the runtime engine tests):
/// 2 trunk layers, small vocab, pure target-token stepping.
fn tiny_cfg() -> Qwen4ModelConfig {
    Qwen4ModelConfig {
        n_layers: 2,
        hidden_size: 128,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 64,
        hc_count: 2,
        n_experts: 8,
        experts_top_k: 2,
        n_k_heads: 1,
        n_v_heads: 1,
        ple_layer: 1,
        dflash2_layers: 0,
        vocab_size: 64,
        rope_theta: 1.0e7,
    }
}

fn tiny_engine() -> FerriteEngine<DryRunBackend> {
    let cfg = tiny_cfg();
    // kv_pages 64 (256-token pool, same budget as the runtime engine tests):
    // the runtime never frees preempted pages, so a single request must fit
    // prompt + max_new inside the pool or it deadlocks in `Waiting`.
    FerriteEngine::new(
        cfg.clone(),
        EngineConfig { kv_pages: 64, ..EngineConfig::tiny() },
        SchedulerConfig::default(),
        DryRunBackend::new(&cfg),
    )
}

#[test]
fn engine_bridge_streams_exact_tokens_and_stats() {
    let sock = TempSock::new("bridge");
    let server = FerriteIpcServer::with_generator(&sock.0, engine_generator(tiny_engine())).unwrap();
    let mut client = FerriteClient::connect(server.path()).unwrap();

    // Liveness probe first.
    let rtt = client.ping().unwrap();
    assert!(rtt.as_secs() < 1, "ping RTT {rtt:?} too slow");

    // One request: the bridge must generate exactly DEFAULT_MAX_NEW_TOKENS.
    let prompt_a = vec![11u32, 12, 13, 14, 15, 16, 17, 18];
    let mut stream_a = client.submit(&prompt_a).unwrap();
    let tokens_a = stream_a.collect_tokens().unwrap();
    assert_eq!(
        tokens_a.len(),
        DEFAULT_MAX_NEW_TOKENS,
        "request A must generate exactly max_new tokens"
    );
    assert!(tokens_a.iter().all(|&t| (t as usize) < 64), "tokens stay inside the tiny vocab");

    // A second request on the same connection streams independently.
    let prompt_b = vec![21u32, 22, 23, 24];
    let mut stream_b = client.submit(&prompt_b).unwrap();
    let tokens_b = stream_b.collect_tokens().unwrap();
    assert_eq!(tokens_b.len(), DEFAULT_MAX_NEW_TOKENS);

    // Daemon-global counters mirror both requests exactly.
    let stats = client.stats().unwrap();
    assert_eq!(stats.requests, 2);
    assert_eq!(stats.prompt_tokens, (prompt_a.len() + prompt_b.len()) as u64);
    assert_eq!(stats.completion_tokens, (2 * DEFAULT_MAX_NEW_TOKENS) as u64);

    // Shutdown unlinks the socket file.
    server.shutdown().unwrap();
    drop(client);
    assert!(!sock.0.exists(), "socket file must be removed on shutdown");
}