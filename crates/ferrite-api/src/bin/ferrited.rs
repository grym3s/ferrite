//! `ferrited` — the standalone ferrite IPC daemon (Wave 4 Slice B).
//!
//! Binds `FerriteIpcServer` on a Unix Domain Socket and bridges its streaming
//! `Generator` to `FerriteEngine::submit_request` + `step_once` (via
//! `ferrite_api::engine_bridge`), so generated token ids stream out as
//! `TokenDelta` frames followed by a `Finish` frame. Zero HTTP/JSON on the
//! wire (ADR 0001): `ferrite-runtime` and `ferrite-weights` are zero-HTTP core
//! crates, so this binary keeps `ferrite-api` pure.
//!
//! Usage:
//!   ferrited [--socket <path>] [--model <rad_path>] [--dry-run]
//!        [--max-seqs <1..8>] [--check] [--live-gpu]
//!        [--prompt <TEXT> [--max-tokens <N>] [--lean-graph]]
//!
//! `--check` validates the model/config and exits 0 without serving.
//!
//! `--live-gpu` serves on the real `gfx1201` card through
//! `Gfx1201LiveBackend`. FAIL-CLOSED (ADR 0004): it refuses to start
//! unless `FERRITE_REQUIRE_GPU=1` is set in the environment, then takes an
//! exclusive non-blocking `flock /tmp/ferrite-gfx1201.lock` before it
//! touches any GPU device.
//!
//! Wave 77A: the live serve path runs the production engine — the exact
//! gfx1201 trunk + DFlash2 speculative decode (C=1) — with chunked prefill
//! for arbitrary prompts, per-request state reset, token streaming, EOS /
//! budget / cancel stop rules, and one telemetry line per request
//! (`FERRITE_SERVE_MAX_TOKENS` default 2048).
//!
//! `--prompt <TEXT>` runs one-shot generation and exits instead of
//! serving: `--prompt ... --dry-run` is the CPU-only reference path
//! (live `.rad` tokenizer + BF16 embedding lookup + 40-layer binding
//! verification + `DryRunBackend`), and `--prompt ... --live-gpu` runs on
//! the real `gfx1201` card behind the fail-closed gates below plus the
//! >= 21.0 GiB free-VRAM preflight (Gate 4): with the live service active
//! the run refuses before any weight byte moves, GPU untouched.
//!
//! Wave 17 Slice B: the live `--prompt` path resolves its bindings over
//! the REPACKED device layout (exact companion scale addresses), streams
//! every tensor through `stream_prepared_chunks`, and runs the 533-launch
//! FULL-TRUNK graph by default; `--lean-graph` opts back into the
//! 212-launch lean tape for A/B timing. The run prints upload ms + GiB/s,
//! TTFT, per-step latency and average decode tok/s.
//!
//! Safety guard tests: `cargo test -p ferrite-api --bin ferrited`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

use ferrite_api::engine_bridge::engine_generator;
use ferrite_api::uds::FerriteIpcServer;
use ferrite_api::SamplingParams;
use ferrite_hal::arena::StepControlSlot;
use ferrite_hal::hip_ffi::{HipRuntime, PinnedHost, select_gfx1201_device};
use ferrite_runtime::{
    DryRunBackend, EngineConfig, Gfx1201LiveBackend, LoadedKernelTable, ModelWeightBindings,
    PleNgramGatherer, PleSeam, PleState, Qwen4ModelConfig, FerriteEngine, RecurrentCheckpoint,
    RequestPhase, SchedulerConfig,
};
use ferrite_weights::{
    RadContainer, RadTokenEmbeddingLookup, RadTokenizer, VRAM_ALIGN, WeightUploadPlan,
    decode_bf16_to_f32_slice,
};

/// Default UDS path when `--socket` is absent.
const DEFAULT_SOCKET: &str = "/tmp/ferrited.sock";
/// Default concurrent-sequence budget (scheduler clamps 1..=8).
const DEFAULT_MAX_SEQS: usize = 4;
/// Default decode-token budget for one-shot `--prompt` runs.
const DEFAULT_MAX_TOKENS: usize = 16;
/// AGENTS.md §1.4 / ADR 0004: every live gfx1201 run holds this lock.
const GFX1201_LOCK: &str = "/tmp/ferrite-gfx1201.lock";
/// Extra arena bytes past the weight total: covers the backend's startup
/// carves (control slot + PLE injection + sampled-token slices) and leaves
/// headroom for the device-plane KV when the ghost consumer lands.
const LIVE_ARENA_SLACK: usize = 16 * 1024 * 1024;
/// Gate 4 (ADR 0004): minimum free VRAM the live one-shot run needs
/// (19.93 GiB resident weights + activation scratch + KV) before it may
/// touch the card. Below this the run fails closed, GPU untouched.
const MIN_FREE_VRAM_GIB: f64 = 21.0;
/// RDNA 4 / R9700 PCI device id the Gate 4 sysfs scan matches (`AGENTS.md §1.3`).
const GFX1201_PCI_DEVICE: &str = "0x7551";
/// Cap on the one-shot live prefill batch (backend scratch is carved for
/// 64 rows; longer prompts are refused before any GPU work).
const MAX_LIVE_PROMPT_TOKENS: usize = 64;
/// Wave 17 Slice B: the live one-shot sizes its arena from the REPACKED
/// device layout; this is the minimum weight-region reservation past the
/// repacked span when the scratch demand is smaller (KV / headroom for the
/// ghost consumer, same spirit as `LIVE_ARENA_SLACK`).
const WEIGHT_RESERVE_SLACK: usize = 16 * 1024 * 1024;
/// Wave 24B: the exact trunk's prefill chunk width. The per-token conv /
/// gated-norm stages make a long prefill chunk expensive; 8 tokens keep a
/// chunk inside the PLE conv window (`PLE_HIST + 1 = 10`) and the exact
/// scratch carve small. `start_pos` tracks the running position across
/// chunks and decode steps.
const EXACT_PREFILL_CHUNK: usize = 8;

/// Wave 82: wide live-serve prefill chunk width (`DEFAULT_SERVE_PREFILL_CHUNK = 1024`,
/// carve capacity `SERVE_MAX_T = 2048`; `FERRITE_PREFILL_CHUNK` overrides in `1..=SERVE_MAX_T`).
/// Cuts trunk weight reads 4-8x further vs T=256 with M=64 MoE + C=64 WY GDN while
/// keeping score scratch dynamically windowed inside `qsa_idx_scores_f32`.
const DEFAULT_SERVE_PREFILL_CHUNK: usize = 1024;

/// Wave 79B: the live-serve prefill chunk width from `FERRITE_PREFILL_CHUNK`
/// (default [`DEFAULT_SERVE_PREFILL_CHUNK`]).
fn serve_prefill_chunk() -> usize {
    std::env::var("FERRITE_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| (1..=SERVE_MAX_T).contains(v))
        .unwrap_or(DEFAULT_SERVE_PREFILL_CHUNK)
}

/// Wave 79B: the DFlash2 tap-ingest skip predicate for the serve prefill.
/// `hi` is a prefill chunk's END position (exclusive, absolute); the
/// drafter's sliding window holds only the last `df_window` tokens, so a
/// chunk ending at or before `prompt_len - df_window` is evicted or
/// compacted away before the first draft step — ingesting it is pure
/// launch overhead. Chunks inside the window (and every chunk of a prompt
/// shorter than the window) still ingest.
fn should_ingest_prefill_chunk(hi: usize, prompt_len: usize, df_window: usize) -> bool {
    hi > prompt_len.saturating_sub(df_window)
}

/// Wave 79B: the `<= n_ctx_cap`-token tap-ingest slices of one prefill
/// chunk. [`Dflash2Runner::ingest_context_taps`](ferrite_runtime::dflash2_runner::Dflash2Runner::ingest_context_taps)
/// takes at most `DF_BLOCK` rows per call and reads rows `0..n` from
/// `taps_dev`, whose row stride is `taps_row_stride` bytes; slice `k`
/// therefore ingests the chunk tokens
/// `[k * n_ctx_cap, min((k + 1) * n_ctx_cap, chunk_len))` from
/// `taps_dev + k * n_ctx_cap * taps_row_stride` at absolute positions
/// `chunk_start + k * n_ctx_cap .. chunk_start + min((k + 1) * n_ctx_cap, chunk_len)`.
/// The last chunk of a prompt may be short (its tail slice carries the
/// remainder). Returns `(row_offset_bytes, n_ctx, end_position)`.
fn prefill_ingest_slices(
    chunk_start: usize,
    chunk_len: usize,
    n_ctx_cap: usize,
    taps_row_stride: usize,
) -> Vec<(u64, usize, usize)> {
    let mut out = Vec::with_capacity(chunk_len.div_ceil(n_ctx_cap));
    let mut off = 0usize;
    while off < chunk_len {
        let n = n_ctx_cap.min(chunk_len - off);
        out.push((
            (off * taps_row_stride) as u64,
            n,
            chunk_start + off + n,
        ));
        off += n;
    }
    out
}

/// Wave 77A: live serve — per-request decode budget (`FERRITE_SERVE_MAX_TOKENS`
/// overrides; a request also stops on its client vanishing or an EOS token).
const DEFAULT_SERVE_MAX_TOKENS: usize = 2048;
/// Wave 77A: live serve — prompt length cap. Wave 78B: raised to the full
/// serve context (`FERRITE_MAX_CONTEXT`, default 655,360 tokens) so a multi-turn
/// agent session's growing prompt is never refused; the prefix cache
/// keeps the re-prefill cost off the critical path.
const DEFAULT_SERVE_MAX_PROMPT_TOKENS: usize = 655_360;

/// Wave 78B: the live-serve prompt cap from `FERRITE_MAX_CONTEXT` (default
/// [`DEFAULT_SERVE_MAX_PROMPT_TOKENS`]).
fn serve_max_prompt_tokens() -> usize {
    std::env::var("FERRITE_MAX_CONTEXT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(DEFAULT_SERVE_MAX_PROMPT_TOKENS)
}

/// Ferrite v0.2: default and hard cap for live continuous-batching slots (`1..=4`).
const DEFAULT_SERVE_MAX_SEQS: usize = 4;
const MAX_SERVE_SEQS: usize = 4;

fn serve_max_seqs_from_val(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, MAX_SERVE_SEQS))
        .unwrap_or(DEFAULT_SERVE_MAX_SEQS)
}

/// Ferrite v0.2: live-serve concurrent sequence slot budget from
/// `FERRITE_MAX_SEQS` (default `4`, clamped `1..=4`).
fn serve_max_seqs() -> usize {
    let env = std::env::var("FERRITE_MAX_SEQS").ok();
    serve_max_seqs_from_val(env.as_deref())
}

/// Wave 81: live serve backend row capacity widened from 32 to 256 for fast
/// long-context prefill (4-8x fewer trunk weight passes).
const SERVE_MAX_T: usize = 2048;

/// Wave 39B: the exact-trunk live backend's row capacity (`max_t`). The
/// prefill chunks at `EXACT_PREFILL_CHUNK` rows, `--batch-seqs C` lockstep
/// decode runs `T = C` rows, and the DFlash2 verify step submits ONE
/// batched `T = C * EXACT_PREFILL_CHUNK` launch (each sequence owns an
/// 8-row block), so the carve must cover the widest of the three.
fn exact_live_max_t(prompt_len: usize, batch_seqs: usize, dflash2: bool) -> usize {
    prompt_len
        .min(EXACT_PREFILL_CHUNK)
        .max(batch_seqs)
        // Wave 32A/38B: the batched speculative verify block is
        // T = batch_seqs * EXACT_PREFILL_CHUNK rows.
        .max(if dflash2 { batch_seqs * EXACT_PREFILL_CHUNK } else { 1 })
}

/// Parsed command line.
struct Args {
    socket: PathBuf,
    model: Option<PathBuf>,
    dry_run: bool,
    max_seqs: usize,
    check: bool,
    live_gpu: bool,
    /// Ferrite v0.3 Tier 2 (live): `--lora <safetensors>` loads and activates
    /// one LoRA adapter into the serving backend (base weights stay frozen;
    /// set `FERRITE_LORA_FP8=1` for the cooperative Wave32 FP8 path).
    lora: Option<PathBuf>,
    prompt: Option<String>,
    max_tokens: usize,
    lean_graph: bool,
    /// Wave 29A: lockstep batched-decode sequence count C (1 = the
    /// single-sequence path; 2..=16 runs C concurrent sequences at batch
    /// width T = C per decode step with the grouped-M16 MoE). With live serve
    /// (`--live-gpu` without `--prompt`), caps `C` in `1..=4`.
    batch_seqs: usize,
    /// Whether `--batch-seqs` was explicitly supplied on the command line.
    batch_seqs_set: bool,
    /// Wave 32A: run one-shot `--prompt --live-gpu` decode with the
    /// lossless 5-layer DFlash2 speculative path (chain mode only: exact
    /// trunk, `--batch-seqs 1`).
    dflash2: bool,
    /// Wave 44B: run N complete warm-up generations before the final
    /// timed one-shot generation (`--prompt --live-gpu` only; 0 = the
    /// unchanged cold-start behavior). Warm-up resets the trunk state
    /// planes + the DFlash2 runner windows and discards its timings.
    warmup_runs: usize,
    /// Wave 56B: shrink the DFlash2 verify block per step with the
    /// adaptive acceptance stop rule (`AdaptiveDraft`). Requires
    /// `--dflash2`; default off (fixed 7-draft block). Wave 57B: works at
    /// `--batch-seqs 1..=4` — each sequence keeps its own estimator and the
    /// packed block width is `1 + max(K_seq)` over the active sequences.
    adaptive_draft: bool,
    /// Wave 57B: verifies a depth estimate must age before the depth may
    /// move (`AdaptiveDraft.hold`). Default 8;
    /// 4 adapts short generations by step 4-5. Requires `--adaptive-draft`.
    adaptive_hold: usize,
    /// Wave 76B: wire the online `DraftPolicy` + suffix/series lookup into
    /// the C=1 `--dflash2` loop: per round the policy picks between
    /// verifying a suffix/series proposal with the GPU draft skipped, the
    /// GPU DFlash2 draft at a policy-chosen width, or a plain T=1 round
    /// when drafting loses to plain decode. Default off (also
    /// `FERRITE_DRAFT_POLICY=1`); requires `--dflash2 --batch-seqs 1`.
    draft_policy: bool,
}

/// Wave 56B: adaptive K_draft for the C=1 DFlash2 verify block.
///
/// With `draft-window: adaptive`, the DFlash2 block drafter always drafts
/// the full block in ONE pass (depth is nearly free), and the adaptive policy
/// only shrinks the VERIFY prefix each step. This implements the
/// per-sequence stop rule: a smoothed conditional acceptance `a_d` per
/// draft position (prior 0.8 optimistic, EMA half-life 16 verifies), and
/// the stop = the deepest draft whose emission product `prod_{j<=d} a_j`
/// is at least 0.1, moved only past an 8-verify hold.
///
/// Losslessness: the verify block is causal (row i attends rows <= i), so
/// the committed prefix of a shorter block is identical to the full
/// block's; every committed token is still the trunk's own argmax.
struct AdaptiveDraft {
    a: [f64; ADAPT_MAX_K],
    k: usize,
    held: usize,
    /// Wave 57B: tunable move gate (verifies an estimate must age before
    /// the depth may move). Default is 8; short generations want less.
    hold: usize,
    /// Wave 78B / Wave 89: floor for the stop rule. Wave 89 restored default
    /// to 3 (`T = 4`, avoiding the `T=3` unfused HC cliff while unlocking
    /// prewarmed `T = 4, 5, 6, 7, 8`).
    min_k: usize,
    /// Unbiased right-censored Geometric MLE sufficient statistics:
    /// `p_hat = ema_acc / ema_trials` where `trials = accepted + 1` on reject
    /// and `trials = drafted` on full acceptance (right-censored). Unlike
    /// per-position `a[d]`, this cancels the `(1 - p^k)/(1 - p)` censoring
    /// factor identically for every `k` and recovers immediately from `k = 3`.
    ema_acc: f64,
    ema_trials: f64,
    /// Matched right-censored EMA of DFlash2 actual accepts vs predicted
    /// confidence sum (`ema_df_acc / ema_df_pred`) for online calibration of
    /// `gamma` when a fine-tuned trunk diverges from a frozen drafter.
    ema_df_acc: f64,
    ema_df_pred: f64,
}

const ADAPT_MAX_K: usize = 7;
const ADAPT_HOLD: usize = 8;
const ADAPT_MIN_CHANCE: f64 = 0.1;
/// Wave 78B / Wave 89: default minimum adaptive verify depth (T = 1 + K = 4 rows;
/// `FERRITE_ADAPTIVE_MIN_K` overrides, clamped to 1..=ADAPT_MAX_K).
const ADAPT_MIN_K: usize = 3;

/// Wave 78B: the adaptive-depth floor from `FERRITE_ADAPTIVE_MIN_K` (default
/// [`ADAPT_MIN_K`]); invalid or out-of-range values fall back to the default.
fn adapt_min_k() -> usize {
    std::env::var("FERRITE_ADAPTIVE_MIN_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|k| (1..=ADAPT_MAX_K).contains(k))
        .unwrap_or(ADAPT_MIN_K)
}

impl Default for AdaptiveDraft {
    fn default() -> Self {
        Self::with_hold(ADAPT_HOLD)
    }
}

impl AdaptiveDraft {
    fn with_hold(hold: usize) -> Self {
        Self::with_min(hold, adapt_min_k())
    }

    /// Explicit floor (`min_k = 1` disables the Wave 78B clamp and exposes
    /// the raw stop rule for testing).
    fn with_min(hold: usize, min_k: usize) -> Self {
        Self {
            a: [0.8; ADAPT_MAX_K],
            k: ADAPT_MAX_K,
            held: 0,
            hold: hold.max(1),
            min_k: min_k.clamp(1, ADAPT_MAX_K),
            // Weak neutral prior at p0 = 0.60 (2.0 effective trials) and
            // gamma0 = 0.90 (1.2 / 1.3333): immediately avoids wasted T=32
            // M-tile-cliff startup steps at C=4 while starting at k=4..5 on
            // C=1 and calibrating online within 4-6 verifies.
            ema_acc: 1.2,
            ema_trials: 2.0,
            ema_df_acc: 1.2,
            ema_df_pred: 1.2 / 0.90,
        }
    }

    /// One verify result: `drafted` drafts were verified, `accepted` of
    /// them were accepted (prefix). Updates the position estimates and,
    /// past the hold, moves the depth to the stop rule's answer.
    fn observe(&mut self, drafted: usize, accepted: usize) {
        self.observe_with_confs(drafted, accepted, None);
    }

    /// Same as [`Self::observe`], plus matched online drafter confidence
    /// calibration when `confs` carries the step's DFlash2 probabilities.
    fn observe_with_confs(&mut self, drafted: usize, accepted: usize, confs: Option<&[f32]>) {
        let d_cap = drafted.min(ADAPT_MAX_K);
        let acc_cap = accepted.min(d_cap);
        // Right-censored Geometric MLE update (EMA alpha = 0.12, half-life ~5.4 steps).
        let trials = if acc_cap < d_cap { acc_cap + 1 } else { d_cap };
        if trials > 0 {
            const MLE_ALPHA: f64 = 0.12;
            self.ema_acc += MLE_ALPHA * (acc_cap as f64 - self.ema_acc);
            self.ema_trials += MLE_ALPHA * (trials as f64 - self.ema_trials);
            if let Some(c) = confs {
                let pred_sum: f64 = c
                    .iter()
                    .take(trials)
                    .map(|&v| (v as f64).clamp(0.0, 1.0))
                    .sum();
                self.ema_df_acc += MLE_ALPHA * (acc_cap as f64 - self.ema_df_acc);
                self.ema_df_pred += MLE_ALPHA * (pred_sum - self.ema_df_pred);
            }
        }
        // Half-life = 16 verifies: w = 1 - 2^(-1/16).
        let w = 1.0 - 0.5f64.powf(1.0 / 16.0);
        for d in 1..=d_cap {
            let y = if accepted >= d { 1.0 } else { 0.0 };
            self.a[d - 1] += w * (y - self.a[d - 1]);
        }
        self.held += 1;
        if self.held < self.hold {
            return;
        }
        let mut prod = 1.0;
        let mut stop = 1usize;
        for d in 0..ADAPT_MAX_K {
            prod *= self.a[d];
            if prod < ADAPT_MIN_CHANCE {
                break;
            }
            stop = d + 1;
        }
        // Wave 78B / Wave 88: honor the configured adaptive depth floor.
        let stop = stop.max(self.min_k);
        if stop != self.k {
            self.k = stop;
            self.held = 0;
        }
    }

    /// Drafts to verify on the next step (the block carries 1 + K rows).
    fn next_k(&self) -> usize {
        self.k
    }

    /// Unbiased right-censored Geometric MLE per-token acceptance probability.
    fn p_hat(&self) -> f64 {
        (self.ema_acc / self.ema_trials.max(1e-6)).clamp(0.05, 0.98)
    }

    /// Online calibrated confidence multiplier (`ema_df_acc / ema_df_pred`),
    /// clamped to `0.55..=base_gamma`. Stays near `base_gamma` (`0.90`) on
    /// well-calibrated prompts and smoothly shrinks when a fine-tuned trunk
    /// causes a frozen drafter to be overconfident.
    fn calibrated_gamma(&self, base_gamma: f64) -> f64 {
        (self.ema_df_acc / self.ema_df_pred.max(1e-6)).clamp(0.55, base_gamma)
    }

    /// Throughput-optimal C=1 verify draft depth (`min_k..=7`) using calibrated
    /// RDNA4 (gfx1201) step latency and expected committed tokens `(1-p^(k+1))/(1-p)`.
    fn optimal_k_c1(&self, seq_pos: usize) -> usize {
        if !adapt_mle_enabled() {
            return self.next_k();
        }
        let p = self.p_hat();
        let mut best_k = self.min_k;
        let mut best_tps = -1.0f64;
        for k in self.min_k..=ADAPT_MAX_K {
            let step_ms = rdna4_c1_step_ms(k, seq_pos);
            let tps = expected_committed_geom(k, p) / step_ms;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }
}

/// Calibrated RDNA4 (gfx1201) C=1 speculative decode step latency (ms)
/// including sunk async draft wait (~1.08ms), measured live with 64-CU QSA
/// pair split-KV and fused HC across `T = 2..=8` (`d = 1..=7`).
fn rdna4_c1_step_ms(d: usize, seq_pos: usize) -> f64 {
    if seq_pos > 8192 {
        match d {
            0 | 1 => 8.97,
            2 => 9.53,
            _ => 9.85 + 0.36 * (d as f64 - 3.0),
        }
    } else {
        match d {
            0 | 1 => 8.20,
            2 => 8.70,
            _ => 9.05 + 0.38 * (d as f64 - 3.0),
        }
    }
}

/// Expected committed tokens per speculative verify step (`1 + E[accepted]`)
/// under a Geometric(`p`) draft acceptance model with draft depth `k`.
fn expected_committed_geom(k: usize, p: f64) -> f64 {
    if (1.0 - p).abs() < 1e-6 {
        (k + 1) as f64
    } else {
        (1.0 - p.powi((k + 1) as i32)) / (1.0 - p)
    }
}

/// Calibrated RDNA4 (gfx1201) batched decode step latency (ms) explicitly
/// modeling the `T <= 16` vs `T > 16` 16x16x16 WMMA M-tile + `lm_head_t32` cliff.
fn rdna4_batch_step_ms(c: usize, k: usize) -> f64 {
    let t = (c * (k + 1)) as f64;
    match c {
        0 | 1 => 9.96 + 0.54 * (k as f64 - 3.0),
        2 => {
            if t <= 16.0 {
                11.80 + 0.34 * (t - 8.0)
            } else {
                14.52 + 1.90 + 0.42 * (t - 16.0)
            }
        }
        3 => {
            if t <= 16.0 {
                14.80 + 0.30 * (t - 12.0)
            } else {
                // Empirical AQL `C=3`: T=15: 15.70ms, T=18 (k=5, 3*5<=16 single Stage-B tile): 17.20ms.
                16.20 + 0.50 * (t - 16.0)
            }
        }
        _ => {
            if t <= 16.0 {
                16.70 + 0.36 * (t - 16.0)
            } else {
                // Empirical AQL `C=4` (`E24a2` live telemetry, sunk `draft_w=1.52ms`):
                // T=16: 16.70ms, T=20: 18.47ms (+10.6% true marginal hurdle), T=24: 20.24ms.
                16.70 + 0.4425 * (t - 16.0)
            }
        }
    }
}

/// Hardware M-tile-aware batched verify draft depth `k* in min_k..=7`
/// maximizing total pooled throughput `sum_i E[tok(k, p_i)] / T_step(C, k)`.
fn optimal_k_batch(p_hats: &[f64], c: usize, min_k: usize) -> usize {
    let lo = min_k.clamp(1, ADAPT_MAX_K);
    let mut best_k = lo;
    let mut best_tps = -1.0f64;
    for k in lo..=ADAPT_MAX_K {
        let sum_tok: f64 = p_hats.iter().map(|&p| expected_committed_geom(k, p)).sum();
        let tps = sum_tok / rdna4_batch_step_ms(c, k);
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
        }
    }
    best_k
}

fn adapt_mle_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRITE_ADAPT_MLE").map(|v| v != "0").unwrap_or(true))
}

fn conf_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRITE_CONF_GATE").map(|v| v != "0").unwrap_or(true))
}

fn batch_conf_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FERRITE_BATCH_CONF_GATE")
            .map(|v| v != "0")
            .unwrap_or_else(|_| conf_gate_enabled())
    })
}

fn conf_gate_gamma_override() -> Option<f64> {
    static GAMMA: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *GAMMA.get_or_init(|| {
        std::env::var("FERRITE_CONF_GAMMA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|g| g.is_finite() && *g > 0.1 && *g <= 1.05)
    })
}

fn conf_gate_gamma() -> f64 {
    conf_gate_gamma_override().unwrap_or(0.90)
}

/// Information-theoretic DFlash2 draft depth ceiling before zero-lag
/// confidence truncation: at `C = 1` all `k = 1..=7` fit in ONE 16-row Stage-B
/// WMMA tile (overlapped with anchor PLE + prestage), so keep `cap >= 6` even
/// at low `p_hat` to unlock high-confidence `k = 4..7` bursts while allowing
/// `optimal_k_from_conf_c1` to shrink down to `k = 1..2` on hard tokens.
fn conf_gate_draft_cap(p_hat: f64, min_k: usize) -> usize {
    let cap = if p_hat < 0.35 {
        6
    } else {
        ADAPT_MAX_K
    };
    cap.max(min_k.clamp(1, ADAPT_MAX_K))
}

/// Minimum C=1 verify draft depth for zero-lag confidence gating (`T = 1 + k`).
/// Independent of `FERRITE_ADAPTIVE_MIN_K` (which floors `C >= 2` batches at
/// `k = 3`, `T = 16` WMMA M-tile): `FERRITE_C1_ADAPTIVE_MIN_K` defaults to `1`
/// so prewarmed fused-HC `T = 2..=3` + 64-CU QSA unlock sub-9ms hard steps.
fn c1_conf_min_k(_seq_min_k: usize) -> usize {
    std::env::var("FERRITE_C1_ADAPTIVE_MIN_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|k| (1..=ADAPT_MAX_K).contains(k))
        .unwrap_or(1)
}

/// Zero-lag per-step optimal draft count `k* in min_k..=k_draft` using DFlash2's
/// exact top-16 selector softmax probabilities `confs[0..k_draft]` (calibrated
/// by `gamma`), maximizing `E[committed(d)] / T_step(1, d, seq_pos)`.
fn optimal_k_from_conf_c1(
    confs: &[f32],
    k_draft: usize,
    min_k: usize,
    seq_pos: usize,
    gamma: f64,
) -> usize {
    let hi = k_draft.clamp(1, ADAPT_MAX_K).min(confs.len());
    let lo = min_k.clamp(1, hi);
    let mut best_k = lo;
    let mut best_tps = -1.0f64;
    let mut cum_p = 1.0f64;
    let mut exp_tok = 1.0f64;
    for d in 1..=hi {
        let p_step = ((confs[d - 1] as f64).clamp(0.0, 1.0) * gamma).min(1.0);
        cum_p *= p_step;
        exp_tok += cum_p;
        if d >= lo {
            let t_ms = rdna4_c1_step_ms(d, seq_pos);
            let tps = exp_tok / t_ms;
            if tps > best_tps {
                best_tps = tps;
                best_k = d;
            }
        }
    }
    best_k
}

/// Zero-lag per-step batched optimal draft count `k* in min_k..=k_draft` across
/// `c` active sequences using DFlash2's exact top-16 selector softmax confidences
/// `confs[bi][0..k_draft]`, crossing RDNA4's `T = 16 -> 20` WMMA M-tile cliff
/// ONLY on steps where instantaneous pooled throughput strictly increases.
fn optimal_k_from_conf_batch(
    confs: &[[f32; 7]],
    used_lookup: &[bool],
    c: usize,
    k_draft: usize,
    min_k: usize,
    gamma: f64,
) -> usize {
    let hi = k_draft.clamp(1, ADAPT_MAX_K);
    let lo = min_k.clamp(1, hi);
    let n = c.min(confs.len()).min(used_lookup.len());
    let mut best_k = lo;
    let mut best_tps = -1.0f64;
    for d in lo..=hi {
        let mut sum_tok = 0.0f64;
        for bi in 0..n {
            let mut cum_p = 1.0f64;
            let mut exp_tok = 1.0f64;
            for j in 0..d {
                let p_step = if used_lookup[bi] {
                    0.90
                } else {
                    ((confs[bi][j] as f64).clamp(0.0, 1.0) * gamma).min(1.0)
                };
                cum_p *= p_step;
                exp_tok += cum_p;
            }
            sum_tok += exp_tok;
        }
        let tps = sum_tok / rdna4_batch_step_ms(c, d);
        if tps > best_tps {
            best_tps = tps;
            best_k = d;
        }
    }
    best_k
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchAdaptMode {
    Mle,
    Max,
    Median,
    Mean,
    Min,
}

fn batch_adapt_mode() -> BatchAdaptMode {
    static MODE: std::sync::OnceLock<BatchAdaptMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FERRITE_BATCH_ADAPT_MODE").ok().as_deref() {
        Some("max") => BatchAdaptMode::Max,
        Some("median") => BatchAdaptMode::Median,
        Some("mean") => BatchAdaptMode::Mean,
        Some("min") => BatchAdaptMode::Min,
        Some("mle") => BatchAdaptMode::Mle,
        _ => {
            if std::env::var("FERRITE_BATCH_ADAPT_MAX").as_deref() == Ok("1") {
                BatchAdaptMode::Max
            } else if adapt_mle_enabled() {
                BatchAdaptMode::Mle
            } else {
                BatchAdaptMode::Min
            }
        }
    })
}

/// Wave 57B: the batched verify depth — the MAX of the active sequences'
/// stop rules. The packed verify block carries the same width for every
/// sequence (`1 + max(K_seq)` rows each); a sequence whose own stop is
/// shallower simply verifies a few extra rows that block causality makes
/// harmless (they are rejected), so the committed stream stays lossless.
fn batch_k(ads: &[AdaptiveDraft], active: &[bool]) -> usize {
    ads.iter()
        .zip(active)
        .filter(|(_, a)| **a)
        .map(|(ad, _)| ad.next_k())
        .max()
        .unwrap_or(ADAPT_MAX_K)
}

/// Wave 76B: the series (repeated-layout / arithmetic-stepping) proposal,
/// capped at `DF_BLOCK - 1` drafts so the verify block stays within the
/// 8-row carve (the snapshot planes hold 7 slots; a 9-row block would
/// overrun them). Returns 0 when no series is found.
fn series_proposal<'a>(
    sd: &ferrite_runtime::SuffixDrafter,
    generated: usize,
    out: &mut [u32],
    bytes: &dyn Fn(u32) -> Option<&'a str>,
    piece: &dyn Fn(&str) -> Option<u32>,
) -> usize {
    use ferrite_runtime::dflash2_runner::DF_BLOCK;
    // `propose_series` needs a cap of at least LONG_ORDER = 8 to return
    // anything; the block then carries the first DF_BLOCK - 1 = 7 drafts.
    sd.propose_series(generated, DF_BLOCK, out, bytes, piece).min(DF_BLOCK - 1)
}

/// Wave 77A: series-first lookup proposal — the Wave 76 priority fix.
///
/// A plain n-gram `propose()` matches the tail of an EARLIER row of a
/// repeating numbered layout and copies that row's number, so rows like
/// `"row": 8, "row": 9, "row": 10...` stall on a stale number. The series
/// detector steps the number instead, so it runs FIRST: a layout that fills
/// the verify width (`k >= k_draft`) wins outright; otherwise the longer
/// plain proposal wins (a short series still beats no proposal at all).
/// Returns `(k, match_len, from_series)` with the `k` proposal tokens in
/// `out` (`match_len` is the suffix match depth: 0 for a series proposal).
fn lookup_series_first<'a>(
    sd: &mut ferrite_runtime::SuffixDrafter,
    generated: usize,
    k_draft: usize,
    out: &mut [u32],
    series_buf: &mut [u32],
    bytes: &dyn Fn(u32) -> Option<&'a str>,
    piece: &dyn Fn(&str) -> Option<u32>,
) -> (usize, usize, bool) {
    let k_ser = series_proposal(sd, generated, series_buf, bytes, piece);
    if k_ser >= k_draft {
        out[..k_ser].copy_from_slice(&series_buf[..k_ser]);
        return (k_ser, 0, true);
    }
    let k_suf = sd.propose(k_draft, out);
    if k_suf >= k_ser {
        (k_suf, sd.last_match(), false)
    } else {
        out[..k_ser].copy_from_slice(&series_buf[..k_ser]);
        (k_ser, 0, true)
    }
}

/// Wave 77A: stop-token decision (pure, unit-tested): the tokenizer's own
/// EOS/EOT id, or a control token whose text is `<|im_end|>` /
/// `<|endoftext|>`.
fn is_stop_token_id(
    eos: Option<u32>,
    eot: Option<u32>,
    text: Option<&str>,
    token_id: u32,
) -> bool {
    eos == Some(token_id)
        || eot == Some(token_id)
        || matches!(text, Some("<|im_end|>") | Some("<|endoftext|>"))
}

/// Returns `true` when `tok_text` ends at a natural sentence or line boundary
/// (newline or sentence punctuation after optional trailing spaces), where
/// closing `</think>` avoids mid-word truncation.
fn is_think_boundary_token(tok_text: Option<&str>) -> bool {
    let Some(text) = tok_text else {
        return false;
    };
    if text.contains('\n') {
        return true;
    }
    let trimmed = text.trim_end_matches([' ', '\t', '\r']);
    trimmed
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '!' | '?' | ':' | ';' | ')'))
}

/// Smooth think-exit logit bias ramp over the final 25% of
/// `thinking_token_budget`, with an extra boost at sentence/newline boundaries
/// so reasoning models wrap up cleanly instead of getting hard-chopped mid-word.
fn apply_think_exit_bias(
    cands: &mut Vec<(u32, f32)>,
    close_id: u32,
    think_tokens: u32,
    budget: u32,
    at_boundary: bool,
) {
    if budget == 0 || cands.is_empty() {
        return;
    }
    let soft_start = budget.saturating_mul(3) / 4;
    if think_tokens < soft_start {
        return;
    }
    let span = budget.saturating_sub(soft_start).max(1) as f32;
    let frac = ((think_tokens - soft_start) as f32 / span).clamp(0.0, 1.0);
    let boundary_boost = if at_boundary {
        4.5 * (0.35 + 0.65 * frac)
    } else {
        0.0
    };
    if let Some((_, logit)) = cands.iter_mut().find(|(id, _)| *id == close_id) {
        *logit += 2.0 + 18.0 * frac * frac + boundary_boost;
    } else if frac >= 0.25 || (at_boundary && frac >= 0.10) {
        let top_logit = cands
            .iter()
            .map(|&(_, l)| l)
            .fold(f32::NEG_INFINITY, f32::max);
        if top_logit.is_finite() {
            let injected = top_logit - 5.5 * (1.0 - frac) + boundary_boost;
            cands.push((close_id, injected));
        }
    }
}

/// Wave 87: update `(in_think, think_tokens)` for one emitted token. Returns
/// `true` when `tok` counts toward `thinking_token_budget` (inside `<think>`
/// and neither `<think>` nor `</think>` itself).
fn advance_think_state(
    tok: u32,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    in_think: &mut bool,
    think_tokens: &mut u32,
) -> bool {
    if Some(tok) == think_open_id {
        *in_think = true;
        false
    } else if Some(tok) == think_close_id {
        *in_think = false;
        false
    } else if *in_think {
        *think_tokens += 1;
        true
    } else {
        false
    }
}

/// Wave 77A: per-request serve budget (`FERRITE_SERVE_MAX_TOKENS`, default 2048).
fn serve_max_tokens() -> usize {
    std::env::var("FERRITE_SERVE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(DEFAULT_SERVE_MAX_TOKENS)
}

/// Default mid-prefill checkpoint interval in tokens (`FERRITE_MID_CKPT_STEP`
/// overrides; `0` disables mid-prefill checkpoints while end-of-prompt
/// checkpoints still always run after TTFT). Tiered by depth via
/// [`mid_ckpt_step_for_pos`] so sub-16K shared tool/system prefixes get `4K`
/// checkpoints (`4K` up to 32K, `8K` up to 64K) while multi-100K sessions do
/// not crowd the LRU.
const DEFAULT_MID_CKPT_STEP: usize = 4_096;

/// Mid-prefill checkpoint interval from `FERRITE_MID_CKPT_STEP` (default
/// [`DEFAULT_MID_CKPT_STEP`]; `0` disables mid-prefill checkpoints).
fn serve_mid_ckpt_step() -> usize {
    std::env::var("FERRITE_MID_CKPT_STEP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MID_CKPT_STEP)
}

/// Tiered mid-prefill checkpoint spacing so shared static prefixes
/// (`<= 32K`) get `4K` checkpoints (`8K` for `<= 64K`) without crowding the
/// 64-slot LRU during 100K–640K prefills.
fn mid_ckpt_step_for_pos(pos: usize, base_step: usize) -> usize {
    if base_step == 0 {
        return 0;
    }
    if pos <= 16_384 {
        base_step
    } else if pos <= 32_768 {
        base_step.max(4_096)
    } else if pos <= 65_536 {
        base_step.max(8_192)
    } else {
        base_step.max(32_768)
    }
}

/// Default host-RAM budget in MiB for stored prefix state checkpoints
/// (`FERRITE_CKPT_RAM_MIB` overrides).
const DEFAULT_CKPT_RAM_MIB: usize = 4_096;

/// Default prefix checkpoint cache slot limit.
const DEFAULT_PREFIX_CACHE_SLOTS: usize = 64;

/// Host-RAM prefix checkpoint budget in bytes from `FERRITE_CKPT_RAM_MIB`
/// (default 4096 MiB).
fn serve_ckpt_ram_bytes() -> usize {
    std::env::var("FERRITE_CKPT_RAM_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CKPT_RAM_MIB)
        .saturating_mul(1024 * 1024)
}

/// Default host-RAM budget in GiB for multi-session QSA KV page backups
/// (`FERRITE_PREFIX_KV_RAM_GIB` overrides; `0` disables host-RAM KV swap).
const DEFAULT_PREFIX_KV_RAM_GIB: usize = 16;

/// Host-RAM QSA KV backup budget in bytes from `FERRITE_PREFIX_KV_RAM_GIB`
/// (default 16 GiB; `0` disables multi-session host-RAM KV swap).
fn serve_prefix_kv_ram_bytes() -> usize {
    std::env::var("FERRITE_PREFIX_KV_RAM_GIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_PREFIX_KV_RAM_GIB)
        .saturating_mul(1usize << 30)
}

// ---------------------------------------------------------------------------
// Wave 78B / Wave 93: host-RAM prefix state checkpoints for the live serve loop
// ---------------------------------------------------------------------------

/// One host-RAM prefix checkpoint (64 live slots): the recurrent state planes
/// captured after prefilling exactly `prefix_tokens`, the PLE id window at
/// that boundary, the first sampled token the trunk produced there, the
/// shared paged VRAM `(PageId, page_gen)` table (`vram_pages`), and
/// optionally the QSA KV page backup (`qsa_kv`) when offloaded from VRAM.
struct PrefixCheckpoint {
    prefix_tokens: Vec<u32>,
    ckpt: RecurrentCheckpoint,
    ple_ids: [i64; 2],
    /// `Some(tok)` for end-of-prompt checkpoints (which ran the LM head);
    /// `None` for mid-prefill checkpoints (which skipped the LM head and can
    /// only resume strict prefixes `len < prompt.len()`).
    first_token: Option<u32>,
    /// Wave 89: DFlash2 sliding-window KV snapshot (`<= 2048` rows) captured
    /// after prompt context ingest so prefix hits keep the drafter warm.
    df_kv: Option<ferrite_runtime::dflash2_runner::DflashKvWindow>,
    /// Wave 93: host-RAM QSA KV + block-key page backup for multi-session swap
    /// (`None` while the session is active in VRAM or after budget eviction).
    qsa_kv: Option<ferrite_runtime::gfx1201_backend::QsaKvPrefixBackup>,
    /// Ferrite v0.2: `(PageId, page_gen)` snapshot of the shared paged QSA KV
    /// pages covering `0..prefix_tokens.len()`, for zero-copy VRAM resurrection.
    vram_pages: Vec<(ferrite_kv::PageId, u64)>,
    /// Number of cache hits observed on this checkpoint (protects hot prefixes).
    hits: u64,
    /// True for intentional system-prompt or peer-LCP boundary checkpoints.
    is_boundary: bool,
}

impl PrefixCheckpoint {
    fn approx_ckpt_bytes(&self) -> usize {
        self.prefix_tokens.len() * std::mem::size_of::<u32>()
            + self.ckpt.gdn_state.len()
            + self.ckpt.gdn_conv_state.len()
            + self.ckpt.ple_conv_hist.len()
            + self.ckpt.qsa_idx_tail_k.len()
            + self.df_kv.as_ref().map_or(0, |d| {
                (d.win_k.len() + d.win_v.len()) * std::mem::size_of::<u16>()
            })
            + self.vram_pages.len() * std::mem::size_of::<(ferrite_kv::PageId, u64)>()
    }
}

/// Result of [`PrefixCheckpointCache::lookup_best_paged`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PagedPrefixHit {
    Vram { slot_idx: usize, hit_len: usize },
    Ram { slot_idx: usize, hit_len: usize },
}

/// LRU prefix checkpoint cache for `run_live_serve`.
struct PrefixCheckpointCache {
    slots: std::collections::VecDeque<PrefixCheckpoint>,
    max_slots: usize,
    max_kv_ram_bytes: usize,
    max_ckpt_ram_bytes: usize,
    #[allow(dead_code)]
    active_kv_tokens: Vec<u32>,
    #[allow(dead_code)]
    active_kv_prefix_hash: Option<u64>,
}

/// FNV-1a over the token stream (same spirit as `ferrite_kv::chunk_hash`; the
/// serve binary keeps it local).
#[allow(dead_code)]
fn prefix_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0001_0000_01b3);
        h ^= h >> 33;
    }
    h
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Minimum token position eligible for exact system-prompt ChatML splitting.
const MIN_SPLIT_POS: usize = 512;
/// Minimum token position eligible for peer-LCP splitting.
const MIN_PEER_SPLIT_POS: usize = 256;
/// Minimum chunk advance and trailing suffix length required before splitting.
const MIN_SPLIT_DELTA: usize = 256;
const MIN_SPLIT_TAIL: usize = 16;

fn for_each_prefix_split_candidate(
    prompt_ids: &[u32],
    start: usize,
    im_end_id: Option<u32>,
    peer_prompts: &[&[u32]],
    mut f: impl FnMut(usize),
) {
    if prompt_ids.len() <= MIN_PEER_SPLIT_POS + MIN_SPLIT_TAIL {
        return;
    }
    let min_from_start = start.saturating_add(MIN_SPLIT_DELTA);
    let max_cand = prompt_ids.len().saturating_sub(MIN_SPLIT_TAIL + 1);
    if max_cand < min_from_start {
        return;
    }
    if let Some(im_end) = im_end_id {
        // ChatML system-prompt boundary: ONLY the first `<|im_end|> + 1` >= 512
        // (never split on second-to-last `<|im_end|>` for a single cold request).
        let start_search = MIN_SPLIT_POS - 1;
        if prompt_ids.len() > start_search
            && let Some(rel) = prompt_ids[start_search..].iter().position(|&t| t == im_end)
        {
            let cand = start_search + rel + 1;
            if cand >= MIN_SPLIT_POS && cand >= min_from_start && cand + MIN_SPLIT_TAIL < prompt_ids.len() {
                f(cand);
            }
        }
    }
    for peer in peer_prompts {
        let cand = common_prefix_len(prompt_ids, peer);
        if cand >= MIN_PEER_SPLIT_POS && cand >= min_from_start && cand + MIN_SPLIT_TAIL < prompt_ids.len() {
            f(cand);
        }
    }
}

/// Return the smallest shared-prefix split boundary strictly inside
/// `(start .. max_end)` (first ChatML `<|im_end|>` system boundary or
/// active/pending peer LCPs with `>= 256` chunk advance and `> 16` trailing tokens).
fn next_prefix_split_target(
    prompt_ids: &[u32],
    start: usize,
    max_end: usize,
    im_end_id: Option<u32>,
    peer_prompts: &[&[u32]],
) -> Option<usize> {
    if max_end <= start + 1 || max_end <= MIN_PEER_SPLIT_POS {
        return None;
    }
    let mut best: Option<usize> = None;
    for_each_prefix_split_candidate(prompt_ids, start, im_end_id, peer_prompts, |cand| {
        if cand > start && cand < max_end {
            best = Some(best.map_or(cand, |b| b.min(cand)));
        }
    });
    best
}

/// Returns `true` when `pos` equals an exact ChatML `<|im_end|>` system boundary
/// or peer-LCP shared-prefix boundary with `> 16` trailing tokens.
fn is_prefix_split_boundary(
    prompt_ids: &[u32],
    pos: usize,
    im_end_id: Option<u32>,
    peer_prompts: &[&[u32]],
) -> bool {
    if pos < MIN_PEER_SPLIT_POS || pos + MIN_SPLIT_TAIL >= prompt_ids.len() {
        return false;
    }
    let mut matched = false;
    for_each_prefix_split_candidate(prompt_ids, 0, im_end_id, peer_prompts, |cand| {
        if cand == pos {
            matched = true;
        }
    });
    matched
}

impl PrefixCheckpointCache {
    #[cfg(test)]
    fn new(max_slots: usize) -> Self {
        Self::with_budgets(
            max_slots,
            DEFAULT_PREFIX_KV_RAM_GIB * (1usize << 30),
            DEFAULT_CKPT_RAM_MIB * 1024 * 1024,
        )
    }

    #[cfg(test)]
    fn with_kv_ram_budget(max_slots: usize, max_kv_ram_bytes: usize) -> Self {
        Self::with_budgets(
            max_slots,
            max_kv_ram_bytes,
            DEFAULT_CKPT_RAM_MIB * 1024 * 1024,
        )
    }

    fn with_budgets(
        max_slots: usize,
        max_kv_ram_bytes: usize,
        max_ckpt_ram_bytes: usize,
    ) -> Self {
        Self {
            slots: std::collections::VecDeque::new(),
            max_slots: max_slots.max(1),
            max_kv_ram_bytes,
            max_ckpt_ram_bytes,
            active_kv_tokens: Vec::new(),
            active_kv_prefix_hash: None,
        }
    }

    /// Longest resumable prefix of `prompt`: the deepest checkpoint whose
    /// token list is a prefix of `prompt` AND whose boundary is still
    /// covered by the intact VRAM KV pages (`active_kv_prefix_hash` set).
    /// Touches the winning slot to MRU.
    #[allow(dead_code)]
    fn lookup_hit(&mut self, prompt: &[u32]) -> Option<usize> {
        // Pages untrusted (an unrelated request rewrote them): no hit.
        if self.active_kv_prefix_hash.is_none() {
            return None;
        }
        let active_hit = common_prefix_len(&self.active_kv_tokens, prompt);
        if active_hit == 0 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None; // (depth, slot index)
        for (i, s) in self.slots.iter().enumerate() {
            let len = s.prefix_tokens.len();
            if len == 0 || len > active_hit || s.prefix_tokens.as_slice() != &prompt[..len] {
                continue;
            }
            // Wave 81: a mid-prefill checkpoint (`first_token == None`) skipped
            // the LM head, so it can resume any strict prefix (`len < prompt.len()`)
            // but cannot satisfy an exact full-prompt hit (`len == prompt.len()`).
            if len == prompt.len() && s.first_token.is_none() {
                continue;
            }
            if best.map_or(true, |(bl, _)| len > bl) {
                best = Some((len, i));
            }
        }
        let (len, idx) = best?;
        // Move-to-back (MRU): remove + push_back, NOT swap — swap would
        // park the current LRU head onto the MRU slot's old position.
        let mut slot = self.slots.remove(idx).expect("slot index from enumerate");
        slot.hits = slot.hits.saturating_add(1);
        self.slots.push_back(slot);
        Some(len)
    }

    /// Drop all cached prefix checkpoints (e.g. after live Micro-TTT weight
    /// mutation or reset so cached `first_token` predictions never mask newly
    /// learned weights). Cached unpinned pages in `kv_pool` remain freely
    /// reclaimable by `ensure_writable_range`.
    fn clear(&mut self) {
        self.slots.clear();
        self.active_kv_tokens.clear();
        self.active_kv_prefix_hash = None;
    }

    /// Read-only probe for the best shared-paged prefix hit (no MRU mutation):
    /// prefers the longest valid VRAM-resident prefix (`are_cached_pages_valid`),
    /// otherwise returns the longest Host-RAM-backed prefix (`qsa_kv.is_some()`).
    fn peek_best_paged(
        &self,
        prompt_ids: &[u32],
        kv_pool: &ferrite_kv::PagedKvPool,
    ) -> Option<PagedPrefixHit> {
        let mut best_vram: Option<(usize, usize)> = None;
        let mut best_ram: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let len = s.prefix_tokens.len();
            if len == 0 || len > prompt_ids.len() || !prompt_ids.starts_with(&s.prefix_tokens) {
                continue;
            }
            if len == prompt_ids.len() && s.first_token.is_none() {
                continue;
            }
            if !s.vram_pages.is_empty()
                && s.vram_pages.len() == len.div_ceil(kv_pool.block_size())
                && kv_pool.are_cached_pages_valid(&s.vram_pages)
            {
                if best_vram.map_or(true, |(bl, _)| len > bl) {
                    best_vram = Some((len, i));
                }
            } else if s.qsa_kv.is_some() && best_ram.map_or(true, |(bl, _)| len > bl) {
                best_ram = Some((len, i));
            }
        }
        if let Some((hit_len, slot_idx)) = best_vram {
            Some(PagedPrefixHit::Vram { slot_idx, hit_len })
        } else {
            best_ram.map(|(hit_len, slot_idx)| PagedPrefixHit::Ram { slot_idx, hit_len })
        }
    }

    /// Ferrite v0.2: find the best shared-paged prefix hit for `prompt_ids`,
    /// preferring the longest VRAM-resident valid `page_gen` hit over Host-RAM
    /// hits, and touch the matched slot to MRU (`slots.back()`). The returned
    /// `slot_idx` is the slot's index AFTER moving to MRU (`slots.len() - 1`).
    fn lookup_best_paged(
        &mut self,
        prompt_ids: &[u32],
        kv_pool: &ferrite_kv::PagedKvPool,
    ) -> Option<PagedPrefixHit> {
        let hit = self.peek_best_paged(prompt_ids, kv_pool)?;
        let old_idx = match hit {
            PagedPrefixHit::Vram { slot_idx, .. } | PagedPrefixHit::Ram { slot_idx, .. } => {
                slot_idx
            }
        };
        let mut slot = self.slots.remove(old_idx).expect("slot index from peek_best_paged");
        slot.hits = slot.hits.saturating_add(1);
        self.slots.push_back(slot);
        let new_idx = self.slots.len() - 1;
        Some(match hit {
            PagedPrefixHit::Vram { hit_len, .. } => PagedPrefixHit::Vram {
                slot_idx: new_idx,
                hit_len,
            },
            PagedPrefixHit::Ram { hit_len, .. } => PagedPrefixHit::Ram {
                slot_idx: new_idx,
                hit_len,
            },
        })
    }

    /// Oldest (LRU) cached VRAM prefix eligible for imminent Host-RAM offload:
    /// `> 4096` tokens, `qsa_kv.is_none()`, valid `vram_pages`, not a strict
    /// prefix of another deeper valid VRAM checkpoint in the cache, NOT a prefix
    /// of the incoming prompt (never offload the prefix about to be adopted),
    /// and genuinely inside the imminent eviction window
    /// (`any_page_at_or_below_stamp(vram_pages, cutoff_stamp)`).
    fn find_oldest_imminent_offloadable_vram_slot_idx(
        &self,
        kv_pool: &ferrite_kv::PagedKvPool,
        cutoff_stamp: u64,
        incoming_prompt: &[u32],
    ) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            let len = s.prefix_tokens.len();
            if len <= 4096
                || s.qsa_kv.is_some()
                || s.vram_pages.is_empty()
                || s.vram_pages.len() != len.div_ceil(kv_pool.block_size())
                || !kv_pool.are_cached_pages_valid(&s.vram_pages)
                || incoming_prompt.starts_with(&s.prefix_tokens)
                || !kv_pool.any_page_at_or_below_stamp(&s.vram_pages, cutoff_stamp)
            {
                continue;
            }
            let dominated = self.slots.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.prefix_tokens.len() > len
                    && other.prefix_tokens.starts_with(&s.prefix_tokens)
                    && !other.vram_pages.is_empty()
                    && kv_pool.are_cached_pages_valid(&other.vram_pages)
            });
            if !dominated {
                return Some(i);
            }
        }
        None
    }

    /// Total host-RAM bytes held across all stored prefix checkpoints.
    fn total_ckpt_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.approx_ckpt_bytes()).sum()
    }

    /// Drop slots with no live backing: no Host-RAM `qsa_kv` backup AND no
    /// valid VRAM page snapshot (`vram_pages` empty or generations invalidated).
    /// Call before every `store(...)` so dead entries never consume an evict
    /// slot that a live session needs.
    fn prune_dead_entries(&mut self, kv_pool: &ferrite_kv::PagedKvPool) {
        self.slots.retain(|s| {
            s.qsa_kv.is_some()
                || (!s.vram_pages.is_empty() && kv_pool.are_cached_pages_valid(&s.vram_pages))
        });
    }

    /// Max number of most-recently-used boundary checkpoints protected from
    /// eviction. Every other slot is evictable by pure LRU order.
    const MAX_PROTECTED_BOUNDARIES: usize = 8;

    /// Select the best victim to evict: protect only the
    /// `MAX_PROTECTED_BOUNDARIES` most-recently-used `is_boundary` slots
    /// (scanned MRU-first from the back), then evict the pure-LRU oldest slot
    /// (lowest index) among ALL remaining non-excluded slots — non-boundary
    /// slots regardless of `hits`, plus boundary overflow beyond the protected
    /// set. If every non-excluded slot is a protected boundary, fall back to
    /// the oldest boundary slot.
    fn select_evict_idx(&self, exclude_idx: Option<usize>) -> Option<usize> {
        let mut protected: Vec<usize> = Vec::with_capacity(Self::MAX_PROTECTED_BOUNDARIES);
        for i in (0..self.slots.len()).rev() {
            if Some(i) == exclude_idx {
                continue;
            }
            if self.slots[i].is_boundary {
                protected.push(i);
                if protected.len() >= Self::MAX_PROTECTED_BOUNDARIES {
                    break;
                }
            }
        }
        for i in 0..self.slots.len() {
            if Some(i) != exclude_idx && !protected.contains(&i) {
                return Some(i);
            }
        }
        (0..self.slots.len()).find(|&i| Some(i) != exclude_idx && self.slots[i].is_boundary)
    }

    /// Enforce `max_ckpt_ram_bytes` after mutating `slots.back_mut()` (e.g.
    /// attaching `df_kv`), never evicting the newly updated back slot.
    fn enforce_ckpt_ram_budget_preserving_back(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        while self.total_ckpt_bytes() > self.max_ckpt_ram_bytes {
            let back_idx = self.slots.len() - 1;
            let Some(victim) = self.select_evict_idx(Some(back_idx)) else {
                break;
            };
            self.slots.remove(victim);
        }
    }

    /// Store a checkpoint at the MRU end, evicting the lowest-priority victim
    /// past `max_slots` or `max_ckpt_ram_bytes`. Re-storing the exact same
    /// prefix replaces the older slot while preserving any existing `qsa_kv` /
    /// `df_kv` / `first_token` / `hits` / `is_boundary`.
    fn store(&mut self, mut pc: PrefixCheckpoint) {
        let base_bytes = pc.approx_ckpt_bytes();
        if base_bytes > self.max_ckpt_ram_bytes {
            return;
        }
        if let Some(idx) = self
            .slots
            .iter()
            .rposition(|s| s.prefix_tokens == pc.prefix_tokens)
        {
            let old = self.slots.remove(idx).expect("rposition index valid");
            if pc.qsa_kv.is_none() {
                pc.qsa_kv = old.qsa_kv;
            }
            if pc.df_kv.is_none() {
                pc.df_kv = old.df_kv;
            }
            if pc.first_token.is_none() {
                pc.first_token = old.first_token;
            }
            pc.hits = pc.hits.max(old.hits);
            pc.is_boundary = pc.is_boundary || old.is_boundary;
        }
        // Bounded same-session ancestor pruning: a non-boundary tip keeps at
        // most one older non-boundary strict-prefix ancestor (newest mid_ckpt),
        // so a long chain of mid-prefill checkpoints cannot fill the cache.
        if !pc.is_boundary {
            let ancestors: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.is_boundary
                        && s.qsa_kv.is_none()
                        && s.prefix_tokens.len() < pc.prefix_tokens.len()
                        && pc.prefix_tokens.starts_with(&s.prefix_tokens)
                })
                .map(|(i, _)| i)
                .collect();
            if ancestors.len() > 1 {
                for &idx in ancestors[..ancestors.len() - 1].iter().rev() {
                    self.slots.remove(idx);
                }
            }
        }
        let new_bytes = pc.approx_ckpt_bytes();
        if new_bytes > self.max_ckpt_ram_bytes {
            return;
        }
        while self.slots.len() >= self.max_slots
            || self.total_ckpt_bytes() + new_bytes > self.max_ckpt_ram_bytes
        {
            let Some(victim) = self.select_evict_idx(None) else {
                break;
            };
            self.slots.remove(victim);
        }
        self.slots.push_back(pc);
    }

    /// Total host-RAM bytes held across all cached `qsa_kv` backups.
    fn total_qsa_kv_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.qsa_kv.as_ref().map_or(0, |b| b.byte_len()))
            .sum()
    }

    /// Index of the deepest checkpoint whose `prefix_tokens` is a non-empty
    /// prefix of the outgoing >4096-token VRAM session (`active_kv_tokens`).
    #[allow(dead_code)]
    fn find_outgoing_evict_slot_idx(&self) -> Option<usize> {
        if self.active_kv_prefix_hash.is_none() || self.active_kv_tokens.len() <= 4096 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let len = s.prefix_tokens.len();
            if len == 0
                || len > self.active_kv_tokens.len()
                || !self.active_kv_tokens.starts_with(&s.prefix_tokens)
            {
                continue;
            }
            if best.map_or(true, |(bl, _)| len > bl) {
                best = Some((len, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// Bytes of older same-session `qsa_kv` backups that `attach_qsa_kv(slot_idx, ...)`
    /// will immediately drop via strict-prefix dedup.
    fn reclaimable_same_session_kv_bytes(&self, slot_idx: usize) -> usize {
        let Some(target) = self.slots.get(slot_idx) else {
            return 0;
        };
        self.slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| {
                i != slot_idx
                    && s.prefix_tokens.len() < target.prefix_tokens.len()
                    && target.prefix_tokens.starts_with(&s.prefix_tokens)
            })
            .map(|(_, s)| s.qsa_kv.as_ref().map_or(0, |b| b.byte_len()))
            .sum()
    }

    /// Attach a host-RAM QSA KV backup to `slot_idx`, deduplicating strict
    /// prefixes of the same session and enforcing `max_kv_ram_bytes` LRU.
    fn attach_qsa_kv(
        &mut self,
        slot_idx: usize,
        backup: ferrite_runtime::gfx1201_backend::QsaKvPrefixBackup,
    ) {
        if slot_idx >= self.slots.len() {
            return;
        }
        let target_tokens = self.slots[slot_idx].prefix_tokens.clone();
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i != slot_idx
                && s.prefix_tokens.len() < target_tokens.len()
                && target_tokens.starts_with(&s.prefix_tokens)
            {
                s.qsa_kv = None;
            }
        }
        let new_bytes = backup.byte_len();
        if new_bytes > self.max_kv_ram_bytes {
            return;
        }
        self.slots[slot_idx].qsa_kv = None;
        while self.total_qsa_kv_bytes() + new_bytes > self.max_kv_ram_bytes {
            let Some(victim) = self
                .slots
                .iter()
                .enumerate()
                .find_map(|(i, s)| (i != slot_idx && s.qsa_kv.is_some()).then_some(i))
            else {
                break;
            };
            self.slots[victim].qsa_kv = None;
        }
        self.slots[slot_idx].qsa_kv = Some(backup);
    }

    /// Longest resumable prefix of `prompt` backed by a host-RAM `qsa_kv`
    /// snapshot (without requiring `active_kv_prefix_hash`). Touches the
    /// winning slot to MRU.
    #[allow(dead_code)]
    fn lookup_ram_hit(&mut self, prompt: &[u32]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let len = s.prefix_tokens.len();
            if s.qsa_kv.is_none()
                || len == 0
                || len > prompt.len()
                || !prompt.starts_with(&s.prefix_tokens)
            {
                continue;
            }
            if len == prompt.len() && s.first_token.is_none() {
                continue;
            }
            if best.map_or(true, |(bl, _)| len > bl) {
                best = Some((len, i));
            }
        }
        let (len, idx) = best?;
        let mut slot = self.slots.remove(idx).expect("slot index from enumerate");
        slot.hits = slot.hits.saturating_add(1);
        self.slots.push_back(slot);
        Some(len)
    }

    /// Record that VRAM QSA pages `0..tokens.len()` now hold exactly
    /// `tokens` (after a full or delta prefill).
    #[allow(dead_code)]
    fn set_active_kv(&mut self, tokens: Vec<u32>) {
        self.active_kv_prefix_hash = Some(prefix_hash(&tokens));
        self.active_kv_tokens = tokens;
    }

    /// A request that will fully rewrite the KV pages drops the active
    /// prefix (checkpoints stay cached for the next shared-prefix turn).
    #[allow(dead_code)]
    fn invalidate_active_kv(&mut self) {
        self.active_kv_prefix_hash = None;
        self.active_kv_tokens.clear();
    }
}

fn usage() -> String {
    format!(
        "usage: ferrited [--socket <path>] [--model <rad_path>] [--dry-run] \
         [--max-seqs <1..8>] [--check] [--live-gpu] \
         [--prompt <TEXT> [--max-tokens <N>] [--lean-graph]]\n\
         \x20 --socket <path>     UDS path (default {DEFAULT_SOCKET})\n\
         \x20 --model <rad>       .rad v2 container (required unless --dry-run)\n\
         \x20 --dry-run           serve without a model (synthetic config)\n\
         \x20 --max-seqs <n>      concurrent sequences, 1..=8 (default {DEFAULT_MAX_SEQS})\n\
         \x20 --check             validate model/config and exit 0\n\
         \x20 --live-gpu          serve on the live gfx1201 card: exact trunk + \
         DFlash2 speculative decode, continuous batching C=1..=4 with shared \
         paged QSA KV (requires FERRITE_REQUIRE_GPU=1 + flock {GFX1201_LOCK}, \
         ADR 0004; env: FERRITE_MAX_SEQS default {DEFAULT_SERVE_MAX_SEQS}, \
         FERRITE_SERVE_MAX_TOKENS default {DEFAULT_SERVE_MAX_TOKENS}, \
         FERRITE_MAX_CONTEXT=<tokens> (shared QSA KV pool + serve prompt cap, \
         default {DEFAULT_SERVE_MAX_PROMPT_TOKENS} = 640K), \
         FERRITE_SUFFIX_DRAFT=1, FERRITE_DRAFT_POLICY=1, FERRITE_DF_DRAFT_VOCAB=1, \
         FERRITE_ADAPTIVE_DRAFT=1, FERRITE_ADAPTIVE_HOLD=<1..64>, \
         FERRITE_ADAPTIVE_MIN_K=<1..7> (default {ADAPT_MIN_K}), \
         FERRITE_LORA_FP8=1, FERRITE_RT_QSA_BVH8=1, FERRITE_SWMMAC_24=fp8|int4, \
         FERRITE_HYBRID_MOE_ZEN5=1, FERRITE_GPU_AQL_SELF_ENQUEUE=1, \
         FERRITE_XDNA2_HIPPOCAMPUS=1, FERRITE_VPE61_VISION=1; live serve keeps \
         32 host-RAM prefix checkpoint slots, FERRITE_PREFIX_KV_RAM_GIB default \
         {DEFAULT_PREFIX_KV_RAM_GIB})\n\
         \x20 --prompt <text>     one-shot generation, then exit (with --dry-run or --live-gpu)\n\
         \x20 --max-tokens <n>    one-shot decode budget (default {DEFAULT_MAX_TOKENS})\n\
         \x20 --lean-graph        one-shot --live-gpu only: run the 212-launch \
         lean tape instead of the default full-trunk graph (A/B comparison)\n\
         \x20 --dflash2           one-shot --prompt --live-gpu only: lossless \
         5-layer DFlash2 speculative decode (exact trunk, --batch-seqs 1..=4)\n\
         \x20 --warmup-runs <n>   one-shot --prompt --live-gpu only: run <n> \
         complete warm-up generations first, discarding their timings \
         (default 0)\n\
         \x20 --adaptive-draft    --dflash2 only (--batch-seqs 1..=4): shrink \
         the verify block per step with the adaptive acceptance stop rule \
         (drafts all 7 candidates every step; verifies the trusted prefix; \
         at C > 1 the width is 1 + max(K_seq) over the active sequences)\n\
         \x20 --adaptive-hold <n> verifies an estimate must age before the \
         depth may move (default 8; 4 adapts short \
         generations by step 4-5). Requires --adaptive-draft\n\
         \x20 --draft-policy      --dflash2 --batch-seqs 1 only (or \
         FERRITE_DRAFT_POLICY=1): the online DraftPolicy arbitrates each round \
         between a suffix/series lookup draft with the GPU draft skipped, \
         the GPU DFlash2 draft at a policy-chosen width, and a plain T=1 \
         round when drafting loses to plain decode"
    )
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut socket = PathBuf::from(DEFAULT_SOCKET);
    let mut model = None;
    let mut dry_run = false;
    let mut max_seqs = DEFAULT_MAX_SEQS;
    let mut check = false;
    let mut live_gpu = false;
    let mut lora: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut lean_graph = false;
    let mut batch_seqs = 1usize;
    let mut batch_seqs_set = false;
    let mut dflash2 = false;
    let mut warmup_runs = 0usize;
    let mut adaptive_draft = false;
    let mut adaptive_hold = ADAPT_HOLD;
    let mut adaptive_hold_set = false;
    let mut draft_policy = false;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--socket" => {
                i += 1;
                let v = argv.get(i).ok_or("--socket needs a path")?;
                socket = PathBuf::from(v);
            }
            "--model" => {
                i += 1;
                let v = argv.get(i).ok_or("--model needs a path")?;
                model = Some(PathBuf::from(v));
            }
            "--dry-run" => dry_run = true,
            "--max-seqs" => {
                i += 1;
                let v = argv.get(i).ok_or("--max-seqs needs a number")?;
                max_seqs = v.parse().map_err(|_| format!("--max-seqs is not a number: {v}"))?;
                if !(1..=8).contains(&max_seqs) {
                    return Err(format!("--max-seqs must be 1..=8, got {max_seqs}"));
                }
            }
            "--check" => check = true,
            "--live-gpu" => live_gpu = true,
            "--lora" => {
                i += 1;
                let v = argv.get(i).ok_or("--lora needs a path")?;
                lora = Some(PathBuf::from(v));
            }
            "--prompt" => {
                i += 1;
                let v = argv.get(i).ok_or("--prompt needs text")?;
                prompt = Some(v.clone());
            }
            "--max-tokens" => {
                i += 1;
                let v = argv.get(i).ok_or("--max-tokens needs a number")?;
                max_tokens = v.parse().map_err(|_| format!("--max-tokens is not a number: {v}"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be >= 1".to_string());
                }
            }
            "--lean-graph" => lean_graph = true,
            "--dflash2" => dflash2 = true,
            "--adaptive-draft" => adaptive_draft = true,
            "--draft-policy" => draft_policy = true,
            "--adaptive-hold" => {
                i += 1;
                let v = argv.get(i).ok_or("--adaptive-hold needs a number")?;
                adaptive_hold = v
                    .parse()
                    .map_err(|_| format!("--adaptive-hold is not a number: {v}"))?;
                if !(1..=64).contains(&adaptive_hold) {
                    return Err(format!("--adaptive-hold must be 1..=64, got {adaptive_hold}"));
                }
                adaptive_hold_set = true;
            }
            "--warmup-runs" => {
                i += 1;
                let v = argv.get(i).ok_or("--warmup-runs needs a number")?;
                warmup_runs = v
                    .parse()
                    .map_err(|_| format!("--warmup-runs is not a number: {v}"))?;
                if warmup_runs == 0 {
                    return Err(
                        "--warmup-runs must be >= 1 (0 is the no-warm-up default)".to_string(),
                    );
                }
            }
            "--batch-seqs" => {
                i += 1;
                let v = argv.get(i).ok_or("--batch-seqs needs a number")?;
                batch_seqs = v.parse().map_err(|_| format!("--batch-seqs is not a number: {v}"))?;
                if !(1..=16).contains(&batch_seqs) {
                    return Err(format!("--batch-seqs must be 1..=16, got {batch_seqs}"));
                }
                batch_seqs_set = true;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
        i += 1;
    }

    // `--prompt` carries its own model rules (the live path opens the
    // `.rad` only after the GPU gates pass), so the daemon rule below
    // applies to the serve/check paths only.
    if model.is_none() && !dry_run && prompt.is_none() {
        return Err(format!("--model is required unless --dry-run\n{}", usage()));
    }
    if live_gpu && dry_run {
        return Err(format!("--live-gpu and --dry-run are mutually exclusive\n{}", usage()));
    }
    if prompt.is_some() && !dry_run && !live_gpu {
        return Err(format!("--prompt needs --dry-run or --live-gpu\n{}", usage()));
    }
    if lean_graph && !live_gpu {
        return Err(format!("--lean-graph applies to --prompt --live-gpu only\n{}", usage()));
    }
    if batch_seqs > 1 && !live_gpu {
        return Err(format!("--batch-seqs > 1 applies to --live-gpu only\n{}", usage()));
    }
    if batch_seqs_set && live_gpu && prompt.is_none() && batch_seqs > MAX_SERVE_SEQS {
        return Err(format!(
            "--batch-seqs with live serve supports 1..={MAX_SERVE_SEQS}, got {batch_seqs}\n{}",
            usage()
        ));
    }
    if batch_seqs > 1 && lean_graph {
        return Err(format!("--batch-seqs and --lean-graph are mutually exclusive\n{}", usage()));
    }
    if dflash2 && (!live_gpu || prompt.is_none()) {
        return Err(format!("--dflash2 applies to --prompt --live-gpu only\n{}", usage()));
    }
    if dflash2 && lean_graph {
        return Err(format!("--dflash2 and --lean-graph are mutually exclusive\n{}", usage()));
    }
    if dflash2 && batch_seqs > 4 {
        return Err(format!(
            "--dflash2 supports --batch-seqs 1..=4 (T_total = C * 8 <= 32), got {batch_seqs}\n{}",
            usage()
        ));
    }
    if warmup_runs > 0 && (!live_gpu || prompt.is_none()) {
        return Err(format!(
            "--warmup-runs applies to --prompt --live-gpu only\n{}",
            usage()
        ));
    }
    if warmup_runs > 0 && lean_graph {
        return Err(format!(
            "--warmup-runs applies to the exact trunk (--lean-graph is excluded)\n{}",
            usage()
        ));
    }
    if adaptive_draft && !dflash2 {
        return Err(format!("--adaptive-draft applies to --dflash2 only\n{}", usage()));
    }
    if adaptive_hold_set && !adaptive_draft {
        return Err(format!(
            "--adaptive-hold applies to --adaptive-draft only\n{}",
            usage()
        ));
    }
    if draft_policy && !dflash2 {
        return Err(format!("--draft-policy applies to --dflash2 only\n{}", usage()));
    }
    if draft_policy && batch_seqs > 1 {
        return Err(format!(
            "--draft-policy supports --batch-seqs 1 only, got {batch_seqs}\n{}",
            usage()
        ));
    }
    Ok(Args {
        socket,
        model,
        dry_run,
        max_seqs,
        check,
        live_gpu,
        lora,
        prompt,
        max_tokens,
        lean_graph,
        batch_seqs,
        batch_seqs_set,
        dflash2,
        warmup_runs,
        adaptive_draft,
        adaptive_hold,
        draft_policy,
    })
}

/// Fail-closed `--live-gpu` guard (ADR 0004): a live gfx1201 run is only
/// admitted when `FERRITE_REQUIRE_GPU=1` is present in the environment.
/// Checked before any GPU device is touched; refusal exits non-zero.
fn live_gpu_guard(live_gpu: bool, require_gpu: Option<&str>) -> Result<(), String> {
    if live_gpu && require_gpu != Some("1") {
        return Err(format!(
            "--live-gpu refused: ADR 0004 requires FERRITE_REQUIRE_GPU=1 in the \
             environment AND flock {GFX1201_LOCK} held by this process before \
             any gfx1201 device use; no GPU device was touched."
        ));
    }
    Ok(())
}

/// Acquire the exclusive non-blocking `flock` on [`GFX1201_LOCK`]
/// (AGENTS.md §1.4). The returned file handle keeps the lock alive;
/// dropping it releases. A held lock fails closed — never wait.
fn acquire_gfx1201_lock() -> Result<std::fs::File, String> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(GFX1201_LOCK)
        .map_err(|e| format!("open {GFX1201_LOCK}: {e}"))?;
    use std::os::unix::io::AsRawFd;
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(format!(
            "flock {GFX1201_LOCK} is held by another job: refusing the live run (fail closed)"
        ));
    }
    Ok(file)
}

/// Resolve the model config: `.rad` metadata when a model path is given,
/// the pinned synthetic Qwen4-35B-A3B geometry under `--dry-run`.
fn load_config(model: Option<&Path>, dry_run: bool) -> Result<Qwen4ModelConfig, String> {
    match model {
        Some(path) => {
            let rad = RadContainer::open(path).map_err(|e| format!("{}.rad: {e}", path.display()))?;
            Ok(Qwen4ModelConfig::from_rad(&rad))
        }
        None if dry_run => Ok(Qwen4ModelConfig::qwen4_35b_a3b()),
        None => Err("--model is required unless --dry-run".to_string()),
    }
}

fn build_engine(args: &Args) -> Result<FerriteEngine<DryRunBackend>, String> {
    let cfg = load_config(args.model.as_deref(), args.dry_run)?;
    let scheduler = SchedulerConfig {
        max_num_seqs: args.max_seqs,
        ..SchedulerConfig::default()
    }
    .normalized();
    Ok(FerriteEngine::new(
        cfg.clone(),
        EngineConfig::default(),
        scheduler,
        DryRunBackend::new(&cfg),
    ))
}

fn run_check(args: &Args) -> Result<(), String> {
    let engine = build_engine(args)?;
    println!(
        "check ok: n_layers={} hidden_size={} vocab_size={} dflash2_layers={} \
         max_num_seqs={} backend=dry-run model={}",
        engine.cfg.n_layers,
        engine.cfg.hidden_size,
        engine.cfg.vocab_size,
        engine.cfg.dflash2_layers,
        engine.scheduler.config().max_num_seqs,
        args.model.as_deref().map(|p| p.display().to_string()).unwrap_or_else(|| "<synthetic>".into()),
    );
    Ok(())
}

/// SIGINT/SIGTERM doorbell: one static flag, one handler for both signals.
static STOPPING: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    STOPPING.store(true, Ordering::Relaxed);
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

fn run_serve(args: &Args) -> Result<(), String> {
    let engine = build_engine(args)?;
    let server = FerriteIpcServer::with_generator(&args.socket, engine_generator(engine))
        .map_err(|e| format!("bind {}: {e}", args.socket.display()))?;
    install_signal_handlers();

    eprintln!(
        "ferrited: serving on {} (max_seqs={}, model={})",
        args.socket.display(),
        args.max_seqs,
        args.model.as_deref().map(|p| p.display().to_string()).unwrap_or_else(|| "synthetic".into()),
    );

    // Block until SIGINT/SIGTERM. Polling keeps shutdown latency <= 100 ms
    // without an async runtime or a self-pipe (ADR 0001: pure std + libc).
    while !STOPPING.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    eprintln!("ferrited: shutting down");
    server.shutdown().map_err(|e| format!("shutdown: {e}"))?;
    // `FerriteIpcServer::shutdown` joins the accept thread; the server's Drop
    // then unlinks the socket file. No frame is accepted after this point.
    Ok(())
}

/// Ferrite v0.2: persistent live-serve state (exact trunk + DFlash2,
/// true `C=1..=4` continuous batching with shared dynamic paged QSA KV).
///
/// The `.rad` container and the DFlash2 kernel table are `Box::leak`ed at
/// startup: the daemon never unloads the model, and the leak keeps the
/// runners' kernel references (`Dflash2Runner<'static>`) and the gatherer's
/// mmap borrows out of a self-referential struct.
struct ServeState {
    backend: Gfx1201LiveBackend,
    runners: Vec<ferrite_runtime::dflash2_runner::Dflash2Runner<'static>>,
    max_seqs: usize,
    kv_pool: ferrite_kv::PagedKvPool,
    rt: Arc<HipRuntime>,
    rad: &'static ferrite_weights::RadContainer,
    cfg: Qwen4ModelConfig,
    tok: RadTokenizer,
    lookup: RadTokenEmbeddingLookup,
    ple_gatherer: PleNgramGatherer<'static>,
    taps_dev: u64,
    embd_plane: Option<&'static [u8]>,
    embd_vocab: usize,
    plane_ok: bool,
    mask_block: PinnedHost,
    /// Pinned host anchor staging: `max_seqs * DF_HIDDEN * 2` bytes (`32 KiB` for `C=4`).
    arow_pinned: PinnedHost,
    suffix_enabled: bool,
    policy_enabled: bool,
    adaptive_draft: bool,
    adaptive_hold: usize,
    greedy_screened: bool,
    prefill_chunk: usize,
    serve_max: usize,
    /// Wave 78B: prompt cap for one request (`FERRITE_MAX_CONTEXT`).
    max_prompt: usize,
    /// Mid-prefill checkpoint interval in tokens (`FERRITE_MID_CKPT_STEP`, 0 disables).
    mid_ckpt_step: usize,
    /// Wave 78B / Wave 93 / v0.2: host-RAM + paged-VRAM prefix checkpoint cache (64 LRU slots).
    prefix: PrefixCheckpointCache,
    /// Reusable per-slot suffix/series drafters (`sync()` clears dirty slots only).
    suffix_drafters: Vec<Option<ferrite_runtime::SuffixDrafter>>,
    /// Wave 83: cached single-token IDs for `<think>` and `</think>`.
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    /// Cached single-token IDs for `<tool_call>` and `</tool_call>` so the
    /// inter-turn loop guard never mutates tool names or parameter keys inside
    /// an open tool-call block.
    tool_call_open_id: Option<u32>,
    tool_call_close_id: Option<u32>,
    /// Cached `<|im_end|>` token ID for exact ChatML shared-prefix boundary splitting.
    im_end_id: Option<u32>,
    /// Non-blocking background `ple_ngram` warmer completion flag
    /// (`FERRITE_BG_PREFAULT`, default enabled unless `FERRITE_BG_PREFAULT=0`).
    ple_warmed: Option<Arc<AtomicBool>>,
    /// Dormant self-healing page-cache keeper thread for `ple_ngram` + `token_embd`.
    ple_keeper: Option<PleKeeper>,
    /// Zero-copy mmap slices for `output.weight` (`codes` [vocab, hidden] i8 and
    /// `scale` [vocab, hidden/128] bf16) used by live FP8 Micro-TTT to compute
    /// exact closed-form cross-entropy logit push vectors on host RAM.
    lm_head_codes: Option<&'static [u8]>,
    lm_head_scales: Option<&'static [u8]>,
    /// Bounded experience replay buffer `(h_base[hidden], target_delta[hidden], target_id, merge_count)`
    /// preserving earlier live Micro-TTT adaptations across sequential updates.
    ttt_replay: Vec<(Vec<f32>, Vec<f32>, u32, u32)>,
    /// Per-layer bounded replay buffers for on-card multi-layer QSA residual
    /// FP8 Micro-TTT (`Layers [27, 31, 35, 39]`).
    ttt_resid_replay: [Vec<(Vec<f32>, Vec<f32>)>; 4],
    /// Tracks `(slot, n_pages, fnv1a_page_gens)` owning the currently loaded
    /// RT-QSA BVH8 trees so stale trees from a prior session never pollute prefill
    /// or full-cache-hit decode, while same-session warm turns still reuse in 0 ms.
    bvh8_owner_sig: Option<(usize, usize, u64)>,
    /// Keeps the per-slot DFlash2 scratch VRAM allocations alive for the
    /// lifetime of `runners`.
    _sbufs: Vec<ferrite_hal::hip_ffi::VramBuffer>,
    _bbuf: ferrite_hal::hip_ffi::VramBuffer,
    /// Wave 92: best-effort `hipHostRegister` userptr pin for `token_embd`.
    _token_embd_pin: Option<HostPinnedGuard>,
    _lock: std::fs::File,
}

struct PleKeeper {
    wake: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    stop: Arc<AtomicBool>,
    last_signal_ns: std::sync::atomic::AtomicU64,
    origin: std::time::Instant,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PleKeeper {
    #[inline]
    fn signal(&self) {
        const MIN_HEAL_INTERVAL_NS: u64 = 5_000_000_000;
        let now = self.origin.elapsed().as_nanos().max(1) as u64;
        let prev = self.last_signal_ns.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < MIN_HEAL_INTERVAL_NS {
            return;
        }
        if self
            .last_signal_ns
            .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let mut pending = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        self.wake.1.notify_one();
    }
}

impl Drop for PleKeeper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let _g = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.1.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl ServeState {
    #[inline]
    fn signal_ple_keeper(&self) {
        if let Some(keeper) = &self.ple_keeper {
            keeper.signal();
        }
    }
}

struct HostPinnedGuard {
    rt: Arc<HipRuntime>,
    ptr: *mut std::ffi::c_void,
}

unsafe impl Send for HostPinnedGuard {}

impl Drop for HostPinnedGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { self.rt.host_unregister(self.ptr) };
        }
    }
}

fn validate_paged_serve_kv_dtype(dtype: ferrite_kv::KvDtype) -> Result<(), String> {
    if dtype == ferrite_kv::KvDtype::I4R {
        return Err(
            "FAIL-CLOSED: FERRITE_QSA_KV_DTYPE=i4r is not supported in paged serve mode (only i8 paged QSA is supported)"
                .to_string(),
        );
    }
    Ok(())
}

/// Wave 77A: build the live serve engine — the SAME gate order and setup as
/// the one-shot `--prompt --live-gpu --dflash2` path (ADR 0004: env guard
/// (checked in `main`) -> flock -> device select -> Gate 4 VRAM preflight ->
/// open `.rad` -> exact backend -> weights -> DFlash2), kept warm across
/// requests.
fn setup_live_serve(args: &Args) -> Result<ServeState, String> {
    let setup_t0 = std::time::Instant::now();
    // Fail closed before touching any lock or GPU device if an unsupported KV dtype is requested.
    validate_paged_serve_kv_dtype(ferrite_kv::KvDtype::from_env())?;
    // Gate 2: exclusive non-blocking flock (AGENTS.md §1.4).
    let lock = acquire_gfx1201_lock()?;
    // Gate 3: HIP runtime + gfx1201 device selection (PCI 0x7551).
    let rt = Arc::new(HipRuntime::load().map_err(|e| format!("HipRuntime::load: {e}"))?);
    select_gfx1201_device(&rt).map_err(|e| format!("gfx1201 select: {e}"))?;
    // Gate 4: free-VRAM preflight — never OOM a busy GPU.
    let free = gfx1201_free_vram_bytes()?;
    let free_gib = free as f64 / (1u64 << 30) as f64;
    vram_preflight(free)?;
    eprintln!("ferrited serve: gate 4 ok: gfx1201 free VRAM {free_gib:.2} GiB");

    let model = args.model.as_deref().ok_or("--live-gpu requires --model <rad_path>")?;
    // The daemon owns one model for its whole life: leak the container so
    // the gatherer / plane borrows and the runner are 'static.
    let rad: &'static ferrite_weights::RadContainer =
        Box::leak(Box::new(RadContainer::open(model).map_err(|e| format!("{}.rad: {e}", model.display()))?));
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let tok_t0 = std::time::Instant::now();
    let tok = RadTokenizer::from_container(rad).map_err(|e| format!("tokenizer: {e}"))?;
    let tok_ms = tok_t0.elapsed().as_secs_f64() * 1000.0;
    let think_open_id = {
        let ids = tok.encode("<think>");
        if ids.len() == 1 { Some(ids[0]) } else { None }
    };
    let think_close_id = {
        let ids = tok.encode("</think>");
        if ids.len() == 1 { Some(ids[0]) } else { None }
    };
    let tool_call_open_id =
        (0..tok.vocab_size() as u32).find(|&i| tok.token_text(i) == Some("<tool_call>"));
    let tool_call_close_id =
        (0..tok.vocab_size() as u32).find(|&i| tok.token_text(i) == Some("</tool_call>"));
    let im_end_id = (0..tok.vocab_size() as u32).find(|&i| tok.token_text(i) == Some("<|im_end|>"));
    let lookup = RadTokenEmbeddingLookup::new(rad);
    let plan = WeightUploadPlan::build(rad, ferrite_hal::R9700_PROFILE.vram_bytes)
        .map_err(|e| format!("upload plan: {e}"))?;
    let (_dev_entries, dev_total) = ferrite_runtime::layer_bindings::compute_device_layout(rad, &plan)
        .map_err(|e| format!("device layout: {e}"))?;
    // `new_with_bindings_exact_inner` carves `dev_total` (dropped inert trellis
    // tables & scale.col planes save ~1.26 GiB vs raw `plan.vram_total_bytes`).
    let weight_span = dev_total;
    let max_t = SERVE_MAX_T;
    let max_seqs = if args.batch_seqs_set {
        args.batch_seqs.clamp(1, MAX_SERVE_SEQS)
    } else {
        serve_max_seqs()
    };
    let qsa_pages = ferrite_runtime::layer_bindings::qsa_pages_from_env();
    let live_ttt_requested = ferrite_runtime::lora_live_ttt_enabled_from_env();
    let with_lora = args.lora.is_some()
        || ferrite_runtime::layer_bindings::lora_enabled_from_env()
        || live_ttt_requested;
    let scratch_floor = {
        use ferrite_hal::arena::VramArenaPlanner;
        use ferrite_runtime::layer_bindings::{ActivationScratchLayout, ExactScratchLayout};
        let mut planner = VramArenaPlanner::new(usize::MAX);
        let _layout = ActivationScratchLayout::carve_for_exact_paged(
            &mut planner,
            &cfg,
            ferrite_kv::KvDtype::from_env(),
            with_lora,
            max_t,
        )
        .map_err(|e| format!("scratch probe: {e}"))?;
        let _exact_layout = ExactScratchLayout::carve_exact_shared_paged(
            &mut planner,
            &cfg,
            max_t,
            max_seqs,
            qsa_pages,
        )
        .map_err(|e| format!("exact scratch probe: {e}"))?;
        // Use the planner's actual monotonic cursor instead of summing
        // `layout.total_bytes() + exact_layout.total_bytes()` (which
        // double-counted `ActivationScratchLayout` by 368 MiB).
        planner.used_bytes()
    };
    let weight_reserve = scratch_floor.max(WEIGHT_RESERVE_SLACK);
    let capacity = weight_span as usize + weight_reserve + LIVE_ARENA_SLACK;
    let kload_t0 = std::time::Instant::now();
    let kernels = LoadedKernelTable::load(&rt).map_err(|e| format!("kernel table: {e}"))?;
    let kload_ms = kload_t0.elapsed().as_secs_f64() * 1000.0;
    let be_t0 = std::time::Instant::now();
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact_paged_with_lora(
        rt.clone(),
        kernels,
        capacity,
        &cfg,
        max_t,
        max_seqs,
        qsa_pages,
        with_lora,
        &plan,
        Some(rad),
    )
    .map_err(|e| format!("live backend: {e}"))?;
    let be_ms = be_t0.elapsed().as_secs_f64() * 1000.0;
    let mods_t0 = std::time::Instant::now();
    if let Some(lora_path) = args.lora.as_deref() {
        backend
            .load_lora_adapter("served", lora_path)
            .map_err(|e| format!("lora {}: {e}", lora_path.display()))?;
        let mode = if backend.lora_resident_fp8() {
            "fp8-resident (AQL)"
        } else if backend.lora_fp8_enabled() {
            "fp8"
        } else {
            "f32"
        };
        eprintln!(
            "ferrited serve: LoRA adapter active ({mode}, {} resident bytes): {}",
            backend.lora_resident_bytes(),
            lora_path.display()
        );
    }
    if live_ttt_requested {
        if !backend.lora_fp8_enabled() {
            backend
                .set_lora_fp8(true)
                .map_err(|e| format!("live TTT enable FP8 LoRA: {e}"))?;
        }
        let live_rank = std::env::var("FERRITE_LORA_LIVE_RANK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64);
        let live_path = ferrite_runtime::lora_live_ttt_path_from_env();
        let st_ttt = backend
            .init_live_ttt_fp8(live_rank, live_path.as_deref())
            .map_err(|e| format!("init_live_ttt_fp8: {e}"))?;
        eprintln!(
            "ferrited serve: Module #1 live AQL-resident FP8 Micro-TTT ready (rank={}, hidden={}, active={}, vram={} B, aql_resident={}, path={})",
            st_ttt.rank,
            st_ttt.hidden,
            st_ttt.active,
            st_ttt.vram_bytes,
            st_ttt.aql_resident,
            st_ttt.save_path.as_deref().unwrap_or("<memory-only>"),
        );
    }
    // Opt-in AMD silicon acceleration modules (0 B overhead when flags are off).
    if backend.rt_qsa_bvh8_enabled() {
        eprintln!(
            "ferrited serve: Module #2 RT-QSA hardware BVH8 enabled (R={:.2}, auto-syncs on long prefill >= {} tokens)",
            backend.rt_qsa_bvh8_radius(),
            bvh8_auto_sync_min_tokens()
        );
    }
    if backend.swmmac_24_mode().is_enabled() {
        eprintln!(
            "ferrited serve: Module #4A 2:4 sparse SWMMAC mode={:?} enabled",
            backend.swmmac_24_mode()
        );
    }
    if backend.hybrid_moe_zen5_enabled() {
        eprintln!("ferrited serve: Module #3 hybrid R9700 <-> Zen 5 cold-MoE bridge opted in");
    }
    if backend.gpu_aql_self_enqueue_enabled() {
        match backend.init_gpu_aql_autonomous() {
            Ok(ep) => eprintln!(
                "ferrited serve: Module #4B autonomous GPU AQL doorbell ready (ring=0x{:x}, doorbell=0x{:x}, kind={})",
                ep.ring_base_addr, ep.hardware_doorbell_ptr, ep.doorbell_kind
            ),
            Err(e) => eprintln!("ferrited serve: Module #4B autonomous GPU AQL skipped (non-fatal): {e}"),
        }
    }
    if backend.xdna2_hippocampus_enabled() {
        match backend.init_xdna2_hippocampus() {
            Ok(tel) => eprintln!(
                "ferrited serve: Module #5A XDNA 2 Hippocampus NPU ready (fw {}.{}.{}.{}, {} AIE2P cores, {} TOPS)",
                tel.fw_version.0, tel.fw_version.1, tel.fw_version.2, tel.fw_version.3,
                tel.core_tiles, tel.max_tops
            ),
            Err(e) => eprintln!("ferrited serve: Module #5A XDNA 2 NPU skipped on this node (non-fatal): {e}"),
        }
    }
    if backend.vpe61_vision_enabled() {
        match backend.init_vpe61_vision(3840, 2160, 768, 768) {
            Ok(vendor) => eprintln!("ferrited serve: Module #5B VPE 6.1 vision engine ready ({vendor})"),
            Err(e) => eprintln!("ferrited serve: Module #5B VPE 6.1 vision skipped (non-fatal): {e}"),
        }
    }
    let mods_ms = mods_t0.elapsed().as_secs_f64() * 1000.0;
    let pool_pages = backend.qsa_pool_pages();
    // Paged QSA serve mode runs i8 paged kernels (`i4r` is rejected fail-closed
    // at startup by `validate_paged_serve_kv_dtype`).
    let kv_dtype = ferrite_kv::KvDtype::I8;
    let mut kv_pool = ferrite_kv::PagedKvPool::new(
        ferrite_kv::QsaKvGeometry::qwen4_35b_a3b(kv_dtype),
        kv_dtype,
        pool_pages,
        64,
    );
    for s in 0..max_seqs {
        kv_pool.ensure_seq_slot(s as u32);
    }
    let ple_gatherer: PleNgramGatherer<'static> = PleNgramGatherer::new(rad);

    // Stream GPU weights into VRAM FIRST, then evict those ~20 GiB of dead
    // weight pages from Linux page cache (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`)
    // BEFORE warming `token_embd` (0.95 GiB) + `ple_ngram` (19.07 GiB).
    // Otherwise streaming 20+ GiB of GPU weights pushes clean page cache past
    // `MemAvailable` and causes kswapd to evict `ple_ngram` right back to disk.
    let upload_t0 = std::time::Instant::now();
    let uploaded = backend
        .upload_weights(rad, &plan)
        .map_err(|e| format!("weight upload: {e}"))?;
    let upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "ferrited serve: streamed {uploaded} B of repacked device bytes into a {capacity} B arena in {upload_ms:.0} ms"
    );
    drop_rad_gpu_weight_page_cache(rad, model, &plan);

    // Warm `token_embd` synchronously across 8 threads (page-cache read-only,
    // no mlock) and launch a parallel background warmer for `ple_ngram` without
    // delaying startup (default ON unless `FERRITE_BG_PREFAULT=0`).
    let no_prefault = std::env::var_os("FERRITE_NO_PREFAULT").is_some();
    let bg_prefault = !no_prefault
        && std::env::var("FERRITE_BG_PREFAULT")
            .map(|v| v != "0")
            .unwrap_or(true);
    let prefault_on = !no_prefault && !bg_prefault;
    let mut token_embd_pin: Option<HostPinnedGuard> = None;
    if bg_prefault || prefault_on {
        if let Some(plane) = lookup.codes_plane_bytes(rad) {
            let rep = ferrite_runtime::ple_exact::prefault_plane_opts(plane, 8, true);
            // Second fast touch + mincore hole repair BEFORE MADV_RANDOM promotes
            // `token_embd` into `Active(file)` and guarantees 100% residency.
            let _ = touch_plane_active_parallel(plane, 8, false);
            let _ = repair_plane_page_cache_holes(plane, 8, false);
            madvise_page_aligned(plane, libc::MADV_RANDOM);
            let mem_avail = ferrite_runtime::ple_exact::mem_available_bytes();
            eprintln!(
                "ferrited serve: prefault token_embd: {:.2} GiB in {:.0} ms ({})",
                rep.bytes as f64 / (1u64 << 30) as f64,
                rep.ms,
                format_prefault_diag(&rep, mem_avail),
            );
            // Keep `hipHostRegister` userptr pinning opt-in (`FERRITE_PIN_TOKEN_EMBD=1`,
            // default OFF). Pinning a large file-backed model mmap via KFD USERPTR lets
            // Linux page-reclaim/compaction trigger `amdgpu_amdkfd_evict_userptr`, which
            // quiesces all KFD queues on shared-GPU hosts; `prefault_plane_opts` +
            // `MADV_WILLNEED` already keeps embeddings warm without KFD userptr hooks.
            let pin_enabled = std::env::var("FERRITE_PIN_TOKEN_EMBD")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            const MIN_MEM_AVAIL_FOR_PIN: u64 = 16 * (1u64 << 30);
            if !rep.mlocked
                && pin_enabled
                && rt.has_host_register()
                && mem_avail.unwrap_or(0) >= MIN_MEM_AVAIL_FOR_PIN
            {
                let ptr = plane.as_ptr() as *mut std::ffi::c_void;
                let flags = ferrite_hal::hip_ffi::HIP_HOST_REGISTER_PORTABLE
                    | ferrite_hal::hip_ffi::HIP_HOST_REGISTER_READ_ONLY;
                let pin_t0 = std::time::Instant::now();
                match unsafe { rt.host_register(ptr, plane.len(), flags) } {
                    Ok(()) => {
                        eprintln!(
                            "ferrited serve: hipHostRegister token_embd: pinned {:.2} GiB in {:.0} ms (bypasses RLIMIT_MEMLOCK)",
                            plane.len() as f64 / (1u64 << 30) as f64,
                            pin_t0.elapsed().as_secs_f64() * 1000.0,
                        );
                        token_embd_pin = Some(HostPinnedGuard { rt: rt.clone(), ptr });
                    }
                    Err(e) => {
                        eprintln!("ferrited serve: hipHostRegister token_embd skipped (non-fatal): {e}");
                    }
                }
            }
        }
    }
    let embd_span: Option<(usize, usize)> = lookup
        .codes_plane_bytes(rad)
        .map(|p| (p.as_ptr() as usize, p.len()));
    let (ple_warmed, ple_keeper): (Option<Arc<AtomicBool>>, Option<PleKeeper>) = if bg_prefault {
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = done.clone();
        let wake = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let wake_bg = wake.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let table = ple_gatherer.table_slice();
        let (addr, len) = (table.as_ptr() as usize, table.len());
        let handle = std::thread::Builder::new()
            .name("ple-keeper".to_string())
            .spawn(move || {
                unsafe {
                    libc::nice(5);
                }
                let t_ple = std::time::Instant::now();
                let plane = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                if let Some((repaired_pages, miss_pages)) =
                    warm_plane_page_cache_parallel(plane, 8, true)
                {
                    done_bg.store(true, Ordering::Release);
                    eprintln!(
                        "ferrited serve: bg warmed ple_ngram: {:.2} GiB in {:.0} ms (8 threads, page cache, no mlock, repaired={:.1} MiB, miss={:.1} MiB)",
                        len as f64 / (1u64 << 30) as f64,
                        t_ple.elapsed().as_secs_f64() * 1000.0,
                        (repaired_pages * 4096) as f64 / (1024.0 * 1024.0),
                        (miss_pages * 4096) as f64 / (1024.0 * 1024.0),
                    );
                } else {
                    return;
                }
                // Lower priority after initial startup warm so runtime background
                // healing never contends with live decode or HTTP SSE threads.
                unsafe {
                    libc::nice(5);
                }
                while !stop_bg.load(Ordering::Acquire) && !STOPPING.load(Ordering::Relaxed) {
                    let mut pending = wake_bg.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*pending
                        && !stop_bg.load(Ordering::Acquire)
                        && !STOPPING.load(Ordering::Relaxed)
                    {
                        let (g, _) = wake_bg
                            .1
                            .wait_timeout(pending, std::time::Duration::from_millis(250))
                            .unwrap_or_else(|e| e.into_inner());
                        pending = g;
                    }
                    if stop_bg.load(Ordering::Acquire) || STOPPING.load(Ordering::Relaxed) {
                        break;
                    }
                    *pending = false;
                    drop(pending);

                    let t_heal = std::time::Instant::now();
                    let mut total_repaired = 0usize;
                    let mut total_miss = 0usize;
                    if let Some((e_addr, e_len)) = embd_span {
                        let embd =
                            unsafe { std::slice::from_raw_parts(e_addr as *const u8, e_len) };
                        if let Some((r, m)) = repair_plane_page_cache_holes(embd, 4, true) {
                            total_repaired += r;
                            total_miss += m;
                        } else {
                            break;
                        }
                    }
                    if let Some((r, m)) = repair_plane_page_cache_holes(plane, 4, true) {
                        total_repaired += r;
                        total_miss += m;
                    } else {
                        break;
                    }
                    if total_repaired > 0 {
                        // `MADV_WILLNEED` leaves the VMA's `MADV_RANDOM` flag intact, so
                        // we never need `madvise(MADV_RANDOM)` (which takes `mmap_write_lock`).
                        eprintln!(
                            "ferrited serve: ple-keeper healed {:.1} MiB in {:.0} ms (miss={:.1} MiB)",
                            (total_repaired * 4096) as f64 / (1024.0 * 1024.0),
                            t_heal.elapsed().as_secs_f64() * 1000.0,
                            (total_miss * 4096) as f64 / (1024.0 * 1024.0),
                        );
                    }
                }
            })
            .ok();
        let keeper = handle.map(|h| PleKeeper {
            wake,
            stop,
            last_signal_ns: std::sync::atomic::AtomicU64::new(0),
            origin: std::time::Instant::now(),
            handle: Some(h),
        });
        (Some(done), keeper)
    } else {
        (None, None)
    };
    let ple_warmer: Option<std::thread::JoinHandle<()>> = if prefault_on {
        let table = ple_gatherer.table_slice();
        let (addr, len) = (table.as_ptr() as usize, table.len());
        std::thread::Builder::new()
            .name("ple-prefault".to_string())
            .spawn(move || {
                let plane = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                let rep = ferrite_runtime::ple_exact::prefault_plane_opts(plane, 8, false);
                eprintln!(
                    "ferrited serve: prefault ple_ngram: {:.2} GiB in {:.0} ms (mlocked={} no-mlock)",
                    rep.bytes as f64 / (1u64 << 30) as f64,
                    rep.ms,
                    rep.mlocked,
                );
            })
            .ok()
    } else {
        None
    };

    let df_t0 = std::time::Instant::now();
    // DFlash2 wiring — the one-shot chain path at C=1.
    use ferrite_hal::hip_ffi::VramBuffer;
    use ferrite_runtime::dflash2_runner::{
        Dflash2BatchScratch, Dflash2Bindings, Dflash2KernelTable, Dflash2Runner, Dflash2Scratch,
        DF_BLOCK, DF_HIDDEN,
    };
    const MASK_TOKEN: u32 = 248077; // draft.dflash_config.mask_token_id
    backend
        .enable_dflash2_spec()
        .map_err(|e| format!("enable_dflash2_spec: {e}"))?;
    let zero_copy_gdn = std::env::var("FERRITE_NO_ZEROCOPY_GDN")
        .map(|v| v != "1")
        .unwrap_or(true);
    backend.set_zero_copy_gdn_restore(zero_copy_gdn);
    let spec_ingest_overlap = std::env::var("FERRITE_SPEC_INGEST_OVERLAP")
        .map(|v| v == "1")
        .unwrap_or(false);
    backend.set_spec_ingest_overlap(spec_ingest_overlap);
    // Wave 90A: keep `restore_overlap` enabled (default ON unless
    // `FERRITE_RESTORE_OVERLAP=0`) even with `zero_copy_gdn = true`:
    // `restore_spec_state_seqs` writes only `gdn_conv_state_all` +
    // `ple_conv_hist_bf16` on `aux_stream`, completely disjoint from
    // `ingest_context_taps` + `launch_draft_7_tokens_with_anchor_async` on
    // `self.stream`, and joins before the next trunk verify graph.
    let taps_dev = backend
        .exact_dfsrc_taps_dev()
        .ok_or("exact scratch carries no dfsrc_taps plane")?;
    let (dev_entries, _dev_total) = ferrite_runtime::layer_bindings::compute_device_layout(rad, &plan)
        .map_err(|e| format!("device layout: {e}"))?;
    let mut df_placements = Vec::new();
    for p in plan.placements.iter().filter(|p| {
        p.name.starts_with("dflash.") || p.name == "output.weight"
    }) {
        let dev = dev_entries
            .iter()
            .find(|d| d.entry_idx == p.entry_idx)
            .ok_or(format!("{} has no device placement", p.name))?;
        let mut q = p.clone();
        q.vram_offset = Some(dev.device_offset);
        df_placements.push(q);
    }
    let df_plan = ferrite_weights::WeightUploadPlan {
        placements: df_placements,
        vram_total_bytes: 0,
        ple_table: None,
    };
    let wbase = backend.arena().base_ptr() as u64 + backend.weight_region_offset();
    let df_bindings = Dflash2Bindings::resolve(rad, &df_plan, wbase)
        .map_err(|e| format!("dflash bindings: {e}"))?;
    // Load ONLY the 2 DFlash2 HSACO bundles once (reusing across all runners via
    // `new_with_shared_kernels` — avoids reloading 46 bundles + 4 extra copies).
    let df_kernels: &'static LoadedKernelTable = Box::leak(Box::new(
        LoadedKernelTable::load_bundles(&rt, &["ferrite_dflash2", "ferrite_dflash2_drafter"])
            .map_err(|e| format!("dflash kernel table: {e}"))?,
    ));
    let kfn = |name: &str| df_kernels.kernel(name).map_err(|e| format!("kernel {name}: {e}"));
    let ktab = Dflash2KernelTable {
        rmsnorm: kfn("ferrite_dflash_rmsnorm_bf16")?,
        qknorm_rope: kfn("ferrite_dflash_qknorm_rope_h128")?,
        cross_self_attn: kfn("ferrite_dflash_cross_self_attn_h128")?,
        swiglu: kfn("ferrite_dflash_swiglu_bf16")?,
        draft_head: kfn("ferrite_dflash_draft_head_u2_argmax")?,
        draft_head_batched: kfn("ferrite_dflash_draft_head_u2_argmax_t7")?,
        draft_head_r4: kfn("ferrite_dflash_draft_head_u2_argmax_r4")?,
        partial_fold: kfn("ferrite_dflash_partial_fold")?,
        rmsnorm_quant: kfn("ferrite_dflash_rmsnorm_quant_i8")?,
        swiglu_quant: kfn("ferrite_dflash_swiglu_quant_i8")?,
        fwht_quant: kfn("ferrite_dflash_fwht_quant_i8")?,
        affine_gemm: kfn("ferrite_dflash_affine_i8_gemm")?,
        affine_gemm_t8: kfn("ferrite_dflash_affine_i8_gemm_t8")?,
        add_bf16: kfn("ferrite_dflash_add_bf16")?,
        copy_bf16: kfn("ferrite_dflash_copy_bf16")?,
        bf16_gemm: kfn("ferrite_dflash_bf16_gemm_t8")?,
        conv: kfn("ferrite_dflash_conv_bf16")?,
        draft_head_topk: kfn("ferrite_dflash_draft_head_u2_topk_r4")?,
        topk_merge: kfn("ferrite_dflash_topk_merge")?,
        topk_rank: kfn("ferrite_dflash_topk_rank")?,
        select: kfn("ferrite_dflash_select")?,
        rerank: kfn("ferrite_dflash_rerank_i8")?,
        draft_head_topk_batch: kfn("ferrite_dflash_draft_head_u2_topk_r4_batch")?,
        select_seqs: kfn("ferrite_dflash_select_seqs")?,
        bf16_gemm_t32: kfn("ferrite_dflash_bf16_gemm_t32")?,
        w45_wmma: kfn("ferrite_w45_dflash_i8_wmma")?,
        draft_head_topk_listed: kfn("ferrite_dflash_draft_head_u2_topk_r4_listed")?,
        draft_head_topk_batch_listed: kfn("ferrite_dflash_draft_head_u2_topk_r4_batch_listed")?,
    };
    backend.open_setup_window();
    let mut sbufs: Vec<VramBuffer> = Vec::with_capacity(max_seqs);
    let mut runners: Vec<Dflash2Runner<'static>> = Vec::with_capacity(max_seqs);
    let use_draft_vocab = std::env::var_os("FERRITE_DF_DRAFT_VOCAB")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let mut primary_df_scratch: Option<Dflash2Scratch> = None;
    for slot_i in 0..max_seqs {
        let (sbuf, scratch) = if let Some(shared) = primary_df_scratch.as_ref() {
            let cap = ferrite_runtime::dflash2_runner::DF_SHARED_SLOT_SCRATCH_CAP;
            let sbuf = VramBuffer::alloc(&rt, cap)
                .map_err(|e| format!("dflash shared slot {slot_i} scratch: {e}"))?;
            let mut splanner = ferrite_hal::arena::VramArenaPlanner::new(cap);
            let scratch = Dflash2Scratch::carve_shared_slot(sbuf.ptr() as u64, &mut splanner, shared)
                .map_err(|e| format!("dflash shared slot {slot_i} carve: {e}"))?;
            (sbuf, scratch)
        } else {
            let cap = ferrite_runtime::dflash2_runner::DF_SCRATCH_CAP;
            let sbuf = VramBuffer::alloc(&rt, cap)
                .map_err(|e| format!("dflash scratch: {e}"))?;
            let mut splanner = ferrite_hal::arena::VramArenaPlanner::new(cap);
            let scratch = Dflash2Scratch::carve(sbuf.ptr() as u64, &mut splanner)
                .map_err(|e| format!("dflash scratch carve: {e}"))?;
            primary_df_scratch = Some(scratch.clone());
            (sbuf, scratch)
        };
        // Production daemon defaults `draft_vocab` ON (opt-out `FERRITE_DF_DRAFT_VOCAB=0`).
        let mut runner = Dflash2Runner::new_with_shared_kernels(
            rt.clone(),
            backend.stream_handle(),
            ktab,
            df_kernels,
            df_bindings.clone(),
            scratch,
        )
        .map_err(|e| format!("dflash runner: {e}"))?;
        runner.set_draft_vocab(use_draft_vocab);
        runners.push(runner);
        sbufs.push(sbuf);
    }
    let bbuf = VramBuffer::alloc(&rt, ferrite_runtime::dflash2_runner::DF_BATCH_SCRATCH_CAP)
        .map_err(|e| format!("dflash batch scratch: {e}"))?;
    let mut bplanner = ferrite_hal::arena::VramArenaPlanner::new(
        ferrite_runtime::dflash2_runner::DF_BATCH_SCRATCH_CAP,
    );
    let batch_scratch = Dflash2BatchScratch::carve(bbuf.ptr() as u64, &mut bplanner)
        .map_err(|e| format!("dflash batch carve: {e}"))?;
    runners[0].set_batch_scratch(batch_scratch);
    if std::env::var_os("FERRITE_MAX_DF_INGEST_GRAPHS").is_none() {
        // Eager ingest across ALL slots avoids lazy ROCm HIP graph arena growth
        // across `(counts, slot_key, n_ctx)` combinations (`0.00 MiB` wave drift)
        // and measured 3x lower latency (`0.05 ms` vs `0.15-0.22 ms`) under C=4.
        for r in &mut runners {
            r.set_max_ingest_graphs(0);
        }
    }
    backend.freeze_allocs();
    let df_ms = df_t0.elapsed().as_secs_f64() * 1000.0;
    let mut mask_row = vec![0u16; DF_HIDDEN];
    lookup
        .embed_token_bf16(rad, MASK_TOKEN, &mut mask_row)
        .map_err(|e| format!("mask embedding: {e}"))?;
    // Rows 1..7 of the verify block stay MASK: pinned host staging avoids pageable bounce on cold start.
    let mut mask_block = PinnedHost::alloc(&rt, (DF_BLOCK - 1) * DF_HIDDEN * 2)
        .map_err(|e| format!("mask pinned staging: {e}"))?;
    {
        let row_bytes = DF_HIDDEN * 2;
        let dst = mask_block.as_mut_bytes();
        let src = unsafe { std::slice::from_raw_parts(mask_row.as_ptr().cast::<u8>(), row_bytes) };
        for chunk in dst.chunks_exact_mut(row_bytes) {
            chunk.copy_from_slice(src);
        }
    }
    let arow_pinned = PinnedHost::alloc(&rt, max_seqs * DF_HIDDEN * 2)
        .map_err(|e| format!("anchor pinned staging: {e}"))?;
    if let Some(h) = ple_warmer {
        let _ = h.join();
    }
    if prefault_on {
        backend.set_ple_prefaulted(true);
    }
    let embd_plane = lookup.codes_plane_bytes(rad);
    let embd_vocab = embd_plane.map_or(0, |p| p.len() / (cfg.hidden_size * 2));
    let plane_ok = embd_plane.is_some_and(|_| {
        cfg!(target_endian = "little")
            && embd_plane.is_some_and(|p| (p.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>()))
    });
    let suffix_enabled = std::env::var("FERRITE_SUFFIX_DRAFT").map(|v| v == "1").unwrap_or(false);
    let policy_enabled = std::env::var("FERRITE_DRAFT_POLICY").map(|v| v == "1").unwrap_or(false)
        || args.draft_policy;
    let suffix_drafters: Vec<Option<ferrite_runtime::SuffixDrafter>> = (0..max_seqs)
        .map(|_| {
            (suffix_enabled || policy_enabled)
                .then(|| ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16))
        })
        .collect();
    let adaptive_draft = args.adaptive_draft
        || std::env::var("FERRITE_ADAPTIVE_DRAFT").map(|v| v == "1").unwrap_or(false);
    let greedy_screened = std::env::var("FERRITE_GREEDY_SCREENED")
        .map(|v| v == "1")
        .unwrap_or(false);
    // Ferrite v0.2: prewarm paged spec-verify AQL PassTapes / HIP graphs across
    // `C=1..=max_seqs` and bucket positions so runtime capture stalls are zero.
    let prewarm_spec = std::env::var("FERRITE_PREWARM_SPEC")
        .map(|v| v != "0")
        .unwrap_or(true);
    if prewarm_spec && (backend.exact_hip_graph() || backend.aql_tape_enabled()) {
        let max_ctx_tokens = pool_pages * ferrite_runtime::layer_bindings::EXACT_QSA_PAGE_SLOTS;
        let widths: &[usize] = if adaptive_draft { &[4, 5, 6, 7, 8] } else { &[8] };
        let c1_extra_widths: &[usize] = if adaptive_draft { &[2, 3] } else { &[] };
        let active_c_values: Vec<usize> = (1..=max_seqs).collect();
        let bucket_positions: Vec<usize> = [0usize, 12_000, 30_000, 44_000, 50_000, 68_000, 180_000]
            .into_iter()
            .filter(|&p| p + 8 <= max_ctx_tokens)
            .collect();
        if !bucket_positions.is_empty() {
            let pw_t0 = std::time::Instant::now();
            // Prewarm BOTH greedy (`lm_topk_gpu = false`) and sampling (`true`)
            // so neither temperature=0 nor temperature>0 pays cold AQL compile
            // stalls on its first wave. Include `T = 2, 3` for `C = 1` so zero-lag
            // confidence gating hits prewarmed AQL PassTapes on hard tokens.
            backend.set_lm_topk_gpu(false);
            let mut n_graphs = backend
                .prewarm_spec_verify_graphs_paged(&active_c_values, widths, &bucket_positions)
                .map_err(|e| format!("prewarm_spec_verify_graphs_paged (greedy): {e}"))?;
            if !c1_extra_widths.is_empty() {
                n_graphs += backend
                    .prewarm_spec_verify_graphs_paged(&[1], c1_extra_widths, &bucket_positions)
                    .map_err(|e| format!("prewarm_spec_verify_graphs_paged (greedy c1 T=2..3): {e}"))?;
            }
            backend.set_lm_topk_gpu(true);
            n_graphs += backend
                .prewarm_spec_verify_graphs_paged(&active_c_values, widths, &bucket_positions)
                .map_err(|e| format!("prewarm_spec_verify_graphs_paged (sampling): {e}"))?;
            if !c1_extra_widths.is_empty() {
                n_graphs += backend
                    .prewarm_spec_verify_graphs_paged(&[1], c1_extra_widths, &bucket_positions)
                    .map_err(|e| format!("prewarm_spec_verify_graphs_paged (sampling c1 T=2..3): {e}"))?;
            }
            eprintln!(
                "ferrited serve: prewarmed {n_graphs} paged spec-verify {} (greedy+sampling, C=1..={max_seqs}, widths={widths:?}+c1:{c1_extra_widths:?}, pos={bucket_positions:?}) in {:.0} ms",
                if backend.aql_tape_enabled() { "AQL PassTapes" } else { "HIP graphs" },
                pw_t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        let df_pw_t0 = std::time::Instant::now();
        let df_ks: &[usize] = if adaptive_draft { &[1, 2, 3, 4, 5, 6, 7] } else { &[7] };
        let n_df_graphs = Dflash2Runner::prewarm_draft_graphs(&mut runners, df_ks)
            .map_err(|e| format!("prewarm_draft_graphs: {e}"))?;
        if n_df_graphs > 0 {
            eprintln!(
                "ferrited serve: prewarmed {n_df_graphs} DFlash2 draft HIP graphs (C=1 + C={max_seqs}, ks={df_ks:?}) in {:.0} ms",
                df_pw_t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
    let (lm_head_codes, lm_head_scales) = resolve_lm_head_planes(rad);
    let initial_ttt_replay: Vec<(Vec<f32>, Vec<f32>, u32, u32)> = backend
        .export_live_ttt_replay_pairs()
        .into_iter()
        .map(|(h, d)| (h, d, 0u32, 1u32))
        .collect();
    let initial_ttt_resid_replay = backend.export_live_ttt_resid_replay_pairs();
    let resid_restored: usize = initial_ttt_resid_replay.iter().map(Vec::len).sum();
    if !initial_ttt_replay.is_empty() || resid_restored > 0 {
        eprintln!(
            "ferrited serve: restored {} pre-LM + {} multi-layer FP8 Micro-TTT replay slots from disk",
            initial_ttt_replay.len(),
            resid_restored,
        );
    }

    eprintln!(
        "ferrited serve: startup ready in {:.0} ms (tok={tok_ms:.0} ms, kload={kload_ms:.0} ms, backend={be_ms:.0} ms, mods={mods_ms:.0} ms, upload={upload_ms:.0} ms, df={df_ms:.0} ms, arena={:.2} GiB)",
        setup_t0.elapsed().as_secs_f64() * 1000.0,
        capacity as f64 / (1u64 << 30) as f64,
    );
    Ok(ServeState {
        backend,
        runners,
        max_seqs,
        kv_pool,
        rt,
        rad,
        cfg,
        tok,
        lookup,
        ple_gatherer,
        taps_dev,
        embd_plane,
        embd_vocab,
        plane_ok,
        mask_block,
        arow_pinned,
        suffix_enabled,
        policy_enabled,
        // The serve invocation carries no --prompt, so the --dflash2-gated
        // flags are refused there: env opts the serve loop in instead.
        adaptive_draft,
        adaptive_hold: std::env::var("FERRITE_ADAPTIVE_HOLD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|h| (1..=64).contains(h))
            .unwrap_or(args.adaptive_hold),
        greedy_screened,
        prefill_chunk: serve_prefill_chunk(),
        serve_max: serve_max_tokens(),
        max_prompt: serve_max_prompt_tokens(),
        mid_ckpt_step: serve_mid_ckpt_step(),
        // Wave 78B / Wave 93 / v0.2: 64 host-RAM + paged-VRAM checkpoint slots
        // with bounded host-RAM checkpoint (`FERRITE_CKPT_RAM_MIB`, default 4096 MiB)
        // and QSA KV backup (`FERRITE_PREFIX_KV_RAM_GIB`, default 16 GiB).
        prefix: PrefixCheckpointCache::with_budgets(
            DEFAULT_PREFIX_CACHE_SLOTS,
            serve_prefix_kv_ram_bytes(),
            serve_ckpt_ram_bytes(),
        ),
        suffix_drafters,
        think_open_id,
        think_close_id,
        tool_call_open_id,
        tool_call_close_id,
        im_end_id,
        ple_warmed,
        ple_keeper,
        lm_head_codes,
        lm_head_scales,
        ttt_replay: initial_ttt_replay,
        ttt_resid_replay: initial_ttt_resid_replay,
        bvh8_owner_sig: None,
        _sbufs: sbufs,
        _bbuf: bbuf,
        _token_embd_pin: token_embd_pin,
        _lock: lock,
    })
}

fn format_prefault_diag(
    rep: &ferrite_runtime::PrefaultReport,
    mem_avail: Option<u64>,
) -> String {
    let rlimit = match rep.rlimit_memlock_bytes {
        Some(u64::MAX) => "unlimited".to_string(),
        Some(b) => format!("{:.2} GiB ({b} B)", b as f64 / (1u64 << 30) as f64),
        None => "none".to_string(),
    };
    let avail = match mem_avail {
        Some(b) => format!("{:.2} GiB ({b} B)", b as f64 / (1u64 << 30) as f64),
        None => "unknown".to_string(),
    };
    format!(
        "mlocked={} mlock_errno={:?} rlimit_memlock_bytes={} mem_available_bytes={}",
        rep.mlocked, rep.mlock_errno, rlimit, avail
    )
}

/// Evict ONLY GPU-resident `.rad` weight ranges from PTEs (`MADV_DONTNEED`) and
/// Linux page cache (`POSIX_FADV_DONTNEED`), preserving `ple_ngram` (`CpuMmapOnly`)
/// and `token_embd` so warm restarts keep 19.07 GiB + 0.95 GiB hot in RAM.
fn drop_rad_gpu_weight_page_cache(
    rad: &RadContainer,
    path: &std::path::Path,
    plan: &WeightUploadPlan,
) {
    use std::os::unix::io::AsRawFd;
    let slice = rad.mmap_slice();
    if slice.is_empty() {
        return;
    }
    let mut ranges: Vec<(u64, u64)> = plan
        .placements
        .iter()
        .filter(|p| {
            p.tier == ferrite_weights::MappingTier::VramResident
                && !p.name.contains("token_embd")
        })
        .map(|p| (p.file_offset, p.file_offset.saturating_add(p.bytes)))
        .collect();
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable_by_key(|r| r.0);
    // Merge adjacent/overlapping ranges so we issue only a handful of syscalls.
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(16);
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + 64 * 1024
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    let file = std::fs::File::open(path).ok();
    const PAGE: usize = 4096;
    for (s, e) in merged {
        // Shrink inward to whole pages so we never touch neighboring `ple_ngram` / `token_embd` pages.
        let s_pg = (s as usize).div_ceil(PAGE) * PAGE;
        let e_pg = ((e as usize).min(slice.len()) / PAGE) * PAGE;
        if e_pg <= s_pg {
            continue;
        }
        let len = e_pg - s_pg;
        unsafe {
            libc::madvise(
                slice.as_ptr().add(s_pg).cast_mut().cast(),
                len,
                libc::MADV_DONTNEED,
            );
            if let Some(ref f) = file {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    s_pg as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
    }
}

/// Minimum prompt length (tokens) before `ferrited serve` auto-builds Module #2
/// RT-QSA BVH8 trees at the end of prefill. At `< 128K` under DFlash2 spec
/// decode (`T = 4..8` or `C = 2..4`), linear `w79c_qsa_select_top512` takes
/// `< 0.08 ms` and BVH8 is not dispatched unless `FERRITE_RT_QSA_BVH8_ALL_T=1`.
fn bvh8_auto_sync_min_tokens() -> usize {
    if let Ok(v) = std::env::var("FERRITE_RT_QSA_BVH8_MIN_TOKENS")
        && let Ok(n) = v.trim().parse::<usize>()
    {
        return n.max(2048);
    }
    if std::env::var("FERRITE_RT_QSA_BVH8_ALL_T").as_deref() == Ok("1") {
        8_192
    } else {
        131_072
    }
}

/// Minimum prompt length (tokens) required before saving an end-of-prompt
/// `61.6 MiB` recurrent prefix checkpoint (`FERRITE_MIN_PREFIX_CKPT_TOKENS`,
/// default `256`). Below `256` tokens, re-prefilling takes `< 35 ms` (faster
/// than PCIe checkpoint capture + restore) and skipping short prompts prevents
/// stalling concurrent `C=4` waves and avoids `+400 MiB/wave` host RAM bloat.
fn min_prefix_ckpt_tokens() -> usize {
    std::env::var("FERRITE_MIN_PREFIX_CKPT_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(256)
}

/// Page-aligned `madvise` wrapper so sub-slices starting mid-page never hit `EINVAL`.
fn madvise_page_aligned(slice: &[u8], advice: libc::c_int) {
    if slice.is_empty() {
        return;
    }
    const PAGE: usize = 4096;
    let base = slice.as_ptr() as usize;
    let end = base + slice.len();
    let a_start = base & !(PAGE - 1);
    let a_end = (end + PAGE - 1) & !(PAGE - 1);
    unsafe {
        libc::madvise(a_start as *mut libc::c_void, a_end - a_start, advice);
    }
}

/// Wave 83: non-pinning page-cache warmer (`MADV_WILLNEED` + 4 KiB read touch,
/// NO `mlock` so Linux can evict cleanly if RAM is needed). When `cancellable`
/// is true, aborts early if `STOPPING` is set and returns `false`.
fn warm_plane_page_cache(plane: &[u8], cancellable: bool) -> bool {
    const CHUNK_BYTES: usize = 64 * 1024 * 1024;
    let mut acc: u64 = 0;
    for chunk in plane.chunks(CHUNK_BYTES) {
        if cancellable && STOPPING.load(Ordering::Relaxed) {
            return false;
        }
        madvise_page_aligned(chunk, libc::MADV_WILLNEED);
        let mut off = 0usize;
        while off < chunk.len() {
            acc = acc.wrapping_add(chunk[off] as u64);
            off += 4096;
        }
    }
    std::hint::black_box(acc);
    true
}

/// Fast 4 KiB read-touch pass across `threads` threads (no `MADV_WILLNEED`),
/// used as a second touch to promote pages from Linux's `Inactive(file)` LRU
/// into `Active(file)` so background reclaim evicts cold build/log files first.
fn touch_plane_active_parallel(plane: &[u8], threads: usize, cancellable: bool) -> bool {
    let n = plane.len();
    if n == 0 {
        return true;
    }
    const ALIGN_2M: usize = 2 * 1024 * 1024;
    let threads = threads.clamp(1, 16);
    let stride = n.div_ceil(threads).div_ceil(ALIGN_2M) * ALIGN_2M;
    let ok = AtomicBool::new(true);
    std::thread::scope(|sc| {
        for part in plane.chunks(stride.max(ALIGN_2M)) {
            let ok_ref = &ok;
            sc.spawn(move || {
                let mut acc: u64 = 0;
                for chunk in part.chunks(64 * 1024 * 1024) {
                    if cancellable && STOPPING.load(Ordering::Relaxed) {
                        ok_ref.store(false, Ordering::Relaxed);
                        return;
                    }
                    let mut off = 0usize;
                    while off < chunk.len() {
                        acc = acc.wrapping_add(chunk[off] as u64);
                        off += 4096;
                    }
                }
                std::hint::black_box(acc);
            });
        }
    });
    ok.load(Ordering::Relaxed)
}

/// Scan `plane` with `mincore(2)` in 4 MiB page-aligned chunks across up to 8
/// threads and immediately fault back any pages evicted by reclaim. Using
/// 4 MiB `MADV_WILLNEED` sub-chunks across 8 threads heals multi-GiB evictions
/// in ~500 ms (vs 30+ s single-threaded) while taking only `mmap_read_lock`.
/// Returns `Some((repaired_pages, remaining_missing_pages))` or `None` if cancelled.
fn repair_plane_page_cache_holes(
    plane: &[u8],
    max_threads: usize,
    cancellable: bool,
) -> Option<(usize, usize)> {
    use std::sync::atomic::AtomicUsize;
    let n = plane.len();
    if n == 0 {
        return Some((0, 0));
    }
    const PAGE: usize = 4096;
    const CHUNK_PAGES: usize = 1024; // 4 MiB (fits cleanly in NVMe readahead queue)
    const CHUNK_BYTES: usize = CHUNK_PAGES * PAGE;
    const ALIGN_2M: usize = 2 * 1024 * 1024;
    let threads = if n >= 128 * 1024 * 1024 {
        max_threads.clamp(1, 8)
    } else {
        1
    };

    let repair_slice = |part: &[u8], do_repair: bool| -> Option<(usize, usize)> {
        let base = part.as_ptr() as usize;
        let end = base + part.len();
        let a_start = base & !(PAGE - 1);
        let a_end = (end + PAGE - 1) & !(PAGE - 1);
        let mut vec = [0u8; CHUNK_PAGES];
        let mut repaired = 0usize;
        let mut miss = 0usize;
        let mut acc: u64 = 0;
        let mut cur = a_start;
        while cur < a_end {
            if cancellable && STOPPING.load(Ordering::Relaxed) {
                return None;
            }
            let len = (a_end - cur).min(CHUNK_BYTES);
            let npages = len / PAGE;
            let rc = unsafe { libc::mincore(cur as *mut libc::c_void, len, vec.as_mut_ptr()) };
            if rc == 0 {
                let mut first_miss: Option<usize> = None;
                let mut last_miss = 0usize;
                let mut chunk_miss = 0usize;
                for (pi, &b) in vec[..npages].iter().enumerate() {
                    if (b & 1) == 0 {
                        if first_miss.is_none() {
                            first_miss = Some(pi);
                        }
                        last_miss = pi;
                        chunk_miss += 1;
                    }
                }
                miss += chunk_miss;
                if let Some(f) = first_miss && do_repair {
                    let sub_start = cur + f * PAGE;
                    let sub_len = (last_miss - f + 1) * PAGE;
                    unsafe {
                        libc::madvise(sub_start as *mut libc::c_void, sub_len, libc::MADV_WILLNEED);
                    }
                    for (pi, &b) in vec[f..=last_miss].iter().enumerate() {
                        if (b & 1) == 0 {
                            let paddr = cur + (f + pi) * PAGE;
                            let raddr = paddr.max(base);
                            if raddr < end {
                                acc = acc.wrapping_add(unsafe { *(raddr as *const u8) } as u64);
                            }
                        }
                    }
                    repaired += chunk_miss;
                }
            }
            cur += len;
        }
        std::hint::black_box(acc);
        Some((repaired, miss))
    };

    let mut total_repaired = 0usize;
    for pass in 0..3 {
        let do_repair = pass < 2;
        let (pass_rep, pass_miss) = if threads == 1 {
            repair_slice(plane, do_repair)?
        } else {
            let stride = (n.div_ceil(threads).div_ceil(ALIGN_2M) * ALIGN_2M).max(ALIGN_2M);
            let rep_tot = AtomicUsize::new(0);
            let miss_tot = AtomicUsize::new(0);
            let ok = AtomicBool::new(true);
            std::thread::scope(|sc| {
                for part in plane.chunks(stride) {
                    let rep_ref = &rep_tot;
                    let miss_ref = &miss_tot;
                    let ok_ref = &ok;
                    sc.spawn(move || match repair_slice(part, do_repair) {
                        Some((r, m)) => {
                            rep_ref.fetch_add(r, Ordering::Relaxed);
                            miss_ref.fetch_add(m, Ordering::Relaxed);
                        }
                        None => ok_ref.store(false, Ordering::Relaxed),
                    });
                }
            });
            if !ok.load(Ordering::Relaxed) {
                return None;
            }
            (rep_tot.load(Ordering::Relaxed), miss_tot.load(Ordering::Relaxed))
        };
        total_repaired += pass_rep;
        if pass_miss == 0 || pass == 2 {
            return Some((total_repaired, pass_miss));
        }
    }
    Some((total_repaired, 0))
}

/// Multi-threaded cancellable page-cache warmer for `ple_ngram` (`19.07 GiB`).
/// Performs Pass 1 (`MADV_WILLNEED` + 4 KiB touch) to pull pages from NVMe,
/// runs Pass 2 (in-RAM 4 KiB touch, ~60 ms) to promote pages into `Active(file)`,
/// runs Pass 3 (`mincore` verification + hole repair for any pages reclaimed
/// mid-warm), then sets `MADV_RANDOM` for steady-state random token lookups.
fn warm_plane_page_cache_parallel(
    plane: &[u8],
    threads: usize,
    cancellable: bool,
) -> Option<(usize, usize)> {
    let n = plane.len();
    if n == 0 {
        return Some((0, 0));
    }
    const ALIGN_2M: usize = 2 * 1024 * 1024;
    let threads = threads.clamp(1, 16);
    let pass1_ok = if threads == 1 {
        warm_plane_page_cache(plane, cancellable)
    } else {
        let stride = (n.div_ceil(threads).div_ceil(ALIGN_2M) * ALIGN_2M).max(ALIGN_2M);
        let ok = AtomicBool::new(true);
        std::thread::scope(|sc| {
            for part in plane.chunks(stride) {
                let ok_ref = &ok;
                sc.spawn(move || {
                    if !warm_plane_page_cache(part, cancellable) {
                        ok_ref.store(false, Ordering::Relaxed);
                    }
                });
            }
        });
        ok.load(Ordering::Relaxed)
    };
    if !pass1_ok {
        return None;
    }
    if !touch_plane_active_parallel(plane, threads, cancellable) {
        return None;
    }
    let stats = repair_plane_page_cache_holes(plane, threads, cancellable)?;
    madvise_page_aligned(plane, libc::MADV_RANDOM);
    Some(stats)
}

/// Wave 80: fast deterministic SplitMix64 PRNG for top-k/top-p sampling.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64) -> f32 {
    // 24-bit uniform in [0, 1)
    ((splitmix64(state) >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Wave 80: build filtered post-softmax distribution over top-K LM-head
/// candidates applying `repetition_penalty`, `presence_penalty`,
/// `frequency_penalty`, `temperature`, `top_k`, `min_p`, and `top_p`
/// (nucleus) into `out` (sorted descending by prob).
fn has_active_penalties(params: &SamplingParams) -> bool {
    params.presence_penalty != 0.0
        || params.frequency_penalty != 0.0
        || (params.repetition_penalty > 0.0 && (params.repetition_penalty - 1.0).abs() > 1e-6)
}

fn note_seen_token(seen: &mut std::collections::HashMap<u32, u32>, tok: u32) {
    *seen.entry(tok).or_insert(0) += 1;
}

/// Record a generated token for presence/frequency/repetition penalties,
/// resetting `seen` when `</think>` is emitted so internal reasoning tokens
/// never penalize the visible answer or tool call after `</think>`.
fn note_seen_token_with_think_reset(
    seen: &mut std::collections::HashMap<u32, u32>,
    tok: u32,
    think_close_id: Option<u32>,
) {
    if Some(tok) == think_close_id {
        seen.clear();
    } else {
        note_seen_token(seen, tok);
    }
}

/// Reconstruct `seen` from `committed + prefix`, resetting at the last
/// `</think>` so mid-block speculative rollbacks stay exact even if the
/// rolled-back suffix contained `</think>`.
fn rebuild_seen_tokens_after_think(
    seen: &mut std::collections::HashMap<u32, u32>,
    committed: &[u32],
    prefix: &[u32],
    think_close_id: Option<u32>,
) {
    seen.clear();
    for &tok in committed.iter().chain(prefix.iter()) {
        note_seen_token_with_think_reset(seen, tok, think_close_id);
    }
}

fn build_target_dist_into(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashMap<u32, u32>,
    exclude: Option<u32>,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let temp = params.temperature.max(1e-4);
    let use_presence = params.presence_penalty != 0.0;
    let use_freq = params.frequency_penalty != 0.0;
    let use_rep =
        params.repetition_penalty > 0.0 && (params.repetition_penalty - 1.0).abs() > 1e-6;
    let use_penalty = (use_presence || use_freq || use_rep) && !seen.is_empty();
    for &(id, mut logit) in candidates {
        if Some(id) == exclude {
            continue;
        }
        if use_penalty && let Some(&cnt) = seen.get(&id) && cnt > 0 {
            if use_rep {
                if logit > 0.0 {
                    logit /= params.repetition_penalty;
                } else {
                    logit *= params.repetition_penalty;
                }
            }
            if use_presence {
                logit -= params.presence_penalty;
            }
            if use_freq {
                logit -= params.frequency_penalty * (cnt as f32);
            }
        }
        out.push((id, logit / temp));
    }
    if out.is_empty() {
        return;
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && (params.top_k as usize) < out.len() {
        out.truncate(params.top_k as usize);
    }
    let max_l = out[0].1;
    let mut sum = 0.0f32;
    for p in out.iter_mut() {
        let w = (p.1 - max_l).exp();
        p.1 = w;
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let top_id = out[0].0;
        out.clear();
        out.push((top_id, 1.0));
        return;
    }
    for p in out.iter_mut() {
        p.1 /= sum;
    }
    if params.min_p > 0.0 {
        let thresh = out[0].1 * params.min_p;
        let keep = out.iter().take_while(|p| p.1 >= thresh).count().max(1);
        out.truncate(keep);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in out.iter() {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        out.truncate(keep.max(1));
    }
    let norm: f32 = out.iter().map(|p| p.1).sum();
    if norm > 0.0 && norm.is_finite() {
        for p in out.iter_mut() {
            p.1 /= norm;
        }
    }
}

#[allow(dead_code)]
fn build_target_dist(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashMap<u32, u32>,
    exclude: Option<u32>,
) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(candidates.len());
    build_target_dist_into(candidates, params, seen, exclude, &mut out);
    out
}

fn sample_from_topk_with_buf(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashMap<u32, u32>,
    exclude: Option<u32>,
    rng: &mut u64,
    fallback: u32,
    buf: &mut Vec<(u32, f32)>,
) -> u32 {
    build_target_dist_into(candidates, params, seen, exclude, buf);
    if buf.is_empty() {
        return fallback;
    }
    let u = rand_f32(rng);
    let mut cum = 0.0f32;
    for &(id, p) in buf.iter() {
        cum += p;
        if u < cum {
            return id;
        }
    }
    buf.last().map_or(fallback, |&(id, _)| id)
}

#[allow(dead_code)]
fn sample_from_topk(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashMap<u32, u32>,
    exclude: Option<u32>,
    rng: &mut u64,
    fallback: u32,
) -> u32 {
    let mut buf = Vec::with_capacity(candidates.len());
    sample_from_topk_with_buf(candidates, params, seen, exclude, rng, fallback, &mut buf)
}

/// Exact verbatim trailing repetition cycle detected in `committed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VerbatimRepeatCycle {
    /// Period length in tokens (`1..=128`).
    period: usize,
    /// Number of consecutive exact copies of the `period`-token block at the tail.
    repeats: usize,
    /// Next token that would continue the cycle (`committed[len - period]`).
    next_cycle_tok: u32,
}

fn loop_guard_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FERRITE_LOOP_GUARD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Detect an exact verbatim trailing repetition loop in `committed`.
///
/// Triggers ONLY when an identical token block of period `P ∈ 1..=128`
/// repeats consecutively `R >= 5` times AND covers at least `96` consecutive
/// tokens (`R * P >= 96`). Numbered lists (`1, 2, 3...`), changing JSON rows,
/// and normal prose/code never trigger because consecutive periods differ.
fn detect_verbatim_repeat_cycle(committed: &[u32]) -> Option<VerbatimRepeatCycle> {
    const MIN_TOTAL_TOKS: usize = 96;
    const MIN_REPEATS: usize = 5;
    const MAX_PERIOD: usize = 128;
    let n = committed.len();
    if n < MIN_TOTAL_TOKS {
        return None;
    }
    let max_p = MAX_PERIOD.min(n / MIN_REPEATS);
    for p in 1..=max_p {
        let min_reps = MIN_REPEATS.max(MIN_TOTAL_TOKS.div_ceil(p));
        if n < p * min_reps {
            continue;
        }
        let tail = &committed[n - p..n];
        let mut ok = true;
        for r in 1..min_reps {
            let start = n - (r + 1) * p;
            if committed[start..start + p] != *tail {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut reps = min_reps;
        while n >= (reps + 1) * p {
            let start = n - (reps + 1) * p;
            if committed[start..start + p] == *tail {
                reps += 1;
            } else {
                break;
            }
        }
        return Some(VerbatimRepeatCycle {
            period: p,
            repeats: reps,
            next_cycle_tok: committed[n - p],
        });
    }
    None
}

fn inter_turn_loop_guard_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FERRITE_INTER_TURN_LOOP_GUARD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Up to 4 simultaneously excluded token IDs for inter-turn loop steering
/// (stack-allocated, zero heap allocation on hot decode steps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct InterTurnBans {
    ids: [u32; 4],
    len: usize,
}

impl InterTurnBans {
    fn is_empty(&self) -> bool {
        self.len == 0
    }
    fn push_unique(&mut self, id: u32) {
        if self.len < self.ids.len() && !self.contains(id) {
            self.ids[self.len] = id;
            self.len += 1;
        }
    }
    fn contains(&self, id: u32) -> bool {
        self.ids[..self.len].contains(&id)
    }
    #[cfg(test)]
    fn as_slice(&self) -> &[u32] {
        &self.ids[..self.len]
    }
}

/// Extract up to the last 3 prior assistant turns (`spans: Vec<(span, post)>`)
/// and scan up to the last 6 assistant turns to detect Period-1 (`A, A`), Period-2
/// (`A, B, A, B`), or Period-3 (`A, B, C, A, B, C`) inter-turn alternating loops.
fn extract_prev_assistant_spans(
    prompt_ids: &[u32],
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    im_end_id: Option<u32>,
    tool_call_open_id: Option<u32>,
) -> (Vec<(Vec<u32>, Vec<u32>)>, bool) {
    const MAX_SPAN: usize = 1024;
    const MAX_LOOKBACK_TURNS: usize = 6;
    let Some(open_id) = think_open_id else {
        return (Vec::new(), false);
    };
    if prompt_ids.len() < 8 {
        return (Vec::new(), false);
    }
    // Exclude the generation prompt's trailing `<|im_start|>assistant\n<think>`.
    let search_end = prompt_ids.len().saturating_sub(2);
    let mut opens = [0usize; MAX_LOOKBACK_TURNS];
    let mut found = 0usize;
    for i in (0..search_end).rev() {
        if prompt_ids[i] == open_id {
            opens[found] = i;
            found += 1;
            if found == MAX_LOOKBACK_TURNS {
                break;
            }
        }
    }
    if found == 0 {
        return (Vec::new(), false);
    }
    let slice_span = |open_idx: usize| -> (Vec<u32>, Vec<u32>) {
        let start = open_idx + 1;
        let max_end = (start + MAX_SPAN).min(search_end);
        let mut end = max_end;
        if let Some(e_id) = im_end_id {
            for (j, &t) in prompt_ids[start..max_end].iter().enumerate() {
                if t == e_id {
                    end = start + j;
                    break;
                }
            }
        }
        let span = prompt_ids[start..end].to_vec();
        let post = if let Some(close_id) = think_close_id {
            span.iter()
                .position(|&t| t == close_id)
                .map(|idx| span[idx + 1..].to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        (span, post)
    };
    let mut spans: Vec<(Vec<u32>, Vec<u32>)> =
        opens[..found].iter().map(|&idx| slice_span(idx)).collect();
    fn slice_before_think_close(s: &[u32], think_close_id: Option<u32>) -> &[u32] {
        if let Some(close_id) = think_close_id {
            s.iter()
                .position(|&t| t == close_id)
                .map_or(s, |idx| &s[..idx])
        } else {
            s
        }
    }
    let has_tool_call =
        |p: &[u32]| -> bool { tool_call_open_id.is_some_and(|tid| p.contains(&tid)) };
    let spans_match = |a: &(Vec<u32>, Vec<u32>), b: &(Vec<u32>, Vec<u32>)| -> bool {
        let (sa, pa) = a;
        let (sb, pb) = b;
        let ta = slice_before_think_close(sa, think_close_id);
        let tb = slice_before_think_close(sb, think_close_id);
        let tc_a = has_tool_call(pa);
        let tc_b = has_tool_call(pb);
        let exact_same = sa.len() >= 4 && sa == sb;
        let post_same = pa.len() >= 8 && pb.len() >= 8 && pa == pb;
        // Compare `<think>` prefixes strictly inside `<think>` (never crossing
        // `</think>` into `<tool_call>`), never match turns with different
        // tool/prose payloads when either turn is a tool call, and require 32
        // shared tokens so normal ~12-word state recaps do not falsely trigger.
        let think_prefix_same = !((tc_a || tc_b) && pa != pb)
            && ta.len() >= 32
            && tb.len() >= 32
            && ta[..32] == tb[..32];
        // Trailing boilerplate matching applies only to non-tool prose replies;
        // distinct sequential tool calls routinely share >=20 trailing XML/path
        // tokens (`</parameter>\n</function>\n</tool_call>`).
        let prose_tail_same = !tc_a
            && !tc_b
            && if think_close_id.is_some() {
                pa.len() >= 20
                    && pb.len() >= 20
                    && pa[pa.len() - 20..] == pb[pb.len() - 20..]
            } else {
                sa.len() >= 20
                    && sb.len() >= 20
                    && sa[sa.len() - 20..] == sb[sb.len() - 20..]
            };
        exact_same || post_same || think_prefix_same || prose_tail_same
    };
    let mut prev_already_looped = false;
    // Require the most recent turn (`spans[0]`) to match a prior turn so
    // Period-1 (`0 == 1`), Period-2 (`0 == 2`), and Period-3 (`0 == 3`)
    // active loops trigger immediately, while an already-recovered fresh turn
    // (`A, A, B`) does not carry a stale lockout onto the next turn.
    for j in 1..spans.len() {
        if spans_match(&spans[0], &spans[j]) {
            prev_already_looped = true;
            break;
        }
    }
    spans.truncate(3);
    (spans, prev_already_looped)
}

/// Returns `true` when `committed` has an unclosed `<tool_call>` tag.
/// Never ban tokens inside an open `<tool_call>...</tool_call>` block:
/// banning `<function=name>` or `<parameter=key>` syntax tokens mutates valid
/// tool calls into broken schemas (e.g. `command"` or mismatched tool/argument
/// names), trapping agents in schema-error retry loops.
fn is_inside_tool_call(
    committed: &[u32],
    tool_call_open_id: Option<u32>,
    tool_call_close_id: Option<u32>,
) -> bool {
    let Some(open_id) = tool_call_open_id else {
        return false;
    };
    let mut inside = false;
    for &tok in committed {
        if tok == open_id {
            inside = true;
        } else if Some(tok) == tool_call_close_id {
            inside = false;
        }
    }
    inside
}

/// Detect when the current generation is verbatim-copying a recent assistant
/// turn's `<think>` reasoning or (after Period-1/2/3 repeated turns) any of
/// the last 3 turns' `<think>` or post-`</think>` reply.
/// At token 0 after `</think>` under an active loop, simultaneously bans ALL
/// unique opening tokens (`post_i[0]`, e.g. both `<tool_call>` and parroted
/// prose openers) so Period-2/3 loops cannot repeat immediately after `</think>`.
/// Once `<tool_call>` opens, suppresses all token bans until `</tool_call>` so
/// tool names, parameter keys, and arguments are never corrupted mid-call.
fn detect_inter_turn_copy_bans(
    committed: &[u32],
    recent_turns: &[(Vec<u32>, Vec<u32>)],
    prev_already_looped: bool,
    in_think: bool,
    think_close_id: Option<u32>,
    tool_call_open_id: Option<u32>,
    tool_call_close_id: Option<u32>,
) -> InterTurnBans {
    let mut bans = InterTurnBans::default();
    if recent_turns.is_empty() || committed.is_empty() {
        return bans;
    }
    if is_inside_tool_call(committed, tool_call_open_id, tool_call_close_id) {
        return bans;
    }
    let n = committed.len();
    let active_turns = if prev_already_looped {
        recent_turns.len().min(3)
    } else {
        1
    };

    // At token 0 immediately after `</think>` in an active loop, simultaneously ban
    // the opening post-`</think>` token of EVERY turn in the recent cycle (e.g. both
    // `<tool_call>` from turn A/B and repeated prose opener from turn C).
    // If any looping turn opened with `<tool_call>`, keep `<tool_call>` banned across
    // the entire post-`</think>` reply so emitting whitespace or a short prose prefix
    // at token 0 cannot bypass the active-loop guard on token 1+.
    if prev_already_looped
        && !in_think
        && let Some(close_id) = think_close_id
        && let Some(close_pos) = committed.iter().position(|&t| t == close_id)
    {
        let cur_post = &committed[close_pos + 1..];
        let looped_tool_call = tool_call_open_id.filter(|tc_open| {
            recent_turns[..active_turns]
                .iter()
                .any(|(_, post)| post.iter().take(4).any(|t| t == tc_open))
        });
        if cur_post.is_empty() {
            for (_, post) in &recent_turns[..active_turns] {
                if let Some(&first_post) = post.first() {
                    bans.push_unique(first_post);
                }
            }
            if let Some(tc_open) = looped_tool_call {
                bans.push_unique(tc_open);
            }
            if !bans.is_empty() {
                return bans;
            }
        } else if let Some(tc_open) = looped_tool_call {
            bans.push_unique(tc_open);
        }
    }

    let is_tool_tag = |tok: u32| {
        Some(tok) == tool_call_open_id || Some(tok) == tool_call_close_id
    };

    for (span, post) in &recent_turns[..active_turns] {
        if span.is_empty() {
            continue;
        }
        let think_end = think_close_id
            .and_then(|cid| span.iter().position(|&t| t == cid))
            .unwrap_or(span.len());
        let think_min = if prev_already_looped {
            3usize.min(think_end.max(1))
        } else {
            48
        };
        if in_think && n >= think_min && n < span.len() && committed == &span[..n] {
            bans.push_unique(span[n]);
        }
        if prev_already_looped {
            if !in_think
                && let Some(close_id) = think_close_id
                && let Some(close_pos) = committed.iter().position(|&t| t == close_id)
            {
                let cur_post = &committed[close_pos + 1..];
                if !cur_post.is_empty()
                    && cur_post.len() < post.len()
                    && cur_post.len() <= 8
                    && cur_post == &post[..cur_post.len()]
                    && !is_tool_tag(post[cur_post.len()])
                {
                    bans.push_unique(post[cur_post.len()]);
                }
            }
            if n >= 12 && span.len() > 12 {
                let tail = &committed[n - 12..];
                for j in 0..span.len() - 12 {
                    if &span[j..j + 12] == tail {
                        let next_tok = span[j + 12];
                        if !is_tool_tag(next_tok) {
                            bans.push_unique(next_tok);
                        }
                        break;
                    }
                }
            }
        }
        let full_min = if prev_already_looped { 28 } else { 48 };
        if n >= full_min && n < span.len() && committed == &span[..n] && !is_tool_tag(span[n]) {
            bans.push_unique(span[n]);
        }
    }
    bans
}

fn should_suppress_inter_turn_lookup(
    committed: &[u32],
    recent_turns: &[(Vec<u32>, Vec<u32>)],
    prev_already_looped: bool,
) -> bool {
    if !inter_turn_loop_guard_enabled() || recent_turns.is_empty() {
        return false;
    }
    if prev_already_looped {
        return true;
    }
    let prev_asst = &recent_turns[0].0;
    let n = committed.len();
    n >= 6 && n <= prev_asst.len() && committed == &prev_asst[..n]
}

enum ReplyMsg {
    One(u32),
    Batch(Vec<u32>),
    PrefillMeta(u32),
    Finish { status: u8, detail: String },
}

struct SeqReplyTx {
    tx: mpsc::Sender<ReplyMsg>,
    cancel_flag: Arc<AtomicBool>,
    cancel_token: ferrite_api::CancelToken,
}

impl SeqReplyTx {
    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire) || self.cancel_token.is_cancelled()
    }

    fn send(&self, tok: u32) -> Result<(), ()> {
        if self.is_cancelled() {
            return Err(());
        }
        self.tx.send(ReplyMsg::One(tok)).map_err(|_| ())
    }

    fn send_batch(&self, tokens: &[u32]) -> Result<(), ()> {
        if self.is_cancelled() {
            return Err(());
        }
        match tokens.len() {
            0 => Ok(()),
            1 => self.send(tokens[0]),
            _ => self.tx.send(ReplyMsg::Batch(tokens.to_vec())).map_err(|_| ()),
        }
    }

    fn send_prefill_meta(&self, cached_tokens: u32) -> Result<(), ()> {
        if self.is_cancelled() {
            return Err(());
        }
        self.tx.send(ReplyMsg::PrefillMeta(cached_tokens)).map_err(|_| ())
    }

    fn finish(&self, status: u8, detail: impl Into<String>) {
        let _ = self.tx.send(ReplyMsg::Finish {
            status,
            detail: detail.into(),
        });
    }
}

struct DraftPlan {
    k_draft: usize,
    block_len: usize,
    used_suffix: bool,
    used_series: bool,
    used_plain: bool,
    lookup_match: usize,
    policy_gpu_t: Option<usize>,
    step_t0: Option<std::time::Instant>,
}

/// Estimate the number of newly allocated physical QSA KV pages needed to admit
/// a request of `prompt_len` tokens given `shared_pages` already resident in
/// VRAM via zero-copy prefix adoption, plus decode headroom
/// (`max_tokens.min(2048) / 4 + 64` pages, clamped when `!any_slot_active` so
/// large valid prompts still fit on an idle pool).
fn estimate_needed_new_pages(
    prompt_len: usize,
    shared_pages: usize,
    max_tokens: usize,
    available_pages: usize,
    any_slot_active: bool,
) -> usize {
    let prompt_pages = prompt_len.div_ceil(4).saturating_sub(shared_pages);
    let raw_headroom = max_tokens.min(2048) / 4 + 64;
    let headroom = if any_slot_active {
        raw_headroom
    } else {
        raw_headroom.min(available_pages.saturating_sub(prompt_pages))
    };
    prompt_pages + headroom
}

/// Backpressure admission decision (pure, unit-tested): always verify
/// `available_pages >= needed_new_pages` even when `!any_slot_active`.
fn can_admit_request(
    available_pages: usize,
    needed_new_pages: usize,
    _any_slot_active: bool,
) -> bool {
    available_pages >= needed_new_pages
}

/// Inter-turn induction-head loop breaker wrapper around [`verify_sequence_block`].
/// When `repeat_cycle` is `None` and `inter_turn_ban` is `Some(banned_tok)`,
/// rejects speculative drafts and selects the best non-copied token (or exits
/// `<think>` cleanly after 4 repeated steering attempts inside `<think>`).
#[allow(clippy::too_many_arguments)]
fn verify_sequence_block_with_inter_turn<'a>(
    block: &[u32],
    out: &[(u32, f32)],
    row_base: usize,
    use_sampling: bool,
    params: &SamplingParams,
    track_seen: bool,
    seen_tokens: &mut std::collections::HashMap<u32, u32>,
    rng_state: &mut u64,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    tool_call_open_id: Option<u32>,
    tool_call_close_id: Option<u32>,
    in_think: bool,
    think_tokens: u32,
    budget: usize,
    repeat_cycle: Option<VerbatimRepeatCycle>,
    committed: &[u32],
    recent_turns: &[(Vec<u32>, Vec<u32>)],
    prev_already_looped: bool,
    inter_turn_bans: InterTurnBans,
    loop_breaks: &mut u32,
    inter_turn_breaks: &mut u32,
    mut fill_topk: impl FnMut(usize, &mut Vec<(u32, f32)>),
    token_text: impl Fn(u32) -> Option<&'a str>,
    cands_buf: &mut Vec<(u32, f32)>,
    dist_buf: &mut Vec<(u32, f32)>,
    step_emitted: &mut Vec<u32>,
) -> (usize, usize, bool) {
    let (k_acc, n_commit, force_stop) = verify_sequence_block(
        block,
        out,
        row_base,
        use_sampling,
        params,
        track_seen,
        seen_tokens,
        rng_state,
        think_open_id,
        think_close_id,
        in_think,
        think_tokens,
        budget,
        repeat_cycle,
        loop_breaks,
        &mut fill_topk,
        token_text,
        cands_buf,
        dist_buf,
        step_emitted,
    );
    // Unified inter-turn guard across `i = 0..step_emitted.len()`: only fires (and
    // only consumes `inter_turn_breaks` / rolls back speculative tokens) when a
    // token actually emitted by the model is in the ban set. That preserves full
    // speculative speed on benign prose and prevents an active `<tool_call>` ban
    // from exhausting its break budget on normal prose tokens or surrendering
    // after 8 forced retries.
    let active_tc_loop = prev_already_looped
        && tool_call_open_id.is_some_and(|tc_open| {
            recent_turns[..recent_turns.len().min(3)]
                .iter()
                .any(|(_, post)| post.iter().take(4).any(|&t| t == tc_open))
        });
    if !force_stop
        && repeat_cycle.is_none()
        && !recent_turns.is_empty()
        && (*inter_turn_breaks < 8 || active_tc_loop)
        && !step_emitted.is_empty()
        && (!inter_turn_bans.is_empty()
            || prev_already_looped
            || committed
                .first()
                .is_some_and(|t| recent_turns[0].0.first() == Some(t)))
    {
        let mut sim_committed = Vec::with_capacity(committed.len() + step_emitted.len());
        sim_committed.extend_from_slice(committed);
        let mut sim_in_think = in_think;
        for i in 0..step_emitted.len() {
            let cur_bans = if i == 0 {
                inter_turn_bans
            } else {
                let prev_tok = step_emitted[i - 1];
                sim_committed.push(prev_tok);
                if Some(prev_tok) == think_open_id {
                    sim_in_think = true;
                } else if Some(prev_tok) == think_close_id {
                    sim_in_think = false;
                }
                detect_inter_turn_copy_bans(
                    &sim_committed,
                    recent_turns,
                    prev_already_looped,
                    sim_in_think,
                    think_close_id,
                    tool_call_open_id,
                    tool_call_close_id,
                )
            };
            let allow_break = *inter_turn_breaks < 8
                || (active_tc_loop && !sim_in_think && Some(step_emitted[i]) == tool_call_open_id);
            if allow_break && !cur_bans.is_empty() && cur_bans.contains(step_emitted[i]) {
                if track_seen {
                    rebuild_seen_tokens_after_think(
                        seen_tokens,
                        committed,
                        &step_emitted[..i],
                        think_close_id,
                    );
                }
                *inter_turn_breaks = inter_turn_breaks.saturating_add(1);
                *loop_breaks = loop_breaks.saturating_add(1);
                let alt = if sim_in_think
                    && *inter_turn_breaks >= 4
                    && let Some(close_id) = think_close_id
                {
                    close_id
                } else {
                    fill_topk(row_base + i, cands_buf);
                    cands_buf.retain(|&(id, _)| !cur_bans.contains(id));
                    if use_sampling {
                        sample_from_topk_with_buf(
                            cands_buf,
                            params,
                            seen_tokens,
                            None,
                            rng_state,
                            out[row_base + i].0,
                            dist_buf,
                        )
                    } else {
                        cands_buf
                            .iter()
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .map_or(out[row_base + i].0, |&(id, _)| id)
                    }
                };
                step_emitted[i] = alt;
                step_emitted.truncate(i + 1);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, alt, think_close_id);
                }
                return (i, i + 1, false);
            }
        }
    }
    (k_acc, n_commit, force_stop)
}

/// Shared per-sequence speculative block verifier for BOTH `C=1` (`row_base = 0`)
/// and `C=2..=4` (`row_base = bi * block_len`). Implements exact greedy and
/// exact Leviathan-Chen rejection sampling plus Wave 95 smooth `</think>`
/// exit-bias ramp, hard cap, and verbatim-cycle repetition guard.
/// Returns `(k_accepted, n_commit, force_stop)`.
#[allow(clippy::too_many_arguments)]
fn verify_sequence_block<'a>(
    block: &[u32],
    out: &[(u32, f32)],
    row_base: usize,
    use_sampling: bool,
    params: &SamplingParams,
    track_seen: bool,
    seen_tokens: &mut std::collections::HashMap<u32, u32>,
    rng_state: &mut u64,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    in_think: bool,
    think_tokens: u32,
    budget: usize,
    repeat_cycle: Option<VerbatimRepeatCycle>,
    loop_breaks: &mut u32,
    mut fill_topk: impl FnMut(usize, &mut Vec<(u32, f32)>),
    token_text: impl Fn(u32) -> Option<&'a str>,
    cands_buf: &mut Vec<(u32, f32)>,
    dist_buf: &mut Vec<(u32, f32)>,
    step_emitted: &mut Vec<u32>,
) -> (usize, usize, bool) {
    let drafts = &block[1..];
    step_emitted.clear();
    let mut k = 0usize;
    let think_budget = params.thinking_token_budget;
    let mut sim_in_think = in_think;
    let mut sim_think_tokens = think_tokens;

    // Exact verbatim-cycle repetition breaker (before accepting speculative drafts):
    // 1. Inside `<think>`: immediately force `</think>` so reasoning exits cleanly
    //    instead of spinning for thousands of tokens.
    // 2. Outside `<think>`: soft-break by banning `cyc.next_cycle_tok` for up to 2
    //    interventions; if the cycle persists (`loop_breaks >= 2` or `repeats >= 8`),
    //    hard-stop the stream cleanly (`force_stop = true`) with zero extra junk.
    if let Some(cyc) = repeat_cycle {
        if sim_in_think && let Some(close_id) = think_close_id {
            *loop_breaks = loop_breaks.saturating_add(1);
            step_emitted.push(close_id);
            if track_seen {
                note_seen_token_with_think_reset(seen_tokens, close_id, think_close_id);
            }
            let n_commit = 1usize.min(budget);
            step_emitted.truncate(n_commit);
            return (0, n_commit, false);
        }
        if *loop_breaks >= 2 || cyc.repeats >= 8 {
            *loop_breaks = loop_breaks.saturating_add(1);
            let n_commit = 1usize.min(budget);
            return (0, n_commit, true);
        }
        *loop_breaks = loop_breaks.saturating_add(1);
        fill_topk(row_base, cands_buf);
        let alt = if use_sampling {
            sample_from_topk_with_buf(
                cands_buf,
                params,
                seen_tokens,
                Some(cyc.next_cycle_tok),
                rng_state,
                out[row_base].0,
                dist_buf,
            )
        } else {
            cands_buf
                .iter()
                .filter(|&&(id, _)| id != cyc.next_cycle_tok)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(out[row_base].0, |&(id, _)| id)
        };
        if alt == cyc.next_cycle_tok {
            let n_commit = 1usize.min(budget);
            return (0, n_commit, true);
        }
        step_emitted.push(alt);
        if track_seen {
            note_seen_token_with_think_reset(seen_tokens, alt, think_close_id);
        }
        let n_commit = 1usize.min(budget);
        step_emitted.truncate(n_commit);
        return (0, n_commit, false);
    }

    if use_sampling {
        let mut broke = false;
        while k < drafts.len() {
            if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= think_budget
                && let Some(close_id) = think_close_id
            {
                sim_in_think = false;
                step_emitted.push(close_id);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, close_id, think_close_id);
                }
                if drafts[k] == close_id {
                    k += 1;
                    continue;
                } else {
                    broke = true;
                    break;
                }
            }
            fill_topk(row_base + k, cands_buf);
            if sim_in_think
                && think_budget > 0
                && let Some(close_id) = think_close_id
            {
                let at_boundary = is_think_boundary_token(token_text(block[k]));
                apply_think_exit_bias(
                    cands_buf,
                    close_id,
                    sim_think_tokens,
                    think_budget,
                    at_boundary,
                );
            }
            build_target_dist_into(cands_buf, params, seen_tokens, None, dist_buf);
            let p_draft = dist_buf
                .iter()
                .find(|&&(id, _)| id == drafts[k])
                .map_or(0.0, |&(_, p)| p);
            if rand_f32(rng_state) < p_draft {
                let tok_k = drafts[k];
                step_emitted.push(tok_k);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, tok_k, think_close_id);
                }
                advance_think_state(
                    tok_k,
                    think_open_id,
                    think_close_id,
                    &mut sim_in_think,
                    &mut sim_think_tokens,
                );
                k += 1;
            } else {
                let repl = sample_from_topk_with_buf(
                    cands_buf,
                    params,
                    seen_tokens,
                    Some(drafts[k]),
                    rng_state,
                    out[row_base + k].0,
                    dist_buf,
                );
                step_emitted.push(repl);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, repl, think_close_id);
                }
                advance_think_state(
                    repl,
                    think_open_id,
                    think_close_id,
                    &mut sim_in_think,
                    &mut sim_think_tokens,
                );
                broke = true;
                break;
            }
        }
        if !broke && k == drafts.len() {
            if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= think_budget
                && let Some(close_id) = think_close_id
            {
                step_emitted.push(close_id);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, close_id, think_close_id);
                }
            } else {
                fill_topk(row_base + k, cands_buf);
                if sim_in_think
                    && think_budget > 0
                    && let Some(close_id) = think_close_id
                {
                    let at_boundary = is_think_boundary_token(token_text(block[k]));
                    apply_think_exit_bias(
                        cands_buf,
                        close_id,
                        sim_think_tokens,
                        think_budget,
                        at_boundary,
                    );
                }
                let bonus = sample_from_topk_with_buf(
                    cands_buf,
                    params,
                    seen_tokens,
                    None,
                    rng_state,
                    out[row_base + k].0,
                    dist_buf,
                );
                step_emitted.push(bonus);
                if track_seen {
                    note_seen_token_with_think_reset(seen_tokens, bonus, think_close_id);
                }
            }
        }
    } else {
        let mut broke = false;
        let soft_start = think_budget.saturating_mul(3) / 4;
        while k < drafts.len() {
            if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= think_budget
                && let Some(close_id) = think_close_id
            {
                sim_in_think = false;
                step_emitted.push(close_id);
                if drafts[k] == close_id {
                    k += 1;
                    continue;
                } else {
                    broke = true;
                    break;
                }
            }
            let t_out = if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= soft_start
                && let Some(close_id) = think_close_id
            {
                fill_topk(row_base + k, cands_buf);
                let at_boundary = is_think_boundary_token(token_text(block[k]));
                apply_think_exit_bias(
                    cands_buf,
                    close_id,
                    sim_think_tokens,
                    think_budget,
                    at_boundary,
                );
                cands_buf
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(out[row_base + k].0, |&(id, _)| id)
            } else {
                out[row_base + k].0
            };
            step_emitted.push(t_out);
            advance_think_state(
                t_out,
                think_open_id,
                think_close_id,
                &mut sim_in_think,
                &mut sim_think_tokens,
            );
            if drafts[k] == t_out {
                k += 1;
            } else {
                broke = true;
                break;
            }
        }
        if !broke && k == drafts.len() {
            if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= think_budget
                && let Some(close_id) = think_close_id
            {
                step_emitted.push(close_id);
            } else if sim_in_think
                && think_budget > 0
                && sim_think_tokens >= soft_start
                && let Some(close_id) = think_close_id
            {
                fill_topk(row_base + k, cands_buf);
                let at_boundary = is_think_boundary_token(token_text(block[k]));
                apply_think_exit_bias(
                    cands_buf,
                    close_id,
                    sim_think_tokens,
                    think_budget,
                    at_boundary,
                );
                let bonus = cands_buf
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(out[row_base + k].0, |&(id, _)| id);
                step_emitted.push(bonus);
            } else {
                step_emitted.push(out[row_base + k].0);
            }
        }
    }

    let n_commit = (k + 1).min(budget);
    step_emitted.truncate(n_commit);
    (k, n_commit, false)
}

/// Queued incoming IPC request waiting for a free hardware slot or KV headroom.
struct PendingRequest {
    prompt_ids: Vec<u32>,
    params: SamplingParams,
    reply_tx: SeqReplyTx,
    skips: u32,
}

/// Lifecycle phase of an admitted request occupying a hardware slot (`0..max_seqs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeqPhase {
    Prefill,
    Decode,
}

/// Per-slot state for a live request in the `C=1..=4` continuous-batching scheduler.
struct ActiveSeq {
    slot: usize,
    phase: SeqPhase,
    prompt_ids: Vec<u32>,
    params: SamplingParams,
    reply_tx: SeqReplyTx,

    serve_max: usize,
    use_sampling: bool,
    track_seen: bool,
    rng_state: u64,
    seen_tokens: std::collections::HashMap<u32, u32>,
    in_think: bool,
    think_tokens: u32,
    loop_breaks: u32,
    inter_turn_breaks: u32,
    loop_stopped: bool,
    recent_asst_turns: Vec<(Vec<u32>, Vec<u32>)>,
    prev_already_looped: bool,

    t0: std::time::Instant,
    ttft: std::time::Duration,
    decode_start: Option<std::time::Instant>,
    hit_len: usize,
    hit_kind: &'static str,
    ram_load_ms: f64,
    /// Synchronous VRAM->RAM prefix offload wall time measured during admission
    /// (included in `ttft`; logged once `>= 1.0` ms).
    offload_ms: f64,
    max_c_seen: usize,

    pos: usize,
    generated: usize,
    last_tok: u32,
    committed: Vec<u32>,
    steps: u64,
    accepted: u64,
    drafted: u64,
    suffix_hits: u64,
    series_hits: u64,
    eos: bool,
    cancelled: bool,

    ple_state: PleState,
    mask_uploaded: bool,
    policy: Option<ferrite_runtime::DraftPolicy>,
    adapt: Option<AdaptiveDraft>,
    ple_evict_cooldown: u32,

    // Prefill progression & double-buffered PLE overlap state.
    prefill_cursor: usize,
    sjf_skips: u32,
    last_ckpt_at: usize,
    split_checkpoint_at: Option<usize>,
    next_split_checkpoint_at: Option<usize>,
    prefill_ple_cold: bool,
    cur_ple: Vec<u16>,
    cur_ple_len: usize,
    cur_ple_post_ids: [i64; 2],
    cur_ple_prestaged_dev: bool,
    next_ple: Vec<u16>,

    // C=1 async draft overlap state (always drained before C>=2 or interleaved prefill).
    inflight_draft: Option<(usize, u32)>,
    next_draft: Option<DraftPlan>,
    c1_block: Vec<u32>,
}

/// Tracks an asynchronously launched `C = 2..=4` batched DFlash2 draft across
/// adjacent `step_decode_batch` ticks so GPU drafting overlaps with HTTP SSE
/// token streaming and next-tick anchor PLE gathering.
struct PendingBatchDraftPlan {
    active_slots: Vec<usize>,
    anchors: Vec<u32>,
    pos_starts: Vec<usize>,
    block_len: usize,
    used_lookup: [bool; MAX_SERVE_SEQS],
}

/// Opt-in per-phase wall-clock breakdown (`FERRITE_STEP_TIMING=1`).
#[derive(Default)]
struct StepTimingStats {
    enabled: bool,
    // Prefill accumulators (since last print)
    pf_chunks: u64,
    pf_toks: u64,
    pf_kv_ms: f64,
    pf_launch_ms: f64,
    pf_ple_overlap_ms: f64,
    pf_sync_ms: f64,
    pf_df_ingest_ms: f64,
    pf_ckpt_ms: f64,
    pf_final_ms: f64,
    // Batch decode accumulators
    b_steps: u64,
    b_sum_t: u64,
    b_draft_launch_ms: f64,
    b_kv_ms: f64,
    b_aple_ms: f64,
    b_prestage_ms: f64,
    b_tple_ms: f64,
    b_draft_wait_ms: f64,
    b_trunk_ms: f64,
    b_verify_ms: f64,
    b_restore_ms: f64,
    b_ingest_ms: f64,
    b_send_ms: f64,
    b_aql_hits: u64,
    b_hip_hits: u64,
    // C=1 decode accumulators
    c1_steps: u64,
    c1_sum_t: u64,
    c1_aple_ms: f64,
    c1_prestage_ms: f64,
    c1_draft_wait_ms: f64,
    c1_tple_ms: f64,
    c1_trunk_ms: f64,
    c1_restore_ms: f64,
    c1_ingest_ms: f64,
    c1_aql_hits: u64,
}

impl StepTimingStats {
    fn from_env() -> Self {
        Self {
            enabled: std::env::var("FERRITE_STEP_TIMING").as_deref() == Ok("1"),
            ..Self::default()
        }
    }

    fn flush_prefill(&mut self, slot: usize, aql_tot: u64, hip_tot: u64) {
        if !self.enabled || self.pf_chunks == 0 {
            return;
        }
        eprintln!(
            "ferrited timing [prefill slot={slot}]: chunks={} toks={} kv={:.1}ms launch={:.1}ms ple_ov={:.1}ms sync={:.1}ms df_ing={:.1}ms ckpt={:.1}ms final={:.1}ms (aql_tot={} hip_tot={})",
            self.pf_chunks, self.pf_toks, self.pf_kv_ms, self.pf_launch_ms, self.pf_ple_overlap_ms,
            self.pf_sync_ms, self.pf_df_ingest_ms, self.pf_ckpt_ms, self.pf_final_ms, aql_tot, hip_tot
        );
        self.pf_chunks = 0;
        self.pf_toks = 0;
        self.pf_kv_ms = 0.0;
        self.pf_launch_ms = 0.0;
        self.pf_ple_overlap_ms = 0.0;
        self.pf_sync_ms = 0.0;
        self.pf_df_ingest_ms = 0.0;
        self.pf_ckpt_ms = 0.0;
        self.pf_final_ms = 0.0;
    }

    fn flush_batch(&mut self) {
        if !self.enabled || self.b_steps == 0 {
            return;
        }
        let n = self.b_steps as f64;
        eprintln!(
            "ferrited timing [batch C>=2]: steps={} avg_T={:.1} | per-step ms: draft_l={:.2} kv={:.2} aple={:.2} pre={:.2} draft_w={:.2} tple={:.2} trunk={:.2} ver={:.2} rest={:.2} ing={:.2} send={:.2} | aql_hits={}/{} hip_hits={}/{}",
            self.b_steps, self.b_sum_t as f64 / n,
            self.b_draft_launch_ms / n, self.b_kv_ms / n,
            self.b_aple_ms / n, self.b_prestage_ms / n, self.b_draft_wait_ms / n, self.b_tple_ms / n,
            self.b_trunk_ms / n, self.b_verify_ms / n, self.b_restore_ms / n, self.b_ingest_ms / n,
            self.b_send_ms / n, self.b_aql_hits, self.b_steps, self.b_hip_hits, self.b_steps
        );
        self.b_steps = 0;
        self.b_sum_t = 0;
        self.b_draft_launch_ms = 0.0;
        self.b_kv_ms = 0.0;
        self.b_aple_ms = 0.0;
        self.b_prestage_ms = 0.0;
        self.b_tple_ms = 0.0;
        self.b_draft_wait_ms = 0.0;
        self.b_trunk_ms = 0.0;
        self.b_verify_ms = 0.0;
        self.b_restore_ms = 0.0;
        self.b_ingest_ms = 0.0;
        self.b_send_ms = 0.0;
        self.b_aql_hits = 0;
        self.b_hip_hits = 0;
    }

    fn flush_c1(&mut self, slot: usize) {
        if !self.enabled || self.c1_steps == 0 {
            return;
        }
        let n = self.c1_steps as f64;
        eprintln!(
            "ferrited timing [c1 slot={slot}]: steps={} avg_T={:.1} | per-step ms: aple={:.2} pre={:.2} draft_w={:.2} tple={:.2} trunk={:.2} rest={:.2} ing={:.2} | aql_hits={}/{}",
            self.c1_steps, self.c1_sum_t as f64 / n,
            self.c1_aple_ms / n, self.c1_prestage_ms / n, self.c1_draft_wait_ms / n,
            self.c1_tple_ms / n, self.c1_trunk_ms / n,
            self.c1_restore_ms / n, self.c1_ingest_ms / n, self.c1_aql_hits, self.c1_steps
        );
        self.c1_steps = 0;
        self.c1_sum_t = 0;
        self.c1_aple_ms = 0.0;
        self.c1_prestage_ms = 0.0;
        self.c1_draft_wait_ms = 0.0;
        self.c1_tple_ms = 0.0;
        self.c1_trunk_ms = 0.0;
        self.c1_restore_ms = 0.0;
        self.c1_ingest_ms = 0.0;
        self.c1_aql_hits = 0;
    }
}

/// Mid-prefill recurrent checkpoint staged into `backend.host_ckpt_staging`,
/// waiting to be copied into `Vec<u8>` on CPU while the GPU executes the next
/// async prefill chunk.
struct PendingMidCkpt {
    sizes: (usize, usize, usize, usize),
    prefix_tokens: Vec<u32>,
    ple_ids: [i64; 2],
    df_kv: Option<ferrite_runtime::dflash2_runner::DflashKvWindow>,
    vram_pages: Vec<(ferrite_kv::PageId, u64)>,
    is_boundary: bool,
}

/// Reusable zero-alloc staging buffers owned by `run_live_serve`.
struct ServeScratch {
    cands_buf: Vec<(u32, f32)>,
    dist_buf: Vec<(u32, f32)>,
    to_send: Vec<u32>,
    suffix_buf: [u32; ferrite_runtime::dflash2_runner::DF_BLOCK],
    series_buf: [u32; ferrite_runtime::dflash2_runner::DF_BLOCK],
    prefill_ids: Vec<i64>,
    ple_ids_buf: Vec<i64>,
    prefill_row_bufs: Vec<Vec<u16>>,
    batch_ids: Vec<i64>,
    batch_positions: Vec<u32>,
    vrows: Vec<Vec<u16>>,
    blocks: Vec<Vec<u32>>,
    step_emitted: Vec<Vec<u32>>,
    pending_batch_draft: Option<PendingBatchDraftPlan>,
    pending_mid_ckpt: Option<PendingMidCkpt>,
    timing: StepTimingStats,
}

impl ServeScratch {
    fn new(max_seqs: usize, prefill_chunk: usize, hidden_size: usize, plane_ok: bool) -> Self {
        use ferrite_runtime::dflash2_runner::DF_BLOCK;
        let max_verify_rows = max_seqs * DF_BLOCK;
        Self {
            cands_buf: Vec::with_capacity(64),
            dist_buf: Vec::with_capacity(64),
            to_send: Vec::with_capacity(DF_BLOCK),
            suffix_buf: [0u32; DF_BLOCK],
            series_buf: [0u32; DF_BLOCK],
            prefill_ids: Vec::with_capacity(prefill_chunk),
            ple_ids_buf: Vec::with_capacity(prefill_chunk),
            prefill_row_bufs: if plane_ok {
                Vec::new()
            } else {
                (0..prefill_chunk).map(|_| vec![0u16; hidden_size]).collect()
            },
            batch_ids: Vec::with_capacity(max_verify_rows),
            batch_positions: Vec::with_capacity(max_verify_rows),
            vrows: if plane_ok {
                Vec::new()
            } else {
                (0..max_verify_rows).map(|_| vec![0u16; hidden_size]).collect()
            },
            blocks: (0..max_seqs).map(|_| Vec::with_capacity(DF_BLOCK)).collect(),
            step_emitted: (0..max_seqs).map(|_| Vec::with_capacity(DF_BLOCK)).collect(),
            pending_batch_draft: None,
            pending_mid_ckpt: None,
            timing: StepTimingStats::from_env(),
        }
    }
}

/// Materialize any staged mid-prefill checkpoint out of `backend.host_ckpt_staging`
/// into `st.prefix`. Safe to call on CPU while an async GPU prefill chunk runs,
/// and MUST be called before any subsequent `stage_recurrent_checkpoint_slot_to_pinned`
/// or `save_recurrent_checkpoint_slot`.
fn flush_pending_mid_ckpt(
    st: &mut ServeState,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    let Some(pending) = scratch.pending_mid_ckpt.take() else {
        return Ok(());
    };
    let ckpt = st
        .backend
        .materialize_staged_recurrent_checkpoint(pending.sizes)
        .map_err(|e| SchedulerError::Global(format!("materialize mid-prefill checkpoint: {e}")))?;
    st.prefix.prune_dead_entries(&st.kv_pool);
    st.prefix.store(PrefixCheckpoint {
        prefix_tokens: pending.prefix_tokens,
        ckpt,
        ple_ids: pending.ple_ids,
        first_token: None,
        df_kv: pending.df_kv,
        qsa_kv: None,
        vram_pages: pending.vram_pages,
        hits: 0,
        is_boundary: pending.is_boundary,
    });
    Ok(())
}

/// Drain any in-flight `C = 2..=4` async batched draft before switching to
/// prefill, `C = 1`, slot retirement, or a different active-slot set.
fn drain_pending_batch_draft(
    st: &mut ServeState,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::Dflash2Runner;
    let had_plan = scratch.pending_batch_draft.take().is_some();
    if had_plan || Dflash2Runner::has_pending_batch_draft(&st.runners) {
        let _ = Dflash2Runner::finish_draft_7_tokens_batch(&mut st.runners)
            .map_err(|e| SchedulerError::Global(format!("drain batch draft: {e}")))?;
    }
    Ok(())
}

/// Scheduler step error distinguishing single-slot faults from GPU-wide faults.
enum SchedulerError {
    Slot { slot: usize, msg: String },
    Global(String),
}

/// Wave 95 adaptive prefill PLE eviction guard: gathers `ch`'s PLE n-gram rows
/// into `dst`, switching immediately to `MADV_WILLNEED` + 16-thread parallel
/// gather whenever page-cache eviction is detected.
fn gather_chunk_ple(
    ple_gatherer: &PleNgramGatherer<'_>,
    ple_st: &mut PleState,
    ch: &[u32],
    ids_buf: &mut Vec<i64>,
    dst: &mut Vec<u16>,
    parallel_warm: bool,
    cold: &mut bool,
) {
    let ple_emb = ferrite_runtime::ple_exact::PLE_EMBED_DIM;
    ids_buf.clear();
    ids_buf.extend(ch.iter().map(|&t| t as i64));
    dst.resize(ch.len() * ple_emb, 0u16);
    if !*cold && ch.len() >= 128 {
        const PROBE_N: usize = 16;
        let t_probe = std::time::Instant::now();
        ple_gatherer.gather_tokens_bf16_serial(
            ple_st,
            &ids_buf[..PROBE_N],
            &mut dst[..PROBE_N * ple_emb],
        );
        let rem_ids = &ids_buf[PROBE_N..];
        let rem_dst = &mut dst[PROBE_N * ple_emb..];
        if t_probe.elapsed().as_micros() > 1_500 {
            *cold = true;
            ple_gatherer.prefetch_tokens(ple_st, rem_ids);
            ple_gatherer.gather_tokens_bf16_bounded(ple_st, rem_ids, rem_dst, 16);
        } else if parallel_warm && rem_ids.len() >= 256 {
            let t_rem = std::time::Instant::now();
            ple_gatherer.gather_tokens_bf16_bounded(ple_st, rem_ids, rem_dst, 16);
            if t_rem.elapsed().as_millis() > 40 {
                *cold = true;
            }
        } else {
            let t_rem = std::time::Instant::now();
            ple_gatherer.gather_tokens_bf16_serial(ple_st, rem_ids, rem_dst);
            if t_rem.elapsed().as_millis() > 40 {
                *cold = true;
            }
        }
        return;
    }
    if *cold {
        ple_gatherer.prefetch_tokens(ple_st, ids_buf);
    }
    let t_g = std::time::Instant::now();
    if (*cold && ch.len() >= 8) || (parallel_warm && ch.len() >= 256) {
        ple_gatherer.gather_tokens_bf16_bounded(ple_st, ids_buf, dst, 16);
    } else {
        ple_gatherer.gather_tokens_bf16_serial(ple_st, ids_buf, dst);
    }
    if !*cold && ch.len() >= 32 && t_g.elapsed().as_millis() > 40 {
        *cold = true;
    }
}

/// Host-RAM lazy offload guard: when admitting `needed_new_pages` would evict
/// cached VRAM prefix pages (`eviction_cutoff_stamp`), offload the oldest
/// eligible cached VRAM prefix (`> 4096` tokens, `qsa_kv.is_none()`, valid
/// `page_gen`, inside the imminent eviction window, not the incoming prompt's
/// own prefix) to Host RAM so sessions later evicted from VRAM still restore
/// in ~150 ms instead of cold prefill. Returns the measured offload wall time
/// in milliseconds (0.0 when nothing was offloaded).
fn maybe_offload_oldest_vram_prefix(
    st: &mut ServeState,
    needed_new_pages: usize,
    incoming_prompt: &[u32],
) -> Result<f64, SchedulerError> {
    if st.prefix.max_kv_ram_bytes == 0 {
        return Ok(0.0);
    }
    let Some(cutoff) = st.kv_pool.eviction_cutoff_stamp(needed_new_pages, 1024) else {
        return Ok(0.0);
    };
    let Some(out_idx) = st
        .prefix
        .find_oldest_imminent_offloadable_vram_slot_idx(&st.kv_pool, cutoff, incoming_prompt)
    else {
        return Ok(0.0);
    };
    let n_pages = st.prefix.slots[out_idx].vram_pages.len();
    let est_bytes = n_pages.saturating_mul(45_000);
    let reclaimable = st.prefix.reclaimable_same_session_kv_bytes(out_idx);
    let mem_avail = ferrite_runtime::ple_exact::mem_available_bytes().unwrap_or(0);
    if est_bytes <= st.prefix.max_kv_ram_bytes
        && mem_avail.saturating_add(reclaimable as u64) >= 20 * (1u64 << 30) + est_bytes as u64
    {
        let phys_ids: Vec<u32> = st.prefix.slots[out_idx]
            .vram_pages
            .iter()
            .map(|&(p, _)| p)
            .collect();
        let t_off = std::time::Instant::now();
        let backup = st
            .backend
            .save_qsa_kv_pages(&phys_ids)
            .map_err(|e| SchedulerError::Global(format!("save_qsa_kv_pages offload: {e}")))?;
        st.prefix.attach_qsa_kv(out_idx, backup);
        return Ok(t_off.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(0.0)
}

/// Outcome of applying a prefix cache lookup to a freshly admitted (or
/// pre-chunk-0) hardware slot.
struct PrefixApplyOutcome {
    hit_len: usize,
    hit_kind: &'static str,
    ram_load_ms: f64,
    ple_ids: [i64; 2],
    first_token: Option<u32>,
}

/// Restore DFlash2 sliding KV window on a prefix hit ONLY when `hit_len >=
/// df_window_start` (`prompt_len.saturating_sub(DF_WINDOW)`), preventing stale
/// mid-prefill `df_kv` entries from being appended across a multi-thousand-token gap.
fn restore_slot_dflash_kv(
    runners: &mut [ferrite_runtime::dflash2_runner::Dflash2Runner<'_>],
    slot: usize,
    df_kv: Option<&ferrite_runtime::dflash2_runner::DflashKvWindow>,
    hit_len: usize,
    prompt_len: usize,
    other_active: bool,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::{DF_WINDOW, Dflash2Runner};
    let df_window_start = prompt_len.saturating_sub(DF_WINDOW);
    if hit_len >= df_window_start
        && let Some(df_kv) = df_kv
    {
        let res = if other_active {
            runners[slot].restore_kv_window_preserving_vocab(df_kv)
        } else {
            runners[slot].restore_kv_window(df_kv)
        };
        res.map_err(|e| SchedulerError::Global(format!("restore_kv_window slot {slot}: {e}")))?;
    } else {
        Dflash2Runner::reset_slot_context_state(runners, slot, other_active).map_err(|e| {
            SchedulerError::Global(format!("reset_slot_context_state {slot}: {e}"))
        })?;
    }
    Ok(())
}

/// Apply the best VRAM or Host-RAM prefix hit to hardware `slot` (or reset
/// `slot` cleanly on a cold miss). Never clones the 60 MiB recurrent checkpoint
/// or 10 MiB DFlash2 KV snapshot.
fn apply_prefix_hit_to_slot(
    st: &mut ServeState,
    slot: usize,
    prompt_ids: &[u32],
    other_active: bool,
    vram_only: bool,
) -> Result<PrefixApplyOutcome, SchedulerError> {
    use ferrite_runtime::dflash2_runner::Dflash2Runner;

    let hit_opt = if vram_only {
        match st.prefix.peek_best_paged(prompt_ids, &st.kv_pool) {
            Some(PagedPrefixHit::Vram { .. }) => st.prefix.lookup_best_paged(prompt_ids, &st.kv_pool),
            _ => None,
        }
    } else {
        st.prefix.lookup_best_paged(prompt_ids, &st.kv_pool)
    };

    if let Some(hit) = hit_opt {
        match hit {
            PagedPrefixHit::Vram { slot_idx, hit_len } => {
                let vram_pages = st.prefix.slots[slot_idx].vram_pages.clone();
                let adopted = st
                    .kv_pool
                    .adopt_prefix_pages(slot as u32, &vram_pages, hit_len)
                    .map_err(|e| SchedulerError::Slot {
                        slot,
                        msg: format!("adopt_prefix_pages: {e}"),
                    })?;
                if adopted {
                    let pt = st
                        .kv_pool
                        .page_table(slot as u32)
                        .map_err(|e| SchedulerError::Slot {
                            slot,
                            msg: format!("page_table after adopt: {e}"),
                        })?;
                    st.backend
                        .upload_page_table_slot(slot, pt)
                        .map_err(|e| {
                            SchedulerError::Global(format!("upload_page_table_slot {slot}: {e}"))
                        })?;
                    if let Some((owner_slot, bvh_pages, owner_sig)) = st.bvh8_owner_sig
                        && owner_slot == slot
                    {
                        let still_valid = vram_pages.len() >= bvh_pages
                            && hash_page_gens(&vram_pages[..bvh_pages]) == owner_sig;
                        if !still_valid {
                            st.backend.clear_rt_qsa_bvh8_for_slot(slot);
                            st.bvh8_owner_sig = None;
                        }
                    }
                    let ckpt_slot = &st.prefix.slots[slot_idx];
                    st.backend
                        .restore_recurrent_checkpoint_slot(slot, &ckpt_slot.ckpt)
                        .map_err(|e| {
                            SchedulerError::Global(format!(
                                "restore_recurrent_checkpoint_slot {slot}: {e}"
                            ))
                        })?;
                    restore_slot_dflash_kv(
                        &mut st.runners,
                        slot,
                        ckpt_slot.df_kv.as_ref(),
                        hit_len,
                        prompt_ids.len(),
                        other_active,
                    )?;
                    return Ok(PrefixApplyOutcome {
                        hit_len,
                        hit_kind: "vram",
                        ram_load_ms: 0.0,
                        ple_ids: ckpt_slot.ple_ids,
                        first_token: ckpt_slot.first_token,
                    });
                }
            }
            PagedPrefixHit::Ram { slot_idx, hit_len } => {
                let expected_pages = hit_len.div_ceil(st.kv_pool.block_size());
                let backup_ok = st.prefix.slots[slot_idx]
                    .qsa_kv
                    .as_ref()
                    .is_some_and(|b| b.n_pages == expected_pages);
                if backup_ok {
                    let t_l = std::time::Instant::now();
                    st.kv_pool
                        .reset_seq(slot as u32, false)
                        .map_err(|e| SchedulerError::Slot {
                            slot,
                            msg: format!("reset_seq before ram hit: {e}"),
                        })?;
                    let alloc_res = st.kv_pool.ensure_writable_range(slot as u32, 0, hit_len);
                    if let Ok(_alloc) = alloc_res {
                        st.kv_pool
                            .set_committed_len(slot as u32, hit_len, false)
                            .map_err(|e| SchedulerError::Slot {
                                slot,
                                msg: format!("set_committed_len ram hit: {e}"),
                            })?;
                        let phys: Vec<u32> = st
                            .kv_pool
                            .page_table(slot as u32)
                            .map_err(|e| SchedulerError::Slot {
                                slot,
                                msg: format!("page_table ram hit: {e}"),
                            })?
                            .to_vec();
                        st.backend
                            .upload_page_table_slot(slot, &phys)
                            .map_err(|e| {
                                SchedulerError::Global(format!(
                                    "upload_page_table_slot ram {slot}: {e}"
                                ))
                            })?;
                        {
                            let backup = st.prefix.slots[slot_idx]
                                .qsa_kv
                                .as_ref()
                                .expect("verified backup_ok");
                            st.backend
                                .restore_qsa_kv_pages(&phys, backup)
                                .map_err(|e| {
                                    SchedulerError::Global(format!(
                                        "restore_qsa_kv_pages slot {slot}: {e}"
                                    ))
                                })?;
                        }
                        st.bvh8_owner_sig = None;
                        let ram_load_ms = t_l.elapsed().as_secs_f64() * 1000.0;
                        let snap = st
                            .kv_pool
                            .snapshot_page_gens(slot as u32, phys.len())
                            .map_err(|e| SchedulerError::Slot {
                                slot,
                                msg: format!("snapshot_page_gens ram hit: {e}"),
                            })?;
                        st.prefix.slots[slot_idx].vram_pages = snap;
                        let ckpt_slot = &st.prefix.slots[slot_idx];
                        st.backend
                            .restore_recurrent_checkpoint_slot(slot, &ckpt_slot.ckpt)
                            .map_err(|e| {
                                SchedulerError::Global(format!(
                                    "restore_recurrent_checkpoint_slot ram {slot}: {e}"
                                ))
                            })?;
                        restore_slot_dflash_kv(
                            &mut st.runners,
                            slot,
                            ckpt_slot.df_kv.as_ref(),
                            hit_len,
                            prompt_ids.len(),
                            other_active,
                        )?;
                        return Ok(PrefixApplyOutcome {
                            hit_len,
                            hit_kind: "ram",
                            ram_load_ms,
                            ple_ids: ckpt_slot.ple_ids,
                            first_token: ckpt_slot.first_token,
                        });
                    }
                }
            }
        }
    }

    if vram_only {
        return Ok(PrefixApplyOutcome {
            hit_len: 0,
            hit_kind: "miss",
            ram_load_ms: 0.0,
            ple_ids: PleState::cold().ids,
            first_token: None,
        });
    }

    // Cold miss: reset KV pool slot, GPU recurrent slot, and DFlash2 runner slot.
    st.kv_pool
        .reset_seq(slot as u32, false)
        .map_err(|e| SchedulerError::Slot {
            slot,
            msg: format!("reset_seq cold: {e}"),
        })?;
    st.backend
        .reset_decode_slot(slot)
        .map_err(|e| SchedulerError::Global(format!("reset_decode_slot {slot}: {e}")))?;
    if st.bvh8_owner_sig.is_some_and(|(s, _, _)| s == slot) {
        st.bvh8_owner_sig = None;
    }
    Dflash2Runner::reset_slot_context_state(&mut st.runners, slot, other_active)
        .map_err(|e| SchedulerError::Global(format!("reset_slot_context_state cold {slot}: {e}")))?;
    Ok(PrefixApplyOutcome {
        hit_len: 0,
        hit_kind: "miss",
        ram_load_ms: 0.0,
        ple_ids: PleState::cold().ids,
        first_token: None,
    })
}

/// Drain any immediately queued requests from the IPC channel into `pending_queue`.
fn drain_incoming_requests(
    req_rx: &mpsc::Receiver<(Vec<u32>, SamplingParams, SeqReplyTx)>,
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
    channel_closed: &mut bool,
) {
    loop {
        match req_rx.try_recv() {
            Ok((prompt_ids, params, reply_tx)) => {
                pending_queue.push_back(PendingRequest {
                    prompt_ids,
                    params,
                    reply_tx,
                    skips: 0,
                });
            }
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                *channel_closed = true;
                break;
            }
        }
    }
}

/// Cleanly finish and discard any speculative C=1 `inflight_draft` on `seq`
/// before switching to interleaved prefill, `C>=2` batching, or slot retirement.
fn drain_inflight_draft(st: &mut ServeState, seq: &mut ActiveSeq) -> Result<(), SchedulerError> {
    if seq.inflight_draft.take().is_some() {
        st.runners[seq.slot]
            .finish_draft_7_tokens()
            .map_err(|e| {
                SchedulerError::Global(format!("drain inflight draft slot {}: {e}", seq.slot))
            })?;
    }
    seq.next_draft = None;
    seq.c1_block.clear();
    Ok(())
}

const MAX_HOL_SKIPS: u32 = 4;

fn reject_pending_if_invalid(
    req: &PendingRequest,
    max_prompt: usize,
    pool_pages: usize,
    block_size: usize,
) -> Option<(u8, String)> {
    if req.reply_tx.is_cancelled() {
        return Some((
            ferrite_api::protocol::FINISH_CANCELLED,
            "client cancelled".to_string(),
        ));
    }
    if req.prompt_ids.is_empty() || req.prompt_ids.len() > max_prompt {
        return Some((
            ferrite_api::protocol::FINISH_BAD_REQUEST,
            format!(
                "prompt token count {} out of range (1..={})",
                req.prompt_ids.len(),
                max_prompt
            ),
        ));
    }
    let prompt_pages = req.prompt_ids.len().div_ceil(block_size.max(1));
    if prompt_pages > pool_pages {
        return Some((
            ferrite_api::protocol::FINISH_BAD_REQUEST,
            format!(
                "prompt exceeds KV pool capacity (needs {prompt_pages} pages, pool has {pool_pages})"
            ),
        ));
    }
    None
}

fn pop_next_admittable_request(
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
    available_pages: usize,
    pool_pages: usize,
    block_size: usize,
    max_prompt: usize,
    serve_max: usize,
    any_active: bool,
    mut shared_pages_for: impl FnMut(&[u32]) -> usize,
) -> Option<(PendingRequest, usize)> {
    while let Some(front) = pending_queue.front() {
        if let Some((status, detail)) =
            reject_pending_if_invalid(front, max_prompt, pool_pages, block_size)
        {
            let bad = pending_queue.pop_front().expect("front exists");
            eprintln!("ferrited serve: rejecting pending request: {detail}");
            bad.reply_tx.finish(status, detail);
            continue;
        }
        break;
    }

    let front = pending_queue.front()?;
    let front_shared = shared_pages_for(&front.prompt_ids);
    let front_max_tokens = if front.params.max_tokens > 0 {
        (front.params.max_tokens as usize).min(serve_max)
    } else {
        serve_max
    };
    let front_needed = estimate_needed_new_pages(
        front.prompt_ids.len(),
        front_shared,
        front_max_tokens,
        available_pages,
        any_active,
    );
    if can_admit_request(available_pages, front_needed, any_active) {
        let req = pending_queue.pop_front().expect("front exists");
        return Some((req, front_needed));
    }
    if front.skips >= MAX_HOL_SKIPS {
        return None;
    }

    let mut idx = 1usize;
    while idx < pending_queue.len() {
        if let Some((status, detail)) =
            reject_pending_if_invalid(&pending_queue[idx], max_prompt, pool_pages, block_size)
        {
            let bad = pending_queue.remove(idx).expect("idx valid");
            eprintln!("ferrited serve: rejecting pending request: {detail}");
            bad.reply_tx.finish(status, detail);
            continue;
        }
        let cand = &pending_queue[idx];
        let cand_shared = shared_pages_for(&cand.prompt_ids);
        let cand_max_tokens = if cand.params.max_tokens > 0 {
            (cand.params.max_tokens as usize).min(serve_max)
        } else {
            serve_max
        };
        let cand_needed = estimate_needed_new_pages(
            cand.prompt_ids.len(),
            cand_shared,
            cand_max_tokens,
            available_pages,
            any_active,
        );
        if can_admit_request(available_pages, cand_needed, any_active) {
            pending_queue[0].skips += 1;
            let req = pending_queue.remove(idx).expect("idx valid");
            return Some((req, cand_needed));
        }
        idx += 1;
    }
    None
}

/// Admit pending requests into free hardware slots subject to `PagedKvPool`
/// backpressure, HoL unblocking (capped at `MAX_HOL_SKIPS`), and lazy Host-RAM
/// offload protection.
fn admit_pending_requests(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::DF_BLOCK;

    loop {
        if STOPPING.load(Ordering::Relaxed) {
            break;
        }
        let Some(free_slot) = slots.iter().position(|s| s.is_none()) else {
            break;
        };
        let any_active = slots.iter().any(|s| s.is_some());
        let available_pages = st.kv_pool.n_pages_available();
        let pool_pages = st.kv_pool.n_pages();
        let block_size = st.kv_pool.block_size();
        let max_prompt = st.max_prompt;
        let serve_max = st.serve_max;
        let prefix = &st.prefix;
        let kv_pool = &st.kv_pool;
        let Some((req, needed_new_pages)) = pop_next_admittable_request(
            pending_queue,
            available_pages,
            pool_pages,
            block_size,
            max_prompt,
            serve_max,
            any_active,
            |prompt_ids| match prefix.peek_best_paged(prompt_ids, kv_pool) {
                Some(PagedPrefixHit::Vram { hit_len, .. }) => hit_len / block_size,
                _ => 0,
            },
        ) else {
            break;
        };

        // Drain any C=1 inflight draft before admission GPU ops (H2D/D2H/reset).
        for s in slots.iter_mut().flatten() {
            drain_inflight_draft(st, s)?;
        }
        let t0 = std::time::Instant::now();
        let offload_ms = maybe_offload_oldest_vram_prefix(st, needed_new_pages, &req.prompt_ids)?;
        let other_active = slots.iter().any(|s| s.is_some());
        let outcome = apply_prefix_hit_to_slot(st, free_slot, &req.prompt_ids, other_active, false)?;

        if !st.backend.ple_prefaulted()
            && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
        {
            st.backend.set_ple_prefaulted(true);
        }

        let serve_max = if req.params.max_tokens > 0 {
            st.serve_max.min(req.params.max_tokens as usize)
        } else {
            st.serve_max
        };
        let use_sampling = req.params.temperature > 0.0;
        let track_seen = use_sampling && has_active_penalties(&req.params);
        let rng_state = if req.params.seed != 0 {
            req.params.seed
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x517C_C1B7_2722_0A95)
                ^ (req.prompt_ids.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((free_slot as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        };
        let in_think =
            st.think_open_id.is_some() && req.prompt_ids.last().copied() == st.think_open_id;
        let (recent_asst_turns, prev_already_looped) = if inter_turn_loop_guard_enabled() {
            extract_prev_assistant_spans(
                &req.prompt_ids,
                st.think_open_id,
                st.think_close_id,
                st.im_end_id,
                st.tool_call_open_id,
            )
        } else {
            (Vec::new(), false)
        };
        let mut ple_state = PleState::cold();
        ple_state.ids = outcome.ple_ids;
        let active_c_now = slots.iter().filter(|s| s.is_some()).count() + 1;

        let exact_first = if outcome.hit_len == req.prompt_ids.len() {
            outcome.first_token
        } else {
            None
        };

        slots[free_slot] = Some(ActiveSeq {
            slot: free_slot,
            phase: SeqPhase::Prefill,
            prompt_ids: req.prompt_ids,
            params: req.params,
            reply_tx: req.reply_tx,
            serve_max,
            use_sampling,
            track_seen,
            rng_state,
            seen_tokens: std::collections::HashMap::new(),
            in_think,
            think_tokens: 0,
            loop_breaks: 0,
            inter_turn_breaks: 0,
            loop_stopped: false,
            recent_asst_turns,
            prev_already_looped,
            t0,
            ttft: std::time::Duration::ZERO,
            decode_start: None,
            hit_len: outcome.hit_len,
            hit_kind: outcome.hit_kind,
            ram_load_ms: outcome.ram_load_ms,
            offload_ms,
            max_c_seen: active_c_now,
            pos: outcome.hit_len,
            generated: 0,
            last_tok: 0,
            committed: Vec::new(),
            steps: 0,
            accepted: 0,
            drafted: 0,
            suffix_hits: 0,
            series_hits: 0,
            eos: false,
            cancelled: false,
            ple_state,
            mask_uploaded: false,
            policy: st
                .policy_enabled
                .then(|| ferrite_runtime::DraftPolicy::new(DF_BLOCK, 0.03, true, 0.0)),
            adapt: st
                .adaptive_draft
                .then(|| AdaptiveDraft::with_hold(st.adaptive_hold)),
            ple_evict_cooldown: 0,
            prefill_cursor: outcome.hit_len,
            sjf_skips: 0,
            last_ckpt_at: outcome.hit_len,
            split_checkpoint_at: None,
            next_split_checkpoint_at: None,
            prefill_ple_cold: !st.backend.ple_prefaulted(),
            cur_ple: Vec::new(),
            cur_ple_len: 0,
            cur_ple_post_ids: outcome.ple_ids,
            cur_ple_prestaged_dev: false,
            next_ple: Vec::new(),
            inflight_draft: None,
            next_draft: None,
            c1_block: Vec::with_capacity(DF_BLOCK),
        });

        // Exact full-prompt cache hit: emit the cached first token and enter Decode immediately.
        if let Some(first) = exact_first {
            finish_prefill_to_decode(st, slots, free_slot, first, None, scratch)?;
        }
    }
    Ok(())
}

/// Deterministic FNV-1a hash of `(phys_page, page_gen)` pairs so BVH8 warm-turn
/// reuse distinguishes a true same-session prefix hit from a different session
/// that reused identical physical page indices after eviction.
#[inline]
fn hash_page_gens(gens: &[(u32, u64)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &(phys, page_gen) in gens {
        h ^= phys as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= page_gen;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Sync or clear Module #2 (`FERRITE_RT_QSA_BVH8=1`) hardware BVH8 trees for
/// `slot` right before entering Decode (handles BOTH chunked prefill completion
/// and exact full-prompt VRAM/RAM prefix hits).
fn sync_or_clear_rt_qsa_bvh8(st: &mut ServeState, slot: usize, hi: usize) {
    if !st.backend.rt_qsa_bvh8_enabled() {
        return;
    }
    let min_toks = bvh8_auto_sync_min_tokens();
    if hi >= min_toks {
        let n_pages = hi / 4;
        let radius = st.backend.rt_qsa_bvh8_radius();
        let gens = st
            .kv_pool
            .snapshot_page_gens(slot as u32, n_pages)
            .ok()
            .filter(|g| g.len() == n_pages);
        let warm_ok = gens.as_ref().is_some_and(|g| {
            st.bvh8_owner_sig.is_some_and(|(s, p, osig)| {
                s == slot
                    && n_pages >= p
                    && n_pages - p <= 512
                    && hash_page_gens(&g[..p]) == osig
            })
        });
        if !warm_ok {
            st.backend.clear_rt_qsa_bvh8();
            st.bvh8_owner_sig = None;
        }
        let t_bvh = std::time::Instant::now();
        match st.backend.sync_rt_qsa_bvh8_from_device(slot, n_pages, radius) {
            Ok(n) if n > 0 => {
                if let Some(ref g) = gens {
                    st.bvh8_owner_sig = Some((slot, n_pages, hash_page_gens(g)));
                }
                eprintln!(
                    "ferrited serve: RT-QSA BVH8 synced {n}/10 layers for slot={slot} ({n_pages} pages, R={radius:.2}) in {:.1} ms",
                    t_bvh.elapsed().as_secs_f64() * 1e3
                );
            }
            Ok(_) => {}
            Err(e) => eprintln!("ferrited serve: RT-QSA BVH8 sync skipped (non-fatal): {e}"),
        }
    } else {
        st.backend.clear_rt_qsa_bvh8_for_slot(slot);
        if st.bvh8_owner_sig.is_some_and(|(s, _, _)| s == slot) {
            st.bvh8_owner_sig = None;
        }
    }
}

/// Finalize prefill on `slot`: stream `first`, save end-of-prompt checkpoint,
/// immediately ingest final DFlash2 taps (before `st.taps_dev` can be used by
/// another slot), seed listed draft vocab & suffix drafter, and transition to
/// `SeqPhase::Decode` (or retire immediately if finished).
fn finish_prefill_to_decode(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    slot: usize,
    first: u32,
    pending_final_ingest: Option<(u64, usize, usize, usize)>,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::{Dflash2Runner, INGEST_PREFILL_MAX_T};

    let (hi, should_ckpt, need_decode, prompt_ids_len) = {
        let seq = slots[slot].as_mut().expect("active slot");
        seq.ttft = seq.t0.elapsed();
        seq.generated = 1;
        seq.last_tok = first;
        if seq.track_seen {
            note_seen_token_with_think_reset(&mut seq.seen_tokens, first, st.think_close_id);
        }
        advance_think_state(
            first,
            st.think_open_id,
            st.think_close_id,
            &mut seq.in_think,
            &mut seq.think_tokens,
        );
        // Report the resolved prefix-cache hit once, before the first token.
        let _ = seq.reply_tx.send_prefill_meta(seq.hit_len as u32);
        if seq.reply_tx.send(first).is_ok() {
            seq.eos = is_stop_token_id(st.tok.eos(), st.tok.eot(), st.tok.token_text(first), first);
        } else {
            seq.cancelled = true;
        }
        let hi = seq.pos;
        let should_ckpt = hi > seq.last_ckpt_at && hi >= min_prefix_ckpt_tokens();
        let need_decode =
            !seq.eos && !seq.cancelled && !STOPPING.load(Ordering::Relaxed) && seq.generated < seq.serve_max;
        (hi, should_ckpt, need_decode, seq.prompt_ids.len())
    };

    flush_pending_mid_ckpt(st, scratch)?;
    if should_ckpt {
        let ckpt = st
            .backend
            .save_recurrent_checkpoint_slot(slot)
            .map_err(|e| {
                SchedulerError::Global(format!("end-of-prompt checkpoint slot {slot}: {e}"))
            })?;
        let vram_pages = st
            .kv_pool
            .snapshot_page_gens(slot as u32, hi.div_ceil(st.kv_pool.block_size()))
            .map_err(|e| SchedulerError::Slot {
                slot,
                msg: format!("snapshot_page_gens end: {e}"),
            })?;
        let seq = slots[slot].as_mut().expect("active slot");
        seq.last_ckpt_at = hi;
        st.prefix.prune_dead_entries(&st.kv_pool);
        st.prefix.store(PrefixCheckpoint {
            prefix_tokens: seq.prompt_ids.clone(),
            ckpt,
            ple_ids: seq.ple_state.ids,
            first_token: Some(first),
            df_kv: None,
            qsa_kv: None,
            vram_pages,
            hits: 0,
            is_boundary: false,
        });
    }

    if need_decode {
        sync_or_clear_rt_qsa_bvh8(st, slot, hi);
        if let Some((base_off, start_pos, len, row_stride)) = pending_final_ingest {
            for (row_off, n, end) in
                prefill_ingest_slices(start_pos, len, INGEST_PREFILL_MAX_T, row_stride)
            {
                st.runners[slot]
                    .ingest_context_taps_prefill(
                        st.taps_dev + base_off + row_off,
                        n,
                        end - n,
                        row_stride,
                    )
                    .map_err(|e| {
                        SchedulerError::Global(format!("prefill ingest final slot {slot}: {e}"))
                    })?;
            }
        }
        {
            let seq = slots[slot].as_ref().expect("active slot");
            if let Some(ckpt_slot) = st.prefix.slots.back_mut()
                && ckpt_slot.prefix_tokens.len() == prompt_ids_len
                && ckpt_slot.prefix_tokens == seq.prompt_ids
                && ckpt_slot.df_kv.is_none()
            {
                ckpt_slot.df_kv = st.runners[slot].save_kv_window().ok();
                st.prefix.enforce_ckpt_ram_budget_preserving_back();
            }
        }
        let seq = slots[slot].as_mut().expect("active slot");
        let _ = Dflash2Runner::note_prompt_tokens_slot(&mut st.runners, slot, &seq.prompt_ids);
        let _ = Dflash2Runner::note_context_token_slot(&mut st.runners, slot, first);
        if let Some(sd) = st.suffix_drafters[slot].as_mut() {
            sd.sync(&seq.prompt_ids);
            sd.append(&[first]);
        }
        seq.decode_start = Some(std::time::Instant::now());
        seq.phase = SeqPhase::Decode;
        Ok(())
    } else {
        let stop_override = STOPPING.load(Ordering::Relaxed).then_some("shutdown");
        retire_slot(st, slots, slot, stop_override)
    }
}

/// Collect prompt slices from all other prefilling slots and queued pending
/// requests for peer-LCP shared-prefix boundary detection.
fn collect_peer_prompts<'a>(
    slots: &'a [Option<ActiveSeq>],
    self_slot: usize,
    pending_queue: &'a std::collections::VecDeque<PendingRequest>,
) -> Vec<&'a [u32]> {
    let mut peers = Vec::with_capacity(slots.len() + pending_queue.len());
    for (i, s) in slots.iter().enumerate() {
        if i != self_slot
            && let Some(seq) = s.as_ref()
            && seq.phase == SeqPhase::Prefill
        {
            peers.push(seq.prompt_ids.as_slice());
        }
    }
    for req in pending_queue {
        peers.push(req.prompt_ids.as_slice());
    }
    peers
}

/// Execute ONE chunked prefill step on `slot`. Uses full `st.prefill_chunk`
/// (up to 2048) with double-buffered GPU-CPU PLE overlap when no other slot is
/// decoding, and caps at `st.prefill_chunk.min(1024)` when interleaved with
/// active decoding slots so sibling decode latency stays smooth.
fn step_prefill_chunk(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    slot: usize,
    has_other_decode: bool,
    pending_queue: &std::collections::VecDeque<PendingRequest>,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::{DF_K_FC, DF_WINDOW, INGEST_PREFILL_MAX_T};

    {
        let seq = slots[slot].as_mut().expect("active slot");
        let stopping = STOPPING.load(Ordering::Relaxed);
        if stopping || seq.reply_tx.is_cancelled() {
            if seq.reply_tx.is_cancelled() {
                seq.cancelled = true;
            }
            let stop_override = stopping.then_some("shutdown");
            return retire_slot(st, slots, slot, stop_override);
        }
    }

    if !st.backend.ple_prefaulted()
        && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
    {
        st.backend.set_ple_prefaulted(true);
    }

    // Opportunistic burst prefix sharing: if this slot has not started prefilling
    // beyond its initial `hit_len` yet (`cur_ple_len == 0`), check whether an
    // earlier sibling just populated a deeper zero-copy VRAM prefix for it!
    let can_reprobe = slots[slot]
        .as_ref()
        .is_some_and(|seq| seq.prefill_cursor == seq.hit_len && seq.cur_ple_len == 0);
    if can_reprobe {
        let prev_hit_len = slots[slot].as_ref().expect("active slot").hit_len;
        let reprobe_better_vram = {
            let seq = slots[slot].as_ref().expect("active slot");
            matches!(
                st.prefix.peek_best_paged(&seq.prompt_ids, &st.kv_pool),
                Some(PagedPrefixHit::Vram { hit_len, .. }) if hit_len > prev_hit_len
            )
        };
        if reprobe_better_vram {
            let other_active = slots.iter().enumerate().any(|(i, s)| i != slot && s.is_some());
            let prompt_clone = slots[slot].as_ref().expect("active slot").prompt_ids.clone();
            let outcome = apply_prefix_hit_to_slot(st, slot, &prompt_clone, other_active, true)?;
            if outcome.hit_len > prev_hit_len {
                let exact_first = {
                    let seq = slots[slot].as_mut().expect("active slot");
                    seq.hit_len = outcome.hit_len;
                    seq.hit_kind = outcome.hit_kind;
                    seq.pos = outcome.hit_len;
                    seq.prefill_cursor = outcome.hit_len;
                    seq.last_ckpt_at = outcome.hit_len;
                    seq.split_checkpoint_at = None;
                    seq.next_split_checkpoint_at = None;
                    seq.ple_state.ids = outcome.ple_ids;
                    seq.cur_ple_post_ids = outcome.ple_ids;
                    if outcome.hit_len == seq.prompt_ids.len() {
                        outcome.first_token
                    } else {
                        None
                    }
                };
                if let Some(first) = exact_first {
                    return finish_prefill_to_decode(st, slots, slot, first, None, scratch);
                }
            }
        }
    }

    let chunk_cap = if has_other_decode {
        st.prefill_chunk.min(1024)
    } else {
        st.prefill_chunk
    };

    let cur_split_target = {
        let seq = slots[slot].as_ref().expect("active slot");
        if seq.cur_ple_len == 0 {
            let start = seq.prefill_cursor;
            let rem = seq.prompt_ids.len().saturating_sub(start);
            let max_end = start + rem.min(chunk_cap);
            let peers = collect_peer_prompts(slots, slot, pending_queue);
            next_prefix_split_target(&seq.prompt_ids, start, max_end, st.im_end_id, &peers)
        } else {
            None
        }
    };

    // Ensure `cur_ple` is gathered for the current chunk starting at `prefill_cursor`.
    let (start, chunk_len, hi, is_final_chunk, use_sampling, prompt_len) = {
        let seq = slots[slot].as_mut().expect("active slot");
        let start = seq.prefill_cursor;
        let rem = seq.prompt_ids.len().saturating_sub(start);
        if rem == 0 {
            return Err(SchedulerError::Slot {
                slot,
                msg: "prefill entered with empty remaining prompt".to_string(),
            });
        }
        if seq.cur_ple_len == 0 {
            let cap_len = rem.min(chunk_cap);
            let len = cur_split_target.map_or(cap_len, |sp| sp - start);
            seq.split_checkpoint_at = cur_split_target;
            gather_chunk_ple(
                &st.ple_gatherer,
                &mut seq.ple_state,
                &seq.prompt_ids[start..start + len],
                &mut scratch.ple_ids_buf,
                &mut seq.cur_ple,
                true,
                &mut seq.prefill_ple_cold,
            );
            seq.cur_ple_len = len;
            seq.cur_ple_post_ids = seq.ple_state.ids;
            let next_start = start + len;
            if seq.prefill_ple_cold {
                if st.backend.ple_prefaulted() {
                    st.signal_ple_keeper();
                }
                if next_start < seq.prompt_ids.len() {
                    let next_len = (seq.prompt_ids.len() - next_start).min(chunk_cap);
                    scratch.ple_ids_buf.clear();
                    scratch.ple_ids_buf.extend(
                        seq.prompt_ids[next_start..next_start + next_len]
                            .iter()
                            .map(|&t| t as i64),
                    );
                    st.ple_gatherer
                        .prefetch_tokens(&seq.ple_state, &scratch.ple_ids_buf);
                }
            }
        }
        let chunk_len = seq.cur_ple_len;
        let hi = start + chunk_len;
        let is_final = hi == seq.prompt_ids.len();
        (start, chunk_len, hi, is_final, seq.use_sampling, seq.prompt_ids.len())
    };

    // Allocate/CoW-detach shared paged KV entries for `start..hi` and upload page-table deltas.
    let t_pf_kv = std::time::Instant::now();
    let alloc = st
        .kv_pool
        .ensure_writable_range(slot as u32, start, chunk_len)
        .map_err(|e| SchedulerError::Slot {
            slot,
            msg: format!("prefill kv_pool ensure_writable_range: {e}"),
        })?;
    for cow in &alloc.cow_copies {
        st.backend
            .copy_qsa_kv_page(cow.old_page, cow.new_page)
            .map_err(|e| {
                SchedulerError::Global(format!(
                    "prefill copy_qsa_kv_page {}->{}: {e}",
                    cow.old_page, cow.new_page
                ))
            })?;
    }
    if !alloc.table_updates.is_empty() {
        st.backend
            .update_page_table_entries(slot, &alloc.table_updates)
            .map_err(|e| {
                SchedulerError::Global(format!("prefill update_page_table_entries {slot}: {e}"))
            })?;
    }
    if scratch.timing.enabled {
        scratch.timing.pf_kv_ms += t_pf_kv.elapsed().as_secs_f64() * 1e3;
        scratch.timing.pf_chunks += 1;
        scratch.timing.pf_toks += chunk_len as u64;
    }
    st.backend
        .flush_gdn_snap_slot(slot)
        .map_err(|e| SchedulerError::Global(format!("prefill flush_gdn_snap_slot {slot}: {e}")))?;
    st.backend
        .set_active_slots(&[slot as u32])
        .map_err(|e| SchedulerError::Global(format!("prefill set_active_slots {slot}: {e}")))?;
    st.backend.set_spec_anchor_mode(false);
    st.backend.set_lm_topk_gpu(use_sampling);
    st.backend
        .set_lm_head_screened(!use_sampling && st.greedy_screened);

    // Stage token ids & BF16 embeddings for `start..hi`.
    let seq_ref = slots[slot].as_ref().expect("active slot");
    let chunk = &seq_ref.prompt_ids[start..hi];
    scratch.prefill_ids.clear();
    scratch.prefill_ids.extend(chunk.iter().map(|&t| t as i64));
    let refs: Vec<&[u16]> = if st.plane_ok {
        let plane = st.embd_plane.expect("plane_ok implies a plane");
        let mut out_refs = Vec::with_capacity(chunk.len());
        for &t in chunk {
            if (t as usize) >= st.embd_vocab {
                return Err(SchedulerError::Slot {
                    slot,
                    msg: format!("prefill token {t} out of embedding vocab {}", st.embd_vocab),
                });
            }
            let off = t as usize * st.cfg.hidden_size * 2;
            out_refs.push(unsafe {
                std::slice::from_raw_parts(plane.as_ptr().add(off).cast::<u16>(), st.cfg.hidden_size)
            });
        }
        out_refs
    } else {
        if scratch.prefill_row_bufs.len() < chunk.len() {
            scratch
                .prefill_row_bufs
                .resize_with(chunk.len(), || vec![0u16; st.cfg.hidden_size]);
        }
        for (j, &t) in chunk.iter().enumerate() {
            st.lookup
                .embed_token_bf16(st.rad, t, &mut scratch.prefill_row_bufs[j])
                .map_err(|e| SchedulerError::Slot {
                    slot,
                    msg: format!("prefill embed token {t}: {e}"),
                })?;
        }
        scratch.prefill_row_bufs[..chunk.len()]
            .iter()
            .map(|r| r.as_slice())
            .collect()
    };

    let ctrl = StepControlSlot::default();
    if is_final_chunk {
        let t_pf_fin = std::time::Instant::now();
        let (argmax_tok, _) = {
            let seq = slots[slot].as_mut().expect("active slot");
            let use_prestaged = std::mem::take(&mut seq.cur_ple_prestaged_dev) && !has_other_decode;
            let ple_seam = if use_prestaged {
                PleSeam::GpuPreStagedDev(seq.cur_ple.len())
            } else {
                PleSeam::GpuPreGathered(&seq.cur_ple)
            };
            st.backend
                .execute_exact_trunk_prefill_final_chunk(
                    ctrl,
                    &refs,
                    &scratch.prefill_ids,
                    start,
                    Some(ple_seam),
                )
                .map_err(|e| {
                    SchedulerError::Global(format!("prefill final chunk slot {slot}: {e}"))
                })?
        };
        if scratch.timing.enabled {
            scratch.timing.pf_final_ms += t_pf_fin.elapsed().as_secs_f64() * 1e3;
            scratch.timing.flush_prefill(
                slot,
                st.backend.exact_aql_tape_replays(),
                st.backend.exact_hip_graph_replays(),
            );
        }
        let first = {
            let seq = slots[slot].as_mut().expect("active slot");
            seq.cur_ple_len = 0;
            seq.cur_ple.clear();
            seq.next_ple.clear();
            seq.ple_state.ids = seq.cur_ple_post_ids;
            seq.prefill_cursor = hi;
            seq.pos = hi;
            if seq.use_sampling {
                st.backend
                    .lm_head_topk_from_last_step_into(0, 64, &mut scratch.cands_buf);
                sample_from_topk_with_buf(
                    &scratch.cands_buf,
                    &seq.params,
                    &seq.seen_tokens,
                    None,
                    &mut seq.rng_state,
                    argmax_tok,
                    &mut scratch.dist_buf,
                )
            } else {
                argmax_tok
            }
        };
        st.kv_pool
            .set_committed_len(slot as u32, hi, false)
            .map_err(|e| SchedulerError::Slot {
                slot,
                msg: format!("kv_pool set_committed_len final: {e}"),
            })?;
        let df_window_start = prompt_len.saturating_sub(DF_WINDOW);
        let pending_final_ingest = if should_ingest_prefill_chunk(hi, prompt_len, DF_WINDOW) {
            let skip = df_window_start.saturating_sub(start);
            let row_stride = DF_K_FC * 2;
            let base_off = (skip * row_stride) as u64;
            Some((base_off, start + skip, chunk_len - skip, row_stride))
        } else {
            None
        };
        finish_prefill_to_decode(st, slots, slot, first, pending_final_ingest, scratch)
    } else {
        // Non-final chunk: launch GPU asynchronously, overlap next-chunk PLE
        // gather on CPU, synchronize, ingest DFlash2 window taps, and save
        // tiered mid-prefill checkpoint with `vram_pages`.
        let t_pf_l = std::time::Instant::now();
        {
            let seq = slots[slot].as_mut().expect("active slot");
            let use_prestaged = std::mem::take(&mut seq.cur_ple_prestaged_dev) && !has_other_decode;
            let ple_seam = if use_prestaged {
                PleSeam::GpuPreStagedDev(seq.cur_ple.len())
            } else {
                PleSeam::GpuPreGathered(&seq.cur_ple)
            };
            st.backend
                .execute_exact_trunk_prefill_chunk_no_tail_async(
                    ctrl,
                    &refs,
                    &scratch.prefill_ids,
                    start,
                    Some(ple_seam),
                )
                .map_err(|e| {
                    SchedulerError::Global(format!("prefill async chunk slot {slot}: {e}"))
                })?;
        }
        if scratch.timing.enabled {
            scratch.timing.pf_launch_ms += t_pf_l.elapsed().as_secs_f64() * 1e3;
        }
        // Materialize any previously staged mid-prefill checkpoint on CPU NOW
        // while the GPU executes this async prefill chunk (~190 ms).
        flush_pending_mid_ckpt(st, scratch)?;
        let t_pf_ple = std::time::Instant::now();
        let next_split_target = {
            let seq = slots[slot].as_ref().expect("active slot");
            let next_cap = (seq.prompt_ids.len() - hi).min(chunk_cap);
            let peers = collect_peer_prompts(slots, slot, pending_queue);
            next_prefix_split_target(&seq.prompt_ids, hi, hi + next_cap, st.im_end_id, &peers)
        };
        let (next_len, next_post_ids, cur_post_ids) = {
            let seq = slots[slot].as_mut().expect("active slot");
            seq.next_split_checkpoint_at = next_split_target;
            let cur_post = seq.cur_ple_post_ids;
            let next_cap = (seq.prompt_ids.len() - hi).min(chunk_cap);
            let next_len = next_split_target.map_or(next_cap, |sp| sp - hi);
            gather_chunk_ple(
                &st.ple_gatherer,
                &mut seq.ple_state,
                &seq.prompt_ids[hi..hi + next_len],
                &mut scratch.ple_ids_buf,
                &mut seq.next_ple,
                false,
                &mut seq.prefill_ple_cold,
            );
            let next_post = seq.ple_state.ids;
            let look_start = hi + next_len;
            if seq.prefill_ple_cold {
                if st.backend.ple_prefaulted() {
                    st.signal_ple_keeper();
                }
                if look_start < seq.prompt_ids.len() {
                    let look_len = (seq.prompt_ids.len() - look_start).min(chunk_cap);
                    scratch.ple_ids_buf.clear();
                    scratch.ple_ids_buf.extend(
                        seq.prompt_ids[look_start..look_start + look_len]
                            .iter()
                            .map(|&t| t as i64),
                    );
                    st.ple_gatherer
                        .prefetch_tokens(&seq.ple_state, &scratch.ple_ids_buf);
                }
            }
            (next_len, next_post, cur_post)
        };
        // Overlap the next chunk's 20 MiB PLE H2D on `aux_stream` while the
        // current async AQL prefill chunk runs on GPU (~185 ms).
        let next_prestaged = if !has_other_decode {
            let next_ple_slice = &slots[slot].as_ref().expect("active slot").next_ple;
            st.backend
                .prestage_next_prefill_ple_async(next_ple_slice)
                .unwrap_or(false)
        } else {
            false
        };
        if scratch.timing.enabled {
            scratch.timing.pf_ple_overlap_ms += t_pf_ple.elapsed().as_secs_f64() * 1e3;
        }
        let t_pf_sync = std::time::Instant::now();
        st.backend
            .finish_async_prefill_chunk()
            .map_err(|e| SchedulerError::Global(format!("prefill chunk sync slot {slot}: {e}")))?;
        if scratch.timing.enabled {
            scratch.timing.pf_sync_ms += t_pf_sync.elapsed().as_secs_f64() * 1e3;
        }

        {
            let seq = slots[slot].as_mut().expect("active slot");
            seq.prefill_cursor = hi;
            seq.pos = hi;
            let stopping = STOPPING.load(Ordering::Relaxed);
            if stopping || seq.reply_tx.is_cancelled() {
                if seq.reply_tx.is_cancelled() {
                    seq.cancelled = true;
                }
                let stop_override = stopping.then_some("shutdown");
                return retire_slot(st, slots, slot, stop_override);
            }
        }

        let df_window_start = prompt_len.saturating_sub(DF_WINDOW);
        if should_ingest_prefill_chunk(hi, prompt_len, DF_WINDOW) {
            let t_pf_df = std::time::Instant::now();
            let skip = df_window_start.saturating_sub(start);
            let row_stride = DF_K_FC * 2;
            let base_off = (skip * row_stride) as u64;
            for (row_off, n, end) in prefill_ingest_slices(
                start + skip,
                chunk_len - skip,
                INGEST_PREFILL_MAX_T,
                row_stride,
            ) {
                st.runners[slot]
                    .ingest_context_taps_prefill(
                        st.taps_dev + base_off + row_off,
                        n,
                        end - n,
                        row_stride,
                    )
                    .map_err(|e| {
                        SchedulerError::Global(format!("prefill ingest slot {slot}: {e}"))
                    })?;
            }
            if scratch.timing.enabled {
                scratch.timing.pf_df_ingest_ms += t_pf_df.elapsed().as_secs_f64() * 1e3;
            }
        }

        st.kv_pool
            .set_committed_len(slot as u32, hi, false)
            .map_err(|e| SchedulerError::Slot {
                slot,
                msg: format!("kv_pool set_committed_len mid: {e}"),
            })?;

        let hit_boundary = {
            let seq = slots[slot].as_ref().expect("active slot");
            let peers = collect_peer_prompts(slots, slot, pending_queue);
            is_prefix_split_boundary(&seq.prompt_ids, hi, st.im_end_id, &peers)
        };
        let eff_ckpt_step = mid_ckpt_step_for_pos(hi, st.mid_ckpt_step);
        let (save_mid_ckpt, is_boundary) = {
            let seq = slots[slot].as_ref().expect("active slot");
            let split_ckpt =
                seq.split_checkpoint_at == Some(hi) && hi > seq.last_ckpt_at && hi + 4 < seq.prompt_ids.len();
            let boundary_ckpt = split_ckpt
                || (hit_boundary && hi > seq.last_ckpt_at && hi + MIN_SPLIT_TAIL < seq.prompt_ids.len());
            let step_ckpt = eff_ckpt_step > 0
                && hi + 64 < seq.prompt_ids.len()
                && hi / eff_ckpt_step > seq.last_ckpt_at / eff_ckpt_step;
            (boundary_ckpt || step_ckpt, boundary_ckpt)
        };
        if save_mid_ckpt {
            let t_pf_ck = std::time::Instant::now();
            flush_pending_mid_ckpt(st, scratch)?;
            let staged_sizes = st
                .backend
                .stage_recurrent_checkpoint_slot_to_pinned(slot)
                .map_err(|e| {
                    SchedulerError::Global(format!(
                        "mid-prefill checkpoint stage slot {slot} pos {hi}: {e}"
                    ))
                })?;
            let vram_pages = st
                .kv_pool
                .snapshot_page_gens(slot as u32, hi.div_ceil(st.kv_pool.block_size()))
                .map_err(|e| SchedulerError::Slot {
                    slot,
                    msg: format!("snapshot_page_gens mid: {e}"),
                })?;
            let df_kv = if st.runners[slot].ctx_len() > 0 {
                st.runners[slot].save_kv_window().ok()
            } else {
                None
            };
            let prefix_tokens = {
                let seq = slots[slot].as_mut().expect("active slot");
                seq.last_ckpt_at = hi;
                seq.prompt_ids[..hi].to_vec()
            };
            if let Some(sizes) = staged_sizes {
                scratch.pending_mid_ckpt = Some(PendingMidCkpt {
                    sizes,
                    prefix_tokens,
                    ple_ids: cur_post_ids,
                    df_kv,
                    vram_pages,
                    is_boundary,
                });
            } else {
                let ckpt = st
                    .backend
                    .save_recurrent_checkpoint_slot(slot)
                    .map_err(|e| {
                        SchedulerError::Global(format!(
                            "mid-prefill checkpoint slot {slot} pos {hi}: {e}"
                        ))
                    })?;
                st.prefix.prune_dead_entries(&st.kv_pool);
                st.prefix.store(PrefixCheckpoint {
                    prefix_tokens,
                    ckpt,
                    ple_ids: cur_post_ids,
                    first_token: None,
                    df_kv,
                    qsa_kv: None,
                    vram_pages,
                    hits: 0,
                    is_boundary,
                });
            }
            if scratch.timing.enabled {
                scratch.timing.pf_ckpt_ms += t_pf_ck.elapsed().as_secs_f64() * 1e3;
            }
        }

        let seq = slots[slot].as_mut().expect("active slot");
        std::mem::swap(&mut seq.cur_ple, &mut seq.next_ple);
        seq.cur_ple_len = next_len;
        seq.cur_ple_post_ids = next_post_ids;
        seq.cur_ple_prestaged_dev = next_prestaged;
        seq.split_checkpoint_at = seq.next_split_checkpoint_at.take();
        Ok(())
    }
}

/// Prepare the next C=1 speculative draft for hardware `slot` (supporting
/// `DraftPolicy`, `SuffixDrafter`/series lookup, `AdaptiveDraft`, and async
/// GPU DFlash2 overlap).
fn prepare_next_draft_slot(
    st: &mut ServeState,
    seq: &mut ActiveSeq,
    step_label: u64,
    suffix_buf: &mut [u32],
    series_buf: &mut [u32],
) -> Result<DraftPlan, SchedulerError> {
    use ferrite_runtime::dflash2_runner::{DF_BLOCK, DF_HIDDEN};
    let slot = seq.slot;
    let step_t0 = seq.policy.is_some().then(std::time::Instant::now);
    let mut k_draft = seq
        .adapt
        .as_ref()
        .map_or(DF_BLOCK - 1, |ad| ad.optimal_k_c1(seq.pos));
    let mut block_len = 1 + k_draft;
    let mut used_suffix = false;
    let mut used_series = false;
    let mut used_plain = false;
    let mut lookup_match = 0usize;
    let mut policy_gpu_t: Option<usize> = None;

    let suppress_lookup = (loop_guard_enabled()
        && detect_verbatim_repeat_cycle(&seq.committed).is_some())
        || should_suppress_inter_turn_lookup(
            &seq.committed,
            &seq.recent_asst_turns,
            seq.prev_already_looped,
        );

    if let Some(pol) = seq.policy.as_mut() {
        if !pol.draft_next() {
            used_plain = true;
            block_len = 1;
            seq.c1_block.clear();
            seq.c1_block.push(seq.last_tok);
        } else if suppress_lookup {
            policy_gpu_t = Some(2usize.min(block_len));
        } else {
            let tok_ref = &st.tok;
            let tok_bytes = |t: u32| -> Option<&str> { tok_ref.token_text(t) };
            let tok_piece = |s: &str| -> Option<u32> {
                let ids = tok_ref.encode(s);
                if ids.len() == 1 { Some(ids[0]) } else { None }
            };
            let sd = st.suffix_drafters[slot]
                .as_mut()
                .expect("policy_enabled wires the suffix drafter");
            let (lookup_k, m_lu, lookup_from_series) = lookup_series_first(
                sd,
                seq.generated,
                k_draft,
                suffix_buf,
                series_buf,
                &tok_bytes,
                &tok_piece,
            );
            lookup_match = m_lu;
            let pick = pol.choose(DF_BLOCK, lookup_k, lookup_match);
            if pick.lookup && lookup_k > 0 {
                let t = pick.t.clamp(2, lookup_k + 1).min(block_len);
                seq.c1_block.clear();
                seq.c1_block.push(seq.last_tok);
                seq.c1_block.extend_from_slice(&suffix_buf[..t - 1]);
                block_len = t;
                if lookup_from_series {
                    used_series = true;
                } else {
                    used_suffix = true;
                }
            } else {
                policy_gpu_t = Some(pick.t.max(2).min(block_len));
            }
        }
    } else if !suppress_lookup && let Some(sd) = st.suffix_drafters[slot].as_mut() {
        let tok_ref = &st.tok;
        let tok_bytes = |t: u32| -> Option<&str> { tok_ref.token_text(t) };
        let tok_piece = |s: &str| -> Option<u32> {
            let ids = tok_ref.encode(s);
            if ids.len() == 1 { Some(ids[0]) } else { None }
        };
        let (k_lu, m_lu, from_series) = lookup_series_first(
            sd,
            seq.generated,
            k_draft,
            suffix_buf,
            series_buf,
            &tok_bytes,
            &tok_piece,
        );
        if k_lu >= k_draft && (from_series || m_lu >= 5) {
            seq.c1_block.clear();
            seq.c1_block.push(seq.last_tok);
            seq.c1_block.extend_from_slice(&suffix_buf[..k_draft]);
            block_len = 1 + k_draft;
            if from_series {
                used_series = true;
            } else {
                used_suffix = true;
            }
        }
    }

    if !used_suffix && !used_series && !used_plain {
        let last_tok = seq.last_tok;
        let arow = unsafe {
            std::slice::from_raw_parts_mut(st.arow_pinned.as_mut_ptr() as *mut u16, DF_HIDDEN)
        };
        if let Some(plane) = st
            .embd_plane
            .filter(|_| st.plane_ok && (last_tok as usize) < st.embd_vocab)
        {
            let byte_off = last_tok as usize * DF_HIDDEN * 2;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    plane.as_ptr().add(byte_off),
                    arow.as_mut_ptr().cast::<u8>(),
                    DF_HIDDEN * 2,
                );
            }
        } else {
            st.lookup
                .embed_token_bf16(st.rad, last_tok, arow)
                .map_err(|e| SchedulerError::Slot {
                    slot,
                    msg: format!("embed anchor {last_tok}: {e}"),
                })?;
        }
        let blk = st.runners[slot].scratch().blk;
        st.rt
            .memcpy_htod_async(
                blk as *mut std::os::raw::c_void,
                st.arow_pinned.as_ptr(),
                DF_HIDDEN * 2,
                st.backend.stream_handle(),
            )
            .map_err(|e| SchedulerError::Global(format!("anchor emb h2d slot {slot}: {e}")))?;
        if !seq.mask_uploaded {
            st.rt
                .memcpy_htod_async(
                    (blk + (DF_HIDDEN * 2) as u64) as *mut std::os::raw::c_void,
                    st.mask_block.as_ptr(),
                    (DF_BLOCK - 1) * DF_HIDDEN * 2,
                    st.backend.stream_handle(),
                )
                .map_err(|e| SchedulerError::Global(format!("mask emb h2d slot {slot}: {e}")))?;
            seq.mask_uploaded = true;
        }
        if st.adaptive_draft && conf_gate_enabled() && policy_gpu_t.is_none() {
            // Draft up to the information-theoretic `conf_gate_draft_cap(p_hat)`
            // in DFlash2 so `step_decode_c1` picks exact zero-lag verify width
            // `min_k..=cap` without wasting Stage-B rows when `p_hat < 0.35`.
            let (p_hat, min_k) = seq
                .adapt
                .as_ref()
                .map_or((0.60, ADAPT_MIN_K), |ad| (ad.p_hat(), ad.min_k));
            k_draft = conf_gate_draft_cap(p_hat, min_k);
            block_len = 1 + k_draft;
        }
        let draft_k = policy_gpu_t.map_or(k_draft, |t| t.saturating_sub(1)).clamp(1, DF_BLOCK - 1);
        st.runners[slot]
            .launch_draft_k_tokens_with_anchor_async(blk, seq.pos, last_tok, draft_k)
            .map_err(|e| {
                SchedulerError::Global(format!("draft step {step_label} slot {slot}: {e}"))
            })?;
        seq.inflight_draft = Some((seq.pos, last_tok));
    }

    Ok(DraftPlan {
        k_draft,
        block_len,
        used_suffix,
        used_series,
        used_plain,
        lookup_match,
        policy_gpu_t,
        step_t0,
    })
}

/// Zero-regression `C=1` speculative decode step for ANY single active hardware
/// slot `slot in 0..max_seqs`: preserves Wave 90A async draft overlap, anchor
/// PLE + `prestage_step_inputs`, `spec_ingest_overlap`, `SuffixDrafter`,
/// `AdaptiveDraft`, and `DraftPolicy`.
#[allow(clippy::too_many_arguments)]
fn step_decode_c1(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    slot: usize,
    has_prefill_slot: bool,
    req_rx: &mpsc::Receiver<(Vec<u32>, SamplingParams, SeqReplyTx)>,
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
    channel_closed: &mut bool,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::{Dflash2Runner, DF_BLOCK, DF_HIDDEN};

    {
        let seq = slots[slot].as_mut().expect("active c=1 slot");
        let stopping = STOPPING.load(Ordering::Relaxed);
        if stopping || seq.reply_tx.is_cancelled() {
            if seq.reply_tx.is_cancelled() {
                seq.cancelled = true;
            }
            drain_inflight_draft(st, seq)?;
            let stop_override = stopping.then_some("shutdown");
            return retire_slot(st, slots, slot, stop_override);
        }
    }

    if !st.backend.ple_prefaulted()
        && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
    {
        st.backend.set_ple_prefaulted(true);
    }

    let ple_emb = ferrite_runtime::ple_exact::PLE_EMBED_DIM;
    let ctrl = StepControlSlot::default();
    let seq = slots[slot].as_mut().expect("active c=1 slot");
    seq.steps += 1;
    let step_num = seq.steps;
    st.backend.set_lm_topk_gpu(seq.use_sampling);
    st.backend
        .set_lm_head_screened(!seq.use_sampling && st.greedy_screened);

    let plan = if let Some(plan) = seq.next_draft.take() {
        plan
    } else {
        prepare_next_draft_slot(st, seq, step_num, &mut scratch.suffix_buf, &mut scratch.series_buf)?
    };
    let step_t0 = plan.step_t0;
    let k_draft = plan.k_draft;
    let mut block_len = plan.block_len;
    let used_suffix = plan.used_suffix;
    let used_series = plan.used_series;
    let used_plain = plan.used_plain;
    let lookup_match = plan.lookup_match;
    if used_series {
        seq.series_hits += 1;
    } else if used_suffix {
        seq.suffix_hits += 1;
    }

    let pre_ids = seq.ple_state.ids;
    let verify_len = plan.policy_gpu_t.unwrap_or(block_len);
    let pre_len = if st.adaptive_draft && conf_gate_enabled() && plan.policy_gpu_t.is_none() {
        seq.adapt.as_ref().map_or(verify_len, |ad| {
            let lo_k = c1_conf_min_k(ad.min_k);
            (1 + ad.optimal_k_c1(seq.pos)).clamp(1 + lo_k, verify_len)
        })
    } else {
        verify_len
    };
    let draft_inflight = seq.inflight_draft.is_some();

    // Ensure shared paged QSA KV pages cover `seq.pos .. seq.pos + verify_len`
    // BEFORE `prestage_step_inputs` / `execute_exact_trunk_step_positions*`.
    let alloc = match st
        .kv_pool
        .ensure_writable_range(slot as u32, seq.pos, verify_len)
    {
        Ok(a) => a,
        Err(e) => {
            let _ = drain_inflight_draft(st, seq);
            return Err(SchedulerError::Slot {
                slot,
                msg: format!("c1 kv_pool ensure_writable_range: {e}"),
            });
        }
    };
    for cow in &alloc.cow_copies {
        st.backend
            .copy_qsa_kv_page(cow.old_page, cow.new_page)
            .map_err(|e| {
                SchedulerError::Global(format!(
                    "c1 copy_qsa_kv_page {}->{}: {e}",
                    cow.old_page, cow.new_page
                ))
            })?;
    }
    if !alloc.table_updates.is_empty() {
        st.backend
            .update_page_table_entries(slot, &alloc.table_updates)
            .map_err(|e| {
                SchedulerError::Global(format!("c1 update_page_table_entries {slot}: {e}"))
            })?;
    }
    st.backend
        .set_active_slots(&[slot as u32])
        .map_err(|e| SchedulerError::Global(format!("c1 set_active_slots {slot}: {e}")))?;
    st.backend.set_spec_anchor_mode(true);

    let mut positions = [0u32; DF_BLOCK];
    for (t, pslot) in positions.iter_mut().enumerate().take(verify_len) {
        *pslot = (seq.pos + t) as u32;
    }
    scratch.batch_ids.clear();
    scratch.batch_ids.push(seq.last_tok as i64);
    let ple_prefaulted = st.backend.ple_prefaulted();
    let use_ple_madvise = !ple_prefaulted || seq.ple_evict_cooldown > 0;
    if draft_inflight {
        let t_c1_aple = std::time::Instant::now();
        if use_ple_madvise {
            st.ple_gatherer
                .prefetch_tokens(&seq.ple_state, &scratch.batch_ids[..1]);
        }
        let host_ple = st
            .backend
            .host_ple_e_mut_slice(ple_emb)
            .map_err(|e| SchedulerError::Global(format!("host_ple_e anchor step {step_num}: {e}")))?;
        let t_ple0 = std::time::Instant::now();
        st.ple_gatherer
            .gather_tokens_bf16_serial(&mut seq.ple_state, &scratch.batch_ids[..1], host_ple);
        let aple_us = t_ple0.elapsed().as_micros();
        if ple_prefaulted && !use_ple_madvise && aple_us > 500 {
            st.signal_ple_keeper();
            if aple_us > 4_000 {
                seq.ple_evict_cooldown = 2;
            }
        }
        if scratch.timing.enabled {
            scratch.timing.c1_aple_ms += t_c1_aple.elapsed().as_secs_f64() * 1e3;
        }
        let t_c1_pre = std::time::Instant::now();
        st.backend
            .prestage_step_inputs(ctrl, &positions[..pre_len], true)
            .map_err(|e| SchedulerError::Global(format!("prestage step {step_num}: {e}")))?;
        if scratch.timing.enabled {
            scratch.timing.c1_prestage_ms += t_c1_pre.elapsed().as_secs_f64() * 1e3;
        }
    }
    let mut c1_draft_confs: Option<[f32; 7]> = None;
    if seq.inflight_draft.take().is_some() {
        let t_c1_dw = std::time::Instant::now();
        let draft = st.runners[slot]
            .finish_draft_7_tokens()
            .map_err(|e| SchedulerError::Global(format!("draft step {step_num} slot {slot}: {e}")))?;
        if scratch.timing.enabled {
            scratch.timing.c1_draft_wait_ms += t_c1_dw.elapsed().as_secs_f64() * 1e3;
        }
        seq.c1_block.clear();
        seq.c1_block.push(seq.last_tok);
        seq.c1_block.extend_from_slice(&draft);
        seq.c1_block.truncate(block_len);
        if let Some(t) = plan.policy_gpu_t {
            block_len = t;
            seq.c1_block.truncate(block_len);
        } else if st.adaptive_draft && conf_gate_enabled() {
            let confs = st.runners[slot].last_draft_conf();
            c1_draft_confs = Some(confs);
            let raw_min_k = seq.adapt.as_ref().map_or(ADAPT_MIN_K, |ad| ad.min_k);
            let min_k = c1_conf_min_k(raw_min_k);
            let gamma = conf_gate_gamma_override().unwrap_or_else(|| {
                seq.adapt
                    .as_ref()
                    .map_or(0.90, |ad| ad.calibrated_gamma(0.90))
            });
            let k_opt = optimal_k_from_conf_c1(&confs, k_draft, min_k, seq.pos, gamma);
            let new_block_len = (1 + k_opt).clamp(1 + min_k, block_len);
            block_len = new_block_len;
            seq.c1_block.truncate(block_len);
            if draft_inflight && block_len != pre_len {
                // Clear prestaged control/positions only when actual width
                // diverges from predicted `pre_len`.
                st.backend
                    .prestage_step_inputs(ctrl, &[], false)
                    .map_err(|e| {
                        SchedulerError::Global(format!("conf-gate reset prestage step {step_num}: {e}"))
                    })?;
            }
        }
    }
    seq.drafted += (block_len - 1) as u64;
    for &tok in &seq.c1_block[1..] {
        scratch.batch_ids.push(tok as i64);
    }

    let ple_gather_start = usize::from(draft_inflight);
    let ple_tail_len = block_len - ple_gather_start;
    if ple_tail_len > 0 {
        let t_c1_tple = std::time::Instant::now();
        let tail_ids = &scratch.batch_ids[ple_gather_start..block_len];
        let host_ple = st
            .backend
            .host_ple_e_mut_slice(block_len * ple_emb)
            .map_err(|e| SchedulerError::Global(format!("host_ple_e tail step {step_num}: {e}")))?;
        let tail_dst = &mut host_ple[ple_gather_start * ple_emb..block_len * ple_emb];
        let use_tail_madvise = !ple_prefaulted || seq.ple_evict_cooldown > 0;
        if use_tail_madvise {
            seq.ple_evict_cooldown = seq.ple_evict_cooldown.saturating_sub(1);
            st.ple_gatherer.prefetch_tokens(&seq.ple_state, tail_ids);
            if ple_tail_len >= 2 {
                st.ple_gatherer
                    .gather_tokens_bf16_bounded(&mut seq.ple_state, tail_ids, tail_dst, 8);
            } else {
                st.ple_gatherer
                    .gather_tokens_bf16_serial(&mut seq.ple_state, tail_ids, tail_dst);
            }
            if ple_prefaulted && t_c1_tple.elapsed().as_micros() > 4_000 {
                st.signal_ple_keeper();
            }
        } else {
            let t_ple = std::time::Instant::now();
            st.ple_gatherer
                .gather_tokens_bf16_serial(&mut seq.ple_state, tail_ids, tail_dst);
            let tple_us = t_ple.elapsed().as_micros();
            if tple_us > 500 {
                st.signal_ple_keeper();
                if tple_us > 4_000 {
                    seq.ple_evict_cooldown = 2;
                }
            }
        }
        if scratch.timing.enabled {
            scratch.timing.c1_tple_ms += t_c1_tple.elapsed().as_secs_f64() * 1e3;
        }
    }

    let mut async_ingest_fired = false;
    let ingest_done_ev_opt = if st.backend.spec_ingest_overlap_enabled() {
        st.backend.ingest_done_event_handle()
    } else {
        None
    };

    let out = {
        let arow_view: Option<&[u16]> = if !used_suffix && !used_series && !used_plain {
            Some(unsafe {
                std::slice::from_raw_parts(st.arow_pinned.as_ptr() as *const u16, DF_HIDDEN)
            })
        } else {
            None
        };
        let mut refs_stack: [&[u16]; DF_BLOCK] = [&[]; DF_BLOCK];
        if let Some(plane) = st.embd_plane.filter(|_| st.plane_ok) {
            for (t, &tok) in seq.c1_block.iter().enumerate() {
                if t == 0
                    && let Some(arow_s) = arow_view
                {
                    refs_stack[t] = arow_s;
                } else {
                    if (tok as usize) >= st.embd_vocab {
                        return Err(SchedulerError::Slot {
                            slot,
                            msg: format!(
                                "verify block token {tok} out of embedding vocab {}",
                                st.embd_vocab
                            ),
                        });
                    }
                    let byte_off = tok as usize * st.cfg.hidden_size * 2;
                    refs_stack[t] = unsafe {
                        std::slice::from_raw_parts(
                            plane.as_ptr().add(byte_off).cast::<u16>(),
                            st.cfg.hidden_size,
                        )
                    };
                }
            }
        } else {
            for (t, &tok) in seq.c1_block.iter().enumerate() {
                if t > 0 || arow_view.is_none() {
                    st.lookup
                        .embed_token_bf16(st.rad, tok, &mut scratch.vrows[t])
                        .map_err(|e| SchedulerError::Slot {
                            slot,
                            msg: format!("verify embed: {e}"),
                        })?;
                }
            }
            for t in 0..block_len {
                refs_stack[t] = if t == 0
                    && let Some(arow_s) = arow_view
                {
                    arow_s
                } else {
                    scratch.vrows[t].as_slice()
                };
            }
        }

        let c1_aql_before = st.backend.exact_aql_tape_replays();
        let t_c1_tr = std::time::Instant::now();
        let verify_res = if let Some(ingest_done_ev) = ingest_done_ev_opt {
            let runner = &mut st.runners[slot];
            let taps_dev = st.taps_dev;
            let mut on_taps_ready =
                |aux_st: *mut std::ffi::c_void, tap_ev: *mut std::ffi::c_void| {
                    runner
                        .ingest_fc_kv_async(taps_dev, block_len, aux_st, tap_ev, ingest_done_ev)
                        .map_err(|e| {
                            ferrite_runtime::gfx1201_backend::RuntimeError::Backend(format!(
                                "dflash2 ingest_fc_kv_async: {e}"
                            ))
                        })?;
                    async_ingest_fired = true;
                    Ok(())
                };
            st.backend.execute_exact_trunk_step_positions_with_tap_hook(
                ctrl,
                &refs_stack[..block_len],
                &scratch.batch_ids,
                &positions[..block_len],
                Some(PleSeam::GpuHostPinned),
                Some(&mut on_taps_ready),
            )
        } else {
            st.backend.execute_exact_trunk_step_positions(
                ctrl,
                &refs_stack[..block_len],
                &scratch.batch_ids,
                &positions[..block_len],
                Some(PleSeam::GpuHostPinned),
            )
        };
        if scratch.timing.enabled {
            scratch.timing.c1_trunk_ms += t_c1_tr.elapsed().as_secs_f64() * 1e3;
            scratch.timing.c1_steps += 1;
            scratch.timing.c1_sum_t += block_len as u64;
            if st.backend.exact_aql_tape_replays() > c1_aql_before {
                scratch.timing.c1_aql_hits += 1;
            }
        }
        match verify_res {
            Ok(out) => out,
            Err(e) => {
                if async_ingest_fired
                    && let Some(ingest_done_ev) = ingest_done_ev_opt
                {
                    let _ = st.runners[slot].commit_ingested_kv(0, seq.pos, ingest_done_ev);
                }
                return Err(SchedulerError::Global(format!(
                    "verify step {step_num} slot {slot}: {e}"
                )));
            }
        }
    };

    if step_num == 1 {
        seq.committed.push(seq.last_tok);
    }
    let budget = seq.serve_max.saturating_sub(seq.generated);
    let repeat_cycle = if loop_guard_enabled() {
        detect_verbatim_repeat_cycle(&seq.committed)
    } else {
        None
    };
    let inter_turn_bans = if inter_turn_loop_guard_enabled() {
        detect_inter_turn_copy_bans(
            &seq.committed,
            &seq.recent_asst_turns,
            seq.prev_already_looped,
            seq.in_think,
            st.think_close_id,
            st.tool_call_open_id,
            st.tool_call_close_id,
        )
    } else {
        InterTurnBans::default()
    };
    let backend_ref = &st.backend;
    let tok_ref = &st.tok;
    let (k_acc, n_commit, force_stop) = verify_sequence_block_with_inter_turn(
        &seq.c1_block,
        &out,
        0,
        seq.use_sampling,
        &seq.params,
        seq.track_seen,
        &mut seq.seen_tokens,
        &mut seq.rng_state,
        st.think_open_id,
        st.think_close_id,
        st.tool_call_open_id,
        st.tool_call_close_id,
        seq.in_think,
        seq.think_tokens,
        budget,
        repeat_cycle,
        &seq.committed,
        &seq.recent_asst_turns,
        seq.prev_already_looped,
        inter_turn_bans,
        &mut seq.loop_breaks,
        &mut seq.inter_turn_breaks,
        |row, buf| backend_ref.lm_head_topk_from_last_step_into(row, 64, buf),
        |tid| tok_ref.token_text(tid),
        &mut scratch.cands_buf,
        &mut scratch.dist_buf,
        &mut scratch.step_emitted[0],
    );
    if force_stop {
        seq.eos = true;
        seq.loop_stopped = true;
    }
    seq.accepted += k_acc as u64;
    if let Some(ad) = seq.adapt.as_mut() {
        ad.observe_with_confs(
            block_len.saturating_sub(1),
            k_acc,
            c1_draft_confs.as_ref().map(|a| a.as_slice()),
        );
    }

    let t_c1_rest = std::time::Instant::now();
    if let Err(e) = st
        .backend
        .restore_spec_state_slots(&[slot as u32], &[n_commit], block_len)
    {
        if async_ingest_fired
            && let Some(ingest_done_ev) = ingest_done_ev_opt
        {
            let _ = st.runners[slot].commit_ingested_kv(0, seq.pos, ingest_done_ev);
        }
        return Err(SchedulerError::Global(format!(
            "restore step {step_num} slot {slot}: {e}"
        )));
    }
    if scratch.timing.enabled {
        scratch.timing.c1_restore_ms += t_c1_rest.elapsed().as_secs_f64() * 1e3;
    }

    let last_idx = n_commit.saturating_sub(1);
    seq.ple_state.ids = if last_idx >= 1 {
        [
            seq.c1_block[last_idx] as i64,
            seq.c1_block[last_idx - 1] as i64,
        ]
    } else {
        [seq.c1_block[0] as i64, pre_ids[0]]
    };

    st.kv_pool
        .set_committed_len(slot as u32, seq.pos + n_commit, false)
        .map_err(|e| SchedulerError::Slot {
            slot,
            msg: format!("c1 set_committed_len: {e}"),
        })?;

    let t_c1_ing = std::time::Instant::now();
    if n_commit > 0 {
        if async_ingest_fired
            && let Some(ingest_done_ev) = ingest_done_ev_opt
        {
            st.runners[slot]
                .commit_ingested_kv(n_commit, seq.pos + n_commit, ingest_done_ev)
                .map_err(|e| {
                    SchedulerError::Global(format!("commit_ingested_kv step {step_num}: {e}"))
                })?;
        } else {
            st.runners[slot]
                .ingest_context_taps(st.taps_dev, n_commit, seq.pos + n_commit)
                .map_err(|e| {
                    SchedulerError::Global(format!("ingest step {step_num} slot {slot}: {e}"))
                })?;
        }
    } else if async_ingest_fired
        && let Some(ingest_done_ev) = ingest_done_ev_opt
    {
        st.runners[slot]
            .commit_ingested_kv(0, seq.pos, ingest_done_ev)
            .map_err(|e| {
                SchedulerError::Global(format!("commit_ingested_kv sync step {step_num}: {e}"))
            })?;
    }
    if scratch.timing.enabled {
        scratch.timing.c1_ingest_ms += t_c1_ing.elapsed().as_secs_f64() * 1e3;
    }

    scratch.to_send.clear();
    for &tok in &scratch.step_emitted[0] {
        seq.generated += 1;
        seq.last_tok = tok;
        seq.committed.push(tok);
        let _ = Dflash2Runner::note_context_token_slot(&mut st.runners, slot, tok);
        if let Some(sd) = st.suffix_drafters[slot].as_mut() {
            sd.append(&[tok]);
        }
        scratch.to_send.push(tok);
        if is_stop_token_id(st.tok.eos(), st.tok.eot(), st.tok.token_text(tok), tok) {
            seq.eos = true;
            break;
        }
        advance_think_state(
            tok,
            st.think_open_id,
            st.think_close_id,
            &mut seq.in_think,
            &mut seq.think_tokens,
        );
    }
    seq.pos += n_commit;
    if let (Some(pol), Some(t0)) = (seq.policy.as_mut(), step_t0) {
        let step_ms = t0.elapsed().as_secs_f64() * 1e3;
        let used_lookup = used_suffix || used_series;
        pol.observe(used_lookup, block_len, k_acc, lookup_match, step_ms);
        pol.observe_round(
            !used_plain,
            !used_plain && !used_lookup,
            block_len,
            n_commit,
            step_ms,
        );
    }
    seq.c1_block.clear();

    // Before launching next-step `inflight_draft` on C=1, check whether a new
    // request can actually be admitted into a free slot or a prefill slot is
    // waiting; if so, skip the speculative launch so the scheduler admits/prefills
    // immediately on the next tick.
    drain_incoming_requests(req_rx, pending_queue, channel_closed);
    let can_admit_pending = !pending_queue.is_empty() && st.max_seqs > 1;
    let can_spec_launch = !seq.eos
        && seq.generated < seq.serve_max
        && !has_prefill_slot
        && !can_admit_pending
        && !STOPPING.load(Ordering::Relaxed);
    if can_spec_launch {
        seq.next_draft = Some(prepare_next_draft_slot(
            st,
            seq,
            step_num + 1,
            &mut scratch.suffix_buf,
            &mut scratch.series_buf,
        )?);
    }

    let reply_ok = seq.reply_tx.send_batch(&scratch.to_send).is_ok();
    if !reply_ok {
        seq.cancelled = true;
        drain_inflight_draft(st, seq)?;
    }

    let stopping = STOPPING.load(Ordering::Relaxed);
    let done = seq.eos || seq.cancelled || stopping || seq.generated >= seq.serve_max;
    if done {
        scratch.timing.flush_c1(slot);
        if seq.inflight_draft.is_some() {
            drain_inflight_draft(st, seq)?;
        }
        let stop_override = stopping.then_some("shutdown");
        retire_slot(st, slots, slot, stop_override)?;
    }
    Ok(())
}

/// Launch a `C = 2..=4` batched draft asynchronously on GPU (handling strong
/// SuffixDrafter/series hits first, skipping GPU launch if all slots hit).
fn prepare_next_batch_draft(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    active_slots: &[usize],
    block_len: usize,
    scratch: &mut ServeScratch,
) -> Result<PendingBatchDraftPlan, SchedulerError> {
    use ferrite_runtime::dflash2_runner::{Dflash2Runner, DF_BLOCK, DF_HIDDEN};
    let c = active_slots.len();
    let k_draft = block_len - 1;
    let mut used_lookup = [false; MAX_SERVE_SEQS];
    if st.suffix_enabled || st.policy_enabled {
        let tok_ref = &st.tok;
        let tok_bytes = |t: u32| -> Option<&str> { tok_ref.token_text(t) };
        let tok_piece = |s: &str| -> Option<u32> {
            let ids = tok_ref.encode(s);
            if ids.len() == 1 { Some(ids[0]) } else { None }
        };
        for (bi, &s) in active_slots.iter().enumerate() {
            let suppress = slots[s].as_ref().is_some_and(|sq| {
                (loop_guard_enabled() && detect_verbatim_repeat_cycle(&sq.committed).is_some())
                    || should_suppress_inter_turn_lookup(
                        &sq.committed,
                        &sq.recent_asst_turns,
                        sq.prev_already_looped,
                    )
            });
            if !suppress && let Some(sd) = st.suffix_drafters[s].as_mut() {
                let seq = slots[s].as_mut().expect("active slot");
                let (k_lu, m_lu, from_series) = lookup_series_first(
                    sd,
                    seq.generated,
                    k_draft,
                    &mut scratch.suffix_buf,
                    &mut scratch.series_buf,
                    &tok_bytes,
                    &tok_piece,
                );
                if k_lu >= k_draft && (from_series || m_lu >= 5) {
                    scratch.blocks[bi].clear();
                    scratch.blocks[bi].push(seq.last_tok);
                    scratch.blocks[bi].extend_from_slice(&scratch.suffix_buf[..k_draft]);
                    used_lookup[bi] = true;
                    if from_series {
                        seq.series_hits += 1;
                    } else {
                        seq.suffix_hits += 1;
                    }
                }
            }
        }
    }

    let mut anchors = Vec::with_capacity(c);
    let mut pos_starts = Vec::with_capacity(c);
    if !used_lookup[..c].iter().all(|&u| u) {
        let mut ebuf_ptrs: Vec<u64> = Vec::with_capacity(c);
        let arow_base = st.arow_pinned.as_mut_ptr() as *mut u16;
        for (bi, &s) in active_slots.iter().enumerate() {
            let seq = slots[s].as_mut().expect("active slot");
            let last_tok = seq.last_tok;
            let arow = unsafe {
                std::slice::from_raw_parts_mut(arow_base.add(bi * DF_HIDDEN), DF_HIDDEN)
            };
            if let Some(plane) = st
                .embd_plane
                .filter(|_| st.plane_ok && (last_tok as usize) < st.embd_vocab)
            {
                let byte_off = last_tok as usize * DF_HIDDEN * 2;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        plane.as_ptr().add(byte_off),
                        arow.as_mut_ptr().cast::<u8>(),
                        DF_HIDDEN * 2,
                    );
                }
            } else {
                st.lookup
                    .embed_token_bf16(st.rad, last_tok, arow)
                    .map_err(|e| SchedulerError::Slot {
                        slot: s,
                        msg: format!("batch embed anchor {last_tok}: {e}"),
                    })?;
            }
            let blk = st.runners[s].scratch().blk;
            let src_ptr = unsafe {
                (st.arow_pinned.as_ptr() as *const u8).add(bi * DF_HIDDEN * 2)
                    as *const std::os::raw::c_void
            };
            st.rt
                .memcpy_htod_async(
                    blk as *mut std::os::raw::c_void,
                    src_ptr,
                    DF_HIDDEN * 2,
                    st.backend.stream_handle(),
                )
                .map_err(|e| {
                    SchedulerError::Global(format!("batch anchor emb h2d slot {s}: {e}"))
                })?;
            if !seq.mask_uploaded {
                st.rt
                    .memcpy_htod_async(
                        (blk + (DF_HIDDEN * 2) as u64) as *mut std::os::raw::c_void,
                        st.mask_block.as_ptr(),
                        (DF_BLOCK - 1) * DF_HIDDEN * 2,
                        st.backend.stream_handle(),
                    )
                    .map_err(|e| {
                        SchedulerError::Global(format!("batch mask emb h2d slot {s}: {e}"))
                    })?;
                seq.mask_uploaded = true;
            }
            ebuf_ptrs.push(blk);
            pos_starts.push(seq.pos);
            anchors.push(last_tok);
        }
        Dflash2Runner::launch_draft_k_tokens_batch_with_anchors_slots_async(
            &mut st.runners,
            active_slots,
            &ebuf_ptrs,
            &pos_starts,
            &anchors,
            k_draft,
        )
        .map_err(|e| SchedulerError::Global(format!("batch draft async C={c}: {e}")))?;
    } else {
        for &s in active_slots {
            let seq = slots[s].as_ref().expect("active slot");
            anchors.push(seq.last_tok);
            pos_starts.push(seq.pos);
        }
    }

    Ok(PendingBatchDraftPlan {
        active_slots: active_slots.to_vec(),
        anchors,
        pos_starts,
        block_len,
        used_lookup,
    })
}

/// Choose uniform per-sequence verify block width (`4..=8`) for `C = 2..=4`.
fn choose_batch_block_len(
    st: &ServeState,
    slots: &[Option<ActiveSeq>],
    active_slots: &[usize],
) -> usize {
    use ferrite_runtime::dflash2_runner::DF_BLOCK;
    if !st.adaptive_draft {
        return DF_BLOCK;
    }
    let mode = batch_adapt_mode();
    if mode == BatchAdaptMode::Mle {
        let mut p_hats = [0.6f64; 4];
        let mut n = 0usize;
        let mut min_k = ADAPT_MIN_K;
        for &s in active_slots {
            if let Some(ad) = slots[s].as_ref().and_then(|seq| seq.adapt.as_ref()) {
                if n < p_hats.len() {
                    p_hats[n] = ad.p_hat();
                    min_k = ad.min_k;
                    n += 1;
                }
            }
        }
        if n == 0 {
            return DF_BLOCK;
        }
        if batch_conf_gate_enabled() {
            let c = active_slots.len();
            let mean_p = p_hats[..n].iter().sum::<f64>() / n as f64;
            // Draft within a single 16-row Stage-B tile (`C * k <= 16`) so
            // `step_decode_batch` can gate the `T = 16 -> 20` trunk M-tile
            // cliff per-step from exact selector softmax confidences.
            let k_cap = match c {
                2 => if mean_p < 0.35 { 4 } else { ADAPT_MAX_K },
                3 => if mean_p < 0.35 { 3 } else { 5 },
                _ => if mean_p < 0.40 { 3 } else { 4 },
            };
            return (1 + k_cap.max(min_k)).clamp(4, DF_BLOCK);
        }
        let k = optimal_k_batch(&p_hats[..n], active_slots.len(), min_k);
        return (1 + k).clamp(4, DF_BLOCK);
    }
    let mut vals: Vec<usize> = active_slots
        .iter()
        .filter_map(|&s| slots[s].as_ref().and_then(|seq| seq.adapt.as_ref()))
        .map(|ad| 1 + ad.next_k())
        .collect();
    if vals.is_empty() {
        return DF_BLOCK;
    }
    vals.sort_unstable();
    let picked = match mode {
        BatchAdaptMode::Max => vals[vals.len() - 1],
        BatchAdaptMode::Median => vals[vals.len() / 2],
        BatchAdaptMode::Mean => (vals.iter().sum::<usize>() + vals.len() / 2) / vals.len(),
        BatchAdaptMode::Min | BatchAdaptMode::Mle => vals[0],
    };
    picked.clamp(4, DF_BLOCK)
}

/// Lockstep `C = 2..=4` continuous-batching speculative decode step:
/// Pipelined async batched DFlash2 draft (overlapped with HTTP SSE streaming,
/// anchor PLE gathering, and QSA/control prestaging) + ONE trunk verify launch
/// + independent per-slot verification + ONE batched spec rollback + ONE
/// batched DFlash2 tap ingest.
#[allow(clippy::too_many_arguments)]
fn step_decode_batch(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    active_slots: &[usize],
    has_prefill_slot: bool,
    req_rx: &mpsc::Receiver<(Vec<u32>, SamplingParams, SeqReplyTx)>,
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
    channel_closed: &mut bool,
    scratch: &mut ServeScratch,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::{Dflash2Runner, DF_BLOCK};

    let stopping = STOPPING.load(Ordering::Relaxed);
    let mut cancelled_any = false;
    for &s in active_slots {
        if let Some(seq) = slots[s].as_mut()
            && (stopping || seq.reply_tx.is_cancelled())
        {
            drain_pending_batch_draft(st, scratch)?;
            if seq.reply_tx.is_cancelled() {
                seq.cancelled = true;
            }
            drain_inflight_draft(st, seq)?;
            retire_slot(st, slots, s, stopping.then_some("shutdown"))?;
            cancelled_any = true;
        }
    }
    if stopping || cancelled_any {
        return Ok(());
    }

    if !st.backend.ple_prefaulted()
        && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
    {
        st.backend.set_ple_prefaulted(true);
    }

    let c = active_slots.len();
    debug_assert!((2..=MAX_SERVE_SEQS).contains(&c));

    // Drain any leftover C=1 inflight drafts first.
    for &s in active_slots {
        if let Some(seq) = slots[s].as_mut() {
            drain_inflight_draft(st, seq)?;
            seq.max_c_seen = seq.max_c_seen.max(c);
        }
    }

    let desired_block_len = choose_batch_block_len(st, slots, active_slots);
    let plan_matches = scratch.pending_batch_draft.as_ref().is_some_and(|p| {
        p.active_slots.as_slice() == active_slots
            && p.anchors
                .iter()
                .zip(p.pos_starts.iter())
                .zip(active_slots.iter())
                .all(|((&a, &pos), &s)| {
                    slots[s]
                        .as_ref()
                        .is_some_and(|seq| seq.last_tok == a && seq.pos == pos)
                })
    });
    let t_b_dl = std::time::Instant::now();
    let plan = if plan_matches {
        scratch.pending_batch_draft.take().unwrap()
    } else {
        drain_pending_batch_draft(st, scratch)?;
        prepare_next_batch_draft(st, slots, active_slots, desired_block_len, scratch)?
    };
    if scratch.timing.enabled {
        scratch.timing.b_draft_launch_ms += t_b_dl.elapsed().as_secs_f64() * 1e3;
    }
    let mut block_len = plan.block_len;
    let mut k_draft = block_len - 1;
    let used_lookup = plan.used_lookup;
    let gpu_draft_inflight = Dflash2Runner::has_pending_batch_draft(&st.runners);

    let any_sampling = active_slots
        .iter()
        .any(|&s| slots[s].as_ref().is_some_and(|seq| seq.use_sampling));
    st.backend.set_lm_topk_gpu(any_sampling);
    st.backend
        .set_lm_head_screened(!any_sampling && st.greedy_screened);

    // Ensure shared paged QSA KV pages for ALL active slots BEFORE staging or trunk launch.
    let t_b_kv = std::time::Instant::now();
    for &s in active_slots {
        let pos = slots[s].as_ref().expect("active slot").pos;
        let alloc = match st.kv_pool.ensure_writable_range(s as u32, pos, block_len) {
            Ok(a) => a,
            Err(e) => {
                if gpu_draft_inflight {
                    let _ = Dflash2Runner::finish_draft_7_tokens_batch(&mut st.runners);
                }
                return Err(SchedulerError::Slot {
                    slot: s,
                    msg: format!("batch kv_pool ensure_writable_range: {e}"),
                });
            }
        };
        for cow in &alloc.cow_copies {
            st.backend
                .copy_qsa_kv_page(cow.old_page, cow.new_page)
                .map_err(|e| {
                    SchedulerError::Global(format!(
                        "batch copy_qsa_kv_page {}->{}: {e}",
                        cow.old_page, cow.new_page
                    ))
                })?;
        }
        if !alloc.table_updates.is_empty() {
            st.backend
                .update_page_table_entries(s, &alloc.table_updates)
                .map_err(|e| {
                    SchedulerError::Global(format!(
                        "batch update_page_table_entries slot {s}: {e}"
                    ))
                })?;
        }
    }
    if scratch.timing.enabled {
        scratch.timing.b_kv_ms += t_b_kv.elapsed().as_secs_f64() * 1e3;
    }

    let mut total_rows = c * block_len;
    let ple_emb = ferrite_runtime::ple_exact::PLE_EMBED_DIM;
    let ple_prefaulted = st.backend.ple_prefaulted();
    let active_slots_u32: Vec<u32> = active_slots.iter().map(|&s| s as u32).collect();
    st.backend
        .set_active_slots(&active_slots_u32)
        .map_err(|e| {
            SchedulerError::Global(format!("batch set_active_slots {active_slots_u32:?}: {e}"))
        })?;
    st.backend.set_spec_anchor_mode(true);
    let ctrl = StepControlSlot::default();

    let use_batch_conf_gate =
        gpu_draft_inflight && st.adaptive_draft && batch_conf_gate_enabled() && block_len > 4;
    // Post-E11B/C: T=20 (block_len=5) is chosen on ~85% of C=4 steps, so
    // prestage `block_len` directly to avoid repacking/re-uploading 85% of the time.
    let pre_block_len = block_len;

    scratch.batch_positions.clear();
    let mut pre_ids = [[0i64; 2]; MAX_SERVE_SEQS];
    for (bi, &s) in active_slots.iter().enumerate() {
        let seq = slots[s].as_mut().expect("active slot");
        pre_ids[bi] = seq.ple_state.ids;
        for t in 0..pre_block_len {
            scratch.batch_positions.push((seq.pos + t) as u32);
        }
    }

    // Overlap CPU anchor PLE gather + QSA/control prestaging while the batched
    // GPU DFlash2 draft runs asynchronously on the device.
    let mut gathered_anchors = false;
    if gpu_draft_inflight {
        let t_b_aple = std::time::Instant::now();
        {
            // Issue `MADV_WILLNEED` across ALL active slots first if any slot
            // needs prefetching so NVMe reads run in parallel instead of serially.
            let mut any_madvise = !ple_prefaulted;
            for (bi, &s) in active_slots.iter().enumerate() {
                let seq = slots[s].as_ref().expect("active slot");
                if !ple_prefaulted || seq.ple_evict_cooldown > 0 {
                    any_madvise = true;
                    let anchor_id = [plan.anchors[bi] as i64];
                    st.ple_gatherer.prefetch_tokens(&seq.ple_state, &anchor_id);
                }
            }
            let host_ple = st
                .backend
                .host_ple_e_mut_slice((c * pre_block_len.max(block_len)) * ple_emb)
                .map_err(|e| SchedulerError::Global(format!("batch anchor host_ple_e C={c}: {e}")))?;
            for (bi, &s) in active_slots.iter().enumerate() {
                let seq = slots[s].as_mut().expect("active slot");
                let anchor_id = [plan.anchors[bi] as i64];
                let dst =
                    &mut host_ple[bi * pre_block_len * ple_emb..(bi * pre_block_len + 1) * ple_emb];
                st.ple_gatherer
                    .gather_tokens_bf16_serial(&mut seq.ple_state, &anchor_id, dst);
            }
            let aple_us = t_b_aple.elapsed().as_micros();
            if ple_prefaulted && !any_madvise && aple_us > 500 {
                st.signal_ple_keeper();
                if aple_us > 4_000 {
                    for &s in active_slots {
                        slots[s].as_mut().expect("active slot").ple_evict_cooldown = 2;
                    }
                }
            }
        }
        if scratch.timing.enabled {
            scratch.timing.b_aple_ms += t_b_aple.elapsed().as_secs_f64() * 1e3;
        }
        let t_b_pre = std::time::Instant::now();
        st.backend
            .prestage_step_inputs(ctrl, &scratch.batch_positions, true)
            .map_err(|e| SchedulerError::Global(format!("batch prestage C={c}: {e}")))?;
        gathered_anchors = true;
        if scratch.timing.enabled {
            scratch.timing.b_prestage_ms += t_b_pre.elapsed().as_secs_f64() * 1e3;
        }

        let t_b_dw = std::time::Instant::now();
        let gpu_drafts = Dflash2Runner::finish_draft_7_tokens_batch(&mut st.runners)
            .map_err(|e| SchedulerError::Global(format!("batch draft finish C={c}: {e}")))?;
        if scratch.timing.enabled {
            scratch.timing.b_draft_wait_ms += t_b_dw.elapsed().as_secs_f64() * 1e3;
        }
        for bi in 0..c {
            if !used_lookup[bi] {
                scratch.blocks[bi].clear();
                scratch.blocks[bi].push(plan.anchors[bi]);
                scratch.blocks[bi].extend_from_slice(&gpu_drafts[bi][..k_draft]);
            }
        }
        if use_batch_conf_gate {
            let batch_confs = Dflash2Runner::last_batch_draft_conf(&st.runners);
            let min_k = active_slots
                .iter()
                .filter_map(|&s| slots[s].as_ref().and_then(|seq| seq.adapt.as_ref()))
                .map(|ad| ad.min_k)
                .min()
                .unwrap_or(ADAPT_MIN_K);
            let k_opt = optimal_k_from_conf_batch(
                &batch_confs[..c],
                &used_lookup[..c],
                c,
                k_draft,
                min_k,
                conf_gate_gamma(),
            );
            let new_block_len = (1 + k_opt).clamp(4, block_len);
            if new_block_len != block_len {
                block_len = new_block_len;
                k_draft = block_len - 1;
                total_rows = c * block_len;
                for bi in 0..c {
                    scratch.blocks[bi].truncate(block_len);
                }
            }
            if block_len != pre_block_len {
                let host_ple = st
                    .backend
                    .host_ple_e_mut_slice((c * block_len.max(pre_block_len)) * ple_emb)
                    .map_err(|e| {
                        SchedulerError::Global(format!("batch repack host_ple_e C={c}: {e}"))
                    })?;
                if block_len > pre_block_len {
                    for bi in (1..c).rev() {
                        let src = bi * pre_block_len * ple_emb;
                        let dst = bi * block_len * ple_emb;
                        host_ple.copy_within(src..src + ple_emb, dst);
                    }
                } else {
                    for bi in 1..c {
                        let src = bi * pre_block_len * ple_emb;
                        let dst = bi * block_len * ple_emb;
                        host_ple.copy_within(src..src + ple_emb, dst);
                    }
                }
                scratch.batch_positions.clear();
                for &s in active_slots {
                    let pos = slots[s].as_ref().expect("active slot").pos;
                    for t in 0..block_len {
                        scratch.batch_positions.push((pos + t) as u32);
                    }
                }
                st.backend
                    .prestage_step_inputs(ctrl, &[], false)
                    .map_err(|e| {
                        SchedulerError::Global(format!("batch conf-gate reset prestage C={c}: {e}"))
                    })?;
            }
        }
    }

    // Stage packed `[c * block_len]` BF16 embeddings first (validating vocab
    // bounds for every slot before mutating any slot's `steps`/`drafted`).
    let batch_refs: Vec<&[u16]> = if let Some(plane) = st.embd_plane.filter(|_| st.plane_ok) {
        let mut refs = Vec::with_capacity(total_rows);
        for (bi, &s) in active_slots.iter().enumerate() {
            for &tok in &scratch.blocks[bi] {
                if (tok as usize) >= st.embd_vocab {
                    return Err(SchedulerError::Slot {
                        slot: s,
                        msg: format!(
                            "batch verify token {tok} out of embedding vocab {}",
                            st.embd_vocab
                        ),
                    });
                }
                let byte_off = tok as usize * st.cfg.hidden_size * 2;
                refs.push(unsafe {
                    std::slice::from_raw_parts(
                        plane.as_ptr().add(byte_off).cast::<u16>(),
                        st.cfg.hidden_size,
                    )
                });
            }
        }
        refs
    } else {
        let mut row_idx = 0usize;
        for (bi, &s) in active_slots.iter().enumerate() {
            for &tok in &scratch.blocks[bi] {
                st.lookup
                    .embed_token_bf16(st.rad, tok, &mut scratch.vrows[row_idx])
                    .map_err(|e| SchedulerError::Slot {
                        slot: s,
                        msg: format!("batch verify embed {tok}: {e}"),
                    })?;
                row_idx += 1;
            }
        }
        scratch.vrows[..total_rows]
            .iter()
            .map(|r| r.as_slice())
            .collect()
    };

    scratch.batch_ids.clear();
    for (bi, &s) in active_slots.iter().enumerate() {
        let seq = slots[s].as_mut().expect("active slot");
        seq.steps += 1;
        seq.drafted += k_draft as u64;
        for t in 0..block_len {
            scratch.batch_ids.push(scratch.blocks[bi][t] as i64);
        }
    }

    let t_b_tple = std::time::Instant::now();
    {
        let start_row = usize::from(gathered_anchors);
        let tail_len = block_len - start_row;
        if tail_len > 0 {
            // Prefetch ALL active slots' tail PLE rows together BEFORE gathering
            // so any cold NVMe reads overlap across all `C` sequences.
            let mut any_madvise = !ple_prefaulted;
            for (bi, &s) in active_slots.iter().enumerate() {
                let seq = slots[s].as_ref().expect("active slot");
                if !ple_prefaulted || seq.ple_evict_cooldown > 0 {
                    any_madvise = true;
                    let row_ids = &scratch.batch_ids[bi * block_len + start_row..(bi + 1) * block_len];
                    st.ple_gatherer.prefetch_tokens(&seq.ple_state, row_ids);
                }
            }
            let host_ple = st
                .backend
                .host_ple_e_mut_slice(total_rows * ple_emb)
                .map_err(|e| SchedulerError::Global(format!("batch host_ple_e C={c}: {e}")))?;
            for (bi, &s) in active_slots.iter().enumerate() {
                let seq = slots[s].as_mut().expect("active slot");
                let row_ids = &scratch.batch_ids[bi * block_len + start_row..(bi + 1) * block_len];
                let row_dst = &mut host_ple
                    [(bi * block_len + start_row) * ple_emb..(bi + 1) * block_len * ple_emb];
                let use_madvise = !ple_prefaulted || seq.ple_evict_cooldown > 0;
                if use_madvise {
                    seq.ple_evict_cooldown = seq.ple_evict_cooldown.saturating_sub(1);
                    if tail_len >= 2 {
                        st.ple_gatherer
                            .gather_tokens_bf16_bounded(&mut seq.ple_state, row_ids, row_dst, 8);
                    } else {
                        st.ple_gatherer
                            .gather_tokens_bf16_serial(&mut seq.ple_state, row_ids, row_dst);
                    }
                } else {
                    st.ple_gatherer
                        .gather_tokens_bf16_serial(&mut seq.ple_state, row_ids, row_dst);
                }
            }
            let tple_us = t_b_tple.elapsed().as_micros();
            if ple_prefaulted {
                if !any_madvise && tple_us > 500 {
                    st.signal_ple_keeper();
                    if tple_us > 4_000 {
                        for &s in active_slots {
                            slots[s].as_mut().expect("active slot").ple_evict_cooldown = 2;
                        }
                    }
                } else if any_madvise && tple_us > 4_000 {
                    st.signal_ple_keeper();
                }
            }
        }
    }
    if scratch.timing.enabled {
        scratch.timing.b_tple_ms += t_b_tple.elapsed().as_secs_f64() * 1e3;
    }

    // ONE trunk verify launch for all `C` active sequences. When AQL mid-signal
    // overlap is enabled, Layer-35 completion triggers `ingest_fc_kv_batch_async`
    // on `aux_stream` while Layers 36..39 + `lm_head` finish on the AQL queue.
    let mut async_ingest_fired = false;
    let ingest_done_ev_opt = if st.backend.spec_ingest_overlap_enabled() {
        st.backend.ingest_done_event_handle()
    } else {
        None
    };
    let aql_before = st.backend.exact_aql_tape_replays();
    let hip_before = st.backend.exact_hip_graph_replays();
    let t_b_tr = std::time::Instant::now();
    let verify_res = if let Some(ingest_done_ev) = ingest_done_ev_opt {
        let runners_ref = &mut st.runners;
        let taps_dev = st.taps_dev;
        let mut on_taps_ready =
            |aux_st: *mut std::ffi::c_void, tap_ev: *mut std::ffi::c_void| {
                Dflash2Runner::ingest_fc_kv_batch_async(
                    runners_ref,
                    taps_dev,
                    total_rows,
                    aux_st,
                    tap_ev,
                    ingest_done_ev,
                )
                .map_err(|e| {
                    ferrite_runtime::gfx1201_backend::RuntimeError::Backend(format!(
                        "dflash2 ingest_fc_kv_batch_async C={c}: {e}"
                    ))
                })?;
                async_ingest_fired = true;
                Ok(())
            };
        st.backend.execute_exact_trunk_step_positions_with_tap_hook(
            ctrl,
            &batch_refs,
            &scratch.batch_ids,
            &scratch.batch_positions,
            Some(PleSeam::GpuHostPinned),
            Some(&mut on_taps_ready),
        )
    } else {
        st.backend.execute_exact_trunk_step_positions(
            ctrl,
            &batch_refs,
            &scratch.batch_ids,
            &scratch.batch_positions,
            Some(PleSeam::GpuHostPinned),
        )
    };
    if scratch.timing.enabled {
        scratch.timing.b_trunk_ms += t_b_tr.elapsed().as_secs_f64() * 1e3;
        scratch.timing.b_steps += 1;
        scratch.timing.b_sum_t += total_rows as u64;
        if st.backend.exact_aql_tape_replays() > aql_before {
            scratch.timing.b_aql_hits += 1;
        }
        if st.backend.exact_hip_graph_replays() > hip_before {
            scratch.timing.b_hip_hits += 1;
        }
    }
    let out = match verify_res {
        Ok(out) => out,
        Err(e) => {
            if async_ingest_fired
                && let Some(ingest_done_ev) = ingest_done_ev_opt
            {
                let zeros = [0usize; MAX_SERVE_SEQS];
                let _ = Dflash2Runner::commit_ingested_kv_batch_slots(
                    &mut st.runners,
                    active_slots,
                    block_len,
                    &zeros[..c],
                    &zeros[..c],
                    ingest_done_ev,
                );
            }
            return Err(SchedulerError::Global(format!("batch verify C={c}: {e}")));
        }
    };

    // Independent per-slot verification, PLE rewind, and paged KV commit.
    let t_b_ver = std::time::Instant::now();
    let mut n_commits: Vec<usize> = Vec::with_capacity(c);
    let mut pos_ends: Vec<usize> = Vec::with_capacity(c);
    for (bi, &s) in active_slots.iter().enumerate() {
        let seq = slots[s].as_mut().expect("active slot");
        if seq.steps == 1 {
            seq.committed.push(seq.last_tok);
        }
        let budget = seq.serve_max.saturating_sub(seq.generated);
        let repeat_cycle = if loop_guard_enabled() {
            detect_verbatim_repeat_cycle(&seq.committed)
        } else {
            None
        };
        let inter_turn_bans = if inter_turn_loop_guard_enabled() {
            detect_inter_turn_copy_bans(
                &seq.committed,
                &seq.recent_asst_turns,
                seq.prev_already_looped,
                seq.in_think,
                st.think_close_id,
                st.tool_call_open_id,
                st.tool_call_close_id,
            )
        } else {
            InterTurnBans::default()
        };
        let row_base = bi * block_len;
        let backend_ref = &st.backend;
        let tok_ref = &st.tok;
        let (k_acc, n_commit, force_stop) = verify_sequence_block_with_inter_turn(
            &scratch.blocks[bi],
            &out,
            row_base,
            seq.use_sampling,
            &seq.params,
            seq.track_seen,
            &mut seq.seen_tokens,
            &mut seq.rng_state,
            st.think_open_id,
            st.think_close_id,
            st.tool_call_open_id,
            st.tool_call_close_id,
            seq.in_think,
            seq.think_tokens,
            budget,
            repeat_cycle,
            &seq.committed,
            &seq.recent_asst_turns,
            seq.prev_already_looped,
            inter_turn_bans,
            &mut seq.loop_breaks,
            &mut seq.inter_turn_breaks,
            |row, buf| backend_ref.lm_head_topk_from_last_step_into(row, 64, buf),
            |tid| tok_ref.token_text(tid),
            &mut scratch.cands_buf,
            &mut scratch.dist_buf,
            &mut scratch.step_emitted[bi],
        );
        if force_stop {
            seq.eos = true;
            seq.loop_stopped = true;
        }
        seq.accepted += k_acc as u64;
        if let Some(ad) = seq.adapt.as_mut() {
            ad.observe(k_draft, k_acc);
        }
        let last_idx = n_commit.saturating_sub(1);
        seq.ple_state.ids = if last_idx >= 1 {
            [
                scratch.blocks[bi][last_idx] as i64,
                scratch.blocks[bi][last_idx - 1] as i64,
            ]
        } else {
            [scratch.blocks[bi][0] as i64, pre_ids[bi][0]]
        };
        st.kv_pool
            .set_committed_len(s as u32, seq.pos + n_commit, false)
            .map_err(|e| SchedulerError::Slot {
                slot: s,
                msg: format!("batch set_committed_len: {e}"),
            })?;
        n_commits.push(n_commit);
        pos_ends.push(seq.pos + n_commit);
    }

    if scratch.timing.enabled {
        scratch.timing.b_verify_ms += t_b_ver.elapsed().as_secs_f64() * 1e3;
    }

    // Batched speculative state rollback + batched DFlash2 context tap ingest.
    let t_b_res = std::time::Instant::now();
    if let Err(e) = st
        .backend
        .restore_spec_state_slots(&active_slots_u32, &n_commits, block_len)
    {
        if async_ingest_fired
            && let Some(ingest_done_ev) = ingest_done_ev_opt
        {
            let zeros = [0usize; MAX_SERVE_SEQS];
            let _ = Dflash2Runner::commit_ingested_kv_batch_slots(
                &mut st.runners,
                active_slots,
                block_len,
                &zeros[..c],
                &zeros[..c],
                ingest_done_ev,
            );
        }
        return Err(SchedulerError::Global(format!(
            "batch restore_spec_state_slots C={c}: {e}"
        )));
    }
    if scratch.timing.enabled {
        scratch.timing.b_restore_ms += t_b_res.elapsed().as_secs_f64() * 1e3;
    }
    let t_b_ing = std::time::Instant::now();
    if async_ingest_fired
        && let Some(ingest_done_ev) = ingest_done_ev_opt
    {
        Dflash2Runner::commit_ingested_kv_batch_slots(
            &mut st.runners,
            active_slots,
            block_len,
            &pos_ends,
            &n_commits,
            ingest_done_ev,
        )
        .map_err(|e| {
            SchedulerError::Global(format!("batch commit_ingested_kv_batch_slots C={c}: {e}"))
        })?;
    } else {
        Dflash2Runner::ingest_context_taps_batch_slots(
            &mut st.runners,
            active_slots,
            st.taps_dev,
            block_len,
            &pos_ends,
            &n_commits,
        )
        .map_err(|e| {
            SchedulerError::Global(format!("batch ingest_context_taps_batch_slots C={c}: {e}"))
        })?;
    }
    if scratch.timing.enabled {
        scratch.timing.b_ingest_ms += t_b_ing.elapsed().as_secs_f64() * 1e3;
    }

    // Update token states for all slots first, so next-step async batched draft
    // can launch on GPU BEFORE flushing SSE tokens across all `C` clients.
    let mut to_send_per_slot: [Vec<u32>; MAX_SERVE_SEQS] =
        std::array::from_fn(|_| Vec::with_capacity(DF_BLOCK));
    let mut any_finishing = false;
    for (bi, &s) in active_slots.iter().enumerate() {
        let seq = slots[s].as_mut().expect("active slot");
        for &tok in &scratch.step_emitted[bi] {
            seq.generated += 1;
            seq.last_tok = tok;
            seq.committed.push(tok);
            let _ = Dflash2Runner::note_context_token_slot(&mut st.runners, s, tok);
            if let Some(sd) = st.suffix_drafters[s].as_mut() {
                sd.append(&[tok]);
            }
            to_send_per_slot[bi].push(tok);
            if is_stop_token_id(st.tok.eos(), st.tok.eot(), st.tok.token_text(tok), tok) {
                seq.eos = true;
                break;
            }
            advance_think_state(
                tok,
                st.think_open_id,
                st.think_close_id,
                &mut seq.in_think,
                &mut seq.think_tokens,
            );
        }
        seq.pos += n_commits[bi];
        if seq.reply_tx.is_cancelled() {
            seq.cancelled = true;
        }
        if seq.eos || seq.cancelled || seq.generated >= seq.serve_max {
            any_finishing = true;
        }
    }

    drain_incoming_requests(req_rx, pending_queue, channel_closed);
    // Only suppress next-step async GPU drafting when a queued request can
    // actually be admitted into a free slot; when all slots are full, keep
    // pipelined async drafting running at 100% overlap with SSE flushing.
    let can_admit_pending = !pending_queue.is_empty() && slots.iter().any(|s| s.is_none());
    let can_spec_launch = !any_finishing
        && !has_prefill_slot
        && !can_admit_pending
        && !STOPPING.load(Ordering::Relaxed);
    if can_spec_launch {
        let next_block_len = choose_batch_block_len(st, slots, active_slots);
        scratch.pending_batch_draft = Some(prepare_next_batch_draft(
            st,
            slots,
            active_slots,
            next_block_len,
            scratch,
        )?);
    }

    let t_b_snd = std::time::Instant::now();
    let mut to_retire: Vec<usize> = Vec::new();
    for (bi, &s) in active_slots.iter().enumerate() {
        let seq = slots[s].as_mut().expect("active slot");
        if seq.reply_tx.send_batch(&to_send_per_slot[bi]).is_err() {
            seq.cancelled = true;
        }
        if seq.eos || seq.cancelled || seq.generated >= seq.serve_max {
            to_retire.push(s);
        }
    }
    if scratch.timing.enabled {
        scratch.timing.b_send_ms += t_b_snd.elapsed().as_secs_f64() * 1e3;
    }
    if !to_retire.is_empty() {
        scratch.timing.flush_batch();
        drain_pending_batch_draft(st, scratch)?;
        for s in to_retire {
            retire_slot(st, slots, s, None)?;
        }
    }
    Ok(())
}

/// Retire a completed/cancelled slot, emit its telemetry line, release its
/// paged KV pages (retaining prompts `> 2048` tokens in the VRAM cache LRU),
/// and reset its DFlash2 runner context state without disturbing sibling slots.
fn retire_slot(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    slot: usize,
    stop_override: Option<&str>,
) -> Result<(), SchedulerError> {
    use ferrite_runtime::dflash2_runner::Dflash2Runner;

    let Some(seq) = slots[slot].take() else {
        return Ok(());
    };
    let decode_secs = seq
        .decode_start
        .map_or(0.0, |t| t.elapsed().as_secs_f64());
    let decode_toks = seq.generated.saturating_sub(1);
    let accept_rate = if seq.drafted > 0 {
        100.0 * seq.accepted as f64 / seq.drafted as f64
    } else {
        0.0
    };
    let stop_reason = stop_override.unwrap_or(if seq.cancelled {
        "cancel"
    } else if seq.loop_stopped {
        "loop_guard"
    } else if seq.eos {
        "eos"
    } else {
        "budget"
    });
    let ram_swap_note = if seq.ram_load_ms > 0.0 {
        format!(" ram_load={:.0}ms", seq.ram_load_ms)
    } else {
        String::new()
    };
    let offload_note = if seq.offload_ms >= 1.0 {
        format!(" offload={:.0}ms", seq.offload_ms)
    } else {
        String::new()
    };
    let penalty_note = if has_active_penalties(&seq.params) {
        format!(
            " pp={:.2} fp={:.2}",
            seq.params.presence_penalty, seq.params.frequency_penalty
        )
    } else {
        String::new()
    };
    let loop_note = if seq.loop_breaks > 0 {
        if seq.inter_turn_breaks > 0 {
            format!(" loop_breaks={} it_breaks={}", seq.loop_breaks, seq.inter_turn_breaks)
        } else {
            format!(" loop_breaks={}", seq.loop_breaks)
        }
    } else {
        String::new()
    };
    eprintln!(
        "ferrited serve: prompt={} gen={} ttft={:.0}ms decode={:.1}tok/s accept={:.0}% \
         steps={} stop={} suffix={} series={} prefix_hit={}/{} ({}) temp={:.2} slot={} max_c={}{}{}{}{}",
        seq.prompt_ids.len(),
        seq.generated,
        seq.ttft.as_secs_f64() * 1000.0,
        decode_toks as f64 / decode_secs.max(1e-9),
        accept_rate,
        seq.steps,
        stop_reason,
        seq.suffix_hits,
        seq.series_hits,
        seq.hit_len,
        seq.prompt_ids.len(),
        seq.hit_kind,
        seq.params.temperature,
        slot,
        seq.max_c_seen,
        penalty_note,
        loop_note,
        ram_swap_note,
        offload_note,
    );

    let (finish_status, finish_detail): (u8, &str) = match stop_override {
        Some("shutdown") => (ferrite_api::protocol::FINISH_ERROR, "server shutting down"),
        Some(other) => (ferrite_api::protocol::FINISH_ERROR, other),
        None if seq.cancelled => (ferrite_api::protocol::FINISH_CANCELLED, "client cancelled"),
        None if seq.eos => (ferrite_api::protocol::FINISH_OK, ""),
        None => (ferrite_api::protocol::FINISH_LENGTH, ""),
    };
    seq.reply_tx.finish(finish_status, finish_detail);
    let retain_in_cache = stop_override.is_none() && !seq.loop_stopped;
    drop(seq.reply_tx);
    let _ = st.kv_pool.free_seq(slot as u32, retain_in_cache);
    let other_slots_active = slots.iter().any(|o| o.is_some());
    Dflash2Runner::reset_slot_context_state(&mut st.runners, slot, other_slots_active)
        .map_err(|e| SchedulerError::Global(format!("reset_slot_context_state retire {slot}: {e}")))?;
    if !other_slots_active && slot != 0 {
        Dflash2Runner::reset_slot_context_state(&mut st.runners, 0, false).map_err(|e| {
            SchedulerError::Global(format!("reset_slot_context_state idle slot 0: {e}"))
        })?;
    }
    Ok(())
}

/// Cleanly retire a single failed slot (non-fatal error) while keeping all
/// sibling active slots undisturbed.
fn retire_failed_slot(
    st: &mut ServeState,
    slots: &mut [Option<ActiveSeq>],
    slot: usize,
    reason: &str,
) {
    use ferrite_runtime::dflash2_runner::Dflash2Runner;

    if let Some(mut seq) = slots[slot].take() {
        if seq.inflight_draft.take().is_some() {
            let _ = st.runners[slot].finish_draft_7_tokens();
        }
        seq.reply_tx.finish(ferrite_api::protocol::FINISH_ERROR, reason);
        drop(seq.reply_tx);
    }
    let _ = st.kv_pool.free_seq(slot as u32, false);
    let other_slots_active = slots.iter().any(|o| o.is_some());
    let _ = Dflash2Runner::reset_slot_context_state(&mut st.runners, slot, other_slots_active);
    if !other_slots_active && slot != 0 {
        let _ = Dflash2Runner::reset_slot_context_state(&mut st.runners, 0, false);
    }
}

/// Wave 94 fail-stop: report `FINISH_ERROR` to all active and queued client
/// channels cleanly and exit with status 70 without running GPU teardown
/// destructors on a poisoned device context.
fn fail_stop_gpu_fault(
    slots: &mut [Option<ActiveSeq>],
    pending_queue: &mut std::collections::VecDeque<PendingRequest>,
) -> ! {
    for slot in slots.iter_mut() {
        if let Some(seq) = slot.take() {
            seq.reply_tx
                .finish(ferrite_api::protocol::FINISH_ERROR, "fatal GPU/AQL fault");
        }
    }
    while let Some(req) = pending_queue.pop_front() {
        req.reply_tx
            .finish(ferrite_api::protocol::FINISH_ERROR, "fatal GPU/AQL fault");
    }
    eprintln!(
        "ferrited serve: FATAL unrecoverable GPU/AQL fault — exiting with status 70 for clean supervisor restart"
    );
    std::process::exit(70);
}

/// Anti-starvation bound for shortest-remaining-prefill-first scheduling: the
/// oldest prefill slot wins once it has been skipped this many consecutive
/// scheduler chunks (then its skip counter resets when it is scheduled).
const SJF_STARVE_LIMIT: u32 = 8;

/// Pick the next `SeqPhase::Prefill` slot: fewest remaining prefill tokens
/// first (SJF), ties broken by arrival time `t0`. The oldest slot preempts SJF
/// after `SJF_STARVE_LIMIT` consecutive skips so large prefills never starve.
/// Candidates are `(slot, remaining_tokens, t0, sjf_skips)`. Pure: unit-tested.
fn choose_prefill_slot(cands: &[(usize, usize, std::time::Instant, u32)]) -> Option<usize> {
    let &(slot, _, _, _) = cands.iter().min_by_key(|&&(slot, rem, t0, skips)| {
        // Oldest slot key first when starved; otherwise shortest remaining first.
        if skips >= SJF_STARVE_LIMIT { (0u8, 0usize, t0, slot) } else { (1u8, rem, t0, slot) }
    })?;
    Some(slot)
}

/// Resolve zero-copy mmap `(codes, scale)` slices for `output.weight` from `.rad`.
fn resolve_lm_head_planes(
    rad: &'static ferrite_weights::RadContainer,
) -> (Option<&'static [u8]>, Option<&'static [u8]>) {
    let dir_count = rad.header().dir_count as usize;
    let Some(idx) = (0..dir_count).find(|&i| rad.get_str(rad.entry_raw(i).name) == "output.weight")
    else {
        return (None, None);
    };
    let e = rad.entry_raw(idx);
    let enc = rad.encoding_raw(e.enc);
    let mut codes = None;
    let mut scales = None;
    for p in 0..e.n_planes as usize {
        let role = ferrite_weights::rad::plane_role(&enc.plane[p]);
        let pr = rad.plane_raw(e.plane_first + p as u64);
        if let Ok(bytes) = rad.plane_bytes(pr) {
            if role == "codes" {
                codes = Some(bytes);
            } else if role == "scale" {
                scales = Some(bytes);
            }
        }
    }
    (codes, scales)
}

/// Dequantize one row `W_lm[vocab_id, 0..hidden]` of `output.weight` (AffineI8Bf16).
fn decode_lm_head_row(
    codes: &[u8],
    scales: &[u8],
    hidden: usize,
    vocab_id: u32,
) -> Option<Vec<f32>> {
    let groups = hidden / 128;
    let c_off = (vocab_id as usize).checked_mul(hidden)?;
    let s_off = (vocab_id as usize).checked_mul(groups * 2)?;
    if c_off + hidden > codes.len() || s_off + groups * 2 > scales.len() {
        return None;
    }
    let mut row = vec![0.0f32; hidden];
    for g in 0..groups {
        let sc = ferrite_weights::relayout::decode_bf16_to_f32(u16::from_le_bytes([
            scales[s_off + g * 2],
            scales[s_off + g * 2 + 1],
        ]));
        for j in 0..128 {
            row[g * 128 + j] = codes[c_off + g * 128 + j] as i8 as f32 * sc;
        }
    }
    Some(row)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn build_ttt_status_reply(
    st: &ServeState,
    ok: bool,
    http_status: u16,
    err: String,
) -> ferrite_api::protocol::TttReply {
    let s = st.backend.live_ttt_status();
    ferrite_api::protocol::TttReply {
        ok,
        enabled: s.enabled,
        active: s.active,
        aql_resident: s.aql_resident,
        http_status,
        rank: s.rank as u16,
        hidden: s.hidden as u32,
        vram_bytes: s.vram_bytes as u32,
        scaling: s.scaling,
        a_scale: s.a_scale,
        b_scale: s.b_scale,
        total_steps: s.total_steps,
        total_adaptations: s.total_adaptations,
        steps_run: 0,
        replay_count: st.ttt_replay.len() as u32,
        loss_before: s.last_loss_before.unwrap_or(0.0),
        loss_after: s.last_loss_after.unwrap_or(0.0),
        elapsed_ms: 0.0,
        matched_before: 0,
        matched_after: 0,
        target_tokens: 0,
        target_logit_before: 0.0,
        target_logit_after: 0.0,
        top1_logit_before: 0.0,
        top1_logit_after: 0.0,
        top1_before_id: 0,
        top1_after_id: 0,
        target_first_id: 0,
        save_path: s.save_path.unwrap_or_default(),
        error: err,
    }
}

/// Run an isolated exact 40-layer forward pass on idle slot 0 over `seq_tokens`,
/// evaluating `ExactFinalNorm` + (optional live FP8 LoRA) + `ExactLmHead` across
/// `seq_tokens[tail_start..]` (`1 <= k <= 24`). When `capture_resid_taps` is true,
/// also captures `[k, hidden]` `hc_x_bf16` right after `ExactQsaOutProj` on
/// `LIVE_TTT_RESID_LAYERS` (`[27, 31, 35, 39]`). Restores slot 0 cleanly on exit.
fn run_ttt_eval_pass(
    st: &mut ServeState,
    scratch: &mut ServeScratch,
    seq_tokens: &[u32],
    tail_start: usize,
    capture_resid_taps: bool,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<(u32, f32)>>, [Vec<Vec<f32>>; 4]), String> {
    use ferrite_runtime::dflash2_runner::Dflash2Runner;

    let total_len = seq_tokens.len();
    let tail_len = total_len.saturating_sub(tail_start);
    if total_len == 0 || tail_len == 0 {
        return Err("run_ttt_eval_pass requires non-empty seq_tokens and tail".into());
    }

    st.kv_pool
        .reset_seq(0, false)
        .map_err(|e| format!("ttt reset_seq: {e}"))?;
    st.backend
        .reset_decode_slot(0)
        .map_err(|e| format!("ttt reset_decode_slot: {e}"))?;
    Dflash2Runner::reset_slot_context_state(&mut st.runners, 0, false)
        .map_err(|e| format!("ttt reset_slot_context_state: {e}"))?;

    let alloc = st
        .kv_pool
        .ensure_writable_range(0, 0, total_len)
        .map_err(|e| format!("ttt kv alloc: {e}"))?;
    for cow in &alloc.cow_copies {
        st.backend
            .copy_qsa_kv_page(cow.old_page, cow.new_page)
            .map_err(|e| format!("ttt copy_qsa_kv_page: {e}"))?;
    }
    if !alloc.table_updates.is_empty() {
        st.backend
            .update_page_table_entries(0, &alloc.table_updates)
            .map_err(|e| format!("ttt update_page_table_entries: {e}"))?;
    }
    st.backend
        .flush_gdn_snap_slot(0)
        .map_err(|e| format!("ttt flush_gdn_snap_slot: {e}"))?;
    st.backend
        .set_active_slots(&[0])
        .map_err(|e| format!("ttt set_active_slots: {e}"))?;
    st.backend.set_spec_anchor_mode(false);
    st.backend.set_lm_topk_gpu(true);
    st.backend.set_lm_head_screened(false);

    let mut ple_state = PleState::cold();
    let mut ple_buf: Vec<u16> = Vec::new();
    let mut ple_cold = false;
    let ctrl = StepControlSlot::default();
    let chunk_cap = st.prefill_chunk.max(64);

    let eval_result: Result<(Vec<Vec<f32>>, Vec<Vec<(u32, f32)>>, [Vec<Vec<f32>>; 4]), String> = (|| {
        // 1. Run prefix chunks `0..tail_start` without tail.
        let mut cursor = 0usize;
        while cursor < tail_start {
            let len = (tail_start - cursor).min(chunk_cap);
            let chunk = &seq_tokens[cursor..cursor + len];
            gather_chunk_ple(
                &st.ple_gatherer,
                &mut ple_state,
                chunk,
                &mut scratch.ple_ids_buf,
                &mut ple_buf,
                true,
                &mut ple_cold,
            );
            scratch.prefill_ids.clear();
            scratch.prefill_ids.extend(chunk.iter().map(|&t| t as i64));
            let refs = stage_chunk_embeddings(
                st.plane_ok,
                st.embd_plane,
                st.embd_vocab,
                st.cfg.hidden_size,
                &st.lookup,
                st.rad,
                &mut scratch.prefill_row_bufs,
                chunk,
            )?;
            st.backend
                .execute_exact_trunk_prefill_chunk_no_tail(
                    ctrl,
                    &refs,
                    &scratch.prefill_ids,
                    cursor,
                    Some(PleSeam::GpuPreGathered(&ple_buf)),
                )
                .map_err(|e| format!("ttt prefill chunk: {e}"))?;
            cursor += len;
        }

        // 2. Run tail chunk `tail_start..total_len` with full `ExactFinalNorm` +
        // live FP8 LoRA + `ExactLmHead` + top-64 GPU reduction.
        let tail = &seq_tokens[tail_start..total_len];
        gather_chunk_ple(
            &st.ple_gatherer,
            &mut ple_state,
            tail,
            &mut scratch.ple_ids_buf,
            &mut ple_buf,
            true,
            &mut ple_cold,
        );
        scratch.prefill_ids.clear();
        scratch.prefill_ids.extend(tail.iter().map(|&t| t as i64));
        let refs = stage_chunk_embeddings(
            st.plane_ok,
            st.embd_plane,
            st.embd_vocab,
            st.cfg.hidden_size,
            &st.lookup,
            st.rad,
            &mut scratch.prefill_row_bufs,
            tail,
        )?;
        if capture_resid_taps {
            st.backend.set_live_ttt_tap_capture(true);
        }
        let step_res = st.backend.execute_exact_trunk_step_with_embeddings(
            ctrl,
            &refs,
            &scratch.prefill_ids,
            tail_start,
            Some(PleSeam::GpuPreGathered(&ple_buf)),
        );
        if capture_resid_taps {
            st.backend.set_live_ttt_tap_capture(false);
        }
        let _ = step_res.map_err(|e| format!("ttt tail pass: {e}"))?;
        let taps = if capture_resid_taps {
            st.backend.take_live_ttt_captured_taps()
        } else {
            std::array::from_fn(|_| Vec::new())
        };

        let h_rows = st
            .backend
            .readback_exact_final_hidden_rows(tail_len)
            .map_err(|e| format!("ttt readback hidden: {e}"))?;
        let topk_rows = st
            .backend
            .readback_exact_topk_candidates(tail_len)
            .map_err(|e| format!("ttt readback topk: {e}"))?;
        Ok((h_rows, topk_rows, taps))
    })();

    // Always disarm tap capture and release slot 0 cleanly regardless of success or error.
    st.backend.set_live_ttt_tap_capture(false);
    let _ = st.kv_pool.free_seq(0, false);
    let _ = st.backend.reset_decode_slot(0);
    let _ = Dflash2Runner::reset_slot_context_state(&mut st.runners, 0, false);
    eval_result
}

/// Compute exact closed-form cross-entropy logit push vectors `delta_j` in hidden
/// space (`W_lm @ (h + delta)`) guaranteeing `margin` over top-16 competitors.
fn compute_lm_head_push_pairs(
    lm_codes: &[u8],
    lm_scales: &[u8],
    hidden: usize,
    target_ids: &[u32],
    h_rows: &[Vec<f32>],
    topk_rows: &[Vec<(u32, f32)>],
    margin: f32,
) -> Result<Vec<(Vec<f32>, Vec<f32>, u32)>, String> {
    let k = target_ids.len().min(h_rows.len());
    let mut pairs = Vec::with_capacity(k);
    for j in 0..k {
        let y = target_ids[j];
        let Some(w_y) = decode_lm_head_row(lm_codes, lm_scales, hidden, y) else {
            return Err(format!("failed to decode output.weight row {y}"));
        };
        let h = &h_rows[j];
        let z_y = dot_f32(&w_y, h);

        let mut comps: Vec<(u32, f32, Vec<f32>)> = Vec::new();
        if let Some(cands) = topk_rows.get(j) {
            for &(cid, _cl) in cands.iter().take(16) {
                if cid == y || comps.iter().any(|(prev, _, _)| *prev == cid) {
                    continue;
                }
                if let Some(w_c) = decode_lm_head_row(lm_codes, lm_scales, hidden, cid) {
                    let z_c = dot_f32(&w_c, h);
                    comps.push((cid, z_c, w_c));
                }
            }
        }
        comps.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut dir = w_y.clone();
        let wy_norm = dot_f32(&w_y, &w_y).sqrt().max(1e-6);
        let (z_best_comp, best_diff) = if let Some((_, z_best, w_best)) = comps.first() {
            let max_z = comps.iter().map(|c| c.1).fold(z_y, f32::max);
            let mut sum_exp = (z_y - max_z).exp();
            for (_, z_c, _) in &comps {
                sum_exp += (*z_c - max_z).exp();
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let mut weighted_comp = vec![0.0f32; hidden];
            let mut comp_weight_sum = 0.0f32;
            for (_, z_c, w_c) in &comps {
                let p = (*z_c - max_z).exp() * inv_sum;
                comp_weight_sum += p;
                for (dst, &val) in weighted_comp.iter_mut().zip(w_c.iter()) {
                    *dst += p * val;
                }
            }
            // Cap competitor subtraction to <= 0.30 * ||w_y|| so `dir` stays
            // strongly aligned with `+w_y` and NEVER anti-boosts unrelated
            // out-of-top-16 vocabulary tokens (e.g., weird markdown dashes).
            let comp_vec = if comp_weight_sum > 1e-6 {
                let inv_cw = 1.0 / comp_weight_sum;
                for v in &mut weighted_comp {
                    *v *= inv_cw;
                }
                weighted_comp
            } else {
                w_best.clone()
            };
            let comp_norm = dot_f32(&comp_vec, &comp_vec).sqrt().max(1e-6);
            let sub_coeff = (0.30 * wy_norm / comp_norm).min(0.30);
            for (d, &wc) in dir.iter_mut().zip(comp_vec.iter()) {
                *d -= sub_coeff * wc;
            }
            let diff: Vec<f32> = w_y.iter().zip(w_best.iter()).map(|(&a, &b)| a - b).collect();
            (*z_best, diff)
        } else {
            (z_y - 1.0, w_y.clone())
        };

        let need = (z_best_comp - z_y + margin).max(margin * 0.65);
        let gain_per_unit = dot_f32(&best_diff, &dir).max(1e-3);
        let mut scale = need / gain_per_unit;
        let dir_norm = dot_f32(&dir, &dir).sqrt().max(1e-6);
        let max_delta_norm = 32.0f32;
        if scale * dir_norm > max_delta_norm {
            scale = max_delta_norm / dir_norm;
        }
        let delta: Vec<f32> = dir.iter().map(|&v| v * scale).collect();
        let h_inv_norm = 1.0 / dot_f32(h, h).sqrt().max(1e-6);
        let h_unit: Vec<f32> = h.iter().map(|&v| v * h_inv_norm).collect();
        pairs.push((h_unit, delta, y));
    }
    Ok(pairs)
}

#[allow(clippy::too_many_arguments)]
fn stage_chunk_embeddings<'a>(
    plane_ok: bool,
    embd_plane: Option<&'static [u8]>,
    embd_vocab: usize,
    hidden_size: usize,
    lookup: &RadTokenEmbeddingLookup,
    rad: &'static ferrite_weights::RadContainer,
    prefill_row_bufs: &'a mut Vec<Vec<u16>>,
    chunk: &[u32],
) -> Result<Vec<&'a [u16]>, String> {
    if plane_ok {
        let plane = embd_plane.expect("plane_ok implies a plane");
        let mut out_refs = Vec::with_capacity(chunk.len());
        for &t in chunk {
            if (t as usize) >= embd_vocab {
                return Err(format!("ttt token {t} out of embedding vocab {embd_vocab}"));
            }
            let off = t as usize * hidden_size * 2;
            out_refs.push(unsafe {
                std::slice::from_raw_parts(plane.as_ptr().add(off).cast::<u16>(), hidden_size)
            });
        }
        return Ok(out_refs);
    }
    if prefill_row_bufs.len() < chunk.len() {
        prefill_row_bufs.resize_with(chunk.len(), || vec![0u16; hidden_size]);
    }
    for (j, &t) in chunk.iter().enumerate() {
        lookup
            .embed_token_bf16(rad, t, &mut prefill_row_bufs[j])
            .map_err(|e| format!("ttt embed token {t}: {e}"))?;
    }
    Ok(prefill_row_bufs[..chunk.len()]
        .iter()
        .map(|r| r.as_slice())
        .collect())
}

/// Execute a live RDNA 4 stochastic FP8 Micro-TTT control request on the
/// single-threaded GPU scheduler loop (called when all sequence slots are idle
/// for mutating `adapt` / `reset`, or between any steps for `status` / `save`).
fn execute_live_ttt_request(
    st: &mut ServeState,
    scratch: &mut ServeScratch,
    req: &ferrite_api::protocol::TttRequest,
) -> ferrite_api::protocol::TttReply {
    use ferrite_api::protocol::{
        TTT_ACTION_ADAPT, TTT_ACTION_RESET, TTT_ACTION_SAVE, TTT_ACTION_STATUS,
        TTT_FLAG_SAVE_AFTER, TTT_FLAG_USE_REPLAY, TTT_FLAG_USE_SR, TttReply,
    };

    match req.action {
        TTT_ACTION_STATUS => build_ttt_status_reply(st, true, 200, String::new()),
        TTT_ACTION_SAVE => {
            if !st.backend.live_ttt_enabled() {
                return build_ttt_status_reply(
                    st,
                    false,
                    503,
                    "live Micro-TTT disabled (set FERRITE_ENABLE_LORA=1 FERRITE_LORA_FP8=1 FERRITE_LORA_LIVE_TTT=1)".into(),
                );
            }
            let override_path = if req.path.is_empty() {
                None
            } else {
                Some(std::path::Path::new(&req.path))
            };
            match st.backend.save_live_ttt_fp8(override_path) {
                Ok(saved) => {
                    let mut rep = build_ttt_status_reply(st, true, 200, String::new());
                    rep.save_path = saved.display().to_string();
                    rep
                }
                Err(e) => build_ttt_status_reply(st, false, 400, format!("save failed: {e}")),
            }
        }
        TTT_ACTION_RESET => {
            if !st.backend.live_ttt_enabled() {
                return build_ttt_status_reply(
                    st,
                    false,
                    503,
                    "live Micro-TTT disabled (set FERRITE_ENABLE_LORA=1 FERRITE_LORA_FP8=1 FERRITE_LORA_LIVE_TTT=1)".into(),
                );
            }
            match st.backend.reset_live_ttt_fp8() {
                Ok(_) => {
                    st.ttt_replay.clear();
                    for r in &mut st.ttt_resid_replay {
                        r.clear();
                    }
                    st.prefix.clear();
                    eprintln!("ferrited ttt: live FP8 Micro-TTT adapter reset to bit-exact base model");
                    build_ttt_status_reply(st, true, 200, String::new())
                }
                Err(e) => build_ttt_status_reply(st, false, 500, format!("reset failed: {e}")),
            }
        }
        TTT_ACTION_ADAPT => {
            let t0 = std::time::Instant::now();
            if !st.backend.live_ttt_enabled() {
                return build_ttt_status_reply(
                    st,
                    false,
                    503,
                    "live Micro-TTT disabled (set FERRITE_ENABLE_LORA=1 FERRITE_LORA_FP8=1 FERRITE_LORA_LIVE_TTT=1)".into(),
                );
            }
            let (Some(lm_codes), Some(lm_scales)) = (st.lm_head_codes, st.lm_head_scales) else {
                return build_ttt_status_reply(
                    st,
                    false,
                    500,
                    "output.weight planes unavailable in .rad".into(),
                );
            };
            if req.prompt_ids.is_empty() || req.target_ids.is_empty() {
                return build_ttt_status_reply(
                    st,
                    false,
                    400,
                    "adapt requires non-empty prompt_ids and target_ids".into(),
                );
            }
            const MAX_TTT_TARGET_TOKENS: usize = 24;
            const MAX_TTT_TOTAL_TOKENS: usize = 16_384;
            let max_replay_entries = st
                .backend
                .live_ttt_status()
                .rank
                .clamp(1, 64)
                .min(st.backend.live_ttt_status().rank);
            let k = req.target_ids.len().min(MAX_TTT_TARGET_TOKENS);
            let target_ids = &req.target_ids[..k];
            if req.prompt_ids.len() + k > st.max_prompt.min(MAX_TTT_TOTAL_TOKENS) {
                return build_ttt_status_reply(
                    st,
                    false,
                    400,
                    format!(
                        "adapt sequence {} exceeds limit {}",
                        req.prompt_ids.len() + k,
                        st.max_prompt.min(MAX_TTT_TOTAL_TOKENS)
                    ),
                );
            }
            let hidden = st.cfg.hidden_size;
            let vocab = st.cfg.vocab_size as u32;
            if req.prompt_ids.iter().chain(target_ids.iter()).any(|&id| id >= vocab) {
                return build_ttt_status_reply(
                    st,
                    false,
                    400,
                    "token id out of model vocabulary range".into(),
                );
            }

            // Sequence fed to the model: prompt + target[0..k-1].
            // Tail slice `[prompt_len - 1 ..]` has exact length `k`, where row `j`
            // predicts `target_ids[j]`.
            let tail_start = req.prompt_ids.len() - 1;
            let mut seq_tokens = Vec::with_capacity(req.prompt_ids.len() + k - 1);
            seq_tokens.extend_from_slice(&req.prompt_ids);
            seq_tokens.extend_from_slice(&target_ids[..k - 1]);

            let was_active = st.backend.live_ttt_status().active;
            let multilayer = st.backend.live_ttt_multilayer_enabled();

            // 1. Evaluate current live model ("before") on GPU.
            let (before_h_cur, before_topk, before_taps) =
                match run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, multilayer && !was_active) {
                    Ok(v) => v,
                    Err(e) => return build_ttt_status_reply(st, false, 500, e),
                };

            let matched_before: u32 = (0..k)
                .filter(|&j| {
                    before_topk
                        .get(j)
                        .and_then(|r| r.first())
                        .is_some_and(|&(id, _)| id == target_ids[j])
                })
                .count() as u32;
            let (top1_before_id, top1_logit_before) = before_topk
                .first()
                .and_then(|r| r.first().copied())
                .unwrap_or((0, 0.0));
            let w_target_0 = match decode_lm_head_row(lm_codes, lm_scales, hidden, target_ids[0]) {
                Some(w) => w,
                None => {
                    return build_ttt_status_reply(
                        st,
                        false,
                        400,
                        format!("failed to decode output.weight row {}", target_ids[0]),
                    );
                }
            };
            let target_logit_before = dot_f32(&w_target_0, &before_h_cur[0]);
            let before_topk_for_skip = if was_active {
                before_topk.clone()
            } else {
                Vec::new()
            };

            // 2. Capture exact unadapted `h_base` + base competitors + intermediate
            //    QSA layer taps (`Layers [27, 31, 35, 39]`) on GPU.
            let (h_base_rows, base_topk, base_taps) = if !was_active {
                (before_h_cur, before_topk, before_taps)
            } else {
                if let Err(e) = st.backend.set_live_ttt_bypass(true) {
                    return build_ttt_status_reply(st, false, 500, format!("bypass on: {e}"));
                }
                let res = run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, multilayer);
                let _ = st.backend.set_live_ttt_bypass(false);
                match res {
                    Ok(v) => v,
                    Err(e) => return build_ttt_status_reply(st, false, 500, e),
                }
            };

            let margin = if req.margin.is_finite() && req.margin > 0.0 {
                req.margin.clamp(0.5, 40.0)
            } else {
                14.0
            };
            let use_replay = (req.flags & TTT_FLAG_USE_REPLAY) != 0;
            let use_sr = (req.flags & TTT_FLAG_USE_SR) != 0;
            let epochs = (req.epochs as usize).clamp(1, 400);
            let lr = if req.lr.is_finite() && req.lr > 0.0 {
                req.lr.clamp(1e-5, 1.0)
            } else {
                0.08
            };

            // 3. Compute exact closed-form cross-entropy logit push vectors `delta_j`
            //    in hidden space (`W_lm @ (h_base + delta)`).
            let base_pairs = match compute_lm_head_push_pairs(
                lm_codes,
                lm_scales,
                hidden,
                target_ids,
                &h_base_rows,
                &base_topk,
                margin,
            ) {
                Ok(v) => v,
                Err(e) => return build_ttt_status_reply(st, false, 400, e),
            };

            // 3b. On-Card Multi-Layer Direct Feedback Alignment (DFA) + Monotonic
            //     40-Layer Forward-Pass MeZO Calibration across QSA Layers [27, 31, 35, 39]
            //     (100% on-card RDNA 4 stochastic FP8, zero PyTorch, zero backprop, zero 2nd GPU).
            //
            // Key architectural invariants:
            //   1) Intermediate QSA layers (`L27..L39`) steer ONLY token `j = 0` (the
            //      question-to-answer semantic transition), giving 64 phrasings/layer capacity
            //      and zero interference on answer continuation tokens `1..k-1`.
            //   2) MeZO calibration probes signed gains per prompt and folds the winning
            //      signed delta directly into `B_fp8_L` with constant `desc[6] = 1.0`, so
            //      later adaptations NEVER flip or scale down earlier prompts!
            let mut post_resid_h = h_base_rows;
            let mut post_resid_topk = base_topk;
            let mut resid_changed = false;
            if multilayer && base_taps.iter().all(|t| !t.is_empty()) {
                const RESID_GAMMAS: [f32; 4] = [0.06, 0.09, 0.13, 0.18];
                if !use_replay {
                    for r in &mut st.ttt_resid_replay {
                        r.clear();
                    }
                }
                let resid_epochs = epochs.clamp(12, 40);
                let _ = st.backend.set_live_ttt_pre_lm_bypass(true);

                let eval_margin_fn = |h0: &[f32], topk0: &[(u32, f32)]| -> (f32, f32) {
                    let z_y = dot_f32(&w_target_0, h0);
                    let z_comp = topk0
                        .iter()
                        .find(|&&(cid, _)| cid != target_ids[0])
                        .map(|&(_, zl)| zl)
                        .unwrap_or(z_y - 1.0);
                    (z_y, z_y - z_comp)
                };
                // Baseline with existing prior-prompt intermediate layers enabled.
                if let Ok((cur_h, cur_topk, _)) =
                    run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, false)
                {
                    post_resid_h = cur_h;
                    post_resid_topk = cur_topk;
                }
                let (base_z0, mut best_margin) = eval_margin_fn(
                    &post_resid_h[0],
                    post_resid_topk.first().map(Vec::as_slice).unwrap_or(&[]),
                );
                let mut best_scales = [0.0f32; 4];

                // Top-down MeZO coordinate calibration (`L39 -> L35 -> L31 -> L27`):
                // test signed DFA proposals folded directly into replay slot `j = 0`,
                // keeping `desc[6] = 1.0` constant across all adaptations.
                let dl_dir = &base_pairs[0].1;
                let dl_dir_norm = dot_f32(dl_dir, dl_dir).sqrt().max(1e-6);
                for idx in (0..4).rev() {
                    let hl = &base_taps[idx][0];
                    let hl_norm = dot_f32(hl, hl).sqrt().max(1e-6);
                    let hl_unit: Vec<f32> = hl.iter().map(|&v| v / hl_norm).collect();
                    let target_mag = (RESID_GAMMAS[idx] * hl_norm).clamp(0.15, 5.0);
                    let base_dl: Vec<f32> = dl_dir
                        .iter()
                        .map(|&v| v * (target_mag / dl_dir_norm))
                        .collect();

                    let saved_buf = st.ttt_resid_replay[idx].clone();
                    let resid_tau = st.backend.live_ttt_resid_tau();
                    // Strictly orthogonal residual slot guard: if an existing key at this
                    // layer already covers `hl_unit` (`cos > resid_tau`), do NOT stack a
                    // duplicate overlapping key (which would mutate earlier prompts' KV
                    // cache and create a singular Gram matrix!).
                    if saved_buf
                        .iter()
                        .any(|(h_old, _)| dot_f32(h_old, &hl_unit) > resid_tau)
                    {
                        continue;
                    }
                    let base_snap = st.backend.snapshot_live_ttt_resid_layer(idx);
                    let mut chosen = 0.0f32;
                    let mut chosen_margin = best_margin;
                    let mut chosen_buf = saved_buf.clone();
                    let mut chosen_snap = base_snap.clone();

                    for &cand in &[1.0f32, -1.0f32, 0.5f32, -0.5f32] {
                        if let Some(ref snap) = base_snap {
                            let _ = st.backend.restore_live_ttt_resid_layer(idx, snap);
                        }
                        let cand_dl: Vec<f32> = base_dl.iter().map(|&v| v * cand).collect();
                        let mut trial_buf = saved_buf.clone();
                        if let Some(pos) = trial_buf
                            .iter()
                            .position(|(h_old, _)| dot_f32(h_old, &hl_unit) > 0.992)
                        {
                            trial_buf[pos] = (hl_unit.clone(), cand_dl);
                        } else {
                            if trial_buf.len() >= max_replay_entries {
                                trial_buf.remove(0);
                            }
                            trial_buf.push((hl_unit.clone(), cand_dl));
                        }
                        let key_refs: Vec<&[f32]> =
                            trial_buf.iter().map(|(h, _)| h.as_slice()).collect();
                        if st.backend.assign_live_ttt_resid_keys(idx, &key_refs).is_ok() {
                            let samples_l: Vec<(&[f32], &[f32])> = trial_buf
                                .iter()
                                .map(|(h, d)| (h.as_slice(), d.as_slice()))
                                .collect();
                            if st
                                .backend
                                .run_live_ttt_resid_steps_in_place(
                                    idx,
                                    &samples_l,
                                    resid_epochs,
                                    lr,
                                    use_sr,
                                )
                                .is_ok()
                            {
                                let _ = st.backend.set_live_ttt_resid_layer_scaling(idx, 1.0, true);
                                if let Ok((ch, ctopk, _)) =
                                    run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, false)
                                {
                                    let (_, cm) = eval_margin_fn(
                                        &ch[0],
                                        ctopk.first().map(Vec::as_slice).unwrap_or(&[]),
                                    );
                                    if cm > chosen_margin + 0.15 {
                                        chosen = cand;
                                        chosen_margin = cm;
                                        chosen_buf = trial_buf;
                                        chosen_snap = st.backend.snapshot_live_ttt_resid_layer(idx);
                                        post_resid_h = ch;
                                        post_resid_topk = ctopk;
                                    }
                                }
                            }
                        }
                    }

                    // Commit exact winning snapshot (or restore exact pre-trial VRAM state).
                    st.ttt_resid_replay[idx] = chosen_buf;
                    best_scales[idx] = chosen;
                    best_margin = chosen_margin;
                    if let Some(ref snap) = chosen_snap {
                        let _ = st.backend.restore_live_ttt_resid_layer(idx, snap);
                    }
                }
                if let Ok((final_h, final_topk, _)) =
                    run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, false)
                {
                    post_resid_h = final_h;
                    post_resid_topk = final_topk;
                }
                let post_z0 = dot_f32(&w_target_0, &post_resid_h[0]);
                resid_changed = best_scales.iter().any(|&s| s != 0.0);
                let _ = st.backend.set_live_ttt_pre_lm_bypass(false);
                eprintln!(
                    "ferrited ttt: on-card 5-layer MeZO/DFA calibrated L27={:.1} L31={:.1} L35={:.1} L39={:.1} (pre-LM 40L logit0: {:.2}->{:.2}, Δ={:+.2}, resid_slots=[{},{},{},{}])",
                    best_scales[0],
                    best_scales[1],
                    best_scales[2],
                    best_scales[3],
                    base_z0,
                    post_z0,
                    post_z0 - base_z0,
                    st.ttt_resid_replay[0].len(),
                    st.ttt_resid_replay[1].len(),
                    st.ttt_resid_replay[2].len(),
                    st.ttt_resid_replay[3].len(),
                );
            }

            // Recompute exact closed-form Pre-LM-Head closure vectors on post-multilayer
            // `post_resid_h` so Layer 39 -> LM Head closes the remaining gap to 100% (k/k).
            let new_pairs = match compute_lm_head_push_pairs(
                lm_codes,
                lm_scales,
                hidden,
                target_ids,
                &post_resid_h,
                &post_resid_topk,
                margin,
            ) {
                Ok(v) => v,
                Err(e) => return build_ttt_status_reply(st, false, 400, e),
            };

            // 4. Update bounded Winner-Take-All associative replay buffer (up to `rank` slots):
            //    - Because gated Top-1 WTA enforces an exact diagonal Gram matrix (`G = I`),
            //      same-target continuation keys (`cos > 0.88`) can safely merge ONLY when the
            //      merged centroid stays strictly above `tau_hi` (`> 0.92`) AND retains a strict
            //      Top-1 winning margin (`+0.015`) over every other slot for BOTH `h_old` and
            //      `h_new`. This conserves slots (~16-20/fact even with --generalize) while
            //      preventing any merge from letting another slot steal Top-1!
            //    - Cross-target overwrite requires an exact prompt match (`cos > 0.995`) so
            //      adjacent answer tokens never clobber each other.
            let merge_tau = st.backend.live_ttt_tau();
            let centroid_min_cos = (merge_tau + 0.06).min(0.955);
            let overwrite_tau = 0.995f32;
            if !use_replay {
                st.ttt_replay.clear();
            }
            let merge_push_vec = |d_old: &[f32], d_new: &[f32], w_old: f32, w_new: f32| -> Vec<f32> {
                let n_old = dot_f32(d_old, d_old).sqrt().max(1e-6);
                let n_new = dot_f32(d_new, d_new).sqrt().max(1e-6);
                let inv_old = 1.0 / n_old;
                let inv_new = 1.0 / n_new;
                let w_o = w_old.clamp(1.0, 2.0);
                let mut dir: Vec<f32> = d_old
                    .iter()
                    .zip(d_new.iter())
                    .map(|(&o, &n)| w_o * (o * inv_old) + w_new * (n * inv_new))
                    .collect();
                let dir_norm = dot_f32(&dir, &dir).sqrt().max(1e-6);
                let mag = n_old.max(n_new).min(32.0);
                let scale = mag / dir_norm;
                for v in &mut dir {
                    *v *= scale;
                }
                dir
            };
            let same_target = |d_a: &[f32], tid_a: u32, d_b: &[f32], tid_b: u32| -> bool {
                if tid_a != 0 && tid_b != 0 {
                    tid_a == tid_b
                } else {
                    let na = dot_f32(d_a, d_a).sqrt().max(1e-6);
                    let nb = dot_f32(d_b, d_b).sqrt().max(1e-6);
                    (dot_f32(d_a, d_b) / (na * nb)) > 0.50
                }
            };
            // Sparse-margin replay update: compute live margins from `before_topk`
            // (when replay is active) or `base_topk` (when resetting) and SKIP
            // tokens that the live model ALREADY predicts at rank #1 with safe
            // margin >= 5.0! This prevents paraphrases and multi-mode adapts from
            // duplicating or perturbing already-working continuation slots,
            // cutting slot consumption 2-3x while preserving 100% exact recall.
            let skip_margin = 5.0f32;
            let live_ref_topk: &[Vec<(u32, f32)>] = if use_replay && was_active {
                &before_topk_for_skip
            } else {
                &post_resid_topk
            };
            let mut added_or_updated = false;
            for (j, (h_new, d_new, y_new)) in new_pairs.iter().enumerate() {
                let y_new = *y_new;
                if !resid_changed {
                    if let Some(row) = live_ref_topk.get(j) {
                        if let Some(&(top1_id, top1_z)) = row.first() {
                            if top1_id == y_new {
                                let top2_z = row.get(1).map(|&(_, z)| z).unwrap_or(top1_z - 20.0);
                                if top1_z - top2_z >= skip_margin {
                                    continue;
                                }
                            }
                        }
                    }
                }
                added_or_updated = true;
                let best_exact = st
                    .ttt_replay
                    .iter()
                    .enumerate()
                    .map(|(i, (h_old, _, _, _))| (i, dot_f32(h_old, h_new)))
                    .filter(|&(_, c)| c > overwrite_tau)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i);

                let best_safe_merge = if best_exact.is_some() {
                    None
                } else {
                    st.ttt_replay
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, d_old, tid_old, _))| {
                            same_target(d_old, *tid_old, d_new, y_new)
                        })
                        .map(|(i, (h_old, _, _, _))| (i, dot_f32(h_old, h_new)))
                        .filter(|&(_, c)| c > merge_tau)
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .and_then(|(pos, _)| {
                            let (ref h_old, _, _, cnt_old) = st.ttt_replay[pos];
                            let w_old = (cnt_old.max(1) as f32).min(3.0);
                            let mut h_cand: Vec<f32> = h_old
                                .iter()
                                .zip(h_new.iter())
                                .map(|(&a, &b)| w_old * a + b)
                                .collect();
                            let norm = dot_f32(&h_cand, &h_cand).sqrt().max(1e-6);
                            for v in &mut h_cand {
                                *v /= norm;
                            }
                            let c_old = dot_f32(&h_cand, h_old);
                            let c_new = dot_f32(&h_cand, h_new);
                            if c_old <= centroid_min_cos || c_new <= centroid_min_cos {
                                return None;
                            }
                            // Verify no other slot can steal Top-1 from h_old or h_new.
                            let mut rival_old = -1.0f32;
                            let mut rival_new = -1.0f32;
                            for (j, (h_other, _, _, _)) in st.ttt_replay.iter().enumerate() {
                                if j == pos {
                                    continue;
                                }
                                rival_old = rival_old.max(dot_f32(h_other, h_old));
                                rival_new = rival_new.max(dot_f32(h_other, h_new));
                            }
                            if c_old > rival_old + 0.015 && c_new > rival_new + 0.015 {
                                Some((pos, h_cand))
                            } else {
                                None
                            }
                        })
                };

                if let Some(pos) = best_exact {
                    let (_, ref mut d_old, ref mut tid_old, ref mut cnt_old) = st.ttt_replay[pos];
                    if *tid_old == y_new && y_new != 0 {
                        let w_old = (*cnt_old).max(1) as f32;
                        *d_old = merge_push_vec(d_old, d_new, w_old, 1.0);
                        *cnt_old = cnt_old.saturating_add(1);
                    } else {
                        st.ttt_replay[pos] = (h_new.clone(), d_new.clone(), y_new, 1);
                    }
                } else if let Some((pos, h_cand)) = best_safe_merge {
                    let (ref mut h_old, ref mut d_old, ref mut tid_old, ref mut cnt_old) =
                        st.ttt_replay[pos];
                    let w_old = ((*cnt_old).max(1) as f32).min(3.0);
                    *h_old = h_cand;
                    *d_old = merge_push_vec(d_old, d_new, w_old, 1.0);
                    if *tid_old == 0 {
                        *tid_old = y_new;
                    }
                    *cnt_old = cnt_old.saturating_add(1);
                } else {
                    if st.ttt_replay.len() >= max_replay_entries {
                        st.ttt_replay.remove(0);
                    }
                    st.ttt_replay.push((h_new.clone(), d_new.clone(), y_new, 1));
                }
            }
            // Note: Top-1 Winner-Take-All gating guarantees an exact diagonal
            // Gram matrix (`G = I`), so no unguarded transitive consolidation
            // sweep is needed (and skipping it prevents cross-fact centroid drift
            // on shared target tokens like `<|im_end|>` or `</think>`).

            // 5. Run zero-allocation in-place RDNA 4 stochastic FP8 Micro-TTT
            //    (skip if every target token already matched with margin >= 5.0!).
            let (loss_before, loss_after, steps_run) = if !added_or_updated && !st.ttt_replay.is_empty() && was_active {
                (0.0f32, 0.0f32, 0u64)
            } else if st.ttt_replay.is_empty() {
                (0.0f32, 0.0f32, 0u64)
            } else {
                let key_refs: Vec<&[f32]> = st
                    .ttt_replay
                    .iter()
                    .map(|(h, _, _, _)| h.as_slice())
                    .collect();
                if let Err(e) = st.backend.assign_live_ttt_keys(&key_refs) {
                    return build_ttt_status_reply(st, false, 500, format!("assign keys: {e}"));
                }
                let samples: Vec<(&[f32], &[f32])> = st
                    .ttt_replay
                    .iter()
                    .map(|(h, d, _, _)| (h.as_slice(), d.as_slice()))
                    .collect();
                match st.backend.run_live_ttt_steps_in_place(&samples, epochs, lr, use_sr) {
                    Ok(v) => v,
                    Err(e) => return build_ttt_status_reply(st, false, 500, format!("ttt update: {e}")),
                }
            };

            // Invalidate cached pre-TTT prefix checkpoints so next chat request uses new weights!
            st.prefix.clear();

            // Optional safetensors persistence.
            let mut saved_path_override = None;
            if (req.flags & TTT_FLAG_SAVE_AFTER) != 0 {
                let p = if req.path.is_empty() {
                    None
                } else {
                    Some(std::path::Path::new(&req.path))
                };
                match st.backend.save_live_ttt_fp8(p) {
                    Ok(sp) => saved_path_override = Some(sp.display().to_string()),
                    Err(e) => {
                        eprintln!("ferrited ttt: warning: post-adapt save failed: {e}");
                    }
                }
            }

            // 6. Live GPU post-TTT verification pass!
            let (after_h, after_topk, _) =
                match run_ttt_eval_pass(st, scratch, &seq_tokens, tail_start, false) {
                    Ok(v) => v,
                    Err(e) => return build_ttt_status_reply(st, false, 500, e),
                };

            let matched_after: u32 = (0..k)
                .filter(|&j| {
                    after_topk
                        .get(j)
                        .and_then(|r| r.first())
                        .is_some_and(|&(id, _)| id == target_ids[j])
                })
                .count() as u32;
            let (top1_after_id, top1_logit_after) = after_topk
                .first()
                .and_then(|r| r.first().copied())
                .unwrap_or((0, 0.0));
            let target_logit_after = dot_f32(&w_target_0, &after_h[0]);
            let elapsed_ms = t0.elapsed().as_secs_f64() as f32 * 1000.0;

            eprintln!(
                "ferrited ttt: adapt k={k} epochs={epochs} steps={steps_run} replay={} loss={loss_before:.5}->{loss_after:.5} match={matched_before}/{k}->{matched_after}/{k} logit0={target_logit_before:.2}->{target_logit_after:.2} top1={top1_before_id}->{top1_after_id} (tgt={}) elapsed={elapsed_ms:.1}ms",
                st.ttt_replay.len(),
                target_ids[0]
            );

            let mut rep = build_ttt_status_reply(st, true, 200, String::new());
            rep.steps_run = steps_run as u32;
            rep.loss_before = loss_before;
            rep.loss_after = loss_after;
            rep.elapsed_ms = elapsed_ms;
            rep.matched_before = matched_before;
            rep.matched_after = matched_after;
            rep.target_tokens = k as u32;
            rep.target_logit_before = target_logit_before;
            rep.target_logit_after = target_logit_after;
            rep.top1_logit_before = top1_logit_before;
            rep.top1_logit_after = top1_logit_after;
            rep.top1_before_id = top1_before_id;
            rep.top1_after_id = top1_after_id;
            rep.target_first_id = target_ids[0];
            if let Some(sp) = saved_path_override {
                rep.save_path = sp;
            }
            rep
        }
        other => TttReply::error(400, format!("unknown TttRequest action {other}")),
    }
}

/// Ferrite v0.2: the production live serve path — exact gfx1201 trunk +
/// DFlash2 speculative decode with true `C=1..=4` interleaved prefill and
/// continuous-batching decode over a shared dynamic paged QSA KV pool.
fn run_live_serve(args: &Args) -> Result<(), String> {
    let mut st = setup_live_serve(args)?;
    let (req_tx, req_rx) = mpsc::channel::<(Vec<u32>, SamplingParams, SeqReplyTx)>();
    let generator: ferrite_api::uds::ReplyGenerator = std::sync::Arc::new(
        move |prompt: &[u32], params: SamplingParams, reply: &ferrite_api::uds::ReplySender| {
            if STOPPING.load(Ordering::Relaxed) {
                reply.set_finish(ferrite_api::protocol::FINISH_ERROR, "server shutting down");
                return;
            }
            if reply.is_cancelled() {
                reply.set_finish(ferrite_api::protocol::FINISH_CANCELLED, "client cancelled");
                return;
            }
            let (tx, rx) = mpsc::channel::<ReplyMsg>();
            let cancel_flag = Arc::new(AtomicBool::new(false));
            let seq_reply = SeqReplyTx {
                tx,
                cancel_flag: cancel_flag.clone(),
                cancel_token: reply.cancel_token(),
            };
            if req_tx.send((prompt.to_vec(), params, seq_reply)).is_err() {
                reply.set_finish(
                    ferrite_api::protocol::FINISH_ERROR,
                    "inference scheduler unavailable",
                );
                return;
            }
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(2)) {
                    Ok(ReplyMsg::One(t)) => {
                        if reply.send(t).is_err() {
                            cancel_flag.store(true, Ordering::Release);
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_CANCELLED,
                                "client cancelled",
                            );
                            return;
                        }
                    }
                    Ok(ReplyMsg::Batch(batch)) => {
                        if reply.send_batch(&batch).is_err() {
                            cancel_flag.store(true, Ordering::Release);
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_CANCELLED,
                                "client cancelled",
                            );
                            return;
                        }
                    }
                    Ok(ReplyMsg::PrefillMeta(cached)) => {
                        if reply.send_prefill_meta(cached).is_err() {
                            cancel_flag.store(true, Ordering::Release);
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_CANCELLED,
                                "client cancelled",
                            );
                            return;
                        }
                    }
                    Ok(ReplyMsg::Finish { status, detail }) => {
                        reply.set_finish(status, detail);
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if reply.is_cancelled() {
                            cancel_flag.store(true, Ordering::Release);
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_CANCELLED,
                                "client cancelled",
                            );
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        if reply.is_cancelled() {
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_CANCELLED,
                                "client cancelled",
                            );
                        } else {
                            reply.set_finish(
                                ferrite_api::protocol::FINISH_ERROR,
                                "inference scheduler stopped",
                            );
                        }
                        return;
                    }
                }
            }
        },
    );
    let (ttt_tx, ttt_rx) =
        mpsc::channel::<(ferrite_api::protocol::TttRequest, mpsc::Sender<ferrite_api::protocol::TttReply>)>();
    let ttt_handler: ferrite_api::uds::TttHandler = std::sync::Arc::new(move |payload: &[u8]| {
        use ferrite_api::protocol::{TttReply, TttRequest};
        if STOPPING.load(Ordering::Relaxed) {
            return TttReply::error(503, "server shutting down").encode();
        }
        let req = match TttRequest::decode(payload) {
            Ok(r) => r,
            Err(e) => return TttReply::error(400, format!("malformed ttt request: {e}")).encode(),
        };
        let (tx, rx) = mpsc::channel::<TttReply>();
        if ttt_tx.send((req, tx)).is_err() {
            return TttReply::error(503, "inference scheduler unavailable").encode();
        }
        match rx.recv_timeout(std::time::Duration::from_secs(120)) {
            Ok(reply) => reply.encode(),
            Err(_) => TttReply::error(503, "ttt control request timed out").encode(),
        }
    });
    let server = FerriteIpcServer::with_reply_and_ttt_handler(
        &args.socket,
        generator,
        Some(ttt_handler),
    )
    .map_err(|e| format!("bind {}: {e}", args.socket.display()))?;
    install_signal_handlers();
    eprintln!(
        "ferrited: serving live on {} (exact trunk + dflash2 spec C=1..={} (shared paged QSA KV, pool_pages={}), max_tokens={}, prefill_chunk={}, mid_ckpt_step={}, suffix_draft={}, adaptive_draft={}, adaptive_hold={}, qsa_indexer={}, splitkv4={}, qsa_gqa8={}, model={})",
        args.socket.display(),
        st.max_seqs,
        st.kv_pool.n_pages(),
        st.serve_max,
        st.prefill_chunk,
        st.mid_ckpt_step,
        st.suffix_enabled,
        st.adaptive_draft,
        st.adaptive_hold,
        st.backend.qsa_indexer_enabled(),
        st.backend.qsa_splitkv4_enabled(),
        st.backend.qsa_gqa8_enabled(),
        args.model.as_deref().map(|p| p.display().to_string()).unwrap_or_default(),
    );
    let watchdog = std::thread::spawn(move || {
        while !STOPPING.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        eprintln!("ferrited: shutting down");
        server.shutdown().map_err(|e| format!("shutdown: {e}"))
    });

    let mut slots: Vec<Option<ActiveSeq>> = (0..st.max_seqs).map(|_| None).collect();
    let mut pending_queue: std::collections::VecDeque<PendingRequest> =
        std::collections::VecDeque::new();
    let mut pending_ttt: std::collections::VecDeque<(
        ferrite_api::protocol::TttRequest,
        mpsc::Sender<ferrite_api::protocol::TttReply>,
    )> = std::collections::VecDeque::new();
    let mut scratch =
        ServeScratch::new(st.max_seqs, st.prefill_chunk, st.cfg.hidden_size, st.plane_ok);
    let mut channel_closed = false;
    let mut decode_burst_remaining: usize = 0;

    loop {
        if STOPPING.load(Ordering::Relaxed) {
            break;
        }

        // Drain incoming live Micro-TTT control requests: answer read-only
        // `status`/`save` immediately between steps, and queue mutating
        // `adapt`/`reset` to run exclusively when all GPU sequence slots are idle.
        while let Ok((treq, treply_tx)) = ttt_rx.try_recv() {
            if treq.action == ferrite_api::protocol::TTT_ACTION_STATUS
                || treq.action == ferrite_api::protocol::TTT_ACTION_SAVE
            {
                let rep = execute_live_ttt_request(&mut st, &mut scratch, &treq);
                let _ = treply_tx.send(rep);
            } else {
                pending_ttt.push_back((treq, treply_tx));
            }
        }

        let any_active = slots.iter().any(|s| s.is_some());
        if !any_active && !pending_ttt.is_empty() {
            while let Some((treq, treply_tx)) = pending_ttt.pop_front() {
                let rep = execute_live_ttt_request(&mut st, &mut scratch, &treq);
                let _ = treply_tx.send(rep);
            }
        }

        let any_active = slots.iter().any(|s| s.is_some());
        if !any_active && pending_queue.is_empty() && pending_ttt.is_empty() {
            if channel_closed {
                break;
            }
            match req_rx.recv_timeout(std::time::Duration::from_millis(5)) {
                Ok((prompt_ids, params, reply_tx)) => {
                    if STOPPING.load(Ordering::Relaxed) {
                        reply_tx.finish(ferrite_api::protocol::FINISH_ERROR, "server shutting down");
                        break;
                    }
                    pending_queue.push_back(PendingRequest {
                        prompt_ids,
                        params,
                        reply_tx,
                        skips: 0,
                    });
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    break;
                }
            }
        }
        drain_incoming_requests(&req_rx, &mut pending_queue, &mut channel_closed);

        let step_res: Result<(), SchedulerError> = (|| {
            admit_pending_requests(&mut st, &mut slots, &mut pending_queue, &mut scratch)?;

            // Shortest-remaining-prefill-first (SJF) with anti-starvation:
            // prefer the prefill with the fewest remaining tokens (ties: oldest
            // arrival); a starved oldest slot preempts after SJF_STARVE_LIMIT
            // consecutive skips. The scheduled slot's skip counter resets.
            let prefill_candidates: Vec<(usize, usize, std::time::Instant, u32)> = slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    Some(seq) if seq.phase == SeqPhase::Prefill => Some((
                        i,
                        seq.prompt_ids.len().saturating_sub(seq.prefill_cursor),
                        seq.t0,
                        seq.sjf_skips,
                    )),
                    _ => None,
                })
                .collect();
            let prefill_slot = choose_prefill_slot(&prefill_candidates);
            for &(i, _, _, _) in &prefill_candidates {
                if let Some(seq) = slots[i].as_mut() {
                    if Some(i) == prefill_slot {
                        seq.sjf_skips = 0;
                    } else {
                        seq.sjf_skips = seq.sjf_skips.saturating_add(1);
                    }
                }
            }

            let decode_slots: Vec<usize> = slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    Some(seq) if seq.phase == SeqPhase::Decode => Some(i),
                    _ => None,
                })
                .collect();

            if prefill_slot.is_none() && decode_slots.is_empty() {
                flush_pending_mid_ckpt(&mut st, &mut scratch)?;
                return Ok(());
            }

            let prefill_is_short = prefill_slot.is_some_and(|ps| {
                slots[ps].as_ref().is_some_and(|seq| {
                    seq.prompt_ids.len().saturating_sub(seq.prefill_cursor) <= 512
                })
            });
            if let Some(p_slot) = prefill_slot
                && (decode_slots.is_empty() || decode_burst_remaining == 0 || prefill_is_short)
            {
                drain_pending_batch_draft(&mut st, &mut scratch)?;
                for &d_slot in &decode_slots {
                    if let Some(seq) = slots[d_slot].as_mut() {
                        drain_inflight_draft(&mut st, seq)?;
                    }
                }
                let has_other_decode = !decode_slots.is_empty();
                step_prefill_chunk(
                    &mut st,
                    &mut slots,
                    p_slot,
                    has_other_decode,
                    &pending_queue,
                    &mut scratch,
                )?;
                // Interleave decode bursts during multi-chunk long prefills so
                // active decoders never starve; allow short single-chunk prefills
                // (`<= 512` remaining tokens) to finish immediately so concurrent
                // arrivals coalesce into lockstep `C=4` without ramp-up stagger.
                let next_prefill_is_long = slots.iter().any(|s| {
                    s.as_ref().is_some_and(|seq| {
                        seq.phase == SeqPhase::Prefill
                            && seq.prompt_ids.len().saturating_sub(seq.prefill_cursor) > 512
                    })
                });
                if has_other_decode && next_prefill_is_long {
                    decode_burst_remaining = 2;
                }
            } else if !decode_slots.is_empty() {
                decode_burst_remaining = decode_burst_remaining.saturating_sub(1);
                let has_prefill = prefill_slot.is_some();
                if decode_slots.len() == 1 {
                    drain_pending_batch_draft(&mut st, &mut scratch)?;
                    let d_slot = decode_slots[0];
                    step_decode_c1(
                        &mut st,
                        &mut slots,
                        d_slot,
                        has_prefill,
                        &req_rx,
                        &mut pending_queue,
                        &mut channel_closed,
                        &mut scratch,
                    )?;
                } else {
                    step_decode_batch(
                        &mut st,
                        &mut slots,
                        &decode_slots,
                        has_prefill,
                        &req_rx,
                        &mut pending_queue,
                        &mut channel_closed,
                        &mut scratch,
                    )?;
                }
            }
            Ok(())
        })();

        match step_res {
            Ok(()) => {}
            Err(SchedulerError::Slot { slot, msg }) => {
                let _ = drain_pending_batch_draft(&mut st, &mut scratch);
                eprintln!("ferrited serve: slot {slot} failed: {msg}");
                if is_fatal_gpu_error(&msg) {
                    fail_stop_gpu_fault(&mut slots, &mut pending_queue);
                }
                retire_failed_slot(&mut st, &mut slots, slot, &msg);
            }
            Err(SchedulerError::Global(msg)) => {
                let _ = drain_pending_batch_draft(&mut st, &mut scratch);
                eprintln!("ferrited serve: step failed: {msg}");
                if is_fatal_gpu_error(&msg) {
                    fail_stop_gpu_fault(&mut slots, &mut pending_queue);
                }
                for s in 0..slots.len() {
                    if slots[s].is_some() {
                        retire_failed_slot(&mut st, &mut slots, s, &msg);
                    }
                }
            }
        }
    }

    let _ = drain_pending_batch_draft(&mut st, &mut scratch);

    let mut notified_shutdown = false;
    for s in 0..slots.len() {
        if slots[s].is_some() {
            notified_shutdown = true;
            if retire_slot(&mut st, &mut slots, s, Some("shutdown")).is_err() {
                retire_failed_slot(&mut st, &mut slots, s, "server shutting down");
            }
        }
    }
    while let Some(req) = pending_queue.pop_front() {
        notified_shutdown = true;
        req.reply_tx
            .finish(ferrite_api::protocol::FINISH_ERROR, "server shutting down");
    }
    if notified_shutdown {
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    watchdog.join().map_err(|_| "watchdog panicked".to_string())?
}

/// Classify unrecoverable GPU/HSA/AQL faults that poison the device context or
/// leave an AQL queue faulted, requiring a clean process restart.
fn is_fatal_gpu_error(msg: &str) -> bool {
    msg.contains("failed with code 700")
        || msg.contains("failed with code 719")
        || msg.contains("completion timeout")
        || msg.contains("ring full timeout")
        || msg.contains("already faulted")
        || msg.contains("HSA_STATUS_ERROR")
        || msg.contains("GPU memory fault")
}

/// Gate 4 (ADR 0004 extension): free-VRAM preflight for the live one-shot
/// run. Scans `/sys/class/drm/card*/device` for the R9700 (PCI `0x7551`)
/// and returns `mem_info_vram_total - mem_info_vram_used` in bytes. Only
/// sysfs reads happen here — no HIP call, no GPU device touched — so a
/// busy card is safe to probe.
fn gfx1201_free_vram_bytes() -> Result<u64, String> {
    let mut free: Option<u64> = None;
    let cards = std::fs::read_dir("/sys/class/drm").map_err(|e| format!("/sys/class/drm: {e}"))?;
    for card in cards.flatten() {
        let dev = card.path().join("device");
        let Ok(device_id) = std::fs::read_to_string(dev.join("device")) else {
            continue;
        };
        if device_id.trim() != GFX1201_PCI_DEVICE {
            continue;
        }
        let read = |f: &str| -> Result<u64, String> {
            let v = std::fs::read_to_string(dev.join(f))
                .map_err(|e| format!("{}: {e}", dev.join(f).display()))?;
            v.trim()
                .parse::<u64>()
                .map_err(|e| format!("{}: {e}", dev.join(f).display()))
        };
        let total = read("mem_info_vram_total")?;
        let used = read("mem_info_vram_used")?;
        free = Some(total.saturating_sub(used));
    }
    free.ok_or_else(|| format!("no gfx1201 DRM card (PCI {GFX1201_PCI_DEVICE}) under /sys/class/drm"))
}

/// Gate 4 decision (pure, unit-tested): `Ok(free_bytes)` admits the run
/// only at >= [`MIN_FREE_VRAM_GIB`] free VRAM; below that it returns the
/// fail-closed message and the caller exits before any weight byte moves.
fn vram_preflight(free_bytes: u64) -> Result<u64, String> {
    const GIB: f64 = (1u64 << 30) as f64;
    let free_gib = free_bytes as f64 / GIB;
    if free_bytes < (MIN_FREE_VRAM_GIB * GIB) as u64 {
        return Err(format!(
            "FAIL-CLOSED: gfx1201 free VRAM {free_gib:.2} GiB < {MIN_FREE_VRAM_GIB:.2} GiB required \
             (live service active — GPU untouched)."
        ));
    }
    Ok(free_bytes)
}

/// One-shot `--prompt <TEXT> --dry-run` (Wave 13 Slice C): CPU-only, no GPU
/// device is ever touched. Exercises the live `.rad` tokenizer, the BF16
/// token-embedding lookup, the full 40-layer + 10,240-expert weight-binding
/// verification, then generates `max_tokens` tokens through `DryRunBackend`.
fn run_prompt_dry(args: &Args) -> Result<(), String> {
    let prompt = args.prompt.as_deref().ok_or("--prompt missing")?;
    let model = args.model.as_deref().ok_or("--prompt --dry-run requires --model <rad_path>")?;
    let rad = RadContainer::open(model).map_err(|e| format!("{}.rad: {e}", model.display()))?;
    let cfg = Qwen4ModelConfig::from_rad(&rad);

    let tok = RadTokenizer::from_container(&rad).map_err(|e| format!("tokenizer: {e}"))?;
    let prompt_ids = tok.encode(prompt);
    println!("prompt tokens: {prompt_ids:?}");

    let lookup = RadTokenEmbeddingLookup::new(&rad);
    let mut rows: Vec<Vec<u16>> = Vec::with_capacity(prompt_ids.len());
    for &t in &prompt_ids {
        let mut row = vec![0u16; cfg.hidden_size];
        lookup
            .embed_token_bf16(&rad, t, &mut row)
            .map_err(|e| format!("embed token {t}: {e}"))?;
        let mut f32s = vec![0.0f32; cfg.hidden_size];
        decode_bf16_to_f32_slice(&row, &mut f32s);
        let norm = f32s.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(format!("token {t}: embedding L2 norm {norm} is not finite/non-zero"));
        }
        println!("token {t} embedding L2 norm = {norm:.6}");
        rows.push(row);
    }

    let plan = WeightUploadPlan::build(&rad, ferrite_hal::R9700_PROFILE.vram_bytes)
        .map_err(|e| format!("upload plan: {e}"))?;
    // CPU-side binding verification: a synthetic arena base (no device
    // allocation) proves every plan offset resolves non-zero, ordered and
    // 256 B aligned for all 40 layers + 10,240 routed experts + globals.
    let bindings = ModelWeightBindings::from_upload_plan(
        &plan,
        u64::from(VRAM_ALIGN),
        cfg.n_layers,
    )
    .map_err(|e| format!("bindings: {e}"))?;
    bindings
        .verify_all_trunk_weights_bound()
        .map_err(|e| format!("binding verification: {e}"))?;
    println!(
        "{} layers + {} experts + globals verified (embed_tokens, lm_head, dflash bound)",
        bindings.resolved_layers, bindings.resolved_experts
    );

    let mut engine = FerriteEngine::new(
        cfg.clone(),
        EngineConfig::default(),
        SchedulerConfig { max_num_seqs: args.max_seqs, ..SchedulerConfig::default() }.normalized(),
        DryRunBackend::new(&cfg),
    );
    let req = engine.submit_request(prompt_ids.clone(), args.max_tokens, 0);
    let mut generated: Vec<u32> = Vec::new();
    while generated.len() < args.max_tokens && engine.scheduler.phase(req) != Some(RequestPhase::Finished) {
        match engine.step_once() {
            Ok(Some(outcome)) => generated.extend(outcome.tokens.iter().copied()),
            Ok(None) => continue,
            Err(e) => return Err(format!("engine step: {e}")),
        }
    }
    generated.truncate(args.max_tokens);
    println!("generated {} tokens: {generated:?}", generated.len());
    println!("output text: {}", tok.decode(&generated));
    println!(
        "dry-run one-shot complete: prompt_tokens={} max_tokens={} backend=dry-run (CPU, GPU untouched)",
        prompt_ids.len(),
        args.max_tokens
    );
    Ok(())
}

/// Wave 44B / Wave 46A: reset the exact trunk's persistent decode state
/// for a fresh generation (the `--warmup-runs` seam; the same reset the
/// spec-rollback parity bench runs between its legs). Delegates to
/// `Gfx1201LiveBackend::reset_all_decode_state`, which zeroes the GDN
/// recurrent state, the GDN conv histories and the PLE conv history for
/// every carved seq slot, restores the host decode mode to chain defaults
/// (`batch_seqs = 1`, `seq_slot = 0` — the Wave 46A leak fix), and leaves
/// the captured hipGraphs intact. QSA KV pages are self-healing (the next
/// prefill rewrites every page it attends). The DFlash2 drafter windows
/// reset separately via `Dflash2Runner::reset_window_state`.
fn reset_decode_state(
    backend: &mut Gfx1201LiveBackend,
    batch_seqs: usize,
) -> Result<(), String> {
    backend
        .reset_all_decode_state(batch_seqs)
        .map_err(|e| format!("reset_all_decode_state: {e}"))?;
    Ok(())
}

/// One-shot `--prompt <TEXT> --live-gpu` (Wave 13 Slice C), fail-closed in
/// ADR 0004 gate order: env guard -> flock -> device select -> free-VRAM
/// preflight (Gate 4). Only past Gate 4 does it upload weights and run the
/// real decode steps on the R9700.
fn run_prompt_live(args: &Args) -> Result<(), String> {
    let prompt = args.prompt.as_deref().ok_or("--prompt missing")?;
    // Gate 1: FERRITE_REQUIRE_GPU=1 (GPU untouched on refusal).
    live_gpu_guard(true, std::env::var("FERRITE_REQUIRE_GPU").ok().as_deref())
        .map_err(|e| e.to_string())?;
    // Gate 2: exclusive non-blocking flock (AGENTS.md §1.4).
    let _lock = acquire_gfx1201_lock()?;
    // Gate 3: HIP runtime + gfx1201 device selection (PCI 0x7551).
    let rt = Arc::new(HipRuntime::load().map_err(|e| format!("HipRuntime::load: {e}"))?);
    select_gfx1201_device(&rt).map_err(|e| format!("gfx1201 select: {e}"))?;
    // Gate 4: free-VRAM preflight — never OOM a busy GPU.
    let free = gfx1201_free_vram_bytes()?;
    let free_gib = free as f64 / (1u64 << 30) as f64;
    vram_preflight(free)?;
    println!("gate 4 ok: gfx1201 free VRAM {free_gib:.2} GiB >= {MIN_FREE_VRAM_GIB:.2} GiB");

    let model = args.model.as_deref().ok_or("--prompt --live-gpu requires --model <rad_path>")?;
    let rad = RadContainer::open(model).map_err(|e| format!("{}.rad: {e}", model.display()))?;
    let cfg = Qwen4ModelConfig::from_rad(&rad);
    let tok = RadTokenizer::from_container(&rad).map_err(|e| format!("tokenizer: {e}"))?;
    let prompt_ids = tok.encode(prompt);
    println!("prompt tokens: {prompt_ids:?}");
    if prompt_ids.is_empty() {
        return Err("prompt encodes to zero tokens".to_string());
    }
    if prompt_ids.len() > MAX_LIVE_PROMPT_TOKENS {
        return Err(format!(
            "prompt of {} tokens exceeds the live prefill cap of {MAX_LIVE_PROMPT_TOKENS}",
            prompt_ids.len()
        ));
    }

    let lookup = RadTokenEmbeddingLookup::new(&rad);
    // Wave 47B: pre-fault the host-read planes the decode loop faults
    // through. The 1.0 GiB `token_embd` codes plane is faulted SYNCHRONOUSLY
    // here (one `MADV_WILLNEED` burst + sequential touch + best-effort
    // mlock): every embed below and every draft/verify embed then reads a
    // resident page instead of paying a cold ~190 us NVMe fault mid-step
    // (the live 26-40 ms step spikes). `FERRITE_NO_PREFAULT=1` skips both
    // warmers for A/B. The multi-GiB PLE n-gram table is warmed on a
    // BACKGROUND thread (see below) so startup wall-clock does not regress.
    let prefault_on = std::env::var_os("FERRITE_NO_PREFAULT").is_none();
    if prefault_on {
        if let Some(plane) = lookup.codes_plane_bytes(&rad) {
            let rep = ferrite_runtime::ple_exact::prefault_plane_opts(plane, 1, true);
            let mem_avail = ferrite_runtime::ple_exact::mem_available_bytes();
            println!(
                "prefault token_embd: {:.2} GiB in {:.0} ms ({})",
                rep.bytes as f64 / (1u64 << 30) as f64,
                rep.ms,
                format_prefault_diag(&rep, mem_avail),
            );
        }
    }
    let mut rows: Vec<Vec<u16>> = Vec::with_capacity(prompt_ids.len());
    for &t in &prompt_ids {
        let mut row = vec![0u16; cfg.hidden_size];
        lookup
            .embed_token_bf16(&rad, t, &mut row)
            .map_err(|e| format!("embed token {t}: {e}"))?;
        rows.push(row);
    }

    let plan = WeightUploadPlan::build(&rad, ferrite_hal::R9700_PROFILE.vram_bytes)
        .map_err(|e| format!("upload plan: {e}"))?;
    // Wave 17 Slice B: the arena is sized from the REPACKED device layout
    // (w4nl streams grow beyond their file spans), and the weight region
    // is reserved past the activation scratch so the upload can never
    // stomp the live planes.
    let (_dev_entries, dev_total) = ferrite_runtime::layer_bindings::compute_device_layout(&rad, &plan)
        .map_err(|e| format!("device layout: {e}"))?;
    let weight_span = plan.vram_total_bytes.max(dev_total);
    let exact = !args.lean_graph;
    // The exact trunk chunks the prefill (<= 8 tokens), so the backend's
    // scratch only needs to cover one chunk; the lean path keeps the
    // single-shot prefill. Wave 29A: `--batch-seqs C` decodes C lockstep
    // sequences at batch width T = C. Wave 38B/39B: with `--dflash2` the
    // verify step submits ONE batched T = C * 8 block, so the capacity is
    // the widest of the three launches. Computed BEFORE the scratch probe
    // so the probe mirrors the real carve geometry.
    let max_t = if exact {
        exact_live_max_t(prompt_ids.len(), args.batch_seqs, args.dflash2)
    } else {
        prompt_ids.len()
    };
    let scratch_floor = {
        use ferrite_hal::arena::VramArenaPlanner;
        use ferrite_runtime::layer_bindings::{
            ActivationScratchLayout, ExactScratchLayout, qsa_pages_from_env,
        };
        let mut planner = VramArenaPlanner::new(usize::MAX);
        let layout = ActivationScratchLayout::carve(&mut planner, &cfg, max_t)
            .map_err(|e| format!("scratch probe: {e}"))?;
        let mut floor = layout.total_bytes();
        if exact {
            // The exact trunk carves its own per-seq state scratch AFTER
            // the compact one (the same geometry `new_with_bindings_exact`
            // carves: `max_t` rows and `args.batch_seqs` per-seq state
            // slots); the capacity formula must cover both. The DFlash2
            // snapshot planes are a separate setup-time `VramBuffer::alloc`
            // outside the arena, so they need no arena reserve.
            let exact_layout = ExactScratchLayout::carve_exact_batched(
                &mut planner,
                &cfg,
                max_t,
                args.batch_seqs,
                // Wave 78A: the SAME `FERRITE_MAX_CONTEXT` resolution the
                // backend carves with (default 256 pages; 655360 ->
                // 163,840 pages).
                qsa_pages_from_env(),
            )
            .map_err(|e| format!("exact scratch probe: {e}"))?;
            floor += exact_layout.total_bytes();
        }
        floor
    };
    let weight_reserve = scratch_floor.max(WEIGHT_RESERVE_SLACK);
    let capacity = weight_span as usize + weight_reserve + LIVE_ARENA_SLACK;
    println!(
        "arena: repacked weights {weight_span} B ({:.2} GiB) + {weight_reserve} B weight-region \
         reserve + {LIVE_ARENA_SLACK} B slack = {capacity} B",
        weight_span as f64 / (1u64 << 30) as f64
    );
    let kernels = LoadedKernelTable::load(&rt).map_err(|e| format!("kernel table: {e}"))?;
    let mut backend = if exact {
        Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            capacity,
            &cfg,
            max_t,
            args.batch_seqs,
            &plan,
            Some(&rad),
        )
    } else {
        Gfx1201LiveBackend::new_with_bindings(rt.clone(), kernels, capacity, &cfg, max_t, &plan, Some(&rad))
    }
    .map_err(|e| format!("live backend: {e}"))?;
    // Wave 27A: the exact trunk runs the zero-sync GPU PLE path by
    // default — the CPU-only n-gram gatherer (table + hash constants, no
    // 32 MB projection dequant) feeds the five on-tape GPU PLE launches.
    let ple_gatherer = exact.then(|| PleNgramGatherer::new(&rad));
    // Wave 47B: warm the PLE n-gram table (multi-GiB host-read mmap; every
    // gather row faults here) on a BACKGROUND thread that overlaps the
    // weight upload + binding + prefill. 8 touch workers keep the NVMe queue
    // deep. The handle is joined before each decode loop, so no decode step
    // can start while a table page is still on its way in. `mlock` is skipped
    // (the table dwarfs RLIMIT_MEMLOCK; page-cache residency is enough).
    let mut ple_warmer: Option<std::thread::JoinHandle<()>> = None;
    if prefault_on {
        if let Some(g) = ple_gatherer.as_ref() {
            let table = g.table_slice();
            // Carry (addr, len) as usize: the .rad mmap outlives this
            // function's decode loops, and the handle is joined before them.
            let (addr, len) = (table.as_ptr() as usize, table.len());
            ple_warmer = std::thread::Builder::new()
                .name("ple-prefault".to_string())
                .spawn(move || {
                    let plane = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                    let rep = ferrite_runtime::ple_exact::prefault_plane_opts(plane, 8, false);
                    eprintln!(
                        "ferrited: prefault ple_ngram: {:.2} GiB in {:.0} ms (mlocked={} no-mlock)",
                        rep.bytes as f64 / (1u64 << 30) as f64,
                        rep.ms,
                        rep.mlocked,
                    );
                })
                .ok();
        }
    }
    let bindings = backend
        .bindings()
        .as_ref()
        .ok_or("live backend carries no bindings")?;
    println!(
        "scale bindings: {} companion scale tables bound (device layout {} B)",
        bindings.scale_addrs.len(),
        bindings.total_repacked_vram_bytes,
    );
    println!(
        "arena: base {:#x} capacity {capacity} B, weight region +{} B (the Wave 19 fault diagnosis prints the base so a KFD faulting address can be localized)",
        backend.arena().base_ptr(),
        backend.weight_region_offset(),
    );
    // Encoding-aware streaming upload: every tensor is repacked on the fly
    // in <= 64 MiB staging chunks before memcpy_htod_async.
    let upload_t0 = std::time::Instant::now();
    let uploaded = backend
        .upload_weights(&rad, &plan)
        .map_err(|e| format!("weight upload: {e}"))?;
    let upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;
    let gib_per_s = uploaded as f64 / (1u64 << 30) as f64 / (upload_ms / 1000.0).max(1e-9);
    eprintln!(
        "ferrited: live gfx1201: streamed {uploaded} B of repacked device bytes into a {capacity} B \
         arena in {upload_ms:.0} ms ({gib_per_s:.2} GiB/s)"
    );

    let ctrl = StepControlSlot::default();
    let embed_ref: Vec<&[u16]> = rows.iter().map(|r| r.as_slice()).collect();
    let graph = if args.lean_graph {
        "lean (212 launches)".to_string()
    } else if args.dflash2 {
        "exact trunk + dflash2 spec (T=8 verify blocks, 5-layer drafter)".to_string()
    } else if args.batch_seqs > 1 {
        format!(
            "exact trunk, batch-seqs {} (T={} lockstep decode, grouped-M16 MoE; 731 tape steps / 730 GPU launches at T=1)",
            args.batch_seqs, args.batch_seqs
        )
    } else {
        "exact trunk (730 GPU launches at T=1, 890 at T=5; 731/891 tape steps with the PLE gather host step)".to_string()
    };
    println!("decode graph: {graph}");
    // ---- Wave 32A: lossless 5-layer DFlash2 speculative decode ----
    // Chain mode only (exact trunk, one sequence). Each step drafts 7
    // tokens with the merged Dflash2Runner, verifies them as ONE T = 8
    // trunk block [anchor, d0..d6], commits the accepted prefix plus the
    // bonus token, and restores the persistent trunk state to the exact
    // post-(n_commit - 1) state via the per-token GDN snapshots + the
    // conv-history gather. Output is bit-identical to plain T = 1 greedy.
    if args.dflash2 {
        use ferrite_hal::hip_ffi::VramBuffer;
        use ferrite_runtime::dflash2_runner::{
            Dflash2BatchScratch, Dflash2Bindings, Dflash2KernelTable, Dflash2Runner,
            Dflash2Scratch, DF_BATCH_SCRATCH_CAP, DF_BLOCK, DF_HIDDEN, DF_SCRATCH_CAP,
        };
        const MASK_TOKEN: u32 = 248077; // draft.dflash_config.mask_token_id
        backend
            .enable_dflash2_spec()
            .map_err(|e| format!("enable_dflash2_spec: {e}"))?;
        let zero_copy_gdn = std::env::var("FERRITE_NO_ZEROCOPY_GDN")
            .map(|v| v != "1")
            .unwrap_or(true);
        backend.set_zero_copy_gdn_restore(zero_copy_gdn);
        // Wave 73B: at c == 1 with zero-copy GDN restore, restore only copies
        // conv (1.5 MiB) + PLE (36 KiB); running inline on main_stream avoids
        // cross-stream hipEventRecord / hipStreamWaitEvent sync overhead.
        if args.batch_seqs == 1
            && zero_copy_gdn
            && std::env::var_os("FERRITE_RESTORE_OVERLAP").is_none()
        {
            backend.set_restore_overlap(false);
        }
        let taps_dev = backend
            .exact_dfsrc_taps_dev()
            .ok_or("exact scratch carries no dfsrc_taps plane")?;
        // The drafter bindings resolve over the REPACKED device layout:
        // every dflash.* entry is a raw kind (affine / fwht128 / plain),
        // so its device span is byte-identical to the file span and the
        // plane sub-offsets carry over unchanged.
        let (dev_entries, _dev_total) =
            ferrite_runtime::layer_bindings::compute_device_layout(&rad, &plan)
                .map_err(|e| format!("device layout: {e}"))?;
        let mut df_placements = Vec::new();
        for p in plan.placements.iter().filter(|p| {
            p.name.starts_with("dflash.") || p.name == "output.weight"
        }) {
            let dev = dev_entries
                .iter()
                .find(|d| d.entry_idx == p.entry_idx)
                .ok_or(format!("{} has no device placement", p.name))?;
            let mut q = p.clone();
            q.vram_offset = Some(dev.device_offset);
            df_placements.push(q);
        }
        let df_plan = ferrite_weights::WeightUploadPlan {
            placements: df_placements,
            vram_total_bytes: 0,
            ple_table: None,
        };
        let wbase = backend.arena().base_ptr() as u64 + backend.weight_region_offset();
        let bindings = Dflash2Bindings::resolve(&rad, &df_plan, wbase)
            .map_err(|e| format!("dflash bindings: {e}"))?;
        // A second kernel-table load: `Dflash2KernelTable` holds `&'k
        // HipFunction` refs and the backend owns its table; loading the
        // same HSACO bundles again (one-time, ~50 ms) avoids re-borrowing
        // the backend for the whole run.
        let df_kernels =
            LoadedKernelTable::load(&rt).map_err(|e| format!("dflash kernel table: {e}"))?;
        let kfn = |name: &str| {
            df_kernels
                .kernel(name)
                .map_err(|e| format!("kernel {name}: {e}"))
        };
        let ktab = Dflash2KernelTable {
            rmsnorm: kfn("ferrite_dflash_rmsnorm_bf16")?,
            qknorm_rope: kfn("ferrite_dflash_qknorm_rope_h128")?,
            cross_self_attn: kfn("ferrite_dflash_cross_self_attn_h128")?,
            swiglu: kfn("ferrite_dflash_swiglu_bf16")?,
            draft_head: kfn("ferrite_dflash_draft_head_u2_argmax")?,
            draft_head_batched: kfn("ferrite_dflash_draft_head_u2_argmax_t7")?,
            draft_head_r4: kfn("ferrite_dflash_draft_head_u2_argmax_r4")?,
            partial_fold: kfn("ferrite_dflash_partial_fold")?,
            rmsnorm_quant: kfn("ferrite_dflash_rmsnorm_quant_i8")?,
            swiglu_quant: kfn("ferrite_dflash_swiglu_quant_i8")?,
            fwht_quant: kfn("ferrite_dflash_fwht_quant_i8")?,
            affine_gemm: kfn("ferrite_dflash_affine_i8_gemm")?,
            affine_gemm_t8: kfn("ferrite_dflash_affine_i8_gemm_t8")?,
            add_bf16: kfn("ferrite_dflash_add_bf16")?,
            copy_bf16: kfn("ferrite_dflash_copy_bf16")?,
            bf16_gemm: kfn("ferrite_dflash_bf16_gemm_t8")?,
            conv: kfn("ferrite_dflash_conv_bf16")?,
            draft_head_topk: kfn("ferrite_dflash_draft_head_u2_topk_r4")?,
            topk_merge: kfn("ferrite_dflash_topk_merge")?,
            topk_rank: kfn("ferrite_dflash_topk_rank")?,
            select: kfn("ferrite_dflash_select")?,
            rerank: kfn("ferrite_dflash_rerank_i8")?,
            draft_head_topk_batch: kfn("ferrite_dflash_draft_head_u2_topk_r4_batch")?,
            select_seqs: kfn("ferrite_dflash_select_seqs")?,
            bf16_gemm_t32: kfn("ferrite_dflash_bf16_gemm_t32")?,
            w45_wmma: kfn("ferrite_w45_dflash_i8_wmma")?,
            draft_head_topk_listed: kfn("ferrite_dflash_draft_head_u2_topk_r4_listed")?,
            draft_head_topk_batch_listed: kfn("ferrite_dflash_draft_head_u2_topk_r4_batch_listed")?,
        };
        backend.open_setup_window();
        // Wave 38B: ONE independent drafter instance per sequence (each
        // owns its sliding-window K/V + scratch); the block-embedding
        // staging plane is shared — the drafts run back-to-back on the
        // one stream. c = 1 keeps the Wave 33B single-runner behaviour.
        let c = args.batch_seqs;
        let mut sbufs = Vec::with_capacity(c);
        let mut runners: Vec<Dflash2Runner<'_>> = Vec::with_capacity(c);
        for _ in 0..c {
            let sbuf = VramBuffer::alloc(&rt, DF_SCRATCH_CAP)
                .map_err(|e| format!("dflash scratch: {e}"))?;
            let mut splanner = ferrite_hal::arena::VramArenaPlanner::new(DF_SCRATCH_CAP);
            let scratch = Dflash2Scratch::carve(sbuf.ptr() as u64, &mut splanner)
                .map_err(|e| format!("dflash scratch carve: {e}"))?;
            runners.push(
                Dflash2Runner::new(rt.clone(), backend.stream_handle(), ktab, bindings.clone(), scratch)
                    .map_err(|e| format!("dflash runner: {e}"))?,
            );
            sbufs.push(sbuf);
        }
        let _ = &sbufs; // the scratch backing lives with the runners
        // Wave 39A: ONE shared batch-draft staging plane set (attached to
        // runners[0]); the batched draft reads it for all sequences.
        let bbuf = VramBuffer::alloc(&rt, DF_BATCH_SCRATCH_CAP)
            .map_err(|e| format!("dflash batch scratch: {e}"))?;
        let mut bplanner = ferrite_hal::arena::VramArenaPlanner::new(DF_BATCH_SCRATCH_CAP);
        let batch_scratch = Dflash2BatchScratch::carve(bbuf.ptr() as u64, &mut bplanner)
            .map_err(|e| format!("dflash batch carve: {e}"))?;
        runners[0].set_batch_scratch(batch_scratch);
        // Block embedding staging: PER SEQUENCE, row 0 = anchor, rows 1..7
        // = MASK (the verified DFlash2 block layout; the runner rewrites
        // rows 1..7). The batched draft needs all C blocks resident at once.
        let ebuf = VramBuffer::alloc(&rt, c * DF_BLOCK * DF_HIDDEN * 2)
            .map_err(|e| format!("block emb: {e}"))?;
        let ebuf_ptrs: Vec<u64> =
            (0..c).map(|s| ebuf.ptr() as u64 + s as u64 * DF_BLOCK as u64 * DF_HIDDEN as u64 * 2)
                .collect();
        backend.freeze_allocs();
        let mut block_host = vec![0u16; DF_BLOCK * DF_HIDDEN];
        let mut mask_row = vec![0u16; DF_HIDDEN];
        lookup
            .embed_token_bf16(&rad, MASK_TOKEN, &mut mask_row)
            .map_err(|e| format!("mask embedding: {e}"))?;
        for r in 1..DF_BLOCK {
            block_host[r * DF_HIDDEN..(r + 1) * DF_HIDDEN].copy_from_slice(&mask_row);
        }
        // Wave 44B: `--warmup-runs N` runs N complete warm-up generations
        // (trunk state planes + drafter windows reset before each run,
        // timings discarded) before the final timed generation, mirroring a
        // persistent warm server (warm hipGraphs + warm OS page cache). N = 0
        // (default) keeps the exact cold-start behavior.
        let n_warm = args.warmup_runs;
        for warm in 0..=n_warm {
            let quiet = warm < n_warm;
            macro_rules! say {
                ($($arg:tt)*) => {
                    if !quiet {
                        println!($($arg)*);
                    }
                };
            }
            reset_decode_state(&mut backend, c)
                .map_err(|e| format!("reset_decode_state: {e}"))?;
            for r in runners.iter_mut() {
                r.reset_window_state();
            }
            let wstart = std::time::Instant::now();
            // Prefill: the same <= 8-token chunks PER SEQUENCE (chain mode —
            // each sequence writes its OWN state slot via `set_seq_slot`, the
            // way `--batch-seqs` lockstep prefill does), ingesting each
            // chunk's trunk taps into that sequence's drafter window right
            // after the chunk runs. c = 1 takes the single-chain path exactly
            // as before.
            let mut ple_states: Vec<PleState> = (0..c).map(|_| PleState::cold()).collect();
            let mut pos: Vec<usize> = vec![0usize; c];
            let mut gen_seqs: Vec<Vec<u32>> = (0..c).map(|_| Vec::new()).collect();
            let t0 = std::time::Instant::now();
            // Wave 41C: prefill runs the tap-capture tape (plain in-place GDN
            // kernels commit gdn_state_all / gdn_conv_state_all directly; the
            // 5 DFlash2 tap gathers still fill dfsrc_taps for the ingest).
            backend.set_spec_anchor_mode(false);
            for s in 0..c {
                if c > 1 {
                    backend
                        .set_seq_slot(s as u32)
                        .map_err(|e| format!("seq slot {s}: {e}"))?;
                }
                let mut first = 0u32;
                // Wave 39B: chunk at EXACT_PREFILL_CHUNK, not max_t (which is
                // C * 8 for the spec verify); the trunk prefill stays <= 8
                // tokens per launch (PLE conv window).
                for (ci, chunk) in prompt_ids.chunks(EXACT_PREFILL_CHUNK).enumerate() {
                    let hi = pos[s] + chunk.len();
                    let refs: Vec<&[u16]> =
                        rows[pos[s]..hi].iter().map(|r| r.as_slice()).collect();
                    let ids: Vec<i64> = chunk.iter().map(|&t| t as i64).collect();
                    let ple_arg = ple_gatherer
                        .as_ref()
                        .map(|p| PleSeam::Gpu(p, &mut ple_states[s]));
                    let out = backend
                        .execute_exact_trunk_step_with_embeddings(
                            ctrl,
                            &refs,
                            &ids,
                            pos[s],
                            ple_arg,
                        )
                        .map_err(|e| format!("spec prefill chunk {ci} seq {s}: {e}"))?;
                    runners[s]
                        .ingest_context_taps(taps_dev, chunk.len(), hi)
                        .map_err(|e| format!("spec prefill ingest {ci} seq {s}: {e}"))?;
                    first = out.last().ok_or("spec prefill produced no argmax token")?.0;
                    pos[s] = hi;
                }
                gen_seqs[s].push(first);
                runners[s].note_prompt_tokens(&prompt_ids);
                runners[s].note_context_token(first);
            }
            if c > 1 {
                runners[0].note_prompt_tokens(&prompt_ids);
                runners[0].note_context_token(gen_seqs[0][0]);
            }
            // Wave 41C: back to the anchor-replay verify tape for the decode loop.
            backend.set_spec_anchor_mode(true);
            let ttft = t0.elapsed();
            say!(
                "prefill: {:.1} ms ({} prompt tokens x {c} sequence(s), taps ingested)",
                ttft.as_secs_f64() * 1000.0,
                prompt_ids.len()
            );
            if c > 1 {
                let first = gen_seqs[0][0];
                if !gen_seqs.iter().all(|g| g[0] == first) {
                    return Err(format!(
                        "batch prefill diverged: first tokens {:?}",
                        gen_seqs.iter().map(|g| g[0]).collect::<Vec<_>>()
                    ));
                }
                // Wave 33A: the prefill graphs are keyed by seq_slot; decode
                // runs the multi-seq spec tape under slot 0.
                backend
                    .set_batch_seqs(c)
                    .map_err(|e| format!("set_batch_seqs {c}: {e}"))?;
                backend
                    .set_seq_slot(0)
                    .map_err(|e| format!("seq slot reset: {e}"))?;
            }
            // Wave 47B: no decode step may start while a PLE table page is
            // still on its way in (the first join consumes the warmer; the
            // pages stay resident for every later warm-up/timed run).
            if let Some(h) = ple_warmer.take() {
                let _ = h.join();
            }
            if prefault_on {
                backend.set_ple_prefaulted(true);
            }
            let embd_plane = if prefault_on {
                lookup.codes_plane_bytes(&rad)
            } else {
                None
            };
            let embd_vocab = embd_plane.map_or(0, |p| p.len() / (cfg.hidden_size * 2));
            let embd_aligned = embd_plane.is_some_and(|p| {
                cfg!(target_endian = "little")
                    && (p.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>())
            });
            let decode_start = std::time::Instant::now();
            let (mut steps, mut accepted, mut drafted) = (0u64, 0u64, 0u64);
            // Wave 56B: the adaptive stop rule (default off = fixed 7-draft
            // block). Fresh per generation; deterministic, so runs stay
            // reproducible. Wave 57B: one estimator PER sequence; the packed
            // verify block width is 1 + max(K_seq) over the active sequences.
            let mut adapt: Option<Vec<AdaptiveDraft>> = if args.adaptive_draft {
                Some((0..c).map(|_| AdaptiveDraft::with_hold(args.adaptive_hold)).collect())
            } else {
                None
            };
            let (mut k_sum, mut k_n) = (0u64, 0u64);
            let (mut draft_ms_sum, mut verify_ms_sum) = (0f64, 0f64);
            // Wave 35B: steady-state sums excluding the first two steps (the
            // HIP graph capture warmup dominates them).
            let (mut ss_draft, mut ss_verify, mut ss_n) = (0f64, 0f64, 0u64);
            // Wave 34B: pre-allocated draft/verify buffers — ZERO per-step Vec
            // allocations in the while loop.
            // Wave 47B: the anchor embeds stage through ONE pinned (page-
            // locked) buffer instead of a pageable Vec: hipMemcpyHtoDAsync
            // from pinned memory enqueues without the runtime's bounce-
            // buffer staging wait, removing a per-step host sync bubble from
            // the draft window.
            let mut arow_pinned = PinnedHost::alloc(&rt, DF_HIDDEN * 2)
                .map_err(|e| format!("anchor pinned staging: {e}"))?;
            let mut vrows: Vec<Vec<u16>> = (0..c * DF_BLOCK)
                .map(|_| vec![0u16; cfg.hidden_size])
                .collect();
            let mut blocks: Vec<Vec<u32>> = vec![Vec::with_capacity(DF_BLOCK); c];
            let mut n_commits = vec![0usize; c];
            let mut ks = vec![0usize; c];
            let mut positions = vec![0u32; c * DF_BLOCK];
            let mut anchors_h = vec![0u32; c];
            let mut ids: Vec<i64> = Vec::with_capacity(c * DF_BLOCK);
            let mut pre_ids: Vec<[i64; 2]> = vec![[0i64; 2]; c];
            let mut active: Vec<bool> = vec![false; c];
            // Wave 75C live wiring: CPU suffix/n-gram side drafter
            // (`FERRITE_SUFFIX_DRAFT=1`, C=1 only). When the suffix table finds a
            // full `k_draft`-token continuation (`match_len >= 3`), skip the
            // entire ~1.2 ms GPU DFlash2 draft pass and verify the suffix
            // proposal directly (~59 ns CPU lookup; target verify stays 100%
            // lossless greedy).
            let suffix_enabled = c == 1
                && std::env::var("FERRITE_SUFFIX_DRAFT").map(|v| v == "1").unwrap_or(false);
            // Wave 76B: the online DraftPolicy (`--draft-policy` or
            // `FERRITE_DRAFT_POLICY=1`, C=1 only). Per round it arbitrates
            // between (a) verifying a suffix/series lookup proposal with the
            // GPU DFlash2 draft skipped, (b) the GPU draft at a policy-chosen
            // width, and (c) a plain T=1 round when plain decode beats
            // drafting on low-acceptance prose.
            let policy_enabled = c == 1
                && (args.draft_policy
                    || std::env::var("FERRITE_DRAFT_POLICY").map(|v| v == "1").unwrap_or(false));
            let mut suffix_drafter: Option<ferrite_runtime::SuffixDrafter> =
                if suffix_enabled || policy_enabled {
                    let mut sd = ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16);
                    sd.append(&prompt_ids);
                    if let Some(&first_tok) = gen_seqs[0].first() {
                        sd.append(&[first_tok]);
                    }
                    Some(sd)
                } else {
                    None
                };
            let mut policy: Option<ferrite_runtime::DraftPolicy> = if policy_enabled {
                Some(ferrite_runtime::DraftPolicy::new(DF_BLOCK, 0.03, true, 0.0))
            } else {
                None
            };
            let mut suffix_buf = [0u32; DF_BLOCK];
            let mut series_buf = [0u32; DF_BLOCK];
            let mut suffix_hits = 0u64;
            let mut series_hits = 0u64;
            let mut plain_steps = 0u64;
            // Wave 76B: tokenizer callbacks for `propose_series`' arithmetic
            // number stepping ("id": 101, 102, 103...). `piece` accepts only
            // single-token decimal strings; multi-token numbers propose
            // nothing (the verify stays lossless either way).
            let tok_bytes = |t: u32| -> Option<&str> { tok.token_text(t) };
            let tok_piece = |s: &str| -> Option<u32> {
                let ids = tok.encode(s);
                if ids.len() == 1 { Some(ids[0]) } else { None }
            };
            let mut mask_uploaded = false;
            // Wave 54B: env-gated breakdown probe (FERRITE_W54B_PROBE=1). Syncs
            // after the spec restore and after the batched ingest enqueue to
            // attribute the steady draft-window tail (the +1.40 ms that
            // steps 2..N pay over step 1). Probe mode only: the syncs
            // serialize the stream, so the printed draft_ms reads clean.
            let probe_tail = std::env::var_os("FERRITE_W54B_PROBE").is_some();
            while gen_seqs.iter().any(|g| g.len() < args.max_tokens) {
                steps += 1;
                // Compute k_draft up front so the suffix side-drafter knows
                // the exact verify width before deciding whether to skip GPU
                // DFlash2 drafting.
                let k_draft = adapt.as_ref().map_or(DF_BLOCK - 1, |ads| {
                    for (s, g) in gen_seqs.iter().enumerate() {
                        active[s] = g.len() < args.max_tokens;
                    }
                    batch_k(ads, &active)
                });
                let mut block_len = 1 + k_draft;
                // --- draft: Wave 39A — upload all C anchor rows, then ONE
                // batched draft (one draft-head weight pass, one D2H + sync),
                // or skip GPU entirely when a lookup proposal wins. ---
                let d0 = std::time::Instant::now();
                let mut used_suffix = false;
                let mut used_series = false;
                let mut used_plain = false;
                let mut lookup_match = 0usize;
                let mut policy_gpu_t: Option<usize> = None;
                if let Some(pol) = policy.as_mut() {
                    // Wave 76B: the policy arbitrates before any GPU draft.
                    if !pol.draft_next() {
                        // (c) plain round: verify the anchor row alone (T=1).
                        used_plain = true;
                        plain_steps += 1;
                        block_len = 1;
                        let anchor = *gen_seqs[0].last().unwrap();
                        anchors_h[0] = anchor;
                        blocks[0].clear();
                        blocks[0].push(anchor);
                    } else {
                        let generated = gen_seqs[0].len() - 1;
                        let sd = suffix_drafter
                            .as_mut()
                            .expect("policy_enabled wires the suffix drafter");
                        // Wave 77A: series-first priority — a repeating
                        // numbered layout steps its number instead of the
                        // n-gram copying an earlier row's stale number.
                        let (lookup_k, m_lu, lookup_from_series) = lookup_series_first(
                            sd,
                            generated,
                            k_draft,
                            &mut suffix_buf,
                            &mut series_buf,
                            &tok_bytes,
                            &tok_piece,
                        );
                        lookup_match = m_lu;
                        let pick = pol.choose(DF_BLOCK, lookup_k, lookup_match);
                        if pick.lookup && lookup_k > 0 {
                            // (a) skip the GPU draft: verify the lookup
                            // proposal at the policy-chosen width.
                            let t = pick.t.clamp(2, lookup_k + 1).min(block_len);
                            let anchor = *gen_seqs[0].last().unwrap();
                            anchors_h[0] = anchor;
                            blocks[0].clear();
                            blocks[0].push(anchor);
                            blocks[0].extend_from_slice(&suffix_buf[..t - 1]);
                            block_len = t;
                            if lookup_from_series {
                                used_series = true;
                                series_hits += 1;
                            } else {
                                used_suffix = true;
                                suffix_hits += 1;
                            }
                        } else {
                            // (b) GPU draft at the policy-chosen width.
                            policy_gpu_t = Some(pick.t.max(2).min(block_len));
                        }
                    }
                } else if let Some(ref mut sd) = suffix_drafter {
                    // Wave 77A: series-first priority (see `lookup_series_first`).
                    let generated = gen_seqs[0].len() - 1;
                    let (k_lu, m_lu, from_series) = lookup_series_first(
                        sd,
                        generated,
                        k_draft,
                        &mut suffix_buf,
                        &mut series_buf,
                        &tok_bytes,
                        &tok_piece,
                    );
                    // A series layout wins at width; a plain n-gram match
                    // must also be deep enough to trust (Wave 75C rule).
                    let use_it = k_lu >= k_draft && (from_series || m_lu >= 5);
                    if use_it {
                        let anchor = *gen_seqs[0].last().unwrap();
                        anchors_h[0] = anchor;
                        blocks[0].clear();
                        blocks[0].push(anchor);
                        blocks[0].extend_from_slice(&suffix_buf[..k_draft]);
                        if from_series {
                            used_series = true;
                            series_hits += 1;
                        } else {
                            used_suffix = true;
                            suffix_hits += 1;
                        }
                    }
                }
                if !used_suffix && !used_series && !used_plain {
                    for s in 0..c {
                        let anchor = *gen_seqs[s].last().unwrap();
                        anchors_h[s] = anchor;
                        let arow = unsafe {
                            std::slice::from_raw_parts_mut(
                                arow_pinned.as_mut_ptr() as *mut u16,
                                DF_HIDDEN,
                            )
                        };
                        if cfg!(target_endian = "little")
                            && let Some(plane) = embd_plane
                            && (anchor as usize) < embd_vocab
                        {
                            let byte_off = anchor as usize * DF_HIDDEN * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    plane.as_ptr().add(byte_off),
                                    arow.as_mut_ptr().cast::<u8>(),
                                    DF_HIDDEN * 2,
                                );
                            }
                        } else {
                            lookup
                                .embed_token_bf16(&rad, anchor, arow)
                                .map_err(|e| format!("embed anchor {anchor}: {e}"))?;
                        }
                        let dst_blk = if c == 1 {
                            runners[0].scratch().blk
                        } else {
                            ebuf_ptrs[s]
                        };
                        rt.memcpy_htod_async(
                            dst_blk as *mut std::os::raw::c_void,
                            arow_pinned.as_ptr(),
                            DF_HIDDEN * 2,
                            backend.stream_handle(),
                        )
                        .map_err(|e| format!("anchor emb h2d: {e}"))?;
                        // rows 1..7 stay MASK (uploaded once on first GPU draft).
                        if !mask_uploaded {
                            rt.memcpy_htod_async(
                                (dst_blk + (DF_HIDDEN * 2) as u64) as *mut std::os::raw::c_void,
                                block_host[DF_HIDDEN..].as_ptr() as *const std::os::raw::c_void,
                                (DF_BLOCK - 1) * DF_HIDDEN * 2,
                                backend.stream_handle(),
                            )
                            .map_err(|e| format!("mask emb h2d: {e}"))?;
                        }
                    }
                    mask_uploaded = true;
                    if c == 1 {
                        let blk = runners[0].scratch().blk;
                        let draft = runners[0]
                            .draft_7_tokens_with_anchor(blk, pos[0], anchors_h[0])
                            .map_err(|e| format!("draft step {steps}: {e}"))?;
                        blocks[0].clear();
                        blocks[0].push(anchors_h[0]);
                        blocks[0].extend_from_slice(&draft);
                    } else {
                        let drafts_all = Dflash2Runner::draft_7_tokens_batch_with_anchors(
                            &mut runners, &ebuf_ptrs, &pos, &anchors_h,
                        )
                        .map_err(|e| format!("batched draft step {steps}: {e}"))?;
                        for s in 0..c {
                            blocks[s].clear();
                            blocks[s].push(anchors_h[s]);
                            blocks[s].extend_from_slice(&drafts_all[s]);
                        }
                    }
                    if args.adaptive_draft {
                        for blk in blocks.iter_mut() {
                            blk.truncate(block_len);
                        }
                    }
                    if let Some(t) = policy_gpu_t {
                        // Wave 76B (b): verify the GPU draft at the
                        // policy-chosen width.
                        block_len = t;
                        blocks[0].truncate(block_len);
                    }
                }
                if steps == 1 {
                    // Wave 47B: confirm the production trunk routing on the
                    // first draft: Some(0x1f) = WMMA twin (expected for c>=2),
                    // None = scalar path (correct for c=1, a regression for c>=2).
                    say!(
                        "dflash2 trunk routing (c={c}): {:?}",
                        runners[0].wmma_routing()
                    );
                    if let Some((base_len, ctx_cap, n_listed, noted)) =
                        runners[0].draft_vocab_info()
                    {
                        say!(
                            "dflash2 draft_vocab: base={base_len} ctx_cap={ctx_cap} \
                             n_listed={n_listed} noted={noted}"
                        );
                    }
                }
                let draft_ms = d0.elapsed().as_secs_f64() * 1000.0;
                draft_ms_sum += draft_ms;
                drafted += c as u64 * block_len as u64 - c as u64;
                k_sum += k_draft as u64;
                k_n += 1;
                // --- verify: ONE batched T = C * 8 step, row-major
                // [seq][block]; each sequence's chain rides its own positions
                // in its own KV pool slot (Wave 38B). ---
                let v0 = std::time::Instant::now();
                ids.clear();
                let mut refs_stack: [&[u16]; 32] = [&[]; 32];
                let mut ref_idx = 0usize;
                let arow_slice = if c == 1 && !used_suffix && !used_series && !used_plain {
                    Some(unsafe {
                        std::slice::from_raw_parts(
                            arow_pinned.as_ptr() as *const u16,
                            DF_HIDDEN,
                        )
                    })
                } else {
                    None
                };
                if embd_aligned && let Some(plane) = embd_plane {
                    for (s, blk) in blocks.iter().enumerate() {
                        for (t, &tok) in blk.iter().enumerate() {
                            let row_ref: &[u16] = if t == 0
                                && let Some(arow_s) = arow_slice
                            {
                                arow_s
                            } else if (tok as usize) < embd_vocab {
                                let byte_off = tok as usize * cfg.hidden_size * 2;
                                unsafe {
                                    std::slice::from_raw_parts(
                                        plane.as_ptr().add(byte_off).cast::<u16>(),
                                        cfg.hidden_size,
                                    )
                                }
                            } else {
                                return Err(format!(
                                    "verify block token {tok} out of vocab {embd_vocab}"
                                ));
                            };
                            refs_stack[ref_idx] = row_ref;
                            ref_idx += 1;
                            ids.push(tok as i64);
                            positions[s * block_len + t] = (pos[s] + t) as u32;
                        }
                    }
                } else {
                    for (s, blk) in blocks.iter().enumerate() {
                        for (t, &tok) in blk.iter().enumerate() {
                            let row = &mut vrows[s * block_len + t];
                            if cfg!(target_endian = "little")
                                && let Some(plane) = embd_plane
                                && (tok as usize) < embd_vocab
                            {
                                let byte_off = tok as usize * cfg.hidden_size * 2;
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        plane.as_ptr().add(byte_off),
                                        row.as_mut_ptr().cast::<u8>(),
                                        cfg.hidden_size * 2,
                                    );
                                }
                            } else {
                                lookup
                                    .embed_token_bf16(&rad, tok, row)
                                    .expect("verify block embedding");
                            }
                            ids.push(tok as i64);
                            positions[s * block_len + t] = (pos[s] + t) as u32;
                        }
                    }
                    for r in &vrows[..c * block_len] {
                        refs_stack[ref_idx] = r.as_slice();
                        ref_idx += 1;
                    }
                }
                for (s, ps) in ple_states.iter().enumerate() {
                    pre_ids[s] = ps.ids;
                }
                let ple_arg = ple_gatherer
                    .as_ref()
                    .map(|p| PleSeam::GpuSpecBatched(p, &mut ple_states, block_len));
                backend
                    .wait_spec_restore()
                    .map_err(|e| format!("wait restore step {steps}: {e}"))?;
                let out = backend
                    .execute_exact_trunk_step_positions(
                        ctrl,
                        &refs_stack[..ref_idx],
                        &ids,
                        &positions[..c * block_len],
                        ple_arg,
                    )
                    .map_err(|e| format!("verify step {steps}: {e}"))?;
                // Wave 35B: the verify step's GPU work is complete when `out`
                // returns (it reads the argmax results back itself), so the
                // clock stops here — no extra full-GPU stall. The restore below
                // queues on the same stream as the ingests, the next anchor
                // H2Ds and the next drafts, so it runs back-to-back without a
                // host sync bubble.
                let verify_ms = v0.elapsed().as_secs_f64() * 1000.0;
                verify_ms_sum += verify_ms;
                if steps > 2 {
                    ss_draft += draft_ms;
                    ss_verify += verify_ms;
                    ss_n += 1;
                }
                // --- per-sequence acceptance + independent rollback ---
                for s in 0..c {
                    let budget = args.max_tokens.saturating_sub(gen_seqs[s].len());
                    let trunk = &out[s * block_len..(s + 1) * block_len];
                    let drafts = &blocks[s][1..];
                    let mut k = 0usize;
                    while k < drafts.len() && drafts[k] == trunk[k].0 {
                        k += 1;
                    }
                    ks[s] = k;
                    n_commits[s] = (k + 1).min(budget);
                    // Wave 46A: a finished sequence (budget 0) commits
                    // nothing; do not inflate accept stats with its
                    // discarded draft matches.
                    if budget > 0 {
                        accepted += k as u64;
                        // Wave 56B: feed the adaptive estimator this
                        // verify's outcome (drafted K, accepted k).
                        if let Some(ads) = adapt.as_mut() {
                            ads[s].observe(k_draft, k);
                        }
                    }
                }
                let t_rest = std::time::Instant::now();
                backend
                    .restore_spec_state_seqs(&n_commits, block_len)
                    .map_err(|e| format!("restore step {steps}: {e}"))?;
                let mut restore_tail_ms = 0f64;
                if probe_tail {
                    backend
                        .sync_stream()
                        .map_err(|e| format!("probe restore sync: {e}"))?;
                    restore_tail_ms = t_rest.elapsed().as_secs_f64() * 1e3;
                }
                let mut ing_n = [0usize; 4];
                let mut ing_start = [0usize; 4];
                for s in 0..c {
                    let k = ks[s];
                    let n_commit = n_commits[s];
                    // Wave 46A: a finished sequence (n_commit 0) has no
                    // committed rows: skip the tap ingest (n_ctx 0 is not
                    // a valid ingest), the token pushes and the position
                    // advance. The restore above already treats slot 0 as
                    // dead.
                    if n_commit == 0 {
                        continue;
                    }
                    // Set the committed PLE id window: the next verify block
                    // starts with the bonus token, so the window must end at
                    // the last committed draft (`ids[0]` newest). The seam
                    // advanced the window by the whole block; the caller
                    // OVERWRITES it with the committed pair (Wave 32A).
                    ple_states[s].ids = if k >= 1 {
                        [blocks[s][k] as i64, blocks[s][k - 1] as i64]
                    } else {
                        [blocks[s][0] as i64, pre_ids[s][0]]
                    };
                    // Wave 51B: record the ingest instead of launching the
                    // per-sequence chain; ONE batched pass queues after the
                    // loop (the draft window used to pay the GPU tail of C
                    // sequential 13-launch ingest bursts).
                    ing_n[s] = n_commit;
                    ing_start[s] = pos[s] + n_commit;
                    for &(tok, _) in &out[s * block_len..s * block_len + n_commit] {
                        gen_seqs[s].push(tok);
                        runners[s].note_context_token(tok);
                        if s == 0
                            && let Some(ref mut sd) = suffix_drafter
                        {
                            sd.append(&[tok]);
                        }
                        if c > 1 && s > 0 {
                            runners[0].note_context_token(tok);
                        }
                    }
                    pos[s] += n_commit;
                }
                let t_ing = std::time::Instant::now();
                if c == 1 {
                    if ing_n[0] > 0 {
                        runners[0]
                            .ingest_context_taps(taps_dev, ing_n[0], ing_start[0])
                            .map_err(|e| format!("ingest step {steps}: {e}"))?;
                    }
                } else {
                    Dflash2Runner::ingest_context_taps_batch(
                        &mut runners,
                        taps_dev,
                        &ing_n[..c],
                        &ing_start[..c],
                    )
                    .map_err(|e| format!("batched ingest step {steps}: {e}"))?;
                }
                if probe_tail {
                    rt.stream_synchronize(backend.stream_handle())
                        .map_err(|e| format!("probe ingest sync: {e}"))?;
                    say!(
                        "  probe tail step {steps}: restore={restore_tail_ms:.3} ms \
                         ingest={:.3} ms",
                        t_ing.elapsed().as_secs_f64() * 1e3
                    );
                }
                // Wave 76B: feed the measured round back into the policy.
                // `observe` trains the per-width cost model + the lookup
                // acceptance buckets; `observe_round` trains the draft-vs-
                // plain regime EMAs (lookup rounds are neither: they skip
                // the GPU draft without paying a plain round).
                if let Some(pol) = policy.as_mut() {
                    let step_ms = d0.elapsed().as_secs_f64() * 1e3;
                    let used_lookup = used_suffix || used_series;
                    pol.observe(used_lookup, block_len, ks[0], lookup_match, step_ms);
                    pol.observe_round(
                        !used_plain,
                        !used_plain && !used_lookup,
                        block_len,
                        n_commits[0],
                        step_ms,
                    );
                }
                say!(
                    "step {steps}: drafted {} committed {:?} (totals {:?}) \
                     draft_ms={draft_ms:.3} verify_ms={verify_ms:.3}",
                    c * k_draft,
                    n_commits,
                    gen_seqs.iter().map(|g| g.len()).collect::<Vec<_>>(),
                );
            }
            let decode_secs = decode_start.elapsed().as_secs_f64();
            let decode_toks: usize = gen_seqs.iter().map(|g| g.len() - 1).sum();
            let accept_rate = if drafted > 0 {
                100.0 * accepted as f64 / drafted as f64
            } else {
                0.0
            };
            let texts: Vec<String> = gen_seqs.iter().map(|g| tok.decode(g)).collect();
            if c > 1 {
                let identical = texts.windows(2).all(|w| w[0] == w[1]);
                if !identical {
                    say!("output texts: {texts:?}");
                    return Err(format!(
                        "batch check: {c} sequences produced DIVERGENT output"
                    ));
                }
                say!("batch check: {c} sequences produce IDENTICAL output");
            }
            say!("output text: {}", texts[0]);
            say!(
                "spec_stats: steps={steps} accepted_drafts={accepted} total_drafted={drafted} \
                 accept_rate={accept_rate:.1}% avg_tokens_per_step={:.2} \
                 avg_draft_ms={:.3} avg_verify_ms={:.3}",
                decode_toks as f64 / steps.max(1) as f64,
                draft_ms_sum / steps.max(1) as f64,
                verify_ms_sum / steps.max(1) as f64,
            );
            if args.adaptive_draft && k_n > 0 {
                say!(
                    "adaptive_draft: avg_drafts_verified_per_step={:.2} final_K={}",
                    k_sum as f64 / k_n as f64,
                    adapt
                        .as_ref()
                        .map_or(0, |ads| ads.iter().map(|a| a.next_k()).max().unwrap_or(0))
                );
            }
            if suffix_enabled {
                say!("suffix_draft: hits={suffix_hits}/{steps}");
            }
            if policy_enabled {
                let final_pause = policy.as_ref().map_or(0, |p| p.pause_len());
                say!(
                    "draft_policy: suffix_hits={suffix_hits} series_hits={series_hits} \
                     plain_steps={plain_steps} final_pause={final_pause}"
                );
            }
            // Wave 35B: steady-state (post graph-capture) averages, steps 1-2 out.
            if ss_n > 0 {
                say!(
                    "spec_stats_steady: steps={} steady_draft_ms={:.3} steady_verify_ms={:.3} \
                     steady_step_ms={:.3}",
                    ss_n,
                    ss_draft / ss_n as f64,
                    ss_verify / ss_n as f64,
                    (ss_draft + ss_verify) / ss_n as f64,
                );
            }
            say!(
                "live one-shot complete: graph=exact trunk + dflash2 spec prompt_tokens={} \
                 generated={} ttft={:.1} ms decode={:.2} tok/s per-req, {:.2} tok/s aggregate \
                 ({} verify steps) upload={upload_ms:.0} ms ({gib_per_s:.2} GiB/s) \
                 (max_tokens={})",
                prompt_ids.len(),
                decode_toks + c,
                ttft.as_secs_f64() * 1000.0,
                decode_toks as f64 / c as f64 / decode_secs.max(1e-9),
                decode_toks as f64 / decode_secs.max(1e-9),
                steps,
                args.max_tokens,
            );
            if quiet {
                println!(
                    "warmup {}/{}: {:.1} ms (timings discarded)",
                    warm + 1,
                    n_warm,
                    wstart.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        return Ok(());
    }

    // Wave 44B: `--warmup-runs N` (exact trunk): N complete warm-up
    // generations with the trunk state planes zeroed between runs, timings
    // discarded, then the final timed generation. N = 0 = unchanged.
    let n_warm = if exact { args.warmup_runs } else { 0 };
    for warm in 0..=n_warm {
        let quiet = warm < n_warm;
        macro_rules! say {
            ($($arg:tt)*) => {
                if !quiet {
                    println!($($arg)*);
                }
            };
        }
        if n_warm > 0 {
            reset_decode_state(&mut backend, args.batch_seqs.max(1))
                .map_err(|e| format!("reset_decode_state: {e}"))?;
        }
        let wstart = std::time::Instant::now();
        // Prefill: the exact trunk runs the prompt in <= 8-token chunks
        // (per-token conv / gated-norm stages), tracking `start_pos` across
        // chunks; the last chunk's last row is the first generated token.
        // Wave 29A: `--batch-seqs C` runs ONE chain prefill per sequence —
        // each writes its OWN state slot (`set_seq_slot`) — then the decode
        // loop runs the C sequences in lockstep at batch width T = C.
        // The lean path keeps the single batched step.
        let t0 = std::time::Instant::now();
        let c = args.batch_seqs;
        let mut gen_seqs: Vec<Vec<u32>> = Vec::with_capacity(c);
        let mut ple_states: Vec<PleState> = Vec::with_capacity(c);
        let mut start_pos = 0usize;
        if exact {
            for s in 0..c {
                backend
                    .set_seq_slot(s as u32)
                    .map_err(|e| format!("seq slot {s}: {e}"))?;
                let mut ple_state_s = PleState::cold();
                let mut pos_s = 0usize;
                let mut prefill_last = 0u32;
                for (ci, chunk) in rows.chunks(EXACT_PREFILL_CHUNK).enumerate() {
                    let refs: Vec<&[u16]> = chunk.iter().map(|r| r.as_slice()).collect();
                    let hi = ((ci + 1) * EXACT_PREFILL_CHUNK).min(prompt_ids.len());
                    let ids: Vec<i64> =
                        prompt_ids[ci * EXACT_PREFILL_CHUNK..hi]
                            .iter()
                            .map(|&t| t as i64)
                            .collect();
                    let ple_arg =
                        ple_gatherer.as_ref().map(|p| PleSeam::Gpu(p, &mut ple_state_s));
                    let out = backend
                        .execute_exact_trunk_step_with_embeddings(ctrl, &refs, &ids, pos_s, ple_arg)
                        .map_err(|e| format!("prefill chunk {ci} seq {s}: {e}"))?;
                    pos_s += chunk.len();
                    prefill_last = out.last().ok_or("prefill produced no argmax token")?.0;
                }
                start_pos = pos_s;
                ple_states.push(ple_state_s);
                gen_seqs.push(vec![prefill_last]);
            }
            if c > 1 {
                let first = gen_seqs[0][0];
                if !gen_seqs.iter().all(|g| g[0] == first) {
                    return Err(format!(
                        "batch prefill diverged: first tokens {:?}",
                        gen_seqs.iter().map(|g| g[0]).collect::<Vec<_>>()
                    ));
                }
                backend
                    .set_batch_seqs(c)
                    .map_err(|e| format!("set_batch_seqs {c}: {e}"))?;
            }
        } else {
            let out = backend
                .execute_decode_step_with_embeddings(ctrl, &embed_ref)
                .map_err(|e| format!("prefill step: {e}"))?;
            let first = out.last().ok_or("prefill produced no argmax token")?.0;
            gen_seqs = (0..c).map(|_| vec![first]).collect();
        }
        let ttft = t0.elapsed();
        say!(
            "prefill: {:.1} ms ({} prompt tokens x {c} sequence(s))",
            ttft.as_secs_f64() * 1000.0,
            rows.len()
        );
        // Decode: one lockstep batched step per token until the budget is
        // spent (T = C rows, grouped-M16 MoE at T >= 2); per-step latency
        // printed live, the aggregate + per-request rates at the end. Every
        // sequence must produce the SAME token each step (identical prompts,
        // greedy decode): a divergence fails the run closed.
        // Wave 47B: join the PLE table warmer before the first decode step
        // (prefill's per-row MADV_WILLNEED bursts already covered the prompt
        // rows; decode's random rows need the whole table resident).
        if let Some(h) = ple_warmer.take() {
            let _ = h.join();
        }
        if prefault_on {
            backend.set_ple_prefaulted(true);
        }
        let decode_start = std::time::Instant::now();
        let mut step_latencies_ms: Vec<f64> = Vec::with_capacity(args.max_tokens);
        while gen_seqs[0].len() < args.max_tokens {
            let mut rows_batch: Vec<Vec<u16>> = Vec::with_capacity(c);
            let mut ids_batch: Vec<i64> = Vec::with_capacity(c);
            for s in 0..c {
                let next_input = *gen_seqs[s].last().unwrap();
                let mut row = vec![0u16; cfg.hidden_size];
                lookup
                    .embed_token_bf16(&rad, next_input, &mut row)
                    .map_err(|e| format!("embed generated token {next_input}: {e}"))?;
                rows_batch.push(row);
                ids_batch.push(next_input as i64);
            }
            let refs: Vec<&[u16]> = rows_batch.iter().map(|r| r.as_slice()).collect();
            let step_t0 = std::time::Instant::now();
            let out = if exact {
                let o = backend
                    .execute_exact_trunk_step_with_embeddings(
                        ctrl,
                        &refs,
                        &ids_batch,
                        start_pos,
                        ple_gatherer
                            .as_ref()
                            .map(|p| PleSeam::GpuBatched(p, &mut ple_states[..])),
                    )
                    .map_err(|e| format!("decode step: {e}"))?;
                start_pos += 1;
                o
            } else {
                backend
                    .execute_decode_step_with_embeddings(ctrl, &refs)
                    .map_err(|e| format!("decode step: {e}"))?
            };
            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            step_latencies_ms.push(step_ms);
            let toks: Vec<u32> = out.iter().map(|o| o.0).collect();
            if !toks.windows(2).all(|w| w[0] == w[1]) {
                return Err(format!(
                    "batched decode diverged at step {}: {:?}",
                    step_latencies_ms.len(),
                    toks
                ));
            }
            for s in 0..c {
                gen_seqs[s].push(toks[s]);
            }
            say!(
                "step {}: {step_ms:.1} ms -> token {} (all {c} sequences agree)",
                step_latencies_ms.len(),
                toks[0]
            );
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();
        let decode_toks = gen_seqs[0].len() - 1;
        let avg_step_ms = if step_latencies_ms.is_empty() {
            0.0
        } else {
            step_latencies_ms.iter().sum::<f64>() / step_latencies_ms.len() as f64
        };
        let agg_toks = c * decode_toks;
        say!("output text: {}", tok.decode(&gen_seqs[0]));
        if c > 1 {
            let identical = gen_seqs.windows(2).all(|w| w[0] == w[1]);
            say!(
                "batch check: {c} sequences {} (first token {})",
                if identical { "produce IDENTICAL output" } else { "DIVERGED" },
                gen_seqs[0][0]
            );
        }
        say!(
            "live one-shot complete: graph={graph} prompt_tokens={} generated={} (x{c} seq) \
             ttft={:.1} ms avg_step={avg_step_ms:.1} ms \
             decode={:.2} tok/s per-req, {:.2} tok/s aggregate ({} decode steps x {c}) \
             upload={upload_ms:.0} ms ({gib_per_s:.2} GiB/s) (max_tokens={})",
            prompt_ids.len(),
            gen_seqs[0].len(),
            ttft.as_secs_f64() * 1000.0,
            decode_toks as f64 / decode_secs.max(1e-9),
            agg_toks as f64 / decode_secs.max(1e-9),
            decode_toks,
            args.max_tokens,
        );
        if quiet {
            println!(
                "warmup {}/{}: {:.1} ms (timings discarded)",
                warm + 1,
                n_warm,
                wstart.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    Ok(())
}

fn run_prompt(args: &Args) -> Result<(), String> {
    if args.live_gpu {
        run_prompt_live(args)
    } else {
        run_prompt_dry(args)
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    // One-shot generation exits instead of serving; its live path runs the
    // ADR 0004 gate chain itself (fail-closed exit 1).
    if args.prompt.is_some() {
        if let Err(msg) = run_prompt(&args) {
            eprintln!("ferrited: {msg}");
            std::process::exit(1);
        }
        return;
    }

    // Fail-closed before anything can touch a GPU device (ADR 0004).
    if let Err(msg) = live_gpu_guard(args.live_gpu, std::env::var("FERRITE_REQUIRE_GPU").ok().as_deref()) {
        eprintln!("ferrited: {msg}");
        std::process::exit(2);
    }

    let result = if args.check {
        run_check(&args)
    } else if args.live_gpu {
        run_live_serve(&args)
    } else {
        run_serve(&args)
    };
    if let Err(msg) = result {
        eprintln!("ferrited: {msg}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_gpu_fails_closed_without_require_gpu() {
        // Missing or non-"1" FERRITE_REQUIRE_GPU: refuse with the ADR 0004
        // explanation and exit non-zero; no GPU device is ever touched.
        let err = live_gpu_guard(true, None).expect_err("missing FERRITE_REQUIRE_GPU must refuse");
        assert!(err.contains("FERRITE_REQUIRE_GPU=1"), "{err}");
        assert!(err.contains("flock /tmp/ferrite-gfx1201.lock"), "{err}");
        assert!(live_gpu_guard(true, Some("0")).is_err());
        assert!(live_gpu_guard(true, Some("yes")).is_err());
        // The env var admits the run; the flock gate comes next in
        // run_live_serve, still before any device use.
        assert!(live_gpu_guard(true, Some("1")).is_ok());
        // Without --live-gpu the dry-run/model paths are unaffected.
        assert!(live_gpu_guard(false, None).is_ok());
    }

    #[test]
    fn live_gpu_requires_model_and_excludes_dry_run() {
        let args = parse_args(&[
            "--live-gpu".to_string(),
            "--model".to_string(),
            "/tmp/does-not-need-to-exist.rad".to_string(),
        ])
        .expect("--live-gpu with --model parses");
        assert!(args.live_gpu);
        assert!(parse_args(&["--live-gpu".to_string()]).is_err(), "--model is required");
        assert!(
            parse_args(&["--live-gpu".to_string(), "--dry-run".to_string()]).is_err(),
            "--live-gpu and --dry-run are mutually exclusive"
        );
    }

    #[test]
    fn dflash2_allows_batch_seqs_up_to_four() {
        // Wave 38B: `--dflash2 --batch-seqs C` (C = 1..=4) parses.
        for c in 1..=4usize {
            let args = parse_args(&[
                "--prompt".to_string(),
                "hi".to_string(),
                "--live-gpu".to_string(),
                "--dflash2".to_string(),
                "--batch-seqs".to_string(),
                c.to_string(),
            ])
            .unwrap_or_else(|e| panic!("--dflash2 --batch-seqs {c} must parse: {e}"));
            assert!(args.dflash2);
            assert_eq!(args.batch_seqs, c);
        }
        // C = 5..=16 stays refused for dflash2 (T_total = C*8 > 32).
        assert!(parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--live-gpu".to_string(),
            "--dflash2".to_string(),
            "--batch-seqs".to_string(),
            "5".to_string(),
        ])
        .is_err());
        // --lean-graph stays mutually exclusive with --dflash2.
        assert!(parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--live-gpu".to_string(),
            "--dflash2".to_string(),
            "--lean-graph".to_string(),
        ])
        .is_err());
    }

    #[test]
    fn warmup_runs_parses_and_validates() {
        // Wave 44B: --warmup-runs <N> parses for --prompt --live-gpu; the
        // default is 0 (unchanged cold-start behavior); invalid values or
        // combinations are rejected.
        let base = |extra: &[&str]| {
            let mut v = vec![
                "--prompt".to_string(),
                "hi".to_string(),
                "--live-gpu".to_string(),
            ];
            v.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&v)
        };
        assert_eq!(base(&[]).unwrap().warmup_runs, 0, "default 0");
        assert_eq!(
            base(&["--warmup-runs", "3"]).unwrap().warmup_runs,
            3,
            "positive integer accepted"
        );
        assert!(base(&["--warmup-runs", "0"]).is_err(), "0 is rejected");
        assert!(base(&["--warmup-runs", "x"]).is_err(), "non-numeric");
        assert!(base(&["--warmup-runs"]).is_err(), "missing value");
        assert!(
            parse_args(&[
                "--warmup-runs".to_string(),
                "2".to_string(),
                "--prompt".to_string(),
                "hi".to_string()
            ])
            .is_err(),
            "--warmup-runs requires --live-gpu"
        );
        assert!(
            base(&["--lean-graph", "--warmup-runs", "2"]).is_err(),
            "--warmup-runs is exact-trunk only"
        );
    }

    #[test]
    fn prompt_parses_with_defaults_and_gate_rules() {
        // Backwards compat: the daemon paths keep their old rules.
        let args = parse_args(&["--dry-run".to_string()]).expect("serve dry-run still parses");
        assert_eq!(args.max_tokens, DEFAULT_MAX_TOKENS);
        assert!(args.prompt.is_none());
        // --prompt --live-gpu parses without --model: the live path opens
        // the .rad only after the GPU gates pass (fail-closed first).
        let args = parse_args(&[
            "--prompt".to_string(),
            "hello".to_string(),
            "--live-gpu".to_string(),
        ])
        .expect("--prompt --live-gpu parses without --model");
        assert_eq!(args.prompt.as_deref(), Some("hello"));
        assert_eq!(args.max_tokens, DEFAULT_MAX_TOKENS);
        // --max-tokens overrides the default; 0 is refused.
        let args = parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--dry-run".to_string(),
            "--max-tokens".to_string(),
            "8".to_string(),
        ])
        .expect("--max-tokens parses");
        assert_eq!(args.max_tokens, 8);
        assert!(parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--max-tokens".to_string(),
            "0".to_string(),
        ])
        .is_err());
        // --prompt without --dry-run or --live-gpu is refused.
        assert!(parse_args(&["--prompt".to_string(), "hi".to_string()]).is_err());
    }

    #[test]
    fn vram_preflight_fails_closed_below_21gib() {
        const GIB: u64 = 1 << 30;
        // Below the floor: refusal names the measured free VRAM and the
        // 21.00 GiB requirement (live service active, GPU untouched).
        let err = vram_preflight((3 * GIB) + (300 << 20))
            .expect_err("3.29 GiB free must refuse");
        assert!(err.starts_with("FAIL-CLOSED: gfx1201 free VRAM 3.29 GiB < 21.00 GiB required"), "{err}");
        assert!(err.contains("GPU untouched"), "{err}");
        // One byte below the floor still refuses; the floor and above admit.
        assert!(vram_preflight(21 * GIB - 1).is_err());
        assert_eq!(vram_preflight(21 * GIB).unwrap(), 21 * GIB);
        assert!(vram_preflight(29 * GIB).is_ok());
    }

    #[test]
    fn lean_graph_parses_only_with_live_gpu_prompt() {
        // Default: the full-trunk graph (lean_graph false).
        let args = parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--live-gpu".to_string(),
        ])
        .expect("full-trunk default parses");
        assert!(!args.lean_graph, "--lean-graph is opt-in");
        // Opt-in flag parses.
        let args = parse_args(&[
            "--prompt".to_string(),
            "hi".to_string(),
            "--live-gpu".to_string(),
            "--lean-graph".to_string(),
        ])
        .expect("--lean-graph parses with --prompt --live-gpu");
        assert!(args.lean_graph);
        // Without --live-gpu the comparison flag is refused (the dry-run
        // one-shot has no lean/full graph choice).
        assert!(
            parse_args(&[
                "--prompt".to_string(),
                "hi".to_string(),
                "--dry-run".to_string(),
                "--lean-graph".to_string(),
            ])
            .is_err(),
            "--lean-graph needs --live-gpu"
        );
    }

    #[test]
    fn exact_live_max_t_covers_the_widest_launch() {
        // Plain chain prefill: one <= 8-token chunk.
        assert_eq!(exact_live_max_t(5, 1, false), 5);
        // Wave 32A chain spec: the verify block is always T = 8.
        assert_eq!(exact_live_max_t(5, 1, true), 8);
        // Wave 38B C = 4 spec: one batched verify of C * 8 = 32 rows.
        assert_eq!(exact_live_max_t(5, 4, true), 32);
        // Wave 29A lockstep decode: T = C rows.
        assert_eq!(exact_live_max_t(5, 16, false), 16);
        // Chunked prefill caps at EXACT_PREFILL_CHUNK rows.
        assert_eq!(exact_live_max_t(32, 1, false), 8);
    }

    // ---- Wave 56B: adaptive K_draft (AdaptiveDraft controller) ----

    #[test]
    fn adaptive_draft_flag_parses_and_validates() {
        let base = |extra: &[&str]| -> Result<Args, String> {
            let mut argv: Vec<String> = ["--live-gpu", "--prompt", "hi", "--dflash2"]
                .iter().map(|s| s.to_string()).collect();
            argv.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&argv)
        };
        assert!(!base(&[]).unwrap().adaptive_draft, "default off");
        assert!(base(&["--adaptive-draft"]).unwrap().adaptive_draft);
        // Requires --dflash2.
        let mut argv: Vec<String> =
            ["--live-gpu", "--prompt", "hi", "--adaptive-draft"]
                .iter().map(|s| s.to_string()).collect();
        assert!(parse_args(&argv).is_err(), "adaptive needs dflash2");
        argv.push("--dflash2".to_string());
        argv.push("--batch-seqs".to_string());
        argv.push("4".to_string());
        assert!(parse_args(&argv).is_ok(), "Wave 57B: adaptive works at C=4 now");
    }

    #[test]
    fn adaptive_draft_starts_at_max_depth() {
        // Optimistic prior = 0.8: 0.8^7 = 0.2097 >= 0.1, so a
        // fresh chain drafts the full block.
        assert_eq!(AdaptiveDraft::default().next_k(), 7);
    }

    #[test]
    fn adaptive_draft_halflife_collapse_is_hand_computed() {
        // All-reject verifies: after one half-life (16) every a_d = 0.8 *
        // 2^-1 = 0.4; products: 0.4, 0.16, 0.064 -> stop = 2. After two
        // half-lives a_d = 0.8 * 2^-2 = 0.2; products: 0.2, 0.04 -> stop =
        // 1. The 8-verify hold gates each move. Wave 78B: min_k = 1 here
        // exposes the RAW stop rule; the clamp is tested separately.
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, 1);
        for _ in 0..8 {
            ad.observe(7, 0);
        }
        // At 8 observes a_d = 0.8 * 2^-0.5; prod_4 = 0.8^4 * 2^-2 =
        // 0.1024 >= 0.1 and prod_5 < 0.1 -> the first legal move is 4.
        assert_eq!(ad.next_k(), 4);
        for _ in 0..8 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 2);
        for _ in 0..8 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 1);
    }

    #[test]
    fn adaptive_draft_hold_blocks_early_moves() {
        // Seven all-reject verifies compute a deeper stop but the hold
        // (8 verifies) must keep the depth at 7.
        let mut ad = AdaptiveDraft::default();
        for _ in 0..7 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 7);
    }

    #[test]
    fn adaptive_draft_perfect_acceptance_stays_deep() {
        let mut ad = AdaptiveDraft::default();
        for _ in 0..50 {
            ad.observe(7, 7);
        }
        assert_eq!(ad.next_k(), 7);
    }

    #[test]
    fn adaptive_draft_positional_collapse() {
        // Exactly 3 of 7 accepted every step: a_1..a_3 -> 1, a_4 -> 0, so
        // the product falls under 0.1 at position 4 -> stop = 3 (raw rule,
        // min_k = 1; the Wave 78B clamp floor is tested separately).
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, 1);
        for _ in 0..60 {
            ad.observe(7, 3);
        }
        assert_eq!(ad.next_k(), 3);
    }

    // ---- Wave 57B: tunable hold + C=4 wiring ----

    #[test]
    fn adaptive_hold_parses_and_validates() {
        let base = |extra: &[&str]| -> Result<Args, String> {
            let mut argv: Vec<String> =
                ["--live-gpu", "--prompt", "hi", "--dflash2", "--adaptive-draft"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
            argv.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&argv)
        };
        assert_eq!(base(&[]).unwrap().adaptive_hold, ADAPT_HOLD, "default hold unchanged");
        assert_eq!(base(&["--adaptive-hold", "4"]).unwrap().adaptive_hold, 4);
        assert!(base(&["--adaptive-hold", "0"]).is_err(), "hold must be >= 1");
        assert!(base(&["--adaptive-hold", "65"]).is_err(), "hold must be <= 64");
        assert!(base(&["--adaptive-hold", "x"]).is_err(), "hold must be a number");
        // --adaptive-hold without --adaptive-draft is refused (fail-closed).
        let argv: Vec<String> =
            ["--live-gpu", "--prompt", "hi", "--dflash2", "--adaptive-hold", "4"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        assert!(parse_args(&argv).is_err(), "hold needs --adaptive-draft");
    }

    #[test]
    fn adaptive_draft_batch_seqs4_now_parses() {
        // Wave 57B: the C=1-only restriction is lifted; dflash2 still caps
        // the batch at 4 sequences.
        let argv: Vec<String> = [
            "--live-gpu",
            "--prompt",
            "hi",
            "--dflash2",
            "--adaptive-draft",
            "--batch-seqs",
            "4",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(parse_args(&argv).unwrap().adaptive_draft, "C=4 adaptive allowed");
        let argv: Vec<String> = [
            "--live-gpu",
            "--prompt",
            "hi",
            "--dflash2",
            "--adaptive-draft",
            "--batch-seqs",
            "5",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(parse_args(&argv).is_err(), "dflash2 still caps at 4");
    }

    #[test]
    fn adaptive_hold_4_moves_at_step_4_hand_computed() {
        // a_d after n all-reject verifies = 0.8 * 2^(-n/16). At n = 4:
        // a = 0.8 * 2^-0.25 = 0.672717; products: 0.6727, 0.4525, 0.3044,
        // 0.2048, 0.1378, 0.0927 -> stop = 5. With hold 4 the first legal
        // move lands at verify 4 (short 32-64 token generations adapt by
        // step 4-5 instead of step 9). Wave 78B: min_k pinned to the default
        // floor (5) so the env override cannot race this hand computation.
        let mut ad = AdaptiveDraft::with_min(4, ADAPT_MIN_K);
        for _ in 0..3 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 7, "hold gates the move until verify 4");
        ad.observe(7, 0);
        assert_eq!(ad.next_k(), 5);
    }

    #[test]
    fn adaptive_batch_k_takes_max_over_active_sequences() {
        // Wave 57B C=4 rule: every sequence verifies the SAME packed block
        // of 1 + max(K_seq) rows; finished sequences drop out of the max.
        let a = AdaptiveDraft::default(); // k = 7
        let mut b = AdaptiveDraft::with_min(1, 1); // moves immediately, raw rule
        let mut c = AdaptiveDraft::with_min(1, 1);
        let mut d = AdaptiveDraft::with_min(1, 1);
        for _ in 0..16 {
            b.observe(7, 0);
        }
        assert_eq!(b.next_k(), 2, "two half-lives of rejects -> stop 2");
        for _ in 0..32 {
            c.observe(7, 0);
        }
        assert_eq!(c.next_k(), 1);
        for _ in 0..64 {
            d.observe(7, 7);
        }
        assert_eq!(d.next_k(), 7, "full acceptance stays deep");
        let ads = [a, b, c, d];
        assert_eq!(batch_k(&ads, &[true, true, true, true]), 7, "max(7,2,1,7) = 7");
        assert_eq!(batch_k(&ads, &[false, true, true, false]), 2, "max over active only");
        assert_eq!(batch_k(&ads, &[true, false, false, false]), 7);
    }

    #[test]
    fn adaptive_draft_recovers_when_deep_drafts_start_passing() {
        // Collapse on rejections, then full acceptance: the estimate must
        // climb back (probe recovery) within a few half-lives.
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, 1);
        for _ in 0..48 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 1);
        for _ in 0..48 {
            ad.observe(7, 7);
        }
        assert!(ad.next_k() >= 4, "depth must recover, got {}", ad.next_k());
    }

    // ---- Wave 78B: ADAPT_MIN_K clamp + serve cap + prefix cache ----

    #[test]
    fn adaptive_min_k_default_floor_blocks_the_t5_cliff() {
        // Wave 78B / Wave 89: ADAPT_MIN_K restored to 3 (T = 4, avoiding the
        // T = 3 unfused HC cliff while unlocking prewarmed T = 4..=8).
        assert_eq!(ADAPT_MIN_K, 3);
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, ADAPT_MIN_K);
        for _ in 0..16 {
            ad.observe(7, 0); // raw stop = 2 after one half-life
        }
        assert_eq!(ad.next_k(), 3, "floor clamps raw stop 2 -> 3 (T = 4)");
        for _ in 0..48 {
            ad.observe(7, 0); // raw stop = 1
        }
        assert_eq!(ad.next_k(), 3, "floor clamps stop 1 -> 3");
        // An explicit higher floor is honored.
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, 6);
        for _ in 0..64 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 6);
        // Out-of-range floors clamp into 1..=ADAPT_MAX_K.
        assert_eq!(AdaptiveDraft::with_min(8, 0).next_k(), ADAPT_MAX_K as usize + 0);
        assert_eq!(AdaptiveDraft::with_min(8, 0).min_k, 1);
        assert_eq!(AdaptiveDraft::with_min(8, 99).min_k, ADAPT_MAX_K);
    }

    #[test]
    fn adaptive_min_k_parses_env_with_default() {
        // SAFETY: only this test touches FERRITE_ADAPTIVE_MIN_K, and the other
        // adaptive tests build via with_min (no env read) or assert the
        // env-independent k = 7 start.
        unsafe { std::env::set_var("FERRITE_ADAPTIVE_MIN_K", "6") };
        assert_eq!(adapt_min_k(), 6);
        let mut ad = AdaptiveDraft::with_hold(ADAPT_HOLD);
        for _ in 0..32 {
            ad.observe(7, 0);
        }
        assert_eq!(ad.next_k(), 6, "explicit floor honored");
        unsafe { std::env::set_var("FERRITE_ADAPTIVE_MIN_K", "0") };
        assert_eq!(adapt_min_k(), ADAPT_MIN_K, "zero -> default");
        unsafe { std::env::set_var("FERRITE_ADAPTIVE_MIN_K", "8") };
        assert_eq!(adapt_min_k(), ADAPT_MIN_K, "above ADAPT_MAX_K -> default");
        unsafe { std::env::set_var("FERRITE_ADAPTIVE_MIN_K", "x") };
        assert_eq!(adapt_min_k(), ADAPT_MIN_K, "invalid -> default");
        unsafe { std::env::remove_var("FERRITE_ADAPTIVE_MIN_K") };
        assert_eq!(adapt_min_k(), ADAPT_MIN_K, "unset -> default");
    }

    #[test]
    fn adaptive_conf_gate_truncates_hard_tokens_and_expands_bursts() {
        let low = [0.35f32, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20];
        assert_eq!(optimal_k_from_conf_c1(&low, 7, 3, 256, 0.90), 3);

        let mid_drop = [0.95f32, 0.92, 0.90, 0.88, 0.20, 0.20, 0.20];
        assert_eq!(optimal_k_from_conf_c1(&mid_drop, 7, 3, 256, 0.90), 4);

        let high_burst = [0.99f32, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92];
        assert_eq!(optimal_k_from_conf_c1(&high_burst, 7, 3, 68_000, 0.90), 7);

        let mixed_c4 = [
            [0.95f32, 0.95, 0.95, 0.95, 0.5, 0.5, 0.5],
            [0.50, 0.50, 0.50, 0.50, 0.5, 0.5, 0.5],
            [0.50, 0.50, 0.50, 0.50, 0.5, 0.5, 0.5],
            [0.50, 0.50, 0.50, 0.50, 0.5, 0.5, 0.5],
        ];
        assert_eq!(optimal_k_from_conf_batch(&mixed_c4, &[false; 4], 4, 4, 3, 0.90), 3);

        let hot_c4 = [[0.96f32, 0.96, 0.96, 0.96, 0.5, 0.5, 0.5]; 4];
        assert_eq!(optimal_k_from_conf_batch(&hot_c4, &[false; 4], 4, 4, 3, 0.90), 4);

        // Online confidence calibration shrinks gamma on overconfident drafts
        // and stays near 0.90 when drafter confidences match true acceptance.
        let mut ad_over = AdaptiveDraft::with_min(ADAPT_HOLD, 1);
        let over_conf = [0.65f32; 7];
        for _ in 0..24 {
            ad_over.observe_with_confs(3, 0, Some(&over_conf));
        }
        assert!(
            ad_over.calibrated_gamma(0.90) <= 0.60,
            "overconfident drafter should shrink gamma, got {}",
            ad_over.calibrated_gamma(0.90)
        );
        let mut ad_good = AdaptiveDraft::with_min(ADAPT_HOLD, 1);
        let good_conf = [0.80f32; 7];
        for _ in 0..24 {
            ad_good.observe_with_confs(4, 3, Some(&good_conf));
        }
        assert!(
            ad_good.calibrated_gamma(0.90) >= 0.85,
            "well-calibrated drafter should stay >= 0.85, got {}",
            ad_good.calibrated_gamma(0.90)
        );
    }

    #[test]
    fn adaptive_mle_recovers_from_k3_censoring_and_respects_c4_mtile_cliff() {
        // 1. Regression test for censoring lock-in: collapse to k=3 on rejects,
        // then observe perfect 3/3 accepts (`drafted = 3`, NOT 7). The unbiased
        // censored MLE `p_hat` must climb back toward 1.0 and unlock k=7 at C=1!
        let mut ad = AdaptiveDraft::with_min(ADAPT_HOLD, ADAPT_MIN_K);
        for _ in 0..32 {
            ad.observe(3, 0);
        }
        assert_eq!(ad.optimal_k_c1(100), 3, "low acceptance stays at k=3");
        for _ in 0..24 {
            ad.observe(3, 3);
        }
        assert!(ad.p_hat() > 0.85, "censored MLE must recover p_hat, got {}", ad.p_hat());
        assert_eq!(ad.optimal_k_c1(100), 7, "recovered high-accept C=1 must unlock k=7");

        // 2. Post-E11B dual-M-tile curve at C=4: moderate acceptance (p=0.60)
        // stays at k=3 (T=16), while high acceptance (p=0.90) jumps to k>=5.
        assert_eq!(optimal_k_batch(&[0.60, 0.60, 0.60, 0.60], 4, 3), 3);
        assert!(optimal_k_batch(&[0.90, 0.90, 0.90, 0.90], 4, 3) >= 5);
        // 3. Wave-drain C=2 stays inside the T<=16 M-tile and unlocks k>=5 at p=0.75.
        assert!(optimal_k_batch(&[0.75, 0.75], 2, 3) >= 5);
    }

    #[test]
    fn serve_max_prompt_tokens_parses_env_with_default() {
        // SAFETY: only this test touches FERRITE_MAX_CONTEXT.
        unsafe { std::env::remove_var("FERRITE_MAX_CONTEXT") };
        assert_eq!(serve_max_prompt_tokens(), DEFAULT_SERVE_MAX_PROMPT_TOKENS);
        assert_eq!(DEFAULT_SERVE_MAX_PROMPT_TOKENS, 655_360);
        unsafe { std::env::set_var("FERRITE_MAX_CONTEXT", "131072") };
        assert_eq!(serve_max_prompt_tokens(), 131_072);
        unsafe { std::env::set_var("FERRITE_MAX_CONTEXT", "0") };
        assert_eq!(serve_max_prompt_tokens(), DEFAULT_SERVE_MAX_PROMPT_TOKENS);
        unsafe { std::env::set_var("FERRITE_MAX_CONTEXT", "junk") };
        assert_eq!(serve_max_prompt_tokens(), DEFAULT_SERVE_MAX_PROMPT_TOKENS);
        unsafe { std::env::remove_var("FERRITE_MAX_CONTEXT") };
    }

    fn dummy_ckpt() -> RecurrentCheckpoint {
        RecurrentCheckpoint {
            gdn_state: vec![7u8; 8],
            gdn_conv_state: vec![8u8; 8],
            ple_conv_hist: vec![9u8; 8],
            qsa_idx_tail_k: vec![10u8; 8],
        }
    }

    #[test]
    fn sampler_respects_top_k_top_p_presence_penalty_and_exclude() {
        let cands = vec![(10u32, 10.0f32), (20, 9.0), (30, 8.0), (40, 1.0)];
        let mut seen = std::collections::HashMap::new();
        seen.insert(10, 1);
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 2,
            min_p: 0.0,
            presence_penalty: 2.0,
            ..SamplingParams::default()
        };
        // With presence_penalty=2.0 on token 10, scores become: 20->9.0, 10->8.0, 30->8.0, 40->1.0.
        // top_k=2 keeps only top 2; token 20 must be #1.
        let dist = build_target_dist(&cands, &params, &seen, None);
        assert_eq!(dist.len(), 2);
        assert_eq!(dist[0].0, 20);
        assert!((dist.iter().map(|p| p.1).sum::<f32>() - 1.0).abs() < 1e-5);
        // Exclude=Some(20) must never return 20.
        let mut rng = 12345u64;
        for _ in 0..32 {
            let pick = sample_from_topk(&cands, &params, &seen, Some(20), &mut rng, 99);
            assert_ne!(pick, 20);
        }

        // Frequency + repetition penalties compound linearly with repeat count.
        let mut seen_freq = std::collections::HashMap::new();
        seen_freq.insert(10, 10); // repeated 10 times -> -1.0 presence - 2.0 freq, plus /1.2 rep
        let params_fp = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 4,
            min_p: 0.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.2,
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        };
        // Token 10: 10.0/1.2 - 1.0 - 2.0 = 5.333 < token 30 (8.0) < token 20 (9.0).
        let dist_fp = build_target_dist(&cands, &params_fp, &seen_freq, None);
        assert_eq!(dist_fp[0].0, 20);
        assert_eq!(dist_fp[1].0, 30);
        assert_eq!(dist_fp[2].0, 10);
    }

    #[test]
    fn detect_verbatim_repeat_cycle_catches_loops_without_false_positives() {
        // 1. 28-token line repeated 5 times (= 140 tokens) -> caught!
        let line: Vec<u32> = (1000..1028).collect();
        let mut looped = vec![1, 2, 3, 4, 5];
        for _ in 0..5 {
            looped.extend_from_slice(&line);
        }
        let cyc = detect_verbatim_repeat_cycle(&looped).expect("5x 28-tok loop must trigger");
        assert_eq!(cyc.period, 28);
        assert_eq!(cyc.repeats, 5);
        assert_eq!(cyc.next_cycle_tok, 1000);

        // 2. Same line repeated only 4 times -> NOT triggered (stays below 5 repeats).
        let mut four_reps = vec![1, 2, 3];
        for _ in 0..4 {
            four_reps.extend_from_slice(&line);
        }
        assert_eq!(detect_verbatim_repeat_cycle(&four_reps), None);

        // 3. Numbered list ("row 1", "row 2", ..., "row 20") -> NOT triggered (changing counter).
        let mut numbered = Vec::new();
        for i in 1u32..=20 {
            numbered.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507, 508, 509, i]);
        }
        assert_eq!(detect_verbatim_repeat_cycle(&numbered), None);

        // 4. Single-token spam (96 identical tokens) -> caught!
        let spam = vec![42u32; 96];
        let cyc1 = detect_verbatim_repeat_cycle(&spam).expect("96x single-token spam must trigger");
        assert_eq!(cyc1.period, 1);
        assert_eq!(cyc1.repeats, 96);
        assert_eq!(cyc1.next_cycle_tok, 42);
    }

    fn ckpt_at(tokens: Vec<u32>) -> PrefixCheckpoint {
        PrefixCheckpoint {
            prefix_tokens: tokens,
            ckpt: dummy_ckpt(),
            ple_ids: [1, 2],
            first_token: Some(42),
            df_kv: None,
            qsa_kv: None,
            vram_pages: Vec::new(),
            hits: 0,
            is_boundary: false,
        }
    }

    fn dummy_qsa_kv(n_pages: usize, total_bytes: usize) -> ferrite_runtime::gfx1201_backend::QsaKvPrefixBackup {
        let k_len = total_bytes / 2;
        let v_len = total_bytes - k_len;
        ferrite_runtime::gfx1201_backend::QsaKvPrefixBackup {
            n_pages,
            k_pages: vec![vec![0u8; k_len]],
            v_pages: vec![vec![0u8; v_len]],
            k_scales: Vec::new(),
            v_scales: Vec::new(),
            blk_k: Vec::new(),
        }
    }

    #[test]
    fn prefix_cache_exact_hit_on_shared_system_prompt() {
        // Turn 1 prefilled P; the response extended the resident KV pages.
        // Turn 2's prompt starts with exactly P -> full skip.
        let p: Vec<u32> = (0..64).collect();
        let mut c = PrefixCheckpointCache::new(16);
        c.store(ckpt_at(p.clone()));
        let mut kv = p.clone();
        kv.extend_from_slice(&[900, 901, 902]); // turn 1's response
        c.set_active_kv(kv);
        let mut turn2 = p.clone();
        turn2.extend_from_slice(&[900, 901, 902, 7, 8, 9]); // + new user text
        assert_eq!(c.lookup_hit(&turn2), Some(64));
        // The exact same prompt hits at full length.
        assert_eq!(c.lookup_hit(&p), Some(64));
    }

    #[test]
    fn prefix_cache_partial_prefix_hit() {
        // Checkpoint at 8 tokens; the resident KV pages cover 16; the new
        // prompt shares 12 -> the hit clamps to the deepest checkpoint (8).
        let base: Vec<u32> = (0..16).collect();
        let mut c = PrefixCheckpointCache::new(16);
        c.store(ckpt_at(base[..8].to_vec()));
        c.store(ckpt_at(base.clone()));
        c.set_active_kv(base.clone());
        // Deeper checkpoint wins when both boundaries are intact.
        assert_eq!(c.lookup_hit(&base), Some(16));
        // New prompt shares only 12 tokens -> clamp to the 8-token checkpoint.
        let mut diverged = base[..12].to_vec();
        diverged.extend_from_slice(&[777, 778, 779, 780]);
        assert_eq!(c.lookup_hit(&diverged), Some(8));
        // KV pages cover only 8 -> the 16-token checkpoint is not resumable.
        c.set_active_kv(base[..8].to_vec());
        assert_eq!(c.lookup_hit(&base), Some(8));
        // Divergence before the checkpoint: no hit.
        let mut other = base.clone();
        other[3] = 999;
        assert_eq!(c.lookup_hit(&other), None);
    }

    #[test]
    fn prefix_cache_lru_eviction_at_max_slots() {
        // 16 slots (matching `checkpoint-slots: 16`): the 17th distinct
        // prefix evicts the least-recently-used checkpoint. Prefixes get
        // distinct lengths so no store() replaces an earlier slot.
        let mut c = PrefixCheckpointCache::new(16);
        let prefixes: Vec<Vec<u32>> = (0..16).map(|i| vec![i as u32; i + 1]).collect();
        for p in &prefixes {
            c.set_active_kv(p.clone());
            c.store(ckpt_at(p.clone()));
        }
        assert_eq!(c.slots.len(), 16);
        // Touch slot 0 (MRU), then insert a 17th: slot 1 must be evicted.
        c.set_active_kv(prefixes[0].clone());
        assert_eq!(c.lookup_hit(&prefixes[0]), Some(1));
        let fresh = vec![99u32; 20];
        c.set_active_kv(fresh.clone());
        c.store(ckpt_at(fresh.clone()));
        assert_eq!(c.slots.len(), 16, "cache stays at max_slots");
        c.set_active_kv(prefixes[1].clone());
        assert_eq!(c.lookup_hit(&prefixes[1]), None, "LRU victim is gone");
        c.set_active_kv(prefixes[0].clone());
        assert_eq!(c.lookup_hit(&prefixes[0]), Some(1), "touched slot survived");
        c.set_active_kv(fresh.clone());
        assert_eq!(c.lookup_hit(&fresh), Some(20), "newest slot present");
    }

    #[test]
    fn prefix_cache_mismatch_invalidates_kv_and_replacement_updates() {
        let p: Vec<u32> = (1..=8).collect();
        let mut c = PrefixCheckpointCache::new(16);
        c.store(ckpt_at(p.clone()));
        // No active-KV record yet (fresh daemon): no hit even with a slot.
        assert_eq!(c.lookup_hit(&p), None);
        c.set_active_kv(p.clone());
        assert_eq!(c.lookup_hit(&p), Some(8));
        // An unrelated request overwrote the pages: invalidate -> no hit,
        // even though the checkpoint slot is still cached.
        c.invalidate_active_kv();
        assert_eq!(c.lookup_hit(&p), None);
        assert_eq!(c.slots.len(), 1, "invalidate drops the record, not slots");
        // Re-storing the same prefix replaces the slot (post-restore state).
        c.store(ckpt_at(p.clone()));
        assert_eq!(c.slots.len(), 1, "same-length store replaces, no growth");
        // A prompt with no shared tokens never hits.
        c.set_active_kv(p.clone());
        assert_eq!(c.lookup_hit(&[500, 501]), None);
        // Wave 81: a mid-prefill checkpoint (`first_token: None`) resumes a
        // strict prefix (`len < prompt.len()`), but does NOT satisfy an exact
        // full-prompt hit (`len == prompt.len()`).
        let mut c2 = PrefixCheckpointCache::new(16);
        let mid = PrefixCheckpoint {
            prefix_tokens: p.clone(),
            ckpt: dummy_ckpt(),
            ple_ids: [1, 2],
            first_token: None,
            df_kv: None,
            qsa_kv: None,
            vram_pages: Vec::new(),
            hits: 0,
            is_boundary: false,
        };
        c2.store(mid);
        c2.set_active_kv(p.clone());
        assert_eq!(c2.lookup_hit(&p), None, "mid-prefill ckpt cannot skip final LM head");
        let mut longer = p.clone();
        longer.push(99);
        assert_eq!(c2.lookup_hit(&longer), Some(8), "mid-prefill ckpt resumes strict prefix");
    }

    #[test]
    fn prefix_cache_multi_session_ram_swap_and_same_len_no_clobber() {
        let mut c = PrefixCheckpointCache::with_kv_ram_budget(32, 10_000_000);

        // 1 large session (10K tokens) + 5 medium sessions (~5K tokens),
        // including two distinct sessions with IDENTICAL token length (5_000).
        let large: Vec<u32> = (0..10_000).collect();
        let med1: Vec<u32> = (0..5_000).map(|i| 100_000 + i).collect();
        let med2: Vec<u32> = (0..5_000).map(|i| 200_000 + i).collect();
        let med3: Vec<u32> = (0..5_100).map(|i| 300_000 + i).collect();
        let med4: Vec<u32> = (0..5_200).map(|i| 400_000 + i).collect();
        let med5: Vec<u32> = (0..5_300).map(|i| 500_000 + i).collect();
        let sessions = [
            (&large, 2_500usize, 1_000_000usize),
            (&med1, 1_250, 500_000),
            (&med2, 1_250, 500_000),
            (&med3, 1_275, 510_000),
            (&med4, 1_300, 520_000),
            (&med5, 1_325, 530_000),
        ];

        for &(sess, n_pages, bytes) in &sessions {
            c.store(ckpt_at(sess.clone()));
            c.set_active_kv(sess.clone());
            let out_idx = c
                .find_outgoing_evict_slot_idx()
                .expect("session >4096 tokens must have outgoing slot");
            assert_eq!(c.slots[out_idx].prefix_tokens, *sess);
            c.attach_qsa_kv(out_idx, dummy_qsa_kv(n_pages, bytes));
            c.invalidate_active_kv();
        }
        assert_eq!(c.slots.len(), 6, "same-length med1/med2 must not clobber each other");

        // All 6 sessions hit via lookup_ram_hit even with active_kv_prefix_hash == None.
        for &(sess, _, _) in &sessions {
            assert_eq!(c.lookup_ram_hit(sess), Some(sess.len()));
            let mut extended = sess.clone();
            extended.extend_from_slice(&[999_001, 999_002]);
            assert_eq!(c.lookup_ram_hit(&extended), Some(sess.len()));
        }
        // Unrelated prompt misses.
        assert_eq!(c.lookup_ram_hit(&[42; 5_000]), None);
    }

    #[test]
    fn prefix_cache_same_session_strict_prefix_dedup_frees_old_kv() {
        let mut c = PrefixCheckpointCache::with_kv_ram_budget(32, 10_000);
        let s_5k: Vec<u32> = (0..5_000).collect();
        let s_8k: Vec<u32> = (0..8_000).collect();
        let unrelated: Vec<u32> = (0..6_000).map(|i| 700_000 + i).collect();

        c.store(ckpt_at(s_5k.clone()));
        c.attach_qsa_kv(0, dummy_qsa_kv(1_250, 1_000));
        c.store(ckpt_at(unrelated.clone()));
        c.attach_qsa_kv(1, dummy_qsa_kv(1_500, 1_200));
        assert_eq!(c.total_qsa_kv_bytes(), 2_200);

        c.store(ckpt_at(s_8k.clone()));
        let idx_8k = c.slots.len() - 1;
        assert_eq!(c.reclaimable_same_session_kv_bytes(idx_8k), 1_000);
        c.attach_qsa_kv(idx_8k, dummy_qsa_kv(2_000, 1_600));

        assert!(c.slots[0].qsa_kv.is_none(), "strict prefix 5k qsa_kv freed");
        assert!(c.slots[1].qsa_kv.is_some(), "unrelated session preserved");
        assert!(c.slots[2].qsa_kv.is_some(), "8k session attached");
        assert_eq!(c.total_qsa_kv_bytes(), 2_800);
        // s_5k + extra now hits the deeper s_8k or misses s_5k? For s_5k itself, no RAM backup remains.
        assert_eq!(c.lookup_ram_hit(&s_5k), None);
        assert_eq!(c.lookup_ram_hit(&s_8k), Some(8_000));
    }

    #[test]
    fn prefix_cache_ram_budget_lru_eviction_and_oversized_drop() {
        let mut c = PrefixCheckpointCache::with_kv_ram_budget(32, 3_000);
        let a: Vec<u32> = (0..5_000).map(|i| 10_000 + i).collect();
        let b: Vec<u32> = (0..5_000).map(|i| 20_000 + i).collect();
        let cc: Vec<u32> = (0..5_000).map(|i| 30_000 + i).collect();
        let d: Vec<u32> = (0..5_000).map(|i| 40_000 + i).collect();

        for s in [&a, &b, &cc] {
            c.store(ckpt_at(s.clone()));
            let idx = c.slots.len() - 1;
            c.attach_qsa_kv(idx, dummy_qsa_kv(1_250, 1_000));
        }
        assert_eq!(c.total_qsa_kv_bytes(), 3_000);

        // Touch `a` via lookup_ram_hit so `a` becomes MRU and `b` becomes LRU.
        assert_eq!(c.lookup_ram_hit(&a), Some(5_000));

        // Attaching `d` (1_500 B) forces eviction of `b` and `cc` (1_000 each)
        // so total stays <= 3_000 while `a` (1_000) and `d` (1_500) survive.
        c.store(ckpt_at(d.clone()));
        let idx_d = c.slots.len() - 1;
        c.attach_qsa_kv(idx_d, dummy_qsa_kv(1_250, 1_500));

        assert_eq!(c.total_qsa_kv_bytes(), 2_500);
        assert_eq!(c.lookup_ram_hit(&a), Some(5_000));
        assert_eq!(c.lookup_ram_hit(&d), Some(5_000));
        assert_eq!(c.lookup_ram_hit(&b), None);
        assert_eq!(c.lookup_ram_hit(&cc), None);
        assert_eq!(c.slots.len(), 4, "recurrent ckpt slots stay until max_slots");

        // Oversized backup (> max_kv_ram_bytes) is dropped without evicting `a`/`d`.
        let huge: Vec<u32> = (0..5_000).map(|i| 50_000 + i).collect();
        c.store(ckpt_at(huge.clone()));
        let idx_h = c.slots.len() - 1;
        c.attach_qsa_kv(idx_h, dummy_qsa_kv(2_000, 3_500));
        assert_eq!(c.total_qsa_kv_bytes(), 2_500);
        assert_eq!(c.lookup_ram_hit(&huge), None);
        assert_eq!(c.lookup_ram_hit(&a), Some(5_000));
        assert_eq!(c.lookup_ram_hit(&d), Some(5_000));

        // Verify QsaKvPrefixBackup::byte_len sums all 5 buffer families.
        let full = ferrite_runtime::gfx1201_backend::QsaKvPrefixBackup {
            n_pages: 4,
            k_pages: vec![vec![0u8; 100], vec![0u8; 200]],
            v_pages: vec![vec![0u8; 100], vec![0u8; 200]],
            k_scales: vec![vec![0u8; 16], vec![0u8; 16]],
            v_scales: vec![vec![0u8; 16], vec![0u8; 16]],
            blk_k: vec![vec![0u8; 32], vec![0u8; 32]],
        };
        assert_eq!(full.byte_len(), 728);
    }

    // ---- Wave 76B: DraftPolicy + series wiring ----

    #[test]
    fn draft_policy_flag_parses_and_validates() {
        let base = |extra: &[&str]| -> Result<Args, String> {
            let mut argv: Vec<String> = ["--live-gpu", "--prompt", "hi", "--dflash2"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            argv.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&argv)
        };
        // Default off: --adaptive-draft and the plain --dflash2 paths are
        // untouched by this wave's flag.
        assert!(!base(&[]).unwrap().draft_policy, "default off");
        assert!(!base(&[]).unwrap().adaptive_draft, "adaptive stays default-off");
        assert!(base(&["--draft-policy"]).unwrap().draft_policy);
        // Requires --dflash2.
        let argv: Vec<String> = ["--live-gpu", "--prompt", "hi", "--draft-policy"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse_args(&argv).is_err(), "policy needs --dflash2");
        // C=1 only (the policy loop wiring is single-sequence).
        assert!(base(&["--draft-policy", "--batch-seqs", "1"]).is_ok());
        assert!(base(&["--draft-policy", "--batch-seqs", "4"]).is_err(), "C>1 refused");
        // Composes with --adaptive-draft at C=1.
        assert!(base(&["--draft-policy", "--adaptive-draft"]).is_ok());
    }

    #[test]
    fn series_proposal_caps_at_block_drafts() {
        // The same stepping layout as the library test (stride 8, the
        // changing field steps 0,1,2,3 -> next 4): propose_series returns
        // LONG_ORDER=8 tokens, the live wiring caps to DF_BLOCK-1=7 so the
        // verify block stays within the 8-row carve.
        let bytes = |t: u32| -> Option<&'static str> {
            Some(match t {
                1 => "a",
                2 => "b",
                3 => "c",
                100 => "0",
                101 => "1",
                102 => "2",
                103 => "3",
                104 => "4",
                _ => return None,
            })
        };
        let piece = |s: &str| -> Option<u32> {
            Some(match s {
                "0" => 100,
                "1" => 101,
                "2" => 102,
                "3" => 103,
                "4" => 104,
                _ => return None,
            })
        };
        let blocks: Vec<u32> = vec![
            1, 2, 3, 100, 1, 2, 3, 100, // value 0
            1, 2, 3, 101, 1, 2, 3, 101, // value 1
            1, 2, 3, 102, 1, 2, 3, 102, // value 2
            1, 2, 3, 103, 1, 2, 3, 103, // value 3
        ];
        let mut d = ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16);
        d.append(&blocks);
        let mut out = [0u32; 8];
        let k = series_proposal(&d, blocks.len(), &mut out, &bytes, &piece);
        assert_eq!(k, 7, "raw 8-token series proposal capped to 7 drafts");
        assert_eq!(&out[..k], &[1, 2, 3, 104, 1, 2, 3]);
        // A short history (below 3 * LONG_ORDER) proposes nothing.
        let mut short = ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16);
        short.append(&[1, 2, 3, 100, 1, 2, 3, 100]);
        assert_eq!(series_proposal(&short, 8, &mut out, &bytes, &piece), 0);
    }

    #[test]
    fn draft_policy_arbitration_matches_the_live_wiring() {
        // The live loop calls choose(DF_BLOCK, lookup_k, match) and clamps
        // pick.t to [2, lookup_k+1]. Deep confident match: lookup wins.
        let p = ferrite_runtime::DraftPolicy::new(8, 0.03, false, 0.0);
        let pick = p.choose(8, 7, 32);
        assert!(pick.lookup, "deep match replaces the GPU launch: {pick:?}");
        let t = pick.t.clamp(2, 7 + 1).min(8);
        assert!((2..=8).contains(&t), "clamped width in range: {t}");
        // No proposal: the full GPU window stays.
        let pick = p.choose(8, 0, 0);
        assert!(!pick.lookup && pick.t == 8);
        // The pause state is readable for the summary line.
        assert_eq!(p.pause_len(), 0, "fresh policy has no pause");
    }

    // ---- Wave 77A: EOS stop + series-first lookup priority ----

    #[test]
    fn stop_token_detects_eos_eot_and_chat_control_tokens() {
        // The tokenizer's own EOS/EOT stop the stream...
        assert!(is_stop_token_id(Some(151645), Some(151643), Some("!"), 151645));
        assert!(is_stop_token_id(Some(151645), Some(151643), Some("!"), 151643));
        // ...and so do the Qwen4 control tokens matched by text (a container
        // whose header declares only one EOS still stops on either token).
        assert!(is_stop_token_id(None, None, Some("<|im_end|>"), 248046));
        assert!(is_stop_token_id(None, None, Some("<|endoftext|>"), 248044));
        assert!(is_stop_token_id(Some(999), None, Some("<|im_end|>"), 248046));
        // Ordinary tokens pass.
        assert!(!is_stop_token_id(Some(151645), Some(151643), Some("world"), 900));
        assert!(!is_stop_token_id(None, None, None, 999_999));
    }

    #[test]
    fn serve_max_tokens_parses_env_with_default() {
        // Unset / invalid / zero fall back to the 2048 default; a positive
        // integer caps the per-request serve budget.
        // SAFETY: only this test touches FERRITE_SERVE_MAX_TOKENS.
        unsafe { std::env::set_var("FERRITE_SERVE_MAX_TOKENS", "0") };
        assert_eq!(serve_max_tokens(), DEFAULT_SERVE_MAX_TOKENS, "zero -> default");
        unsafe { std::env::set_var("FERRITE_SERVE_MAX_TOKENS", "not-a-number") };
        assert_eq!(serve_max_tokens(), DEFAULT_SERVE_MAX_TOKENS, "invalid -> default");
        unsafe { std::env::set_var("FERRITE_SERVE_MAX_TOKENS", "64") };
        assert_eq!(serve_max_tokens(), 64, "explicit budget honored");
        unsafe { std::env::remove_var("FERRITE_SERVE_MAX_TOKENS") };
        assert_eq!(serve_max_tokens(), DEFAULT_SERVE_MAX_TOKENS, "unset -> default");
    }

    #[test]
    fn serve_mid_ckpt_step_parses_env_with_default() {
        // SAFETY: only this test touches FERRITE_MID_CKPT_STEP.
        unsafe { std::env::remove_var("FERRITE_MID_CKPT_STEP") };
        assert_eq!(DEFAULT_MID_CKPT_STEP, 4_096);
        assert_eq!(serve_mid_ckpt_step(), DEFAULT_MID_CKPT_STEP, "unset -> default");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "0") };
        assert_eq!(serve_mid_ckpt_step(), 0, "zero -> disabled");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "16384") };
        assert_eq!(serve_mid_ckpt_step(), 16384, "explicit step honored");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "not-a-number") };
        assert_eq!(serve_mid_ckpt_step(), DEFAULT_MID_CKPT_STEP, "invalid -> default");
        unsafe { std::env::remove_var("FERRITE_MID_CKPT_STEP") };
    }

    #[test]
    fn mid_ckpt_step_for_pos_tiers_match_depth_schedule() {
        assert_eq!(mid_ckpt_step_for_pos(2_048, 0), 0);
        assert_eq!(mid_ckpt_step_for_pos(100_000, 0), 0);

        // <= 16K uses base_step (4096 default)
        assert_eq!(mid_ckpt_step_for_pos(2_048, DEFAULT_MID_CKPT_STEP), 4_096);
        assert_eq!(mid_ckpt_step_for_pos(16_384, DEFAULT_MID_CKPT_STEP), 4_096);

        // <= 32K uses max(base_step, 4096)
        assert_eq!(mid_ckpt_step_for_pos(16_385, DEFAULT_MID_CKPT_STEP), 4_096);
        assert_eq!(mid_ckpt_step_for_pos(32_768, DEFAULT_MID_CKPT_STEP), 4_096);
        assert_eq!(mid_ckpt_step_for_pos(20_000, 8_192), 8_192);

        // <= 64K uses max(base_step, 8192)
        assert_eq!(mid_ckpt_step_for_pos(32_769, DEFAULT_MID_CKPT_STEP), 8_192);
        assert_eq!(mid_ckpt_step_for_pos(65_536, DEFAULT_MID_CKPT_STEP), 8_192);
        assert_eq!(mid_ckpt_step_for_pos(40_000, 16_384), 16_384);

        // > 64K uses max(base_step, 32768)
        assert_eq!(mid_ckpt_step_for_pos(65_537, DEFAULT_MID_CKPT_STEP), 32_768);
        assert_eq!(mid_ckpt_step_for_pos(200_000, DEFAULT_MID_CKPT_STEP), 32_768);
        assert_eq!(mid_ckpt_step_for_pos(200_000, 65_536), 65_536);
    }

    #[test]
    fn next_prefix_split_target_handles_short_chatml_and_peer_lcp() {
        const IM_END: u32 = 248046;

        // 1. Short prompts (< 256+16 tokens) never split.
        let mut short = vec![10u32; 500];
        short[490] = IM_END;
        assert_eq!(
            next_prefix_split_target(&short, 0, short.len(), Some(IM_END), &[&short]),
            None
        );

        // 2. ChatML system-prompt boundary (skips early `<|im_end|>` < 512, hits ONLY first >= 512).
        //    Second-to-last `<|im_end|>` is NOT split for a single cold request!
        let mut chatml: Vec<u32> = (1000..4000).collect();
        chatml[200] = IM_END; // 201 < 512 -> ignored
        chatml[900] = IM_END; // 901 -> first valid system boundary
        chatml[1500] = IM_END; // intermediate turn
        chatml[2400] = IM_END; // 2401 -> second-to-last turn boundary (must NOT split!)
        chatml[2990] = IM_END; // last user turn
        assert_eq!(
            next_prefix_split_target(&chatml, 0, 2048, Some(IM_END), &[]),
            Some(901)
        );
        assert!(is_prefix_split_boundary(&chatml, 901, Some(IM_END), &[]));
        // If `start` is within < 256 tokens of 901, suppress tiny split.
        assert_eq!(
            next_prefix_split_target(&chatml, 700, 2048, Some(IM_END), &[]),
            None
        );
        // Once start is at 901, next chunk (901..2949) does NOT split on second-to-last <|im_end|>.
        assert_eq!(
            next_prefix_split_target(&chatml, 901, 2949, Some(IM_END), &[]),
            None
        );
        assert!(!is_prefix_split_boundary(&chatml, 2401, Some(IM_END), &[]));

        // 3. Peer LCP splitting across non-ChatML prompts (>= 256, >= start+256, +16 < len).
        let prompt_a: Vec<u32> = (0..9250).collect();
        let mut prompt_b: Vec<u32> = (0..9260).collect();
        prompt_b[9230..].fill(99_999);
        assert_eq!(
            next_prefix_split_target(&prompt_a, 7344, 9250, None, &[&prompt_b]),
            Some(9230)
        );
        assert!(is_prefix_split_boundary(&prompt_a, 9230, None, &[&prompt_b]));
        // Short peer LCP down to 256 tokens works when start=0.
        let mut prompt_short_peer = vec![0u32; 600];
        prompt_short_peer[300..].fill(77_777);
        let prompt_short_a: Vec<u32> = vec![0u32; 600];
        assert_eq!(
            next_prefix_split_target(&prompt_short_a, 0, 600, None, &[&prompt_short_peer]),
            Some(300)
        );
        // Boundary with <= 16 suffix tokens left is suppressed.
        let mut prompt_near_end: Vec<u32> = (0..9250).collect();
        prompt_near_end[9234..].fill(88_888);
        assert_eq!(
            next_prefix_split_target(&prompt_a, 7344, 9250, None, &[&prompt_near_end]),
            None
        );
    }

    // --- Wave 79B: fast long-prompt prefill -------------------------------

    #[test]
    fn serve_prefill_chunk_parses_env_with_default() {
        // Unset / invalid / zero / out-of-range fall back to the 32
        // default; an in-range value widens or narrows the serve chunk.
        // SAFETY: only this test touches FERRITE_PREFILL_CHUNK.
        unsafe { std::env::remove_var("FERRITE_PREFILL_CHUNK") };
        assert_eq!(serve_prefill_chunk(), DEFAULT_SERVE_PREFILL_CHUNK, "unset -> default");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "32") };
        assert_eq!(serve_prefill_chunk(), 32, "explicit width honored");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "8") };
        assert_eq!(serve_prefill_chunk(), 8, "the Wave 24B width stays reachable");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "0") };
        assert_eq!(serve_prefill_chunk(), DEFAULT_SERVE_PREFILL_CHUNK, "zero -> default");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "not-a-number") };
        assert_eq!(serve_prefill_chunk(), DEFAULT_SERVE_PREFILL_CHUNK, "invalid -> default");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "128") };
        assert_eq!(serve_prefill_chunk(), 128, "widened 128 honored");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "256") };
        assert_eq!(serve_prefill_chunk(), 256, "widened 256 honored");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "1024") };
        assert_eq!(serve_prefill_chunk(), 1024, "widened 1024 honored");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "2048") };
        assert_eq!(serve_prefill_chunk(), 2048, "widened 2048 honored");
        unsafe { std::env::set_var("FERRITE_PREFILL_CHUNK", "4096") };
        assert_eq!(serve_prefill_chunk(), DEFAULT_SERVE_PREFILL_CHUNK, "over the carve -> default");
        unsafe { std::env::remove_var("FERRITE_PREFILL_CHUNK") };
    }

    #[test]
    fn should_ingest_prefill_chunk_skips_chunks_outside_the_window() {
        use ferrite_runtime::dflash2_runner::DF_WINDOW;
        let len = 30_516usize;
        // A chunk ending at or before prompt_len - DF_WINDOW is evicted
        // or compacted away before the first draft step: skip its ingest.
        assert!(!should_ingest_prefill_chunk(len - DF_WINDOW, len, DF_WINDOW));
        assert!(!should_ingest_prefill_chunk(8, len, DF_WINDOW));
        // The first chunk ending strictly inside the window ingests.
        assert!(should_ingest_prefill_chunk(len - DF_WINDOW + 1, len, DF_WINDOW));
        assert!(should_ingest_prefill_chunk(len, len, DF_WINDOW));
        // A prompt shorter than the window ingests every chunk (the
        // saturated window start is 0; every chunk end is > 0).
        let short = 100usize;
        for hi in (1..=short).step_by(32) {
            assert!(should_ingest_prefill_chunk(hi, short, DF_WINDOW));
        }
        // A prompt of exactly one window: only the last token's chunk end
        // (the full span) ingests; the empty-prefix end never does.
        assert!(!should_ingest_prefill_chunk(0, DF_WINDOW, DF_WINDOW));
        assert!(should_ingest_prefill_chunk(1, DF_WINDOW, DF_WINDOW));
    }

    #[test]
    fn prefill_ingest_slices_tile_the_chunk_in_df_block_pieces() {
        use ferrite_runtime::dflash2_runner::{DF_BLOCK, DF_K_FC};
        let stride = DF_K_FC * 2; // dfsrc_taps [T, DF_K_FC] bf16 row stride
        // A full 32-row chunk: four DF_BLOCK slices at consecutive row
        // offsets with contiguous absolute positions.
        assert_eq!(
            prefill_ingest_slices(1000, 32, DF_BLOCK, stride),
            vec![
                (0u64, DF_BLOCK, 1000 + 8),
                ((8 * stride) as u64, DF_BLOCK, 1000 + 16),
                ((16 * stride) as u64, DF_BLOCK, 1000 + 24),
                ((24 * stride) as u64, DF_BLOCK, 1000 + 32),
            ]
        );
        // A short tail chunk: the remainder rides one final slice.
        assert_eq!(
            prefill_ingest_slices(30_496, 20, DF_BLOCK, stride),
            vec![
                (0u64, DF_BLOCK, 30_496 + 8),
                ((8 * stride) as u64, DF_BLOCK, 30_496 + 16),
                ((16 * stride) as u64, 4, 30_496 + 20),
            ]
        );
        // Shape invariants across widths: slice count = ceil(len / cap),
        // every n within the cap, offsets = i * cap * stride, and the
        // positions tile the chunk exactly.
        for (start, len) in [
            (0usize, 32usize),
            (1000, 32),
            (30_496, 20),
            (0, 8),
            (7, 1),
            (3, 9),
        ] {
            let s = prefill_ingest_slices(start, len, DF_BLOCK, stride);
            assert_eq!(s.len(), len.div_ceil(DF_BLOCK), "slice count start={start} len={len}");
            let mut expect = start;
            for (i, &(off, n, end)) in s.iter().enumerate() {
                assert!((1..=DF_BLOCK).contains(&n), "slice n {n} exceeds the cap");
                assert_eq!(off as usize, i * DF_BLOCK * stride, "slice {i} row offset");
                assert_eq!(end, expect + n, "slice {i} position span");
                expect = end;
            }
            assert_eq!(expect, start + len, "slices must tile the chunk");
        }
    }

    #[test]
    fn serve_prefill_t32_geometry_aligns_the_cadences() {
        use ferrite_runtime::dflash2_runner::{DF_BLOCK, DF_K_FC, DF_WINDOW};
        // The tap-row offsets tile one T=32 chunk's dfsrc_taps rows with
        // no gap and no overlap: the sliced ingest reads exactly the rows
        // a single full-span read would (the T=32 == 4x T=8 bit-exact
        // contract on the drafter side).
        let stride = DF_K_FC * 2;
        let slices = prefill_ingest_slices(0, 32, DF_BLOCK, stride);
        assert_eq!(slices.len(), 4);
        assert_eq!(
            slices[3].0 as usize + slices[3].1 * stride,
            32 * stride,
            "the last slice must end at the chunk's final tap row"
        );
        // The 16384-token checkpoint cadence stays aligned at every serve
        // chunk width, so prefix caching survives the widening.
        for w in [8usize, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            assert_eq!(16384 % w, 0, "checkpoint cadence vs chunk {w}");
        }
        // The serve carve covers the chunk width and the DF_BLOCK ingest
        // cap tiles it; the window tiles it too.
        assert_eq!(SERVE_MAX_T % DF_BLOCK, 0);
        assert!(DEFAULT_SERVE_PREFILL_CHUNK <= SERVE_MAX_T);
        assert_eq!(DF_WINDOW % DF_BLOCK, 0);
    }

    #[test]
    fn wide_prefill_ingest_slices_cover_short_and_2048_window() {
        use ferrite_runtime::dflash2_runner::{DF_K_FC, DF_WINDOW, INGEST_PREFILL_MAX_T};
        let stride = DF_K_FC * 2;
        assert_eq!(INGEST_PREFILL_MAX_T, 2048);
        assert_eq!(DF_WINDOW % INGEST_PREFILL_MAX_T, 0);

        // Short 50-token prompt: 1 call covering 0..50.
        let short = prefill_ingest_slices(0, 50, INGEST_PREFILL_MAX_T, stride);
        assert_eq!(short, vec![(0u64, 50, 50)]);

        // 30K aligned prompt (30720 tokens, 1024-token chunks): last 2 chunks = 2 calls.
        let prompt_len = 30_720usize;
        let df_window_start = prompt_len.saturating_sub(DF_WINDOW);
        let mut calls = 0usize;
        let mut ingested = 0usize;
        for ci in 0..(prompt_len / 1024) {
            let pos = ci * 1024;
            let hi = pos + 1024;
            if should_ingest_prefill_chunk(hi, prompt_len, DF_WINDOW) {
                let skip = df_window_start.saturating_sub(pos);
                for (_, n, end) in
                    prefill_ingest_slices(pos + skip, 1024 - skip, INGEST_PREFILL_MAX_T, stride)
                {
                    assert_eq!(end - n, df_window_start + ingested);
                    calls += 1;
                    ingested += n;
                }
            }
        }
        assert_eq!(calls, 2);
        assert_eq!(ingested, DF_WINDOW);
    }

    #[test]
    fn lookup_series_first_beats_the_stale_ngram_number() {
        // The Wave 76 bug: a repeating numbered JSON layout makes the plain
        // n-gram copy an EARLIER row's number; the series detector steps it.
        let bytes = |t: u32| -> Option<&'static str> {
            Some(match t {
                1 => "a",
                2 => "b",
                3 => "c",
                100 => "0",
                101 => "1",
                102 => "2",
                103 => "3",
                104 => "4",
                _ => return None,
            })
        };
        let piece = |s: &str| -> Option<u32> {
            Some(match s {
                "0" => 100,
                "1" => 101,
                "2" => 102,
                "3" => 103,
                "4" => 104,
                _ => return None,
            })
        };
        // Four rows `a b c N a b c N` with N stepping 0..3, then a partial
        // fifth row `a b c` (the model is about to emit the number).
        let blocks: Vec<u32> = vec![
            1, 2, 3, 100, 1, 2, 3, 100, // value 0
            1, 2, 3, 101, 1, 2, 3, 101, // value 1
            1, 2, 3, 102, 1, 2, 3, 102, // value 2
            1, 2, 3, 103, 1, 2, 3, 103, // value 3
            1, 2, 3,
        ];
        let mut sd = ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16);
        sd.append(&blocks);
        // The plain n-gram match copies the previous row: its first proposal
        // is the STALE number 103, not the stepped 104.
        let mut probe = [0u32; 8];
        let k_plain = sd.propose(7, &mut probe);
        assert!(k_plain >= 4, "the plain match must find the row repeat, got {k_plain}");
        assert_eq!(probe[0], 103, "the plain n-gram copies the stale number");
        // Series-first must win with the stepped number instead.
        let mut out = [0u32; 8];
        let mut sbuf = [0u32; 8];
        let (k, m, from_series) =
            lookup_series_first(&mut sd, blocks.len() - 3, 7, &mut out, &mut sbuf, &bytes, &piece);
        assert!(from_series, "the series layout must win");
        assert!(k >= 7, "the series must fill the verify width, got {k}");
        assert_eq!(m, 0, "a series proposal carries no suffix match");
        assert_eq!(&out[..4], &[104, 1, 2, 3], "the stepped number leads the proposal");
    }

    #[test]
    fn lookup_series_first_falls_back_to_the_plain_suffix() {
        // No repeating layout: the plain n-gram continuation still wins.
        let bytes = |_t: u32| -> Option<&'static str> { None };
        let piece = |_s: &str| -> Option<u32> { None };
        let mut sd = ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16);
        sd.append(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3]);
        let mut out = [0u32; 8];
        let mut sbuf = [0u32; 8];
        let (k, m, from_series) = lookup_series_first(&mut sd, 3, 3, &mut out, &mut sbuf, &bytes, &piece);
        assert!(!from_series, "no layout: the plain suffix proposal stands");
        assert!(k >= 3 && m >= 3, "expected the 4 5 6... continuation, got k={k} m={m}");
        assert_eq!(out[0], 4);
    }

    #[test]
    fn advance_think_state_matches_budget_for_prefilled_and_generated_think() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let budget = 3u32;

        // Prefilled `<think>` in prompt: `first` is thinking token #1.
        let prefilled_prompt = [10u32, 20, 151667];
        let mut in_think_pre = open.is_some() && prefilled_prompt.last().copied() == open;
        let mut think_pre = 0u32;
        assert!(in_think_pre);
        assert!(advance_think_state(100, open, close, &mut in_think_pre, &mut think_pre));
        assert_eq!(think_pre, 1);
        assert!(advance_think_state(101, open, close, &mut in_think_pre, &mut think_pre));
        assert_eq!(think_pre, 2);
        assert!(advance_think_state(102, open, close, &mut in_think_pre, &mut think_pre));
        assert_eq!(think_pre, budget);

        // Generated `<think>` as token 0 (`first`): `first` does not count.
        let plain_prompt = [10u32, 20, 30];
        let mut in_think_gen = open.is_some() && plain_prompt.last().copied() == open;
        let mut think_gen = 0u32;
        assert!(!in_think_gen);
        assert!(!advance_think_state(151667, open, close, &mut in_think_gen, &mut think_gen));
        assert!(in_think_gen);
        assert_eq!(think_gen, 0);
        for tok in [100u32, 101, 102] {
            assert!(advance_think_state(tok, open, close, &mut in_think_gen, &mut think_gen));
        }
        assert_eq!(think_gen, budget);

        // Immediate `</think>` after prefilled `<think>` exits cleanly without counting.
        let mut in_think_empty = open.is_some() && prefilled_prompt.last().copied() == open;
        let mut think_empty = 0u32;
        assert!(!advance_think_state(151668, open, close, &mut in_think_empty, &mut think_empty));
        assert!(!in_think_empty);
        assert_eq!(think_empty, 0);
    }

    #[test]
    fn think_exit_bias_ramps_smoothly_and_prefers_boundaries() {
        let close = 151668u32;
        assert!(is_think_boundary_token(Some("done.\n")));
        assert!(is_think_boundary_token(Some("summary:")));
        assert!(is_think_boundary_token(Some("sentence.  ")));
        assert!(!is_think_boundary_token(Some("middle_word")));
        assert!(!is_think_boundary_token(None));

        // Below 75% of budget: zero bias, candidate list untouched.
        let mut cands = vec![(10u32, 12.0f32), (close, 4.0f32)];
        apply_think_exit_bias(&mut cands, close, 1535, 2048, true);
        assert_eq!(cands[1].1, 4.0);

        // At 75% (soft_start): mild boost, stronger on sentence boundary.
        let mut c_mid = vec![(10u32, 12.0f32), (close, 4.0f32)];
        let mut c_bnd = vec![(10u32, 12.0f32), (close, 4.0f32)];
        apply_think_exit_bias(&mut c_mid, close, 1536, 2048, false);
        apply_think_exit_bias(&mut c_bnd, close, 1536, 2048, true);
        assert!(c_mid[1].1 > 4.0 && c_mid[1].1 < 12.0);
        assert!(c_bnd[1].1 > c_mid[1].1);

        // At 100% of budget: strongly favors `</think>` even when not in top-64.
        let mut c_absent = vec![(10u32, 15.0f32), (11u32, 14.0f32)];
        apply_think_exit_bias(&mut c_absent, close, 2048, 2048, true);
        let injected = c_absent.iter().find(|&&(id, _)| id == close).unwrap().1;
        assert!(injected > 15.0, "expected injected close_id > top_logit, got {injected}");
    }

    #[test]
    fn fatal_gpu_error_classifier_matches_unrecoverable_faults_only() {
        for fatal in [
            "verify step 843: hal error: hsa_signal_wait_scacquire (completion timeout)",
            "prefill chunk 0: hal error: hipMemcpyHtoDAsync failed with code 700",
            "decode step 12: hal error: hipModuleLaunchKernel failed with code 719",
            "hsa_aql: ring full timeout waiting for queue drain",
            "hsa_aql: dispatcher already faulted",
            "HSA_STATUS_ERROR_MEMORY_FAULT on gfx1201",
            "GPU memory fault detected",
        ] {
            assert!(is_fatal_gpu_error(fatal), "expected fatal: {fatal}");
        }
        for benign in [
            "empty prompt",
            "prompt length 700000 exceeds max context 655360",
            "client disconnected before reply",
            "invalid sampling parameter temperature=-1",
        ] {
            assert!(!is_fatal_gpu_error(benign), "expected non-fatal: {benign}");
        }
    }

    // ---- Ferrite v0.2 Wave C1: C=1..=4 continuous batching + paged KV ----

    #[test]
    fn serve_max_seqs_parses_env_and_clamps_1_to_4() {
        // Pure parser checks (no global env races).
        assert_eq!(serve_max_seqs_from_val(None), 4);
        assert_eq!(serve_max_seqs_from_val(Some("")), 4);
        assert_eq!(serve_max_seqs_from_val(Some("junk")), 4);
        assert_eq!(serve_max_seqs_from_val(Some("0")), 1);
        assert_eq!(serve_max_seqs_from_val(Some("1")), 1);
        assert_eq!(serve_max_seqs_from_val(Some("2")), 2);
        assert_eq!(serve_max_seqs_from_val(Some("3")), 3);
        assert_eq!(serve_max_seqs_from_val(Some("4")), 4);
        assert_eq!(serve_max_seqs_from_val(Some("8")), 4);
        assert_eq!(serve_max_seqs_from_val(Some(" 2 ")), 2);

        // Live env wrapper checks.
        // SAFETY: only this test touches FERRITE_MAX_SEQS.
        unsafe { std::env::remove_var("FERRITE_MAX_SEQS") };
        assert_eq!(serve_max_seqs(), DEFAULT_SERVE_MAX_SEQS);
        unsafe { std::env::set_var("FERRITE_MAX_SEQS", "3") };
        assert_eq!(serve_max_seqs(), 3);
        unsafe { std::env::set_var("FERRITE_MAX_SEQS", "12") };
        assert_eq!(serve_max_seqs(), MAX_SERVE_SEQS);
        unsafe { std::env::set_var("FERRITE_MAX_SEQS", "0") };
        assert_eq!(serve_max_seqs(), 1);
        unsafe { std::env::remove_var("FERRITE_MAX_SEQS") };
    }

    #[test]
    fn batch_seqs_allowed_with_live_serve_up_to_4() {
        for c in 1..=4usize {
            let args = parse_args(&[
                "--live-gpu".to_string(),
                "--model".to_string(),
                "/tmp/model.rad".to_string(),
                "--batch-seqs".to_string(),
                c.to_string(),
            ])
            .unwrap_or_else(|e| panic!("live serve --batch-seqs {c} must parse: {e}"));
            assert!(args.live_gpu);
            assert!(args.prompt.is_none());
            assert!(args.batch_seqs_set);
            assert_eq!(args.batch_seqs, c);
        }
        // Live serve caps --batch-seqs at 4.
        assert!(parse_args(&[
            "--live-gpu".to_string(),
            "--model".to_string(),
            "/tmp/model.rad".to_string(),
            "--batch-seqs".to_string(),
            "5".to_string(),
        ])
        .is_err());
        // Dry-run serve still refuses --batch-seqs > 1.
        assert!(parse_args(&[
            "--dry-run".to_string(),
            "--batch-seqs".to_string(),
            "2".to_string(),
        ])
        .is_err());
    }

    #[test]
    fn prefix_cache_lookup_best_paged_prefers_vram_and_falls_back_to_ram() {
        use ferrite_kv::{KvDtype, PagedKvPool, QsaKvGeometry};

        // Small 8-page pool (32 tokens total) so LRU eviction is easy to force.
        let mut pool = PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8), KvDtype::I8, 8, 64);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);

        let p_short: Vec<u32> = (0..16).collect(); // 4 pages
        let p_long: Vec<u32> = (0..24).collect(); // 6 pages
        let mut query = p_long.clone();
        query.extend_from_slice(&[999, 1000]);

        // Slot 0 prefills `p_short` (4 pages), snapshots `vram_pages`, and frees into cached LRU.
        pool.ensure_writable_range(0, 0, p_short.len()).unwrap();
        pool.set_committed_len(0, p_short.len(), false).unwrap();
        let short_vram_pages = pool.snapshot_page_gens(0, p_short.len().div_ceil(4)).unwrap();
        pool.free_seq(0, true).unwrap();

        let mut cache = PrefixCheckpointCache::with_kv_ram_budget(16, 10_000_000);
        // Store a deeper Host-RAM-only checkpoint (`p_long`, 24 tokens) AND a
        // valid VRAM-resident checkpoint (`p_short`, 16 tokens) with RAM backup too.
        let mut pc_long_ram = ckpt_at(p_long.clone());
        pc_long_ram.qsa_kv = Some(dummy_qsa_kv(p_long.len().div_ceil(4), 1024));
        cache.store(pc_long_ram);

        let mut pc_short_vram = ckpt_at(p_short.clone());
        pc_short_vram.vram_pages = short_vram_pages.clone();
        pc_short_vram.qsa_kv = Some(dummy_qsa_kv(p_short.len().div_ceil(4), 512));
        cache.store(pc_short_vram);

        // Must prefer valid VRAM-resident hit over RAM-only hit and move it to MRU (slots.len() - 1).
        let hit1 = cache.lookup_best_paged(&query, &pool).expect("vram hit");
        assert_eq!(
            hit1,
            PagedPrefixHit::Vram {
                slot_idx: cache.slots.len() - 1,
                hit_len: p_short.len(),
            }
        );

        // Mid-prefill checkpoint (`first_token: None`) cannot satisfy exact full-prompt hit,
        // but CAN satisfy strict prefix hit.
        let mut mid_vram = ckpt_at(p_short.clone());
        mid_vram.first_token = None;
        mid_vram.vram_pages = short_vram_pages;
        let mut cache_mid = PrefixCheckpointCache::new(8);
        cache_mid.store(mid_vram);
        assert_eq!(cache_mid.lookup_best_paged(&p_short, &pool), None);
        assert_eq!(
            cache_mid.lookup_best_paged(&query, &pool),
            Some(PagedPrefixHit::Vram {
                slot_idx: 0,
                hit_len: p_short.len(),
            })
        );

        // Now force eviction of all 8 pages via slot 1 so `short_vram_pages` generations invalidate.
        pool.reset_seq(1, false).unwrap();
        pool.ensure_writable_range(1, 0, 32).unwrap();
        assert!(!pool.are_cached_pages_valid(&cache.slots.back().unwrap().vram_pages));

        // After VRAM eviction, `lookup_best_paged` falls back to the longest Host-RAM hit (`p_long`).
        let hit2 = cache.lookup_best_paged(&query, &pool).expect("ram fallback");
        assert_eq!(
            hit2,
            PagedPrefixHit::Ram {
                slot_idx: cache.slots.len() - 1,
                hit_len: p_long.len(),
            }
        );
    }

    #[test]
    fn verify_sequence_block_greedy_and_thinking_budget_at_nonzero_row_base() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let greedy_params = SamplingParams {
            temperature: 0.0,
            thinking_token_budget: 2,
            seed: 1,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 7u64;
        let mut loop_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();

        // Simulate C=4 packed output (`block_len = 4`, 16 rows total) and verify each `bi = 0..4`.
        let block_len = 4usize;
        let mut out = vec![(0u32, 0.0f32); 4 * block_len];
        for bi in 0..4 {
            let base = bi * block_len;
            let t0 = (bi as u32 + 1) * 100;
            // Exact greedy: drafts match rows 0, 1, mismatch at row 2 -> k=2, n_commit=3.
            out[base] = (t0 + 1, 5.0);
            out[base + 1] = (t0 + 2, 5.0);
            out[base + 2] = (t0 + 99, 5.0);
            out[base + 3] = (t0 + 4, 5.0);
            let block = [t0, t0 + 1, t0 + 2, t0 + 3];
            let (k_acc, n_commit, force_stop) = verify_sequence_block(
                &block,
                &out,
                base,
                false,
                &greedy_params,
                false,
                &mut seen,
                &mut rng,
                open,
                close,
                false,
                0,
                16,
                None,
                &mut loop_breaks,
                |_, _| {},
                |_| None,
                &mut cands_buf,
                &mut dist_buf,
                &mut emitted,
            );
            assert!(!force_stop);
            assert_eq!(k_acc, 2, "bi={bi}");
            assert_eq!(n_commit, 3, "bi={bi}");
            assert_eq!(emitted, vec![t0 + 1, t0 + 2, t0 + 99], "bi={bi}");
        }

        // Hard thinking_token_budget cap at non-zero `row_base = 2 * 4 = 8`:
        // `in_think = true`, `think_tokens = 1`, `budget = 2`.
        // Row 0 emits token 301 (`sim_think_tokens` becomes 2 == budget, matches draft[0] = 301),
        // Row 1 MUST force `close` (151668); draft[1] = 302 != close -> stops at k=1, n_commit=2!
        let row_base = 2 * block_len;
        let block = [300u32, 301, 302, 303];
        let (k_acc, n_commit, force_stop) = verify_sequence_block(
            &block,
            &out,
            row_base,
            false,
            &greedy_params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            true,
            1,
            16,
            None,
            &mut loop_breaks,
            |_, _| {},
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!force_stop);
        assert_eq!(k_acc, 1);
        assert_eq!(n_commit, 2);
        assert_eq!(emitted, vec![301, 151668]);
    }

    #[test]
    fn verify_sequence_block_sampling_smooth_ramp_at_nonzero_row_base() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 64,
            thinking_token_budget: 100,
            seed: 123,
            ..SamplingParams::default()
        };
        let block_len = 4usize;
        let row_base = 3 * block_len; // bi = 3
        let mut out = vec![(10u32, 10.0f32); 4 * block_len];
        out[row_base] = (10, 12.0);
        // At 99/100 of thinking budget on a sentence boundary (block[0] = 50 -> "done.\n"),
        // smooth exit ramp boosts `close` (151668) massively above logit 12.0 so drafting `close`
        // is accepted with near-1.0 probability and row_base offset is passed to `fill_topk`.
        let block = [50u32, 151668, 20, 21];
        let mut seen = std::collections::HashMap::new();
        let mut rng = 999u64;
        let mut loop_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let mut queried_rows = Vec::new();
        let (k_acc, n_commit, force_stop) = verify_sequence_block(
            &block,
            &out,
            row_base,
            true,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            true,
            99,
            16,
            None,
            &mut loop_breaks,
            |row, buf| {
                queried_rows.push(row);
                buf.clear();
                if row == row_base {
                    buf.push((10, 12.0));
                    buf.push((151668, 10.0));
                } else {
                    // Reject draft[1] = 20 deterministically by giving only token 77.
                    buf.push((77, 15.0));
                }
            },
            |tid| if tid == 50 { Some("done.\n") } else { Some("word") },
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!force_stop);
        assert_eq!(queried_rows, vec![row_base, row_base + 1]);
        assert_eq!(k_acc, 1, "ramped </think> draft accepted at bi=3");
        assert_eq!(n_commit, 2);
        assert_eq!(emitted, vec![151668, 77]);
    }

    #[test]
    fn kv_backpressure_admission_guards_tight_pool_without_idle_deadlock() {
        use ferrite_kv::{KvDtype, PagedKvPool, QsaKvGeometry};

        // 200-page pool (800 tokens).
        let mut pool = PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8), KvDtype::I8, 200, 64);
        pool.ensure_seq_slot(0);
        // Idle server admits a large valid prompt (800 tokens = 200 pages) by clamping headroom.
        let needed_huge = estimate_needed_new_pages(800, 0, 2048, pool.n_pages_available(), false);
        assert_eq!(needed_huge, 200);
        assert!(can_admit_request(pool.n_pages_available(), needed_huge, false));

        // Idle server rejects a prompt whose prompt pages alone exceed available pool!
        let needed_over = estimate_needed_new_pages(804, 0, 2048, pool.n_pages_available(), false);
        assert_eq!(needed_over, 201);
        assert!(!can_admit_request(pool.n_pages_available(), needed_over, false));

        // Slot 0 consumes 120 pages (480 tokens) -> 80 pages available.
        pool.ensure_writable_range(0, 0, 480).unwrap();
        assert_eq!(pool.n_pages_available(), 80);

        // Cold 200-token request needs 50 + 64 = 114 pages -> blocked by backpressure!
        let needed_cold = estimate_needed_new_pages(200, 0, 0, pool.n_pages_available(), true);
        assert_eq!(needed_cold, 114);
        assert!(!can_admit_request(pool.n_pages_available(), needed_cold, true));

        // Same 200-token request sharing 40 VRAM pages needs 10 + 64 = 74 <= 80 -> ADMITTED!
        let needed_shared = estimate_needed_new_pages(200, 40, 0, pool.n_pages_available(), true);
        assert_eq!(needed_shared, 74);
        assert!(can_admit_request(pool.n_pages_available(), needed_shared, true));

        // Once slot 0 finishes and releases pages, cold request is admitted immediately.
        pool.free_seq(0, true).unwrap();
        assert_eq!(pool.n_pages_available(), 200);
        assert!(can_admit_request(pool.n_pages_available(), needed_cold, true));
    }

    #[test]
    fn prefix_cache_boundary_protection_and_ram_cap_eviction() {
        // Test 1: Boundary checkpoint with hits > 0 survives 26+ turn churn.
        let mut c = PrefixCheckpointCache::with_budgets(8, 10_000_000, 10_000_000);
        let mut sys = ckpt_at(vec![1; 100]);
        sys.is_boundary = true;
        c.store(sys);
        c.set_active_kv(vec![1; 100]);
        assert_eq!(c.lookup_hit(&vec![1; 100]), Some(100)); // hits == 1

        // Insert 26 non-boundary turn checkpoints.
        for t in 1..=26u32 {
            let p = vec![t + 10; (t as usize) + 10];
            c.store(ckpt_at(p));
        }
        assert_eq!(c.slots.len(), 8);
        assert!(
            c.slots.iter().any(|s| s.prefix_tokens == vec![1; 100]),
            "boundary + hit system prompt must NEVER be evicted by non-boundary turns"
        );

        // Test 2: Host-RAM cap (`max_ckpt_ram_bytes`) evicts lowest-priority entries.
        let mut ram_c = PrefixCheckpointCache::with_budgets(64, 10_000_000, 120);
        // Each `dummy_ckpt()` is 32 B; with 4 tokens (16 B) = 48 B total.
        let mut b = ckpt_at(vec![10, 11, 12, 13]); // 48 B
        b.is_boundary = true;
        ram_c.store(b);
        ram_c.store(ckpt_at(vec![20, 21, 22, 23])); // 48 B -> total 96 B
        assert_eq!(ram_c.slots.len(), 2);
        assert!(ram_c.total_ckpt_bytes() <= 120);
        // Adding a 3rd 48 B ckpt (96 + 48 = 144 > 120) must evict the non-boundary one.
        ram_c.store(ckpt_at(vec![30, 31, 32, 33]));
        assert_eq!(ram_c.slots.len(), 2);
        assert!(ram_c.total_ckpt_bytes() <= 120);
        assert!(
            ram_c.slots.iter().any(|s| s.prefix_tokens == vec![10, 11, 12, 13]),
            "boundary checkpoint preserved under RAM cap eviction"
        );
    }

    #[test]
    fn verify_sequence_block_greedy_applies_think_exit_bias_before_argmax() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let greedy_params = SamplingParams {
            temperature: 0.0,
            thinking_token_budget: 100,
            seed: 1,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 1u64;
        let mut loop_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();

        // Raw argmax in `out[0]` is token 10 (logit 12.0), while `close` (151668) has logit 10.0.
        // At think_tokens = 99/100 on a boundary ("done.\n"), greedy exit bias boosts `close` > 12.0!
        let out = vec![(10u32, 12.0f32), (20, 11.0)];
        let block = [50u32, 151668];
        let (k_acc, n_commit, force_stop) = verify_sequence_block(
            &block,
            &out,
            0,
            false,
            &greedy_params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            true,
            99,
            16,
            None,
            &mut loop_breaks,
            |row, buf| {
                buf.clear();
                if row == 0 {
                    buf.push((10, 12.0));
                    buf.push((151668, 10.0));
                } else {
                    buf.push((77, 15.0));
                }
            },
            |tid| if tid == 50 { Some("done.\n") } else { Some("word") },
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!force_stop);
        assert_eq!(k_acc, 1);
        assert_eq!(n_commit, 2);
        assert_eq!(emitted, vec![151668, 20]);
    }

    #[test]
    fn verify_sequence_block_breaks_verbatim_cycles_in_think_and_content() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 1.2,
            frequency_penalty: 0.15,
            seed: 9,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 77u64;
        let mut loop_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let out = vec![(1000u32, 18.0f32), (1001, 18.0)];
        let block = [1027u32, 1000];
        let cyc = VerbatimRepeatCycle {
            period: 28,
            repeats: 5,
            next_cycle_tok: 1000,
        };

        // 1. Inside `<think>`: immediately forces `</think>` to exit reasoning cleanly.
        let (k1, nc1, stop1) = verify_sequence_block(
            &block,
            &out,
            0,
            true,
            &params,
            true,
            &mut seen,
            &mut rng,
            open,
            close,
            true,
            200,
            1024,
            Some(cyc),
            &mut loop_breaks,
            |_, _| {},
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop1);
        assert_eq!(k1, 0);
        assert_eq!(nc1, 1);
        assert_eq!(emitted, vec![151668]);
        assert_eq!(loop_breaks, 1);

        // 2. Outside `<think>` (first content intervention): bans `next_cycle_tok` (1000) -> picks 2000.
        loop_breaks = 0;
        let (k2, nc2, stop2) = verify_sequence_block(
            &block,
            &out,
            0,
            true,
            &params,
            true,
            &mut seen,
            &mut rng,
            open,
            close,
            false,
            200,
            1024,
            Some(cyc),
            &mut loop_breaks,
            |_, buf| {
                buf.clear();
                buf.push((1000, 18.0));
                buf.push((2000, 4.0));
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop2);
        assert_eq!(k2, 0);
        assert_eq!(nc2, 1);
        assert_eq!(emitted, vec![2000]);
        assert_eq!(loop_breaks, 1);

        // 3. Persistent loop (`loop_breaks >= 2`): hard-stops cleanly with empty emission.
        loop_breaks = 2;
        let (k3, nc3, stop3) = verify_sequence_block(
            &block,
            &out,
            0,
            true,
            &params,
            true,
            &mut seen,
            &mut rng,
            open,
            close,
            false,
            200,
            1024,
            Some(cyc),
            &mut loop_breaks,
            |_, _| {},
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(stop3);
        assert_eq!(k3, 0);
        assert_eq!(nc3, 1);
        assert!(emitted.is_empty());
    }

    #[test]
    fn inter_turn_loop_guard_detects_and_breaks_verbatim_copy() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let im_end = Some(151645u32);

        let think_body: Vec<u32> = (100..120).collect();
        let tool_body: Vec<u32> = (200..216).collect();
        let mut prompt = vec![1u32, 2, 3];
        for _ in 0..2 {
            prompt.push(151667);
            prompt.extend_from_slice(&think_body);
            prompt.push(151668);
            prompt.extend_from_slice(&tool_body);
            prompt.push(151645);
            prompt.extend_from_slice(&[900, 901, 902]);
        }
        prompt.push(151667);

        let (turns, already_looped) =
            extract_prev_assistant_spans(&prompt, open, close, im_end, None);
        assert!(already_looped);
        assert_eq!(&turns[0].0[..20], &think_body[..]);
        assert_eq!(turns[0].1, tool_body);

        assert_eq!(
            detect_inter_turn_copy_bans(&think_body[..8], &turns, true, true, close, None, None)
                .as_slice(),
            &[108]
        );
        let fresh: Vec<u32> = (500..520).collect();
        assert!(
            detect_inter_turn_copy_bans(&fresh, &turns, false, true, close, None, None).is_empty()
        );
        // Right after `</think>` when `already_looped`, immediately ban token #0 of `post`
        let cur_at_close = vec![500u32, 501, 151668];
        assert_eq!(
            detect_inter_turn_copy_bans(&cur_at_close, &turns, true, false, close, None, None)
                .as_slice(),
            &[200]
        );

        // Period-2/3 alternating loop (`A -> B -> A -> B`): simultaneously ban BOTH `post_B[0]` (4000) and `post_A[0]` (2000) at `</think>`!
        let think_a: Vec<u32> = (1000..1020).collect();
        let tool_a: Vec<u32> = (2000..2016).collect();
        let think_b: Vec<u32> = (3000..3020).collect();
        let text_b: Vec<u32> = (4000..4016).collect();
        let mut alt_prompt = vec![1u32, 2, 3];
        for _ in 0..2 {
            alt_prompt.push(151667);
            alt_prompt.extend_from_slice(&think_a);
            alt_prompt.push(151668);
            alt_prompt.extend_from_slice(&tool_a);
            alt_prompt.push(151645);
            alt_prompt.push(151667);
            alt_prompt.extend_from_slice(&think_b);
            alt_prompt.push(151668);
            alt_prompt.extend_from_slice(&text_b);
            alt_prompt.push(151645);
        }
        alt_prompt.push(151667);
        let (alt_turns, alt_looped) =
            extract_prev_assistant_spans(&alt_prompt, open, close, im_end, None);
        assert!(alt_looped);
        assert_eq!(
            detect_inter_turn_copy_bans(&think_a[..8], &alt_turns, true, true, close, None, None)
                .as_slice(),
            &[1008]
        );
        let alt_bans =
            detect_inter_turn_copy_bans(&cur_at_close, &alt_turns, true, false, close, None, None);
        assert!(alt_bans.contains(4000) && alt_bans.contains(2000));

        let params = SamplingParams {
            temperature: 0.65,
            top_p: 0.95,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 42u64;
        let mut loop_breaks = 0u32;
        let mut it_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let out = vec![(108u32, 18.0f32), (109, 18.0)];
        let block = [107u32, 108];
        let mut test_bans = InterTurnBans::default();
        test_bans.push_unique(108);
        let (k, nc, stop) = verify_sequence_block_with_inter_turn(
            &block,
            &out,
            0,
            true,
            &params,
            true,
            &mut seen,
            &mut rng,
            open,
            close,
            None,
            None,
            true,
            10,
            512,
            None,
            &think_body[..8],
            &turns,
            true,
            test_bans,
            &mut loop_breaks,
            &mut it_breaks,
            |_, buf| {
                buf.clear();
                buf.push((108, 18.0));
                buf.push((777, 5.0));
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop);
        assert_eq!(k, 0);
        assert_eq!(nc, 1);
        assert_eq!(emitted, vec![777]);
        assert_eq!(it_breaks, 1);
        assert_eq!(loop_breaks, 1);
    }

    #[test]
    fn short_think_period3_loop_breaks_mid_spec_block() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let im_end = Some(151645u32);

        // Model a 7-token `<think>` Period-3 cycle (`Step A: inspect alpha status.`)
        // followed by a 16-token tool call.
        let think_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16];
        let tool_a: Vec<u32> = (200..216).collect();
        let think_b: Vec<u32> = vec![10, 21, 12, 23, 24, 25];
        let tool_b: Vec<u32> = (300..316).collect();
        let think_c: Vec<u32> = vec![10, 31, 12, 33, 34, 35];
        let tool_c: Vec<u32> = (400..416).collect();
        let mut prompt = vec![1u32, 2, 3];
        for _ in 0..2 {
            for (th, tl) in [(&think_a, &tool_a), (&think_b, &tool_b), (&think_c, &tool_c)] {
                prompt.push(151667);
                prompt.extend_from_slice(th);
                prompt.push(151668);
                prompt.extend_from_slice(tl);
                prompt.push(151645);
            }
        }
        prompt.push(151667);

        let (turns, looped) = extract_prev_assistant_spans(&prompt, open, close, im_end, None);
        assert!(looped, "Period-3 short-<think> cycle must set prev_already_looped");
        // Direct check at n = 3 (`[10, 11, 12]`) must ban token 13 BEFORE 7-token `<think>` finishes.
        assert_eq!(
            detect_inter_turn_copy_bans(&think_a[..3], &turns, true, true, close, None, None)
                .as_slice(),
            &[13]
        );
        // Non-looped history keeps `think_min = 12` untouched.
        assert!(
            detect_inter_turn_copy_bans(&think_a[..3], &turns, false, true, close, None, None)
                .is_empty()
        );

        // Simulate Step 1 greedy speculative verify where committed = `[10]` (n=1, so pos-0 bans
        // are empty) and DFlash2 speculatively drafts the entire remaining 7-token `<think>` + `</think>`!
        let committed = vec![10u32];
        let block = vec![10u32, 11, 12, 13, 14, 15, 16, 151668];
        let out: Vec<(u32, f32)> = vec![
            (11, 12.0),
            (12, 12.0),
            (13, 12.0),
            (14, 12.0),
            (15, 12.0),
            (16, 12.0),
            (151668, 12.0),
            (200, 12.0),
        ];
        let params = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 42u64;
        let mut loop_breaks = 0u32;
        let mut it_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let pos0_bans =
            detect_inter_turn_copy_bans(&committed, &turns, true, true, close, None, None);
        assert!(pos0_bans.is_empty());
        let (k, nc, stop) = verify_sequence_block_with_inter_turn(
            &block,
            &out,
            0,
            false,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            None,
            None,
            true,
            1,
            512,
            None,
            &committed,
            &turns,
            true,
            pos0_bans,
            &mut loop_breaks,
            &mut it_breaks,
            |row, buf| {
                buf.clear();
                assert_eq!(row, 2, "must resample exact mid-block row predicting token 13");
                buf.push((13, 12.0));
                buf.push((888, 9.5));
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop);
        assert_eq!(k, 2, "must accept tokens 11, 12 and break before copying 13");
        assert_eq!(nc, 3);
        assert_eq!(emitted, vec![11, 12, 888]);
        assert_eq!(it_breaks, 1);

        // Also verify mid-block `</think>` -> `<tool_call>` crossing is caught inside one block!
        let committed2 = vec![900u32, 901];
        let block2 = vec![901u32, 151668, 200, 201];
        let out2 = vec![(151668, 12.0), (200, 12.0), (201, 12.0), (202, 12.0)];
        let mut emitted2 = Vec::new();
        let (k2, nc2, stop2) = verify_sequence_block_with_inter_turn(
            &block2,
            &out2,
            0,
            false,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            None,
            None,
            true,
            2,
            512,
            None,
            &committed2,
            &turns,
            true,
            InterTurnBans::default(),
            &mut loop_breaks,
            &mut it_breaks,
            |row, buf| {
                buf.clear();
                assert_eq!(row, 1, "must resample token 0 after </think> mid-block");
                buf.push((200, 12.0));
                buf.push((300, 11.0));
                buf.push((400, 10.0));
                buf.push((999, 8.0));
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted2,
        );
        assert!(!stop2);
        assert_eq!(k2, 1);
        assert_eq!(nc2, 2);
        assert_eq!(emitted2, vec![151668, 999]);
        assert_eq!(it_breaks, 2);

        // Verify page-generation signature distinguishes reused physical pages.
        let s1 = hash_page_gens(&[(0, 1), (1, 1), (2, 1)]);
        let s2 = hash_page_gens(&[(0, 2), (1, 2), (2, 2)]);
        assert_ne!(s1, s2);
    }

    #[test]
    fn inter_turn_guard_preserves_open_tool_call_syntax() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let tc_open = Some(151657u32);
        let tc_close = Some(151658u32);
        let im_end = Some(151645u32);

        // Two prior assistant turns emit prose followed by `<tool_call> ... </tool_call>`.
        let think: Vec<u32> = (10..26).collect();
        let mut post = vec![500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511];
        post.push(151657); // <tool_call>
        post.extend_from_slice(&[600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612]);
        post.push(151658); // </tool_call>
        post.extend_from_slice(&[700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712]);

        let mut prompt = vec![1u32, 2, 3];
        for _ in 0..2 {
            prompt.push(151667);
            prompt.extend_from_slice(&think);
            prompt.push(151668);
            prompt.extend_from_slice(&post);
            prompt.push(151645);
        }
        prompt.push(151667);

        let (turns, looped) = extract_prev_assistant_spans(&prompt, open, close, im_end, tc_open);
        assert!(looped);

        // 1. Inside an open `<tool_call>` (12-token sliding window matches `600..612`):
        //    must NEVER ban token 612 (tool name / parameter key / argument).
        let mut in_tc = vec![900u32, 901, 151668, 151657];
        in_tc.extend_from_slice(&[600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611]);
        assert!(is_inside_tool_call(&in_tc, tc_open, tc_close));
        assert!(
            detect_inter_turn_copy_bans(&in_tc, &turns, true, false, close, tc_open, tc_close)
                .is_empty(),
            "open <tool_call> must never ban tool syntax tokens"
        );

        // 2. Right after prose matching prior 12-token tail before `<tool_call>`:
        //    must NOT ban `<tool_call>` (151657), which would leak raw untagged XML.
        let mut pre_tc = vec![900u32, 901, 151668];
        pre_tc.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511]);
        assert!(
            !detect_inter_turn_copy_bans(&pre_tc, &turns, true, false, close, tc_open, tc_close)
                .contains(151657),
            "mid-prose tail must not ban <tool_call> tag"
        );

        // 3. After `</tool_call>` closes, normal prose inter-turn guard resumes.
        let mut after_tc = in_tc.clone();
        after_tc.push(612);
        after_tc.push(151658);
        after_tc.extend_from_slice(&[700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711]);
        assert!(!is_inside_tool_call(&after_tc, tc_open, tc_close));
        assert_eq!(
            detect_inter_turn_copy_bans(&after_tc, &turns, true, false, close, tc_open, tc_close)
                .as_slice(),
            &[712]
        );

        // 4. Mid-block speculative verify entering `<tool_call>` must accept the
        //    entire tool-call block intact with zero inter_turn_breaks.
        let committed = vec![900u32, 901, 151668, 508, 509, 510, 511];
        let block = vec![511u32, 151657, 600, 601, 602, 603];
        let out = vec![
            (151657u32, 12.0),
            (600, 12.0),
            (601, 12.0),
            (602, 12.0),
            (603, 12.0),
            (604, 12.0),
        ];
        let params = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let mut seen = std::collections::HashMap::new();
        let mut rng = 7u64;
        let mut loop_breaks = 0u32;
        let mut it_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let (k, nc, stop) = verify_sequence_block_with_inter_turn(
            &block,
            &out,
            0,
            false,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            tc_open,
            tc_close,
            false,
            0,
            512,
            None,
            &committed,
            &turns,
            true,
            InterTurnBans::default(),
            &mut loop_breaks,
            &mut it_breaks,
            |_, buf| buf.clear(),
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop);
        assert_eq!(k, 5);
        assert_eq!(nc, 6);
        assert_eq!(emitted, vec![151657, 600, 601, 602, 603, 604]);
        assert_eq!(it_breaks, 0);
    }

    #[test]
    fn sequential_distinct_tool_calls_do_not_trigger_inter_turn_loop() {
        let open = Some(151667u32);
        let close = Some(151668u32);
        let tc_open = Some(151657u32);
        let tc_close = Some(151658u32);
        let im_end = Some(151645u32);

        // Build 3 consecutive tool calls with `preserve_thinking == false`
        // (empty `<think>\n\n</think>`) sharing >=16 leading XML tokens AND
        // >=20 trailing XML/path tokens, differing only by shard ID.
        let shared_head: Vec<u32> = (600..618).collect();
        let shared_tail: Vec<u32> = (700..722).collect();
        let make_tc = |arg_tok: u32| -> Vec<u32> {
            let mut v = vec![271u32, 151657];
            v.extend_from_slice(&shared_head);
            v.push(arg_tok);
            v.extend_from_slice(&shared_tail);
            v.push(151658);
            v
        };

        let mut prompt = vec![1u32, 2, 3];
        for arg in [9001u32, 9002, 9003] {
            prompt.push(151667);
            prompt.push(271);
            prompt.push(151668);
            prompt.extend_from_slice(&make_tc(arg));
            prompt.push(151645);
            prompt.extend_from_slice(&[800, 801, arg]);
        }
        prompt.push(151667);

        let (turns, looped) =
            extract_prev_assistant_spans(&prompt, open, close, im_end, tc_open);
        assert!(
            !looped,
            "sequential distinct tool calls with shared prefix/suffix must NOT trigger prev_already_looped"
        );
        let at_close = vec![500u32, 501, 151668];
        assert!(
            detect_inter_turn_copy_bans(&at_close, &turns, looped, false, close, tc_open, tc_close)
                .is_empty(),
            "token 0 after </think> must NOT ban <tool_call> on sequential distinct calls"
        );

        // Even with `preserve_thinking == true` and 18 shared opening `<think>`
        // tokens, two turns calling DIFFERENT tool arguments must NOT flag a loop.
        let shared_think: Vec<u32> = (300..318).collect();
        let mut p_think = vec![1u32, 2, 3];
        for arg in [9101u32, 9102] {
            p_think.push(151667);
            p_think.extend_from_slice(&shared_think);
            p_think.push(arg);
            p_think.push(151668);
            p_think.extend_from_slice(&make_tc(arg));
            p_think.push(151645);
        }
        p_think.push(151667);
        let (turns_think, looped_think) =
            extract_prev_assistant_spans(&p_think, open, close, im_end, tc_open);
        assert!(
            !looped_think,
            "shared <think> prefix with distinct tool arguments must NOT trigger prev_already_looped"
        );
        // When NOT looping, a 12..18-token shared `<think>` recap (e.g.
        // "I have all four values (29, 31, ...") must NOT ban token #12 mid-thought!
        assert!(
            detect_inter_turn_copy_bans(
                &shared_think[..12],
                &turns_think,
                false,
                true,
                close,
                tc_open,
                tc_close,
            )
            .is_empty(),
            "non-looping 12-token <think> recap must NOT ban next reasoning token"
        );
        // A true 48-token verbatim `<think>` copy when not yet looped still breaks at token 48.
        let long_think: Vec<u32> = (400..460).collect();
        let long_turns = vec![(long_think.clone(), vec![800, 801])];
        assert_eq!(
            detect_inter_turn_copy_bans(
                &long_think[..48],
                &long_turns,
                false,
                true,
                close,
                tc_open,
                tc_close,
            )
            .as_slice(),
            &[448]
        );

        // Identical repeated tool calls MUST still trigger `prev_already_looped`.
        let mut p_dup = vec![1u32, 2, 3];
        for _ in 0..2 {
            p_dup.push(151667);
            p_dup.push(271);
            p_dup.push(151668);
            p_dup.extend_from_slice(&make_tc(9001));
            p_dup.push(151645);
        }
        p_dup.push(151667);
        let (dup_turns, looped_dup) =
            extract_prev_assistant_spans(&p_dup, open, close, im_end, tc_open);
        assert!(looped_dup, "true repeated tool calls must still trigger prev_already_looped");

        // In an active tool-call loop, `<tool_call>` MUST remain banned not only at
        // token 0 after `</think>` but also after a whitespace/prose prefix token so
        // emitting `\n` at token 0 cannot bypass the guard on token 1+.
        assert!(
            detect_inter_turn_copy_bans(
                &[271, 151668],
                &dup_turns,
                true,
                false,
                close,
                tc_open,
                tc_close,
            )
            .contains(151657),
            "token 0 after </think> in active tool-call loop must ban <tool_call>"
        );
        assert!(
            detect_inter_turn_copy_bans(
                &[271, 151668, 198],
                &dup_turns,
                true,
                false,
                close,
                tc_open,
                tc_close,
            )
            .contains(151657),
            "token 1 after whitespace in active tool-call loop must still ban <tool_call>"
        );
        assert!(
            detect_inter_turn_copy_bans(
                &[271, 151668, 198, 500, 501],
                &dup_turns,
                true,
                false,
                close,
                tc_open,
                tc_close,
            )
            .contains(151657),
            "token 3 after short prose in active tool-call loop must still ban <tool_call>"
        );
        assert!(
            !detect_inter_turn_copy_bans(
                &[271, 151668, 198],
                &dup_turns,
                false,
                false,
                close,
                tc_open,
                tc_close,
            )
            .contains(151657),
            "non-looping turn must NOT ban <tool_call>"
        );

        // Emitting benign prose tokens while `<tool_call>` is banned must NOT consume
        // `inter_turn_breaks`, and a delayed `<tool_call>` after 10 prose tokens MUST
        // still be caught and replaced!
        let mut seen = std::collections::HashMap::new();
        let mut rng = 42u64;
        let mut loop_breaks = 0u32;
        let mut it_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let params = SamplingParams::default();
        let committed_prose: Vec<u32> = vec![271, 151668, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510];
        let bans_prose = detect_inter_turn_copy_bans(
            &committed_prose,
            &dup_turns,
            true,
            false,
            close,
            tc_open,
            tc_close,
        );
        assert!(bans_prose.contains(151657));
        // Benign block `[511, 512, 513]` -> 0 inter_turn_breaks consumed!
        let (_k0, n0, _s0) = verify_sequence_block_with_inter_turn(
            &[510, 511, 512],
            &[(511, 10.0), (512, 10.0), (513, 10.0)],
            0,
            false,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            tc_open,
            tc_close,
            false,
            0,
            32,
            None,
            &committed_prose,
            &dup_turns,
            true,
            bans_prose,
            &mut loop_breaks,
            &mut it_breaks,
            |_row, _buf| {},
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert_eq!(n0, 3);
        assert_eq!(emitted, vec![511, 512, 513]);
        assert_eq!(it_breaks, 0, "benign prose tokens must NOT burn inter_turn_breaks");

        // Delayed `<tool_call>` at token 1 inside the next block MUST be caught and replaced!
        let (_k1, n1, _s1) = verify_sequence_block_with_inter_turn(
            &[513, 514, 151657],
            &[(514, 10.0), (151657, 10.0), (600, 10.0)],
            0,
            false,
            &params,
            false,
            &mut seen,
            &mut rng,
            open,
            close,
            tc_open,
            tc_close,
            false,
            0,
            32,
            None,
            &committed_prose,
            &dup_turns,
            true,
            bans_prose,
            &mut loop_breaks,
            &mut it_breaks,
            |_row, buf| {
                buf.clear();
                buf.push((151657, 10.0));
                buf.push((999, 8.0));
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert_eq!(n1, 2);
        assert_eq!(emitted, vec![514, 999]);
        assert_eq!(it_breaks, 1);

        // After recovering with a fresh turn (`A, A, B`), `prev_already_looped`
        // must clear so turn 4 is not locked out of `<tool_call>`.
        p_dup.pop(); // remove trailing generation `<think>`
        p_dup.push(151667);
        p_dup.push(271);
        p_dup.push(151668);
        p_dup.extend_from_slice(&make_tc(9002));
        p_dup.push(151645);
        p_dup.push(151667);
        let (_, looped_recovered) =
            extract_prev_assistant_spans(&p_dup, open, close, im_end, tc_open);
        assert!(
            !looped_recovered,
            "already-recovered history (A, A, B) must clear prev_already_looped"
        );
    }

    #[test]
    fn seen_tokens_resets_on_think_close_and_mid_block_rollback() {
        let open = Some(151667u32);
        let close = Some(151668u32);

        // 1. Direct helper clears all `<think>` counts on `</think>` and tracks
        //    only post-`</think>` tokens afterward.
        let mut seen = std::collections::HashMap::new();
        note_seen_token_with_think_reset(&mut seen, 42, close);
        note_seen_token_with_think_reset(&mut seen, 99, close);
        assert_eq!(seen.get(&42), Some(&1));
        note_seen_token_with_think_reset(&mut seen, 151668, close);
        assert!(seen.is_empty(), "</think> must clear seen_tokens");
        note_seen_token_with_think_reset(&mut seen, 42, close);
        assert_eq!(seen.get(&42), Some(&1));
        assert_eq!(seen.get(&99), None);

        // 2. Inside a single speculative sampling block crossing `</think>`,
        //    token 42 (already seen in `<think>`) must NOT suffer presence_penalty
        //    after `</think>` is accepted.
        let params = SamplingParams {
            temperature: 0.65,
            top_p: 0.95,
            presence_penalty: 10.0,
            ..SamplingParams::default()
        };
        let mut seen_spec = std::collections::HashMap::new();
        note_seen_token_with_think_reset(&mut seen_spec, 42, close);
        let block = [42u32, 151668, 42];
        let out = [(151668u32, 15.0f32), (42, 12.0), (77, 12.0)];
        let mut rng = 12345u64;
        let mut loop_breaks = 0u32;
        let mut cands_buf = Vec::new();
        let mut dist_buf = Vec::new();
        let mut emitted = Vec::new();
        let (k, nc, stop) = verify_sequence_block(
            &block,
            &out,
            0,
            true,
            &params,
            true,
            &mut seen_spec,
            &mut rng,
            open,
            close,
            true,
            1,
            512,
            None,
            &mut loop_breaks,
            |row, buf| {
                buf.clear();
                match row {
                    0 => buf.push((151668, 20.0)),
                    // Token 42 has logit 12.0 vs decoy 55 at 8.0. If `seen_tokens`
                    // had NOT cleared on `</think>`, presence_penalty=10.0 would
                    // drop token 42 to 2.0 and reject it for decoy 55.
                    1 => {
                        buf.push((42, 12.0));
                        buf.push((55, 8.0));
                    }
                    _ => buf.push((77, 20.0)),
                }
            },
            |_| None,
            &mut cands_buf,
            &mut dist_buf,
            &mut emitted,
        );
        assert!(!stop);
        assert_eq!(k, 2);
        assert_eq!(nc, 3);
        assert_eq!(emitted, vec![151668, 42, 77]);
        assert_eq!(seen_spec.get(&42), Some(&1));
        assert_eq!(seen_spec.get(&77), Some(&1));
        assert_eq!(seen_spec.get(&151668), None);

        // 3. Mid-block rollback across `</think>` restores pre-`</think>` counts.
        let mut seen_rb = std::collections::HashMap::new();
        rebuild_seen_tokens_after_think(&mut seen_rb, &[10, 11, 12], &[13], close);
        assert_eq!(seen_rb.len(), 4);
        assert_eq!(seen_rb.get(&10), Some(&1));
        assert_eq!(seen_rb.get(&13), Some(&1));
        rebuild_seen_tokens_after_think(&mut seen_rb, &[10, 11], &[151668, 20], close);
        assert_eq!(seen_rb.len(), 1);
        assert_eq!(seen_rb.get(&20), Some(&1));
    }

    #[test]
    fn hol_queue_unblocking_and_pool_overflow_rejection() {
        use ferrite_api::protocol::FINISH_BAD_REQUEST;
        use std::collections::VecDeque;

        let make_req = |len: usize, max_tokens: u32| {
            let (tx, rx) = mpsc::channel();
            let req = PendingRequest {
                prompt_ids: vec![7u32; len],
                params: SamplingParams {
                    max_tokens,
                    ..SamplingParams::default()
                },
                reply_tx: SeqReplyTx {
                    tx,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    cancel_token: ferrite_api::CancelToken::never(),
                },
                skips: 0,
            };
            (req, rx)
        };

        let mut q = VecDeque::new();
        // 1. Oversized request exceeding pool capacity (pool = 200 pages = 800 tokens)
        let (r_bad, rx_bad) = make_req(804, 16);
        // 2. Large fitting request (needs 400/4 + 80 = 180 pages, blocked while available=100)
        let (r_large, _rx_large) = make_req(400, 0);
        // 3. Five small requests (need 40/4 + 80 = 90 <= 100 when serve_max=64)
        let mut small_rxs = Vec::new();
        q.push_back(r_bad);
        q.push_back(r_large);
        for _ in 0..5 {
            let (r_small, rx_small) = make_req(40, 0);
            small_rxs.push(rx_small);
            q.push_back(r_small);
        }

        // First 4 calls skip `r_large` to admit 4 small requests; `r_bad` is rejected immediately!
        for _ in 0..MAX_HOL_SKIPS {
            let (admitted, _) = pop_next_admittable_request(
                &mut q,
                100,
                200,
                4,
                655_360,
                64,
                true,
                |_| 0,
            )
            .expect("small request should unblock past large head");
            assert_eq!(admitted.prompt_ids.len(), 40);
        }
        // `r_bad` received FINISH_BAD_REQUEST
        match rx_bad.try_recv().unwrap() {
            ReplyMsg::Finish { status, detail } => {
                assert_eq!(status, FINISH_BAD_REQUEST);
                assert!(detail.contains("exceeds KV pool capacity"), "{detail}");
            }
            _ => panic!("expected Finish"),
        }
        // After MAX_HOL_SKIPS = 4 skips, the 5th small request is held so `r_large` isn't starved!
        assert!(
            pop_next_admittable_request(&mut q, 100, 200, 4, 655_360, 64, true, |_| 0).is_none()
        );
        // Once pool frees up (available = 200, serve_max = 64 -> headroom = 80, 100+80=180 <= 200),
        // `r_large` is admitted first!
        let (admitted_large, _) =
            pop_next_admittable_request(&mut q, 200, 200, 4, 655_360, 64, true, |_| 0)
                .expect("large request admitted once pool frees");
        assert_eq!(admitted_large.prompt_ids.len(), 400);
    }

    #[test]
    fn paged_serve_rejects_i4r_kv_dtype_fail_closed() {
        assert!(validate_paged_serve_kv_dtype(ferrite_kv::KvDtype::I8).is_ok());
        let err = validate_paged_serve_kv_dtype(ferrite_kv::KvDtype::I4R).unwrap_err();
        assert!(err.contains("i4r"), "{err}");
    }

    #[test]
    fn sjf_prefill_choice_prefers_shortest_and_anti_starves() {
        let base = std::time::Instant::now();
        let older = base;
        let newer = base + std::time::Duration::from_millis(1);

        // A +2K prefill arriving later beats an older +70K prefill (SJF).
        let cands = [(0usize, 70_000usize, older, 0u32), (1, 2_000, newer, 0)];
        assert_eq!(choose_prefill_slot(&cands), Some(1));

        // Equal remaining tokens: oldest arrival wins the tie.
        let tie = [(0, 5_000, newer, 0), (1, 5_000, older, 0)];
        assert_eq!(choose_prefill_slot(&tie), Some(1));

        // After 8 consecutive skips the oldest large prefill gets its chunk.
        let starved = [(0, 70_000, older, SJF_STARVE_LIMIT), (1, 2_000, newer, 0)];
        assert_eq!(choose_prefill_slot(&starved), Some(0));

        // 7 skips is not enough to preempt SJF yet.
        let almost = [(0, 70_000, older, SJF_STARVE_LIMIT - 1), (1, 2_000, newer, 0)];
        assert_eq!(choose_prefill_slot(&almost), Some(1));

        assert_eq!(choose_prefill_slot(&[]), None);
    }

    #[test]
    fn prefix_cache_63_hit_slots_do_not_starve_new_sessions_or_mid_ckpts() {
        // 63 historical sessions with hits > 0 must not pin the 64-slot cache:
        // eviction is pure LRU among non-protected (non-boundary) slots.
        let mut c = PrefixCheckpointCache::with_budgets(64, 10_000_000, 10_000_000);
        for i in 0..63u32 {
            let mut s = ckpt_at(vec![i + 1; (i as usize) + 1]);
            s.hits = 1 + u64::from(i);
            c.store(s);
        }
        assert_eq!(c.slots.len(), 63);
        let fresh: Vec<u32> = (500..600).collect();
        c.store(ckpt_at(fresh.clone()));
        assert_eq!(c.slots.len(), 64);
        // A mid-prefill checkpoint of the fresh session must get a slot: the
        // victim is the pure-LRU oldest hit slot, never the fresh entries.
        let mut mid = ckpt_at(fresh[..50].to_vec());
        mid.first_token = None;
        c.store(mid);
        assert_eq!(c.slots.len(), 64, "cache stays capped at max_slots");
        assert!(
            c.slots.iter().any(|s| s.prefix_tokens == fresh),
            "new session checkpoint must survive hit-pinned history"
        );
        assert!(
            c.slots
                .iter()
                .any(|s| s.prefix_tokens == fresh[..50] && s.first_token.is_none()),
            "mid-prefill checkpoint must survive"
        );
        assert!(
            !c.slots.iter().any(|s| s.prefix_tokens == vec![1]),
            "oldest hit slot is the LRU victim"
        );
    }

    #[test]
    fn prefix_cache_prunes_dead_vram_entries_before_evicting_live_sessions() {
        use ferrite_kv::{KvDtype, PagedKvPool, QsaKvGeometry};
        let mut pool =
            PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8), KvDtype::I8, 8, 64);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);
        let dead_prompt: Vec<u32> = (0..16).collect();
        pool.ensure_writable_range(0, 0, 16).unwrap();
        pool.set_committed_len(0, 16, false).unwrap();
        let dead_pages = pool.snapshot_page_gens(0, 4).unwrap();
        pool.free_seq(0, true).unwrap();

        let mut dead = ckpt_at(dead_prompt.clone());
        dead.vram_pages = dead_pages.clone();
        dead.hits = 10;
        let live_ram_prompt: Vec<u32> = (500..532).collect();
        let mut live_ram = ckpt_at(live_ram_prompt.clone());
        live_ram.qsa_kv = Some(dummy_qsa_kv(8, 1000));
        let mut c = PrefixCheckpointCache::with_budgets(2, 10_000_000, 10_000_000);
        c.store(dead);
        c.store(live_ram);
        assert_eq!(c.slots.len(), 2);

        // Consume the whole pool: dead's VRAM generations are invalidated.
        pool.reset_seq(1, false).unwrap();
        pool.ensure_writable_range(1, 0, 32).unwrap();
        assert!(!pool.are_cached_pages_valid(&dead_pages));

        // Pruning drops the dead high-hit entry so the live entry is untouched
        // and the newly arriving session fits without evicting live_ram.
        c.prune_dead_entries(&pool);
        assert_eq!(c.slots.len(), 1, "dead VRAM entry pruned");
        assert!(
            !c.slots.iter().any(|s| s.prefix_tokens == dead_prompt),
            "dead VRAM entry removed"
        );
        let fresh: Vec<u32> = (900..1400).collect();
        let mut fresh_pc = ckpt_at(fresh.clone());
        fresh_pc.qsa_kv = Some(dummy_qsa_kv(125, 1000));
        c.store(fresh_pc);
        assert_eq!(c.slots.len(), 2, "live session kept, dead slot reused");
        assert!(
            c.slots.iter().any(|s| s.prefix_tokens == live_ram_prompt),
            "existing live RAM-backed session survives"
        );
        assert!(
            c.slots.iter().any(|s| s.prefix_tokens == fresh && s.qsa_kv.is_some()),
            "fresh session stored cleanly"
        );
    }

    #[test]
    fn offload_skips_incoming_prompt_prefix_and_non_imminent_vram_slots() {
        use ferrite_kv::{KvDtype, PagedKvPool, QsaKvGeometry};
        // Pool of 2500 pages (10,000 tokens): holds two >4096-token sessions.
        let mut pool =
            PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8), KvDtype::I8, 2500, 64);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);

        // Session A (4100 tokens = 1025 pages) cached first (front of cached_lru).
        let prompt_a: Vec<u32> = (0..4100).collect();
        pool.ensure_writable_range(0, 0, 4100).unwrap();
        pool.set_committed_len(0, 4100, false).unwrap();
        let pages_a = pool.snapshot_page_gens(0, 1025).unwrap();
        pool.free_seq(0, true).unwrap();

        // Session B (4100 tokens = 1025 pages) cached second (back of cached_lru).
        let prompt_b: Vec<u32> = (10_000..14_100).collect();
        pool.ensure_writable_range(1, 0, 4100).unwrap();
        pool.set_committed_len(1, 4100, false).unwrap();
        let pages_b = pool.snapshot_page_gens(1, 1025).unwrap();
        pool.free_seq(1, true).unwrap();
        assert_eq!(pool.n_pages_free_immediate(), 450);
        assert_eq!(pool.n_pages_cached(), 2050);

        let mut c = PrefixCheckpointCache::with_budgets(8, 10_000_000, 10_000_000);
        let mut pc_a = ckpt_at(prompt_a.clone());
        pc_a.vram_pages = pages_a;
        let mut pc_b = ckpt_at(prompt_b.clone());
        pc_b.vram_pages = pages_b;
        c.store(pc_a);
        c.store(pc_b);

        // Free list (450 pages) covers a 400-page allocation -> no eviction window.
        assert!(pool.eviction_cutoff_stamp(400, 0).is_none());

        // Need 550 pages (450 free + 100 evicted from front -> only Session A is
        // in the eviction window; Session B at the back is NOT threatened).
        let cutoff = pool.eviction_cutoff_stamp(550, 0).expect("eviction imminent");
        let mut extend_a = prompt_a.clone();
        extend_a.extend_from_slice(&[99_001, 99_002, 99_003, 99_004]);
        assert_eq!(
            c.find_oldest_imminent_offloadable_vram_slot_idx(&pool, cutoff, &extend_a),
            None,
            "incoming prompt's own VRAM prefix is skipped and back-of-LRU Session B is non-imminent"
        );

        // An unrelated prompt threatens Session A at the front -> Session A selected.
        let unrelated: Vec<u32> = (50_000..54_100).collect();
        assert_eq!(
            c.find_oldest_imminent_offloadable_vram_slot_idx(&pool, cutoff, &unrelated),
            Some(0),
            "oldest threatened unrelated VRAM slot is selected"
        );

        // Cutoff 0 sits below every cached page stamp -> nothing imminent.
        assert_eq!(
            c.find_oldest_imminent_offloadable_vram_slot_idx(&pool, 0, &unrelated),
            None,
            "slots outside the imminent eviction window are skipped"
        );
    }
}
