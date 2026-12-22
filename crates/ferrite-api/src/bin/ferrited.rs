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
use ferrite_api::uds::{BatchGeneratorWithParams, FerriteIpcServer};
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
const LIVE_ARENA_SLACK: usize = 64 * 1024 * 1024;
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
    prompt: Option<String>,
    max_tokens: usize,
    lean_graph: bool,
    /// Wave 29A: lockstep batched-decode sequence count C (1 = the
    /// single-sequence path; 2..=16 runs C concurrent sequences at batch
    /// width T = C per decode step with the grouped-M16 MoE).
    batch_seqs: usize,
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
        }
    }

    /// One verify result: `drafted` drafts were verified, `accepted` of
    /// them were accepted (prefix). Updates the position estimates and,
    /// past the hold, moves the depth to the stop rule's answer.
    fn observe(&mut self, drafted: usize, accepted: usize) {
        // Half-life = 16 verifies: w = 1 - 2^(-1/16).
        let w = 1.0 - 0.5f64.powf(1.0 / 16.0);
        for d in 1..=drafted.min(ADAPT_MAX_K) {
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
/// [`mid_ckpt_step_for_pos`] so sub-32K shared tool/system prefixes get dense
/// `4K` checkpoints while multi-100K sessions do not crowd the LRU.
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
/// (`<= 32K`, e.g. tool schemas + system prompts) get dense 4K checkpoints
/// without crowding the 32-slot LRU during 100K–640K prefills.
fn mid_ckpt_step_for_pos(pos: usize, base_step: usize) -> usize {
    if base_step == 0 {
        return 0;
    }
    if pos <= 32_768 {
        base_step
    } else if pos <= 65_536 {
        base_step.max(8_192)
    } else {
        base_step.max(32_768)
    }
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

/// One host-RAM prefix checkpoint (32 live slots): the recurrent state planes
/// captured after prefilling exactly `prefix_tokens`, the PLE id window at
/// that boundary, the first sampled token the trunk produced there, and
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
}

/// LRU prefix checkpoint cache for `run_live_serve`.
///
/// The multi-turn agent pattern: every turn's prompt starts with the same
/// ~17.5K-token system prompt, and turn N+1's prompt is turn N's prompt +
/// response + new user text. `active_kv_tokens` tracks the EXACT token
/// sequence currently resident in the VRAM QSA KV pages (the last request's
/// prompt + its committed decode tokens, or the delta-prefilled span after
/// a miss). A new request may only skip prefill of `0..hit_len` when
/// `hit_len` is a shared prefix of BOTH the request and the resident KV
/// pages AND a checkpoint exists at that boundary — the KV pages then need
/// zero copies and only the ~60 MiB recurrent snapshot is restored. A
/// request whose prompt diverges from the resident pages invalidates the
/// active KV prefix before the full prefill rewrites the pages (or, in Wave 93,
/// lazily offloads the outgoing >4096-token session's QSA KV pages to host RAM
/// so concurrent subagents and the main session swap back in without cold prefill).
struct PrefixCheckpointCache {
    slots: std::collections::VecDeque<PrefixCheckpoint>,
    max_slots: usize,
    max_kv_ram_bytes: usize,
    active_kv_tokens: Vec<u32>,
    active_kv_prefix_hash: Option<u64>,
}

/// FNV-1a over the token stream (same spirit as `ferrite_kv::chunk_hash`; the
/// serve binary keeps it local).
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

impl PrefixCheckpointCache {
    #[cfg(test)]
    fn new(max_slots: usize) -> Self {
        Self::with_kv_ram_budget(max_slots, DEFAULT_PREFIX_KV_RAM_GIB * (1usize << 30))
    }

    fn with_kv_ram_budget(max_slots: usize, max_kv_ram_bytes: usize) -> Self {
        Self {
            slots: std::collections::VecDeque::new(),
            max_slots: max_slots.max(1),
            max_kv_ram_bytes,
            active_kv_tokens: Vec::new(),
            active_kv_prefix_hash: None,
        }
    }

    /// Longest resumable prefix of `prompt`: the deepest checkpoint whose
    /// token list is a prefix of `prompt` AND whose boundary is still
    /// covered by the intact VRAM KV pages (`active_kv_prefix_hash` set).
    /// Touches the winning slot to MRU.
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
        let slot = self.slots.remove(idx).expect("slot index from enumerate");
        self.slots.push_back(slot);
        Some(len)
    }

    /// Store a checkpoint at the MRU end, evicting the LRU slot past
    /// `max_slots`. Re-storing the exact same prefix replaces the older slot.
    fn store(&mut self, pc: PrefixCheckpoint) {
        if let Some(idx) = self
            .slots
            .iter()
            .rposition(|s| s.prefix_tokens == pc.prefix_tokens)
        {
            self.slots.remove(idx);
        }
        while self.slots.len() >= self.max_slots {
            self.slots.pop_front();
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
        let slot = self.slots.remove(idx).expect("slot index from enumerate");
        self.slots.push_back(slot);
        Some(len)
    }

    /// Record that VRAM QSA pages `0..tokens.len()` now hold exactly
    /// `tokens` (after a full or delta prefill).
    fn set_active_kv(&mut self, tokens: Vec<u32>) {
        self.active_kv_prefix_hash = Some(prefix_hash(&tokens));
        self.active_kv_tokens = tokens;
    }

    /// A request that will fully rewrite the KV pages drops the active
    /// prefix (checkpoints stay cached for the next shared-prefix turn).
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
         DFlash2 speculative decode, C=1 (requires FERRITE_REQUIRE_GPU=1 + flock \
         {GFX1201_LOCK}, ADR 0004; env: FERRITE_SERVE_MAX_TOKENS default \
         {DEFAULT_SERVE_MAX_TOKENS}, FERRITE_MAX_CONTEXT=<tokens> (QSA KV pool + \
         serve prompt cap, default {DEFAULT_SERVE_MAX_PROMPT_TOKENS} = 640K), \
         FERRITE_SUFFIX_DRAFT=1, FERRITE_DRAFT_POLICY=1, FERRITE_DF_DRAFT_VOCAB=1, \
         FERRITE_ADAPTIVE_DRAFT=1, FERRITE_ADAPTIVE_HOLD=<1..64>, \
         FERRITE_ADAPTIVE_MIN_K=<1..7> (default {ADAPT_MIN_K}); live serve keeps \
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
    let mut prompt: Option<String> = None;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut lean_graph = false;
    let mut batch_seqs = 1usize;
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
    if batch_seqs > 1 && (!live_gpu || prompt.is_none()) {
        return Err(format!("--batch-seqs > 1 applies to --prompt --live-gpu only\n{}", usage()));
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
        prompt,
        max_tokens,
        lean_graph,
        batch_seqs,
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

/// Wave 77A: the persistent live-serve state (exact trunk + DFlash2, C=1).
///
/// The `.rad` container and the DFlash2 kernel table are `Box::leak`ed at
/// startup: the daemon never unloads the model, and the leak keeps the
/// runner's kernel references (`Dflash2Runner<'static>`) and the gatherer's
/// mmap borrows out of a self-referential struct.
struct ServeState {
    backend: Gfx1201LiveBackend,
    runner: ferrite_runtime::dflash2_runner::Dflash2Runner<'static>,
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
    mask_block: Vec<u16>,
    arow_pinned: PinnedHost,
    suffix_enabled: bool,
    policy_enabled: bool,
    adaptive_draft: bool,
    adaptive_hold: usize,
    prefill_chunk: usize,
    serve_max: usize,
    /// Wave 78B: prompt cap for one request (`FERRITE_MAX_CONTEXT`).
    max_prompt: usize,
    /// Mid-prefill checkpoint interval in tokens (`FERRITE_MID_CKPT_STEP`, 0 disables).
    mid_ckpt_step: usize,
    /// Wave 78B / Wave 93: host-RAM prefix checkpoint cache (32 LRU slots).
    prefix: PrefixCheckpointCache,
    /// Reusable suffix/series drafter across requests (`reset()` clears dirty slots only).
    suffix_drafter: Option<ferrite_runtime::SuffixDrafter>,
    /// Wave 83: cached single-token IDs for `<think>` and `</think>`.
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    /// Wave 83: non-blocking background `ple_ngram` warmer completion flag
    /// (`FERRITE_BG_PREFAULT=1`).
    ple_warmed: Option<Arc<AtomicBool>>,
    /// Keeps the DFlash2 scratch VRAM allocations alive for the lifetime of
    /// `runner` (Wave 77A fix: dropping `sbuf`/`bbuf` at the end of
    /// `setup_live_serve` freed the scratch pointers before the first request).
    _sbuf: ferrite_hal::hip_ffi::VramBuffer,
    _bbuf: ferrite_hal::hip_ffi::VramBuffer,
    /// Wave 92: best-effort `hipHostRegister` userptr pin for `token_embd`
    /// (`0.95 GiB`, bypasses `RLIMIT_MEMLOCK` so concurrent GPU-1 training
    /// cannot evict embeddings from RAM).
    _token_embd_pin: Option<HostPinnedGuard>,
    _lock: std::fs::File,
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

/// Wave 77A: build the live serve engine — the SAME gate order and setup as
/// the one-shot `--prompt --live-gpu --dflash2` path (ADR 0004: env guard
/// (checked in `main`) -> flock -> device select -> Gate 4 VRAM preflight ->
/// open `.rad` -> exact backend -> weights -> DFlash2), kept warm across
/// requests.
fn setup_live_serve(args: &Args) -> Result<ServeState, String> {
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
    let tok = RadTokenizer::from_container(rad).map_err(|e| format!("tokenizer: {e}"))?;
    let think_open_id = {
        let ids = tok.encode("<think>");
        if ids.len() == 1 { Some(ids[0]) } else { None }
    };
    let think_close_id = {
        let ids = tok.encode("</think>");
        if ids.len() == 1 { Some(ids[0]) } else { None }
    };
    let lookup = RadTokenEmbeddingLookup::new(rad);
    let plan = WeightUploadPlan::build(rad, ferrite_hal::R9700_PROFILE.vram_bytes)
        .map_err(|e| format!("upload plan: {e}"))?;
    let (_dev_entries, dev_total) = ferrite_runtime::layer_bindings::compute_device_layout(rad, &plan)
        .map_err(|e| format!("device layout: {e}"))?;
    let weight_span = plan.vram_total_bytes.max(dev_total);
    let max_t = SERVE_MAX_T;
    let scratch_floor = {
        use ferrite_hal::arena::VramArenaPlanner;
        use ferrite_runtime::layer_bindings::{
            ActivationScratchLayout, ExactScratchLayout, qsa_pages_from_env,
        };
        let mut planner = VramArenaPlanner::new(usize::MAX);
        let layout = ActivationScratchLayout::carve(&mut planner, &cfg, max_t)
            .map_err(|e| format!("scratch probe: {e}"))?;
        let exact_layout = ExactScratchLayout::carve_exact_batched(
            &mut planner,
            &cfg,
            max_t,
            1,
            // Wave 78A: the SAME `FERRITE_MAX_CONTEXT` resolution the backend
            // carves with (default 256 pages; 655360 -> 163,840 pages).
            qsa_pages_from_env(),
        )
        .map_err(|e| format!("exact scratch probe: {e}"))?;
        layout.total_bytes() + exact_layout.total_bytes()
    };
    let weight_reserve = scratch_floor.max(WEIGHT_RESERVE_SLACK);
    let capacity = weight_span as usize + weight_reserve + LIVE_ARENA_SLACK;
    let kernels = LoadedKernelTable::load(&rt).map_err(|e| format!("kernel table: {e}"))?;
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
        rt.clone(),
        kernels,
        capacity,
        &cfg,
        max_t,
        1,
        &plan,
        Some(rad),
    )
    .map_err(|e| format!("live backend: {e}"))?;
    let ple_gatherer: PleNgramGatherer<'static> = PleNgramGatherer::new(rad);
    // Wave 47B warmers: token_embd synchronously (small), the multi-GiB PLE
    // n-gram table on a background thread joined before the first request.
    // Wave 83: `FERRITE_BG_PREFAULT=1` warms token_embd synchronously (page-cache
    // read-only, no mlock) and launches a low-priority non-blocking background
    // thread to warm ple_ngram without delaying startup or pinning RAM.
    let bg_prefault = std::env::var("FERRITE_BG_PREFAULT")
        .map(|v| v == "1")
        .unwrap_or(false);
    let prefault_on = !bg_prefault && std::env::var_os("FERRITE_NO_PREFAULT").is_none();
    let mut token_embd_pin: Option<HostPinnedGuard> = None;
    if bg_prefault || prefault_on {
        if let Some(plane) = lookup.codes_plane_bytes(rad) {
            let rep = ferrite_runtime::ple_exact::prefault_plane_opts(plane, 1, true);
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
    let ple_warmed: Option<Arc<AtomicBool>> = if bg_prefault {
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = done.clone();
        let table = ple_gatherer.table_slice();
        let (addr, len) = (table.as_ptr() as usize, table.len());
        let _ = std::thread::Builder::new()
            .name("ple-bg-warm".to_string())
            .spawn(move || {
                unsafe {
                    libc::nice(10);
                }
                let t_ple = std::time::Instant::now();
                let plane = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                if warm_plane_page_cache(plane, true) {
                    done_bg.store(true, Ordering::Release);
                    eprintln!(
                        "ferrited serve: bg warmed ple_ngram: {:.2} GiB in {:.0} ms (page cache, no mlock)",
                        len as f64 / (1u64 << 30) as f64,
                        t_ple.elapsed().as_secs_f64() * 1000.0,
                    );
                }
            });
        Some(done)
    } else {
        None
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
    let upload_t0 = std::time::Instant::now();
    let uploaded = backend
        .upload_weights(rad, &plan)
        .map_err(|e| format!("weight upload: {e}"))?;
    let upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "ferrited serve: streamed {uploaded} B of repacked device bytes into a {capacity} B arena in {upload_ms:.0} ms"
    );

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
    // Leak the second kernel-table load (one-time) so the runner is 'static.
    let df_kernels: &'static LoadedKernelTable =
        Box::leak(Box::new(LoadedKernelTable::load(&rt).map_err(|e| format!("dflash kernel table: {e}"))?));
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
    let sbuf = VramBuffer::alloc(&rt, ferrite_runtime::dflash2_runner::DF_SCRATCH_CAP)
        .map_err(|e| format!("dflash scratch: {e}"))?;
    let mut splanner = ferrite_hal::arena::VramArenaPlanner::new(ferrite_runtime::dflash2_runner::DF_SCRATCH_CAP);
    let scratch = Dflash2Scratch::carve(sbuf.ptr() as u64, &mut splanner)
        .map_err(|e| format!("dflash scratch carve: {e}"))?;
    // `Dflash2Runner::new` honors `FERRITE_DF_DRAFT_VOCAB=1` at construction.
    let mut runner = Dflash2Runner::new(rt.clone(), backend.stream_handle(), ktab, df_bindings, scratch)
        .map_err(|e| format!("dflash runner: {e}"))?;
    // C=1 drafts through runners[0].scratch().blk; the batch scratch plane
    // keeps the one-shot geometry available for future C>1 serve wiring.
    let bbuf = VramBuffer::alloc(&rt, ferrite_runtime::dflash2_runner::DF_BATCH_SCRATCH_CAP)
        .map_err(|e| format!("dflash batch scratch: {e}"))?;
    let mut bplanner =
        ferrite_hal::arena::VramArenaPlanner::new(ferrite_runtime::dflash2_runner::DF_BATCH_SCRATCH_CAP);
    let batch_scratch = Dflash2BatchScratch::carve(bbuf.ptr() as u64, &mut bplanner)
        .map_err(|e| format!("dflash batch carve: {e}"))?;
    runner.set_batch_scratch(batch_scratch);
    backend.freeze_allocs();
    let mut mask_row = vec![0u16; DF_HIDDEN];
    lookup
        .embed_token_bf16(rad, MASK_TOKEN, &mut mask_row)
        .map_err(|e| format!("mask embedding: {e}"))?;
    // Rows 1..7 of the verify block stay MASK: one upload per request, held
    // here as the 7-row staging block (the one-shot `block_host[DF_HIDDEN..]`).
    let mask_block: Vec<u16> = mask_row.repeat(DF_BLOCK - 1);
    let arow_pinned = PinnedHost::alloc(&rt, DF_HIDDEN * 2)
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
    let suffix_drafter = (suffix_enabled || policy_enabled)
        .then(|| ferrite_runtime::SuffixDrafter::new(3, 64, 1 << 16));
    let adaptive_draft = args.adaptive_draft
        || std::env::var("FERRITE_ADAPTIVE_DRAFT").map(|v| v == "1").unwrap_or(false);
    // Wave 89: prewarm spec-verify HIP graphs at startup so the first request
    // at Short / 30K / 50K pays zero Step-2 capture penalty.
    let prewarm_spec = std::env::var("FERRITE_PREWARM_SPEC")
        .map(|v| v != "0")
        .unwrap_or(true);
    if prewarm_spec && backend.exact_hip_graph() {
        let max_ctx_tokens = ferrite_runtime::layer_bindings::qsa_pages_from_env()
            * ferrite_runtime::layer_bindings::EXACT_QSA_PAGE_SLOTS;
        let widths: &[usize] = if adaptive_draft { &[4, 5, 6, 7, 8] } else { &[8] };
        let bucket_positions: Vec<usize> = [0usize, 30_000, 50_000, 180_000]
            .into_iter()
            .filter(|&p| p + 8 <= max_ctx_tokens)
            .collect();
        if !bucket_positions.is_empty() {
            let pw_t0 = std::time::Instant::now();
            let n_graphs = backend
                .prewarm_spec_verify_graphs(widths, &bucket_positions)
                .map_err(|e| format!("prewarm_spec_verify_graphs: {e}"))?;
            eprintln!(
                "ferrited serve: prewarmed {n_graphs} spec-verify {} (widths={widths:?}, pos={bucket_positions:?}) in {:.0} ms",
                if backend.aql_tape_enabled() { "AQL PassTapes" } else { "HIP graphs" },
                pw_t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
    Ok(ServeState {
        backend,
        runner,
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
        prefill_chunk: serve_prefill_chunk(),
        serve_max: serve_max_tokens(),
        max_prompt: serve_max_prompt_tokens(),
        mid_ckpt_step: serve_mid_ckpt_step(),
        // Wave 78B / Wave 93: 32 host-RAM checkpoint slots (supports multiple
        // concurrent long-context subagents + mid-prefill checkpoints) with
        // bounded host-RAM QSA KV backup (`FERRITE_PREFIX_KV_RAM_GIB`, default 16 GiB).
        prefix: PrefixCheckpointCache::with_kv_ram_budget(32, serve_prefix_kv_ram_bytes()),
        suffix_drafter,
        think_open_id,
        think_close_id,
        ple_warmed,
        _sbuf: sbuf,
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
        unsafe {
            libc::madvise(
                chunk.as_ptr().cast_mut().cast(),
                chunk.len(),
                libc::MADV_WILLNEED,
            );
        }
        let mut off = 0usize;
        while off < chunk.len() {
            acc = acc.wrapping_add(chunk[off] as u64);
            off += 4096;
        }
    }
    std::hint::black_box(acc);
    true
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
/// candidates applying `presence_penalty`, `temperature`, `top_k`, `min_p`,
/// and `top_p` (nucleus) into `out` (sorted descending by prob).
fn build_target_dist_into(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashSet<u32>,
    exclude: Option<u32>,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let temp = params.temperature.max(1e-4);
    let use_penalty = params.presence_penalty != 0.0 && !seen.is_empty();
    for &(id, mut logit) in candidates {
        if Some(id) == exclude {
            continue;
        }
        if use_penalty && seen.contains(&id) {
            logit -= params.presence_penalty;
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
    seen: &std::collections::HashSet<u32>,
    exclude: Option<u32>,
) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(candidates.len());
    build_target_dist_into(candidates, params, seen, exclude, &mut out);
    out
}

fn sample_from_topk_with_buf(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seen: &std::collections::HashSet<u32>,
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
    seen: &std::collections::HashSet<u32>,
    exclude: Option<u32>,
    rng: &mut u64,
    fallback: u32,
) -> u32 {
    let mut buf = Vec::with_capacity(candidates.len());
    sample_from_topk_with_buf(candidates, params, seen, exclude, rng, fallback, &mut buf)
}

enum TokenChunk {
    One(u32),
    Batch(Vec<u32>),
}

struct ReplySender<'a>(&'a mpsc::Sender<TokenChunk>);

impl ReplySender<'_> {
    fn send(&self, tok: u32) -> Result<(), ()> {
        self.0.send(TokenChunk::One(tok)).map_err(|_| ())
    }

    fn send_batch(&self, tokens: &[u32]) -> Result<(), ()> {
        match tokens.len() {
            0 => Ok(()),
            1 => self.send(tokens[0]),
            _ => self.0.send(TokenChunk::Batch(tokens.to_vec())).map_err(|_| ()),
        }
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

#[allow(clippy::too_many_arguments)]
fn prepare_next_draft(
    st: &mut ServeState,
    policy: &mut Option<ferrite_runtime::DraftPolicy>,
    adapt: &Option<AdaptiveDraft>,
    generated: usize,
    pos: usize,
    last_tok: u32,
    step_label: u64,
    mask_uploaded: &mut bool,
    suffix_buf: &mut [u32],
    series_buf: &mut [u32],
    block: &mut Vec<u32>,
    inflight_draft: &mut Option<(usize, u32)>,
) -> Result<DraftPlan, String> {
    use ferrite_runtime::dflash2_runner::{DF_BLOCK, DF_HIDDEN};
    let step_t0 = policy.is_some().then(std::time::Instant::now);
    let k_draft = adapt.as_ref().map_or(DF_BLOCK - 1, |ad| ad.next_k());
    let mut block_len = 1 + k_draft;
    let mut used_suffix = false;
    let mut used_series = false;
    let mut used_plain = false;
    let mut lookup_match = 0usize;
    let mut policy_gpu_t: Option<usize> = None;

    if let Some(pol) = policy.as_mut() {
        if !pol.draft_next() {
            used_plain = true;
            block_len = 1;
            block.clear();
            block.push(last_tok);
        } else {
            let tok_ref = &st.tok;
            let tok_bytes = |t: u32| -> Option<&str> { tok_ref.token_text(t) };
            let tok_piece = |s: &str| -> Option<u32> {
                let ids = tok_ref.encode(s);
                if ids.len() == 1 { Some(ids[0]) } else { None }
            };
            let sd = st
                .suffix_drafter
                .as_mut()
                .expect("policy_enabled wires the suffix drafter");
            let (lookup_k, m_lu, lookup_from_series) = lookup_series_first(
                sd,
                generated,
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
                block.clear();
                block.push(last_tok);
                block.extend_from_slice(&suffix_buf[..t - 1]);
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
    } else if let Some(sd) = st.suffix_drafter.as_mut() {
        let tok_ref = &st.tok;
        let tok_bytes = |t: u32| -> Option<&str> { tok_ref.token_text(t) };
        let tok_piece = |s: &str| -> Option<u32> {
            let ids = tok_ref.encode(s);
            if ids.len() == 1 { Some(ids[0]) } else { None }
        };
        let (k_lu, m_lu, from_series) = lookup_series_first(
            sd,
            generated,
            k_draft,
            suffix_buf,
            series_buf,
            &tok_bytes,
            &tok_piece,
        );
        // A series layout wins at width; a plain n-gram match must also
        // be deep enough to trust (the Wave 75C rule).
        if k_lu >= k_draft && (from_series || m_lu >= 5) {
            block.clear();
            block.push(last_tok);
            block.extend_from_slice(&suffix_buf[..k_draft]);
            block_len = 1 + k_draft;
            if from_series {
                used_series = true;
            } else {
                used_suffix = true;
            }
        }
    }

    // The GPU draft runs unless a lookup/plain round replaced it.
    if !used_suffix && !used_series && !used_plain {
        let arow = unsafe {
            std::slice::from_raw_parts_mut(st.arow_pinned.as_mut_ptr() as *mut u16, DF_HIDDEN)
        };
        if let Some(plane) = st.embd_plane.filter(|_| st.plane_ok) {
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
                .map_err(|e| format!("embed anchor {last_tok}: {e}"))?;
        }
        let blk = st.runner.scratch().blk;
        st.rt
            .memcpy_htod_async(
                blk as *mut std::os::raw::c_void,
                st.arow_pinned.as_ptr(),
                DF_HIDDEN * 2,
                st.backend.stream_handle(),
            )
            .map_err(|e| format!("anchor emb h2d: {e}"))?;
        if !*mask_uploaded {
            st.rt
                .memcpy_htod_async(
                    (blk + (DF_HIDDEN * 2) as u64) as *mut std::os::raw::c_void,
                    st.mask_block.as_ptr() as *const std::os::raw::c_void,
                    (DF_BLOCK - 1) * DF_HIDDEN * 2,
                    st.backend.stream_handle(),
                )
                .map_err(|e| format!("mask emb h2d: {e}"))?;
            *mask_uploaded = true;
        }
        st.runner
            .launch_draft_7_tokens_with_anchor_async(blk, pos, last_tok)
            .map_err(|e| format!("draft step {step_label}: {e}"))?;
        *inflight_draft = Some((pos, last_tok));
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

/// Wave 77A: serve ONE request end to end: reset -> chunked prefill (any
/// prompt up to `SERVE_MAX_PROMPT_TOKENS`) -> the C=1 DFlash2 spec loop,
/// streaming every committed token into `reply` as it is verified. Stops on
/// client cancel (send error), an EOS token, or `serve_max` tokens.
fn serve_one_request(
    st: &mut ServeState,
    prompt_ids: &[u32],
    params: SamplingParams,
    reply: &ReplySender<'_>,
) -> Result<(), String> {
    use ferrite_runtime::dflash2_runner::{
        DF_BLOCK, DF_HIDDEN, DF_K_FC, DF_WINDOW, INGEST_PREFILL_MAX_T,
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt".to_string());
    }
    if prompt_ids.len() > st.max_prompt {
        return Err(format!(
            "prompt of {} tokens exceeds the serve cap of {}",
            prompt_ids.len(),
            st.max_prompt
        ));
    }
    let serve_max = if params.max_tokens > 0 {
        st.serve_max.min(params.max_tokens as usize)
    } else {
        st.serve_max
    };
    let use_sampling = params.temperature > 0.0;
    st.backend.set_lm_topk_gpu(use_sampling);
    let greedy_screened = std::env::var("FERRITE_GREEDY_SCREENED").map(|v| v == "1").unwrap_or(false);
    st.backend.set_lm_head_screened(!use_sampling && greedy_screened);
    let track_seen = use_sampling && params.presence_penalty != 0.0;
    let mut rng_state: u64 = if params.seed != 0 {
        params.seed
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x517C_C1B7_2722_0A95)
            ^ (prompt_ids.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    };
    let mut seen_tokens: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut dist_buf: Vec<(u32, f32)> = if use_sampling {
        Vec::with_capacity(64)
    } else {
        Vec::new()
    };
    let mut cands_buf: Vec<(u32, f32)> = if use_sampling {
        Vec::with_capacity(64)
    } else {
        Vec::new()
    };
    let think_open_id = st.think_open_id;
    let think_close_id = st.think_close_id;
    let mut in_think = think_open_id.is_some() && prompt_ids.last().copied() == think_open_id;
    let mut think_tokens = 0u32;

    let ctrl = StepControlSlot::default();
    // --- 0. Wave 78B / Wave 93: prefix checkpoint lookup + multi-session host-RAM QSA KV swap ---
    let vram_hit = st.prefix.lookup_hit(prompt_ids).unwrap_or(0);
    // Wave 80/81: protect a warm long-context session (>4096 tokens) from being
    // evicted by a short auxiliary background request (<=4096 tokens, vram_hit==0).
    let shield_active = vram_hit == 0
        && prompt_ids.len() <= 4096
        && st.prefix.active_kv_tokens.len() > 4096;
    let mut hit_len = vram_hit;
    let mut ram_save_ms = 0.0f64;
    let mut ram_load_ms = 0.0f64;
    if vram_hit == 0 && !shield_active {
        // Step A: Lazy offload outgoing VRAM session (>4096 tokens) to host RAM.
        if st.prefix.max_kv_ram_bytes > 0
            && let Some(out_idx) = st.prefix.find_outgoing_evict_slot_idx()
            && st.prefix.slots[out_idx].qsa_kv.is_none()
        {
            let n_pages = st.prefix.slots[out_idx].prefix_tokens.len().div_ceil(4);
            let est_bytes = n_pages.saturating_mul(45_000);
            let reclaimable = st.prefix.reclaimable_same_session_kv_bytes(out_idx);
            let mem_avail = ferrite_runtime::ple_exact::mem_available_bytes().unwrap_or(0);
            if est_bytes <= st.prefix.max_kv_ram_bytes
                && mem_avail.saturating_add(reclaimable as u64)
                    >= 20 * (1u64 << 30) + est_bytes as u64
            {
                let t_s = std::time::Instant::now();
                let backup = st
                    .backend
                    .save_qsa_kv_prefix_pages(n_pages)
                    .map_err(|e| format!("save_qsa_kv_prefix_pages: {e}"))?;
                ram_save_ms = t_s.elapsed().as_secs_f64() * 1000.0;
                st.prefix.attach_qsa_kv(out_idx, backup);
            }
        }
        // Step B: Restore incoming session from Host-RAM QSA KV if cached.
        if let Some(ram_hit) = st.prefix.lookup_ram_hit(prompt_ids) {
            let t_l = std::time::Instant::now();
            let prefix_tokens = {
                let slot = st.prefix.slots.back().expect("ram hit implies MRU slot");
                st.backend
                    .restore_qsa_kv_prefix_pages(slot.qsa_kv.as_ref().expect("ram hit has qsa_kv"))
                    .map_err(|e| format!("restore_qsa_kv_prefix_pages: {e}"))?;
                slot.prefix_tokens.clone()
            };
            ram_load_ms = t_l.elapsed().as_secs_f64() * 1000.0;
            st.prefix.set_active_kv(prefix_tokens);
            hit_len = ram_hit;
        }
    }
    let serve_max = if shield_active {
        // Keep short shielded requests within the backed-up 8192-token page span
        // (leaving 8 tokens of spec-verify slack).
        serve_max.min(8192usize.saturating_sub(prompt_ids.len() + 8).max(1))
    } else {
        serve_max
    };
    let (shield_backup, shield_prev_kv) = if shield_active {
        let active_pages = st.prefix.active_kv_tokens.len().div_ceil(4);
        let max_gen = serve_max;
        let shield_pages = (prompt_ids.len() + max_gen + 8)
            .div_ceil(4)
            .min(active_pages);
        let backup = st
            .backend
            .save_qsa_kv_prefix_pages(shield_pages)
            .map_err(|e| format!("save_qsa_kv_prefix_pages: {e}"))?;
        let prev_kv = st.prefix.active_kv_tokens.clone();
        (Some(backup), Some(prev_kv))
    } else {
        (None, None)
    };
    // --- 1. per-request reset: trunk planes, drafter window, PLE ---
    // On a prefix hit the checkpoint restore below replaces the zeroing
    // reset: the QSA KV pages 0..hit_len stay intact in VRAM (zero copies)
    // and the recurrent planes are reloaded from the host snapshot.
    if hit_len == 0 {
        st.backend
            .reset_all_decode_state(1)
            .map_err(|e| format!("reset_all_decode_state: {e}"))?;
        if !shield_active {
            st.prefix.invalidate_active_kv();
        }
    }
    let mut ple_states = vec![PleState::cold()];
    if hit_len > 0 {
        let slot = st.prefix.slots.back().expect("a hit implies a slot");
        st.backend
            .restore_recurrent_checkpoint(&slot.ckpt)
            .map_err(|e| format!("restore_recurrent_checkpoint: {e}"))?;
        if let Some(ref df_kv) = slot.df_kv {
            st.runner
                .restore_kv_window(df_kv)
                .map_err(|e| format!("restore_kv_window: {e}"))?;
        } else {
            st.runner.reset_window_state();
        }
        ple_states[0].ids = slot.ple_ids;
    } else {
        st.runner.reset_window_state();
    }
    let mut policy: Option<ferrite_runtime::DraftPolicy> =
        st.policy_enabled.then(|| ferrite_runtime::DraftPolicy::new(DF_BLOCK, 0.03, true, 0.0));
    let mut adapt: Option<AdaptiveDraft> =
        st.adaptive_draft.then(|| AdaptiveDraft::with_hold(st.adaptive_hold));

    // --- 2. chunked prefill (SERVE_PREFILL_CHUNK rows per launch).
    // Wave 78B: on a prefix hit only prompt_ids[hit_len..] is prefilled;
    // the trunk resumes from the restored recurrent state at hit_len.
    // Wave 79B: the chunk widens to the serve carve's row capacity
    // (default 32) and the DFlash2 tap ingest only fires for chunks that
    // end inside the drafter's sliding window. ---
    let t0 = std::time::Instant::now();
    st.backend.set_spec_anchor_mode(false);
    let prefill_chunk = st.prefill_chunk;
    let mut pos = hit_len;
    let mut first = if hit_len > 0 {
        st.prefix
            .slots
            .back()
            .expect("a hit implies a slot")
            .first_token
            .unwrap_or(0)
    } else {
        0u32
    };
    if !st.backend.ple_prefaulted()
        && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
    {
        st.backend.set_ple_prefaulted(true);
    }
    let mid_ckpt_step = st.mid_ckpt_step;
    let mut last_ckpt_at = hit_len;
    let mut row_bufs: Vec<Vec<u16>> = if st.plane_ok {
        Vec::new()
    } else {
        (0..prefill_chunk).map(|_| vec![0u16; st.cfg.hidden_size]).collect()
    };
    // Wave 82: async double-buffered GPU-CPU PLE prefill pipeline. While chunk
    // `ci` executes on GPU via `execute_exact_trunk_prefill_chunk_no_tail_async`,
    // CPU threads gather chunk `ci+1`'s PLE n-gram rows into `next_ple` (plus
    // MADV_WILLNEED lookahead for `ci+2`), hiding cold PLE faults + gather time
    // completely behind the ~80-150 ms GPU trunk pass.
    let chunks: Vec<&[u32]> = prompt_ids[hit_len..].chunks(prefill_chunk).collect();
    let ple_emb = ferrite_runtime::ple_exact::PLE_EMBED_DIM;
    let ple_prefaulted = st.backend.ple_prefaulted();
    let ple_gatherer = &st.ple_gatherer;
    let mut prefill_ple_cold = !ple_prefaulted;
    let mut cur_ple: Vec<u16> = Vec::new();
    let mut next_ple: Vec<u16> = Vec::new();
    let mut ple_ids_buf: Vec<i64> = Vec::with_capacity(prefill_chunk.min(prompt_ids.len() - hit_len));
    let mut prefill_ids: Vec<i64> = Vec::with_capacity(prefill_chunk.min(prompt_ids.len() - hit_len));
    // Adaptive prefill PLE eviction guard: even when `ple_prefaulted` was true
    // at startup, concurrent host memory pressure can evict parts of the 19 GiB
    // PLE table from page cache. Measure gather latency and switch immediately
    // to `MADV_WILLNEED` + 16-thread parallel gather for chunk 0's remainder
    // and all subsequent chunks.
    let gather_chunk_ple = |ple_st: &mut PleState,
                            ch: &[u32],
                            ids_buf: &mut Vec<i64>,
                            dst: &mut Vec<u16>,
                            parallel_warm: bool,
                            cold: &mut bool| {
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
    };
    let mut cur_ple_ids = ple_states[0].ids;
    let mut pending_final_ingest: Option<(u64, usize, usize, usize)> = None;
    if let Some(&first_chunk) = chunks.first() {
        gather_chunk_ple(
            &mut ple_states[0],
            first_chunk,
            &mut ple_ids_buf,
            &mut cur_ple,
            true,
            &mut prefill_ple_cold,
        );
        cur_ple_ids = ple_states[0].ids;
        if prefill_ple_cold && chunks.len() >= 2 {
            ple_ids_buf.clear();
            ple_ids_buf.extend(chunks[1].iter().map(|&t| t as i64));
            st.ple_gatherer.prefetch_tokens(&ple_states[0], &ple_ids_buf);
        }
    }
    for (ci, &chunk) in chunks.iter().enumerate() {
        let hi = pos + chunk.len();
        let is_final_chunk = ci + 1 == chunks.len();
        prefill_ids.clear();
        prefill_ids.extend(chunk.iter().map(|&t| t as i64));
        let refs: Vec<&[u16]> = if st.plane_ok {
            let plane = st.embd_plane.expect("plane_ok implies a plane");
            chunk
                .iter()
                .map(|&t| {
                    let off = t as usize * st.cfg.hidden_size * 2;
                    unsafe {
                        std::slice::from_raw_parts(plane.as_ptr().add(off).cast::<u16>(), st.cfg.hidden_size)
                    }
                })
                .collect()
        } else {
            for (j, &t) in chunk.iter().enumerate() {
                st.lookup
                    .embed_token_bf16(st.rad, t, &mut row_bufs[j])
                    .map_err(|e| format!("embed token {t}: {e}"))?;
            }
            row_bufs[..chunk.len()].iter().map(|r| r.as_slice()).collect()
        };
        let ple_arg = Some(PleSeam::GpuPreGathered(&cur_ple));
        let mut next_ple_ids = cur_ple_ids;
        if is_final_chunk {
            // Wave 83: run Layers 0..39 on all chunk rows, then run ONLY the
            // final row (`chunk.len() - 1`) through the T=1 tail + LM head +
            // 62 KiB D2H readback (slot 0 of host_partial_{logits,ids}).
            let (argmax_tok, _) = st
                .backend
                .execute_exact_trunk_prefill_final_chunk(ctrl, &refs, &prefill_ids, pos, ple_arg)
                .map_err(|e| format!("prefill chunk {ci}: {e}"))?;
            first = if use_sampling {
                st.backend.lm_head_topk_from_last_step_into(0, 64, &mut cands_buf);
                sample_from_topk_with_buf(
                    &cands_buf,
                    &params,
                    &seen_tokens,
                    None,
                    &mut rng_state,
                    argmax_tok,
                    &mut dist_buf,
                )
            } else {
                argmax_tok
            };
        } else {
            // Wave 81/82: non-final prefill chunks skip the 508 MB LM head + D2H
            // readback and launch asynchronously so CPU gathers chunk `ci+1` PLE
            // concurrently while the GPU executes chunk `ci`.
            st.backend
                .execute_exact_trunk_prefill_chunk_no_tail_async(ctrl, &refs, &prefill_ids, pos, ple_arg)
                .map_err(|e| format!("prefill chunk {ci}: {e}"))?;
            gather_chunk_ple(
                &mut ple_states[0],
                chunks[ci + 1],
                &mut ple_ids_buf,
                &mut next_ple,
                false,
                &mut prefill_ple_cold,
            );
            next_ple_ids = ple_states[0].ids;
            if prefill_ple_cold && ci + 2 < chunks.len() {
                ple_ids_buf.clear();
                ple_ids_buf.extend(chunks[ci + 2].iter().map(|&t| t as i64));
                st.ple_gatherer.prefetch_tokens(&ple_states[0], &ple_ids_buf);
            }
            st.backend
                .finish_async_prefill_chunk()
                .map_err(|e| format!("prefill chunk {ci} sync: {e}"))?;
        }
        // Wave 79B: skip the drafter ingest for chunks that end outside the
        // sliding window; Wave 84 / Wave 88: ingest the surviving window suffix
        // in `INGEST_PREFILL_MAX_T` (2048)-token slices via `ingest_context_taps_prefill`,
        // skipping any pre-window tokens inside a straddling chunk. On the final
        // chunk, defer the ingest until AFTER `ttft` and `reply.send(first)`.
        let df_window_start = prompt_ids.len().saturating_sub(DF_WINDOW);
        if should_ingest_prefill_chunk(hi, prompt_ids.len(), DF_WINDOW) {
            let skip = df_window_start.saturating_sub(pos);
            let row_stride = DF_K_FC * 2;
            let base_off = (skip * row_stride) as u64;
            if is_final_chunk {
                pending_final_ingest = Some((base_off, pos + skip, chunk.len() - skip, row_stride));
            } else {
                for (row_off, n, end) in prefill_ingest_slices(
                    pos + skip,
                    chunk.len() - skip,
                    INGEST_PREFILL_MAX_T,
                    row_stride,
                ) {
                    st.runner
                        .ingest_context_taps_prefill(
                            st.taps_dev + base_off + row_off,
                            n,
                            end - n,
                            row_stride,
                        )
                        .map_err(|e| format!("prefill ingest {ci}: {e}"))?;
                }
            }
        }
        pos = hi;
        // Tiered mid-prefill checkpoints (`4K` <= 32K, `8K` <= 64K, `32K` > 64K
        // via `mid_ckpt_step_for_pos`; `0` disables) so brand-new sessions
        // sharing a static tools/system prefix get immediate zero-copy VRAM
        // hits, while skipping the final 2K tail since end-of-prompt checkpoint
        // runs right after TTFT.
        let eff_ckpt_step = mid_ckpt_step_for_pos(pos, mid_ckpt_step);
        if !shield_active
            && eff_ckpt_step > 0
            && pos + 2048 < prompt_ids.len()
            && pos / eff_ckpt_step > last_ckpt_at / eff_ckpt_step
        {
            last_ckpt_at = pos;
            let ckpt = st
                .backend
                .save_recurrent_checkpoint()
                .map_err(|e| format!("mid-prefill checkpoint {pos}: {e}"))?;
            st.prefix.store(PrefixCheckpoint {
                prefix_tokens: prompt_ids[..pos].to_vec(),
                ckpt,
                ple_ids: cur_ple_ids,
                first_token: if is_final_chunk { Some(first) } else { None },
                df_kv: None,
                qsa_kv: None,
            });
        }
        if !is_final_chunk {
            std::mem::swap(&mut cur_ple, &mut next_ple);
            cur_ple_ids = next_ple_ids;
        }
    }
    st.backend.set_spec_anchor_mode(true);
    let ttft = t0.elapsed();

    // --- 3. C=1 DFlash2 spec verify loop, streaming every commit ---
    let mut generated = 1usize; // the prefill's first argmax
    // Wave 78B: every token whose KV landed in the VRAM pages after the
    // prompt (the committed decode stream); extends the resident prefix.
    let mut committed: Vec<u32> = Vec::new();
    let mut steps = 0u64;
    let mut accepted = 0u64;
    let mut drafted = 0u64;
    let mut suffix_hits = 0u64;
    let mut series_hits = 0u64;
    let mut mask_uploaded = false;
    let mut cancelled = false;
    let mut eos = false;
    let mut suffix_buf = [0u32; DF_BLOCK];
    let mut series_buf = [0u32; DF_BLOCK];
    let mut block: Vec<u32> = Vec::with_capacity(DF_BLOCK);
    let mut step_emitted: Vec<u32> = Vec::with_capacity(DF_BLOCK);
    let mut to_send: Vec<u32> = Vec::with_capacity(DF_BLOCK);
    let mut ids: Vec<i64> = Vec::with_capacity(DF_BLOCK);
    let mut positions = [0u32; DF_BLOCK];
    let mut vrows: Vec<Vec<u16>> = if st.plane_ok {
        Vec::new()
    } else {
        (0..DF_BLOCK).map(|_| vec![0u16; st.cfg.hidden_size]).collect()
    };
    let mut last_tok = first;
    if track_seen {
        seen_tokens.insert(first);
    }
    advance_think_state(
        first,
        think_open_id,
        think_close_id,
        &mut in_think,
        &mut think_tokens,
    );
    if reply.send(first).is_ok() {
        // the prefill token streams first; EOS there ends the request too
        eos = is_stop_token_id(st.tok.eos(), st.tok.eot(), st.tok.token_text(first), first);
    } else {
        cancelled = true;
    }
    // Wave 83 / Wave 87 / Wave 88: save end-of-prompt checkpoint (does not touch
    // `st.taps_dev`), then queue final-chunk `ingest_context_taps_prefill`
    // asynchronously on GPU while CPU executes `note_prompt_tokens`,
    // `note_context_token`, and `SuffixDrafter::sync` in parallel.
    if !shield_active && pos > last_ckpt_at {
        last_ckpt_at = pos;
        let ckpt = st
            .backend
            .save_recurrent_checkpoint()
            .map_err(|e| format!("end-of-prompt checkpoint: {e}"))?;
        st.prefix.store(PrefixCheckpoint {
            prefix_tokens: prompt_ids.to_vec(),
            ckpt,
            ple_ids: ple_states[0].ids,
            first_token: Some(first),
            df_kv: None,
            qsa_kv: None,
        });
    }
    if !shield_active {
        st.prefix.set_active_kv(prompt_ids.to_vec());
        debug_assert_eq!(last_ckpt_at, pos);
    }
    if !eos && !cancelled && generated < serve_max {
        if let Some((base_off, start_pos, len, row_stride)) = pending_final_ingest.take() {
            for (row_off, n, end) in
                prefill_ingest_slices(start_pos, len, INGEST_PREFILL_MAX_T, row_stride)
            {
                st.runner
                    .ingest_context_taps_prefill(
                        st.taps_dev + base_off + row_off,
                        n,
                        end - n,
                        row_stride,
                    )
                    .map_err(|e| format!("prefill ingest final: {e}"))?;
            }
        }
        // Wave 89: snapshot the DFlash2 sliding window AFTER `pending_final_ingest`
        // finishes so the stored end-of-prompt checkpoint holds the full <= 2048 context.
        if !shield_active
            && let Some(slot) = st.prefix.slots.back_mut()
            && slot.prefix_tokens == prompt_ids
            && slot.df_kv.is_none()
        {
            slot.df_kv = st.runner.save_kv_window().ok();
        }
    }
    st.runner.note_prompt_tokens(prompt_ids);
    st.runner.note_context_token(first);
    if let Some(sd) = st.suffix_drafter.as_mut() {
        sd.sync(prompt_ids);
        sd.append(&[first]);
    }
    let decode_start = std::time::Instant::now();
    let mut inflight_draft: Option<(usize, u32)> = None;
    let mut next_draft: Option<DraftPlan> = None;
    let ple_emb = ferrite_runtime::ple_exact::PLE_EMBED_DIM;
    // Wave 91: adaptive page-cache eviction guard. When host RAM pressure
    // (e.g. a concurrent GPU-1 training job) evicts parts of the 19 GiB
    // `ple_ngram` mmap even after startup prefault, `gather_tokens_bf16_serial`
    // hits serial NVMe major faults (>200 us). Flipping to `prefetch_tokens`
    // (`MADV_WILLNEED`) + 8-thread `gather_tokens_bf16_bounded` for the next
    // 64 steps queues NVMe reads in parallel, with zero overhead when hot.
    let mut ple_evict_cooldown: u32 = 0;
    while !cancelled && !eos && generated < serve_max {
        if !st.backend.ple_prefaulted()
            && st.ple_warmed.as_ref().is_some_and(|w| w.load(Ordering::Acquire))
        {
            st.backend.set_ple_prefaulted(true);
        }
        steps += 1;
        let plan = if let Some(plan) = next_draft.take() {
            plan
        } else {
            prepare_next_draft(
                st,
                &mut policy,
                &adapt,
                generated,
                pos,
                last_tok,
                steps,
                &mut mask_uploaded,
                &mut suffix_buf,
                &mut series_buf,
                &mut block,
                &mut inflight_draft,
            )?
        };
        let step_t0 = plan.step_t0;
        let k_draft = plan.k_draft;
        let mut block_len = plan.block_len;
        let used_suffix = plan.used_suffix;
        let used_series = plan.used_series;
        let used_plain = plan.used_plain;
        let lookup_match = plan.lookup_match;
        if used_series {
            series_hits += 1;
        } else if used_suffix {
            suffix_hits += 1;
        }
        // Wave 90A: overlap CPU verify-input prep with the in-flight GPU
        // DFlash2 draft before `finish_draft_7_tokens()` stalls on
        // `stream_synchronize`. `positions`, the anchor token id, and the
        // anchor PLE row (`t = 0`) depend only on `(pos, last_tok, pre_ids)`,
        // with zero GPU/stream interaction.
        let pre_ids = ple_states[0].ids;
        for (t, slot) in positions.iter_mut().enumerate() {
            *slot = (pos + t) as u32;
        }
        ids.clear();
        ids.push(last_tok as i64);
        let ple_prefaulted = st.backend.ple_prefaulted();
        let use_ple_madvise = !ple_prefaulted || ple_evict_cooldown > 0;
        let draft_inflight = inflight_draft.is_some();
        let verify_len = plan.policy_gpu_t.unwrap_or(block_len);
        if draft_inflight {
            if use_ple_madvise {
                st.ple_gatherer.prefetch_tokens(&ple_states[0], &ids[..1]);
            }
            let host_ple = st
                .backend
                .host_ple_e_mut_slice(ple_emb)
                .map_err(|e| format!("host_ple_e anchor step {steps}: {e}"))?;
            let t_ple0 = std::time::Instant::now();
            st.ple_gatherer.gather_tokens_bf16_serial(
                &mut ple_states[0],
                &ids[..1],
                host_ple,
            );
            if ple_prefaulted && !use_ple_madvise && t_ple0.elapsed().as_micros() > 200 {
                ple_evict_cooldown = 64;
            }
            st.backend
                .prestage_step_inputs(ctrl, &positions[..verify_len], true)
                .map_err(|e| format!("prestage step {steps}: {e}"))?;
        }
        if inflight_draft.take().is_some() {
            let draft = st
                .runner
                .finish_draft_7_tokens()
                .map_err(|e| format!("draft step {steps}: {e}"))?;
            block.clear();
            block.push(last_tok);
            block.extend_from_slice(&draft);
            block.truncate(block_len);
            if let Some(t) = plan.policy_gpu_t {
                block_len = t;
                block.truncate(block_len);
            }
        }
        drafted += block_len as u64 - 1;
        // --- verify: ONE T = block_len trunk block ---
        let arow_view: Option<&[u16]> = if !used_suffix && !used_series && !used_plain {
            Some(unsafe { std::slice::from_raw_parts(st.arow_pinned.as_ptr() as *const u16, DF_HIDDEN) })
        } else {
            None
        };
        debug_assert_eq!(block.len(), block_len);
        debug_assert_eq!(block[0], last_tok);
        for &tok in &block[1..] {
            ids.push(tok as i64);
        }
        let mut refs_stack: [&[u16]; DF_BLOCK] = [&[]; DF_BLOCK];
        if let Some(plane) = st.embd_plane.filter(|_| st.plane_ok) {
            for (t, &tok) in block.iter().enumerate() {
                if t == 0
                    && let Some(arow_s) = arow_view
                {
                    refs_stack[t] = arow_s;
                } else {
                    if (tok as usize) >= st.embd_vocab {
                        return Err(format!(
                            "verify block token {tok} out of embedding vocab {}",
                            st.embd_vocab
                        ));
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
            for (t, &tok) in block.iter().enumerate() {
                if t > 0 || arow_view.is_none() {
                    st.lookup
                        .embed_token_bf16(st.rad, tok, &mut vrows[t])
                        .map_err(|e| format!("verify embed: {e}"))?;
                }
            }
            for t in 0..block_len {
                refs_stack[t] = if t == 0
                    && let Some(arow_s) = arow_view
                {
                    arow_s
                } else {
                    vrows[t].as_slice()
                };
            }
        }
        let ple_gather_start = usize::from(draft_inflight);
        let ple_tail_len = block_len - ple_gather_start;
        if ple_tail_len > 0 {
            let tail_ids = &ids[ple_gather_start..block_len];
            let host_ple = st
                .backend
                .host_ple_e_mut_slice(block_len * ple_emb)
                .map_err(|e| format!("host_ple_e tail step {steps}: {e}"))?;
            let tail_dst = &mut host_ple[ple_gather_start * ple_emb..block_len * ple_emb];
            let use_tail_madvise = !ple_prefaulted || ple_evict_cooldown > 0;
            if use_tail_madvise {
                ple_evict_cooldown = ple_evict_cooldown.saturating_sub(1);
                st.ple_gatherer.prefetch_tokens(&ple_states[0], tail_ids);
                if ple_tail_len >= 2 {
                    st.ple_gatherer
                        .gather_tokens_bf16_bounded(&mut ple_states[0], tail_ids, tail_dst, 8);
                } else {
                    st.ple_gatherer
                        .gather_tokens_bf16_serial(&mut ple_states[0], tail_ids, tail_dst);
                }
            } else {
                let t_ple = std::time::Instant::now();
                st.ple_gatherer
                    .gather_tokens_bf16_serial(&mut ple_states[0], tail_ids, tail_dst);
                if t_ple.elapsed().as_micros() > 200 {
                    ple_evict_cooldown = 64;
                }
            }
        }
        // `execute_exact_trunk_step_positions*` calls `wait_spec_restore()`
        // after staging QSA/embed/control H2Ds and before `ple_seam_work` +
        // the trunk graph, keeping any aux-stream restore overlap maximal.
        let mut async_ingest_fired = false;
        let ingest_done_ev_opt = if st.backend.spec_ingest_overlap_enabled() {
            st.backend.ingest_done_event_handle()
        } else {
            None
        };
        let verify_res = if let Some(ingest_done_ev) = ingest_done_ev_opt {
            let runner = &mut st.runner;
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
                &ids,
                &positions[..block_len],
                Some(PleSeam::GpuHostPinned),
                Some(&mut on_taps_ready),
            )
        } else {
            st.backend.execute_exact_trunk_step_positions(
                ctrl,
                &refs_stack[..block_len],
                &ids,
                &positions[..block_len],
                Some(PleSeam::GpuHostPinned),
            )
        };
        let out = match verify_res {
            Ok(out) => out,
            Err(e) => {
                if async_ingest_fired
                    && let Some(ingest_done_ev) = ingest_done_ev_opt
                {
                    let _ = st.runner.commit_ingested_kv(0, pos, ingest_done_ev);
                }
                return Err(format!("verify step {steps}: {e}"));
            }
        };
        // --- acceptance + rollback (greedy or exact Leviathan-Chen sampling) ---
        if steps == 1 {
            committed.push(first);
        }
        let drafts = &block[1..];
        step_emitted.clear();
        let mut k = 0usize;
        // Track `(sim_in_think, sim_think_tokens)` inside the verify loop
        // BEFORE `n_commit` and `restore_spec_state_seqs`:
        // 1. Over the final 25% of `thinking_token_budget`, apply a smooth
        //    `</think>` logit-bias ramp (with extra sentence/newline boundary
        //    preference) so reasoning models wrap up cleanly instead of getting
        //    hard-chopped mid-word.
        // 2. If the hard cap is still reached at slot `k`, force `</think>` at
        //    slot `k` (either accepting a drafted `</think>` or ending the
        //    block at `n_commit = k + 1` with `last_tok = </think>`) so GPU
        //    KV/GDN/PLE/DFlash2 state stays 100% bit-exact with streamed tokens.
        let think_budget = params.thinking_token_budget;
        let mut sim_in_think = in_think;
        let mut sim_think_tokens = think_tokens;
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
                        seen_tokens.insert(close_id);
                    }
                    if drafts[k] == close_id {
                        k += 1;
                        continue;
                    } else {
                        broke = true;
                        break;
                    }
                }
                st.backend
                    .lm_head_topk_from_last_step_into(k, 64, &mut cands_buf);
                if sim_in_think
                    && think_budget > 0
                    && let Some(close_id) = think_close_id
                {
                    let at_boundary = is_think_boundary_token(st.tok.token_text(block[k]));
                    apply_think_exit_bias(
                        &mut cands_buf,
                        close_id,
                        sim_think_tokens,
                        think_budget,
                        at_boundary,
                    );
                }
                build_target_dist_into(&cands_buf, &params, &seen_tokens, None, &mut dist_buf);
                let p_draft = dist_buf
                    .iter()
                    .find(|&&(id, _)| id == drafts[k])
                    .map_or(0.0, |&(_, p)| p);
                if rand_f32(&mut rng_state) < p_draft {
                    let tok_k = drafts[k];
                    step_emitted.push(tok_k);
                    if track_seen {
                        seen_tokens.insert(tok_k);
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
                        &cands_buf,
                        &params,
                        &seen_tokens,
                        Some(drafts[k]),
                        &mut rng_state,
                        out[k].0,
                        &mut dist_buf,
                    );
                    step_emitted.push(repl);
                    if track_seen {
                        seen_tokens.insert(repl);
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
                        seen_tokens.insert(close_id);
                    }
                } else {
                    st.backend
                        .lm_head_topk_from_last_step_into(k, 64, &mut cands_buf);
                    if sim_in_think
                        && think_budget > 0
                        && let Some(close_id) = think_close_id
                    {
                        let at_boundary = is_think_boundary_token(st.tok.token_text(block[k]));
                        apply_think_exit_bias(
                            &mut cands_buf,
                            close_id,
                            sim_think_tokens,
                            think_budget,
                            at_boundary,
                        );
                    }
                    let bonus = sample_from_topk_with_buf(
                        &cands_buf,
                        &params,
                        &seen_tokens,
                        None,
                        &mut rng_state,
                        out[k].0,
                        &mut dist_buf,
                    );
                    step_emitted.push(bonus);
                    if track_seen {
                        seen_tokens.insert(bonus);
                    }
                }
            }
        } else {
            let mut broke = false;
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
                let t_out = out[k].0;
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
                } else {
                    step_emitted.push(out[k].0);
                }
            }
        }
        let budget = serve_max - generated;
        let n_commit = (k + 1).min(budget);
        step_emitted.truncate(n_commit);
        accepted += k as u64;
        if let Some(ad) = adapt.as_mut() {
            ad.observe(k_draft, k);
        }
        if let Err(e) = st.backend.restore_spec_state_seqs(&[n_commit], block_len) {
            if async_ingest_fired
                && let Some(ingest_done_ev) = ingest_done_ev_opt
            {
                let _ = st.runner.commit_ingested_kv(0, pos, ingest_done_ev);
            }
            return Err(format!("restore step {steps}: {e}"));
        }
        // The PLE id window must end at the last committed draft (the seam
        // advanced it by the whole block; overwrite with the committed pair).
        ple_states[0].ids = if k >= 1 {
            [block[k] as i64, block[k - 1] as i64]
        } else {
            [block[0] as i64, pre_ids[0]]
        };
        if n_commit > 0 {
            if async_ingest_fired
                && let Some(ingest_done_ev) = ingest_done_ev_opt
            {
                st.runner
                    .commit_ingested_kv(n_commit, pos + n_commit, ingest_done_ev)
                    .map_err(|e| format!("commit_ingested_kv step {steps}: {e}"))?;
            } else {
                st.runner
                    .ingest_context_taps(st.taps_dev, n_commit, pos + n_commit)
                    .map_err(|e| format!("ingest step {steps}: {e}"))?;
            }
        } else if async_ingest_fired
            && let Some(ingest_done_ev) = ingest_done_ev_opt
        {
            st.runner
                .commit_ingested_kv(0, pos, ingest_done_ev)
                .map_err(|e| format!("commit_ingested_kv sync step {steps}: {e}"))?;
        }
        to_send.clear();
        for &tok in &step_emitted {
            generated += 1;
            last_tok = tok;
            committed.push(tok);
            st.runner.note_context_token(tok);
            if let Some(sd) = st.suffix_drafter.as_mut() {
                sd.append(&[tok]);
            }
            to_send.push(tok);
            if is_stop_token_id(st.tok.eos(), st.tok.eot(), st.tok.token_text(tok), tok) {
                eos = true;
                break;
            }
            advance_think_state(
                tok,
                think_open_id,
                think_close_id,
                &mut in_think,
                &mut think_tokens,
            );
        }
        pos += n_commit;
        if let (Some(pol), Some(t0)) = (policy.as_mut(), step_t0) {
            let step_ms = t0.elapsed().as_secs_f64() * 1e3;
            let used_lookup = used_suffix || used_series;
            pol.observe(used_lookup, block_len, k, lookup_match, step_ms);
            pol.observe_round(!used_plain, !used_plain && !used_lookup, block_len, n_commit, step_ms);
        }
        block.clear();
        if !eos && generated < serve_max {
            next_draft = Some(prepare_next_draft(
                st,
                &mut policy,
                &adapt,
                generated,
                pos,
                last_tok,
                steps + 1,
                &mut mask_uploaded,
                &mut suffix_buf,
                &mut series_buf,
                &mut block,
                &mut inflight_draft,
            )?);
        }
        if reply.send_batch(&to_send).is_err() {
            cancelled = true;
            if inflight_draft.take().is_some() {
                let _ = st.runner.finish_draft_7_tokens();
            }
            next_draft = None;
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let decode_toks = generated.saturating_sub(1);
    let accept_rate = if drafted > 0 {
        100.0 * accepted as f64 / drafted as f64
    } else {
        0.0
    };
    if let (Some(backup), Some(prev_kv)) = (shield_backup, shield_prev_kv) {
        st.backend
            .restore_qsa_kv_prefix_pages(&backup)
            .map_err(|e| format!("restore_qsa_kv_prefix_pages: {e}"))?;
        st.prefix.set_active_kv(prev_kv);
    } else {
        let mut kv = prompt_ids.to_vec();
        kv.extend_from_slice(&committed);
        st.prefix.set_active_kv(kv);
    }
    let ram_swap_note = if ram_save_ms > 0.0 || ram_load_ms > 0.0 {
        format!(" ram_swap={ram_save_ms:.0}/{ram_load_ms:.0}ms")
    } else {
        String::new()
    };
    eprintln!(
        "ferrited serve: prompt={} gen={} ttft={:.0}ms decode={:.1}tok/s accept={:.0}% \
         steps={} stop={} suffix={} series={} prefix_hit={}/{} temp={:.2} shield={}{}",
        prompt_ids.len(),
        generated,
        ttft.as_secs_f64() * 1000.0,
        decode_toks as f64 / decode_secs.max(1e-9),
        accept_rate,
        steps,
        if cancelled {
            "cancel"
        } else if eos {
            "eos"
        } else {
            "budget"
        },
        suffix_hits,
        series_hits,
        hit_len,
        prompt_ids.len(),
        params.temperature,
        u8::from(shield_active),
        ram_swap_note,
    );
    Ok(())
}

/// Wave 77A: the production live serve path — exact gfx1201 trunk + DFlash2
/// speculative decode behind the IPC server. The `!Send` GPU engine runs on
/// THIS (main) thread, fed through an mpsc channel by the generator closure
/// (the same split pattern as `engine_generator_split`); a watchdog performs
/// the `STOPPING` shutdown and dropping the server releases the worker.
fn run_live_serve(args: &Args) -> Result<(), String> {
    let mut st = setup_live_serve(args)?;
    let (req_tx, req_rx) = mpsc::channel::<(Vec<u32>, SamplingParams, mpsc::Sender<TokenChunk>)>();
    let generator: BatchGeneratorWithParams = std::sync::Arc::new(
        move |prompt: &[u32], params: SamplingParams, sink: &mut dyn FnMut(&[u32]) -> bool| {
            let (reply_tx, reply_rx) = mpsc::channel::<TokenChunk>();
            if req_tx.send((prompt.to_vec(), params, reply_tx)).is_err() {
                return; // worker gone
            }
            for chunk in reply_rx {
                let ok = match chunk {
                    TokenChunk::One(t) => sink(std::slice::from_ref(&t)),
                    TokenChunk::Batch(ref batch) => sink(batch),
                };
                if !ok {
                    return; // cancelled or peer gone: drop the relay sender
                }
            }
        },
    );
    let server = FerriteIpcServer::with_batch_generator_with_params(&args.socket, generator)
        .map_err(|e| format!("bind {}: {e}", args.socket.display()))?;
    install_signal_handlers();
    eprintln!(
        "ferrited: serving live on {} (exact trunk + dflash2 spec C=1, max_tokens={}, prefill_chunk={}, mid_ckpt_step={}, suffix_draft={}, adaptive_draft={}, adaptive_hold={}, qsa_indexer={}, splitkv4={}, qsa_gqa8={}, model={})",
        args.socket.display(),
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
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        eprintln!("ferrited: shutting down");
        server.shutdown().map_err(|e| format!("shutdown: {e}"))
    });
    // Worker loop: returns when the watchdog drops the server (last
    // generator sender) and the request channel disconnects.
    while let Ok((prompt_ids, params, reply_tx)) = req_rx.recv() {
        if STOPPING.load(Ordering::Relaxed) {
            drop(reply_tx);
            break;
        }
        let res = {
            let reply = ReplySender(&reply_tx);
            serve_one_request(&mut st, &prompt_ids, params, &reply)
        };
        if let Err(e) = res {
            eprintln!("ferrited serve: request failed: {e}");
            if is_fatal_gpu_error(&e) {
                // Fail-stop: close the active client reply cleanly, then exit
                // immediately without running GPU teardown destructors (which
                // can hang or fault on a poisoned GPU context) so the supervisor
                // restarts the service cleanly instead of serving repeated GPU
                // faults or letting later HIP requests race an abandoned AQL queue.
                drop(reply_tx);
                eprintln!(
                    "ferrited serve: FATAL unrecoverable GPU/AQL fault — exiting with status 70 for clean supervisor restart"
                );
                std::process::exit(70);
            }
        }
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
        let mut seen = std::collections::HashSet::new();
        seen.insert(10);
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 2,
            min_p: 0.0,
            presence_penalty: 2.0,
            thinking_token_budget: 0,
            max_tokens: 0,
            seed: 42,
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
    }

    fn ckpt_at(tokens: Vec<u32>) -> PrefixCheckpoint {
        PrefixCheckpoint {
            prefix_tokens: tokens,
            ckpt: dummy_ckpt(),
            ple_ids: [1, 2],
            first_token: Some(42),
            df_kv: None,
            qsa_kv: None,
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
        assert_eq!(serve_mid_ckpt_step(), DEFAULT_MID_CKPT_STEP, "unset -> default");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "0") };
        assert_eq!(serve_mid_ckpt_step(), 0, "zero -> disabled");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "16384") };
        assert_eq!(serve_mid_ckpt_step(), 16384, "explicit step honored");
        unsafe { std::env::set_var("FERRITE_MID_CKPT_STEP", "not-a-number") };
        assert_eq!(serve_mid_ckpt_step(), DEFAULT_MID_CKPT_STEP, "invalid -> default");
        unsafe { std::env::remove_var("FERRITE_MID_CKPT_STEP") };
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
}
