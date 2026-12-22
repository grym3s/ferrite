//! Ferrite v0.2 — live `gfx1201` end-to-end paged QSA KV + continuous-batching
//! parity & speedup verification binary.
//!
//! Runs two comprehensive suites on the real `gfx1201` card behind fail-closed
//! ADR 0004 gates (`FERRITE_REQUIRE_GPU=1`, exclusive `/tmp/ferrite-gfx1201.lock`
//! flock, and sysfs `/sys/class/drm/card*/device` free-VRAM preflight >= 21.0 GiB):
//!
//! - **Phase 1 — Bit-Exact `C=1` Paged vs Unpaged Parity (Short + Long > 2048):**
//!   Runs greedy prefill + DFlash2 speculative decode on a short prompt (~64 tok)
//!   and a long prompt (`--long-tokens` >= 3200 tok, exercising the QSA block
//!   indexer, top-512 selector, paged USEL prefill, and `ferrite_w97_attn_qsa_pair_splitkv_i8_paged`):
//!   first on legacy unpaged `Gfx1201LiveBackend::new_with_bindings_exact` (`n_seqs = 1`),
//!   releases the unpaged backend/arena completely so VRAM never doubles, then runs
//!   the exact same prompts on shared paged `Gfx1201LiveBackend::new_with_bindings_exact_paged`
//!   (`n_seqs = 4`, `pool_pages = qsa_pages_from_env()`) on **non-zero physical slots**
//!   (slot 2 and slot 3) with **non-identity shuffled physical pages**.
//!
//! - **Phase 2 — Bit-Exact `C=4` Heterogeneous Continuous-Batching + Shared-Prefix CoW:**
//!   Reusing the shared paged `n_seqs = 4` backend, compares a serialized `C=1`
//!   reference run against a concurrent `C=4 -> 3 -> 2 -> 1` continuous-batching run
//!   across 4 heterogeneous sequences:
//!   - Seq A (~2600 tok, slot 0): shared ~2402-tok prefix + Question A
//!   - Seq B (~2650 tok, slot 1): SAME shared prefix adopted zero-copy via
//!     `adopt_prefix_pages` + non-4-aligned CoW partial-page detach via
//!     `copy_qsa_kv_page` + Question B
//!   - Seq C (~96 tok, slot 2): short prompt (`<= 512` pages), interleaved prefill
//!     while slots 0 & 1 are already in `Decode` (preserving sibling `gdn_src_slots`)
//!   - Seq D (~600 tok, slot 3): medium prompt with shorter `gen_cap = gen_tokens / 2`,
//!     interleaved prefill + mid-batch retirement (`[0,1,2,3] -> [0,2] -> [0,1,2] -> ...`)
//!
//! Usage:
//!   FERRITE_REQUIRE_GPU=1 ferrite-paged-parity --model <rad_path> \
//!       [--gen-tokens 48] [--long-tokens 3200] [--skip-unpaged]

use std::collections::HashSet;
use std::env;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrite_hal::R9700_PROFILE;
use ferrite_hal::arena::{StepControlSlot, VramArenaPlanner};
use ferrite_hal::hip_ffi::{HipRuntime, PinnedHost, VramBuffer, select_gfx1201_device};
use ferrite_kv::{KvDtype, PageId, PagedKvPool, QsaKvGeometry, SeqId};
use ferrite_runtime::dflash2_runner::{
    DF_BATCH_SCRATCH_CAP, DF_BLOCK, DF_HIDDEN, DF_K_FC, DF_SCRATCH_CAP, DF_WINDOW,
    Dflash2BatchScratch, Dflash2Bindings, Dflash2KernelTable, Dflash2Runner, Dflash2Scratch,
    INGEST_PREFILL_MAX_T,
};
use ferrite_runtime::layer_bindings::{
    ActivationScratchLayout, EXACT_QSA_PAGE_SLOTS, ExactScratchLayout, compute_device_layout,
    qsa_pages_from_env,
};
use ferrite_runtime::ple_exact::{PleNgramGatherer, PleState, prefault_plane_opts};
use ferrite_runtime::{Gfx1201LiveBackend, LoadedKernelTable, PleSeam, Qwen4ModelConfig};
use ferrite_weights::{RadContainer, RadTokenEmbeddingLookup, RadTokenizer, WeightUploadPlan};

const GIB: f64 = (1u64 << 30) as f64;
const LOCK_PATH: &str = "/tmp/ferrite-gfx1201.lock";
const GFX1201_PCI_DEVICE: &str = "0x7551";
const MIN_FREE_VRAM_GIB: f64 = 21.0;
const LIVE_ARENA_SLACK: usize = 64 * 1024 * 1024;
const WEIGHT_RESERVE_SLACK: usize = 16 * 1024 * 1024;
const MASK_TOKEN: u32 = 248_077;
const MAX_T: usize = 512;
const PREFILL_CHUNK: usize = 256;
const NUM_PAGED_SLOTS: usize = 4;
const DUMMY_OFFSET_PAGES: usize = 37;
const MIN_LONG_TOKENS: usize = 2049;

// ---------------------------------------------------------------------------
// CLI configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliConfig {
    model: PathBuf,
    gen_tokens: usize,
    long_tokens: usize,
    skip_unpaged: bool,
    show_help: bool,
}

fn usage_text() -> &'static str {
    "Usage: FERRITE_REQUIRE_GPU=1 ferrite-paged-parity [--model <rad_path>] [--gen-tokens <N>] [--long-tokens <N>] [--skip-unpaged]\n\
     \n\
     Flags:\n\
       --model <rad_path>   Path to .rad model container (falls back to FERRITE_MODEL_PATH)\n\
       --gen-tokens <N>     Greedy tokens to generate per prompt (default: 48, min: 2)\n\
       --long-tokens <N>    Phase 1 long prompt length in tokens (default: 3200, must be > 2048)\n\
       --skip-unpaged       Skip Phase 1 legacy unpaged baseline\n\
       --help, -h           Show this message and exit without touching any GPU"
}

fn parse_cli<I, S>(args: I, env_model: Option<String>) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut model: Option<PathBuf> = None;
    let mut gen_tokens: usize = 48;
    let mut long_tokens: usize = 3200;
    let mut skip_unpaged = false;
    let mut show_help = false;

    let mut it = args.into_iter().skip(1);
    while let Some(arg_s) = it.next() {
        let arg = arg_s.as_ref();
        match arg {
            "--help" | "-h" => {
                show_help = true;
            }
            "--model" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--model requires a path argument".to_owned())?;
                model = Some(PathBuf::from(val.as_ref()));
            }
            "--gen-tokens" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--gen-tokens requires an integer".to_owned())?;
                gen_tokens = val
                    .as_ref()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --gen-tokens value: {}", val.as_ref()))?;
            }
            "--long-tokens" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--long-tokens requires an integer".to_owned())?;
                long_tokens = val
                    .as_ref()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --long-tokens value: {}", val.as_ref()))?;
            }
            "--skip-unpaged" => {
                skip_unpaged = true;
            }
            "--live-gpu" | "--external-flock" => {
                // Accepted for compatibility with sibling ferrite-bench launchers.
            }
            other => {
                return Err(format!("unknown argument: {other}\n\n{}", usage_text()));
            }
        }
    }

    if show_help {
        return Ok(CliConfig {
            model: PathBuf::new(),
            gen_tokens,
            long_tokens,
            skip_unpaged,
            show_help: true,
        });
    }

    let resolved_model = model
        .or_else(|| {
            env_model
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .ok_or_else(|| {
            "missing model path: pass --model <rad_path> or set FERRITE_MODEL_PATH".to_owned()
        })?;

    if gen_tokens < 2 {
        return Err(format!(
            "--gen-tokens must be >= 2 (got {gen_tokens}); Phase 2 Seq D uses gen_tokens / 2"
        ));
    }
    if long_tokens < MIN_LONG_TOKENS {
        return Err(format!(
            "--long-tokens must be strictly > 2048 so QSA top-512 indexing & scoring run (got {long_tokens})"
        ));
    }

    Ok(CliConfig {
        model: resolved_model,
        gen_tokens,
        long_tokens,
        skip_unpaged,
        show_help: false,
    })
}

// ---------------------------------------------------------------------------
// Fail-closed GPU lock + sysfs gfx1201 VRAM preflight & telemetry
// ---------------------------------------------------------------------------

enum GpuLock {
    Owned(#[allow(dead_code)] File),
    External,
}

fn acquire_gpu_lock() -> Result<GpuLock, String> {
    if env::args().any(|a| a == "--external-flock")
        || env::var("FERRITE_EXTERNAL_FLOCK")
            .map(|v| v == "1")
            .unwrap_or(false)
    {
        return Ok(GpuLock::External);
    }

    // Detect inherited exclusive flock when invoked via `flock /tmp/ferrite-gfx1201.lock ...`.
    let lock_target = Path::new(LOCK_PATH);
    if let Ok(entries) = std::fs::read_dir("/proc/self/fd") {
        for entry in entries.flatten() {
            let Ok(fd_num) = entry.file_name().to_string_lossy().parse::<i32>() else {
                continue;
            };
            if fd_num < 3 {
                continue;
            }
            if let Ok(link) = std::fs::read_link(entry.path())
                && link == lock_target
            {
                let rc = unsafe { libc::flock(fd_num, libc::LOCK_EX | libc::LOCK_NB) };
                if rc == 0 {
                    return Ok(GpuLock::External);
                }
            }
        }
    }

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(LOCK_PATH)
        .map_err(|e| format!("open {LOCK_PATH}: {e}"))?;

    for attempt in 0..6 {
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(GpuLock::Owned(file));
        }
        if attempt < 5 {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    Err(format!(
        "FAIL-CLOSED: flock {LOCK_PATH} is held by another job (GPU untouched)"
    ))
}

#[derive(Clone, Copy, Debug)]
struct SysfsVramInfo {
    total_bytes: u64,
    used_bytes: u64,
    free_bytes: u64,
}

fn read_gfx1201_vram_sysfs() -> Result<SysfsVramInfo, String> {
    let cards = std::fs::read_dir("/sys/class/drm")
        .map_err(|e| format!("read /sys/class/drm: {e}"))?;
    let mut found: Option<SysfsVramInfo> = None;
    for card in cards.flatten() {
        let dev = card.path().join("device");
        let Ok(device_id) = std::fs::read_to_string(dev.join("device")) else {
            continue;
        };
        if device_id.trim() != GFX1201_PCI_DEVICE {
            continue;
        }
        let read_u64 = |name: &str| -> Result<u64, String> {
            let p = dev.join(name);
            let txt = std::fs::read_to_string(&p)
                .map_err(|e| format!("read {}: {e}", p.display()))?;
            txt.trim()
                .parse::<u64>()
                .map_err(|e| format!("parse {}: {e}", p.display()))
        };
        let total_bytes = read_u64("mem_info_vram_total")?;
        let used_bytes = read_u64("mem_info_vram_used")?;
        found = Some(SysfsVramInfo {
            total_bytes,
            used_bytes,
            free_bytes: total_bytes.saturating_sub(used_bytes),
        });
        break;
    }
    found.ok_or_else(|| {
        format!("no gfx1201 DRM card (PCI {GFX1201_PCI_DEVICE}) found under /sys/class/drm")
    })
}

fn vram_preflight(free_bytes: u64) -> Result<u64, String> {
    let free_gib = free_bytes as f64 / GIB;
    if free_bytes < (MIN_FREE_VRAM_GIB * GIB) as u64 {
        return Err(format!(
            "FAIL-CLOSED: gfx1201 free VRAM {free_gib:.2} GiB < {MIN_FREE_VRAM_GIB:.2} GiB required \
             (GPU busy — refusing before any HIP/VRAM allocation)."
        ));
    }
    Ok(free_bytes)
}

#[derive(Default)]
struct VramTracker {
    peak_used_bytes: u64,
}

impl VramTracker {
    fn sample(&mut self) {
        if let Ok(info) = read_gfx1201_vram_sysfs() {
            self.peak_used_bytes = self.peak_used_bytes.max(info.used_bytes);
        }
    }

    fn peak_gib(&self) -> f64 {
        self.peak_used_bytes as f64 / GIB
    }
}

// ---------------------------------------------------------------------------
// Token embedding & prompt helpers
// ---------------------------------------------------------------------------

struct TokenEmbedder<'a> {
    rad: &'a RadContainer,
    lookup: RadTokenEmbeddingLookup,
    hidden: usize,
    embd_plane: Option<&'a [u8]>,
    embd_vocab: usize,
    plane_ok: bool,
}

impl<'a> TokenEmbedder<'a> {
    fn new(rad: &'a RadContainer, cfg: &Qwen4ModelConfig) -> Self {
        let lookup = RadTokenEmbeddingLookup::new(rad);
        let embd_plane = lookup.codes_plane_bytes(rad);
        let embd_vocab = embd_plane.map_or(0, |p| p.len() / (cfg.hidden_size * 2));
        let plane_ok = cfg!(target_endian = "little")
            && embd_plane.is_some_and(|p| {
                (p.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>())
            });
        Self {
            rad,
            lookup,
            hidden: cfg.hidden_size,
            embd_plane,
            embd_vocab,
            plane_ok,
        }
    }

    fn codes_plane_bytes(&self) -> Option<&'a [u8]> {
        self.embd_plane
    }

    fn copy_token_bf16(&self, token_id: u32, dst: &mut [u16]) -> Result<(), String> {
        if dst.len() < self.hidden {
            return Err(format!(
                "embedding dst too small: {} < {}",
                dst.len(),
                self.hidden
            ));
        }
        if cfg!(target_endian = "little")
            && let Some(plane) = self.embd_plane
            && (token_id as usize) < self.embd_vocab
        {
            let byte_off = (token_id as usize) * self.hidden * 2;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    plane.as_ptr().add(byte_off),
                    dst.as_mut_ptr().cast::<u8>(),
                    self.hidden * 2,
                );
            }
            return Ok(());
        }
        self.lookup
            .embed_token_bf16(self.rad, token_id, &mut dst[..self.hidden])
            .map_err(|e| format!("embed token {token_id}: {e}"))
    }

    fn zero_copy_slice(&self, token_id: u32) -> Option<&'a [u16]> {
        if !self.plane_ok {
            return None;
        }
        let plane = self.embd_plane?;
        if (token_id as usize) >= self.embd_vocab {
            return None;
        }
        let byte_off = (token_id as usize) * self.hidden * 2;
        Some(unsafe {
            std::slice::from_raw_parts(
                plane.as_ptr().add(byte_off).cast::<u16>(),
                self.hidden,
            )
        })
    }

    fn prepare_batch_rows<'b>(
        &'a self,
        tokens: &[u32],
        fallback: &'b mut Vec<Vec<u16>>,
    ) -> Result<Vec<&'b [u16]>, String>
    where
        'a: 'b,
    {
        if self.plane_ok {
            let mut refs = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                let s = self
                    .zero_copy_slice(tok)
                    .ok_or_else(|| format!("token {tok} out of embedding vocab {}", self.embd_vocab))?;
                refs.push(s);
            }
            return Ok(refs);
        }
        if fallback.len() < tokens.len() {
            fallback.resize_with(tokens.len(), || vec![0u16; self.hidden]);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.copy_token_bf16(tok, &mut fallback[i])?;
        }
        Ok(fallback[..tokens.len()]
            .iter()
            .map(|r| r.as_slice())
            .collect())
    }
}

fn encode_no_special_wrap(tok: &RadTokenizer, text: &str) -> Vec<u32> {
    let mut ids = tok.encode(text);
    if let Some(b) = tok.bos()
        && ids.first() == Some(&b)
    {
        ids.remove(0);
    }
    if let Some(e) = tok.eos()
        && ids.last() == Some(&e)
    {
        ids.pop();
    }
    ids
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn count_token_diffs(reference: &[u32], candidate: &[u32]) -> (usize, Option<(usize, u32, u32)>) {
    let min_len = reference.len().min(candidate.len());
    let mut diffs = reference.len().abs_diff(candidate.len());
    let mut first_diff = None;
    for i in 0..min_len {
        if reference[i] != candidate[i] {
            if first_diff.is_none() {
                first_diff = Some((i, reference[i], candidate[i]));
            }
            diffs += 1;
        }
    }
    (diffs, first_diff)
}

struct Phase1Prompts {
    short: Vec<u32>,
    long: Vec<u32>,
}

struct Phase2Prompts {
    shared_prefix_len: usize,
    seq_a: Vec<u32>,
    seq_b: Vec<u32>,
    seq_c: Vec<u32>,
    seq_d: Vec<u32>,
}

fn build_phase1_prompts(tok: &RadTokenizer, long_tokens: usize) -> Result<Phase1Prompts, String> {
    // Prompt 1: deterministic short prompt (~64 tokens).
    let short_text = concat!(
        "You are a concise computer architecture assistant. ",
        "Answer directly with clear technical precision.\n\n",
        "Question: List the seven layers of the OSI networking model in order from Layer 1 ",
        "to Layer 7, giving one short phrase for each layer's primary responsibility.\n\n",
        "Answer:\n1."
    );
    let short = tok.encode(short_text);

    // Prompt 2: deterministic long prompt (exact `--long-tokens` > 2048) with unique
    // numbered hardware telemetry chapters so QSA top-512 block scoring is genuinely exercised.
    let suffix_text = concat!(
        "\n\nEnd of telemetry handbook.\n",
        "Question: Based on Section 1 and Section 2 above, state the clock frequency of ",
        "Cluster Node 01, the memory page granularity in tokens, and summarize the three ",
        "primary invariants enforced by the Ferrite paged KV scheduler.\n\nAnswer:\n"
    );
    let suffix_ids = encode_no_special_wrap(tok, suffix_text);
    if long_tokens <= suffix_ids.len() + 64 {
        return Err(format!(
            "--long-tokens ({long_tokens}) too small for suffix ({} tokens)",
            suffix_ids.len()
        ));
    }
    let target_body_len = long_tokens - suffix_ids.len();

    let mut body = String::with_capacity(target_body_len * 6);
    body.push_str(
        "Ferrite Systems Telemetry Handbook — Deterministic Architecture Reference.\n\
         Section 1: Cluster Node 01 operates at 2450 MHz with 32 GiB discrete GDDR6 memory, \
         4-token physical QSA KV pages, and a deterministic 512-page sparse top-k selector.\n\
         Section 2: The Ferrite paged KV scheduler enforces three primary invariants: \
         (1) zero physical page aliasing across active slots, \
         (2) copy-on-write detachment before mutating any shared partial tail page, and \
         (3) strict conservation of in-use plus cached plus free pages.\n\n",
    );
    let mut sec = 3usize;
    let body_ids = loop {
        for _ in 0..8 {
            body.push_str(&format!(
                "Section {sec}: Subsystem ring {ring} recorded throughput {bw} GB/s across \
                 {banks} memory banks, queue depth {qd}, checksum 0x{chk:04X}, thermal margin \
                 {temp} C, and page table stride {stride} slots with zero unaligned faults.\n",
                ring = sec % 16,
                bw = 420 + (sec * 13) % 210,
                banks = 16 + (sec % 4) * 8,
                qd = 4 + (sec * 7) % 28,
                chk = (sec * 0x1337 + 0x5A5A) & 0xFFFF,
                temp = 24 + (sec * 3) % 35,
                stride = 64 + (sec % 8) * 64,
            ));
            sec += 1;
        }
        let ids = tok.encode(&body);
        if ids.len() >= target_body_len {
            break ids;
        }
    };

    let mut long = Vec::with_capacity(long_tokens);
    long.extend_from_slice(&body_ids[..target_body_len]);
    long.extend_from_slice(&suffix_ids);
    if long.len() != long_tokens || long.len() <= 2048 {
        return Err(format!(
            "Phase 1 long prompt length {} != requested {long_tokens}",
            long.len()
        ));
    }

    Ok(Phase1Prompts { short, long })
}

fn build_phase2_prompts(tok: &RadTokenizer) -> Result<Phase2Prompts, String> {
    // Build a shared ~2402-token technical system prefix with a STRICTLY NON-4-ALIGNED
    // divergence point (`div % 4 == 2`), so logical page `div / 4` is partially filled
    // when Seq B adopts it zero-copy and CoW-detaches it!
    let mut prefix_text = String::with_capacity(14_000);
    prefix_text.push_str(
        "Ferrite Runtime Engineering Manual — Shared System Prompt Specification.\n\
         Overview: This shared technical specification governs deterministic GPU inference \
         execution, paged KV block management, continuous batching slot compaction, and \
         speculative block verification across up to four concurrent active sequences.\n\
         Baseline constants: QSA block size is 4 tokens, top-k sparse attention retains 512 \
         pages, DFlash2 drafts 7 tokens per 8-token verification block, and GDN recurrent \
         snapshots preserve exact per-slot rollback state.\n\n",
    );
    let mut chapter = 1usize;
    let mut shared_ids = loop {
        for _ in 0..8 {
            prefix_text.push_str(&format!(
                "Chapter {chapter:03}: Memory partition M{part} maps logical window [{lo}..{hi}) \
                 with refill threshold {thr} pages, CRC tag 0x{crc:04X}, DMA alignment {align} B, \
                 and deterministic round-robin arbitration for worker queue W{wq}.\n",
                part = chapter % 12,
                lo = chapter * 32,
                hi = chapter * 32 + 32,
                thr = 16 + (chapter * 5) % 96,
                crc = (chapter * 0x2469 + 0xA11C) & 0xFFFF,
                align = 256 << (chapter % 3),
                wq = chapter % 4,
            ));
            chapter += 1;
        }
        let ids = tok.encode(&prefix_text);
        if ids.len() >= 2402 {
            break ids;
        }
    };
    // Trim cleanly to a non-4-aligned boundary >= 2400 with `len % 4 == 2`.
    let mut target_div = 2402usize;
    if target_div > shared_ids.len() {
        target_div = (shared_ids.len() & !3usize).saturating_sub(2);
    }
    while target_div < 2402 || target_div % 4 != 2 {
        target_div += 1;
    }
    if shared_ids.len() < target_div {
        return Err(format!(
            "shared prefix too short: {} < {target_div}",
            shared_ids.len()
        ));
    }
    shared_ids.truncate(target_div);

    // Suffix A (~198 tokens -> total ~2600 tokens).
    let suffix_a_text = concat!(
        "\n--- Request A: Paged KV Compaction Audit ---\n",
        "Context A1: Workload Alpha executes four concurrent long-context coding sessions \
         sharing a common repository system header. Each session allocates 4-token KV pages \
         from the unified physical pool and tracks page refcounts atomically.\n",
        "Context A2: When Session Alpha forks from the cached header at a non-aligned token \
         offset, the partially filled boundary page must be copied device-to-device before \
         appending suffix tokens so sibling sessions continue reading intact prefix keys.\n",
        "Context A3: During speculative verification, rejected tail tokens past the accepted \
         commit length return full trailing pages to the free list while retaining committed \
         partial pages.\n",
        "Question A: Explain in numbered steps how copy-on-write partial-page detachment \
         prevents sibling KV corruption in Workload Alpha.\n\nAnswer A:\n1."
    );
    let mut suffix_a = encode_no_special_wrap(tok, suffix_a_text);
    let pad_a = encode_no_special_wrap(
        tok,
        " Additional audit note: verify refcount transitions from two to one cleanly.",
    );
    while shared_ids.len() + suffix_a.len() < 2630 && !pad_a.is_empty() {
        suffix_a.splice(0..0, pad_a.iter().copied());
    }

    // Suffix B (~248 tokens -> total ~2650 tokens), completely distinct first token from Suffix A!
    let suffix_b_text = concat!(
        "\n=== Inquiry B: Continuous Batching Retirement Protocol ===\n",
        "Scenario B1: Service Beta schedules heterogeneous requests whose prompt lengths span \
         from 96 tokens to 3200 tokens and whose output token caps differ by 2x across slots.\n",
        "Scenario B2: Whenever a shorter sequence reaches its generation budget mid-batch, \
         the scheduler retires its physical slot, frees its exclusive KV pages, decrements \
         refcounts on shared prefix pages, and compacts the active slot list without moving \
         any surviving sequence's GDN state or KV pages.\n",
        "Scenario B3: Newly arriving prompts can interleave single-slot prefill chunks \
         between batched decode steps while preserving sibling zero-copy FP16 GDN snapshot \
         indices in the control block.\n",
        "Scenario B4: Non-contiguous active slot maps such as [0, 2] execute through the exact \
         same slot-invariant AQL tape or HIP graph keyed only by active batch cardinality.\n",
        "Question B: Summarize in bullet points how Service Beta retires a finished slot and \
         continues decoding surviving non-contiguous slots without stalling.\n\nAnswer B:\n-"
    );
    let mut suffix_b = encode_no_special_wrap(tok, suffix_b_text);
    let pad_b = encode_no_special_wrap(
        tok,
        " Beta protocol addendum: slot compaction preserves bit-exact greedy logits.",
    );
    while shared_ids.len() + suffix_b.len() < 2656 && !pad_b.is_empty() {
        suffix_b.splice(0..0, pad_b.iter().copied());
    }

    // Ensure strict divergence at exact index `shared_ids.len()`.
    if suffix_a.is_empty() || suffix_b.is_empty() {
        return Err("empty suffix A or B".to_owned());
    }
    if suffix_a[0] == suffix_b[0] {
        let sep_b = encode_no_special_wrap(tok, " Beta:");
        if let Some(&t) = sep_b.first()
            && t != suffix_a[0]
        {
            suffix_b.insert(0, t);
        }
    }

    let mut seq_a = Vec::with_capacity(shared_ids.len() + suffix_a.len());
    seq_a.extend_from_slice(&shared_ids);
    seq_a.extend_from_slice(&suffix_a);

    let mut seq_b = Vec::with_capacity(shared_ids.len() + suffix_b.len());
    seq_b.extend_from_slice(&shared_ids);
    seq_b.extend_from_slice(&suffix_b);

    let div = common_prefix_len(&seq_a, &seq_b);
    if div != shared_ids.len() || div <= 2048 || div % 4 == 0 {
        return Err(format!(
            "unexpected Phase 2 prefix divergence: div={div}, expected={} (must be > 2048 and non-4-aligned)",
            shared_ids.len()
        ));
    }

    // Seq C: short prompt (~96 tokens, strictly <= 512 pages = 2048 tokens).
    let seq_c_text = concat!(
        "You are an embedded systems engineer answering a concise technical question.\n\n",
        "Context: A 64-byte cache line stores sixteen 32-bit unsigned integers aligned to \
         a 64-byte boundary. Two worker threads concurrently update adjacent counters located \
         inside the same cache line on an SMP processor.\n\n",
        "Question: What hardware performance hazard occurs here, why does it degrade \
         throughput, and what is the standard one-line fix in systems code?\n\nAnswer:\n"
    );
    let seq_c = tok.encode(seq_c_text);
    if seq_c.len() >= 2048 {
        return Err(format!(
            "Phase 2 Seq C must be short (<= 512 pages), got {} tokens",
            seq_c.len()
        ));
    }

    // Seq D: medium prompt (~600 tokens, <= 512 pages, retired halfway through).
    let mut seq_d_text = String::with_capacity(3200);
    seq_d_text.push_str(
        "Ferrite Storage Engine Design Note — Write-Ahead Log Compaction.\n\
         Background: A deterministic storage engine appends fixed-size 4 KiB records into \
         segmented log files and periodically folds closed segments into an immutable sorted \
         table. Checksums cover both header metadata and payload bytes.\n\n",
    );
    for idx in 1..=14 {
        seq_d_text.push_str(&format!(
            "Segment {idx:02}: Contains {recs} records totaling {kb} KiB, oldest sequence \
             number {lsn}, bloom filter bits {bits}, and verification latency {us} us.\n",
            recs = 128 + idx * 19,
            kb = 512 + idx * 32,
            lsn = 10_000 + idx * 450,
            bits = 4096 + (idx % 4) * 1024,
            us = 180 + idx * 17,
        ));
    }
    seq_d_text.push_str(
        "\nQuestion: Describe the two-phase crash-recovery procedure used when replaying \
         closed and active write-ahead log segments after an abrupt power loss.\n\nAnswer:\n1.",
    );
    let seq_d = tok.encode(&seq_d_text);
    if seq_d.len() >= 2048 {
        return Err(format!(
            "Phase 2 Seq D expected medium (< 2048 tokens), got {} tokens",
            seq_d.len()
        ));
    }

    Ok(Phase2Prompts {
        shared_prefix_len: div,
        seq_a,
        seq_b,
        seq_c,
        seq_d,
    })
}

// ---------------------------------------------------------------------------
// Arena & DFlash2 runner construction helpers
// ---------------------------------------------------------------------------

fn compute_arena_capacity(
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    max_t: usize,
    n_seqs: usize,
    qsa_pages: usize,
    paged: bool,
) -> Result<usize, String> {
    let (_dev_entries, dev_total) =
        compute_device_layout(rad, plan).map_err(|e| format!("device layout: {e}"))?;
    let weight_span = plan.vram_total_bytes.max(dev_total);
    let mut planner = VramArenaPlanner::new(usize::MAX);
    let act = ActivationScratchLayout::carve(&mut planner, cfg, max_t)
        .map_err(|e| format!("activation scratch probe: {e}"))?;
    let exact = if paged {
        ExactScratchLayout::carve_exact_shared_paged(&mut planner, cfg, max_t, n_seqs, qsa_pages)
    } else {
        ExactScratchLayout::carve_exact_batched(&mut planner, cfg, max_t, n_seqs, qsa_pages)
    }
    .map_err(|e| format!("exact scratch probe: {e}"))?;
    let scratch_floor = act.total_bytes() + exact.total_bytes();
    let weight_reserve = scratch_floor.max(WEIGHT_RESERVE_SLACK);
    Ok(weight_span as usize + weight_reserve + LIVE_ARENA_SLACK)
}

fn build_dflash_bindings(
    rad: &RadContainer,
    plan: &WeightUploadPlan,
    backend: &Gfx1201LiveBackend,
) -> Result<Dflash2Bindings, String> {
    let (dev_entries, _dev_total) =
        compute_device_layout(rad, plan).map_err(|e| format!("device layout: {e}"))?;
    let mut df_placements = Vec::new();
    for p in plan
        .placements
        .iter()
        .filter(|p| p.name.starts_with("dflash.") || p.name == "output.weight")
    {
        let dev = dev_entries
            .iter()
            .find(|d| d.entry_idx == p.entry_idx)
            .ok_or_else(|| format!("{} has no device placement", p.name))?;
        let mut q = p.clone();
        q.vram_offset = Some(dev.device_offset);
        df_placements.push(q);
    }
    let df_plan = WeightUploadPlan {
        placements: df_placements,
        vram_total_bytes: 0,
        ple_table: None,
    };
    let wbase = backend.arena().base_ptr() + backend.weight_region_offset();
    Dflash2Bindings::resolve(rad, &df_plan, wbase).map_err(|e| format!("dflash bindings: {e}"))
}

fn build_dflash_kernel_table<'k>(
    df_kernels: &'k LoadedKernelTable,
) -> Result<Dflash2KernelTable<'k>, String> {
    let kfn = |name: &str| {
        df_kernels
            .kernel(name)
            .map_err(|e| format!("dflash kernel {name}: {e}"))
    };
    Ok(Dflash2KernelTable {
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
    })
}

struct DflashSet<'k> {
    runners: Vec<Dflash2Runner<'k>>,
    ebuf_ptrs: Vec<u64>,
    arow_pinned: PinnedHost,
    _sbufs: Vec<VramBuffer>,
    _bbuf: VramBuffer,
    _ebuf: VramBuffer,
}

fn build_dflash_set<'k>(
    rt: &Arc<HipRuntime>,
    backend: &Gfx1201LiveBackend,
    df_kernels: &'k LoadedKernelTable,
    df_bindings: &Dflash2Bindings,
    embedder: &TokenEmbedder<'_>,
    n_slots: usize,
) -> Result<DflashSet<'k>, String> {
    let ktab = build_dflash_kernel_table(df_kernels)?;
    backend.open_setup_window();
    let mut sbufs = Vec::with_capacity(n_slots);
    let mut runners = Vec::with_capacity(n_slots);
    for _ in 0..n_slots {
        let sbuf =
            VramBuffer::alloc(rt, DF_SCRATCH_CAP).map_err(|e| format!("dflash scratch: {e}"))?;
        let mut splanner = VramArenaPlanner::new(DF_SCRATCH_CAP);
        let scratch = Dflash2Scratch::carve(sbuf.ptr() as u64, &mut splanner)
            .map_err(|e| format!("dflash scratch carve: {e}"))?;
        runners.push(
            Dflash2Runner::new(
                rt.clone(),
                backend.stream_handle(),
                ktab,
                df_bindings.clone(),
                scratch,
            )
            .map_err(|e| format!("dflash runner: {e}"))?,
        );
        sbufs.push(sbuf);
    }
    let bbuf = VramBuffer::alloc(rt, DF_BATCH_SCRATCH_CAP)
        .map_err(|e| format!("dflash batch scratch: {e}"))?;
    let mut bplanner = VramArenaPlanner::new(DF_BATCH_SCRATCH_CAP);
    let batch_scratch = Dflash2BatchScratch::carve(bbuf.ptr() as u64, &mut bplanner)
        .map_err(|e| format!("dflash batch carve: {e}"))?;
    runners[0].set_batch_scratch(batch_scratch);

    let slot_bytes = (DF_BLOCK * DF_HIDDEN * 2) as u64;
    let ebuf = VramBuffer::alloc(rt, n_slots * slot_bytes as usize)
        .map_err(|e| format!("dflash block emb buf: {e}"))?;
    let ebuf_ptrs: Vec<u64> = (0..n_slots)
        .map(|s| ebuf.ptr() as u64 + s as u64 * slot_bytes)
        .collect();
    backend.freeze_allocs();

    // Upload the 7 MASK embedding rows (rows 1..DF_BLOCK) once into every slot's ebuf.
    let mut mask_row = vec![0u16; DF_HIDDEN];
    embedder.copy_token_bf16(MASK_TOKEN, &mut mask_row)?;
    let mask_block: Vec<u16> = mask_row.repeat(DF_BLOCK - 1);
    for &ptr in &ebuf_ptrs {
        rt.memcpy_htod_async(
            (ptr + (DF_HIDDEN * 2) as u64) as *mut c_void,
            mask_block.as_ptr().cast::<c_void>(),
            mask_block.len() * 2,
            backend.stream_handle(),
        )
        .map_err(|e| format!("mask block h2d: {e}"))?;
    }
    backend
        .sync_stream()
        .map_err(|e| format!("mask upload sync: {e}"))?;

    // One pinned staging row per active lane (up to n_slots) so multi-slot async H2Ds never race.
    let arow_pinned = PinnedHost::alloc(rt, n_slots.max(1) * DF_HIDDEN * 2)
        .map_err(|e| format!("anchor pinned staging: {e}"))?;

    Ok(DflashSet {
        runners,
        ebuf_ptrs,
        arow_pinned,
        _sbufs: sbufs,
        _bbuf: bbuf,
        _ebuf: ebuf,
    })
}

// ---------------------------------------------------------------------------
// Paged KV helpers (allocation, CoW sync, and non-identity page shuffling)
// ---------------------------------------------------------------------------

fn ensure_writable_and_sync(
    kv_pool: &mut PagedKvPool,
    backend: &mut Gfx1201LiveBackend,
    slot: usize,
    start_pos: usize,
    count: usize,
) -> Result<usize, String> {
    let outcome = kv_pool
        .ensure_writable_range(slot as SeqId, start_pos, count)
        .map_err(|e| format!("ensure_writable_range(slot={slot}, pos={start_pos}, n={count}): {e}"))?;
    let n_cow = outcome.cow_copies.len();
    for cow in &outcome.cow_copies {
        backend
            .copy_qsa_kv_page(cow.old_page, cow.new_page)
            .map_err(|e| {
                format!(
                    "copy_qsa_kv_page(slot={slot}, lpg={}, {} -> {}): {e}",
                    cow.logical_page, cow.old_page, cow.new_page
                )
            })?;
    }
    if !outcome.table_updates.is_empty() {
        backend
            .update_page_table_entries(slot, &outcome.table_updates)
            .map_err(|e| format!("update_page_table_entries(slot={slot}): {e}"))?;
    }
    Ok(n_cow)
}

/// Allocate `DUMMY_OFFSET_PAGES` (37) pinned offset pages plus a shuffled free-list
/// permutation of `shuffle_span` pages so every subsequent logical page allocated to
/// a test sequence lands on a non-identity, non-contiguous physical page.
///
/// Caller MUST release the returned pinned dummy pages with `release_dummy_pages`
/// once the test sequence finishes.
fn prime_shuffled_non_identity_pages(
    kv_pool: &mut PagedKvPool,
    shuffle_span: usize,
) -> Result<Vec<PageId>, String> {
    let mut held_dummy = Vec::with_capacity(DUMMY_OFFSET_PAGES);
    for _ in 0..DUMMY_OFFSET_PAGES {
        held_dummy.push(
            kv_pool
                .alloc_page()
                .map_err(|e| format!("dummy offset alloc: {e}"))?,
        );
    }

    // Pull `span` pages and push them back in a deterministic strided order (`gcd(stride, span) == 1`)
    // so LIFO pops hand out non-contiguous, non-identity physical pages across the full prompt span.
    let avail = kv_pool.n_pages_available();
    let span = shuffle_span.min(avail);
    if span > 1 {
        let mut scratch = Vec::with_capacity(span);
        for _ in 0..span {
            scratch.push(
                kv_pool
                    .alloc_page()
                    .map_err(|e| format!("shuffle scratch alloc: {e}"))?,
            );
        }
        // Choose a stride coprime to `span` (start at 37, bump until gcd == 1).
        let mut stride = DUMMY_OFFSET_PAGES.min(span - 1).max(1);
        while gcd(stride, span) != 1 {
            stride = (stride % (span - 1)) + 1;
        }
        for step in 0..span {
            let idx = (step * stride) % span;
            kv_pool
                .free_page(scratch[idx])
                .map_err(|e| format!("shuffle scratch free: {e}"))?;
        }
    }

    Ok(held_dummy)
}

fn release_dummy_pages(kv_pool: &mut PagedKvPool, pages: Vec<PageId>) -> Result<(), String> {
    for p in pages {
        kv_pool
            .free_page(p)
            .map_err(|e| format!("release dummy page {p}: {e}"))?;
    }
    Ok(())
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn verify_non_identity_shuffled(page_table: &[PageId], label: &str) -> Result<(), String> {
    if page_table.is_empty() {
        return Err(format!("{label}: empty page table"));
    }
    let mut non_id = 0usize;
    let mut non_contig = 0usize;
    let mut seen = HashSet::with_capacity(page_table.len());
    for (logical, &phys) in page_table.iter().enumerate() {
        if phys == u32::MAX {
            return Err(format!("{label}: unmapped logical page {logical}"));
        }
        if !seen.insert(phys) {
            return Err(format!(
                "{label}: duplicate physical page {phys} at logical {logical}"
            ));
        }
        if phys as usize != logical {
            non_id += 1;
        }
        if logical > 0 && phys != page_table[logical - 1].wrapping_add(1) {
            non_contig += 1;
        }
    }
    if non_id == 0 {
        return Err(format!(
            "{label}: physical pages are strictly identity-mapped (expected shuffled non-identity)"
        ));
    }
    if page_table.len() > 2 && non_contig == 0 {
        return Err(format!(
            "{label}: physical pages are strictly contiguous (expected non-contiguous shuffle)"
        ));
    }
    println!(
        "  [paged-check] {label}: {} pages mapped ({non_id}/{} non-identity, {non_contig} non-contiguous hops, sample={:?})",
        page_table.len(),
        page_table.len(),
        &page_table[..page_table.len().min(8)],
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Core prefill & DFlash2 speculative decode primitives
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn prefill_range(
    backend: &mut Gfx1201LiveBackend,
    runners: &mut [Dflash2Runner<'_>],
    mut kv_pool: Option<&mut PagedKvPool>,
    slot: usize,
    embedder: &TokenEmbedder<'_>,
    ple_gatherer: &PleNgramGatherer<'_>,
    ple_state: &mut PleState,
    taps_dev: u64,
    tokens: &[u32],
    start_pos: usize,
    window_end_pos: usize,
    run_lm_head_at_end: bool,
) -> Result<(Option<u32>, usize), String> {
    if kv_pool.is_some() {
        backend
            .set_active_slots(&[slot as u32])
            .map_err(|e| format!("set_active_slots([{slot}]): {e}"))?;
    } else {
        backend
            .set_batch_seqs(1)
            .map_err(|e| format!("set_batch_seqs(1): {e}"))?;
        backend
            .set_seq_slot(slot as u32)
            .map_err(|e| format!("set_seq_slot({slot}): {e}"))?;
    }
    backend.set_spec_anchor_mode(false);

    let ctrl = StepControlSlot::default();
    let df_window_start = window_end_pos.saturating_sub(DF_WINDOW);
    let mut fallback_rows: Vec<Vec<u16>> = Vec::new();
    let mut prefill_ids: Vec<i64> = Vec::with_capacity(PREFILL_CHUNK);
    let mut pos = start_pos;
    let mut first_token = None;
    let mut total_cow = 0usize;

    for (ci, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
        let hi = pos + chunk.len();
        let is_final = hi == start_pos + tokens.len() && run_lm_head_at_end;

        if let Some(pool) = kv_pool.as_deref_mut() {
            total_cow += ensure_writable_and_sync(pool, backend, slot, pos, chunk.len())?;
        }

        prefill_ids.clear();
        prefill_ids.extend(chunk.iter().map(|&t| t as i64));
        let refs = embedder.prepare_batch_rows(chunk, &mut fallback_rows)?;
        let ple_arg = Some(PleSeam::Gpu(ple_gatherer, ple_state));

        if is_final {
            let (tok, _) = backend
                .execute_exact_trunk_prefill_final_chunk(ctrl, &refs, &prefill_ids, pos, ple_arg)
                .map_err(|e| format!("prefill final chunk {ci} (slot={slot}, pos={pos}): {e}"))?;
            first_token = Some(tok);
        } else {
            backend
                .execute_exact_trunk_prefill_chunk_no_tail(ctrl, &refs, &prefill_ids, pos, ple_arg)
                .map_err(|e| format!("prefill chunk {ci} (slot={slot}, pos={pos}): {e}"))?;
        }

        if hi > df_window_start {
            let skip = df_window_start.saturating_sub(pos);
            let n_ingest = chunk.len() - skip;
            let row_stride = DF_K_FC * 2;
            let mut off = 0usize;
            while off < n_ingest {
                let n = INGEST_PREFILL_MAX_T.min(n_ingest - off);
                let tap_ptr = taps_dev + ((skip + off) * row_stride) as u64;
                runners[slot]
                    .ingest_context_taps_prefill(tap_ptr, n, pos + skip + off, row_stride)
                    .map_err(|e| {
                        format!(
                            "prefill tap ingest (slot={slot}, pos={}, n={n}): {e}",
                            pos + skip + off
                        )
                    })?;
                off += n;
            }
        }
        pos = hi;
    }

    if let Some(pool) = kv_pool.as_deref_mut() {
        pool.set_committed_len(slot as SeqId, pos, false)
            .map_err(|e| format!("set_committed_len(slot={slot}, pos={pos}): {e}"))?;
    }

    runners[slot].note_prompt_tokens(tokens);
    if slot != 0 && !runners.is_empty() {
        runners[0].note_prompt_tokens(tokens);
    }
    if let Some(ft) = first_token {
        runners[slot].note_context_token(ft);
        if slot != 0 && !runners.is_empty() {
            runners[0].note_context_token(ft);
        }
    }

    Ok((first_token, total_cow))
}

struct DecodeStepStats {
    drafted: usize,
    accepted: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_dflash2_decode_step(
    rt: &Arc<HipRuntime>,
    backend: &mut Gfx1201LiveBackend,
    df: &mut DflashSet<'_>,
    mut kv_pool: Option<&mut PagedKvPool>,
    active_slots: &[usize],
    embedder: &TokenEmbedder<'_>,
    ple_gatherer: &PleNgramGatherer<'_>,
    ple_states: &mut [PleState],
    taps_dev: u64,
    positions_by_slot: &mut [usize],
    gen_seqs: &mut [Vec<u32>],
    gen_top4: &mut [Vec<Vec<(u32, f32)>>],
    gen_caps: &[usize],
) -> Result<DecodeStepStats, String> {
    let c = active_slots.len();
    if c == 0 || c > NUM_PAGED_SLOTS {
        return Err(format!("invalid active_slots len: {c}"));
    }
    let block_len = DF_BLOCK;
    let active_u32: Vec<u32> = active_slots.iter().map(|&s| s as u32).collect();

    backend.set_spec_anchor_mode(true);
    if kv_pool.is_some() {
        backend
            .set_active_slots(&active_u32)
            .map_err(|e| format!("set_active_slots({active_u32:?}): {e}"))?;
    } else {
        backend
            .set_batch_seqs(1)
            .map_err(|e| format!("set_batch_seqs(1): {e}"))?;
        backend
            .set_seq_slot(active_u32[0])
            .map_err(|e| format!("set_seq_slot({}): {e}", active_u32[0]))?;
    }

    // 1. Stage anchor embeddings into per-lane pinned memory + async H2D into per-slot ebuf.
    let mut active_ebufs = Vec::with_capacity(c);
    let mut active_pos = Vec::with_capacity(c);
    let mut active_anchors = Vec::with_capacity(c);
    for (bi, &slot) in active_slots.iter().enumerate() {
        let anchor = *gen_seqs[slot]
            .last()
            .ok_or_else(|| format!("slot {slot} has no anchor token"))?;
        active_anchors.push(anchor);
        active_pos.push(positions_by_slot[slot]);
        active_ebufs.push(df.ebuf_ptrs[slot]);

        let lane_u16 = unsafe {
            std::slice::from_raw_parts_mut(
                (df.arow_pinned.as_mut_ptr() as *mut u16).add(bi * DF_HIDDEN),
                DF_HIDDEN,
            )
        };
        embedder.copy_token_bf16(anchor, lane_u16)?;
        rt.memcpy_htod_async(
            df.ebuf_ptrs[slot] as *mut c_void,
            lane_u16.as_ptr().cast::<c_void>(),
            DF_HIDDEN * 2,
            backend.stream_handle(),
        )
        .map_err(|e| format!("anchor emb h2d (slot={slot}): {e}"))?;
    }

    // 2. Draft 7 speculative tokens per active slot.
    let drafts = Dflash2Runner::draft_7_tokens_batch_with_anchors_slots(
        &mut df.runners,
        active_slots,
        &active_ebufs,
        &active_pos,
        &active_anchors,
    )
    .map_err(|e| format!("draft_7_tokens_batch_with_anchors_slots({active_slots:?}): {e}"))?;

    let mut blocks: Vec<[u32; DF_BLOCK]> = Vec::with_capacity(c);
    for bi in 0..c {
        let mut blk = [0u32; DF_BLOCK];
        blk[0] = active_anchors[bi];
        blk[1..].copy_from_slice(&drafts[bi]);
        blocks.push(blk);
    }

    // 3. Ensure writable QSA KV pages for every active slot's speculative block.
    if let Some(pool) = kv_pool.as_deref_mut() {
        for &slot in active_slots {
            ensure_writable_and_sync(pool, backend, slot, positions_by_slot[slot], block_len)?;
        }
    }

    // 4. Pack verify tokens, positions, and compact PLE states in batch order [bi * block_len + t].
    let mut flat_tokens = Vec::with_capacity(c * block_len);
    let mut ids = Vec::with_capacity(c * block_len);
    let mut positions = Vec::with_capacity(c * block_len);
    let mut pre_ids = Vec::with_capacity(c);
    let mut batch_ple = Vec::with_capacity(c);
    for (bi, &slot) in active_slots.iter().enumerate() {
        pre_ids.push(ple_states[slot].ids);
        batch_ple.push(ple_states[slot].clone());
        let base_pos = positions_by_slot[slot];
        for t in 0..block_len {
            let tok = blocks[bi][t];
            flat_tokens.push(tok);
            ids.push(tok as i64);
            positions.push((base_pos + t) as u32);
        }
    }
    let mut fallback_rows: Vec<Vec<u16>> = Vec::new();
    let refs = embedder.prepare_batch_rows(&flat_tokens, &mut fallback_rows)?;
    let ple_arg = Some(PleSeam::GpuSpecBatched(
        ple_gatherer,
        &mut batch_ple,
        block_len,
    ));

    // 5. Run exact trunk verification step.
    backend
        .wait_spec_restore()
        .map_err(|e| format!("wait_spec_restore: {e}"))?;
    let ctrl = StepControlSlot::default();
    let out = backend
        .execute_exact_trunk_step_positions(ctrl, &refs, &ids, &positions, ple_arg)
        .map_err(|e| format!("execute_exact_trunk_step_positions({active_slots:?}): {e}"))?;

    // 6. Greedy acceptance per active slot.
    let mut n_commits = vec![0usize; c];
    let mut accepted_sum = 0usize;
    let mut drafted_sum = 0usize;
    for (bi, &slot) in active_slots.iter().enumerate() {
        let budget = gen_caps[slot].saturating_sub(gen_seqs[slot].len());
        let trunk = &out[bi * block_len..(bi + 1) * block_len];
        let mut k = 0usize;
        while k < block_len - 1 && blocks[bi][k + 1] == trunk[k].0 {
            k += 1;
        }
        let n_commit = (k + 1).min(budget);
        n_commits[bi] = n_commit;
        if budget > 0 {
            drafted_sum += block_len - 1;
            accepted_sum += k.min(budget.saturating_sub(1));
        }
    }

    // 7. Restore speculative trunk state (GDN/conv/PLE).
    if kv_pool.is_some() {
        backend
            .restore_spec_state_slots(&active_u32, &n_commits, block_len)
            .map_err(|e| format!("restore_spec_state_slots({active_u32:?}): {e}"))?;
    } else {
        backend
            .restore_spec_state_seqs(&n_commits, block_len)
            .map_err(|e| format!("restore_spec_state_seqs: {e}"))?;
    }

    // 8. Commit accepted tokens, update per-slot PLE windows, trim KV pages, and ingest taps.
    let mut ing_counts = vec![0usize; c];
    let mut ing_end_pos = vec![0usize; c];
    for (bi, &slot) in active_slots.iter().enumerate() {
        let n_commit = n_commits[bi];
        if n_commit == 0 {
            continue;
        }
        let eff_k = n_commit - 1;
        ple_states[slot].ids = if eff_k >= 1 {
            [blocks[bi][eff_k] as i64, blocks[bi][eff_k - 1] as i64]
        } else {
            [blocks[bi][0] as i64, pre_ids[bi][0]]
        };
        for (ti, &(tok, _)) in out[bi * block_len..bi * block_len + n_commit].iter().enumerate() {
            gen_seqs[slot].push(tok);
            let row = bi * block_len + ti;
            gen_top4[slot].push(backend.lm_head_topk_from_last_step(row, 4));
            df.runners[slot].note_context_token(tok);
            if slot != 0 {
                df.runners[0].note_context_token(tok);
            }
        }
        positions_by_slot[slot] += n_commit;
        if let Some(pool) = kv_pool.as_deref_mut() {
            pool.set_committed_len(slot as SeqId, positions_by_slot[slot], false)
                .map_err(|e| format!("set_committed_len(slot={slot}): {e}"))?;
        }
        ing_counts[bi] = n_commit;
        ing_end_pos[bi] = positions_by_slot[slot];
    }

    Dflash2Runner::ingest_context_taps_batch_slots(
        &mut df.runners,
        active_slots,
        taps_dev,
        block_len,
        &ing_end_pos,
        &ing_counts,
    )
    .map_err(|e| format!("ingest_context_taps_batch_slots({active_slots:?}): {e}"))?;

    Ok(DecodeStepStats {
        drafted: drafted_sum,
        accepted: accepted_sum,
    })
}

#[derive(Clone, Debug)]
struct SingleRunResult {
    tokens: Vec<u32>,
    top4: Vec<Vec<(u32, f32)>>,
    ttft_ms: f64,
    decode_ms: f64,
    decode_toks_per_s: f64,
    steps: usize,
    accept_pct: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_single_sequence(
    rt: &Arc<HipRuntime>,
    backend: &mut Gfx1201LiveBackend,
    df: &mut DflashSet<'_>,
    mut kv_pool: Option<&mut PagedKvPool>,
    slot: usize,
    embedder: &TokenEmbedder<'_>,
    ple_gatherer: &PleNgramGatherer<'_>,
    taps_dev: u64,
    prompt: &[u32],
    split_at: Option<usize>,
    gen_cap: usize,
) -> Result<SingleRunResult, String> {
    let n_slots = df.runners.len();
    let mut ple_states = vec![PleState::cold(); n_slots];
    let mut positions_by_slot = vec![0usize; n_slots];
    let mut gen_seqs: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    let mut gen_top4: Vec<Vec<Vec<(u32, f32)>>> = vec![Vec::new(); n_slots];
    let mut gen_caps = vec![0usize; n_slots];
    gen_caps[slot] = gen_cap;

    let t_pf = Instant::now();
    let first_opt = if let Some(div) = split_at.filter(|&d| d > 0 && d < prompt.len()) {
        let (_, _) = prefill_range(
            backend,
            &mut df.runners,
            kv_pool.as_deref_mut(),
            slot,
            embedder,
            ple_gatherer,
            &mut ple_states[slot],
            taps_dev,
            &prompt[..div],
            0,
            div,
            false,
        )?;
        let (f, _) = prefill_range(
            backend,
            &mut df.runners,
            kv_pool.as_deref_mut(),
            slot,
            embedder,
            ple_gatherer,
            &mut ple_states[slot],
            taps_dev,
            &prompt[div..],
            div,
            prompt.len(),
            true,
        )?;
        f
    } else {
        let (f, _) = prefill_range(
            backend,
            &mut df.runners,
            kv_pool.as_deref_mut(),
            slot,
            embedder,
            ple_gatherer,
            &mut ple_states[slot],
            taps_dev,
            prompt,
            0,
            prompt.len(),
            true,
        )?;
        f
    };
    let first = first_opt.ok_or_else(|| "prefill returned no first token".to_owned())?;
    let ttft_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    gen_seqs[slot].push(first);
    gen_top4[slot].push(backend.lm_head_topk_from_last_step(0, 4));
    positions_by_slot[slot] = prompt.len();

    let t_dec = Instant::now();
    let mut steps = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    while gen_seqs[slot].len() < gen_cap {
        let st = run_dflash2_decode_step(
            rt,
            backend,
            df,
            kv_pool.as_deref_mut(),
            &[slot],
            embedder,
            ple_gatherer,
            &mut ple_states,
            taps_dev,
            &mut positions_by_slot,
            &mut gen_seqs,
            &mut gen_top4,
            &gen_caps,
        )?;
        steps += 1;
        drafted += st.drafted;
        accepted += st.accepted;
    }
    backend
        .wait_spec_restore()
        .map_err(|e| format!("post-decode wait_spec_restore: {e}"))?;
    backend
        .sync_stream()
        .map_err(|e| format!("post-decode sync: {e}"))?;

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    let decode_toks = gen_seqs[slot].len().saturating_sub(1);
    let decode_toks_per_s = if decode_ms > 0.0 {
        decode_toks as f64 / (decode_ms / 1e3)
    } else {
        0.0
    };
    let accept_pct = if drafted > 0 {
        100.0 * accepted as f64 / drafted as f64
    } else {
        0.0
    };

    Ok(SingleRunResult {
        tokens: std::mem::take(&mut gen_seqs[slot]),
        top4: std::mem::take(&mut gen_top4[slot]),
        ttft_ms,
        decode_ms,
        decode_toks_per_s,
        steps,
        accept_pct,
    })
}

// ---------------------------------------------------------------------------
// Phase 1 Unpaged runner (dropped cleanly before Phase 1 Paged / Phase 2)
// ---------------------------------------------------------------------------

struct UnpagedPhase1Outcome {
    short: SingleRunResult,
    long: SingleRunResult,
}

#[allow(clippy::too_many_arguments)]
fn run_phase1_unpaged(
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    embedder: &TokenEmbedder<'_>,
    ple_gatherer: &PleNgramGatherer<'_>,
    ple_prefaulted: bool,
    prompts: &Phase1Prompts,
    gen_tokens: usize,
    vram: &mut VramTracker,
) -> Result<UnpagedPhase1Outcome, String> {
    println!("\n=== Phase 1A: Legacy Unpaged C=1 Baseline (new_with_bindings_exact, n_seqs=1) ===");
    let qsa_pages = qsa_pages_from_env();
    let capacity = compute_arena_capacity(rad, cfg, plan, MAX_T, 1, qsa_pages, false)?;
    let kernels = LoadedKernelTable::load(rt).map_err(|e| format!("kernel table: {e}"))?;
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
        rt.clone(),
        kernels,
        capacity,
        cfg,
        MAX_T,
        1,
        plan,
        Some(rad),
    )
    .map_err(|e| format!("unpaged backend: {e}"))?;

    let t_up = Instant::now();
    let uploaded = backend
        .upload_weights(rad, plan)
        .map_err(|e| format!("unpaged weight upload: {e}"))?;
    println!(
        "  uploaded {:.2} GiB into {:.2} GiB arena in {:.0} ms (qsa_pages={qsa_pages}, qsa_indexer={}, usel={})",
        uploaded as f64 / GIB,
        capacity as f64 / GIB,
        t_up.elapsed().as_secs_f64() * 1e3,
        backend.qsa_indexer_enabled(),
        backend.w92_qsa_usel_enabled(),
    );

    if !backend.qsa_indexer_enabled() {
        return Err("unpaged backend has qsa_indexer disabled; long > 2048 parity requires QSA indexer enabled".to_owned());
    }

    backend
        .enable_dflash2_spec()
        .map_err(|e| format!("enable_dflash2_spec (unpaged): {e}"))?;
    backend.set_zero_copy_gdn_restore(true);
    backend.set_ple_prefaulted(ple_prefaulted);
    backend.set_w88_qsa_lds(true);

    let taps_dev = backend
        .exact_dfsrc_taps_dev()
        .ok_or_else(|| "unpaged exact scratch missing dfsrc_taps".to_owned())?;
    let df_bindings = build_dflash_bindings(rad, plan, &backend)?;
    let df_kernels =
        LoadedKernelTable::load(rt).map_err(|e| format!("dflash kernel table (unpaged): {e}"))?;
    let mut df = build_dflash_set(rt, &backend, &df_kernels, &df_bindings, embedder, 1)?;
    vram.sample();

    // Prompt 1: Short
    backend
        .reset_all_decode_state(1)
        .map_err(|e| format!("reset unpaged short: {e}"))?;
    df.runners[0].reset_window_state();
    let short = run_single_sequence(
        rt,
        &mut backend,
        &mut df,
        None,
        0,
        embedder,
        ple_gatherer,
        taps_dev,
        &prompts.short,
        None,
        gen_tokens,
    )?;
    vram.sample();
    println!(
        "  [unpaged] Prompt 1 (short, {} tok): TTFT={:.1} ms, decode={:.1} tok/s ({} steps, accept={:.1}%)",
        prompts.short.len(),
        short.ttft_ms,
        short.decode_toks_per_s,
        short.steps,
        short.accept_pct,
    );

    // Prompt 2: Long (> 2048)
    backend
        .reset_all_decode_state(1)
        .map_err(|e| format!("reset unpaged long: {e}"))?;
    df.runners[0].reset_window_state();
    let long = run_single_sequence(
        rt,
        &mut backend,
        &mut df,
        None,
        0,
        embedder,
        ple_gatherer,
        taps_dev,
        &prompts.long,
        None,
        gen_tokens,
    )?;
    vram.sample();
    println!(
        "  [unpaged] Prompt 2 (long,  {} tok): TTFT={:.1} ms, decode={:.1} tok/s ({} steps, accept={:.1}%)",
        prompts.long.len(),
        long.ttft_ms,
        long.decode_toks_per_s,
        long.steps,
        long.accept_pct,
    );

    // Clean teardown BEFORE returning so VRAM is completely released before Phase 1B / Phase 2.
    let _ = backend.sync_stream();
    drop(df);
    drop(df_kernels);
    drop(backend);

    Ok(UnpagedPhase1Outcome { short, long })
}

// ---------------------------------------------------------------------------
// Phase 1B (Paged C=1) + Phase 2 (C=4 Continuous Batching + CoW) on ONE backend
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Phase2SeqParity {
    diffs: usize,
    cap: usize,
    first_tok_exact: bool,
    matched_prefix: usize,
    tie_break_ok: bool,
    first_diff_detail: Option<String>,
}

fn evaluate_phase2_seq_parity(
    reference: &[u32],
    candidate: &[u32],
    ref_top4: &[Vec<(u32, f32)>],
    cand_top4: &[Vec<(u32, f32)>],
    cap: usize,
) -> Phase2SeqParity {
    let (diffs, first) = count_token_diffs(reference, candidate);
    let first_tok_exact = reference.first().is_some() && reference.first() == candidate.first();
    let Some((idx, expected, got)) = first else {
        return Phase2SeqParity {
            diffs: 0,
            cap,
            first_tok_exact,
            matched_prefix: reference.len().min(candidate.len()),
            tie_break_ok: first_tok_exact,
            first_diff_detail: None,
        };
    };

    let r_top = ref_top4.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
    let c_top = cand_top4.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
    let got_in_ref = r_top.iter().find(|&&(id, _)| id == got).map(|&(_, l)| l);
    let exp_in_cand = c_top.iter().find(|&&(id, _)| id == expected).map(|&(_, l)| l);
    let (ref_margin, top1_delta, tie_ok) =
        match (r_top.first(), c_top.first(), got_in_ref, exp_in_cand) {
            (Some(&(_, r0)), Some(&(_, c0)), Some(r_got), Some(_)) => {
                let margin = (r0 - r_got).abs();
                let delta = (r0 - c0).abs();
                let ok = idx >= 1 && margin <= 0.65 && delta <= 1.0;
                (Some(margin), Some(delta), ok)
            }
            _ => (None, None, false),
        };
    let detail = format!(
        "idx={idx} ref={expected} conc={got} ref_margin={} top1_delta={} (ref_top4={r_top:?}, conc_top4={c_top:?})",
        ref_margin.map_or_else(|| "n/a".to_owned(), |m| format!("{m:.3}")),
        top1_delta.map_or_else(|| "n/a".to_owned(), |d| format!("{d:.3}")),
    );
    Phase2SeqParity {
        diffs,
        cap,
        first_tok_exact,
        matched_prefix: idx,
        tie_break_ok: first_tok_exact && tie_ok,
        first_diff_detail: Some(detail),
    }
}

struct PagedSuitesOutcome {
    p1_short: SingleRunResult,
    p1_long: SingleRunResult,
    p1_short_diffs: Option<usize>,
    p1_long_diffs: Option<usize>,
    p1_non_identity_ok: bool,

    p2_ref_wall_ms: f64,
    p2_ref_decode_ms: f64,
    p2_ref_decode_toks: usize,
    p2_ref_total_toks: usize,

    p2_conc_wall_ms: f64,
    p2_conc_decode_ms: f64,
    p2_conc_decode_toks: usize,
    p2_conc_total_toks: usize,

    p2_seq_parity: Vec<Phase2SeqParity>,
    p2_cow_copies: usize,
    p2_shared_pages: usize,
    p2_interleave_preserved_gdn: bool,
    p2_slot_patterns: Vec<Vec<usize>>,
    p2_leaked_pages: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_paged_suites(
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    embedder: &TokenEmbedder<'_>,
    ple_gatherer: &PleNgramGatherer<'_>,
    ple_prefaulted: bool,
    p1_prompts: &Phase1Prompts,
    p2_prompts: &Phase2Prompts,
    unpaged_ref: Option<&UnpagedPhase1Outcome>,
    gen_tokens: usize,
    vram: &mut VramTracker,
) -> Result<PagedSuitesOutcome, String> {
    let pool_pages = qsa_pages_from_env();
    println!(
        "\n=== Phase 1B: Shared Paged Backend (new_with_bindings_exact_paged, n_seqs={NUM_PAGED_SLOTS}, pool_pages={pool_pages}) ==="
    );

    let capacity =
        compute_arena_capacity(rad, cfg, plan, MAX_T, NUM_PAGED_SLOTS, pool_pages, true)?;
    let kernels = LoadedKernelTable::load(rt).map_err(|e| format!("paged kernel table: {e}"))?;
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact_paged(
        rt.clone(),
        kernels,
        capacity,
        cfg,
        MAX_T,
        NUM_PAGED_SLOTS,
        pool_pages,
        plan,
        Some(rad),
    )
    .map_err(|e| format!("paged backend: {e}"))?;

    if !backend.is_paged_qsa() {
        return Err("backend.is_paged_qsa() returned false on paged backend".to_owned());
    }
    if backend.qsa_pool_pages() != pool_pages {
        return Err(format!(
            "backend.qsa_pool_pages()={} != expected {pool_pages}",
            backend.qsa_pool_pages()
        ));
    }

    let t_up = Instant::now();
    let uploaded = backend
        .upload_weights(rad, plan)
        .map_err(|e| format!("paged weight upload: {e}"))?;
    println!(
        "  uploaded {:.2} GiB into {:.2} GiB arena in {:.0} ms (pool_pages={pool_pages}, qsa_indexer={}, usel={})",
        uploaded as f64 / GIB,
        capacity as f64 / GIB,
        t_up.elapsed().as_secs_f64() * 1e3,
        backend.qsa_indexer_enabled(),
        backend.w92_qsa_usel_enabled(),
    );

    if !backend.qsa_indexer_enabled() {
        return Err(
            "paged backend has qsa_indexer disabled; long > 2048 parity requires QSA indexer enabled"
                .to_owned(),
        );
    }

    backend
        .enable_dflash2_spec()
        .map_err(|e| format!("enable_dflash2_spec (paged): {e}"))?;
    backend.set_zero_copy_gdn_restore(true);
    backend.set_ple_prefaulted(ple_prefaulted);

    let taps_dev = backend
        .exact_dfsrc_taps_dev()
        .ok_or_else(|| "paged exact scratch missing dfsrc_taps".to_owned())?;
    let df_bindings = build_dflash_bindings(rad, plan, &backend)?;
    let df_kernels =
        LoadedKernelTable::load(rt).map_err(|e| format!("dflash kernel table (paged): {e}"))?;
    let mut df = build_dflash_set(
        rt,
        &backend,
        &df_kernels,
        &df_bindings,
        embedder,
        NUM_PAGED_SLOTS,
    )?;

    let mut kv_pool = PagedKvPool::new(
        QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8),
        KvDtype::I8,
        pool_pages,
        64,
    );
    for slot in 0..NUM_PAGED_SLOTS {
        kv_pool.ensure_seq_slot(slot as SeqId);
    }
    vram.sample();

    // ---- Phase 1B Prompt 1: physical slot 2 with non-identity shuffled physical pages ----
    backend
        .reset_all_decode_state(NUM_PAGED_SLOTS)
        .map_err(|e| format!("reset_all_decode_state: {e}"))?;
    for r in &mut df.runners {
        r.reset_window_state();
    }

    let short_span = (p1_prompts.short.len() + gen_tokens + DF_BLOCK)
        .div_ceil(EXACT_QSA_PAGE_SLOTS)
        + 64;
    let dummy_p1 = prime_shuffled_non_identity_pages(&mut kv_pool, short_span)?;
    kv_pool
        .reset_seq(2, false)
        .map_err(|e| format!("reset_seq(2): {e}"))?;
    backend
        .reset_decode_slot(2)
        .map_err(|e| format!("reset_decode_slot(2): {e}"))?;
    df.runners[2].reset_context_state();

    let p1_short = run_single_sequence(
        rt,
        &mut backend,
        &mut df,
        Some(&mut kv_pool),
        2,
        embedder,
        ple_gatherer,
        taps_dev,
        &p1_prompts.short,
        None,
        gen_tokens,
    )?;
    let pt_short = kv_pool
        .page_table(2)
        .map_err(|e| format!("page_table(2): {e}"))?
        .to_vec();
    let short_non_id_ok = match verify_non_identity_shuffled(&pt_short, "Phase1 short (slot 2)") {
        Ok(()) => true,
        Err(msg) => {
            println!("  [FAIL] {msg}");
            false
        }
    };
    kv_pool
        .free_seq(2, false)
        .map_err(|e| format!("free_seq(2): {e}"))?;
    release_dummy_pages(&mut kv_pool, dummy_p1)?;
    if kv_pool.n_pages_in_use() != 0 {
        return Err(format!(
            "Phase 1B short leaked {} pages",
            kv_pool.n_pages_in_use()
        ));
    }
    vram.sample();
    println!(
        "  [paged slot 2] Prompt 1 (short, {} tok): TTFT={:.1} ms, decode={:.1} tok/s ({} steps, accept={:.1}%)",
        p1_prompts.short.len(),
        p1_short.ttft_ms,
        p1_short.decode_toks_per_s,
        p1_short.steps,
        p1_short.accept_pct,
    );

    // ---- Phase 1B Prompt 2: physical slot 3 (long > 3200 tok, non-identity shuffled pages) ----
    let long_span = (p1_prompts.long.len() + gen_tokens + DF_BLOCK)
        .div_ceil(EXACT_QSA_PAGE_SLOTS)
        + 128;
    let dummy_p2 = prime_shuffled_non_identity_pages(&mut kv_pool, long_span)?;
    kv_pool
        .reset_seq(3, false)
        .map_err(|e| format!("reset_seq(3): {e}"))?;
    backend
        .reset_decode_slot(3)
        .map_err(|e| format!("reset_decode_slot(3): {e}"))?;
    df.runners[3].reset_context_state();

    let p1_long = run_single_sequence(
        rt,
        &mut backend,
        &mut df,
        Some(&mut kv_pool),
        3,
        embedder,
        ple_gatherer,
        taps_dev,
        &p1_prompts.long,
        None,
        gen_tokens,
    )?;
    let pt_long = kv_pool
        .page_table(3)
        .map_err(|e| format!("page_table(3): {e}"))?
        .to_vec();
    let long_non_id_ok = match verify_non_identity_shuffled(&pt_long, "Phase1 long (slot 3)") {
        Ok(()) => true,
        Err(msg) => {
            println!("  [FAIL] {msg}");
            false
        }
    };
    kv_pool
        .free_seq(3, false)
        .map_err(|e| format!("free_seq(3): {e}"))?;
    release_dummy_pages(&mut kv_pool, dummy_p2)?;
    if kv_pool.n_pages_in_use() != 0 {
        return Err(format!(
            "Phase 1B long leaked {} pages",
            kv_pool.n_pages_in_use()
        ));
    }
    vram.sample();
    println!(
        "  [paged slot 3] Prompt 2 (long,  {} tok): TTFT={:.1} ms, decode={:.1} tok/s ({} steps, accept={:.1}%)",
        p1_prompts.long.len(),
        p1_long.ttft_ms,
        p1_long.decode_toks_per_s,
        p1_long.steps,
        p1_long.accept_pct,
    );

    let (p1_short_diffs, p1_long_diffs) = if let Some(u) = unpaged_ref {
        let (ds, fs) = count_token_diffs(&u.short.tokens, &p1_short.tokens);
        let (dl, fl) = count_token_diffs(&u.long.tokens, &p1_long.tokens);
        if let Some((idx, expected, got)) = fs {
            println!("  [MISMATCH] Phase 1 short first diff at idx {idx}: unpaged={expected}, paged={got}");
        }
        if let Some((idx, expected, got)) = fl {
            println!("  [MISMATCH] Phase 1 long first diff at idx {idx}: unpaged={expected}, paged={got}");
        }
        (Some(ds), Some(dl))
    } else {
        (None, None)
    };

    // =========================================================================
    // Phase 2: Bit-Exact C=4 Heterogeneous Continuous-Batching + Shared-Prefix CoW
    // =========================================================================
    println!(
        "\n=== Phase 2: C=4 Heterogeneous Continuous-Batching + Shared-Prefix CoW Parity ==="
    );
    let p2_caps: [usize; 4] = [gen_tokens, gen_tokens, gen_tokens, (gen_tokens / 2).max(1)];
    let p2_seqs: [&[u32]; 4] = [
        &p2_prompts.seq_a,
        &p2_prompts.seq_b,
        &p2_prompts.seq_c,
        &p2_prompts.seq_d,
    ];
    let p2_names = ["Seq A", "Seq B", "Seq C", "Seq D"];
    println!(
        "  Prompts: Seq A={} tok (cap={}), Seq B={} tok (cap={}, shared prefix={} tok, mod4={}), Seq C={} tok (cap={}), Seq D={} tok (cap={})",
        p2_seqs[0].len(),
        p2_caps[0],
        p2_seqs[1].len(),
        p2_caps[1],
        p2_prompts.shared_prefix_len,
        p2_prompts.shared_prefix_len % 4,
        p2_seqs[2].len(),
        p2_caps[2],
        p2_seqs[3].len(),
        p2_caps[3],
    );

    // ---- Phase 2A: Reference run (serialized C=1 on slot 0) ----
    println!("  --- Phase 2A: Serialized C=1 Reference (slot 0) ---");
    backend
        .reset_all_decode_state(NUM_PAGED_SLOTS)
        .map_err(|e| format!("reset before Phase 2A: {e}"))?;
    for r in &mut df.runners {
        r.reset_window_state();
    }

    let mut ref_tokens: Vec<Vec<u32>> = Vec::with_capacity(4);
    let mut ref_top4: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(4);
    let mut p2_ref_decode_ms = 0.0f64;
    let mut p2_ref_decode_toks = 0usize;
    let mut p2_ref_total_toks = 0usize;
    let t_ref_wall = Instant::now();
    let split_ref = env::var("FERRITE_SPLIT_REF").as_deref() != Ok("0");
    for i in 0..4 {
        kv_pool
            .reset_seq(0, false)
            .map_err(|e| format!("ref reset_seq(0) for {}: {e}", p2_names[i]))?;
        backend
            .reset_decode_slot(0)
            .map_err(|e| format!("ref reset_decode_slot(0) for {}: {e}", p2_names[i]))?;
        df.runners[0].reset_context_state();

        let split_at = if split_ref && i < 2 {
            Some(p2_prompts.shared_prefix_len)
        } else {
            None
        };
        let res = run_single_sequence(
            rt,
            &mut backend,
            &mut df,
            Some(&mut kv_pool),
            0,
            embedder,
            ple_gatherer,
            taps_dev,
            p2_seqs[i],
            split_at,
            p2_caps[i],
        )?;
        kv_pool
            .free_seq(0, false)
            .map_err(|e| format!("ref free_seq(0) for {}: {e}", p2_names[i]))?;
        println!(
            "    [ref C=1] {}: {} prompt -> {} gen | TTFT={:.1} ms, decode={:.1} tok/s ({} steps, accept={:.1}%)",
            p2_names[i],
            p2_seqs[i].len(),
            res.tokens.len(),
            res.ttft_ms,
            res.decode_toks_per_s,
            res.steps,
            res.accept_pct,
        );
        p2_ref_decode_ms += res.decode_ms;
        p2_ref_decode_toks += res.tokens.len().saturating_sub(1);
        p2_ref_total_toks += res.tokens.len();
        ref_tokens.push(res.tokens);
        ref_top4.push(res.top4);
    }
    let p2_ref_wall_ms = t_ref_wall.elapsed().as_secs_f64() * 1e3;
    if kv_pool.n_pages_in_use() != 0 {
        return Err(format!(
            "Phase 2A serialized reference leaked {} pages",
            kv_pool.n_pages_in_use()
        ));
    }

    // ---- Phase 2B: Concurrent C=4 continuous-batching + shared-prefix CoW run ----
    println!("  --- Phase 2B: Concurrent C=4 Continuous Batching + Zero-Copy Prefix CoW ---");
    backend
        .reset_all_decode_state(NUM_PAGED_SLOTS)
        .map_err(|e| format!("reset before Phase 2B: {e}"))?;
    for r in &mut df.runners {
        r.reset_window_state();
    }
    for slot in 0..NUM_PAGED_SLOTS {
        kv_pool.ensure_seq_slot(slot as SeqId);
    }

    let mut ple_states = vec![PleState::cold(); NUM_PAGED_SLOTS];
    let mut positions_by_slot = vec![0usize; NUM_PAGED_SLOTS];
    let mut gen_seqs: Vec<Vec<u32>> = vec![Vec::new(); NUM_PAGED_SLOTS];
    let mut gen_top4: Vec<Vec<Vec<(u32, f32)>>> = vec![Vec::new(); NUM_PAGED_SLOTS];
    let mut slot_patterns: Vec<Vec<usize>> = Vec::new();
    let mut record_pattern = |slots: &[usize]| {
        if slot_patterns.last().map(|v| v.as_slice()) != Some(slots) {
            slot_patterns.push(slots.to_vec());
        }
    };

    let t_conc_wall = Instant::now();
    let mut conc_decode_ms = 0.0f64;

    // Step 1: Prefill Seq A's shared prefix [0..div] on slot 0, save prefix checkpoint!
    let div = p2_prompts.shared_prefix_len;
    kv_pool
        .reset_seq(0, false)
        .map_err(|e| format!("reset_seq(0): {e}"))?;
    backend
        .reset_decode_slot(0)
        .map_err(|e| format!("reset_decode_slot(0): {e}"))?;
    df.runners[0].reset_context_state();

    let (_, cow_prefix) = prefill_range(
        &mut backend,
        &mut df.runners,
        Some(&mut kv_pool),
        0,
        embedder,
        ple_gatherer,
        &mut ple_states[0],
        taps_dev,
        &p2_prompts.seq_a[..div],
        0,
        div,
        false,
    )?;
    if cow_prefix != 0 {
        return Err(format!("unexpected CoW during fresh prefix prefill: {cow_prefix}"));
    }
    let shared_pages_count = div.div_ceil(EXACT_QSA_PAGE_SLOTS);
    let prefix_pages = kv_pool
        .snapshot_page_gens(0, shared_pages_count)
        .map_err(|e| format!("snapshot_page_gens(0): {e}"))?;
    let prefix_ckpt = backend
        .save_recurrent_checkpoint_slot(0)
        .map_err(|e| format!("save_recurrent_checkpoint_slot(0): {e}"))?;
    let prefix_ple_ids = ple_states[0].ids;
    let prefix_df_kv = df.runners[0]
        .save_kv_window()
        .map_err(|e| format!("save_kv_window(0): {e}"))?;

    // Finish Seq A's suffix [div..] on slot 0.
    let (first_a_opt, _) = prefill_range(
        &mut backend,
        &mut df.runners,
        Some(&mut kv_pool),
        0,
        embedder,
        ple_gatherer,
        &mut ple_states[0],
        taps_dev,
        &p2_prompts.seq_a[div..],
        div,
        p2_prompts.seq_a.len(),
        true,
    )?;
    let first_a = first_a_opt.ok_or_else(|| "Seq A suffix returned no first token".to_owned())?;
    gen_seqs[0].push(first_a);
    gen_top4[0].push(backend.lm_head_topk_from_last_step(0, 4));
    positions_by_slot[0] = p2_prompts.seq_a.len();

    // Step 2: Adopt the shared prefix ZERO-COPY into slot 1 for Seq B + CoW partial-page detach!
    kv_pool
        .reset_seq(1, false)
        .map_err(|e| format!("reset_seq(1): {e}"))?;
    backend
        .reset_decode_slot(1)
        .map_err(|e| format!("reset_decode_slot(1): {e}"))?;
    let adopted = kv_pool
        .adopt_prefix_pages(1, &prefix_pages, div)
        .map_err(|e| format!("adopt_prefix_pages(1): {e}"))?;
    if !adopted {
        return Err("adopt_prefix_pages(1) unexpectedly returned false".to_owned());
    }
    let slot1_pt = kv_pool
        .page_table(1)
        .map_err(|e| format!("page_table(1): {e}"))?
        .to_vec();
    backend
        .upload_page_table_slot(1, &slot1_pt)
        .map_err(|e| format!("upload_page_table_slot(1): {e}"))?;
    backend
        .restore_recurrent_checkpoint_slot(1, &prefix_ckpt)
        .map_err(|e| format!("restore_recurrent_checkpoint_slot(1): {e}"))?;
    ple_states[1].ids = prefix_ple_ids;
    df.runners[1]
        .restore_kv_window_preserving_vocab(&prefix_df_kv)
        .map_err(|e| format!("restore_kv_window_preserving_vocab(1): {e}"))?;
    df.runners[1].note_prompt_tokens(&p2_prompts.seq_b[..div]);

    // Prefill ONLY Seq B's suffix [div..]; triggers CoW partial-page detach via copy_qsa_kv_page!
    let (first_b_opt, cow_b) = prefill_range(
        &mut backend,
        &mut df.runners,
        Some(&mut kv_pool),
        1,
        embedder,
        ple_gatherer,
        &mut ple_states[1],
        taps_dev,
        &p2_prompts.seq_b[div..],
        div,
        p2_prompts.seq_b.len(),
        true,
    )?;
    let first_b = first_b_opt.ok_or_else(|| "Seq B suffix returned no first token".to_owned())?;
    gen_seqs[1].push(first_b);
    gen_top4[1].push(backend.lm_head_topk_from_last_step(0, 4));
    positions_by_slot[1] = p2_prompts.seq_b.len();
    println!(
        "    [CoW prefix] Seq B adopted {shared_pages_count} VRAM pages zero-copy (div={div}, mod4={}), CoW partial-page copies={cow_b}",
        div % 4,
    );
    if cow_b == 0 {
        return Err("expected >= 1 CoW partial-page detach on Seq B non-4-aligned divergence".to_owned());
    }

    // Step 3: Run 1..=2 batched C=2 decode steps on [0, 1] so slots 0 & 1 enter active
    // Decode with live zero-copy `gdn_src_slots` BEFORE interleaving Seq C's prefill,
    // while keeping plenty of remaining budget so all 4 slots overlap in C=4.
    let mut interleave_preserved_gdn = true;
    for _ in 0..2 {
        if gen_seqs[0].len() + DF_BLOCK < p2_caps[0]
            && gen_seqs[1].len() + DF_BLOCK < p2_caps[1]
        {
            let active = [0usize, 1usize];
            record_pattern(&active);
            let td = Instant::now();
            run_dflash2_decode_step(
                rt,
                &mut backend,
                &mut df,
                Some(&mut kv_pool),
                &active,
                embedder,
                ple_gatherer,
                &mut ple_states,
                taps_dev,
                &mut positions_by_slot,
                &mut gen_seqs,
                &mut gen_top4,
                &p2_caps,
            )?;
            conc_decode_ms += td.elapsed().as_secs_f64() * 1e3;
            let gs = backend.gdn_src_slots();
            if gs[0] >= 0 || gs[1] >= 0 {
                break;
            }
        }
    }

    // Step 4: Interleave prefill of Seq C (slot 2) while slots 0 & 1 are ALREADY in Decode!
    let gdn_before_c = backend.gdn_src_slots();
    kv_pool
        .reset_seq(2, false)
        .map_err(|e| format!("reset_seq(2): {e}"))?;
    backend
        .reset_decode_slot(2)
        .map_err(|e| format!("reset_decode_slot(2): {e}"))?;
    df.runners[2].reset_context_state();
    let (first_c_opt, _) = prefill_range(
        &mut backend,
        &mut df.runners,
        Some(&mut kv_pool),
        2,
        embedder,
        ple_gatherer,
        &mut ple_states[2],
        taps_dev,
        &p2_prompts.seq_c,
        0,
        p2_prompts.seq_c.len(),
        true,
    )?;
    let first_c = first_c_opt.ok_or_else(|| "Seq C prefill returned no first token".to_owned())?;
    gen_seqs[2].push(first_c);
    gen_top4[2].push(backend.lm_head_topk_from_last_step(0, 4));
    positions_by_slot[2] = p2_prompts.seq_c.len();
    let gdn_after_c = backend.gdn_src_slots();
    if gdn_after_c[0] != gdn_before_c[0] || gdn_after_c[1] != gdn_before_c[1] {
        interleave_preserved_gdn = false;
        println!(
            "  [MISMATCH] Interleaved Seq C prefill clobbered sibling gdn_src_slots: before={gdn_before_c:?}, after={gdn_after_c:?}"
        );
    }

    // Run 1 batched C=3 decode step on [0, 1, 2] before interleaving Seq D!
    if gen_seqs[0].len() < p2_caps[0]
        && gen_seqs[1].len() < p2_caps[1]
        && gen_seqs[2].len() < p2_caps[2]
    {
        let active = [0usize, 1usize, 2usize];
        record_pattern(&active);
        let td = Instant::now();
        run_dflash2_decode_step(
            rt,
            &mut backend,
            &mut df,
            Some(&mut kv_pool),
            &active,
            embedder,
            ple_gatherer,
            &mut ple_states,
            taps_dev,
            &mut positions_by_slot,
            &mut gen_seqs,
            &mut gen_top4,
            &p2_caps,
        )?;
        conc_decode_ms += td.elapsed().as_secs_f64() * 1e3;
    }

    // Step 5: Interleave prefill of Seq D (slot 3) while slots 0, 1, 2 are ALREADY in Decode!
    let gdn_before_d = backend.gdn_src_slots();
    kv_pool
        .reset_seq(3, false)
        .map_err(|e| format!("reset_seq(3): {e}"))?;
    backend
        .reset_decode_slot(3)
        .map_err(|e| format!("reset_decode_slot(3): {e}"))?;
    df.runners[3].reset_context_state();
    let (first_d_opt, _) = prefill_range(
        &mut backend,
        &mut df.runners,
        Some(&mut kv_pool),
        3,
        embedder,
        ple_gatherer,
        &mut ple_states[3],
        taps_dev,
        &p2_prompts.seq_d,
        0,
        p2_prompts.seq_d.len(),
        true,
    )?;
    let first_d = first_d_opt.ok_or_else(|| "Seq D prefill returned no first token".to_owned())?;
    gen_seqs[3].push(first_d);
    gen_top4[3].push(backend.lm_head_topk_from_last_step(0, 4));
    positions_by_slot[3] = p2_prompts.seq_d.len();
    let gdn_after_d = backend.gdn_src_slots();
    if gdn_after_d[0] != gdn_before_d[0]
        || gdn_after_d[1] != gdn_before_d[1]
        || gdn_after_d[2] != gdn_before_d[2]
    {
        interleave_preserved_gdn = false;
        println!(
            "  [MISMATCH] Interleaved Seq D prefill clobbered sibling gdn_src_slots: before={gdn_before_d:?}, after={gdn_after_d:?}"
        );
    }
    println!(
        "    [interleave] sibling gdn_src_slots preserved across Seq C ({gdn_before_c:?} -> {gdn_after_c:?}) and Seq D ({gdn_before_d:?} -> {gdn_after_d:?}): {}",
        if interleave_preserved_gdn { "PASS" } else { "FAIL" }
    );

    // Step 6: Continuous batched decode C=4 -> 3 -> 2 -> 1 with dynamic slot retirement
    // and explicit non-contiguous active_slots ([0, 2]) coverage!
    let mut live_slots: Vec<usize> = Vec::with_capacity(NUM_PAGED_SLOTS);
    let mut exercised_non_contig = false;
    let mut retired = [false; NUM_PAGED_SLOTS];
    for slot in 0..NUM_PAGED_SLOTS {
        if gen_seqs[slot].len() >= p2_caps[slot] {
            kv_pool
                .free_seq(slot as SeqId, false)
                .map_err(|e| format!("early retire free_seq({slot}): {e}"))?;
            retired[slot] = true;
        } else {
            live_slots.push(slot);
        }
    }

    while !live_slots.is_empty() {
        // After slot 3 (Seq D) retires, run one non-contiguous [0, 2] step if slots 0, 1, 2
        // are all still live so non-contiguous slot compaction + parked sibling state are
        // guaranteed to be verified every run.
        let step_slots: Vec<usize> = if !exercised_non_contig && live_slots == [0, 1, 2] {
            exercised_non_contig = true;
            vec![0, 2]
        } else {
            live_slots.clone()
        };
        let parked_slot1 = step_slots == [0, 2] && live_slots.contains(&1);
        let gdn_slot1_before = backend.gdn_src_slots()[1];
        record_pattern(&step_slots);

        let td = Instant::now();
        run_dflash2_decode_step(
            rt,
            &mut backend,
            &mut df,
            Some(&mut kv_pool),
            &step_slots,
            embedder,
            ple_gatherer,
            &mut ple_states,
            taps_dev,
            &mut positions_by_slot,
            &mut gen_seqs,
            &mut gen_top4,
            &p2_caps,
        )?;
        conc_decode_ms += td.elapsed().as_secs_f64() * 1e3;
        if parked_slot1 && backend.gdn_src_slots()[1] != gdn_slot1_before {
            interleave_preserved_gdn = false;
            println!(
                "  [MISMATCH] Non-contiguous [0, 2] step clobbered parked slot 1 gdn_src_slot: before={gdn_slot1_before}, after={}",
                backend.gdn_src_slots()[1]
            );
        }

        // Dynamically retire any finished slot immediately and free its KV pages.
        let mut next_live = Vec::with_capacity(live_slots.len());
        for &slot in &live_slots {
            if gen_seqs[slot].len() >= p2_caps[slot] {
                if !retired[slot] {
                    kv_pool
                        .free_seq(slot as SeqId, false)
                        .map_err(|e| format!("retire free_seq({slot}): {e}"))?;
                    retired[slot] = true;
                }
            } else {
                next_live.push(slot);
            }
        }
        live_slots = next_live;
    }

    backend
        .wait_spec_restore()
        .map_err(|e| format!("Phase 2B final wait_spec_restore: {e}"))?;
    backend
        .sync_stream()
        .map_err(|e| format!("Phase 2B final sync: {e}"))?;
    let p2_conc_wall_ms = t_conc_wall.elapsed().as_secs_f64() * 1e3;
    vram.sample();

    // Verify zero leaked KV pages after freeing all 4 slots.
    for slot in 0..NUM_PAGED_SLOTS {
        if !retired[slot] {
            kv_pool
                .free_seq(slot as SeqId, false)
                .map_err(|e| format!("cleanup free_seq({slot}): {e}"))?;
        }
    }
    let p2_leaked_pages = kv_pool.n_pages_in_use();

    // Compare ALL 4 sequences against the serialized C=1 reference (strict exact
    // on idx 0 / CoW prefix adoption + cross-width tie-break verification).
    let mut p2_seq_parity = Vec::with_capacity(4);
    let mut p2_conc_decode_toks = 0usize;
    let mut p2_conc_total_toks = 0usize;
    for i in 0..4 {
        let sp = evaluate_phase2_seq_parity(
            &ref_tokens[i],
            &gen_seqs[i],
            &ref_top4[i],
            &gen_top4[i],
            p2_caps[i],
        );
        p2_conc_decode_toks += gen_seqs[i].len().saturating_sub(1);
        p2_conc_total_toks += gen_seqs[i].len();
        if let Some(detail) = &sp.first_diff_detail {
            let tag = if sp.tie_break_ok {
                "TIE-BREAK OK"
            } else {
                "MISMATCH"
            };
            println!(
                "  [{tag}] Phase 2 {} (slot {i}): matched {}/{} before {detail}",
                p2_names[i], sp.matched_prefix, sp.cap,
            );
        }
        p2_seq_parity.push(sp);
    }

    let _ = backend.sync_stream();
    drop(df);
    drop(df_kernels);
    drop(backend);

    Ok(PagedSuitesOutcome {
        p1_short,
        p1_long,
        p1_short_diffs,
        p1_long_diffs,
        p1_non_identity_ok: short_non_id_ok && long_non_id_ok,
        p2_ref_wall_ms,
        p2_ref_decode_ms,
        p2_ref_decode_toks,
        p2_ref_total_toks,
        p2_conc_wall_ms,
        p2_conc_decode_ms: conc_decode_ms,
        p2_conc_decode_toks,
        p2_conc_total_toks,
        p2_seq_parity,
        p2_cow_copies: cow_b,
        p2_shared_pages: shared_pages_count,
        p2_interleave_preserved_gdn: interleave_preserved_gdn,
        p2_slot_patterns: slot_patterns,
        p2_leaked_pages,
    })
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    match run_main() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_main() -> Result<bool, String> {
    let cfg_cli = parse_cli(env::args(), env::var("FERRITE_MODEL_PATH").ok())?;
    if cfg_cli.show_help {
        println!("{}", usage_text());
        return Ok(true);
    }

    println!("=== Ferrite v0.2 Paged QSA KV & Continuous-Batching Parity Suite ===");

    // Gate 1 (ADR 0004): explicit opt-in via FERRITE_REQUIRE_GPU=1.
    if env::var("FERRITE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err(
            "FAIL-CLOSED: FERRITE_REQUIRE_GPU=1 is required for live gfx1201 execution (GPU untouched)."
                .to_owned(),
        );
    }

    // Gate 2: exclusive flock /tmp/ferrite-gfx1201.lock.
    let _gpu_lock = acquire_gpu_lock()?;

    // Gate 3: fail-closed sysfs gfx1201 free-VRAM preflight BEFORE any HIP call.
    let sysfs_init = read_gfx1201_vram_sysfs()?;
    vram_preflight(sysfs_init.free_bytes)?;
    println!(
        "[preflight] gfx1201 VRAM: free={:.2} GiB / total={:.2} GiB (used={:.2} GiB) >= {MIN_FREE_VRAM_GIB:.2} GiB OK",
        sysfs_init.free_bytes as f64 / GIB,
        sysfs_init.total_bytes as f64 / GIB,
        sysfs_init.used_bytes as f64 / GIB,
    );

    // Ensure `FERRITE_MAX_CONTEXT` is large enough for `--long-tokens` + Phase 2 C=4 pool
    // BEFORE spawning any threads or calling `qsa_pages_from_env()` / `new_with_bindings_exact`.
    let min_ctx_tokens = (cfg_cli.long_tokens + cfg_cli.gen_tokens + 2048).max(16_384);
    if qsa_pages_from_env() * EXACT_QSA_PAGE_SLOTS < min_ctx_tokens {
        // SAFETY: single-threaded startup before any background threads or HIP runtime load.
        unsafe {
            env::set_var("FERRITE_MAX_CONTEXT", min_ctx_tokens.to_string());
        }
        println!(
            "[config] FERRITE_MAX_CONTEXT raised to {min_ctx_tokens} tokens ({} pages) to cover --long-tokens={} + Phase 2 C=4 pool",
            qsa_pages_from_env(),
            cfg_cli.long_tokens,
        );
    } else {
        println!(
            "[config] FERRITE_MAX_CONTEXT yields {} pages ({} tokens)",
            qsa_pages_from_env(),
            qsa_pages_from_env() * EXACT_QSA_PAGE_SLOTS,
        );
    }

    // Gate 4: HipRuntime + strict gfx1201 device selection.
    let rt = Arc::new(HipRuntime::load().map_err(|e| format!("HipRuntime::load: {e}"))?);
    let dev = select_gfx1201_device(&rt).map_err(|e| format!("select_gfx1201_device: {e}"))?;
    println!(
        "[device] selected {} ({}, {:.2} GiB VRAM)",
        dev.props.device_name(),
        dev.props.gcn_arch_name(),
        dev.props.total_global_mem as f64 / GIB,
    );

    // Load `.rad` model container, config, tokenizer, embedder, PLE gatherer, and upload plan.
    let rad = RadContainer::open(&cfg_cli.model)
        .map_err(|e| format!("open {}: {e}", cfg_cli.model.display()))?;
    let model_cfg = Qwen4ModelConfig::from_rad(&rad);
    let tok = RadTokenizer::from_container(&rad).map_err(|e| format!("tokenizer: {e}"))?;
    let embedder = TokenEmbedder::new(&rad, &model_cfg);
    let ple_gatherer = PleNgramGatherer::new(&rad);
    let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes)
        .map_err(|e| format!("WeightUploadPlan::build: {e}"))?;

    // Optional page-cache prefault for consistent timing (respects FERRITE_NO_PREFAULT=1).
    let prefault_on = env::var_os("FERRITE_NO_PREFAULT").is_none();
    if prefault_on {
        if let Some(plane) = embedder.codes_plane_bytes() {
            let rep = prefault_plane_opts(plane, 1, false);
            println!(
                "[prefault] token_embd: {:.2} GiB in {:.0} ms",
                rep.bytes as f64 / GIB,
                rep.ms,
            );
        }
        let ple_table = ple_gatherer.table_slice();
        let rep = prefault_plane_opts(ple_table, 8, false);
        println!(
            "[prefault] ple_ngram:  {:.2} GiB in {:.0} ms",
            rep.bytes as f64 / GIB,
            rep.ms,
        );
    }

    let p1_prompts = build_phase1_prompts(&tok, cfg_cli.long_tokens)?;
    let p2_prompts = build_phase2_prompts(&tok)?;
    println!(
        "[prompts] Phase 1: short={} tok, long={} tok | Phase 2: A={}, B={} (div={}), C={}, D={}",
        p1_prompts.short.len(),
        p1_prompts.long.len(),
        p2_prompts.seq_a.len(),
        p2_prompts.seq_b.len(),
        p2_prompts.shared_prefix_len,
        p2_prompts.seq_c.len(),
        p2_prompts.seq_d.len(),
    );

    let mut vram = VramTracker::default();
    vram.sample();

    // ---- Phase 1A: Legacy Unpaged Baseline (optional via --skip-unpaged) ----
    let unpaged_outcome = if cfg_cli.skip_unpaged {
        println!("\n=== Phase 1A: Legacy Unpaged C=1 Baseline SKIPPED (--skip-unpaged) ===");
        None
    } else {
        let out = run_phase1_unpaged(
            &rt,
            &rad,
            &model_cfg,
            &plan,
            &embedder,
            &ple_gatherer,
            prefault_on,
            &p1_prompts,
            cfg_cli.gen_tokens,
            &mut vram,
        )?;

        // Release check + unfreeze allocation counters before allocating the paged backend!
        let live_after_p1 = rt.counters.live_bytes();
        if live_after_p1 != 0 {
            return Err(format!(
                "Phase 1A teardown left {live_after_p1} live HIP bytes before Phase 1B allocation"
            ));
        }
        rt.counters.unfreeze();
        if let Ok(after_drop) = read_gfx1201_vram_sysfs() {
            println!(
                "[teardown] Phase 1A unpaged backend released cleanly (free VRAM={:.2} GiB, live_bytes=0)",
                after_drop.free_bytes as f64 / GIB,
            );
        }
        Some(out)
    };

    // ---- Phase 1B (Paged C=1) + Phase 2 (C=4 Continuous Batching + CoW) ----
    let paged_out = run_paged_suites(
        &rt,
        &rad,
        &model_cfg,
        &plan,
        &embedder,
        &ple_gatherer,
        prefault_on,
        &p1_prompts,
        &p2_prompts,
        unpaged_outcome.as_ref(),
        cfg_cli.gen_tokens,
        &mut vram,
    )?;

    // ---- Summary Scorecard ----
    let p1_parity_pass = paged_out.p1_non_identity_ok
        && paged_out.p1_short_diffs.unwrap_or(0) == 0
        && paged_out.p1_long_diffs.unwrap_or(0) == 0;
    let p2_parity_pass = paged_out
        .p2_seq_parity
        .iter()
        .all(|sp| sp.first_tok_exact && sp.tie_break_ok)
        && paged_out.p2_cow_copies >= 1
        && paged_out.p2_interleave_preserved_gdn
        && paged_out.p2_leaked_pages == 0;
    let all_pass = p1_parity_pass && p2_parity_pass;

    let ref_decode_tps = if paged_out.p2_ref_decode_ms > 0.0 {
        paged_out.p2_ref_decode_toks as f64 / (paged_out.p2_ref_decode_ms / 1e3)
    } else {
        0.0
    };
    let conc_decode_tps = if paged_out.p2_conc_decode_ms > 0.0 {
        paged_out.p2_conc_decode_toks as f64 / (paged_out.p2_conc_decode_ms / 1e3)
    } else {
        0.0
    };
    let decode_speedup = if ref_decode_tps > 0.0 {
        conc_decode_tps / ref_decode_tps
    } else {
        0.0
    };
    let ref_e2e_tps = if paged_out.p2_ref_wall_ms > 0.0 {
        paged_out.p2_ref_total_toks as f64 / (paged_out.p2_ref_wall_ms / 1e3)
    } else {
        0.0
    };
    let conc_e2e_tps = if paged_out.p2_conc_wall_ms > 0.0 {
        paged_out.p2_conc_total_toks as f64 / (paged_out.p2_conc_wall_ms / 1e3)
    } else {
        0.0
    };
    let wall_speedup = if paged_out.p2_conc_wall_ms > 0.0 {
        paged_out.p2_ref_wall_ms / paged_out.p2_conc_wall_ms
    } else {
        0.0
    };

    println!("\n==========================================================================");
    println!("              FERRITE v0.2 PAGED PARITY & SPEEDUP SCORECARD");
    println!("==========================================================================");
    println!(
        "Phase 1 (C=1 Paged vs Unpaged):    {}",
        if p1_parity_pass { "PASS" } else { "FAIL" }
    );
    match (&unpaged_outcome, paged_out.p1_short_diffs, paged_out.p1_long_diffs) {
        (Some(u), Some(ds), Some(dl)) => {
            println!(
                "  Prompt 1 (short, {:4} tok, slot 2): diffs={ds}/{:<3} | unpaged TTFT={:.1} ms ({:.1} tok/s) vs paged TTFT={:.1} ms ({:.1} tok/s)",
                p1_prompts.short.len(),
                cfg_cli.gen_tokens,
                u.short.ttft_ms,
                u.short.decode_toks_per_s,
                paged_out.p1_short.ttft_ms,
                paged_out.p1_short.decode_toks_per_s,
            );
            println!(
                "  Prompt 2 (long,  {:4} tok, slot 3): diffs={dl}/{:<3} | unpaged TTFT={:.1} ms ({:.1} tok/s) vs paged TTFT={:.1} ms ({:.1} tok/s)",
                p1_prompts.long.len(),
                cfg_cli.gen_tokens,
                u.long.ttft_ms,
                u.long.decode_toks_per_s,
                paged_out.p1_long.ttft_ms,
                paged_out.p1_long.decode_toks_per_s,
            );
        }
        _ => {
            println!(
                "  Prompt 1 (short, {:4} tok, slot 2): unpaged=SKIPPED | paged TTFT={:.1} ms ({:.1} tok/s)",
                p1_prompts.short.len(),
                paged_out.p1_short.ttft_ms,
                paged_out.p1_short.decode_toks_per_s,
            );
            println!(
                "  Prompt 2 (long,  {:4} tok, slot 3): unpaged=SKIPPED | paged TTFT={:.1} ms ({:.1} tok/s)",
                p1_prompts.long.len(),
                paged_out.p1_long.ttft_ms,
                paged_out.p1_long.decode_toks_per_s,
            );
        }
    }
    println!(
        "  Non-identity shuffled pages:     {}",
        if paged_out.p1_non_identity_ok { "PASS" } else { "FAIL" }
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "Phase 2 (C=4 Continuous + CoW):    {}",
        if p2_parity_pass { "PASS" } else { "FAIL" }
    );
    println!(
        "  Parity vs C=1 reference:         Seq A={}/{} ({}), Seq B={}/{} ({}), Seq C={}/{} ({}), Seq D={}/{} ({})",
        paged_out.p2_seq_parity[0].matched_prefix,
        paged_out.p2_seq_parity[0].cap,
        if paged_out.p2_seq_parity[0].diffs == 0 { "EXACT" } else if paged_out.p2_seq_parity[0].tie_break_ok { "TIE-OK" } else { "FAIL" },
        paged_out.p2_seq_parity[1].matched_prefix,
        paged_out.p2_seq_parity[1].cap,
        if paged_out.p2_seq_parity[1].diffs == 0 { "EXACT" } else if paged_out.p2_seq_parity[1].tie_break_ok { "TIE-OK" } else { "FAIL" },
        paged_out.p2_seq_parity[2].matched_prefix,
        paged_out.p2_seq_parity[2].cap,
        if paged_out.p2_seq_parity[2].diffs == 0 { "EXACT" } else if paged_out.p2_seq_parity[2].tie_break_ok { "TIE-OK" } else { "FAIL" },
        paged_out.p2_seq_parity[3].matched_prefix,
        paged_out.p2_seq_parity[3].cap,
        if paged_out.p2_seq_parity[3].diffs == 0 { "EXACT" } else if paged_out.p2_seq_parity[3].tie_break_ok { "TIE-OK" } else { "FAIL" },
    );
    println!(
        "  Shared-prefix CoW:               {} VRAM pages adopted zero-copy, {} CoW partial-page copy(s)",
        paged_out.p2_shared_pages,
        paged_out.p2_cow_copies,
    );
    println!(
        "  Interleaved prefill gdn_src:     {}",
        if paged_out.p2_interleave_preserved_gdn {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  Active-slot schedule exercised:  {:?}",
        paged_out.p2_slot_patterns
    );
    println!(
        "  Decode aggregate throughput:     C=1 serialized {:.1} tok/s ({:.1} ms) -> C=4 continuous {:.1} tok/s ({:.1} ms) [{:.2}x]",
        ref_decode_tps,
        paged_out.p2_ref_decode_ms,
        conc_decode_tps,
        paged_out.p2_conc_decode_ms,
        decode_speedup,
    );
    println!(
        "  End-to-end wall throughput:      C=1 serialized {:.1} tok/s ({:.1} ms) -> C=4 continuous {:.1} tok/s ({:.1} ms) [{:.2}x]",
        ref_e2e_tps,
        paged_out.p2_ref_wall_ms,
        conc_e2e_tps,
        paged_out.p2_conc_wall_ms,
        wall_speedup,
    );
    println!(
        "  kv_pool leaked pages:            {} ({})",
        paged_out.p2_leaked_pages,
        if paged_out.p2_leaked_pages == 0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!("  Peak gfx1201 VRAM observed:      {:.2} GiB", vram.peak_gib());
    println!("==========================================================================");
    println!(
        "OVERALL VERDICT: {}",
        if all_pass { "PASS" } else { "FAIL" }
    );

    Ok(all_pass)
}

// ---------------------------------------------------------------------------
// CPU-only unit tests (safe to run while GPU 0 is busy)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_defaults_and_env_fallback() {
        let cfg = parse_cli(
            ["ferrite-paged-parity"],
            Some("/models/qwen4.rad".to_owned()),
        )
        .expect("env fallback must work");
        assert_eq!(cfg.model, PathBuf::from("/models/qwen4.rad"));
        assert_eq!(cfg.gen_tokens, 48);
        assert_eq!(cfg.long_tokens, 3200);
        assert!(!cfg.skip_unpaged);
        assert!(!cfg.show_help);
    }

    #[test]
    fn cli_rejects_short_long_tokens_and_tiny_gen_tokens() {
        assert!(
            parse_cli(
                ["ferrite-paged-parity", "--model", "/m.rad", "--long-tokens", "2048"],
                None,
            )
            .is_err()
        );
        assert!(
            parse_cli(
                ["ferrite-paged-parity", "--model", "/m.rad", "--gen-tokens", "1"],
                None,
            )
            .is_err()
        );
        let ok = parse_cli(
            [
                "ferrite-paged-parity",
                "--model",
                "/m.rad",
                "--gen-tokens",
                "32",
                "--long-tokens",
                "3400",
                "--skip-unpaged",
            ],
            None,
        )
        .expect("valid flags");
        assert_eq!(ok.gen_tokens, 32);
        assert_eq!(ok.long_tokens, 3400);
        assert!(ok.skip_unpaged);
    }

    #[test]
    fn vram_preflight_fails_closed_below_threshold() {
        let low = ((MIN_FREE_VRAM_GIB - 0.5) * GIB) as u64;
        assert!(vram_preflight(low).is_err());
        let ok = ((MIN_FREE_VRAM_GIB + 0.5) * GIB) as u64;
        assert_eq!(vram_preflight(ok).unwrap(), ok);
    }

    #[test]
    fn shuffled_non_identity_pages_and_clean_release() {
        let mut pool = PagedKvPool::new(
            QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8),
            KvDtype::I8,
            1024,
            64,
        );
        pool.ensure_seq_slot(2);
        let dummy = prime_shuffled_non_identity_pages(&mut pool, 300).unwrap();
        assert_eq!(dummy.len(), DUMMY_OFFSET_PAGES);
        pool.ensure_writable_range(2, 0, 800).unwrap();
        pool.set_committed_len(2, 800, false).unwrap();
        let pt = pool.page_table(2).unwrap();
        verify_non_identity_shuffled(pt, "unit-test slot 2").unwrap();
        pool.free_seq(2, false).unwrap();
        release_dummy_pages(&mut pool, dummy).unwrap();
        assert_eq!(pool.n_pages_in_use(), 0);
    }

    #[test]
    fn count_token_diffs_reports_exact_mismatch() {
        assert_eq!(count_token_diffs(&[1, 2, 3], &[1, 2, 3]), (0, None));
        assert_eq!(
            count_token_diffs(&[1, 2, 3], &[1, 9, 3]),
            (1, Some((1, 2, 9)))
        );
        assert_eq!(
            count_token_diffs(&[1, 2], &[1, 2, 3, 4]),
            (2, None)
        );
    }
}
