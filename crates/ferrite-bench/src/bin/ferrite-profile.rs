//! Wave 81/82/83 — Focused GPU Prefill & Warm Long-Context Decode Phase Profiler (live R9700).
//!
//! Measures three empirical views of the full 40-layer Qwen4-35B-A3B exact trunk
//! (`max_t = 2048`, `n_seqs = 1`, `qsa_indexer = true`, `qsa_gqa8 = true`, `qsa_splitkv4 = true`):
//!
//! 1. **Whole-chunk wall-clock (GPU only, `ple = None`)** at
//!    `T = 32, 64, 128, 256, 512, 1024, 2048`, at `start_pos = 0` and
//!    `start_pos = 30000` (`include_tail = false`, plus `include_tail = true` at
//!    `T <= 256` and at `pos = 30000` for `T = 1024, 2048`). Reports `ms/chunk`
//!    and effective `tok/s` (HIP-graph replayed).
//! 2. **Per-phase microsecond breakdown** for ONE full GDN layer (layer 2) and ONE
//!    full QSA layer (layer 3), plus the Layer-1 GPU PLE seam and standalone L0/L1
//!    RMSNorm, at `T = 256, 1024, 2048` (`start_pos = 30000`, `qsa_indexer = true`,
//!    `qsa_gqa8 = true`, `qsa_splitkv4 = true`), multiplied by plan-derived 40-layer
//!    call counts (30 GDN / 10 QSA / 40 FFN) with individual timing for every phase
//!    including all QSA indexer sub-kernels (`qk_proj_t64`, `bkey`, `qnorm`, `score`,
//!    `select`) and Wave 83 dense-trunk, HC T=64/1-CTA, WMMA router, and M=128 MoE kernels.
//! 3. **Warm `T = 8` decode step breakdown at `pos = 52000`** (52K ctx,
//!    `qsa_indexer = true`, `splitkv4 = true`, `spec_anchor_mode = true`): measures
//!    whole-step `ms/step` (HIP-graph replayed) AND the complete 40-layer per-phase
//!    breakdown (Wave 83 split-block `select_top512_{local,merge}` +
//!    `pair_splitkv_{i8,combine}` + MoE + Dense + HC + PLE + taps + LM head).
//!
//! Defaults `FERRITE_MAX_CONTEXT=65536` when unset (16,384 QSA pages = 64K ctx, fitting
//! comfortably alongside the full ~21.7 GiB model weights in 32 GiB R9700 VRAM and
//! covering both `pos = 30000` and `pos = 52000`).
//!
//! ADR 0004 fail-closed gates:
//! - Requires `FERRITE_REQUIRE_GPU=1`.
//! - Acquires exclusive `/tmp/ferrite-gfx1201.lock` flock (non-blocking with short
//!   retry, or detects an inherited external `flock` wrapper).
//! - Explicitly selects `gfx1201` via `select_gfx1201_device`.
//!
//! Usage:
//!   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm10/core-10.1 \
//!     target/release/ferrite-profile [--model <path.rad>] [--live-gpu]

use std::collections::{HashMap, HashSet};
use std::env;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::raw::c_uint;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrite_hal::R9700_PROFILE;
use ferrite_hal::arena::{StepControlSlot, VramArenaPlanner};
use ferrite_hal::hip_ffi::{HipRuntime, launch_kernel, select_gfx1201_device};
use ferrite_hal::is_gfx1201_arch;
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_runtime::forward_plan::{DecodeGraphPlan, PlanPhase};
use ferrite_runtime::layer_bindings::{
    ActivationScratchLayout, EXACT_QSA_PAGE_SLOTS, ExactScratchLayout, compute_device_layout,
    qsa_pages_from_env,
};
use ferrite_runtime::{Gfx1201LiveBackend, LoadedKernelTable, Qwen4ModelConfig};
use ferrite_weights::{RadContainer, RadTokenEmbeddingLookup, WeightUploadPlan};

const LOCK_PATH: &str = "/tmp/ferrite-gfx1201.lock";
const GIB: u64 = 1 << 30;
const MAX_T: usize = 2048;
const DEFAULT_MAX_CONTEXT: &str = "184320";

const POS_SHORT: usize = 0;
const POS_PREFILL_LONG: usize = 30_000;
const POS_DECODE_52K: usize = 52_000;
const POS_DECODE_180K: usize = 180_000;

/// Warmup + timed iterations for whole-chunk Section 1 measurements.
/// Call 1 = eager, Call 2 = HIP graph capture + launch, Call 3 = warm replay.
const WARM_CHUNK: usize = 3;
const ITERS_CHUNK: usize = 5;

/// Warmup + timed iterations for single-phase microsecond breakdown (parity-bin method).
const WARM_PHASE: usize = 5;
const ITERS_PHASE: usize = 20;

/// Warmup + timed iterations for Section 3 warm T=8 whole-step decode.
const WARM_T8_STEP: usize = 4;
const ITERS_T8_STEP: usize = 20;

// ---------------------------------------------------------------------------
// Tally & ADR 0004 flock guard
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Tally {
    passed: usize,
    failed: usize,
}

impl Tally {
    fn check(&mut self, name: &str, ok: bool) {
        if ok {
            self.passed += 1;
            println!("  PASS  {name}");
        } else {
            self.failed += 1;
            println!("  FAIL  {name}");
        }
    }

    fn fail(&mut self, msg: &str) {
        self.failed += 1;
        println!("  FAIL  {msg}");
    }

    fn finish(&self) -> ExitCode {
        println!();
        println!(
            "W81_PREFILL_PROFILE {}: {} passed, {} failed",
            if self.failed == 0 { "PASS" } else { "FAIL" },
            self.passed,
            self.failed
        );
        if self.failed == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
}

enum GpuLock {
    Owned(#[allow(dead_code)] File),
    External,
}

fn acquire_gpu_lock() -> Result<GpuLock, String> {
    if env::args().any(|a| a == "--external-flock")
        || env::var("FERRITE_EXTERNAL_FLOCK").map(|v| v == "1").unwrap_or(false)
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
        "flock {LOCK_PATH} held by another job (non-blocking + 5 s retry)"
    ))
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & BF16 helper for seeding realistic QSA block keys
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32;
        (u / 16_777_216.0) * 2.0 - 1.0
    }
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// Seed `qsa_idx_blk_k_all` with realistic unit-scale BF16 block keys across all
/// carved pages and all 10 QSA layers.
///
/// Why this matters: if `blk_k_all` stays all-zeros when jumping directly to
/// `pos = 30000` or `pos = 52000`, every page scores `0.0`, which causes
/// `ferrite_qsa_select_top512` to take the `all_exact_zero_c1` fast-path (skipping
/// LDS refinement) AND emit contiguous pages `0..512` instead of 512 scattered
/// pages across the long KV pool. Seeding realistic non-zero block keys makes
/// both the indexer selector and QSA sparse attention exercise true long-context
/// behavior.
fn seed_qsa_idx_blk_k(rt: &HipRuntime, backend: &Gfx1201LiveBackend) -> Result<usize, String> {
    let exact = backend
        .exact_scratch()
        .as_ref()
        .ok_or_else(|| "missing exact_scratch".to_owned())?;
    let base = backend.arena().base_ptr() + exact.qsa_idx_blk_k_all.byte_offset as u64;
    let total_bytes = exact.qsa_idx_blk_k_all.byte_len;
    let stream = backend.stream_handle();
    const CHUNK_U16: usize = 1024 * 1024; // 2 MiB reusable host staging chunk
    let mut host = vec![0u16; CHUNK_U16];
    let mut rng = Rng::new(0x51A8_1D3F_0081_CAFE);
    let mut off = 0usize;
    while off < total_bytes {
        let bytes = (total_bytes - off).min(CHUNK_U16 * 2);
        let elems = bytes / 2;
        for slot in &mut host[..elems] {
            *slot = f32_to_bf16(rng.next_f32_signed() * 0.25);
        }
        rt.memcpy_htod_async(
            (base + off as u64) as *mut c_void,
            host.as_ptr().cast::<c_void>(),
            bytes,
            stream,
        )
        .map_err(|e| format!("seed qsa_idx_blk_k_all at +{off}: {e}"))?;
        backend
            .sync_stream()
            .map_err(|e| format!("seed qsa_idx_blk_k_all sync: {e}"))?;
        off += bytes;
    }
    Ok(total_bytes)
}

// ---------------------------------------------------------------------------
// Budget table types & reporting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Category {
    Hc,
    Gdn,
    QsaProjKv,
    QsaIndexer,
    QsaAttn,
    Moe,
    SharedExp,
    PleGpu,
    DflashTap,
    Tail,
}

impl Category {
    const ALL: [Category; 10] = [
        Category::Moe,
        Category::Gdn,
        Category::QsaIndexer,
        Category::QsaAttn,
        Category::QsaProjKv,
        Category::Hc,
        Category::SharedExp,
        Category::Tail,
        Category::PleGpu,
        Category::DflashTap,
    ];

    fn label(self) -> &'static str {
        match self {
            Category::Hc => "HC (write + norm + read, attn & FFN)",
            Category::Gdn => "GDN (in_proj + ab + fused_rec + out)",
            Category::QsaProjKv => "QSA proj+kv (qg + k + v + qknorm + out)",
            Category::QsaIndexer => "QSA indexer (qk+bkey+qnorm+score+sel)",
            Category::QsaAttn => "QSA attn (sparse paged attention)",
            Category::Moe => "MoE (router + buildgrp + gu + fwq + dn)",
            Category::SharedExp => "SharedExp (gate + gate_up + down)",
            Category::PleGpu => "PLE GPU seam (5 kernels)",
            Category::DflashTap => "DFlash2 tap gather (5 layers)",
            Category::Tail => "Tail (output_hc + lm_head)",
        }
    }
}

struct PhaseRow {
    phase: String,
    kernel: &'static str,
    cat: Category,
    calls: usize,
    us: f64,
}

impl PhaseRow {
    fn ms(&self) -> f64 {
        self.calls as f64 * self.us / 1000.0
    }
}

fn print_budget_table(
    title: &str,
    unit_label: &str,
    rows: &mut [PhaseRow],
    measured_whole_ms: Option<f64>,
    extra_tail_rows: &[PhaseRow],
) -> f64 {
    rows.sort_by(|a, b| b.ms().total_cmp(&a.ms()));
    let total_ms: f64 = rows.iter().map(PhaseRow::ms).sum();

    println!();
    println!("  {title} (sorted by ms/{unit_label}):");
    println!(
        "  {:<38} {:<52} {:>5} {:>9} {:>9} {:>7}",
        "phase",
        "kernel",
        "calls",
        "us/call",
        format!("ms/{unit_label}"),
        "% tot"
    );
    println!("  {}", "-".repeat(125));
    for r in rows.iter() {
        let ms = r.ms();
        let pct = if total_ms > 0.0 {
            100.0 * ms / total_ms
        } else {
            0.0
        };
        println!(
            "  {:<38} {:<52} {:>5} {:>9.1} {:>9.3} {:>6.1}%",
            r.phase, r.kernel, r.calls, r.us, ms, pct
        );
    }
    println!("  {}", "-".repeat(125));
    println!(
        "  {:<38} {:<52} {:>5} {:>9} {:>9.3} {:>6.1}%",
        format!("SUM (projected 40L {unit_label})"),
        "",
        "",
        "",
        total_ms,
        100.0
    );

    if !extra_tail_rows.is_empty() {
        let tail_ms: f64 = extra_tail_rows.iter().map(PhaseRow::ms).sum();
        for r in extra_tail_rows {
            println!(
                "  {:<38} {:<52} {:>5} {:>9.1} {:>9.3}  (+tail)",
                r.phase,
                r.kernel,
                r.calls,
                r.us,
                r.ms()
            );
        }
        println!(
            "  {:<38} {:<52} {:>5} {:>9} {:>9.3}",
            "SUM + tail (if include_tail=true)",
            "",
            "",
            "",
            total_ms + tail_ms
        );
    }

    if let Some(whole) = measured_whole_ms {
        let ratio = if whole > 0.0 { total_ms / whole } else { 0.0 };
        println!(
            "  Comparison vs measured whole-{unit_label} (HIP graph): sum = {total_ms:.3} ms, whole = {whole:.3} ms (sum/whole = {ratio:.3}x)"
        );
    }

    // Category rollup sorted by ms descending.
    let mut cat_ms: Vec<(Category, f64)> = Category::ALL
        .iter()
        .filter_map(|&c| {
            let s: f64 = rows.iter().filter(|r| r.cat == c).map(PhaseRow::ms).sum();
            (s > 0.0).then_some((c, s))
        })
        .collect();
    cat_ms.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!();
    println!("  Category rollup ({title}):");
    println!(
        "  {:<42} {:>10} {:>8}",
        "category",
        format!("ms/{unit_label}"),
        "% tot"
    );
    for (c, ms) in cat_ms {
        let pct = if total_ms > 0.0 {
            100.0 * ms / total_ms
        } else {
            0.0
        };
        println!("  {:<42} {:>10.3} {:>7.1}%", c.label(), ms, pct);
    }

    total_ms
}

// ---------------------------------------------------------------------------
// Plan helpers & isolated kernel timing
// ---------------------------------------------------------------------------

fn count_phase_kernel(plan: &DecodeGraphPlan, phase: PlanPhase, kernel: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.phase == phase && s.kernel == kernel)
        .count()
}

fn find_ordinal(plan: &DecodeGraphPlan, phase: PlanPhase, kernel: &str) -> usize {
    plan.steps
        .iter()
        .find(|s| s.phase == phase && s.kernel == kernel)
        .map(|s| s.ordinal)
        .unwrap_or_else(|| panic!("plan missing ({phase:?}, {kernel})"))
}

fn find_phase_step(plan: &DecodeGraphPlan, phase: PlanPhase) -> (usize, &'static str) {
    plan.steps
        .iter()
        .find(|s| s.phase == phase)
        .map(|s| (s.ordinal, s.kernel))
        .unwrap_or_else(|| panic!("plan missing phase {phase:?}"))
}

fn find_phase_steps(plan: &DecodeGraphPlan, phase: PlanPhase) -> Vec<(usize, &'static str)> {
    plan.steps
        .iter()
        .filter(|s| s.phase == phase)
        .map(|s| (s.ordinal, s.kernel))
        .collect()
}

fn label_for_step(phase: PlanPhase, kernel: &str) -> String {
    match (phase, kernel) {
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt",
        ) => "hc_write+sc (w88 bf16 nt)".to_owned(),
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_w87_hc_write_bf16_slots_scale_1cta",
        ) => "hc_write+sc (w87 bf16 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta",
        ) => "hc_write+attn_rmsnorm (w85 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta",
        ) => "hc_write_f32+attn_rmsnorm (w84 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta",
        ) => "hc_write_f32+attn_rmsnorm (w83 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
            "ferrite_hc_write_f32_and_grouped_rmsnorm_slots",
        ) => "hc_write_f32+attn_rmsnorm (L2..39)".to_owned(),
        (PlanPhase::ExactHcWriteF32AndGroupedRmsnorm, "ferrite_w90_hc_write_f32_norm_read_fused_64cu") => {
            "hc_write_f32+norm+read (L2..39, w90 64cu)".to_owned()
        }
        (PlanPhase::ExactHcWriteF32AndGroupedRmsnorm, "ferrite_w71_hc_write_f32_norm_read_fused") => {
            "hc_write_f32+norm+read (L2..39, w71)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w88_hc_pf2_prep_fp8_norm") => {
            "hc_attn_pf2_prep (w88 norm)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w88_hc_down_inj_pf2_bal_folded") => {
            "hc_attn_down_inj (w88 folded)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w87_hc_down_inj_pf2_bal_nonorm") => {
            "hc_attn_down_inj (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm") => {
            "hc_attn_up_mix+i8 (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w87_hc_grouped_rmsnorm_scale_only") => {
            "hc_rmsnorm_sc (w87 L0/L1)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w85_hc_pf2_prep_fp8") => {
            "hc_attn_pf2_prep (w85 fp8)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w85_hc_down_inj_pf2_bal") => {
            "hc_attn_down_inj (w85 bal)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w85_hc_down_reduce") => {
            "hc_attn_down_reduce (w85)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w85_hc_up_mix_pf4_quant_i8") => {
            "hc_attn_up_mix+i8 (w85 pf4)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w84_hc_pf2_prep_fp8") => {
            "hc_attn_pf2_prep (w84 fp8)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w84_hc_down_inj_pf2") => {
            "hc_attn_down_inj (w84 pf2)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w84_hc_up_mix_pf3") => {
            "hc_attn_up_mix (w84 pf3)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w84_hc_quant_rows_i8") => {
            "hc_attn_quant_rows (w84 i8)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w83_hc_down_inj_fp8_wmma_t64") => {
            "hc_attn_down_inj (w83 t64)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w81_hc_down_inj_fp8_wmma_lds") => {
            "hc_attn_down_inj (WMMA LDS)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w83_hc_up_mix_quant_i8_wmma_t64") => {
            "hc_attn_up_mix (w83 t64)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w81_hc_up_mix_quant_i8_wmma_t32") => {
            "hc_attn_up_mix (WMMA t32)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_w56_hc_read_fused") => {
            "hc_read_fused (L0/L1, w56)".to_owned()
        }
        (PlanPhase::ExactHcRead, "ferrite_hc_grouped_rmsnorm_f32") => {
            "hc_rmsnorm_standalone (L0/L1)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w88_hc_pf2_prep_fp8_norm") => {
            "hc_ffn_pf2_prep (w88 norm)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w88_hc_down_inj_pf2_bal_folded") => {
            "hc_ffn_down_inj (w88 folded)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w87_hc_down_inj_pf2_bal_nonorm") => {
            "hc_ffn_down_inj (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm") => {
            "hc_ffn_up_mix+i8 (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w85_hc_pf2_prep_fp8") => {
            "hc_ffn_pf2_prep (w85 fp8)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w85_hc_down_inj_pf2_bal") => {
            "hc_ffn_down_inj (w85 bal)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w85_hc_down_reduce") => {
            "hc_ffn_down_reduce (w85)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w85_hc_up_mix_pf4_quant_i8") => {
            "hc_ffn_up_mix+i8 (w85 pf4)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w84_hc_pf2_prep_fp8") => {
            "hc_ffn_pf2_prep (w84 fp8)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w84_hc_down_inj_pf2") => {
            "hc_ffn_down_inj (w84 pf2)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w84_hc_up_mix_pf3") => {
            "hc_ffn_up_mix (w84 pf3)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w84_hc_quant_rows_i8") => {
            "hc_ffn_quant_rows (w84 i8)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w83_hc_down_inj_fp8_wmma_t64") => {
            "hc_ffn_down_inj (w83 t64)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w81_hc_down_inj_fp8_wmma_lds") => {
            "hc_ffn_down_inj (WMMA LDS)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w83_hc_up_mix_quant_i8_wmma_t64") => {
            "hc_ffn_up_mix (w83 t64)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w81_hc_up_mix_quant_i8_wmma_t32") => {
            "hc_ffn_up_mix (WMMA t32)".to_owned()
        }
        (PlanPhase::ExactHcReadFfn, "ferrite_w56_hc_read_fused") => {
            "hc_ffn_read_fused (w56)".to_owned()
        }
        (PlanPhase::ExactHcWriteResidual, "ferrite_w85_hc_write_residual_bf16_slots") => {
            "hc_write_residual (w85 bf16)".to_owned()
        }
        (PlanPhase::ExactHcWriteResidual, "ferrite_w84_hc_write_residual_f32_combined") => {
            "hc_write_residual (w84 combined)".to_owned()
        }
        (PlanPhase::ExactHcWriteFfn, "ferrite_w85_hc_write_residual_bf16_slots") => {
            "hc_write_ffn_standalone (w85)".to_owned()
        }
        (PlanPhase::ExactHcWriteFfn, "ferrite_w84_hc_write_residual_f32_combined") => {
            "hc_write_ffn_standalone (w84)".to_owned()
        }
        (PlanPhase::ExactHcWriteFfn, "ferrite_hc_write_residual_f32_tok_slots") => {
            "hc_write_ffn_standalone".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w83_trellis_u5_decode_i8") => {
            "gdn_in_proj: u5_decode_i8 (w83)".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w88_dense_i8_rowscale_bf16_t128") => {
            "gdn_in_proj: rowscale_t128 (w88)".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w83_dense_i8_rowscale_bf16_t128") => {
            "gdn_in_proj: rowscale_t128 (w83)".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w81_trellis_u5_wmma_t64") => {
            "gdn_in_proj (trellis u5 t64)".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w66_trellis_u5_wmma_t32") => {
            "gdn_in_proj (w66 trellis u5 t32)".to_owned()
        }
        (PlanPhase::ExactGdnInProj, "ferrite_w66_trellis_u5_wmma") => {
            "gdn_in_proj (w66 trellis u5)".to_owned()
        }
        (PlanPhase::ExactGdnAbProj, "ferrite_w91_dense_bf16_proj_wmma_t16") => {
            "gdn_ab_proj (w91 wmma t16)".to_owned()
        }
        (PlanPhase::ExactGdnAbProj, "ferrite_w83_dense_bf16_proj_wmma_t32") => {
            "gdn_ab_proj (w83 wmma t32)".to_owned()
        }
        (PlanPhase::ExactGdnAbProj, "ferrite_dense_bf16_proj") => {
            "gdn_ab_proj (dense bf16)".to_owned()
        }
        (PlanPhase::ExactGdnConv, "ferrite_w81_gdn_wy_prep_c64") => {
            "gdn_wy_prep_c64 (conv+prep)".to_owned()
        }
        (PlanPhase::ExactGdnRecurrent, "ferrite_w81_gdn_wy_kkt_c64") => {
            "gdn_wy_kkt_c64 (KKT solve)".to_owned()
        }
        (PlanPhase::ExactGdnRecurrent, "ferrite_w88_gdn_wy_scan_c64_v4") => {
            "gdn_wy_scan_c64_v4 (w88 WY 4xV)".to_owned()
        }
        (PlanPhase::ExactGdnRecurrent, "ferrite_w81_gdn_wy_scan_c64") => {
            "gdn_wy_scan_c64 (WY state scan)".to_owned()
        }
        (
            PlanPhase::ExactGdnRecurrent,
            "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap",
        ) => "gdn_conv+rec+norm (w90 fp16snap)".to_owned(),
        (PlanPhase::ExactGdnRecurrent, "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec") => {
            "gdn_conv+rec+norm (w71 fused spec)".to_owned()
        }
        (PlanPhase::ExactGdnNormGate, "ferrite_gdn_norm_gate_had_i8_batched") => {
            "gdn_norm_gate (had_i8 batched)".to_owned()
        }
        (PlanPhase::ExactGdnOutProj, "ferrite_w90_dense_i8_proj_bf16_wmma_t16") => {
            "gdn_out_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactGdnOutProj, "ferrite_w88_dense_i8_proj_bf16_t128") => {
            "gdn_out_proj (w88 i8 t128)".to_owned()
        }
        (PlanPhase::ExactGdnOutProj, "ferrite_w83_dense_i8_proj_bf16_t128") => {
            "gdn_out_proj (w83 i8 t128)".to_owned()
        }
        (PlanPhase::ExactGdnOutProj, "ferrite_w81_dense_i8_proj_bf16_t64") => {
            "gdn_out_proj (dense i8 t64)".to_owned()
        }
        (PlanPhase::ExactGdnOutProj, "ferrite_dense_i8_proj_bf16_batched_scalar") => {
            "gdn_out_proj (dense i8 scalar)".to_owned()
        }
        (
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt",
        ) => "hc_write+sc (w88 bf16 nt)".to_owned(),
        (
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            "ferrite_w87_hc_write_attn_scale_1cta",
        ) => "hc_write_attn+sc (w87 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            "ferrite_w87_hc_write_bf16_slots_scale_1cta",
        ) => "hc_write+sc (w87 bf16 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta",
        ) => "hc_write+ffn_rmsnorm (w85 1cta)".to_owned(),
        (
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta",
        ) => "hc_write+ffn_rmsnorm (w84 1cta)".to_owned(),
        (PlanPhase::ExactHcWriteAndGroupedRmsnorm, "ferrite_hc_write_and_grouped_rmsnorm") => {
            "hc_write_attn+ffn_rmsnorm".to_owned()
        }
        (PlanPhase::ExactHcWriteAndGroupedRmsnorm, "ferrite_w90_hc_write_bf16_norm_read_fused_64cu") => {
            "hc_write_attn+ffn_norm+read (w90 64cu)".to_owned()
        }
        (PlanPhase::ExactHcWriteAndGroupedRmsnorm, "ferrite_w71_hc_write_bf16_norm_read_fused") => {
            "hc_write_attn+ffn_norm+read (w71)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_w91_router_topk8_wmma_fused_buildgrp") => {
            "router+buildgrp (w91 wmma 32cta)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_w90_router_scores_e32_bf16") => {
            "router_scores_e32 (w90 64cu)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_w90_router_topk8_buildgrp_from_logits") => {
            "router_topk8+buildgrp (w90)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_w83_router_topk8_wmma_t16") => {
            "router (w83 topk8 wmma t16)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_router_topk8_fused_buildgrp") => {
            "router+buildgrp (fused)".to_owned()
        }
        (PlanPhase::ExactRouter, "ferrite_router_topk8_fused") => "router (topk8)".to_owned(),
        (PlanPhase::ExactMoeBuildGroups, "ferrite_w90_router_topk8_buildgrp_from_logits") => {
            "moe_build_groups (w90 from_logits)".to_owned()
        }
        (PlanPhase::ExactMoeBuildGroups, "ferrite_w99_moe_build_groups_m128_atomic") => {
            "moe_build_groups (w99 m128 atomic)".to_owned()
        }
        (PlanPhase::ExactMoeBuildGroups, "ferrite_w83_moe_build_groups_m128_fast") => {
            "moe_build_groups (w83 m128 fast)".to_owned()
        }
        (PlanPhase::ExactMoeBuildGroups, "ferrite_w82_moe_build_groups_m64_fast") => {
            "moe_build_groups (w82 m64 fast)".to_owned()
        }
        (PlanPhase::ExactMoeBuildGroups, "ferrite_w81_moe_build_groups_m16_fast") => {
            "moe_build_groups (m16 fast)".to_owned()
        }
        (PlanPhase::ExactMoeBuildGroups, _) => "moe_build_groups".to_owned(),
        (PlanPhase::ExactMoeGateUp, "ferrite_w88_moe_dotrun_gu_m128_split_bf16") => {
            "moe_gate_up (w88 gu_m128 120v)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w84_moe_dotrun_gu_m128_split_bf16") => {
            "moe_gate_up (w84 gu_m128 split_bf16)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w84_moe_dotrun_gu_m64_split_bf16") => {
            "moe_gate_up (w84 gu_m64 split_bf16)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8") => {
            "moe_fwq (w84 silu+fwht128+i8)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w92_pk_moe_u4_lowt") => {
            "pk_moe_u4_lowt (w92)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_pk_moe_u4_t8") => {
            "pk_moe_u4_t8 (persistent)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w92_moe_dotrun_gate_up") => {
            "moe_gate_up (w92 dotrun)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w83_moe_dotrun_gu_m128") => {
            "moe_gate_up (w83 dotrun gu_m128)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w82_moe_dotrun_gu_m64") => {
            "moe_gate_up (w82 dotrun gu_m64)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w81_moe_dotrun_gu_kw1") => {
            "moe_gate_up (w81 dotrun gu_kw1)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_w65_moe_dotrun_gate_up") => {
            "moe_gate_up (w65 dotrun)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_moe_i8_gate_up_grouped_m128") => {
            "moe_gate_up (i8 wmma m128)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_moe_i8_gate_up_grouped_m64") => {
            "moe_gate_up (i8 wmma m64)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, "ferrite_moe_i8_gate_up_grouped_m16") => {
            "moe_gate_up (i8 wmma m16)".to_owned()
        }
        (PlanPhase::ExactMoeGateUp, _) => "moe_gate_up".to_owned(),
        (PlanPhase::ExactMoeGateUpFwq, "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8") => {
            "moe_fwq (w84 silu+fwht128+i8)".to_owned()
        }
        (PlanPhase::ExactMoeGateUpFwq, _) => "moe_fwq (fwht128 + quant_i8)".to_owned(),
        (PlanPhase::ExactMoeDown, "ferrite_w88_moe_dotrun_dn_m128_bf16_nt") => {
            "moe_down (w88 dn_m128 bf16_nt)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic") => {
            "moe_down (w88 dn_m128 pk_atomic)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w85_moe_dotrun_dn_m128_bf16") => {
            "moe_down (w85 dn_m128 bf16)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w85_moe_dotrun_dn_m64_bf16") => {
            "moe_down (w85 dn_m64 bf16)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w84_moe_dotrun_dn_m128_atomic") => {
            "moe_down (w84 dn_m128 atomic)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w84_moe_dotrun_dn_m64_atomic") => {
            "moe_down (w84 dn_m64 atomic)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w83_moe_dotrun_dn_m128") => {
            "moe_down (w83 dotrun dn_m128)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w82_moe_dotrun_dn_m64") => {
            "moe_down (w82 dotrun dn_m64)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w92_moe_dotrun_down") => {
            "moe_down (w92 dotrun)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_w65_moe_dotrun_down") => {
            "moe_down (w65 dotrun)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_moe_i8_down_grouped_m128_bf16") => {
            "moe_down (i8 wmma m128 bf16)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_moe_i8_down_grouped_m64_bf16") => {
            "moe_down (i8 wmma m64 bf16)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_moe_i8_down_grouped_m128_f32") => {
            "moe_down (i8 wmma m128 f32)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_moe_i8_down_grouped_m64_f32") => {
            "moe_down (i8 wmma m64 f32)".to_owned()
        }
        (PlanPhase::ExactMoeDown, "ferrite_moe_i8_down_grouped_m16_f32") => {
            "moe_down (i8 wmma m16 f32)".to_owned()
        }
        (PlanPhase::ExactMoeDown, _) => "moe_down".to_owned(),
        (PlanPhase::ExactShexpGate, _) => "shexp_gate (sigmoid)".to_owned(),
        (PlanPhase::ExactShexpGateUp, "ferrite_w91_shexp_gate_up_silu_wmma_t16") => {
            "shexp_gate_up (w91 wmma t16)".to_owned()
        }
        (PlanPhase::ExactShexpGateUp, "ferrite_w83_shexp_i8_gate_up_silu_had_t64") => {
            "shexp_gate_up (w83 WMMA t64)".to_owned()
        }
        (PlanPhase::ExactShexpGateUp, "ferrite_shexp_i8_gate_up_silu_had_batched") => {
            "shexp_gate_up (batched WMMA)".to_owned()
        }
        (PlanPhase::ExactShexpGateUp, "ferrite_shexp_i8_gate_up_silu_had_fused") => {
            "shexp_gate_up (fused gate)".to_owned()
        }
        (PlanPhase::ExactShexpGateUp, _) => "shexp_gate_up".to_owned(),
        (PlanPhase::ExactShexpDown, "ferrite_w91_shexp_fwht_down_f32_wmma_t16") => {
            "shexp_down (w91 fwht+wmma t16)".to_owned()
        }
        (PlanPhase::ExactShexpDown, "ferrite_w88_dense_i8_proj_f32_t128") => {
            "shexp_down (w88 i8 f32 t128)".to_owned()
        }
        (PlanPhase::ExactShexpDown, "ferrite_w83_dense_i8_proj_f32_t128") => {
            "shexp_down (w83 i8 f32 t128)".to_owned()
        }
        (PlanPhase::ExactShexpDown, "ferrite_w81_dense_i8_proj_f32_t64") => {
            "shexp_down (dense i8 f32 t64)".to_owned()
        }
        (PlanPhase::ExactShexpDown, "ferrite_dense_i8_proj_f32_batched") => {
            "shexp_down (dense i8 f32)".to_owned()
        }
        (PlanPhase::ExactShexpDown, _) => "shexp_down".to_owned(),
        (PlanPhase::ExactQsaQgProj, "ferrite_w83_trellis_u5_decode_i8") => {
            "qsa_qg_proj: u5_decode_i8 (w83)".to_owned()
        }
        (PlanPhase::ExactQsaQgProj, "ferrite_w88_dense_i8_rowscale_bf16_t128") => {
            "qsa_qg_proj: rowscale_t128 (w88)".to_owned()
        }
        (PlanPhase::ExactQsaQgProj, "ferrite_w83_dense_i8_rowscale_bf16_t128") => {
            "qsa_qg_proj: rowscale_t128 (w83)".to_owned()
        }
        (PlanPhase::ExactQsaQgProj, "ferrite_w81_trellis_u5_wmma_t64") => {
            "qsa_qg_proj (trellis u5 t64)".to_owned()
        }
        (PlanPhase::ExactQsaQgProj, "ferrite_w66_trellis_u5_wmma_t32") => {
            "qsa_qg_proj (w66 trellis u5 t32)".to_owned()
        }
        (PlanPhase::ExactQsaQgProj, "ferrite_w66_trellis_u5_wmma") => {
            "qsa_qg_proj (w66 trellis u5)".to_owned()
        }
        (PlanPhase::ExactQsaKProj, "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16") => {
            "qsa_kv_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactQsaKProj, "ferrite_w90_dense_i8_proj_bf16_wmma_t16") => {
            "qsa_k_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactQsaKProj, "ferrite_w88_dense_i8_proj_bf16_t128") => {
            "qsa_k_proj (w88 i8 t128)".to_owned()
        }
        (PlanPhase::ExactQsaKProj, "ferrite_w81_dense_i8_proj_bf16_t64") => {
            "qsa_k_proj (dense i8 t64)".to_owned()
        }
        (PlanPhase::ExactQsaKProj, "ferrite_dense_i8_proj_bf16_batched_scalar") => {
            "qsa_k_proj (dense i8 scalar)".to_owned()
        }
        (PlanPhase::ExactQsaVProj, "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16") => {
            "qsa_kv_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactQsaVProj, "ferrite_w90_dense_i8_proj_bf16_wmma_t16") => {
            "qsa_v_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactQsaVProj, "ferrite_w88_dense_i8_proj_bf16_t128") => {
            "qsa_v_proj (w88 i8 t128)".to_owned()
        }
        (PlanPhase::ExactQsaVProj, "ferrite_w81_dense_i8_proj_bf16_t64") => {
            "qsa_v_proj (dense i8 t64)".to_owned()
        }
        (PlanPhase::ExactQsaVProj, "ferrite_dense_i8_proj_bf16_batched_scalar") => {
            "qsa_v_proj (dense i8 scalar)".to_owned()
        }
        (PlanPhase::ExactQsaQkNormRopeKv, _) => "qsa_qknorm_rope_kv".to_owned(),
        (PlanPhase::ExactQsaOutProj, "ferrite_w90_dense_i8_proj_bf16_wmma_t16") => {
            "qsa_out_proj (w90 wmma t16)".to_owned()
        }
        (PlanPhase::ExactQsaOutProj, "ferrite_w88_dense_i8_proj_bf16_t128") => {
            "qsa_out_proj (w88 i8 t128)".to_owned()
        }
        (PlanPhase::ExactQsaOutProj, "ferrite_w83_dense_i8_proj_bf16_t128") => {
            "qsa_out_proj (w83 i8 t128)".to_owned()
        }
        (PlanPhase::ExactQsaOutProj, "ferrite_w81_dense_i8_proj_bf16_t64") => {
            "qsa_out_proj (dense i8 t64)".to_owned()
        }
        (PlanPhase::ExactQsaOutProj, "ferrite_dense_i8_proj_bf16_batched_scalar") => {
            "qsa_out_proj (dense i8 scalar)".to_owned()
        }
        (PlanPhase::DflashTapGather, _) => "dflash2_tap_gather".to_owned(),
        (PlanPhase::ExactFinalNorm, "ferrite_w88_hc_pf2_prep_fp8_norm") => {
            "tail_hc_pf2_prep (w88 norm)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w88_hc_down_inj_pf2_bal_folded") => {
            "tail_hc_down_inj (w88 folded)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w87_hc_down_inj_pf2_bal_nonorm") => {
            "tail_hc_down_inj (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm") => {
            "tail_hc_up_mix+i8 (w87 nonorm)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w87_hc_grouped_rmsnorm_scale_only") => {
            "tail_hc_rmsnorm_sc (w87)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w85_hc_pf2_prep_fp8") => {
            "tail_hc_pf2_prep (w85 fp8)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w85_hc_down_inj_pf2_bal") => {
            "tail_hc_down_inj (w85 bal)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w85_hc_down_reduce") => {
            "tail_hc_down_reduce (w85)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w85_hc_up_mix_pf4_quant_i8") => {
            "tail_hc_up_mix+i8 (w85 pf4)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w84_hc_pf2_prep_fp8") => {
            "tail_hc_pf2_prep (w84 fp8)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w84_hc_down_inj_pf2") => {
            "tail_hc_down_inj (w84 pf2)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w84_hc_up_mix_pf3") => {
            "tail_hc_up_mix (w84 pf3)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w84_hc_quant_rows_i8") => {
            "tail_hc_quant_rows (w84 i8)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w90_hc_write_f32_norm_read_fused_64cu") => {
            "tail_hc_write_f32+norm+read (w90 64cu)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, "ferrite_w90_hc_write_bf16_norm_read_fused_64cu") => {
            "tail_hc_write_bf16+norm+read (w90 64cu)".to_owned()
        }
        (PlanPhase::ExactFinalNorm, k) => format!("tail_final_norm ({k})"),
        (PlanPhase::ExactLmHead, "ferrite_lm_head_i8p_screen") => {
            "lm_head (i8p screened)".to_owned()
        }
        (PlanPhase::ExactLmHead, "ferrite_w88_lm_head_reduce_topk64") => {
            "lm_head_reduce_topk64 (w88)".to_owned()
        }
        (PlanPhase::ExactLmHead, "ferrite_w87_lm_head_reduce_argmax") => {
            "lm_head_reduce_argmax (w87)".to_owned()
        }
        (PlanPhase::ExactLmHead, _) => "lm_head".to_owned(),
        _ => format!("{phase:?}"),
    }
}

/// Collect and time all steps matching `phase` in `plan`, partitioning full-plan
/// call counts cleanly across repeated `(phase, kernel)` occurrences (e.g. if an
/// HC kernel appears on both attn and FFN within one layer).
#[allow(clippy::too_many_arguments)]
fn push_plan_phase_steps<F>(
    backend: &mut Gfx1201LiveBackend,
    t_tokens: usize,
    plan: &DecodeGraphPlan,
    phase: PlanPhase,
    cat: Category,
    warm: usize,
    iters: usize,
    count_fn: F,
    seen: &mut HashSet<(PlanPhase, &'static str)>,
    rows: &mut Vec<PhaseRow>,
    accounted_plan_steps: &mut usize,
) where
    F: Fn(PlanPhase, &str) -> usize,
{
    let steps = find_phase_steps(plan, phase);
    let mut occ_seen: HashMap<&'static str, usize> = HashMap::new();
    let mut skip_kernels: HashSet<&'static str> = HashSet::new();
    for &(ord, kernel) in &steps {
        let same_in_plan = steps.iter().filter(|&&(_, k)| k == kernel).count();
        let occ_idx = *occ_seen.get(kernel).unwrap_or(&0);
        occ_seen.insert(kernel, occ_idx + 1);
        if occ_idx == 0 && !seen.insert((phase, kernel)) {
            skip_kernels.insert(kernel);
            continue;
        }
        if skip_kernels.contains(kernel) {
            continue;
        }
        let total_calls = count_fn(phase, kernel);
        let calls = if same_in_plan <= 1 {
            total_calls
        } else {
            total_calls / same_in_plan + usize::from(occ_idx < total_calls % same_in_plan)
        };
        let mut label = label_for_step(phase, kernel);
        if same_in_plan == 2 {
            label = format!("{label} ({})", if occ_idx == 0 { "attn" } else { "ffn" });
        } else if same_in_plan > 2 {
            label = format!("{label} (#{occ_idx})");
        }
        *accounted_plan_steps += calls;
        rows.push(PhaseRow {
            phase: label,
            kernel,
            cat,
            calls,
            us: time_span_with_iters(backend, t_tokens, plan, ord, warm, iters),
        });
    }
}

fn time_span_with_iters(
    backend: &mut Gfx1201LiveBackend,
    t_tokens: usize,
    plan: &DecodeGraphPlan,
    ordinal: usize,
    warm: usize,
    iters: usize,
) -> f64 {
    for _ in 0..warm {
        backend
            .dispatch_exact_plan_span(t_tokens, plan, ordinal, Some(1))
            .expect("warm dispatch");
    }
    backend.sync_stream().expect("warm sync");
    let t0 = Instant::now();
    for _ in 0..iters {
        backend
            .dispatch_exact_plan_span(t_tokens, plan, ordinal, Some(1))
            .expect("timed dispatch");
    }
    backend.sync_stream().expect("timed sync");
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn time_span(
    backend: &mut Gfx1201LiveBackend,
    t_tokens: usize,
    plan: &DecodeGraphPlan,
    ordinal: usize,
) -> f64 {
    time_span_with_iters(backend, t_tokens, plan, ordinal, WARM_PHASE, ITERS_PHASE)
}

#[inline]
fn bkey_parallel_gx(n_tokens: u32) -> u32 {
    let mut gx = n_tokens.div_ceil(4) + 1;
    loop {
        let w = (gx as u64 * 4) % 2048;
        if w != 0 && w <= 2016 {
            break;
        }
        gx += 1;
    }
    gx
}

fn qsa_bucket_for_max_pos(max_pos: u32) -> u32 {
    if max_pos >= 2048 {
        let max_complete = (max_pos + 1) / 4;
        max_complete.div_ceil(4096) * 4096
    } else {
        0
    }
}

/// Sub-phase breakdown of the QSA block indexer + QSA sparse attention on Layer 3.
struct QsaIdxBreakdown {
    qk_proj_kernel: &'static str,
    qk_proj_us: f64,
    bkey_us: f64,
    bkey_gx: u32,
    qnorm_us: f64,
    score_us: f64,
    select_kernel: &'static str,
    select_us: f64,
    select_local_us: Option<f64>,
    select_merge_us: Option<f64>,
    attn_kernel: &'static str,
    attn_only_us: f64,
    splitkv_pair_us: Option<f64>,
    splitkv_combine_us: Option<f64>,
    combined_dispatch_us: f64,
    combined_launches: usize,
    expected_launches: usize,
    score_windows: usize,
    qsa_score_bucket: u32,
}

/// Time every individual QSA indexer sub-kernel on `layer_idx` (layer 3) with the
/// exact launch geometry & arguments from `gfx1201_backend.rs`, then time standalone
/// QSA attention (`qsa_indexer = false`) and cross-check against the combined
/// `ExactQsaAttn` dispatch (`qsa_indexer = true`).
#[allow(clippy::too_many_arguments)]
fn time_qsa_indexer_and_attn(
    backend: &mut Gfx1201LiveBackend,
    cfg: &Qwen4ModelConfig,
    qsa_plan: &DecodeGraphPlan,
    layer_idx: usize,
    t_tokens: usize,
    start_pos: usize,
    warm: usize,
    iters: usize,
) -> Result<QsaIdxBreakdown, String> {
    let qsa_idx = (layer_idx / 4) as u64;
    let max_pos = (start_pos + t_tokens - 1) as u32;
    let bucket = qsa_bucket_for_max_pos(max_pos);
    if bucket == 0 {
        return Err(format!("expected qsa_score_bucket > 0 at pos={start_pos}"));
    }

    // Extract raw device addresses and parameters once (no active borrows across launches).
    let (
        tail_k_dev,
        blk_k_dev,
        qk_dev,
        q_out_dev,
        scores_dev,
        scores_bytes,
        hc_x_dev,
        cos_dev,
        sin_dev,
        pos_dev,
        sel_dev,
        nsel_dev,
        sel_scratch_dev,
        splitkv_scratch_dev,
        q_normed_dev,
        qg_dev,
        k_pages_dev,
        k_scales_dev,
        v_pages_dev,
        v_scales_dev,
        norm_i8_dev,
        norm_scales_dev,
        qsa_qk_w,
        qsa_q_norm_w,
        qsa_k_norm_w,
        max_pages,
    ) = {
        let exact = backend
            .exact_scratch()
            .as_ref()
            .ok_or_else(|| "missing exact_scratch".to_owned())?;
        let bindings = backend
            .bindings()
            .as_ref()
            .ok_or_else(|| "missing bindings".to_owned())?;
        let qsa_w = bindings.layers[layer_idx]
            .qsa
            .ok_or_else(|| format!("layer {layer_idx} has no QSA bindings"))?;
        if qsa_w.qsa_qk == 0 || qsa_w.qsa_q_norm == 0 || qsa_w.qsa_k_norm == 0 {
            return Err(format!("layer {layer_idx} QSA indexer weights unbound"));
        }
        let carved_ns = exact.n_seqs.max(1) as u64;
        let max_pages = exact.qsa_pages.max(1) as u32;
        let slot_idx = qsa_idx * carved_ns; // seq_slot = 0
        let page_layer = (max_pages as u64)
            * (cfg.n_kv_heads as u64)
            * (EXACT_QSA_PAGE_SLOTS as u64)
            * (cfg.head_dim as u64);
        let scale_layer =
            (max_pages as u64) * (cfg.n_kv_heads as u64) * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let arena_base = backend.arena().base_ptr();
        (
            arena_base + exact.qsa_idx_tail_k_all.byte_offset as u64 + slot_idx * (16 * 128 * 2),
            arena_base
                + exact.qsa_idx_blk_k_all.byte_offset as u64
                + slot_idx * (max_pages as u64) * (128 * 2),
            arena_base + exact.qsa_idx_qk_bf16.byte_offset as u64,
            arena_base + exact.qsa_idx_q_bf16.byte_offset as u64,
            arena_base + exact.qsa_idx_scores_f32.byte_offset as u64,
            exact.qsa_idx_scores_f32.byte_len,
            arena_base + exact.hc_x_bf16.byte_offset as u64,
            arena_base + exact.qsa_rope_cos.byte_offset as u64,
            arena_base + exact.qsa_rope_sin.byte_offset as u64,
            arena_base + exact.qsa_positions.byte_offset as u64,
            arena_base + exact.qsa_selected_pages.byte_offset as u64,
            arena_base + exact.qsa_num_sel_pages.byte_offset as u64,
            arena_base + exact.qsa_sel_scratch.byte_offset as u64,
            arena_base + exact.qsa_splitkv_scratch.byte_offset as u64,
            arena_base + exact.qsa_q_normed_bf16.byte_offset as u64,
            arena_base + exact.qkv_bf16.byte_offset as u64,
            arena_base + exact.qsa_k_pages_all.byte_offset as u64 + slot_idx * page_layer,
            arena_base + exact.qsa_k_scales_all.byte_offset as u64 + slot_idx * scale_layer,
            arena_base + exact.qsa_v_pages_all.byte_offset as u64 + slot_idx * page_layer,
            arena_base + exact.qsa_v_scales_all.byte_offset as u64 + slot_idx * scale_layer,
            arena_base + exact.norm_i8.byte_offset as u64,
            arena_base + exact.norm_scales.byte_offset as u64,
            qsa_w.qsa_qk,
            qsa_w.qsa_q_norm,
            qsa_w.qsa_k_norm,
            max_pages,
        )
    };

    let stream = backend.stream_handle();
    let in_dim = cfg.hidden_size as u32;
    let qk_dim = 640u32;
    let rope_theta = cfg.rope_theta;
    let eps = 1e-6f32;
    let score_stride = bucket.min(max_pages).max(1);
    let win_max = (scores_bytes / (score_stride as usize * 4)).clamp(1, t_tokens);
    let tiles = score_stride.div_ceil(16);
    let score_windows = t_tokens.div_ceil(win_max);

    // 1. QSA indexer QK projection (`w83_t64` at T >= 128, `wmma` at T < 128).
    let (qk_proj_kernel, qk_grid) = if t_tokens >= 128 {
        (
            "ferrite_w83_qsa_qk_proj_bf16_wmma_t64",
            [qk_dim.div_ceil(64), (t_tokens as u32).div_ceil(64), 1],
        )
    } else {
        (
            "ferrite_qsa_qk_proj_bf16_wmma",
            [qk_dim.div_ceil(16), (t_tokens as u32).div_ceil(16), 1],
        )
    };
    let qk_proj_us = {
        let f = backend
            .kernels()
            .kernel(qk_proj_kernel)
            .map_err(|e| e.to_string())?;
        let launch_once = || -> Result<(), String> {
            let mut a = KernelArgs::new();
            a.push(hc_x_dev);
            a.push(qsa_qk_w);
            a.push(qk_dev);
            a.push(in_dim);
            a.push(qk_dim);
            a.push(t_tokens as u32);
            launch_kernel(f, qk_grid, [128, 1, 1], 0, stream, &mut a).map_err(|e| e.to_string())
        };
        for _ in 0..warm {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    // 2. ferrite_qsa_index_bkey_update_bf16 (Wave 82 parallel mode for T >= 16)
    let bkey_gx = if t_tokens >= 16 {
        bkey_parallel_gx(t_tokens as u32)
    } else {
        1u32
    };
    let bkey_us = {
        let f = backend
            .kernels()
            .kernel("ferrite_qsa_index_bkey_update_bf16")
            .map_err(|e| e.to_string())?;
        let launch_once = || -> Result<(), String> {
            let mut a = KernelArgs::new();
            a.push(qk_dev);
            a.push(qsa_k_norm_w);
            a.push(cos_dev);
            a.push(sin_dev);
            a.push(pos_dev);
            a.push(tail_k_dev);
            a.push(blk_k_dev);
            a.push(t_tokens as u32);
            a.push(max_pages);
            a.push(rope_theta);
            a.push(eps);
            launch_kernel(f, [bkey_gx, 1, 1], [128, 1, 1], 0, stream, &mut a)
                .map_err(|e| e.to_string())
        };
        for _ in 0..warm {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    // 3. ferrite_qsa_index_qnorm_rope_bf16
    let qnorm_us = {
        let f = backend
            .kernels()
            .kernel("ferrite_qsa_index_qnorm_rope_bf16")
            .map_err(|e| e.to_string())?;
        let launch_once = || -> Result<(), String> {
            let mut a = KernelArgs::new();
            a.push(qk_dev);
            a.push(qsa_q_norm_w);
            a.push(cos_dev);
            a.push(sin_dev);
            a.push(pos_dev);
            a.push(q_out_dev);
            a.push(rope_theta);
            a.push(eps);
            launch_kernel(f, [t_tokens as c_uint, 4, 1], [32, 1, 1], 0, stream, &mut a)
                .map_err(|e| e.to_string())
        };
        for _ in 0..warm {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_once()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    // 4. ferrite_qsa_score_pages_bf16_wmma (all win_max-token windows covering t_tokens)
    let score_us = {
        let f = backend
            .kernels()
            .kernel("ferrite_qsa_score_pages_bf16_wmma")
            .map_err(|e| e.to_string())?;
        let launch_all_windows = || -> Result<(), String> {
            let mut t_off = 0usize;
            while t_off < t_tokens {
                let win_t = (t_tokens - t_off).min(win_max);
                let qt = (win_t as u32).div_ceil(16);
                let tpw = (tiles.saturating_mul(qt).div_ceil(4096)).max(4);
                let gx = tiles.div_ceil(tpw * 4).max(1);
                let q_win = q_out_dev + (t_off as u64) * 512 * 2;
                let pos_win = pos_dev + (t_off as u64) * 4;
                let mut a = KernelArgs::new();
                a.push(q_win);
                a.push(blk_k_dev);
                a.push(pos_win);
                a.push(scores_dev);
                a.push(score_stride);
                a.push(win_t as u32);
                a.push(tpw);
                launch_kernel(f, [gx, qt, 1], [128, 1, 1], 0, stream, &mut a)
                    .map_err(|e| e.to_string())?;
                t_off += win_t;
            }
            Ok(())
        };
        for _ in 0..warm {
            launch_all_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_all_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    // 5. Cross-check combined ExactQsaAttn dispatch (indexer + attn together) first
    //    so we observe the active runtime launch count (e.g. w84 single-kernel
    //    select_top512_1024 vs w83 local+merge, and pair_splitkv vs splitkv4) and
    //    populate `sel_dev`/`nsel_dev` for standalone attention timing.
    let prev_qsa_indexer = backend.qsa_indexer_enabled();
    let ord_attn = find_ordinal(qsa_plan, PlanPhase::ExactQsaAttn, "ferrite_attn_qsa_exact_i8");
    let combined_launches = backend
        .dispatch_exact_plan_span(t_tokens, qsa_plan, ord_attn, Some(1))
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;
    let combined_dispatch_us =
        time_span_with_iters(backend, t_tokens, qsa_plan, ord_attn, warm, iters);

    // 6. Standalone QSA sparse attention (qsa_indexer = false; uses the real scattered
    //    top-512 selected pages just written into sel_dev).
    backend.set_qsa_indexer(false);
    let attn_only_launches = backend
        .dispatch_exact_plan_span(t_tokens, qsa_plan, ord_attn, Some(1))
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;
    let attn_only_us = time_span_with_iters(backend, t_tokens, qsa_plan, ord_attn, warm, iters);
    backend.set_qsa_indexer(prev_qsa_indexer);

    let qsa_select_1024_env = env::var("FERRITE_QSA_SELECT_1024").ok();
    let qsa_split_sel_env = env::var("FERRITE_QSA_SPLIT_SEL").map(|v| v != "0").unwrap_or(true);
    let qsa_pair_splitkv_env = env::var("FERRITE_QSA_PAIR_SPLITKV").map(|v| v != "0").unwrap_or(true);
    let has_select_1024_kernel = backend.kernels().kernel("ferrite_w84_qsa_select_top512_1024").is_ok();
    let actual_idx_launches = combined_launches.saturating_sub(attn_only_launches);

    // 7. Top-512 selector timing matching the active runtime path:
    //    - Wave 84 single-kernel `ferrite_w84_qsa_select_top512_1024` (1 launch/win)
    //    - Wave 83 split-block `local + merge` at T <= 16 && bucket > 2048 (2 launches/win)
    //    - Legacy single-pass `ferrite_qsa_select_top512` (1 launch/win)
    let use_select_1024 = match qsa_select_1024_env.as_deref() {
        Some("1") => has_select_1024_kernel,
        Some("0") => false,
        _ => {
            has_select_1024_kernel
                && (t_tokens > 16
                    || !qsa_split_sel_env
                    || (prev_qsa_indexer && actual_idx_launches == 3 + 2 * score_windows))
        }
    };
    let use_split_select = !use_select_1024 && qsa_split_sel_env && t_tokens <= 16 && bucket > 2048;
    let (select_kernel, select_us, select_local_us, select_merge_us) = if use_split_select {
        const N_CHUNKS: u32 = 8;
        let chunk_ids_dev = sel_scratch_dev;
        let chunk_scores_dev = sel_scratch_dev + 262_144;
        let chunk_counts_dev = sel_scratch_dev + 524_288;
        let f_loc = backend
            .kernels()
            .kernel("ferrite_w83_qsa_select_top512_local")
            .map_err(|e| e.to_string())?;
        let f_mrg = backend
            .kernels()
            .kernel("ferrite_w83_qsa_select_top512_merge")
            .map_err(|e| e.to_string())?;

        let launch_local_windows = || -> Result<(), String> {
            let mut t_off = 0usize;
            while t_off < t_tokens {
                let win_t = (t_tokens - t_off).min(win_max);
                let pos_win = pos_dev + (t_off as u64) * 4;
                let mut a = KernelArgs::new();
                a.push(scores_dev);
                a.push(pos_win);
                a.push(chunk_ids_dev);
                a.push(chunk_scores_dev);
                a.push(chunk_counts_dev);
                a.push(score_stride);
                a.push(N_CHUNKS);
                launch_kernel(
                    f_loc,
                    [N_CHUNKS, win_t as c_uint, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut a,
                )
                .map_err(|e| e.to_string())?;
                t_off += win_t;
            }
            Ok(())
        };
        let launch_merge_windows = || -> Result<(), String> {
            let mut t_off = 0usize;
            while t_off < t_tokens {
                let win_t = (t_tokens - t_off).min(win_max);
                let pos_win = pos_dev + (t_off as u64) * 4;
                let sel_win = sel_dev + (t_off as u64) * 512 * 4;
                let nsel_win = nsel_dev + (t_off as u64) * 4;
                let mut a = KernelArgs::new();
                a.push(chunk_ids_dev);
                a.push(chunk_scores_dev);
                a.push(chunk_counts_dev);
                a.push(pos_win);
                a.push(sel_win);
                a.push(nsel_win);
                a.push(N_CHUNKS);
                launch_kernel(f_mrg, [win_t as c_uint, 1, 1], [256, 1, 1], 0, stream, &mut a)
                    .map_err(|e| e.to_string())?;
                t_off += win_t;
            }
            Ok(())
        };

        for _ in 0..warm {
            launch_local_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_local_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let loc_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..warm {
            launch_merge_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t1 = Instant::now();
        for _ in 0..iters {
            launch_merge_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let mrg_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        ("ferrite_w83_qsa_select_top512_local", loc_us + mrg_us, Some(loc_us), Some(mrg_us))
    } else {
        let (sel_name, sel_block) = if use_select_1024 {
            ("ferrite_w84_qsa_select_top512_1024", [1024, 1, 1])
        } else {
            ("ferrite_qsa_select_top512", [256, 1, 1])
        };
        let f = backend
            .kernels()
            .kernel(sel_name)
            .map_err(|e| e.to_string())?;
        let launch_all_windows = || -> Result<(), String> {
            let mut t_off = 0usize;
            while t_off < t_tokens {
                let win_t = (t_tokens - t_off).min(win_max);
                let pos_win = pos_dev + (t_off as u64) * 4;
                let sel_win = sel_dev + (t_off as u64) * 512 * 4;
                let nsel_win = nsel_dev + (t_off as u64) * 4;
                let mut a = KernelArgs::new();
                a.push(scores_dev);
                a.push(pos_win);
                a.push(sel_win);
                a.push(nsel_win);
                a.push(score_stride);
                launch_kernel(f, [win_t as c_uint, 1, 1], sel_block, 0, stream, &mut a)
                    .map_err(|e| e.to_string())?;
                t_off += win_t;
            }
            Ok(())
        };
        for _ in 0..warm {
            launch_all_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_all_windows()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        (sel_name, us, None, None)
    };

    // At T = 2..=16 with pair_splitkv enabled, also time `pair_splitkv_i8` and `pair_splitkv_combine`.
    let pair_splitkv_active = (2..=16).contains(&t_tokens) && qsa_pair_splitkv_env;
    let (splitkv_pair_us, splitkv_combine_us) = if pair_splitkv_active && attn_only_launches == 2 {
        const N_SPLITS: u32 = 8;
        let o_part_dev = splitkv_scratch_dev;
        let m_part_dev = splitkv_scratch_dev + 2_097_152;
        let l_part_dev = splitkv_scratch_dev + 2_105_344;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let f_skv = backend
            .kernels()
            .kernel("ferrite_w83_attn_qsa_pair_splitkv_i8")
            .map_err(|e| e.to_string())?;
        let f_cmb = backend
            .kernels()
            .kernel("ferrite_w83_attn_qsa_pair_splitkv_combine")
            .map_err(|e| e.to_string())?;

        let launch_skv = || -> Result<(), String> {
            let mut a = KernelArgs::new();
            a.push(q_normed_dev);
            a.push(k_pages_dev);
            a.push(k_scales_dev);
            a.push(v_pages_dev);
            a.push(v_scales_dev);
            a.push(sel_dev);
            a.push(nsel_dev);
            a.push(pos_dev);
            a.push(o_part_dev);
            a.push(m_part_dev);
            a.push(l_part_dev);
            a.push(attn_scale);
            a.push(t_tokens as u32);
            launch_kernel(
                f_skv,
                [
                    cfg.n_kv_heads as c_uint,
                    (t_tokens as c_uint).div_ceil(2),
                    N_SPLITS,
                ],
                [32, 1, 1],
                0,
                stream,
                &mut a,
            )
            .map_err(|e| e.to_string())
        };
        let launch_cmb = || -> Result<(), String> {
            let mut a = KernelArgs::new();
            a.push(o_part_dev);
            a.push(m_part_dev);
            a.push(l_part_dev);
            a.push(qg_dev);
            a.push(norm_i8_dev);
            a.push(norm_scales_dev);
            a.push(N_SPLITS);
            launch_kernel(
                f_cmb,
                [cfg.n_heads as c_uint, t_tokens as c_uint, 1],
                [64, 1, 1],
                0,
                stream,
                &mut a,
            )
            .map_err(|e| e.to_string())
        };

        for _ in 0..warm {
            launch_skv()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_skv()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let skv_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..warm {
            launch_cmb()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let t1 = Instant::now();
        for _ in 0..iters {
            launch_cmb()?;
        }
        backend.sync_stream().map_err(|e| e.to_string())?;
        let cmb_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        (Some(skv_us), Some(cmb_us))
    } else {
        (None, None)
    };

    let has_qsa_lds_kernel = backend.kernels().kernel("ferrite_w88_attn_qsa_pair_i8_lds").is_ok();
    let attn_kernel = if pair_splitkv_active && attn_only_launches == 2 {
        "ferrite_w83_attn_qsa_pair_splitkv_i8"
    } else if backend.qsa_pair_enabled() && t_tokens >= 64 {
        if backend.w88_qsa_lds_enabled() && has_qsa_lds_kernel {
            "ferrite_w88_attn_qsa_pair_i8_lds"
        } else {
            "ferrite_w81_attn_qsa_pair_i8"
        }
    } else if backend.qsa_wmma_enabled() && t_tokens >= 24 {
        "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
    } else if backend.qsa_gqa8_enabled() && t_tokens >= 64 {
        "ferrite_w81_attn_qsa_exact_gqa8_i8"
    } else if backend.qsa_splitkv4_enabled() {
        "ferrite_w79c_attn_qsa_exact_i8_splitkv4"
    } else {
        "ferrite_attn_qsa_exact_i8"
    };

    let select_launches_per_win = if use_split_select { 2 } else { 1 };
    let expected_attn_launches = if pair_splitkv_active { 2 } else { 1 };
    let expected_indexer_launches = if prev_qsa_indexer {
        3 + (1 + select_launches_per_win) * score_windows
    } else {
        0
    };
    let expected_launches = expected_indexer_launches + expected_attn_launches;

    Ok(QsaIdxBreakdown {
        qk_proj_kernel,
        qk_proj_us,
        bkey_us,
        bkey_gx,
        qnorm_us,
        score_us,
        select_kernel,
        select_us,
        select_local_us,
        select_merge_us,
        attn_kernel,
        attn_only_us,
        splitkv_pair_us,
        splitkv_combine_us,
        combined_dispatch_us,
        combined_launches,
        expected_launches,
        score_windows,
        qsa_score_bucket: bucket,
    })
}

// ---------------------------------------------------------------------------
// Section 2: Per-phase breakdown for wide prefill (T = 128, T = 256 @ pos=30000)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn profile_prefill_breakdown(
    tally: &mut Tally,
    backend: &mut Gfx1201LiveBackend,
    cfg: &Qwen4ModelConfig,
    emb_refs: &[&[u16]],
    tok_ids: &[i64],
    t_tokens: usize,
    start_pos: usize,
    measured_no_tail_ms: Option<f64>,
) -> Result<(), String> {
    println!();
    println!(
        "=== SECTION 2 (T = {t_tokens}, pos = {start_pos}): Per-Phase Prefill Breakdown (GDN L2 x30, QSA L3 x10, FFN x40, PLE L1 x1) ==="
    );

    if env::var_os("FERRITE_QSA_INDEXER").is_none() {
        backend.set_qsa_indexer(true);
    }
    if env::var_os("FERRITE_QSA_WMMA").is_none() {
        backend.set_qsa_wmma(true);
    }
    if env::var_os("FERRITE_QSA_GQA8").is_none() {
        backend.set_qsa_gqa8(true);
    }
    if env::var_os("FERRITE_QSA_PAIR").is_none() {
        backend.set_qsa_pair(true);
    }
    if env::var_os("FERRITE_QSA_SPLITKV4").is_none() {
        backend.set_qsa_splitkv4(true);
    }

    // Run one full no-tail chunk at `start_pos` first so `backend.qsa_score_bucket`
    // is set to the exact production bucket (8192 at pos=30000) and GPU clocks are warm.
    let ctrl = StepControlSlot {
        batch_tokens: t_tokens as u32,
        ..StepControlSlot::default()
    };
    backend
        .execute_exact_trunk_prefill_chunk_no_tail(
            ctrl,
            &emb_refs[..t_tokens],
            &tok_ids[..t_tokens],
            start_pos,
            None,
        )
        .map_err(|e| format!("prefill prime T={t_tokens}: {e}"))?;

    // Build plans (plan-derived call counts from full 40-layer no-tail tape,
    // honoring resolved AffineI8Bf16 trunk and per-layer MoE encoding masks).
    let plan_opts = backend.w92_plan_options();
    let mk_range = |ls: usize, le: usize, tail: bool| {
        DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            cfg, t_tokens, ls, le, tail, false, false, false, true, true, false, false, false,
            plan_opts,
        )
    };
    let full_no_tail = mk_range(0, cfg.n_layers, false);
    let prefix_0_2 = mk_range(0, 2, false);
    let l0_plan = mk_range(0, 1, false);
    let ple_plan = mk_range(1, 2, false);
    let gdn2_plan = mk_range(2, 3, false);
    let qsa3_plan = mk_range(3, 4, false);
    let tail_plan = mk_range(1, 1, true);

    // Populate live Layer-2 input activations (fresh embed -> layers 0..2).
    let positions = backend
        .prepare_exact_qsa(t_tokens, start_pos)
        .map_err(|e| e.to_string())?;
    backend
        .inject_token_embeddings_hc_enter_h2d(&emb_refs[..t_tokens])
        .map_err(|e| e.to_string())?;
    backend
        .push_exact_control(ctrl, t_tokens, &positions)
        .map_err(|e| e.to_string())?;
    backend
        .dispatch_exact_plan_span(t_tokens, &prefix_0_2, 0, None)
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;

    let cnt = |p: PlanPhase, k: &str| count_phase_kernel(&full_no_tail, p, k);
    let (warm, iters) = if t_tokens >= 2048 {
        (2usize, 3usize)
    } else if t_tokens >= 1024 {
        (3usize, 10usize)
    } else {
        (WARM_PHASE, ITERS_PHASE)
    };
    let ts = |backend: &mut Gfx1201LiveBackend, plan: &DecodeGraphPlan, ord: usize| {
        time_span_with_iters(backend, t_tokens, plan, ord, warm, iters)
    };
    let mut rows: Vec<PhaseRow> = Vec::new();
    let mut seen: HashSet<(PlanPhase, &'static str)> = HashSet::new();
    let mut accounted_plan_steps = 0usize;

    // --- Layer 2 (GDN + FFN) stepped in natural stream order so every downstream
    //     kernel (especially router -> build_groups -> MoE) reads real diverse data. ---
    for &(phase, cat) in &[
        (PlanPhase::ExactHcWriteF32AndGroupedRmsnorm, Category::Hc),
        (PlanPhase::ExactHcRead, Category::Hc),
        (PlanPhase::ExactGdnInProj, Category::Gdn),
        (PlanPhase::ExactGdnAbProj, Category::Gdn),
        (PlanPhase::ExactGdnConv, Category::Gdn),
        (PlanPhase::ExactGdnRecurrent, Category::Gdn),
        (PlanPhase::ExactGdnNormGate, Category::Gdn),
        (PlanPhase::ExactGdnOutProj, Category::Gdn),
        (PlanPhase::ExactHcWriteResidual, Category::Hc),
        (PlanPhase::ExactHcWriteAndGroupedRmsnorm, Category::Hc),
        (PlanPhase::ExactHcReadFfn, Category::Hc),
        (PlanPhase::ExactRouter, Category::Moe),
        (PlanPhase::ExactMoeBuildGroups, Category::Moe),
        (PlanPhase::ExactMoeGateUp, Category::Moe),
        (PlanPhase::ExactMoeGateUpFwq, Category::Moe),
        (PlanPhase::ExactMoeDown, Category::Moe),
        (PlanPhase::ExactShexpGate, Category::SharedExp),
        (PlanPhase::ExactShexpGateUp, Category::SharedExp),
        (PlanPhase::ExactShexpDown, Category::SharedExp),
        (PlanPhase::ExactHcWriteFfn, Category::Hc),
    ] {
        push_plan_phase_steps(
            backend,
            t_tokens,
            &gdn2_plan,
            phase,
            cat,
            warm,
            iters,
            &cnt,
            &mut seen,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }

    // --- Layer 3 (QSA): prime HC read steps before ExactQsaQgProj so hc_x_bf16 &
    //     norm_i8 hold fresh Layer-3 pre-attention activations, then time every QSA phase. ---
    let qsa_hc_steps = find_phase_step(&qsa3_plan, PlanPhase::ExactQsaQgProj).0;
    backend
        .dispatch_exact_plan_span(t_tokens, &qsa3_plan, 0, Some(qsa_hc_steps))
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;

    for phase in [
        PlanPhase::ExactQsaQgProj,
        PlanPhase::ExactQsaKProj,
        PlanPhase::ExactQsaVProj,
        PlanPhase::ExactQsaQkNormRopeKv,
        PlanPhase::ExactQsaOutProj,
    ] {
        push_plan_phase_steps(
            backend,
            t_tokens,
            &qsa3_plan,
            phase,
            Category::QsaProjKv,
            warm,
            iters,
            &cnt,
            &mut seen,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }
    // Mixed-precision MoE containers may route L0, L2, and L3 through different
    // MoE kernels (AffineI8Bf16 vs TrellisU4); probe L0 and L3 for any unseen variants.
    for extra_plan in [&l0_plan, &qsa3_plan] {
        for phase in [
            PlanPhase::ExactMoeBuildGroups,
            PlanPhase::ExactMoeGateUp,
            PlanPhase::ExactMoeGateUpFwq,
            PlanPhase::ExactMoeDown,
        ] {
            push_plan_phase_steps(
                backend,
                t_tokens,
                extra_plan,
                phase,
                Category::Moe,
                warm,
                iters,
                &cnt,
                &mut seen,
                &mut rows,
                &mut accounted_plan_steps,
            );
        }
    }

    // QSA indexer (5 sub-kernels) + QSA sparse attention (qsa_pair_i8 at T >= 64).
    let (_, qsa_attn_plan_kernel) = find_phase_step(&qsa3_plan, PlanPhase::ExactQsaAttn);
    let c_qsa_attn = cnt(PlanPhase::ExactQsaAttn, qsa_attn_plan_kernel);
    seen.insert((PlanPhase::ExactQsaAttn, qsa_attn_plan_kernel));
    accounted_plan_steps += c_qsa_attn;
    let qsa_bd =
        time_qsa_indexer_and_attn(backend, cfg, &qsa3_plan, 3, t_tokens, start_pos, warm, iters)?;
    if backend.qsa_indexer_enabled() {
        rows.push(PhaseRow {
            phase: if qsa_bd.qk_proj_kernel == "ferrite_w83_qsa_qk_proj_bf16_wmma_t64" {
                "qsa_idx: qk_proj (w83 WMMA t64)".to_owned()
            } else {
                "qsa_idx: qk_proj (WMMA)".to_owned()
            },
            kernel: qsa_bd.qk_proj_kernel,
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.qk_proj_us,
        });
        rows.push(PhaseRow {
            phase: format!("qsa_idx: bkey_update (gx={})", qsa_bd.bkey_gx),
            kernel: "ferrite_qsa_index_bkey_update_bf16",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.bkey_us,
        });
        rows.push(PhaseRow {
            phase: "qsa_idx: qnorm_rope".to_owned(),
            kernel: "ferrite_qsa_index_qnorm_rope_bf16",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.qnorm_us,
        });
        rows.push(PhaseRow {
            phase: format!("qsa_idx: score_pages ({} win)", qsa_bd.score_windows),
            kernel: "ferrite_qsa_score_pages_bf16_wmma",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.score_us,
        });
        rows.push(PhaseRow {
            phase: if qsa_bd.select_kernel == "ferrite_w84_qsa_select_top512_1024" {
                format!("qsa_idx: select_top512_1024 (w84, {} win)", qsa_bd.score_windows)
            } else {
                format!("qsa_idx: select_top512 ({} win)", qsa_bd.score_windows)
            },
            kernel: qsa_bd.select_kernel,
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.select_us,
        });
    }
    rows.push(PhaseRow {
        phase: "qsa_attn (sparse top-512)".to_owned(),
        kernel: qsa_bd.attn_kernel,
        cat: Category::QsaAttn,
        calls: c_qsa_attn,
        us: qsa_bd.attn_only_us,
    });

    // --- Layer 0/1 standalone HC steps not already seen in Layer 2 ---
    for phase in [PlanPhase::ExactHcRead, PlanPhase::ExactHcWriteFfn] {
        push_plan_phase_steps(
            backend,
            t_tokens,
            &l0_plan,
            phase,
            Category::Hc,
            warm,
            iters,
            &cnt,
            &mut seen,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }
    push_plan_phase_steps(
        backend,
        t_tokens,
        &ple_plan,
        PlanPhase::ExactHcRead,
        Category::Hc,
        warm,
        iters,
        &cnt,
        &mut seen,
        &mut rows,
        &mut accounted_plan_steps,
    );

    // --- Layer 1 PLE GPU seam (5 kernels) ---
    let ple_phases: [(&str, PlanPhase); 5] = [
        ("ple_quant", PlanPhase::ExactPleQuant),
        ("ple_key_proj", PlanPhase::ExactPleKeyProj),
        ("ple_value_proj", PlanPhase::ExactPleValueProj),
        ("ple_gate", PlanPhase::ExactPleGate),
        ("ple_conv_inject", PlanPhase::ExactPleConvInject),
    ];
    for (label, phase) in ple_phases {
        let (ord, kernel) = find_phase_step(&ple_plan, phase);
        let c = cnt(phase, kernel);
        seen.insert((phase, kernel));
        accounted_plan_steps += c;
        rows.push(PhaseRow {
            phase: label.to_owned(),
            kernel,
            cat: Category::PleGpu,
            calls: c,
            us: ts(backend, &ple_plan, ord),
        });
    }

    // --- Optional tail reference (not part of no-tail prefill chunk) ---
    let mut tail_rows: Vec<PhaseRow> = Vec::new();
    let lm_steps = find_phase_steps(&tail_plan, PlanPhase::ExactLmHead);
    let mut tail_hc_us = 0.0;
    for step in &tail_plan.steps {
        if step.phase != PlanPhase::ExactLmHead {
            tail_hc_us += ts(backend, &tail_plan, step.ordinal);
        }
    }
    tail_rows.push(PhaseRow {
        phase: "tail: output_hc (write+norm+read)".to_owned(),
        kernel: "output_hc (3 launches)",
        cat: Category::Tail,
        calls: 1,
        us: tail_hc_us,
    });
    for (ord_lm, lm_kernel) in lm_steps {
        let phase_label = if lm_kernel == "ferrite_w88_lm_head_reduce_topk64" {
            "tail: lm_head_reduce_topk64 (w88)".to_owned()
        } else if lm_kernel == "ferrite_w87_lm_head_reduce_argmax" {
            "tail: lm_head_reduce_argmax (w87)".to_owned()
        } else {
            "tail: lm_head".to_owned()
        };
        tail_rows.push(PhaseRow {
            phase: phase_label,
            kernel: lm_kernel,
            cat: Category::Tail,
            calls: 1,
            us: ts(backend, &tail_plan, ord_lm),
        });
    }

    let qsa_idx_sum_us = qsa_bd.qk_proj_us
        + qsa_bd.bkey_us
        + qsa_bd.qnorm_us
        + qsa_bd.score_us
        + qsa_bd.select_us;
    println!(
        "  INFO  QSA L3 indexer+attn cross-check (bucket={}, {} win): idx_sum={qsa_idx_sum_us:.1} us + attn={:.1} us = {:.1} us vs combined dispatch {:.1} us ({}/{} launches)",
        qsa_bd.qsa_score_bucket,
        qsa_bd.score_windows,
        qsa_bd.attn_only_us,
        qsa_idx_sum_us + qsa_bd.attn_only_us,
        qsa_bd.combined_dispatch_us,
        qsa_bd.combined_launches,
        qsa_bd.expected_launches,
    );

    let total_gpu_steps = full_no_tail
        .steps
        .iter()
        .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
        .count();
    tally.check(
        &format!(
            "T={t_tokens} prefill tape coverage: {accounted_plan_steps}/{total_gpu_steps} GPU steps accounted, QSA indexer active ({}/{} launches)",
            qsa_bd.combined_launches, qsa_bd.expected_launches
        ),
        accounted_plan_steps == total_gpu_steps
            && qsa_bd.combined_launches == qsa_bd.expected_launches,
    );

    let projected_ms = print_budget_table(
        &format!("T = {t_tokens} @ pos = {start_pos} 40-layer prefill budget (no-tail)"),
        "chunk",
        &mut rows,
        measured_no_tail_ms,
        &tail_rows,
    );
    let eff_tok_s = if projected_ms > 0.0 {
        t_tokens as f64 * 1000.0 / projected_ms
    } else {
        0.0
    };
    println!(
        "  Projected T={t_tokens} no-tail throughput from isolated sum: {eff_tok_s:.1} tok/s"
    );

    tally.check(
        &format!("T={t_tokens} all {} phases finite & positive", rows.len()),
        rows.iter().all(|r| r.us.is_finite() && r.us > 0.0) && projected_ms > 0.0,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Section 3: Warm T = 8 decode step breakdown @ pos = 52000 (spec_anchor_mode=true)
// ---------------------------------------------------------------------------

fn profile_warm_t8_decode(
    tally: &mut Tally,
    backend: &mut Gfx1201LiveBackend,
    cfg: &Qwen4ModelConfig,
    emb_refs: &[&[u16]],
    tok_ids: &[i64],
) -> Result<(), String> {
    let t = env::var("FERRITE_PROFILE_DECODE_T")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8);
    let start_pos = env::var("FERRITE_PROFILE_DECODE_POS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(POS_DECODE_52K);

    println!();
    println!(
        "=== SECTION 3: Warm T = {t} Decode @ pos = {start_pos} (52K ctx, qsa_indexer=on, splitkv4=on, spec_anchor_mode=on, HIP graph) ==="
    );

    backend
        .enable_dflash2_spec()
        .map_err(|e| format!("enable_dflash2_spec: {e}"))?;
    backend.set_spec_anchor_mode(true);
    if env::var_os("FERRITE_QSA_INDEXER").is_none() {
        backend.set_qsa_indexer(true);
    }
    if env::var_os("FERRITE_QSA_SPLITKV4").is_none() {
        backend.set_qsa_splitkv4(true);
    }
    if env::var_os("FERRITE_QSA_GQA8").is_none() {
        backend.set_qsa_gqa8(true);
    }
    if env::var_os("FERRITE_NO_HIP_GRAPH").is_none() {
        backend.set_exact_hip_graph(true);
    }

    let positions8: Vec<u32> = (0..t).map(|i| (start_pos + i) as u32).collect();
    let ctrl8 = StepControlSlot {
        batch_tokens: t as u32,
        ..StepControlSlot::default()
    };

    // Warmup: call 1 eager, call 2 HIP graph capture + launch, calls 3..4 warm replays.
    for _ in 0..WARM_T8_STEP {
        backend
            .execute_exact_trunk_step_positions(
                ctrl8,
                &emb_refs[..t],
                &tok_ids[..t],
                &positions8,
                None,
            )
            .map_err(|e| format!("T=8 warm step: {e}"))?;
    }

    let hip_replays_before = backend.exact_hip_graph_replays();
    let aql_replays_before = backend.exact_aql_tape_replays();
    let mut step_ms = Vec::with_capacity(ITERS_T8_STEP);
    let t_batch0 = Instant::now();
    for _ in 0..ITERS_T8_STEP {
        let t0 = Instant::now();
        let out = backend
            .execute_exact_trunk_step_positions(
                ctrl8,
                &emb_refs[..t],
                &tok_ids[..t],
                &positions8,
                None,
            )
            .map_err(|e| format!("T=8 timed step: {e}"))?;
        if out.len() != t {
            return Err(format!("expected {t} argmax outputs, got {}", out.len()));
        }
        step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_batch_ms = t_batch0.elapsed().as_secs_f64() * 1000.0;
    let hip_replays_delta = backend.exact_hip_graph_replays() - hip_replays_before;
    let aql_replays_delta = backend.exact_aql_tape_replays() - aql_replays_before;
    let replays_delta = hip_replays_delta + aql_replays_delta;
    let replay_active = backend.exact_hip_graph() || backend.aql_tape_enabled();

    let min_ms = step_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = step_ms.iter().copied().fold(0.0f64, f64::max);
    let mean_ms = total_batch_ms / ITERS_T8_STEP as f64;
    let med_ms = median_f64(&mut step_ms);
    let bucket52 = qsa_bucket_for_max_pos((start_pos + t - 1) as u32);

    println!(
        "  Whole-step T={t} @ pos={start_pos} (qsa_bucket={bucket52}, {ITERS_T8_STEP} timed steps, {replays_delta} replays [hip_graph={hip_replays_delta}, aql_tape={aql_replays_delta}]):"
    );
    println!(
        "    median = {med_ms:.3} ms/step  |  mean = {mean_ms:.3} ms/step  |  min = {min_ms:.3} ms  |  max = {max_ms:.3} ms"
    );
    println!(
        "    ceiling throughput @ 100% draft accept (8 tok/step): {:.1} tok/s  |  @ 5 tok/step: {:.1} tok/s  |  @ 4 tok/step: {:.1} tok/s",
        8000.0 / med_ms,
        5000.0 / med_ms,
        4000.0 / med_ms,
    );
    tally.check(
        &format!(
            "T=8 @ 52K whole-step graph/AQL replayed ({replays_delta}/{ITERS_T8_STEP} replays: hip={hip_replays_delta}, aql={aql_replays_delta}, median {med_ms:.3} ms/step)"
        ),
        (!replay_active || replays_delta == ITERS_T8_STEP as u64)
            && med_ms.is_finite()
            && med_ms > 0.0,
    );

    // ---- Wave 92: T = 8 @ 180K (pos = 180_000, ~45,000 QSA pages) whole-step timing ----
    let exact_qsa_pages = backend.exact_scratch().as_ref().map_or(0, |e| e.qsa_pages);
    let only_s3 = env::var("FERRITE_PROFILE_ONLY_S3").as_deref() == Ok("1");
    if exact_qsa_pages >= 46_080 && !only_s3 {
        let pos_180k = POS_DECODE_180K;
        let positions_180k: Vec<u32> = (0..t).map(|i| (pos_180k + i) as u32).collect();
        for _ in 0..WARM_T8_STEP {
            backend
                .execute_exact_trunk_step_positions(
                    ctrl8,
                    &emb_refs[..t],
                    &tok_ids[..t],
                    &positions_180k,
                    None,
                )
                .map_err(|e| format!("T=8 @ 180K warm step: {e}"))?;
        }
        let hip_before_180k = backend.exact_hip_graph_replays();
        let aql_before_180k = backend.exact_aql_tape_replays();
        let mut step_ms_180k = Vec::with_capacity(ITERS_T8_STEP);
        let t_batch_180k = Instant::now();
        for _ in 0..ITERS_T8_STEP {
            let t0 = Instant::now();
            let out = backend
                .execute_exact_trunk_step_positions(
                    ctrl8,
                    &emb_refs[..t],
                    &tok_ids[..t],
                    &positions_180k,
                    None,
                )
                .map_err(|e| format!("T=8 @ 180K timed step: {e}"))?;
            if out.len() != t {
                return Err(format!("180K: expected {t} argmax outputs, got {}", out.len()));
            }
            step_ms_180k.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let total_batch_ms_180k = t_batch_180k.elapsed().as_secs_f64() * 1000.0;
        let hip_180k = backend.exact_hip_graph_replays() - hip_before_180k;
        let aql_180k = backend.exact_aql_tape_replays() - aql_before_180k;
        let replays_180k = hip_180k + aql_180k;
        let min_180k = step_ms_180k.iter().copied().fold(f64::INFINITY, f64::min);
        let max_180k = step_ms_180k.iter().copied().fold(0.0f64, f64::max);
        let mean_180k = total_batch_ms_180k / ITERS_T8_STEP as f64;
        let med_180k = median_f64(&mut step_ms_180k);
        let bucket_180k = qsa_bucket_for_max_pos((pos_180k + t - 1) as u32);
        println!(
            "  Whole-step T={t} @ pos={pos_180k} (180K / 45K pages, qsa_bucket={bucket_180k}, {ITERS_T8_STEP} timed steps, {replays_180k} replays [hip_graph={hip_180k}, aql_tape={aql_180k}]):"
        );
        println!(
            "    median = {med_180k:.3} ms/step  |  mean = {mean_180k:.3} ms/step  |  min = {min_180k:.3} ms  |  max = {max_180k:.3} ms"
        );
        println!(
            "    ceiling throughput @ 100% draft accept (8 tok/step): {:.1} tok/s  |  @ 5 tok/step: {:.1} tok/s  |  @ 4 tok/step: {:.1} tok/s",
            8000.0 / med_180k,
            5000.0 / med_180k,
            4000.0 / med_180k,
        );
        tally.check(
            &format!(
                "T=8 @ 180K whole-step graph/AQL replayed ({replays_180k}/{ITERS_T8_STEP} replays: hip={hip_180k}, aql={aql_180k}, median {med_180k:.3} ms/step)"
            ),
            (!replay_active || replays_180k == ITERS_T8_STEP as u64)
                && med_180k.is_finite()
                && med_180k > 0.0,
        );
    } else {
        println!(
            "  SKIP  T=8 @ 180K (exact.qsa_pages={exact_qsa_pages} < 46080; set FERRITE_MAX_CONTEXT=184320 to measure)"
        );
    }

    // ---- Per-phase breakdown of the T=8 spec-anchor tape @ pos = 52000 ----
    let pk_moe = backend.pk_moe_enabled();
    let plan_opts8 = backend.w92_plan_options();
    let mk_spec = |ls: usize, le: usize, tail: bool| {
        DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            cfg, t, ls, le, tail, true, true, pk_moe, true, true, false, false, false, plan_opts8,
        )
    };
    let full8 = mk_spec(0, cfg.n_layers, true);
    let prefix_0_2 = mk_spec(0, 2, false);
    let l0_8 = mk_spec(0, 1, false);
    let ple_8 = mk_spec(1, 2, false);
    let gdn2_8 = mk_spec(2, 3, false);
    let qsa3_8 = mk_spec(3, 4, false);
    let tap20_8 = mk_spec(20, 21, false);
    let tail_8 = mk_spec(1, 1, true);

    // Prime live Layer-2 input activations at pos = 52000.
    let positions = backend
        .prepare_exact_qsa(t, start_pos)
        .map_err(|e| e.to_string())?;
    backend
        .inject_token_embeddings_hc_enter_h2d(&emb_refs[..t])
        .map_err(|e| e.to_string())?;
    backend
        .push_exact_control(ctrl8, t, &positions)
        .map_err(|e| e.to_string())?;
    backend
        .dispatch_exact_plan_span(t, &prefix_0_2, 0, None)
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;

    let cnt_trunk = |p: PlanPhase, k: &str| -> usize {
        full8
            .steps
            .iter()
            .filter(|s| s.layer.is_some() && s.phase == p && s.kernel == k)
            .count()
    };
    let cnt_tail = |p: PlanPhase, k: &str| -> usize {
        full8
            .steps
            .iter()
            .filter(|s| s.layer.is_none() && s.phase == p && s.kernel == k)
            .count()
    };
    let mut rows: Vec<PhaseRow> = Vec::new();
    let mut seen_trunk: HashSet<(PlanPhase, &'static str)> = HashSet::new();
    let mut accounted_plan_steps = 0usize;

    // Layer 2 (GDN + FFN) in stream order (plan-driven so w71/w83/w84/pk_moe variants
    // are all discovered and accounted cleanly).
    for &(phase, cat) in &[
        (PlanPhase::ExactHcWriteF32AndGroupedRmsnorm, Category::Hc),
        (PlanPhase::ExactHcRead, Category::Hc),
        (PlanPhase::ExactGdnInProj, Category::Gdn),
        (PlanPhase::ExactGdnAbProj, Category::Gdn),
        (PlanPhase::ExactGdnConv, Category::Gdn),
        (PlanPhase::ExactGdnRecurrent, Category::Gdn),
        (PlanPhase::ExactGdnNormGate, Category::Gdn),
        (PlanPhase::ExactGdnOutProj, Category::Gdn),
        (PlanPhase::ExactHcWriteResidual, Category::Hc),
        (PlanPhase::ExactHcWriteAndGroupedRmsnorm, Category::Hc),
        (PlanPhase::ExactHcReadFfn, Category::Hc),
        (PlanPhase::ExactRouter, Category::Moe),
        (PlanPhase::ExactMoeBuildGroups, Category::Moe),
        (PlanPhase::ExactMoeGateUp, Category::Moe),
        (PlanPhase::ExactMoeGateUpFwq, Category::Moe),
        (PlanPhase::ExactMoeDown, Category::Moe),
        (PlanPhase::ExactShexpGate, Category::SharedExp),
        (PlanPhase::ExactShexpGateUp, Category::SharedExp),
        (PlanPhase::ExactShexpDown, Category::SharedExp),
    ] {
        push_plan_phase_steps(
            backend,
            t,
            &gdn2_8,
            phase,
            cat,
            WARM_PHASE,
            ITERS_PHASE,
            &cnt_trunk,
            &mut seen_trunk,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }

    // Layer 3 (QSA): prime HC read steps before ExactQsaQgProj to populate
    // hc_x_bf16 & norm_i8 for Layer 3.
    let qsa_hc_steps = find_phase_step(&qsa3_8, PlanPhase::ExactQsaQgProj).0;
    backend
        .dispatch_exact_plan_span(t, &qsa3_8, 0, Some(qsa_hc_steps))
        .map_err(|e| e.to_string())?;
    backend.sync_stream().map_err(|e| e.to_string())?;

    for phase in [
        PlanPhase::ExactQsaQgProj,
        PlanPhase::ExactQsaKProj,
        PlanPhase::ExactQsaVProj,
        PlanPhase::ExactQsaQkNormRopeKv,
    ] {
        push_plan_phase_steps(
            backend,
            t,
            &qsa3_8,
            phase,
            Category::QsaProjKv,
            WARM_PHASE,
            ITERS_PHASE,
            &cnt_trunk,
            &mut seen_trunk,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }
    for extra_plan in [&l0_8, &qsa3_8] {
        for phase in [
            PlanPhase::ExactMoeBuildGroups,
            PlanPhase::ExactMoeGateUp,
            PlanPhase::ExactMoeGateUpFwq,
            PlanPhase::ExactMoeDown,
        ] {
            push_plan_phase_steps(
                backend,
                t,
                extra_plan,
                phase,
                Category::Moe,
                WARM_PHASE,
                ITERS_PHASE,
                &cnt_trunk,
                &mut seen_trunk,
                &mut rows,
                &mut accounted_plan_steps,
            );
        }
    }

    // QSA indexer + QSA sparse attention (w84 select_1024 or w83 split_sel + pair_splitkv/splitkv4 @ T=8).
    let (_, qsa_attn_plan_kernel) = find_phase_step(&qsa3_8, PlanPhase::ExactQsaAttn);
    let c_qsa_attn = cnt_trunk(PlanPhase::ExactQsaAttn, qsa_attn_plan_kernel);
    seen_trunk.insert((PlanPhase::ExactQsaAttn, qsa_attn_plan_kernel));
    accounted_plan_steps += c_qsa_attn;
    let qsa_bd = time_qsa_indexer_and_attn(
        backend,
        cfg,
        &qsa3_8,
        3,
        t,
        start_pos,
        WARM_PHASE,
        ITERS_PHASE,
    )?;
    if backend.qsa_indexer_enabled() {
        rows.push(PhaseRow {
            phase: if qsa_bd.qk_proj_kernel == "ferrite_w83_qsa_qk_proj_bf16_wmma_t64" {
                "qsa_idx: qk_proj (w83 WMMA t64)".to_owned()
            } else {
                "qsa_idx: qk_proj (WMMA)".to_owned()
            },
            kernel: qsa_bd.qk_proj_kernel,
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.qk_proj_us,
        });
        rows.push(PhaseRow {
            phase: "qsa_idx: bkey_update".to_owned(),
            kernel: "ferrite_qsa_index_bkey_update_bf16",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.bkey_us,
        });
        rows.push(PhaseRow {
            phase: "qsa_idx: qnorm_rope".to_owned(),
            kernel: "ferrite_qsa_index_qnorm_rope_bf16",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.qnorm_us,
        });
        rows.push(PhaseRow {
            phase: "qsa_idx: score_pages (52K WMMA)".to_owned(),
            kernel: "ferrite_qsa_score_pages_bf16_wmma",
            cat: Category::QsaIndexer,
            calls: c_qsa_attn,
            us: qsa_bd.score_us,
        });
        if qsa_bd.select_kernel == "ferrite_w84_qsa_select_top512_1024" {
            rows.push(PhaseRow {
                phase: "qsa_idx: select_top512_1024 (w84 52K)".to_owned(),
                kernel: "ferrite_w84_qsa_select_top512_1024",
                cat: Category::QsaIndexer,
                calls: c_qsa_attn,
                us: qsa_bd.select_us,
            });
        } else if let (Some(loc_us), Some(mrg_us)) = (qsa_bd.select_local_us, qsa_bd.select_merge_us)
        {
            rows.push(PhaseRow {
                phase: "qsa_idx: select_local (w83 52K)".to_owned(),
                kernel: "ferrite_w83_qsa_select_top512_local",
                cat: Category::QsaIndexer,
                calls: c_qsa_attn,
                us: loc_us,
            });
            rows.push(PhaseRow {
                phase: "qsa_idx: select_merge (w83 52K)".to_owned(),
                kernel: "ferrite_w83_qsa_select_top512_merge",
                cat: Category::QsaIndexer,
                calls: c_qsa_attn,
                us: mrg_us,
            });
        } else {
            rows.push(PhaseRow {
                phase: "qsa_idx: select_top512 (52K)".to_owned(),
                kernel: "ferrite_qsa_select_top512",
                cat: Category::QsaIndexer,
                calls: c_qsa_attn,
                us: qsa_bd.select_us,
            });
        }
    }
    if let (Some(pair_us), Some(cmb_us)) = (qsa_bd.splitkv_pair_us, qsa_bd.splitkv_combine_us) {
        rows.push(PhaseRow {
            phase: "qsa_attn: pair_splitkv_i8 (w83)".to_owned(),
            kernel: "ferrite_w83_attn_qsa_pair_splitkv_i8",
            cat: Category::QsaAttn,
            calls: c_qsa_attn,
            us: pair_us,
        });
        rows.push(PhaseRow {
            phase: "qsa_attn: pair_splitkv_combine (w83)".to_owned(),
            kernel: "ferrite_w83_attn_qsa_pair_splitkv_combine",
            cat: Category::QsaAttn,
            calls: c_qsa_attn,
            us: cmb_us,
        });
    } else {
        rows.push(PhaseRow {
            phase: "qsa_attn (sparse top-512)".to_owned(),
            kernel: qsa_bd.attn_kernel,
            cat: Category::QsaAttn,
            calls: c_qsa_attn,
            us: qsa_bd.attn_only_us,
        });
    }

    push_plan_phase_steps(
        backend,
        t,
        &qsa3_8,
        PlanPhase::ExactQsaOutProj,
        Category::QsaProjKv,
        WARM_PHASE,
        ITERS_PHASE,
        &cnt_trunk,
        &mut seen_trunk,
        &mut rows,
        &mut accounted_plan_steps,
    );

    // Standalone L0/L1 HC launches not already seen in gdn2_8 (rmsnorm x2, w56 read x2, f32 write x1).
    for phase in [PlanPhase::ExactHcRead, PlanPhase::ExactHcWriteFfn] {
        push_plan_phase_steps(
            backend,
            t,
            &l0_8,
            phase,
            Category::Hc,
            WARM_PHASE,
            ITERS_PHASE,
            &cnt_trunk,
            &mut seen_trunk,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }
    push_plan_phase_steps(
        backend,
        t,
        &ple_8,
        PlanPhase::ExactHcRead,
        Category::Hc,
        WARM_PHASE,
        ITERS_PHASE,
        &cnt_trunk,
        &mut seen_trunk,
        &mut rows,
        &mut accounted_plan_steps,
    );

    // DFlash2 tap gather (5 tap layers: 20, 24, 28, 32, 36).
    push_plan_phase_steps(
        backend,
        t,
        &tap20_8,
        PlanPhase::DflashTapGather,
        Category::DflashTap,
        WARM_PHASE,
        ITERS_PHASE,
        &cnt_trunk,
        &mut seen_trunk,
        &mut rows,
        &mut accounted_plan_steps,
    );

    // PLE GPU seam (5 kernels on Layer 1).
    let ple_phases: [(&str, PlanPhase); 5] = [
        ("ple_quant", PlanPhase::ExactPleQuant),
        ("ple_key_proj", PlanPhase::ExactPleKeyProj),
        ("ple_value_proj", PlanPhase::ExactPleValueProj),
        ("ple_gate", PlanPhase::ExactPleGate),
        ("ple_conv_inject", PlanPhase::ExactPleConvInject),
    ];
    for (label, phase) in ple_phases {
        let (ord, kernel) = find_phase_step(&ple_8, phase);
        let c = cnt_trunk(phase, kernel);
        seen_trunk.insert((phase, kernel));
        accounted_plan_steps += c;
        rows.push(PhaseRow {
            phase: label.to_owned(),
            kernel,
            cat: Category::PleGpu,
            calls: c,
            us: time_span(backend, t, &ple_8, ord),
        });
    }

    // Tail (layer = None): output_hc + optional final norm + LM head.
    let mut seen_tail: HashSet<(PlanPhase, &'static str)> = HashSet::new();
    let tail_phases: Vec<PlanPhase> = tail_8
        .steps
        .iter()
        .filter(|s| s.layer.is_none())
        .map(|s| s.phase)
        .collect();
    for phase in tail_phases {
        push_plan_phase_steps(
            backend,
            t,
            &tail_8,
            phase,
            Category::Tail,
            WARM_PHASE,
            ITERS_PHASE,
            &cnt_tail,
            &mut seen_tail,
            &mut rows,
            &mut accounted_plan_steps,
        );
    }

    let qsa_idx_sum_us = qsa_bd.qk_proj_us
        + qsa_bd.bkey_us
        + qsa_bd.qnorm_us
        + qsa_bd.score_us
        + qsa_bd.select_us;
    println!(
        "  INFO  QSA L3 @ 52K cross-check (bucket={}, {} win): idx_sum={qsa_idx_sum_us:.1} us + attn={:.1} us = {:.1} us vs combined dispatch {:.1} us ({}/{} launches)",
        qsa_bd.qsa_score_bucket,
        qsa_bd.score_windows,
        qsa_bd.attn_only_us,
        qsa_idx_sum_us + qsa_bd.attn_only_us,
        qsa_bd.combined_dispatch_us,
        qsa_bd.combined_launches,
        qsa_bd.expected_launches,
    );

    let total_gpu_steps = full8
        .steps
        .iter()
        .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
        .count();
    tally.check(
        &format!(
            "T=8 @ 52K tape coverage: {accounted_plan_steps}/{total_gpu_steps} GPU steps accounted, QSA indexer active ({}/{} launches)",
            qsa_bd.combined_launches, qsa_bd.expected_launches
        ),
        accounted_plan_steps == total_gpu_steps
            && qsa_bd.combined_launches == qsa_bd.expected_launches,
    );

    let projected_ms = print_budget_table(
        "T = 8 @ pos = 52000 warm spec-verify 40-layer budget",
        "step",
        &mut rows,
        Some(med_ms),
        &[],
    );
    tally.check(
        &format!(
            "T=8 @ 52K all {} phases finite & positive (projected {projected_ms:.3} ms vs whole {med_ms:.3} ms)",
            rows.len()
        ),
        rows.iter().all(|r| r.us.is_finite() && r.us > 0.0) && projected_ms > 0.0,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Section 4: Prewarmed Spec-Verify Width Sweep (T = 4..=8) + FERRITE_LM_HEAD_SCREENED A/B
// ---------------------------------------------------------------------------

fn profile_section4_spec_sweep(
    tally: &mut Tally,
    backend: &mut Gfx1201LiveBackend,
    emb_refs: &[&[u16]],
    tok_ids: &[i64],
) -> Result<(), String> {
    println!();
    println!(
        "=== SECTION 4: Prewarmed Spec-Verify Width Sweep (T = 4..=8 @ pos=0 & pos=52000) + FERRITE_LM_HEAD_SCREENED A/B ==="
    );

    backend
        .enable_dflash2_spec()
        .map_err(|e| format!("enable_dflash2_spec: {e}"))?;
    backend.set_spec_anchor_mode(true);
    if env::var_os("FERRITE_QSA_INDEXER").is_none() {
        backend.set_qsa_indexer(true);
    }
    if env::var_os("FERRITE_QSA_SPLITKV4").is_none() {
        backend.set_qsa_splitkv4(true);
    }
    if env::var_os("FERRITE_QSA_GQA8").is_none() {
        backend.set_qsa_gqa8(true);
    }
    if env::var_os("FERRITE_NO_HIP_GRAPH").is_none() {
        backend.set_exact_hip_graph(true);
    }
    backend.set_lm_topk_gpu(false);
    backend.set_lm_head_screened(false);

    let widths = [4usize, 5, 6, 7, 8];
    let positions_for_buckets = [POS_SHORT, POS_DECODE_52K];

    let pw_t0 = Instant::now();
    let n_prewarmed = backend
        .prewarm_spec_verify_graphs(&widths, &positions_for_buckets)
        .map_err(|e| format!("prewarm_spec_verify_graphs: {e}"))?;
    let pw_ms = pw_t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Prewarmed {n_prewarmed} spec-verify HIP graphs for widths={widths:?} @ pos={positions_for_buckets:?} in {pw_ms:.1} ms"
    );

    println!(
        "  {:>9} {:>4} {:>7} {:>11} {:>11} {:>11} {:>11} {:>18}",
        "start_pos", "T", "bucket", "med ms", "mean ms", "min ms", "100% tok/s", "replays (hip+aql)"
    );
    println!("  {}", "-".repeat(89));

    let mut base_t8_med: HashMap<usize, f64> = HashMap::new();
    let mut sweep_ok = true;
    let replay_active = backend.exact_hip_graph() || backend.aql_tape_enabled();

    for &start_pos in &positions_for_buckets {
        for &t in &widths {
            let positions: Vec<u32> = (0..t).map(|i| (start_pos + i) as u32).collect();
            let ctrl = StepControlSlot {
                batch_tokens: t as u32,
                ..StepControlSlot::default()
            };
            // Brief warm replay pass (graphs are already prewarmed).
            for _ in 0..2 {
                backend
                    .execute_exact_trunk_step_positions(
                        ctrl,
                        &emb_refs[..t],
                        &tok_ids[..t],
                        &positions,
                        None,
                    )
                    .map_err(|e| format!("sec4 warm pos={start_pos} T={t}: {e}"))?;
            }

            let hip_replays_before = backend.exact_hip_graph_replays();
            let aql_replays_before = backend.exact_aql_tape_replays();
            let mut step_ms = Vec::with_capacity(ITERS_T8_STEP);
            let t_batch0 = Instant::now();
            for _ in 0..ITERS_T8_STEP {
                let t0 = Instant::now();
                let out = backend
                    .execute_exact_trunk_step_positions(
                        ctrl,
                        &emb_refs[..t],
                        &tok_ids[..t],
                        &positions,
                        None,
                    )
                    .map_err(|e| format!("sec4 timed pos={start_pos} T={t}: {e}"))?;
                if out.len() != t {
                    return Err(format!("sec4 pos={start_pos} T={t}: expected {t} outputs, got {}", out.len()));
                }
                step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let mean_ms = t_batch0.elapsed().as_secs_f64() * 1000.0 / ITERS_T8_STEP as f64;
            let hip_replays = backend.exact_hip_graph_replays() - hip_replays_before;
            let aql_replays = backend.exact_aql_tape_replays() - aql_replays_before;
            let replays = hip_replays + aql_replays;
            let min_ms = step_ms.iter().copied().fold(f64::INFINITY, f64::min);
            let med_ms = median_f64(&mut step_ms);
            let bucket = qsa_bucket_for_max_pos((start_pos + t - 1) as u32);
            let tok_s = t as f64 * 1000.0 / med_ms;

            if (replay_active && replays != ITERS_T8_STEP as u64)
                || !med_ms.is_finite()
                || med_ms <= 0.0
            {
                sweep_ok = false;
            }
            if t == 8 {
                base_t8_med.insert(start_pos, med_ms);
            }
            println!(
                "  {:>9} {:>4} {:>7} {:>11.3} {:>11.3} {:>11.3} {:>11.1} {:>4}/{:<2} ({:>2}+{:>2})",
                start_pos, t, bucket, med_ms, mean_ms, min_ms, tok_s, replays, ITERS_T8_STEP, hip_replays, aql_replays
            );
        }
    }
    tally.check(
        &format!(
            "Section 4 prewarmed T=4..=8 width sweep @ Short & 52K ({ITERS_T8_STEP}/{ITERS_T8_STEP} graph/AQL replays each)"
        ),
        sweep_ok,
    );

    // ---- Live Real-Weight A/B: lm_head_screened = false vs true at T = 8 ----
    println!();
    println!(
        "  --- FERRITE_LM_HEAD_SCREENED Live Real-Weight A/B (T = 8, greedy: i8p_screen+exact+w87_argmax vs batched_scalar+w87_argmax) ---"
    );
    println!(
        "  {:>9} {:>12} {:>12} {:>10} {:>8} {:>10} {:>16}",
        "start_pos", "scalar(ms)", "screen(ms)", "delta(us)", "speedup", "argmax_ok", "replays (h+a)"
    );
    println!("  {}", "-".repeat(86));

    let mut ab_ok = true;
    for &start_pos in &positions_for_buckets {
        let t = 8usize;
        let positions: Vec<u32> = (0..t).map(|i| (start_pos + i) as u32).collect();
        let ctrl = StepControlSlot {
            batch_tokens: t as u32,
            ..StepControlSlot::default()
        };
        backend.set_lm_head_screened(true);
        // Warmup (call 1 eager, call 2 capture, calls 3..4 replay).
        for _ in 0..WARM_T8_STEP {
            backend
                .execute_exact_trunk_step_positions(
                    ctrl,
                    &emb_refs[..t],
                    &tok_ids[..t],
                    &positions,
                    None,
                )
                .map_err(|e| format!("sec4 screened warm pos={start_pos}: {e}"))?;
        }
        let hip_replays_before = backend.exact_hip_graph_replays();
        let aql_replays_before = backend.exact_aql_tape_replays();
        let mut step_ms = Vec::with_capacity(ITERS_T8_STEP);
        for _ in 0..ITERS_T8_STEP {
            let t0 = Instant::now();
            let out = backend
                .execute_exact_trunk_step_positions(
                    ctrl,
                    &emb_refs[..t],
                    &tok_ids[..t],
                    &positions,
                    None,
                )
                .map_err(|e| format!("sec4 screened timed pos={start_pos}: {e}"))?;
            if out.len() != t {
                return Err(format!("sec4 screened pos={start_pos}: expected {t} outputs, got {}", out.len()));
            }
            step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let hip_replays = backend.exact_hip_graph_replays() - hip_replays_before;
        let aql_replays = backend.exact_aql_tape_replays() - aql_replays_before;
        let replays = hip_replays + aql_replays;
        let screen_ms = median_f64(&mut step_ms);
        let scalar_ms = base_t8_med[&start_pos];
        let delta_us = (scalar_ms - screen_ms) * 1000.0;
        let speedup = scalar_ms / screen_ms;

        // Identical-input parity check: reset recurrent planes before each mode so
        // both scalar and screened see identical trunk activations entering LM head.
        backend
            .reset_all_decode_state(1)
            .map_err(|e| format!("sec4 reset for scalar parity: {e}"))?;
        backend.set_lm_head_screened(false);
        let ref_out = backend
            .execute_exact_trunk_step_positions(
                ctrl,
                &emb_refs[..t],
                &tok_ids[..t],
                &positions,
                None,
            )
            .map_err(|e| format!("sec4 scalar parity pos={start_pos}: {e}"))?;

        backend
            .reset_all_decode_state(1)
            .map_err(|e| format!("sec4 reset for screened parity: {e}"))?;
        backend.set_lm_head_screened(true);
        let scr_out = backend
            .execute_exact_trunk_step_positions(
                ctrl,
                &emb_refs[..t],
                &tok_ids[..t],
                &positions,
                None,
            )
            .map_err(|e| format!("sec4 screened parity pos={start_pos}: {e}"))?;

        let matches = ref_out
            .iter()
            .zip(scr_out.iter())
            .filter(|(a, b)| a == b)
            .count();
        if (replay_active && replays != ITERS_T8_STEP as u64)
            || matches != t
            || !screen_ms.is_finite()
        {
            ab_ok = false;
        }
        println!(
            "  {:>9} {:>12.3} {:>12.3} {:>+10.1} {:>7.3}x {:>7}/{:<2} {:>4}/{:<2} ({:>2}+{:>2})",
            start_pos, scalar_ms, screen_ms, delta_us, speedup, matches, t, replays, ITERS_T8_STEP, hip_replays, aql_replays
        );
    }
    backend.set_lm_head_screened(false);

    tally.check(
        "Section 4 FERRITE_LM_HEAD_SCREENED real-weight A/B at T=8 (8/8 argmax match, 20/20 replays)",
        ab_ok,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    // Default to FERRITE_MAX_CONTEXT=65536 (16,384 QSA pages = 64K ctx) if unset, so
    // the profiler carves a compact KV pool that runs fast and covers 30K & 52K ctx.
    let ctx_was_set = env::var_os("FERRITE_MAX_CONTEXT").is_some();
    if !ctx_was_set {
        // SAFETY: invoked at single-threaded startup before any threads or HIP init.
        unsafe {
            env::set_var("FERRITE_MAX_CONTEXT", DEFAULT_MAX_CONTEXT);
        }
    }

    let args: Vec<String> = env::args().skip(1).collect();
    let Some(model_path) = args
        .windows(2)
        .find(|w| w[0] == "--model")
        .map(|w| w[1].clone())
        .or_else(|| env::var("FERRITE_MODEL_PATH").ok().filter(|s| !s.is_empty()))
    else {
        eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
        return ExitCode::FAILURE;
    };

    println!("=== ferrite Wave 81/82/83 GPU Prefill & Warm 52K Decode Phase Profiler (live R9700) ===");
    let mut tally = Tally::default();

    // ---- ADR 0004 Gate 1: FERRITE_REQUIRE_GPU=1 ----
    let require_gpu = env::var("FERRITE_REQUIRE_GPU").map(|v| v == "1").unwrap_or(false);
    if !require_gpu {
        tally.fail("FERRITE_REQUIRE_GPU=1 is required (ADR 0004 fail-closed gate)");
        return tally.finish();
    }
    tally.check("ADR 0004 gate: FERRITE_REQUIRE_GPU=1", true);

    // ---- ADR 0004 Gate 2: exclusive flock /tmp/ferrite-gfx1201.lock ----
    let _gpu_lock = match acquire_gpu_lock() {
        Ok(lock) => {
            tally.check(&format!("ADR 0004 gate: flock {LOCK_PATH} acquired"), true);
            lock
        }
        Err(e) => {
            tally.fail(&e);
            return tally.finish();
        }
    };

    // ---- Validate FERRITE_MAX_CONTEXT covers pos = 52000 + 8 ----
    let qsa_pages = qsa_pages_from_env();
    let max_ctx_tokens = qsa_pages * EXACT_QSA_PAGE_SLOTS;
    if max_ctx_tokens < POS_DECODE_52K + 8 {
        tally.fail(&format!(
            "FERRITE_MAX_CONTEXT={max_ctx_tokens} ({qsa_pages} pages) is too small for Section 3 pos={POS_DECODE_52K} (need >= {})",
            POS_DECODE_52K + 8
        ));
        return tally.finish();
    }
    println!(
        "        FERRITE_MAX_CONTEXT = {max_ctx_tokens} tokens ({qsa_pages} QSA pages, {})",
        if ctx_was_set { "from env" } else { "defaulted" }
    );

    // ---- ADR 0004 Gate 3: HipRuntime + gfx1201 device selection ----
    let rt = match HipRuntime::load() {
        Ok(rt) => Arc::new(rt),
        Err(e) => {
            tally.fail(&format!("HipRuntime::load: {e}"));
            return tally.finish();
        }
    };
    let dev = match select_gfx1201_device(&rt) {
        Ok(d) => d,
        Err(e) => {
            tally.fail(&format!("select_gfx1201_device: {e}"));
            return tally.finish();
        }
    };
    let arch = dev.props.gcn_arch_name();
    tally.check(
        &format!(
            "gfx1201 selected: {} ({arch}, {:.2} GiB VRAM)",
            dev.props.device_name(),
            dev.props.total_global_mem as f64 / GIB as f64
        ),
        is_gfx1201_arch(&arch),
    );
    if tally.failed > 0 {
        return tally.finish();
    }

    // ---- Open .rad + load kernels + build full 40-layer upload plan ----
    let rad = match RadContainer::open(&model_path) {
        Ok(r) => r,
        Err(e) => {
            tally.fail(&format!("RadContainer::open({model_path}): {e}"));
            return tally.finish();
        }
    };
    let cfg = Qwen4ModelConfig::from_rad(&rad);
    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            tally.fail(&format!("LoadedKernelTable::load: {e}"));
            return tally.finish();
        }
    };
    let plan = match WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes) {
        Ok(p) => p,
        Err(e) => {
            tally.fail(&format!("WeightUploadPlan::build: {e}"));
            return tally.finish();
        }
    };
    let (_dev_entries, dev_total) = match compute_device_layout(&rad, &plan) {
        Ok(v) => v,
        Err(e) => {
            tally.fail(&format!("compute_device_layout: {e}"));
            return tally.finish();
        }
    };

    // Probe exact arena capacity (separate planners so total_bytes() never double-counts).
    let compact_bytes = {
        let mut p = VramArenaPlanner::new(usize::MAX);
        ActivationScratchLayout::carve(&mut p, &cfg, MAX_T)
            .expect("compact scratch probe (max_t=2048)")
            .total_bytes()
    };
    let exact_bytes = {
        let mut p = VramArenaPlanner::new(usize::MAX);
        ExactScratchLayout::carve_exact_batched(&mut p, &cfg, MAX_T, 1, qsa_pages)
            .expect("exact scratch probe (max_t=2048, n_seqs=1)")
            .total_bytes()
    };
    let slack = 16 * 1024 * 1024; // 16 MiB slack for control + ple_dev + samples + alignment
    let capacity = compact_bytes + exact_bytes + dev_total as usize + slack;
    println!(
        "        arena capacity: {:.2} GiB (weights {:.2} GiB + compact {:.1} MiB + exact {:.1} MiB + 16 MiB slack)",
        capacity as f64 / GIB as f64,
        dev_total as f64 / GIB as f64,
        compact_bytes as f64 / (1024.0 * 1024.0),
        exact_bytes as f64 / (1024.0 * 1024.0),
    );

    let mut backend = match Gfx1201LiveBackend::new_with_bindings_exact(
        rt.clone(),
        kernels,
        capacity,
        &cfg,
        MAX_T,
        1,
        &plan,
        Some(&rad),
    ) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Gfx1201LiveBackend::new_with_bindings_exact: {e}"));
            return tally.finish();
        }
    };
    let upload_t0 = Instant::now();
    let uploaded = match backend.upload_weights(&rad, &plan) {
        Ok(n) => n,
        Err(e) => {
            tally.fail(&format!("upload_weights: {e}"));
            return tally.finish();
        }
    };
    println!(
        "        uploaded {:.2} GiB ({} placements) in {:.0} ms",
        uploaded as f64 / GIB as f64,
        plan.placements.len(),
        upload_t0.elapsed().as_secs_f64() * 1000.0
    );
    tally.check("full 40-layer exact backend built + weights uploaded", true);

    // Explicit Wave 81+ runtime switches (only set defaults when the corresponding
    // FERRITE_* env var is unset so user overrides like FERRITE_PK_MOE=1 are preserved).
    if env::var_os("FERRITE_QSA_INDEXER").is_none() {
        backend.set_qsa_indexer(true);
    }
    if env::var_os("FERRITE_QSA_WMMA").is_none() {
        backend.set_qsa_wmma(true);
    }
    if env::var_os("FERRITE_QSA_GQA8").is_none() {
        backend.set_qsa_gqa8(true);
    }
    if env::var_os("FERRITE_QSA_PAIR").is_none() {
        backend.set_qsa_pair(true);
    }
    if env::var_os("FERRITE_QSA_SPLITKV4").is_none() {
        backend.set_qsa_splitkv4(true);
    }
    if env::var_os("FERRITE_PK_MOE").is_none() {
        backend.set_pk_moe(false);
    }
    if env::var_os("FERRITE_NO_HIP_GRAPH").is_none() {
        backend.set_exact_hip_graph(true);
    }
    let env_flag = |var: &str| env::var(var).unwrap_or_else(|_| "unset".to_owned());
    println!(
        "        flags: qsa_indexer={} qsa_wmma={} qsa_gqa8={} qsa_pair={} qsa_splitkv4={} exact_hip_graph={} graph_fork={} pk_moe={}",
        backend.qsa_indexer_enabled(),
        backend.qsa_wmma_enabled(),
        backend.qsa_gqa8_enabled(),
        backend.qsa_pair_enabled(),
        backend.qsa_splitkv4_enabled(),
        backend.exact_hip_graph(),
        backend.graph_fork_enabled(),
        backend.pk_moe_enabled(),
    );
    println!(
        "        w83/w84 env: hc_pf2={} hc_nonorm={} moe_w84={} qsa_select_1024={} qsa_split_sel={} qsa_pair_splitkv={} lm_argmax_gpu={}",
        env_flag("FERRITE_HC_PF2"),
        env_flag("FERRITE_HC_NONORM"),
        env_flag("FERRITE_MOE_W84"),
        env_flag("FERRITE_QSA_SELECT_1024"),
        env_flag("FERRITE_QSA_SPLIT_SEL"),
        env_flag("FERRITE_QSA_PAIR_SPLITKV"),
        env_flag("FERRITE_LM_ARGMAX_GPU"),
    );
    println!(
        "        w88 env: w88_hc_fold={} w88_moe_gu={} w88_moe_nt={} w88_dense_t128={} w88_qsa_lds={} w88_wy_v4={} lm_topk_gpu={} wide_hip_graph={}",
        env_flag("FERRITE_W88_HC_FOLD"),
        env_flag("FERRITE_W88_MOE_GU"),
        env_flag("FERRITE_W88_MOE_NT"),
        env_flag("FERRITE_W88_DENSE_T128"),
        env_flag("FERRITE_W88_QSA_LDS"),
        env_flag("FERRITE_W88_WY_V4"),
        env_flag("FERRITE_LM_TOPK_GPU"),
        env_flag("FERRITE_WIDE_HIP_GRAPH"),
    );
    println!(
        "        w90 env: w90_router={} w90_gdn_fp16snap={} w90_hc_64cu={} w90_dense_t16={}",
        env_flag("FERRITE_W90_ROUTER"),
        env_flag("FERRITE_W90_GDN_FP16SNAP"),
        env_flag("FERRITE_W90_HC_64CU"),
        env_flag("FERRITE_W90_DENSE_T16"),
    );
    println!(
        "        w91 env: w91_shexp={} w91_gdn_ab={} w91_router={}",
        env_flag("FERRITE_W91_SHEXP"),
        env_flag("FERRITE_W91_GDN_AB"),
        env_flag("FERRITE_W91_ROUTER"),
    );
    println!(
        "        w92 flags: aql_tape={} w92_qsa_idx={} w92_qsa_usel={} w92_pk_moe_lowt={} w92_moe_prefetch={} spec_ingest_overlap={}",
        backend.aql_tape_enabled(),
        backend.w92_qsa_idx_enabled(),
        backend.w92_qsa_usel_enabled(),
        backend.w92_pk_moe_lowt_enabled(),
        backend.w92_moe_prefetch_enabled(),
        backend.spec_ingest_overlap_enabled(),
    );

    // Seed realistic QSA indexer block keys across all carved pages so long-context
    // top-512 selection and sparse QSA attention exercise realistic non-zero distributions.
    let seed_t0 = Instant::now();
    match seed_qsa_idx_blk_k(&rt, &backend) {
        Ok(bytes) => {
            println!(
                "        seeded qsa_idx_blk_k_all: {:.1} MiB in {:.0} ms",
                bytes as f64 / (1024.0 * 1024.0),
                seed_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Err(e) => {
            tally.fail(&e);
            return tally.finish();
        }
    }

    // Build MAX_T (2048) diverse real token embeddings from the container so MoE routing
    // distributes realistically across experts instead of collapsing onto 8 experts.
    let emb_lookup = RadTokenEmbeddingLookup::new(&rad);
    let vocab_span = (cfg.vocab_size as usize).saturating_sub(2000).max(1024);
    let mut tok_ids = Vec::with_capacity(MAX_T);
    let mut emb_rows = vec![vec![0u16; cfg.hidden_size]; MAX_T];
    for (i, row) in emb_rows.iter_mut().enumerate() {
        let tid = (100 + (i * 997 + 1234) % vocab_span) as u32;
        tok_ids.push(tid as i64);
        if let Err(e) = emb_lookup.embed_token_bf16(&rad, tid, row) {
            tally.fail(&format!("embed_token_bf16({tid}): {e}"));
            return tally.finish();
        }
    }
    let emb_refs: Vec<&[u16]> = emb_rows.iter().map(Vec::as_slice).collect();

    // Brief GPU clock ramp so initial Section 1 measurements start at steady boost clock.
    let ramp_ctrl = StepControlSlot {
        batch_tokens: 64,
        ..StepControlSlot::default()
    };
    for _ in 0..3 {
        if let Err(e) = backend.execute_exact_trunk_prefill_chunk_no_tail(
            ramp_ctrl,
            &emb_refs[..64],
            &tok_ids[..64],
            0,
            None,
        ) {
            tally.fail(&format!("clock ramp warmup: {e}"));
            return tally.finish();
        }
    }

    let only_s3 = env::var("FERRITE_PROFILE_ONLY_S3").as_deref() == Ok("1");
    if only_s3 {
        if let Err(e) = profile_warm_t8_decode(&mut tally, &mut backend, &cfg, &emb_refs, &tok_ids) {
            tally.fail(&format!("Section 3 (only_s3): {e}"));
        }
        return tally.finish();
    }

    // =========================================================================
    // SECTION 1: Whole-Chunk Wall-Clock (GPU only, ple = None)
    // =========================================================================
    println!();
    println!(
        "=== SECTION 1: Whole-Chunk Prefill Wall-Clock (GPU only, ple=None, qsa_indexer=on, gqa8=on, splitkv4=on, HIP graph) ==="
    );
    println!(
        "  {:>9} {:>4} {:>5} {:>11} {:>11} {:>11} {:>10} {:>8} {:>7}",
        "start_pos", "T", "tail", "med ms", "mean ms", "min ms", "tok/s", "replays", "bucket"
    );
    println!("  {}", "-".repeat(86));

    let wide_hip_graph = env::var("FERRITE_WIDE_HIP_GRAPH").map(|v| v == "1").unwrap_or(false);
    let no_hip_graph = env::var("FERRITE_NO_HIP_GRAPH").map(|v| v == "1").unwrap_or(false);
    let mut sec1_no_tail_30k: HashMap<usize, f64> = HashMap::new();
    let mut sec1_ok = true;
    let mut sec1_configs = 0usize;

    for &start_pos in &[POS_SHORT, POS_PREFILL_LONG] {
        for &t in &[32usize, 64, 128, 256, 512, 1024, 2048] {
            let positions: Vec<u32> = (0..t).map(|i| (start_pos + i) as u32).collect();
            let ctrl = StepControlSlot {
                batch_tokens: t as u32,
                ..StepControlSlot::default()
            };
            let bucket = qsa_bucket_for_max_pos((start_pos + t - 1) as u32);
            let tail_modes: &[bool] = if t <= 256 {
                &[false, true]
            } else if start_pos == POS_PREFILL_LONG && (t == 1024 || t == 2048) {
                &[false, true]
            } else {
                &[false]
            };
            for &include_tail in tail_modes {
                sec1_configs += 1;
                for _ in 0..WARM_CHUNK {
                    let res = if include_tail {
                        backend
                            .execute_exact_trunk_step_positions(
                                ctrl,
                                &emb_refs[..t],
                                &tok_ids[..t],
                                &positions,
                                None,
                            )
                            .map(|_| ())
                    } else {
                        backend.execute_exact_trunk_prefill_chunk_no_tail(
                            ctrl,
                            &emb_refs[..t],
                            &tok_ids[..t],
                            start_pos,
                            None,
                        )
                    };
                    if let Err(e) = res {
                        tally.fail(&format!(
                            "Section 1 warm (pos={start_pos}, T={t}, tail={include_tail}): {e}"
                        ));
                        return tally.finish();
                    }
                }

                let replays_before = backend.exact_hip_graph_replays() + backend.exact_aql_tape_replays();
                let mut times_ms = Vec::with_capacity(ITERS_CHUNK);
                for _ in 0..ITERS_CHUNK {
                    let t0 = Instant::now();
                    let res = if include_tail {
                        backend
                            .execute_exact_trunk_step_positions(
                                ctrl,
                                &emb_refs[..t],
                                &tok_ids[..t],
                                &positions,
                                None,
                            )
                            .map(|_| ())
                    } else {
                        backend.execute_exact_trunk_prefill_chunk_no_tail(
                            ctrl,
                            &emb_refs[..t],
                            &tok_ids[..t],
                            start_pos,
                            None,
                        )
                    };
                    if let Err(e) = res {
                        tally.fail(&format!(
                            "Section 1 timed (pos={start_pos}, T={t}, tail={include_tail}): {e}"
                        ));
                        return tally.finish();
                    }
                    times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                let replays =
                    (backend.exact_hip_graph_replays() + backend.exact_aql_tape_replays())
                        - replays_before;
                let mean_ms = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
                let min_ms = times_ms.iter().copied().fold(f64::INFINITY, f64::min);
                let med_ms = median_f64(&mut times_ms);
                let tok_s = t as f64 * 1000.0 / med_ms;

                let replay_ok = if no_hip_graph {
                    true
                } else if t < 256 || wide_hip_graph {
                    replays == ITERS_CHUNK as u64
                } else {
                    true
                };
                if !med_ms.is_finite() || med_ms <= 0.0 || !replay_ok {
                    sec1_ok = false;
                }
                if start_pos == POS_PREFILL_LONG && !include_tail {
                    sec1_no_tail_30k.insert(t, med_ms);
                }
                println!(
                    "  {:>9} {:>4} {:>5} {:>11.3} {:>11.3} {:>11.3} {:>10.1} {:>4}/{:<3} {:>7}",
                    start_pos,
                    t,
                    if include_tail { "yes" } else { "no" },
                    med_ms,
                    mean_ms,
                    min_ms,
                    tok_s,
                    replays,
                    ITERS_CHUNK,
                    bucket
                );
            }
        }
    }
    tally.check(
        &format!(
            "Section 1 whole-chunk sweep ({sec1_configs} configs) complete (wide_hip_graph={wide_hip_graph})"
        ),
        sec1_ok,
    );

    // =========================================================================
    // SECTION 2: Per-Phase Microsecond Breakdown @ T = 256, 1024, 2048 (pos=30000)
    // =========================================================================
    for &t in &[256usize, 1024, 2048] {
        let whole_ms = sec1_no_tail_30k.get(&t).copied();
        if let Err(e) = profile_prefill_breakdown(
            &mut tally,
            &mut backend,
            &cfg,
            &emb_refs,
            &tok_ids,
            t,
            POS_PREFILL_LONG,
            whole_ms,
        ) {
            tally.fail(&format!("Section 2 (T={t}): {e}"));
            return tally.finish();
        }
    }

    // =========================================================================
    // SECTION 3: Warm T = 8 Decode Step Breakdown @ pos = 52000 (52K ctx)
    // =========================================================================
    if let Err(e) = profile_warm_t8_decode(&mut tally, &mut backend, &cfg, &emb_refs, &tok_ids) {
        tally.fail(&format!("Section 3 (T=8 @ 52K): {e}"));
        return tally.finish();
    }

    // =========================================================================
    // SECTION 4: Prewarmed Spec-Verify Width Sweep + FERRITE_LM_HEAD_SCREENED A/B
    // =========================================================================
    if let Err(e) = profile_section4_spec_sweep(&mut tally, &mut backend, &emb_refs, &tok_ids) {
        tally.fail(&format!("Section 4 (Spec Sweep / Screened A/B): {e}"));
        return tally.finish();
    }

    tally.finish()
}
