//! Wave 81 — Standalone GPU kernel parity & microbenchmark suite for R9700 (`gfx1201`).
//!
//! Covers all four Wave 81 kernel families with zero external `.rad` file dependency:
//!
//! 1. QSA Indexer (`ferrite_qsa_indexer.hip`):
//!    - 1A: `ferrite_qsa_qk_proj_bf16` vs `ferrite_qsa_qk_proj_bf16_wmma`
//!          at `T = 1, 8, 32, 128, 256` (`in_dim = 2048`, `out_dim = 640`).
//!    - 1B: `ferrite_qsa_score_pages_bf16` vs `ferrite_qsa_score_pages_bf16_wmma`
//!          at `n_pages = 15000`, `max_pages = 16384`, `T = 8, 32`.
//!    - 1C: `ferrite_qsa_select_top512` vs exact CPU reference at `n_pages = 15000`,
//!          `max_pages = 16384`, `T = 8, 32` across 4 distributions:
//!          (a) random positive scores, (b) 90% zeros + 10% positive, (c) all zeros,
//!          (d) >3000 entries clustered in the same 11-bit MSB bucket (exercises the
//!          rare exact global fallback).
//!    - 1D (Wave 82): `ferrite_qsa_index_bkey_update_bf16` parallel `grid=(gx,1,1)` vs
//!          sequential `grid=(1,1,1)` at `T = 256, 1024` for both aligned (`pos0 = 0`)
//!          and unaligned (`pos0 = 30001`, pre-seeded `tail_k_bf16`), verifying
//!          0 B BIT-EXACT parity on both `blk_k_bf16` and `tail_k_bf16`.
//! 2. Fused GDN Prefill (`ferrite_gdn_recurrent.hip` + `ferrite_gdn_conv_scan.hip` + `ferrite_gdn_chunk_wy.hip`):
//!    - 2A: `ferrite_w81_gdn_prefill_fused` and `ferrite_w81_gdn_prefill_splitv` (+
//!          `ferrite_gdn_norm_gate_had_i8_batched`) vs baseline (`T` launches of
//!          `ferrite_gdn_conv1d_silu_exact` + `ferrite_gdn_recurrent_exact` +
//!          `ferrite_gdn_norm_gate_had_i8_batched`) at `T = 32, 128, 256`
//!          (`n_k_heads = 16`, `n_v_heads = 32`, `conv_ch = 8192`, `x_row_stride = 12288`).
//!          Verifies BIT-EXACT (0 byte diffs) on `out_i8`, `out_scales`, `state`, and `conv_hist`.
//!    - 2B: C=64 chunked WY BF16-WMMA pipeline (`ferrite_w81_gdn_wy_prep_c64` ->
//!          `ferrite_w81_gdn_wy_kkt_c64` -> `ferrite_w81_gdn_wy_scan_c64` ->
//!          `ferrite_gdn_norm_gate_had_i8_batched`) vs `ferrite_w81_gdn_prefill_fused`
//!          at `T = 64, 77, 128, 256` (0 B `conv_hist`, `rel_l2 <= 2e-2` on `state` and `out`).
//! 3. QSA Exact Attention (`ferrite_attn_qsa_decode.hip`):
//!    - `ferrite_w81_attn_qsa_exact_gqa8_i8`, `ferrite_w81_attn_qsa_exact_gqa8_wmma_i8`,
//!      `ferrite_w81_attn_qsa_pair_i8`, `ferrite_attn_qsa_exact_i8`, and
//!      `ferrite_w79c_attn_qsa_exact_i8_splitkv4` at `n_total_pages = 15000`, `n_sel = 512`
//!      (random non-contiguous pages including causal boundary page `pos_q / 4`) for
//!      `T = 1, 8, 16, 32, 35, 128, 256`, plus a 65%-shared adjacent-query fixture at
//!      `T = 128, 256` (~350/512 shared pages in shuffled order).
//!    - Verifies BIT-EXACT (0 byte diffs) between `gqa8` and `exact` on `out_i8` and
//!      `out_scales`, checks `splitkv4` (`<= 1` i8 ULP), `wmma` and `pair` (`<= 2` i8 ULP,
//!      `scale_rel <= 5e-3`, zero NaNs), and prints a 5-way timing table
//!      (`us/layer`, `x10 layers`, and `wmma/pair` speedup).
//! 4. MoE Group Builder (`ferrite_perf_fused.hip`):
//!    - 4A: `ferrite_moe_build_groups_m16` and `ferrite_w81_moe_build_groups_m16_fast` at
//!          `T = 8, 32, 128, 256` plus an adversarial all-same-expert fixture at
//!          `T = 128` (all 1024 slots = expert 7) against exact CPU reference,
//!          verifying 0 mismatches on all 5 arrays and reporting speedup.
//!    - 4B (Wave 82): `ferrite_w82_moe_build_groups_m64_fast` vs exact M=64 CPU oracle
//!          at `T = 256, 1024, 2048` + adversarial `T = 256` all-same-expert 17,
//!          verifying 0 B diffs and reporting speedup vs `m16_fast`.
//! 5. Wave 81 Phase-2 Dense & HC (`ferrite_dense_trunk.hip` + `ferrite_hc_norm_quant.hip`):
//!    - 5A: `ferrite_w81_dense_i8_proj_bf16_t64` vs `ferrite_dense_i8_proj_bf16_batched`
//!          at `(k=2048, out=2048)` and `(k=2048, out=512)` for `T = 64, 77, 128, 256`.
//!    - 5B: `ferrite_w81_dense_i8_proj_f32_t64` vs `ferrite_dense_i8_proj_f32_batched`
//!          at `(k=512, out=2048)` for `T = 77, 128, 256`.
//!    - 5C: `ferrite_w81_hc_down_inj_fp8_wmma_t32` and `ferrite_w81_hc_down_inj_fp8_wmma_lds`
//!          vs `ferrite_hc_down_inj_fp8_wmma`, and `ferrite_w81_hc_up_mix_quant_i8_wmma_t32`
//!          vs `ferrite_hc_up_mix_quant_i8_wmma` at `T = 45, 128, 256`
//!          (`hn=8192, n=2048, lr=256, hc=4, do_fwht=1`).
//!    - 5D: `ferrite_shexp_i8_gate_up_silu_had_batched` (8-wave DPP epilogue) vs
//!          `ferrite_shexp_i8_gate_up_silu_had` at `T = 128` (`k=2048, inter=512`).
//! 6. Wave 81/82 Wide-Prefill MoE (`ferrite_moe_trellis_grouped_exact.hip`):
//!    - 6A: `ferrite_w81_moe_dotrun_gu_kw1` and `ferrite_w81_moe_dotrun_gu_kw1_pf` vs
//!          `ferrite_w65_moe_dotrun_gate_up` at `T = 128` (`max_groups = 321`) and
//!          `T = 256` (`max_groups = 385`) (`k_dim = 2048, inter_dim = 512`).
//!    - 6B (Wave 82): `ferrite_w82_moe_dotrun_gu_m64` vs `ferrite_w65_moe_dotrun_gate_up`
//!          and `ferrite_w82_moe_dotrun_dn_m64` vs `ferrite_w65_moe_dotrun_down` at
//!          `T = 256, 1024, 2048` (skewed histogram covering `m_cnt = 1, 2, 3..16,
//!          17..32, 33..48, 49..64, >64`) + pure-WMMA `T = 256`, with timing tables.
//!
//! ADR 0004 fail-closed gates:
//! - Requires `FERRITE_REQUIRE_GPU=1`.
//! - Acquires `/tmp/ferrite-gfx1201.lock` flock (detecting inherited external `flock`
//!   wrapper automatically, or acquiring non-blocking with short retry when run bare).
//! - Explicitly selects `gfx1201` via `select_gfx1201_device` (never hardcodes device 0).
//! - Exits non-zero if ANY parity check or gate fails.

use std::env;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrite_hal::arena::{StepControlSlot, align_up};
use ferrite_hal::hip_ffi::{
    FailStop, HipFunction, HipRuntime, HipStreamGuard, VramBuffer, launch_kernel,
    select_gfx1201_device,
};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_hal::{HalError, is_gfx1201_arch};
use ferrite_runtime::LoadedKernelTable;

const LOCK_PATH: &str = "/tmp/ferrite-gfx1201.lock";
const GIB: f64 = (1u64 << 30) as f64;
const ROUNDS: usize = 5;

// ---------------------------------------------------------------------------
// Tally & reporting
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
}

// ---------------------------------------------------------------------------
// ADR 0004 flock guard (supports both direct run and external `flock` wrapper)
// ---------------------------------------------------------------------------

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

    // If launched via `flock /tmp/ferrite-gfx1201.lock <cmd>`, util-linux `flock`
    // inherits the locked open file descriptor (>= 3) by default. Detecting it
    // avoids self-contention while still enforcing exclusive ownership.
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
                // Re-confirm LOCK_EX on the inherited open file description (non-blocking,
                // succeeds immediately on the same OFD without releasing).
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
// Deterministic PRNG, BF16 helpers, byte-diff helpers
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
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform f32 in `[-1.0, 1.0)`.
    #[inline]
    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32; // 24-bit mantissa
        (u / 16_777_216.0) * 2.0 - 1.0
    }

    /// Uniform f32 in `[lo, hi)`.
    #[inline]
    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
        lo + u * (hi - lo)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Exact IEEE BF16 round-to-nearest-even encoder (matches `ferrite_f32_to_bf16`).
#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
fn bf16_to_f32(raw: u16) -> f32 {
    f32::from_bits((raw as u32) << 16)
}

fn synth_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(f32_to_bf16(rng.next_f32_signed() * scale));
    }
    out
}

fn synth_f32(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(rng.next_f32_range(lo, hi));
    }
    out
}

/// Fast symmetric `[-127, 127]` int8 page fill (8 bytes per PRNG step).
fn synth_i8_sym(len: usize, seed: u64) -> Vec<i8> {
    let mut rng = Rng::new(seed);
    let mut out = vec![0i8; len];
    let mut i = 0usize;
    while i + 8 <= len {
        let w = rng.next_u64().to_le_bytes();
        for k in 0..8 {
            let v = w[k] as i8;
            out[i + k] = if v == i8::MIN { -127 } else { v };
        }
        i += 8;
    }
    while i < len {
        let v = (rng.next_u32() & 0xFF) as i8;
        out[i] = if v == i8::MIN { -127 } else { v };
        i += 1;
    }
    out
}

/// Finite OCP FP8 E4M3 codes (exponent clamped to `0..=10` so no NaN/Inf/overflow).
fn synth_e4m3(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = vec![0u8; len];
    for slot in out.iter_mut() {
        let r = rng.next_u32();
        let sign = ((r >> 7) & 1) as u8;
        let exp = ((r >> 3) & 0x0F).min(10) as u8;
        let mant = (r & 0x07) as u8;
        *slot = (sign << 7) | (exp << 3) | mant;
    }
    out
}

#[inline]
fn bf16_ordered_i32(raw: u16) -> i32 {
    let mag = (raw & 0x7FFF) as i32;
    if (raw & 0x8000) != 0 { -mag } else { mag }
}

#[inline]
fn bf16_ulp_diff(a: u16, b: u16) -> i32 {
    (bf16_ordered_i32(a) - bf16_ordered_i32(b)).abs()
}

fn diff_bytes_i8(a: &[i8], b: &[i8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

fn diff_bytes_u16(a: &[u16], b: &[u16]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let xb = x.to_le_bytes();
            let yb = y.to_le_bytes();
            usize::from(xb[0] != yb[0]) + usize::from(xb[1] != yb[1])
        })
        .sum()
}

fn diff_bytes_f32(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let xb = x.to_le_bytes();
            let yb = y.to_le_bytes();
            (0..4).filter(|&k| xb[k] != yb[k]).count()
        })
        .sum()
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

// ---------------------------------------------------------------------------
// VRAM arena & HIP transfer / timing helpers
// ---------------------------------------------------------------------------

struct BumpArena {
    base: u64,
    off: usize,
    cap: usize,
}

impl BumpArena {
    fn new(buf: &VramBuffer) -> Self {
        Self {
            base: buf.ptr() as u64,
            off: 0,
            cap: buf.bytes(),
        }
    }

    fn take(&mut self, bytes: usize) -> u64 {
        let start = align_up(self.off, 256);
        let end = start + align_up(bytes.max(1), 64);
        assert!(
            end <= self.cap,
            "BumpArena OOM: requested {bytes} B (end={end}), cap={}",
            self.cap
        );
        self.off = end;
        self.base + start as u64
    }
}

fn htod_slice<T: Copy>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    dev: u64,
    data: &[T],
) -> Result<(), HalError> {
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        return Ok(());
    }
    rt.memcpy_htod_async(
        dev as *mut c_void,
        data.as_ptr().cast::<c_void>(),
        bytes,
        stream.handle(),
    )
}

fn dtoh_vec<T: Copy + Default>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    dev: u64,
    len: usize,
) -> Result<Vec<T>, HalError> {
    let mut out = vec![T::default(); len];
    let bytes = std::mem::size_of_val(out.as_slice());
    if bytes > 0 {
        rt.memcpy_dtoh_async(
            out.as_mut_ptr().cast::<c_void>(),
            dev as *const c_void,
            bytes,
            stream.handle(),
        )?;
        stream.synchronize()?;
    }
    Ok(out)
}

fn time_closure_us<F>(
    stream: &HipStreamGuard,
    warmup: usize,
    reps: usize,
    mut f: F,
) -> Result<f64, HalError>
where
    F: FnMut() -> Result<(), HalError>,
{
    for _ in 0..warmup {
        f()?;
    }
    stream.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..reps {
        f()?;
    }
    stream.synchronize()?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / reps as f64)
}

fn time_kernel_us(
    stream: &HipStreamGuard,
    func: &HipFunction,
    grid: [u32; 3],
    block: [u32; 3],
    args: &mut KernelArgs,
    warmup: usize,
    reps: usize,
) -> Result<f64, HalError> {
    time_closure_us(stream, warmup, reps, || {
        launch_kernel(func, grid, block, 0, stream.handle(), args)
    })
}

// ===========================================================================
// Suite 1: QSA Indexer (`ferrite_qsa_indexer.hip`)
// ===========================================================================

#[inline]
fn qsa_score_to_key(sc: f32) -> u32 {
    if sc > 0.0 { sc.to_bits() } else { 0u32 }
}

fn verify_top512_cpu(
    scores_row: &[f32],
    pos: u32,
    gpu_sel: &[i32],
    gpu_num_sel: u32,
) -> Result<(), String> {
    const BUDGET: usize = 512;
    let total_pages = ((pos >> 2) + 1) as usize;
    let n_complete = ((pos + 1) >> 2) as usize;
    let has_tail = (pos & 3) != 3;
    let expected_num = total_pages.min(BUDGET) as u32;

    if gpu_num_sel != expected_num {
        return Err(format!(
            "num_sel mismatch: got {gpu_num_sel}, expected {expected_num}"
        ));
    }

    let sel = &gpu_sel[..expected_num as usize];

    // Check uniqueness across all selected pages.
    let mut sorted_ids: Vec<i32> = sel.to_vec();
    sorted_ids.sort_unstable();
    for w in sorted_ids.windows(2) {
        if w[0] == w[1] {
            return Err(format!("duplicate selected page {}", w[0]));
        }
    }

    if total_pages <= BUDGET {
        for (i, &p) in sorted_ids.iter().enumerate() {
            if p != i as i32 {
                return Err(format!(
                    "below-budget page mismatch at {i}: got {p}, expected {i}"
                ));
            }
        }
        return Ok(());
    }

    let keep = if has_tail { BUDGET - 1 } else { BUDGET };
    let tail_page = (pos >> 2) as i32;
    if has_tail && !sel.contains(&tail_page) {
        return Err(format!(
            "missing tail page {tail_page} for pos={pos} (pos%4={})",
            pos & 3
        ));
    }

    // Separate complete selected pages from the optional tail page.
    let mut complete_sel: Vec<usize> = Vec::with_capacity(keep);
    for &p in sel {
        if has_tail && p == tail_page {
            continue;
        }
        if p < 0 || (p as usize) >= n_complete {
            return Err(format!(
                "out-of-range complete page {p} (n_complete={n_complete}, pos={pos})"
            ));
        }
        complete_sel.push(p as usize);
    }
    if complete_sel.len() != keep {
        return Err(format!(
            "complete selected count {} != keep {keep}",
            complete_sel.len()
        ));
    }

    // Exact CPU reference: sort all `n_complete` keys descending.
    let mut all_keys: Vec<u32> = scores_row[..n_complete]
        .iter()
        .map(|&s| qsa_score_to_key(s))
        .collect();
    all_keys.sort_unstable_by(|a, b| b.cmp(a));
    let kth_key = all_keys[keep - 1];
    let total_gt = all_keys.iter().filter(|&&k| k > kth_key).count();
    let need_eq = keep - total_gt;

    let mut sel_gt = 0usize;
    let mut sel_eq = 0usize;
    for &p in &complete_sel {
        let k = qsa_score_to_key(scores_row[p]);
        if k < kth_key {
            return Err(format!(
                "selected page {p} has score {} (key 0x{k:08x}) < K-th score {} (key 0x{kth_key:08x})",
                scores_row[p],
                f32::from_bits(kth_key)
            ));
        } else if k > kth_key {
            sel_gt += 1;
        } else {
            sel_eq += 1;
        }
    }
    if sel_gt != total_gt || sel_eq != need_eq {
        return Err(format!(
            "top-K partition mismatch: sel_gt={sel_gt} (expected {total_gt}), sel_eq={sel_eq} (expected {need_eq})"
        ));
    }
    Ok(())
}

fn fill_top512_scores(
    dist_idx: usize,
    t_count: usize,
    max_pages: usize,
    positions: &[u32],
) -> Vec<f32> {
    // Poison padding >= n_complete with 1e30f so any OOB read fails verification.
    let mut scores = vec![1.0e30f32; t_count * max_pages];
    let mut rng = Rng::new(0x8101_0000u64 + dist_idx as u64 * 997);

    for tok in 0..t_count {
        let n_complete = ((positions[tok] + 1) >> 2) as usize;
        let row = &mut scores[tok * max_pages..tok * max_pages + n_complete];
        match dist_idx {
            // (a) Random positive scores.
            0 => {
                for v in row.iter_mut() {
                    *v = rng.next_f32_range(0.01, 20.0);
                }
            }
            // (b) 90% zeros + 10% positive (last token has <512 positives to exercise
            //     chosen1 == 0 with mixed non-zero/zero buckets too).
            1 => {
                if tok + 1 == t_count {
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = if i < 200 {
                            rng.next_f32_range(0.05, 15.0)
                        } else if i % 17 == 0 {
                            -0.0f32
                        } else {
                            0.0f32
                        };
                    }
                    rng.shuffle(row);
                } else {
                    for (i, v) in row.iter_mut().enumerate() {
                        if (rng.next_u32() % 10) == 0 {
                            *v = rng.next_f32_range(0.01, 20.0);
                        } else if i % 29 == 0 {
                            *v = -1.0f32; // clamped to 0 key
                        } else {
                            *v = 0.0f32;
                        }
                    }
                }
            }
            // (c) All zeros.
            2 => {
                for v in row.iter_mut() {
                    *v = 0.0f32;
                }
            }
            // (d) >3000 entries (3500) clustered in exact same 11-bit MSB bucket (0x410)
            //     with distinct lower 20 bits + boundary ties -> forces global fallback!
            3 => {
                let n_above = 100usize;
                let n_cluster = 3500usize;
                let tie_low20: u32 = (411u32 * 293u32 + 17u32) & 0x000F_FFFFu32;
                for (i, v) in row.iter_mut().enumerate() {
                    if i < n_above {
                        let lo = ((i as u32) * 1009 + 7) & 0x000F_FFFF;
                        *v = f32::from_bits(0x4110_0000 | lo); // bucket 0x411 > 0x410
                    } else if i < n_above + n_cluster {
                        let ci = i - n_above;
                        let lo = if ci < n_cluster - 10 {
                            ((ci as u32).wrapping_mul(293).wrapping_add(17)) & 0x000F_FFFF
                        } else {
                            tie_low20
                        };
                        *v = f32::from_bits(0x4100_0000 | lo); // bucket 0x410
                    } else {
                        *v = rng.next_f32_range(0.0, 7.0); // bucket < 0x410
                    }
                }
                rng.shuffle(row);
            }
            _ => unreachable!(),
        }
    }
    scores
}

fn run_suite1_qsa_indexer(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!("\n=== Suite 1: QSA Indexer (ferrite_qsa_indexer.hip) ===");

    let f_qk_base = match kernels.kernel("ferrite_qsa_qk_proj_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_qk_proj_bf16: {e}"));
            return;
        }
    };
    let f_qk_wmma = match kernels.kernel("ferrite_qsa_qk_proj_bf16_wmma") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_qk_proj_bf16_wmma: {e}"));
            return;
        }
    };
    let f_sc_base = match kernels.kernel("ferrite_qsa_score_pages_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_score_pages_bf16: {e}"));
            return;
        }
    };
    let f_sc_wmma = match kernels.kernel("ferrite_qsa_score_pages_bf16_wmma") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_score_pages_bf16_wmma: {e}"));
            return;
        }
    };
    let f_top512 = match kernels.kernel("ferrite_qsa_select_top512") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_select_top512: {e}"));
            return;
        }
    };

    // ---- 1A: ferrite_qsa_qk_proj_bf16 vs ferrite_qsa_qk_proj_bf16_wmma ----
    {
        println!("\n--- 1A: qsa_qk_proj_bf16 vs qsa_qk_proj_bf16_wmma (in=2048, out=640) ---");
        const IN_DIM: usize = 2048;
        const OUT_DIM: usize = 640;
        const T_MAX: usize = 256;

        let cap = align_up(
            T_MAX * IN_DIM * 2 + OUT_DIM * IN_DIM * 2 + 2 * (T_MAX * OUT_DIM * 2) + 8192,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 1A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * IN_DIM * 2);
        let p_w = arena.take(OUT_DIM * IN_DIM * 2);
        let p_out_base = arena.take(T_MAX * OUT_DIM * 2);
        let p_out_wmma = arena.take(T_MAX * OUT_DIM * 2);

        let x_host = synth_bf16(T_MAX * IN_DIM, 0x1A01, 0.125);
        let w_host = synth_bf16(OUT_DIM * IN_DIM, 0x1A02, 0.125);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 1A upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>8} | {:>10} | {:>10}",
            "T", "base (us)", "wmma (us)", "speedup", "max_abs", "max_rel"
        );
        for &t in &[1usize, 8, 32, 128, 256] {
            let mut a_base = KernelArgs::new();
            a_base
                .push(p_x)
                .push(p_w)
                .push(p_out_base)
                .push(IN_DIM as u32)
                .push(OUT_DIM as u32);
            let g_base = [(OUT_DIM as u32).div_ceil(8), t as u32, 1];
            let b_base = [256u32, 1, 1];

            let mut a_wmma = KernelArgs::new();
            a_wmma
                .push(p_x)
                .push(p_w)
                .push(p_out_wmma)
                .push(IN_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_wmma = [(OUT_DIM as u32).div_ceil(16), (t as u32).div_ceil(16), 1];
            let b_wmma = [128u32, 1, 1];

            // Parity launch + download.
            let run_res = launch_kernel(f_qk_base, g_base, b_base, 0, stream.handle(), &mut a_base)
                .and_then(|_| {
                    launch_kernel(f_qk_wmma, g_wmma, b_wmma, 0, stream.handle(), &mut a_wmma)
                })
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("1A T={t} launch: {e}"));
                return;
            }

            let n_el = t * OUT_DIM;
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_base, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1A T={t} dtoh base: {e}"));
                    return;
                }
            };
            let out_w = match dtoh_vec::<u16>(rt, stream, p_out_wmma, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1A T={t} dtoh wmma: {e}"));
                    return;
                }
            };

            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            let mut non_finite = 0usize;
            let mut bad_tol = 0usize;
            for (&rb, &rw) in out_b.iter().zip(out_w.iter()) {
                let fb = bf16_to_f32(rb);
                let fw = bf16_to_f32(rw);
                if !fb.is_finite() || !fw.is_finite() {
                    non_finite += 1;
                    continue;
                }
                let ad = (fb - fw).abs();
                let mag = fb.abs().max(fw.abs());
                max_abs = max_abs.max(ad);
                if mag > 1e-4 {
                    max_rel = max_rel.max(ad / mag);
                }
                // BF16 has 7-bit mantissa (~0.78% ULP); allow 2 BF16 ULP + small abs floor.
                if ad > 2e-3 + 0.02 * mag {
                    bad_tol += 1;
                }
            }

            // Interleaved 5-round microbenchmark.
            let reps = if t <= 32 { 80 } else { 30 };
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_qk_base, g_base, b_base, &mut a_base, 5, reps);
                    let w = time_kernel_us(stream, f_qk_wmma, g_wmma, b_wmma, &mut a_wmma, 5, reps);
                    (b, w)
                } else {
                    let w = time_kernel_us(stream, f_qk_wmma, g_wmma, b_wmma, &mut a_wmma, 5, reps);
                    let b = time_kernel_us(stream, f_qk_base, g_base, b_base, &mut a_base, 5, reps);
                    (b, w)
                };
                match (rb, rw) {
                    (Ok(b), Ok(w)) => {
                        tb[r] = b;
                        tw[r] = w;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("1A T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let wmma_us = median_f64(&mut tw);
            let speedup = base_us / wmma_us;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>10.3e} | {:>10.3e}",
                t, base_us, wmma_us, speedup, max_abs, max_rel
            );

            let ok = non_finite == 0 && bad_tol == 0 && max_abs < 5e-2;
            tally.check(
                &format!(
                    "1A qsa_qk_proj T={t}: max_abs={max_abs:.3e}, bad_tol={bad_tol}, non_finite={non_finite}"
                ),
                ok,
            );
        }
    }

    // ---- 1B & 1C: score_pages_bf16 (+ wmma) & select_top512 ----
    {
        const N_PAGES: usize = 15_000;
        const MAX_PAGES: usize = 16_384;
        const T_MAX: usize = 32;
        const BUDGET: usize = 512;

        let cap = align_up(
            T_MAX * 4 * 128 * 2
                + MAX_PAGES * 128 * 2
                + T_MAX * 4
                + 2 * (T_MAX * MAX_PAGES * 4)
                + T_MAX * BUDGET * 4
                + T_MAX * 4
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 1B/1C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(T_MAX * 4 * 128 * 2);
        let p_blk_k = arena.take(MAX_PAGES * 128 * 2);
        let p_pos = arena.take(T_MAX * 4);
        let p_scores_base = arena.take(T_MAX * MAX_PAGES * 4);
        let p_scores_wmma = arena.take(T_MAX * MAX_PAGES * 4);
        let p_sel_pages = arena.take(T_MAX * BUDGET * 4);
        let p_num_sel = arena.take(T_MAX * 4);

        // ---- 1B: ferrite_qsa_score_pages_bf16 vs ferrite_qsa_score_pages_bf16_wmma ----
        println!(
            "\n--- 1B: qsa_score_pages_bf16 vs qsa_score_pages_bf16_wmma (n_pages=15000, max_pages=16384) ---"
        );
        let q_host = synth_bf16(T_MAX * 4 * 128, 0x1B01, 0.5);
        let k_host = synth_bf16(MAX_PAGES * 128, 0x1B02, 0.5);
        // Varying positions around n_pages*4 so both aligned & non-aligned n_complete occur in a tile.
        let pos_1b: Vec<u32> = (0..T_MAX)
            .map(|t| (N_PAGES as u32) * 4 - 8 + (t as u32))
            .collect();
        let zero_scores = vec![0.0f32; T_MAX * MAX_PAGES];

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_blk_k, &k_host))
            .and_then(|_| htod_slice(rt, stream, p_pos, &pos_1b))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 1B upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>3} | {:>4} | {:>10} | {:>10} | {:>8} | {:>10}",
            "T", "tpw", "gx", "base (us)", "wmma (us)", "speedup", "max_abs"
        );
        for &t in &[8usize, 32] {
            let max_complete = pos_1b[..t]
                .iter()
                .map(|&p| (p + 1) >> 2)
                .max()
                .unwrap_or(0);
            let tiles = max_complete.div_ceil(16);
            let qt = (t as u32).div_ceil(16);
            let tpw = (tiles * qt).div_ceil(4096).max(4);
            let gx = tiles.div_ceil(tpw * 4).max(1);

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_q)
                .push(p_blk_k)
                .push(p_pos)
                .push(p_scores_base)
                .push(MAX_PAGES as u32);
            let g_base = [max_complete.div_ceil(32), t as u32, 1];
            let b_base = [256u32, 1, 1];

            let mut a_wmma = KernelArgs::new();
            a_wmma
                .push(p_q)
                .push(p_blk_k)
                .push(p_pos)
                .push(p_scores_wmma)
                .push(MAX_PAGES as u32)
                .push(t as u32)
                .push(tpw);
            let g_wmma = [gx, qt, 1];
            let b_wmma = [128u32, 1, 1];

            // Zero both score planes before parity check to verify no OOB writes too.
            let run_res = htod_slice(rt, stream, p_scores_base, &zero_scores[..t * MAX_PAGES])
                .and_then(|_| htod_slice(rt, stream, p_scores_wmma, &zero_scores[..t * MAX_PAGES]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| {
                    launch_kernel(f_sc_base, g_base, b_base, 0, stream.handle(), &mut a_base)
                })
                .and_then(|_| {
                    launch_kernel(f_sc_wmma, g_wmma, b_wmma, 0, stream.handle(), &mut a_wmma)
                })
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("1B T={t} launch: {e}"));
                return;
            }

            let sb = match dtoh_vec::<f32>(rt, stream, p_scores_base, t * MAX_PAGES) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1B T={t} dtoh base: {e}"));
                    return;
                }
            };
            let sw = match dtoh_vec::<f32>(rt, stream, p_scores_wmma, t * MAX_PAGES) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1B T={t} dtoh wmma: {e}"));
                    return;
                }
            };

            let mut max_abs = 0.0f32;
            let mut non_finite = 0usize;
            let mut oob_nonzero = 0usize;
            for tok in 0..t {
                let nc = ((pos_1b[tok] + 1) >> 2) as usize;
                let base_row = &sb[tok * MAX_PAGES..(tok + 1) * MAX_PAGES];
                let wmma_row = &sw[tok * MAX_PAGES..(tok + 1) * MAX_PAGES];
                for b in 0..nc {
                    let fb = base_row[b];
                    let fw = wmma_row[b];
                    if !fb.is_finite() || !fw.is_finite() {
                        non_finite += 1;
                    } else {
                        max_abs = max_abs.max((fb - fw).abs());
                    }
                }
                for b in nc..MAX_PAGES {
                    if base_row[b].to_bits() != 0 || wmma_row[b].to_bits() != 0 {
                        oob_nonzero += 1;
                    }
                }
            }

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_sc_base, g_base, b_base, &mut a_base, 5, reps);
                    let w = time_kernel_us(stream, f_sc_wmma, g_wmma, b_wmma, &mut a_wmma, 5, reps);
                    (b, w)
                } else {
                    let w = time_kernel_us(stream, f_sc_wmma, g_wmma, b_wmma, &mut a_wmma, 5, reps);
                    let b = time_kernel_us(stream, f_sc_base, g_base, b_base, &mut a_base, 5, reps);
                    (b, w)
                };
                match (rb, rw) {
                    (Ok(b), Ok(w)) => {
                        tb[r] = b;
                        tw[r] = w;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("1B T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let wmma_us = median_f64(&mut tw);
            println!(
                "  {:>4} | {:>3} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>10.3e}",
                t,
                tpw,
                gx,
                base_us,
                wmma_us,
                base_us / wmma_us,
                max_abs
            );

            let ok = non_finite == 0 && oob_nonzero == 0 && max_abs < 1e-4;
            tally.check(
                &format!(
                    "1B qsa_score_pages T={t}: max_abs={max_abs:.3e}, oob_nz={oob_nonzero}, non_finite={non_finite}"
                ),
                ok,
            );
        }

        // ---- 1C: ferrite_qsa_select_top512 vs exact CPU reference ----
        println!(
            "\n--- 1C: qsa_select_top512 vs exact CPU reference (n_pages=15000, max_pages=16384) ---"
        );
        // Exercise both pos%4 == 3 (no tail) and pos%4 != 3 (tail page included), plus
        // both vec4-aligned (15000) and non-vec4-aligned (14999) n_complete lengths.
        let pos_1c: Vec<u32> = (0..T_MAX)
            .map(|t| match t % 4 {
                0 => (N_PAGES as u32) * 4 - 1, // 59999: n_complete=15000, pos%4=3 (no tail)
                1 => (N_PAGES as u32) * 4,     // 60000: n_complete=15000, pos%4=0 (tail=15000)
                2 => (N_PAGES as u32) * 4 - 5, // 59995: n_complete=14999, pos%4=3 (scalar tail)
                _ => (N_PAGES as u32) * 4 - 4, // 59996: n_complete=14999, pos%4=0 (tail=14999)
            })
            .collect();

        if let Err(e) = htod_slice(rt, stream, p_pos, &pos_1c).and_then(|_| stream.synchronize()) {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 1C pos upload: {e}"));
            return;
        }

        let dist_names = [
            "a_rand_pos",
            "b_sparse90_zeros",
            "c_all_zeros",
            "d_clustered_msb_fallback",
        ];
        let sentinel_sel = vec![-999i32; T_MAX * BUDGET];
        let sentinel_num = vec![0xDEAD_BEEFu32; T_MAX];

        println!(
            "  {:>4} | {:<24} | {:>10} | {:>12}",
            "T", "distribution", "time (us)", "cpu_check"
        );
        for &t in &[8usize, 32] {
            for (dist_idx, &dist_name) in dist_names.iter().enumerate() {
                let host_scores = fill_top512_scores(dist_idx, t, MAX_PAGES, &pos_1c[..t]);
                let mut a_sel = KernelArgs::new();
                a_sel
                    .push(p_scores_base)
                    .push(p_pos)
                    .push(p_sel_pages)
                    .push(p_num_sel)
                    .push(MAX_PAGES as u32);
                let grid = [t as u32, 1, 1];
                let block = [256u32, 1, 1];

                let run_res = htod_slice(rt, stream, p_scores_base, &host_scores)
                    .and_then(|_| htod_slice(rt, stream, p_sel_pages, &sentinel_sel[..t * BUDGET]))
                    .and_then(|_| htod_slice(rt, stream, p_num_sel, &sentinel_num[..t]))
                    .and_then(|_| stream.synchronize())
                    .and_then(|_| {
                        launch_kernel(f_top512, grid, block, 0, stream.handle(), &mut a_sel)
                    })
                    .and_then(|_| stream.synchronize());
                if let Err(e) = run_res {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1C T={t} {dist_name} launch: {e}"));
                    return;
                }

                let gpu_sel = match dtoh_vec::<i32>(rt, stream, p_sel_pages, t * BUDGET) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("1C T={t} {dist_name} dtoh sel: {e}"));
                        return;
                    }
                };
                let gpu_num = match dtoh_vec::<u32>(rt, stream, p_num_sel, t) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("1C T={t} {dist_name} dtoh num: {e}"));
                        return;
                    }
                };

                let mut first_err: Option<String> = None;
                for tok in 0..t {
                    let row = &host_scores[tok * MAX_PAGES..(tok + 1) * MAX_PAGES];
                    let sel_row = &gpu_sel[tok * BUDGET..(tok + 1) * BUDGET];
                    if let Err(msg) = verify_top512_cpu(row, pos_1c[tok], sel_row, gpu_num[tok]) {
                        first_err = Some(format!("tok={tok}: {msg}"));
                        break;
                    }
                }

                let reps = 50usize;
                let mut times = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    match time_kernel_us(stream, f_top512, grid, block, &mut a_sel, 5, reps) {
                        Ok(us) => times[r] = us,
                        Err(e) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("1C T={t} {dist_name} timing: {e}"));
                            return;
                        }
                    }
                }
                let med_us = median_f64(&mut times);
                let ok = first_err.is_none();
                println!(
                    "  {:>4} | {:<24} | {:>10.2} | {:>12}",
                    t,
                    dist_name,
                    med_us,
                    if ok { "EXACT" } else { "MISMATCH" }
                );
                if let Some(err) = first_err {
                    tally.check(&format!("1C select_top512 T={t} {dist_name}: {err}"), false);
                } else {
                    tally.check(
                        &format!("1C select_top512 T={t} {dist_name} ({med_us:.2} us)"),
                        true,
                    );
                }
            }
        }
    }

    // ---- 1D (Wave 82): ferrite_qsa_index_bkey_update_bf16 parallel vs sequential ----
    {
        println!(
            "\n--- 1D (Wave 82): qsa_index_bkey_update_bf16 parallel vs sequential (0 B bit-exact) ---"
        );
        let f_bkey = match kernels.kernel("ferrite_qsa_index_bkey_update_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_qsa_index_bkey_update_bf16: {e}"));
                return;
            }
        };

        const T_MAX: usize = 1024;
        const QK_WIDTH: usize = 640;
        const HEAD_DIM: usize = 128;
        const ROPE_ROWS: usize = 4096;
        const TAIL_SLOTS: usize = 16;
        const MAX_PAGES: usize = 8192;
        const ROPE_THETA: f32 = 1_000_000.0;
        const EPS: f32 = 1e-6;

        let bkey_parallel_gx = |n_tokens: u32| -> u32 {
            let mut gx = n_tokens.div_ceil(4) + 1;
            loop {
                let w = (gx as u64 * 4) % 2048;
                if w != 0 && w <= 2016 {
                    break;
                }
                gx += 1;
            }
            gx
        };

        let cap = align_up(
            T_MAX * QK_WIDTH * 2
                + HEAD_DIM * 2
                + 2 * (ROPE_ROWS * 32 * 4)
                + T_MAX * 4
                + 2 * (TAIL_SLOTS * HEAD_DIM * 2)
                + 2 * (MAX_PAGES * HEAD_DIM * 2)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 1D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_qk = arena.take(T_MAX * QK_WIDTH * 2);
        let p_knorm = arena.take(HEAD_DIM * 2);
        let p_cos = arena.take(ROPE_ROWS * 32 * 4);
        let p_sin = arena.take(ROPE_ROWS * 32 * 4);
        let p_pos = arena.take(T_MAX * 4);
        let p_tail_seq = arena.take(TAIL_SLOTS * HEAD_DIM * 2);
        let p_tail_par = arena.take(TAIL_SLOTS * HEAD_DIM * 2);
        let p_blk_seq = arena.take(MAX_PAGES * HEAD_DIM * 2);
        let p_blk_par = arena.take(MAX_PAGES * HEAD_DIM * 2);

        let qk_host = synth_bf16(T_MAX * QK_WIDTH, 0x1D01, 0.75);
        let knorm_host = synth_bf16(HEAD_DIM, 0x1D02, 0.25);
        let tail_init = synth_bf16(TAIL_SLOTS * HEAD_DIM, 0x1D03, 0.5);
        let blk_sentinel = vec![0xA55Au16; MAX_PAGES * HEAD_DIM];
        let mut cos_host = vec![0.0f32; ROPE_ROWS * 32];
        let mut sin_host = vec![0.0f32; ROPE_ROWS * 32];
        for pos in 0..ROPE_ROWS {
            for pair in 0..32 {
                let exp_f = -(2.0f32 * pair as f32) / 64.0;
                let inv_freq = ROPE_THETA.powf(exp_f);
                let angle = (pos as f32) * inv_freq;
                let (s, c) = angle.sin_cos();
                cos_host[pos * 32 + pair] = c;
                sin_host[pos * 32 + pair] = s;
            }
        }

        if let Err(e) = htod_slice(rt, stream, p_qk, &qk_host)
            .and_then(|_| htod_slice(rt, stream, p_knorm, &knorm_host))
            .and_then(|_| htod_slice(rt, stream, p_cos, &cos_host))
            .and_then(|_| htod_slice(rt, stream, p_sin, &sin_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 1D static upload: {e}"));
            return;
        }

        println!(
            "  {:>6} | {:>4} | {:>4} | {:>10} | {:>10} | {:>8} | {:>10} | {:>11}",
            "pos0", "T", "gx", "seq (us)", "par (us)", "speedup", "blk_diff_B", "tail_diff_B"
        );

        for &(pos0, t) in &[
            (0u32, 256usize),
            (0u32, 1024usize),
            (30_001u32, 256usize),
            (30_001u32, 1024usize),
        ] {
            let pos_host: Vec<u32> = (0..t).map(|i| pos0 + i as u32).collect();
            let gx = bkey_parallel_gx(t as u32);
            let blk = [128u32, 1, 1];
            let g_seq = [1u32, 1, 1];
            let g_par = [gx, 1, 1];

            let mut a_seq = KernelArgs::new();
            a_seq
                .push(p_qk)
                .push(p_knorm)
                .push(p_cos)
                .push(p_sin)
                .push(p_pos)
                .push(p_tail_seq)
                .push(p_blk_seq)
                .push(t as u32)
                .push(MAX_PAGES as u32)
                .push(ROPE_THETA)
                .push(EPS);
            let mut a_par = KernelArgs::new();
            a_par
                .push(p_qk)
                .push(p_knorm)
                .push(p_cos)
                .push(p_sin)
                .push(p_pos)
                .push(p_tail_par)
                .push(p_blk_par)
                .push(t as u32)
                .push(MAX_PAGES as u32)
                .push(ROPE_THETA)
                .push(EPS);

            let run_res = htod_slice(rt, stream, p_pos, &pos_host)
                .and_then(|_| htod_slice(rt, stream, p_tail_seq, &tail_init))
                .and_then(|_| htod_slice(rt, stream, p_tail_par, &tail_init))
                .and_then(|_| htod_slice(rt, stream, p_blk_seq, &blk_sentinel))
                .and_then(|_| htod_slice(rt, stream, p_blk_par, &blk_sentinel))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_bkey, g_seq, blk, 0, stream.handle(), &mut a_seq))
                .and_then(|_| launch_kernel(f_bkey, g_par, blk, 0, stream.handle(), &mut a_par))
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("1D pos0={pos0} T={t} launch: {e}"));
                return;
            }

            let blk_seq = match dtoh_vec::<u16>(rt, stream, p_blk_seq, MAX_PAGES * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1D pos0={pos0} T={t} dtoh blk_seq: {e}"));
                    return;
                }
            };
            let blk_par = match dtoh_vec::<u16>(rt, stream, p_blk_par, MAX_PAGES * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1D pos0={pos0} T={t} dtoh blk_par: {e}"));
                    return;
                }
            };
            let tail_seq = match dtoh_vec::<u16>(rt, stream, p_tail_seq, TAIL_SLOTS * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1D pos0={pos0} T={t} dtoh tail_seq: {e}"));
                    return;
                }
            };
            let tail_par = match dtoh_vec::<u16>(rt, stream, p_tail_par, TAIL_SLOTS * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("1D pos0={pos0} T={t} dtoh tail_par: {e}"));
                    return;
                }
            };

            let blk_diff_b = diff_bytes_u16(&blk_seq, &blk_par);
            let tail_diff_b = diff_bytes_u16(&tail_seq, &tail_par);
            // Sanity: verify first completed page was actually updated away from sentinel.
            let first_complete_pos = pos0 + ((3u32.wrapping_sub(pos0 & 3)) & 3);
            let first_page = (first_complete_pos >> 2) as usize;
            let page_written = blk_seq[first_page * HEAD_DIM..(first_page + 1) * HEAD_DIM]
                != blk_sentinel[first_page * HEAD_DIM..(first_page + 1) * HEAD_DIM];

            let reps = 50usize;
            let mut ts = [0.0f64; ROUNDS];
            let mut tp = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rs, rp) = if r % 2 == 0 {
                    let s = time_kernel_us(stream, f_bkey, g_seq, blk, &mut a_seq, 5, reps);
                    let p = time_kernel_us(stream, f_bkey, g_par, blk, &mut a_par, 5, reps);
                    (s, p)
                } else {
                    let p = time_kernel_us(stream, f_bkey, g_par, blk, &mut a_par, 5, reps);
                    let s = time_kernel_us(stream, f_bkey, g_seq, blk, &mut a_seq, 5, reps);
                    (s, p)
                };
                match (rs, rp) {
                    (Ok(s), Ok(p)) => {
                        ts[r] = s;
                        tp[r] = p;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("1D pos0={pos0} T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let seq_us = median_f64(&mut ts);
            let par_us = median_f64(&mut tp);
            let speedup = seq_us / par_us;

            println!(
                "  {:>6} | {:>4} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>10} | {:>11}",
                pos0, t, gx, seq_us, par_us, speedup, blk_diff_b, tail_diff_b
            );
            tally.check(
                &format!(
                    "1D bkey_update pos0={pos0} T={t} (gx={gx}, {speedup:.2}x): blk_diff={blk_diff_b} B, tail_diff={tail_diff_b} B, written={page_written}"
                ),
                blk_diff_b == 0 && tail_diff_b == 0 && page_written,
            );
        }
    }
}

// ===========================================================================
// Suite 2: Fused GDN Prefill (`ferrite_gdn_recurrent.hip` + `ferrite_gdn_conv_scan.hip`)
// ===========================================================================

fn run_suite2_gdn_prefill(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 2: Fused GDN Prefill (ferrite_w81_gdn_prefill_fused & ferrite_w81_gdn_prefill_splitv vs baseline) ==="
    );

    let f_conv = match kernels.kernel("ferrite_gdn_conv1d_silu_exact") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_gdn_conv1d_silu_exact: {e}"));
            return;
        }
    };
    let f_rec = match kernels.kernel("ferrite_gdn_recurrent_exact") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_gdn_recurrent_exact: {e}"));
            return;
        }
    };
    let f_norm = match kernels.kernel("ferrite_gdn_norm_gate_had_i8_batched") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_gdn_norm_gate_had_i8_batched: {e}"));
            return;
        }
    };
    let f_fused = match kernels.kernel("ferrite_w81_gdn_prefill_fused") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_gdn_prefill_fused: {e}"));
            return;
        }
    };
    let f_splitv = match kernels.kernel("ferrite_w81_gdn_prefill_splitv") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_gdn_prefill_splitv: {e}"));
            return;
        }
    };
    let f_wy_prep = match kernels.kernel("ferrite_w81_gdn_wy_prep_c64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_gdn_wy_prep_c64: {e}"));
            return;
        }
    };
    let f_wy_kkt = match kernels.kernel("ferrite_w81_gdn_wy_kkt_c64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_gdn_wy_kkt_c64: {e}"));
            return;
        }
    };
    let f_wy_scan = match kernels.kernel("ferrite_w81_gdn_wy_scan_c64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_gdn_wy_scan_c64: {e}"));
            return;
        }
    };

    const N_K_HEADS: usize = 16;
    const N_V_HEADS: usize = 32;
    const HEAD_DIM: usize = 128;
    const V_DIM: usize = N_V_HEADS * HEAD_DIM; // 4096
    const CONV_CH: usize = 8192;
    const X_ROW_STRIDE: usize = 12_288; // conv_ch (8192) + z (4096)
    const T_MAX: usize = 256;
    const STATE_EL: usize = N_V_HEADS * HEAD_DIM * HEAD_DIM; // 524,288 f32 = 2 MiB
    const Q_SCALE: f32 = 0.08838834764831845; // 1 / sqrt(128)
    const L2_EPS: f32 = 1e-6;
    const SP_THR: f32 = 20.0;
    const N_EPS: f32 = 1e-6;
    const ACT_SIGMOID: u32 = 1;

    let cap = align_up(
        64 // ctrl
            + T_MAX * X_ROW_STRIDE * 2 // x (includes z at +CONV_CH)
            + CONV_CH * 4 * 2 // w_bf16
            + CONV_CH * 4 // bias
            + 4 * (3 * CONV_CH * 2) // hist_base + hist_fused + hist_splitv + hist_wy
            + T_MAX * CONV_CH * 2 // qkv_conv
            + T_MAX * 2 * N_V_HEADS * 4 // ab
            + N_V_HEADS * 4 // a_log
            + N_V_HEADS * 4 // dt_bias
            + HEAD_DIM * 4 // norm_w
            + 4 * (STATE_EL * 4) // state_base + state_fused + state_splitv + state_wy
            + 3 * (T_MAX * V_DIM * 2) // orow + orow_splitv + orow_wy
            + 4 * (T_MAX * V_DIM) // out_i8_base + out_i8_fused + out_i8_splitv + out_i8_wy
            + 4 * (T_MAX * N_V_HEADS * 4) // out_sc_base + out_sc_fused + out_sc_splitv + out_sc_wy
            + T_MAX * CONV_CH * 2 // conv_out (WY)
            + T_MAX * N_V_HEADS * 4 // wy_g_f32
            + T_MAX * N_V_HEADS * 4 // wy_beta_f32
            + T_MAX * N_V_HEADS * 64 * 2 // wy_a_bf16
            + 65_536,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 2 VramBuffer::alloc: {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_ctrl = arena.take(64);
    let p_x = arena.take(T_MAX * X_ROW_STRIDE * 2);
    let p_z = p_x + (CONV_CH * 2) as u64;
    let p_w = arena.take(CONV_CH * 4 * 2);
    let p_bias = arena.take(CONV_CH * 4);
    let p_hist_base = arena.take(3 * CONV_CH * 2);
    let p_hist_fused = arena.take(3 * CONV_CH * 2);
    let p_hist_splitv = arena.take(3 * CONV_CH * 2);
    let p_hist_wy = arena.take(3 * CONV_CH * 2);
    let p_qkv_conv = arena.take(T_MAX * CONV_CH * 2);
    let p_ab = arena.take(T_MAX * 2 * N_V_HEADS * 4);
    let p_a_log = arena.take(N_V_HEADS * 4);
    let p_dt_bias = arena.take(N_V_HEADS * 4);
    let p_norm_w = arena.take(HEAD_DIM * 4);
    let p_state_base = arena.take(STATE_EL * 4);
    let p_state_fused = arena.take(STATE_EL * 4);
    let p_state_splitv = arena.take(STATE_EL * 4);
    let p_state_wy = arena.take(STATE_EL * 4);
    let p_orow = arena.take(T_MAX * V_DIM * 2);
    let p_orow_splitv = arena.take(T_MAX * V_DIM * 2);
    let p_orow_wy = arena.take(T_MAX * V_DIM * 2);
    let p_oi8_base = arena.take(T_MAX * V_DIM);
    let p_oi8_fused = arena.take(T_MAX * V_DIM);
    let p_oi8_splitv = arena.take(T_MAX * V_DIM);
    let p_oi8_wy = arena.take(T_MAX * V_DIM);
    let p_osc_base = arena.take(T_MAX * N_V_HEADS * 4);
    let p_osc_fused = arena.take(T_MAX * N_V_HEADS * 4);
    let p_osc_splitv = arena.take(T_MAX * N_V_HEADS * 4);
    let p_osc_wy = arena.take(T_MAX * N_V_HEADS * 4);
    let p_conv_out = arena.take(T_MAX * CONV_CH * 2);
    let p_wy_g = arena.take(T_MAX * N_V_HEADS * 4);
    let p_wy_beta = arena.take(T_MAX * N_V_HEADS * 4);
    let p_wy_a = arena.take(T_MAX * N_V_HEADS * 64 * 2);

    // Deterministic synthetic GDN inputs & initial states.
    let x_host = synth_bf16(T_MAX * X_ROW_STRIDE, 0x2001, 0.75);
    let w_host = synth_bf16(CONV_CH * 4, 0x2002, 0.5);
    let bias_host = synth_f32(CONV_CH, 0x2003, -0.1, 0.1);
    let hist_init = synth_bf16(3 * CONV_CH, 0x2004, 0.5);
    let ab_host = synth_f32(T_MAX * 2 * N_V_HEADS, 0x2005, -2.0, 2.0);
    let a_log_host = synth_f32(N_V_HEADS, 0x2006, -2.0, 0.5);
    let dt_bias_host = synth_f32(N_V_HEADS, 0x2007, -1.0, 1.0);
    let norm_w_host = synth_f32(HEAD_DIM, 0x2008, 0.5, 1.5);
    let state_init = synth_f32(STATE_EL, 0x2009, -0.05, 0.05);

    if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
        .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
        .and_then(|_| htod_slice(rt, stream, p_bias, &bias_host))
        .and_then(|_| htod_slice(rt, stream, p_ab, &ab_host))
        .and_then(|_| htod_slice(rt, stream, p_a_log, &a_log_host))
        .and_then(|_| htod_slice(rt, stream, p_dt_bias, &dt_bias_host))
        .and_then(|_| htod_slice(rt, stream, p_norm_w, &norm_w_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 2 static upload: {e}"));
        return;
    }

    println!(
        "  {:>4} | {:>10} | {:>10} | {:>11} | {:>8} | {:>8} | {:>8} | {:>10} | {:>10} | {:>10} | {:>14}",
        "T",
        "base (us)",
        "fused (us)",
        "splitv (us)",
        "fuse/b",
        "splv/b",
        "splv/f",
        "base x30ms",
        "fuse x30ms",
        "splv x30ms",
        "diffs(f/s)"
    );

    for &t in &[32usize, 128, 256] {
        let ctrl = StepControlSlot {
            batch_tokens: t as u32,
            ..StepControlSlot::default()
        };

        // Reset all three mutable state/history pairs identically for parity check.
        if let Err(e) = htod_slice(rt, stream, p_ctrl, &[ctrl])
            .and_then(|_| htod_slice(rt, stream, p_hist_base, &hist_init))
            .and_then(|_| htod_slice(rt, stream, p_hist_fused, &hist_init))
            .and_then(|_| htod_slice(rt, stream, p_hist_splitv, &hist_init))
            .and_then(|_| htod_slice(rt, stream, p_state_base, &state_init))
            .and_then(|_| htod_slice(rt, stream, p_state_fused, &state_init))
            .and_then(|_| htod_slice(rt, stream, p_state_splitv, &state_init))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 2 T={t} state reset: {e}"));
            return;
        }

        // Pre-build the T per-token conv KernelArgs for the baseline path.
        let mut conv_args_vec: Vec<KernelArgs> = Vec::with_capacity(t);
        for tok in 0..t {
            let mut a = KernelArgs::new();
            a.push(p_x + (tok * X_ROW_STRIDE * 2) as u64)
                .push(p_w)
                .push(p_bias)
                .push(p_hist_base)
                .push(p_qkv_conv + (tok * CONV_CH * 2) as u64)
                .push(CONV_CH as u32)
                .push(1u32);
            conv_args_vec.push(a);
        }
        let g_conv = [(CONV_CH as u32).div_ceil(32), 1, 1];
        let b_conv = [32u32, 1, 1];

        let mut a_rec = KernelArgs::new();
        a_rec
            .push(p_ctrl)
            .push(p_qkv_conv)
            .push(p_z)
            .push(p_ab)
            .push(p_a_log)
            .push(p_dt_bias)
            .push(p_state_base)
            .push(p_orow)
            .push(N_K_HEADS as u32)
            .push(CONV_CH as u32)
            .push(Q_SCALE)
            .push(L2_EPS)
            .push(SP_THR);
        let g_rec = [4u32, N_V_HEADS as u32, 1];
        let b_rec = [128u32, 1, 1];

        let make_norm_args = |orow_ptr: u64, oi8_ptr: u64, osc_ptr: u64| -> KernelArgs {
            let mut a = KernelArgs::new();
            a.push(orow_ptr)
                .push(p_z)
                .push(p_norm_w)
                .push(oi8_ptr)
                .push(osc_ptr)
                .push(N_V_HEADS as u32)
                .push(N_EPS)
                .push(ACT_SIGMOID)
                .push(X_ROW_STRIDE as u64)
                .push(V_DIM as u64)
                .push(N_V_HEADS as u64);
            a
        };
        let mut a_norm = make_norm_args(p_orow, p_oi8_base, p_osc_base);
        let mut a_norm_splitv = make_norm_args(p_orow_splitv, p_oi8_splitv, p_osc_splitv);
        let g_norm = [N_V_HEADS as u32, t as u32, 1];
        let b_norm = [32u32, 1, 1];

        let mut a_fused = KernelArgs::new();
        a_fused
            .push(p_ctrl)
            .push(p_x)
            .push(p_w)
            .push(p_bias)
            .push(p_hist_fused)
            .push(X_ROW_STRIDE as u64)
            .push(CONV_CH as u32)
            .push(p_z)
            .push(p_ab)
            .push(p_a_log)
            .push(p_dt_bias)
            .push(p_state_fused)
            .push(p_norm_w)
            .push(p_oi8_fused)
            .push(p_osc_fused)
            .push(N_K_HEADS as u32)
            .push(Q_SCALE)
            .push(L2_EPS)
            .push(SP_THR)
            .push(N_EPS)
            .push(ACT_SIGMOID);
        let g_fused = [N_V_HEADS as u32, 1, 1];
        let b_fused = [256u32, 1, 1];

        let mut a_splitv = KernelArgs::new();
        a_splitv
            .push(p_ctrl)
            .push(p_x)
            .push(p_w)
            .push(p_bias)
            .push(p_hist_splitv)
            .push(X_ROW_STRIDE as u64)
            .push(CONV_CH as u32)
            .push(p_ab)
            .push(p_a_log)
            .push(p_dt_bias)
            .push(p_state_splitv)
            .push(p_orow_splitv)
            .push(N_K_HEADS as u32)
            .push(Q_SCALE)
            .push(L2_EPS)
            .push(SP_THR);
        let g_splitv = [4u32, N_V_HEADS as u32, 1];
        let b_splitv = [128u32, 1, 1];

        // Parity execution: baseline, fused, then splitv + norm.
        let run_res = (|| -> Result<(), HalError> {
            for ca in conv_args_vec.iter_mut() {
                launch_kernel(f_conv, g_conv, b_conv, 0, stream.handle(), ca)?;
            }
            launch_kernel(f_rec, g_rec, b_rec, 0, stream.handle(), &mut a_rec)?;
            launch_kernel(f_norm, g_norm, b_norm, 0, stream.handle(), &mut a_norm)?;
            launch_kernel(f_fused, g_fused, b_fused, 0, stream.handle(), &mut a_fused)?;
            launch_kernel(f_splitv, g_splitv, b_splitv, 0, stream.handle(), &mut a_splitv)?;
            launch_kernel(f_norm, g_norm, b_norm, 0, stream.handle(), &mut a_norm_splitv)?;
            stream.synchronize()
        })();
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 2 T={t} parity launch: {e}"));
            return;
        }

        let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_base, t * V_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh oi8_base: {e}"));
                return;
            }
        };
        let oi8_f = match dtoh_vec::<i8>(rt, stream, p_oi8_fused, t * V_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh oi8_fused: {e}"));
                return;
            }
        };
        let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_base, t * N_V_HEADS) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh osc_base: {e}"));
                return;
            }
        };
        let osc_f = match dtoh_vec::<f32>(rt, stream, p_osc_fused, t * N_V_HEADS) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh osc_fused: {e}"));
                return;
            }
        };
        let st_b = match dtoh_vec::<f32>(rt, stream, p_state_base, STATE_EL) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh state_base: {e}"));
                return;
            }
        };
        let st_f = match dtoh_vec::<f32>(rt, stream, p_state_fused, STATE_EL) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh state_fused: {e}"));
                return;
            }
        };
        let h_b = match dtoh_vec::<u16>(rt, stream, p_hist_base, 3 * CONV_CH) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh hist_base: {e}"));
                return;
            }
        };
        let h_f = match dtoh_vec::<u16>(rt, stream, p_hist_fused, 3 * CONV_CH) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh hist_fused: {e}"));
                return;
            }
        };
        let oi8_s = match dtoh_vec::<i8>(rt, stream, p_oi8_splitv, t * V_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh oi8_splitv: {e}"));
                return;
            }
        };
        let osc_s = match dtoh_vec::<f32>(rt, stream, p_osc_splitv, t * N_V_HEADS) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh osc_splitv: {e}"));
                return;
            }
        };
        let st_s = match dtoh_vec::<f32>(rt, stream, p_state_splitv, STATE_EL) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh state_splitv: {e}"));
                return;
            }
        };
        let h_s = match dtoh_vec::<u16>(rt, stream, p_hist_splitv, 3 * CONV_CH) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2 T={t} dtoh hist_splitv: {e}"));
                return;
            }
        };

        let d_oi8 = diff_bytes_i8(&oi8_b, &oi8_f);
        let d_osc = diff_bytes_f32(&osc_b, &osc_f);
        let d_st = diff_bytes_f32(&st_b, &st_f);
        let d_hist = diff_bytes_u16(&h_b, &h_f);
        let total_diffs = d_oi8 + d_osc + d_st + d_hist;

        let d_oi8_s = diff_bytes_i8(&oi8_b, &oi8_s);
        let d_osc_s = diff_bytes_f32(&osc_b, &osc_s);
        let d_st_s = diff_bytes_f32(&st_b, &st_s);
        let d_hist_s = diff_bytes_u16(&h_b, &h_s);
        let total_diffs_s = d_oi8_s + d_osc_s + d_st_s + d_hist_s;

        // Interleaved 5-round timing.
        let reps = if t <= 32 { 20 } else { 10 };
        let mut t_base = [0.0f64; ROUNDS];
        let mut t_fused = [0.0f64; ROUNDS];
        let mut t_splitv = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let run_base_round = |st: &HipStreamGuard,
                                  ca: &mut [KernelArgs],
                                  ar: &mut KernelArgs,
                                  an: &mut KernelArgs|
             -> Result<f64, HalError> {
                time_closure_us(st, 3, reps, || {
                    for c in ca.iter_mut() {
                        launch_kernel(f_conv, g_conv, b_conv, 0, st.handle(), c)?;
                    }
                    launch_kernel(f_rec, g_rec, b_rec, 0, st.handle(), ar)?;
                    launch_kernel(f_norm, g_norm, b_norm, 0, st.handle(), an)
                })
            };
            let run_splitv_round = |st: &HipStreamGuard,
                                    asv: &mut KernelArgs,
                                    ans: &mut KernelArgs|
             -> Result<f64, HalError> {
                time_closure_us(st, 3, reps, || {
                    launch_kernel(f_splitv, g_splitv, b_splitv, 0, st.handle(), asv)?;
                    launch_kernel(f_norm, g_norm, b_norm, 0, st.handle(), ans)
                })
            };
            let (rb, rf, rs) = match r % 3 {
                0 => {
                    let b = run_base_round(stream, &mut conv_args_vec, &mut a_rec, &mut a_norm);
                    let f = time_kernel_us(stream, f_fused, g_fused, b_fused, &mut a_fused, 3, reps);
                    let s = run_splitv_round(stream, &mut a_splitv, &mut a_norm_splitv);
                    (b, f, s)
                }
                1 => {
                    let f = time_kernel_us(stream, f_fused, g_fused, b_fused, &mut a_fused, 3, reps);
                    let s = run_splitv_round(stream, &mut a_splitv, &mut a_norm_splitv);
                    let b = run_base_round(stream, &mut conv_args_vec, &mut a_rec, &mut a_norm);
                    (b, f, s)
                }
                _ => {
                    let s = run_splitv_round(stream, &mut a_splitv, &mut a_norm_splitv);
                    let b = run_base_round(stream, &mut conv_args_vec, &mut a_rec, &mut a_norm);
                    let f = time_kernel_us(stream, f_fused, g_fused, b_fused, &mut a_fused, 3, reps);
                    (b, f, s)
                }
            };
            match (rb, rf, rs) {
                (Ok(b), Ok(f), Ok(s)) => {
                    t_base[r] = b;
                    t_fused[r] = f;
                    t_splitv[r] = s;
                }
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 2 T={t} timing: {e}"));
                    return;
                }
            }
        }
        let base_us = median_f64(&mut t_base);
        let fused_us = median_f64(&mut t_fused);
        let splitv_us = median_f64(&mut t_splitv);
        let sp_fused_base = base_us / fused_us;
        let sp_splitv_base = base_us / splitv_us;
        let sp_splitv_fused = fused_us / splitv_us;
        println!(
            "  {:>4} | {:>10.2} | {:>10.2} | {:>11.2} | {:>7.2}x | {:>7.2}x | {:>7.2}x | {:>10.3} | {:>10.3} | {:>10.3} | {:>14}",
            t,
            base_us,
            fused_us,
            splitv_us,
            sp_fused_base,
            sp_splitv_base,
            sp_splitv_fused,
            base_us * 30.0 / 1000.0,
            fused_us * 30.0 / 1000.0,
            splitv_us * 30.0 / 1000.0,
            format!("{total_diffs}/{total_diffs_s}")
        );

        tally.check(
            &format!(
                "2 GDN prefill T={t} BIT-EXACT: out_i8={d_oi8}B, out_scales={d_osc}B, state={d_st}B, conv_hist={d_hist}B"
            ),
            total_diffs == 0,
        );
        tally.check(
            &format!(
                "2 GDN prefill splitv T={t} BIT-EXACT: out_i8={d_oi8_s}B, out_scales={d_osc_s}B, state={d_st_s}B, conv_hist={d_hist_s}B, vs_base={sp_splitv_base:.2}x, vs_fused={sp_splitv_fused:.2}x"
            ),
            total_diffs_s == 0,
        );
    }

    // ---- 2B: C=64 Chunked WY BF16-WMMA GDN Prefill vs ferrite_w81_gdn_prefill_fused ----
    println!(
        "\n--- 2B: C=64 Chunked WY GDN Prefill (wy_prep_c64 -> wy_kkt_c64 -> wy_scan_c64 -> norm_gate_had_i8) vs fused ---"
    );
    println!(
        "  {:>4} | {:>10} | {:>11} | {:>10} | {:>8} | {:>12} | {:>12} | {:>10}",
        "T",
        "fused (us)",
        "wy_total(us)",
        "wy x30ms",
        "fused/wy",
        "state rel_l2",
        "out rel_l2",
        "hist_diffs"
    );

    for &t in &[64usize, 77, 128, 256] {
        let ctrl = StepControlSlot {
            batch_tokens: t as u32,
            ..StepControlSlot::default()
        };

        if let Err(e) = htod_slice(rt, stream, p_ctrl, &[ctrl])
            .and_then(|_| htod_slice(rt, stream, p_hist_fused, &hist_init))
            .and_then(|_| htod_slice(rt, stream, p_hist_wy, &hist_init))
            .and_then(|_| htod_slice(rt, stream, p_state_fused, &state_init))
            .and_then(|_| htod_slice(rt, stream, p_state_wy, &state_init))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 2B T={t} state reset: {e}"));
            return;
        }

        let mut a_fused = KernelArgs::new();
        a_fused
            .push(p_ctrl)
            .push(p_x)
            .push(p_w)
            .push(p_bias)
            .push(p_hist_fused)
            .push(X_ROW_STRIDE as u64)
            .push(CONV_CH as u32)
            .push(p_z)
            .push(p_ab)
            .push(p_a_log)
            .push(p_dt_bias)
            .push(p_state_fused)
            .push(p_norm_w)
            .push(p_oi8_fused)
            .push(p_osc_fused)
            .push(N_K_HEADS as u32)
            .push(Q_SCALE)
            .push(L2_EPS)
            .push(SP_THR)
            .push(N_EPS)
            .push(ACT_SIGMOID);
        let g_fused = [N_V_HEADS as u32, 1, 1];
        let b_fused = [256u32, 1, 1];

        let mut a_wy_prep = KernelArgs::new();
        a_wy_prep
            .push(p_ctrl)
            .push(p_x)
            .push(p_w)
            .push(p_bias)
            .push(p_hist_wy)
            .push(p_ab)
            .push(p_a_log)
            .push(p_dt_bias)
            .push(p_conv_out)
            .push(p_wy_g)
            .push(p_wy_beta)
            .push(X_ROW_STRIDE as u64)
            .push(CONV_CH as u32)
            .push(N_K_HEADS as u32)
            .push(N_V_HEADS as u32)
            .push(L2_EPS)
            .push(SP_THR);
        let g_wy_prep = [64u32, (t as u32).div_ceil(64), 1];
        let b_wy_prep = [128u32, 1, 1];

        let mut a_wy_kkt = KernelArgs::new();
        a_wy_kkt
            .push(p_ctrl)
            .push(p_conv_out)
            .push(p_wy_g)
            .push(p_wy_beta)
            .push(p_wy_a)
            .push(N_K_HEADS as u32)
            .push(N_V_HEADS as u32)
            .push(CONV_CH as u32);
        let g_wy_kkt = [(t as u32).div_ceil(64), N_K_HEADS as u32, 1];
        let b_wy_kkt = [128u32, 1, 1];

        let mut a_wy_scan = KernelArgs::new();
        a_wy_scan
            .push(p_ctrl)
            .push(p_conv_out)
            .push(p_wy_g)
            .push(p_wy_beta)
            .push(p_wy_a)
            .push(p_state_wy)
            .push(p_orow_wy)
            .push(N_K_HEADS as u32)
            .push(N_V_HEADS as u32)
            .push(CONV_CH as u32)
            .push(Q_SCALE);
        let g_wy_scan = [2u32, N_V_HEADS as u32, 1];
        let b_wy_scan = [256u32, 1, 1];

        let mut a_wy_norm = KernelArgs::new();
        a_wy_norm
            .push(p_orow_wy)
            .push(p_z)
            .push(p_norm_w)
            .push(p_oi8_wy)
            .push(p_osc_wy)
            .push(N_V_HEADS as u32)
            .push(N_EPS)
            .push(ACT_SIGMOID)
            .push(X_ROW_STRIDE as u64)
            .push(V_DIM as u64)
            .push(N_V_HEADS as u64);
        let g_wy_norm = [N_V_HEADS as u32, t as u32, 1];
        let b_wy_norm = [32u32, 1, 1];

        let run_res = (|| -> Result<(), HalError> {
            launch_kernel(f_fused, g_fused, b_fused, 0, stream.handle(), &mut a_fused)?;
            launch_kernel(f_wy_prep, g_wy_prep, b_wy_prep, 0, stream.handle(), &mut a_wy_prep)?;
            launch_kernel(f_wy_kkt, g_wy_kkt, b_wy_kkt, 0, stream.handle(), &mut a_wy_kkt)?;
            launch_kernel(f_wy_scan, g_wy_scan, b_wy_scan, 0, stream.handle(), &mut a_wy_scan)?;
            launch_kernel(f_norm, g_wy_norm, b_wy_norm, 0, stream.handle(), &mut a_wy_norm)?;
            stream.synchronize()
        })();
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 2B T={t} parity launch: {e}"));
            return;
        }

        let oi8_f = match dtoh_vec::<i8>(rt, stream, p_oi8_fused, t * V_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh oi8_fused: {e}"));
                return;
            }
        };
        let osc_f = match dtoh_vec::<f32>(rt, stream, p_osc_fused, t * N_V_HEADS) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh osc_fused: {e}"));
                return;
            }
        };
        let st_f = match dtoh_vec::<f32>(rt, stream, p_state_fused, STATE_EL) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh state_fused: {e}"));
                return;
            }
        };
        let h_f = match dtoh_vec::<u16>(rt, stream, p_hist_fused, 3 * CONV_CH) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh hist_fused: {e}"));
                return;
            }
        };
        let oi8_w = match dtoh_vec::<i8>(rt, stream, p_oi8_wy, t * V_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh oi8_wy: {e}"));
                return;
            }
        };
        let osc_w = match dtoh_vec::<f32>(rt, stream, p_osc_wy, t * N_V_HEADS) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh osc_wy: {e}"));
                return;
            }
        };
        let st_w = match dtoh_vec::<f32>(rt, stream, p_state_wy, STATE_EL) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh state_wy: {e}"));
                return;
            }
        };
        let h_w = match dtoh_vec::<u16>(rt, stream, p_hist_wy, 3 * CONV_CH) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 2B T={t} dtoh hist_wy: {e}"));
                return;
            }
        };

        let d_hist_wy = diff_bytes_u16(&h_f, &h_w);

        let mut st_err2 = 0.0f64;
        let mut st_ref2 = 0.0f64;
        let mut st_max_abs = 0.0f32;
        let mut st_nf = 0usize;
        for (&a, &b) in st_f.iter().zip(st_w.iter()) {
            if !a.is_finite() || !b.is_finite() {
                st_nf += 1;
                continue;
            }
            let diff = (a - b) as f64;
            st_err2 += diff * diff;
            st_ref2 += (a as f64) * (a as f64);
            st_max_abs = st_max_abs.max((a - b).abs());
        }
        let state_rel_l2 = (st_err2 / st_ref2.max(1e-24)).sqrt();

        let mut out_err2 = 0.0f64;
        let mut out_ref2 = 0.0f64;
        let mut out_max_abs = 0.0f32;
        let mut out_nf = 0usize;
        for tok in 0..t {
            for hv in 0..N_V_HEADS {
                let sf = osc_f[tok * N_V_HEADS + hv];
                let sw = osc_w[tok * N_V_HEADS + hv];
                if !sf.is_finite() || !sw.is_finite() {
                    out_nf += 1;
                    continue;
                }
                let base_idx = tok * V_DIM + hv * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    let vf = oi8_f[base_idx + d] as f32 * sf;
                    let vw = oi8_w[base_idx + d] as f32 * sw;
                    let diff = (vf - vw) as f64;
                    out_err2 += diff * diff;
                    out_ref2 += (vf as f64) * (vf as f64);
                    out_max_abs = out_max_abs.max((vf - vw).abs());
                }
            }
        }
        let out_rel_l2 = (out_err2 / out_ref2.max(1e-24)).sqrt();

        // Interleaved 5-round timing: fused vs WY pipeline.
        let reps = 10usize;
        let mut t_fused = [0.0f64; ROUNDS];
        let mut t_wy = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let mut run_wy_round = |st: &HipStreamGuard| -> Result<f64, HalError> {
                time_closure_us(st, 3, reps, || {
                    launch_kernel(f_wy_prep, g_wy_prep, b_wy_prep, 0, st.handle(), &mut a_wy_prep)?;
                    launch_kernel(f_wy_kkt, g_wy_kkt, b_wy_kkt, 0, st.handle(), &mut a_wy_kkt)?;
                    launch_kernel(f_wy_scan, g_wy_scan, b_wy_scan, 0, st.handle(), &mut a_wy_scan)?;
                    launch_kernel(f_norm, g_wy_norm, b_wy_norm, 0, st.handle(), &mut a_wy_norm)
                })
            };
            let (rf, rw) = if r % 2 == 0 {
                let f = time_kernel_us(stream, f_fused, g_fused, b_fused, &mut a_fused, 3, reps);
                let w = run_wy_round(stream);
                (f, w)
            } else {
                let w = run_wy_round(stream);
                let f = time_kernel_us(stream, f_fused, g_fused, b_fused, &mut a_fused, 3, reps);
                (f, w)
            };
            match (rf, rw) {
                (Ok(f), Ok(w)) => {
                    t_fused[r] = f;
                    t_wy[r] = w;
                }
                (Err(e), _) | (_, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 2B T={t} timing: {e}"));
                    return;
                }
            }
        }
        let fused_us = median_f64(&mut t_fused);
        let wy_us = median_f64(&mut t_wy);
        let wy_x30ms = wy_us * 30.0 / 1000.0;
        let sp_wy = fused_us / wy_us;

        println!(
            "  {:>4} | {:>10.2} | {:>11.2} | {:>10.3} | {:>7.2}x | {:>12.3e} | {:>12.3e} | {:>9}B",
            t, fused_us, wy_us, wy_x30ms, sp_wy, state_rel_l2, out_rel_l2, d_hist_wy
        );
        if t == 256 {
            let p_us = time_kernel_us(stream, f_wy_prep, g_wy_prep, b_wy_prep, &mut a_wy_prep, 3, reps).unwrap_or(0.0);
            let k_us = time_kernel_us(stream, f_wy_kkt, g_wy_kkt, b_wy_kkt, &mut a_wy_kkt, 3, reps).unwrap_or(0.0);
            let s_us = time_kernel_us(stream, f_wy_scan, g_wy_scan, b_wy_scan, &mut a_wy_scan, 3, reps).unwrap_or(0.0);
            let n_us = time_kernel_us(stream, f_norm, g_wy_norm, b_wy_norm, &mut a_wy_norm, 3, reps).unwrap_or(0.0);
            println!(
                "       WY T=256 breakdown: prep={p_us:.2}us ({:.2}ms) | kkt={k_us:.2}us ({:.2}ms) | scan={s_us:.2}us ({:.2}ms) | norm={n_us:.2}us ({:.2}ms)",
                p_us * 30.0 / 1000.0,
                k_us * 30.0 / 1000.0,
                s_us * 30.0 / 1000.0,
                n_us * 30.0 / 1000.0,
            );
        }

        tally.check(
            &format!(
                "2B GDN WY C=64 T={t}: conv_hist={d_hist_wy}B, state_rel_l2={state_rel_l2:.3e} (max_abs={st_max_abs:.3e}, nf={st_nf}), out_rel_l2={out_rel_l2:.3e} (max_abs={out_max_abs:.3e}, nf={out_nf}), {sp_wy:.2}x"
            ),
            d_hist_wy == 0
                && st_nf == 0
                && out_nf == 0
                && state_rel_l2 <= 2e-2
                && out_rel_l2 <= 2e-2,
        );
    }
}

// ===========================================================================
// Suite 3: QSA Exact Attention (`ferrite_attn_qsa_decode.hip`)
// ===========================================================================

fn run_suite3_qsa_attn(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 3: QSA Exact Attention (n_total_pages=15000, n_sel=512, causal boundary) ==="
    );

    let f_exact = match kernels.kernel("ferrite_attn_qsa_exact_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_attn_qsa_exact_i8: {e}"));
            return;
        }
    };
    let f_gqa8 = match kernels.kernel("ferrite_w81_attn_qsa_exact_gqa8_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_attn_qsa_exact_gqa8_i8: {e}"));
            return;
        }
    };
    let f_split = match kernels.kernel("ferrite_w79c_attn_qsa_exact_i8_splitkv4") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w79c_attn_qsa_exact_i8_splitkv4: {e}"));
            return;
        }
    };
    let f_wmma = match kernels.kernel("ferrite_w81_attn_qsa_exact_gqa8_wmma_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_attn_qsa_exact_gqa8_wmma_i8: {e}"));
            return;
        }
    };
    let f_pair = match kernels.kernel("ferrite_w81_attn_qsa_pair_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_attn_qsa_pair_i8: {e}"));
            return;
        }
    };

    const N_TOTAL_PAGES: usize = 15_000;
    const N_SEL: usize = 512;
    const N_Q_HEADS: usize = 16;
    const N_KV_HEADS: usize = 2;
    const PAGE_SLOTS: usize = 4;
    const HEAD_DIM: usize = 256;
    const QG_WIDTH: usize = 512;
    const T_MAX: usize = 256;
    const ATTN_SCALE: f32 = 0.0625; // 1 / sqrt(256)

    let kv_bytes = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS * HEAD_DIM; // 30,720,000 B
    let kv_sc_el = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS; // 120,000 f32
    let q_el = T_MAX * N_Q_HEADS * HEAD_DIM;
    let qg_el = T_MAX * N_Q_HEADS * QG_WIDTH;
    let sel_el = T_MAX * N_SEL;
    let oi8_el = T_MAX * N_Q_HEADS * HEAD_DIM;
    let osc_el = T_MAX * N_Q_HEADS * 2;

    let cap = align_up(
        2 * kv_bytes
            + 2 * kv_sc_el * 4
            + q_el * 2
            + qg_el * 2
            + sel_el * 4
            + T_MAX * 4
            + T_MAX * 4
            + 5 * oi8_el
            + 5 * osc_el * 4
            + 65_536,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 3 VramBuffer::alloc ({cap} B): {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_q = arena.take(q_el * 2);
    let p_qg = arena.take(qg_el * 2);
    let p_k_pages = arena.take(kv_bytes);
    let p_k_scales = arena.take(kv_sc_el * 4);
    let p_v_pages = arena.take(kv_bytes);
    let p_v_scales = arena.take(kv_sc_el * 4);
    let p_sel_pages = arena.take(sel_el * 4);
    let p_num_sel = arena.take(T_MAX * 4);
    let p_pos = arena.take(T_MAX * 4);
    let p_oi8_exact = arena.take(oi8_el);
    let p_osc_exact = arena.take(osc_el * 4);
    let p_oi8_gqa8 = arena.take(oi8_el);
    let p_osc_gqa8 = arena.take(osc_el * 4);
    let p_oi8_split = arena.take(oi8_el);
    let p_osc_split = arena.take(osc_el * 4);
    let p_oi8_wmma = arena.take(oi8_el);
    let p_osc_wmma = arena.take(osc_el * 4);
    let p_oi8_pair = arena.take(oi8_el);
    let p_osc_pair = arena.take(osc_el * 4);

    // Build realistic scattered KV pool + per-token non-contiguous page tables with
    // causal boundary page `pos_q / 4` (and cycling `pos_q % 4` in 0..4).
    let q_host = synth_bf16(q_el, 0x3001, 0.75);
    let qg_host = synth_bf16(qg_el, 0x3002, 1.0);
    let k_pages_host = synth_i8_sym(kv_bytes, 0x3003);
    let v_pages_host = synth_i8_sym(kv_bytes, 0x3004);
    let k_scales_host = synth_f32(kv_sc_el, 0x3005, 0.005, 0.02);
    let v_scales_host = synth_f32(kv_sc_el, 0x3006, 0.005, 0.02);

    let mut positions_host = Vec::with_capacity(T_MAX);
    let num_sel_host = vec![N_SEL as u32; T_MAX];
    let mut sel_pages_indep_host = vec![0i32; sel_el];
    let mut rng = Rng::new(0x3007);
    let mut page_pool: Vec<i32> = (0..(N_TOTAL_PAGES as i32)).collect();

    for tok in 0..T_MAX {
        // Place pos_q near the top of the 15000-page pool, cycling pos_q % 4 across 0..4.
        let pos_q = ((N_TOTAL_PAGES - 1) * PAGE_SLOTS - T_MAX + tok) as u32;
        positions_host.push(pos_q);
        let boundary_page = (pos_q / PAGE_SLOTS as u32) as usize;
        assert!(boundary_page < N_TOTAL_PAGES && boundary_page >= N_SEL);

        // Partial Fisher-Yates to draw 511 distinct non-contiguous pages in 0..boundary_page.
        let row = &mut sel_pages_indep_host[tok * N_SEL..(tok + 1) * N_SEL];
        for i in 0..(N_SEL - 1) {
            let j = i + (rng.next_u64() as usize) % (boundary_page - i);
            page_pool.swap(i, j);
            row[i] = page_pool[i];
        }
        // Include causal boundary page `pos_q / 4` and shuffle the 512 entries so the
        // boundary page lands at varying wave slots.
        row[N_SEL - 1] = boundary_page as i32;
        rng.shuffle(row);
        // Restore identity permutation before drawing the next token's pages.
        for (i, slot) in page_pool.iter_mut().enumerate() {
            *slot = i as i32;
        }
    }

    // Build realistic 65%-shared adjacent-query fixture (~350/512 shared pages between
    // consecutive tokens in shuffled order, exercising `__ballot`/`__ffs` lookahead dedup).
    let mut sel_pages_shared_host = vec![0i32; sel_el];
    let mut rng_sh = Rng::new(0x3008);
    let mut seen_tag = vec![0u32; N_TOTAL_PAGES];
    const SHARED_KEEP: usize = 350;
    for tok in 0..T_MAX {
        let pos_q = positions_host[tok];
        let boundary_page = (pos_q / PAGE_SLOTS as u32) as usize;
        let tag = (tok + 1) as u32;
        let mut row_tmp = [0i32; N_SEL];
        let mut filled = 0usize;

        if tok > 0 {
            let prev = &sel_pages_shared_host[(tok - 1) * N_SEL..tok * N_SEL];
            for &p in prev {
                if filled == SHARED_KEEP {
                    break;
                }
                let pu = p as usize;
                if pu < boundary_page && seen_tag[pu] != tag {
                    seen_tag[pu] = tag;
                    row_tmp[filled] = p;
                    filled += 1;
                }
            }
        }
        while filled < N_SEL - 1 {
            let cand = (rng_sh.next_u64() as usize) % boundary_page;
            if seen_tag[cand] != tag {
                seen_tag[cand] = tag;
                row_tmp[filled] = cand as i32;
                filled += 1;
            }
        }
        row_tmp[N_SEL - 1] = boundary_page as i32;
        rng_sh.shuffle(&mut row_tmp);
        sel_pages_shared_host[tok * N_SEL..(tok + 1) * N_SEL].copy_from_slice(&row_tmp);
    }
    // Realistic sorted 68%-shared fixture (matching ferrite_qsa_select_top512 ascending output order).
    let mut sel_pages_sorted_host = sel_pages_shared_host.clone();
    for tok in 0..T_MAX {
        sel_pages_sorted_host[tok * N_SEL..(tok + 1) * N_SEL].sort_unstable();
    }

    if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
        .and_then(|_| htod_slice(rt, stream, p_qg, &qg_host))
        .and_then(|_| htod_slice(rt, stream, p_k_pages, &k_pages_host))
        .and_then(|_| htod_slice(rt, stream, p_k_scales, &k_scales_host))
        .and_then(|_| htod_slice(rt, stream, p_v_pages, &v_pages_host))
        .and_then(|_| htod_slice(rt, stream, p_v_scales, &v_scales_host))
        .and_then(|_| htod_slice(rt, stream, p_num_sel, &num_sel_host))
        .and_then(|_| htod_slice(rt, stream, p_pos, &positions_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 3 upload: {e}"));
        return;
    }

    struct RowTiming {
        fixture: &'static str,
        t: usize,
        exact_us: f64,
        split_us: f64,
        gqa8_us: f64,
        wmma_us: f64,
        pair_us: f64,
    }
    let mut timings: Vec<RowTiming> = Vec::new();

    struct QsaFixture<'a> {
        name: &'static str,
        sel_pages: &'a [i32],
        t_list: &'a [usize],
        check_all_baselines: bool,
    }
    let fixtures = [
        QsaFixture {
            name: "indep",
            sel_pages: &sel_pages_indep_host,
            t_list: &[1, 8, 16, 32, 35, 128, 256],
            check_all_baselines: true,
        },
        QsaFixture {
            name: "shared65",
            sel_pages: &sel_pages_shared_host,
            t_list: &[128, 256],
            check_all_baselines: false,
        },
        QsaFixture {
            name: "sorted68",
            sel_pages: &sel_pages_sorted_host,
            t_list: &[32, 128, 256],
            check_all_baselines: false,
        },
    ];

    for fx in &fixtures {
        if let Err(e) = htod_slice(rt, stream, p_sel_pages, fx.sel_pages)
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 3 upload sel_pages ({}): {e}", fx.name));
            return;
        }

        for &t in fx.t_list {
            let make_args = |p_oi8: u64, p_osc: u64| -> KernelArgs {
                let mut a = KernelArgs::new();
                a.push(p_q)
                    .push(p_qg)
                    .push(p_k_pages)
                    .push(p_k_scales)
                    .push(p_v_pages)
                    .push(p_v_scales)
                    .push(p_sel_pages)
                    .push(p_num_sel)
                    .push(p_pos)
                    .push(p_oi8)
                    .push(p_osc)
                    .push(ATTN_SCALE);
                a
            };

            let mut a_exact = make_args(p_oi8_exact, p_osc_exact);
            let g_exact = [N_Q_HEADS as u32, t as u32, 1];
            let b_exact = [32u32, 1, 1];

            let mut a_split = make_args(p_oi8_split, p_osc_split);
            let g_split = [N_Q_HEADS as u32, t as u32, 1];
            let b_split = [128u32, 1, 1];

            let mut a_gqa8 = make_args(p_oi8_gqa8, p_osc_gqa8);
            let g_gqa8 = [N_KV_HEADS as u32, t as u32, 1];
            let b_gqa8 = [256u32, 1, 1];

            let mut a_wmma = make_args(p_oi8_wmma, p_osc_wmma);
            let g_wmma = [N_KV_HEADS as u32, t as u32, 1];
            let b_wmma = [128u32, 1, 1];

            let mut a_pair = make_args(p_oi8_pair, p_osc_pair);
            a_pair.push(t as u32);
            let g_pair = [N_KV_HEADS as u32, (t as u32).div_ceil(2), 1];
            let b_pair = [32u32, 1, 1];

            // Parity launch for all five kernels.
            let run_res = launch_kernel(f_exact, g_exact, b_exact, 0, stream.handle(), &mut a_exact)
                .and_then(|_| {
                    launch_kernel(f_gqa8, g_gqa8, b_gqa8, 0, stream.handle(), &mut a_gqa8)
                })
                .and_then(|_| {
                    launch_kernel(f_split, g_split, b_split, 0, stream.handle(), &mut a_split)
                })
                .and_then(|_| {
                    launch_kernel(f_wmma, g_wmma, b_wmma, 0, stream.handle(), &mut a_wmma)
                })
                .and_then(|_| {
                    launch_kernel(f_pair, g_pair, b_pair, 0, stream.handle(), &mut a_pair)
                })
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 3 {} T={t} launch: {e}", fx.name));
                return;
            }

            let n_i8 = t * N_Q_HEADS * HEAD_DIM;
            let n_sc = t * N_Q_HEADS * 2;
            let oi8_e = match dtoh_vec::<i8>(rt, stream, p_oi8_exact, n_i8) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 3 {} T={t} dtoh exact i8: {e}", fx.name));
                    return;
                }
            };
            let osc_e = match dtoh_vec::<f32>(rt, stream, p_osc_exact, n_sc) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 3 {} T={t} dtoh exact sc: {e}", fx.name));
                    return;
                }
            };
            let oi8_p = match dtoh_vec::<i8>(rt, stream, p_oi8_pair, n_i8) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 3 {} T={t} dtoh pair i8: {e}", fx.name));
                    return;
                }
            };
            let osc_p = match dtoh_vec::<f32>(rt, stream, p_osc_pair, n_sc) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 3 {} T={t} dtoh pair sc: {e}", fx.name));
                    return;
                }
            };

            if fx.check_all_baselines {
                let oi8_g = match dtoh_vec::<i8>(rt, stream, p_oi8_gqa8, n_i8) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh gqa8 i8: {e}", fx.name));
                        return;
                    }
                };
                let osc_g = match dtoh_vec::<f32>(rt, stream, p_osc_gqa8, n_sc) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh gqa8 sc: {e}", fx.name));
                        return;
                    }
                };
                let oi8_s = match dtoh_vec::<i8>(rt, stream, p_oi8_split, n_i8) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh splitkv4 i8: {e}", fx.name));
                        return;
                    }
                };
                let osc_s = match dtoh_vec::<f32>(rt, stream, p_osc_split, n_sc) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh splitkv4 sc: {e}", fx.name));
                        return;
                    }
                };
                let oi8_w = match dtoh_vec::<i8>(rt, stream, p_oi8_wmma, n_i8) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh wmma i8: {e}", fx.name));
                        return;
                    }
                };
                let osc_w = match dtoh_vec::<f32>(rt, stream, p_osc_wmma, n_sc) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 3 {} T={t} dtoh wmma sc: {e}", fx.name));
                        return;
                    }
                };

                // BIT-EXACT check: gqa8 vs exact.
                let d_gqa8_i8 = diff_bytes_i8(&oi8_e, &oi8_g);
                let d_gqa8_sc = diff_bytes_f32(&osc_e, &osc_g);
                tally.check(
                    &format!(
                        "3 QSA T={t} gqa8 vs exact BIT-EXACT: out_i8={d_gqa8_i8}B, out_scales={d_gqa8_sc}B"
                    ),
                    d_gqa8_i8 == 0 && d_gqa8_sc == 0,
                );

                // splitkv4 vs exact parity (<= 1 i8 ulp / small fp merge diff).
                let mut max_i8_ulp: i32 = 0;
                let mut n_i8_diffs: usize = 0;
                for (&a, &b) in oi8_e.iter().zip(oi8_s.iter()) {
                    let d = (a as i32 - b as i32).abs();
                    if d > 0 {
                        n_i8_diffs += 1;
                        max_i8_ulp = max_i8_ulp.max(d);
                    }
                }
                let mut non_finite = 0usize;
                let mut max_sc_rel = 0.0f32;
                let mut max_deq_abs = 0.0f32;
                for g in 0..n_sc {
                    let se = osc_e[g];
                    let ss = osc_s[g];
                    if !se.is_finite() || !ss.is_finite() {
                        non_finite += 1;
                        continue;
                    }
                    max_sc_rel = max_sc_rel.max((se - ss).abs() / se.abs().max(1e-12));
                    for j in 0..128 {
                        let ve = oi8_e[g * 128 + j] as f32 * se;
                        let vs = oi8_s[g * 128 + j] as f32 * ss;
                        max_deq_abs = max_deq_abs.max((ve - vs).abs());
                    }
                }
                tally.check(
                    &format!(
                        "3 QSA T={t} splitkv4 vs exact: max_i8_ulp={max_i8_ulp} (diffs={n_i8_diffs}/{n_i8}), max_sc_rel={max_sc_rel:.3e}, max_deq={max_deq_abs:.3e}"
                    ),
                    non_finite == 0 && max_i8_ulp <= 1 && max_sc_rel < 1e-4,
                );

                // wmma vs exact parity (<= 2 i8 ulp WMMA rounding tolerance, zero NaNs, scale_rel <= 5e-3).
                let mut max_i8_diff_w: i32 = 0;
                let mut n_i8_diffs_w: usize = 0;
                for (&a, &b) in oi8_e.iter().zip(oi8_w.iter()) {
                    let d = (a as i32 - b as i32).abs();
                    if d > 0 {
                        n_i8_diffs_w += 1;
                        max_i8_diff_w = max_i8_diff_w.max(d);
                    }
                }
                let exact_frac_w = (n_i8 - n_i8_diffs_w) as f64 / n_i8 as f64;
                let mut non_finite_w = 0usize;
                let mut max_sc_rel_w = 0.0f32;
                for g in 0..n_sc {
                    let se = osc_e[g];
                    let sw = osc_w[g];
                    if !se.is_finite() || !sw.is_finite() {
                        non_finite_w += 1;
                        continue;
                    }
                    max_sc_rel_w = max_sc_rel_w.max((se - sw).abs() / se.abs().max(1e-12));
                }
                tally.check(
                    &format!(
                        "3 QSA T={t} wmma vs exact: max_i8_diff={max_i8_diff_w}, exact_match={:.2}% ({}/{n_i8}), max_sc_rel={max_sc_rel_w:.3e}, non_finite={non_finite_w}",
                        exact_frac_w * 100.0,
                        n_i8 - n_i8_diffs_w,
                    ),
                    non_finite_w == 0 && max_i8_diff_w <= 2 && max_sc_rel_w <= 5e-3,
                );
            }

            // pair vs exact parity (<= 2 i8 ulp f16 WMMA + online softmax reorder, zero non-finites, scale_rel <= 5e-3).
            let mut max_i8_diff_p: i32 = 0;
            let mut n_i8_diffs_p: usize = 0;
            for (&a, &b) in oi8_e.iter().zip(oi8_p.iter()) {
                let d = (a as i32 - b as i32).abs();
                if d > 0 {
                    n_i8_diffs_p += 1;
                    max_i8_diff_p = max_i8_diff_p.max(d);
                }
            }
            let exact_frac_p = (n_i8 - n_i8_diffs_p) as f64 / n_i8 as f64;
            let mut non_finite_p = 0usize;
            let mut max_sc_rel_p = 0.0f32;
            for g in 0..n_sc {
                let se = osc_e[g];
                let sp = osc_p[g];
                if !se.is_finite() || !sp.is_finite() {
                    non_finite_p += 1;
                    continue;
                }
                max_sc_rel_p = max_sc_rel_p.max((se - sp).abs() / se.abs().max(1e-12));
            }
            tally.check(
                &format!(
                    "3 QSA ({}) T={t} pair vs exact: max_i8_diff={max_i8_diff_p}, exact_match={:.2}% ({}/{n_i8}), max_sc_rel={max_sc_rel_p:.3e}, non_finite={non_finite_p}",
                    fx.name,
                    exact_frac_p * 100.0,
                    n_i8 - n_i8_diffs_p,
                ),
                non_finite_p == 0 && max_i8_diff_p <= 2 && max_sc_rel_p <= 5e-3,
            );

            // Interleaved 5-round timing of all 5 kernels.
            let reps = match t {
                1 | 8 | 16 => 40,
                32 | 35 => 20,
                _ => 8,
            };
            let mut te = [0.0f64; ROUNDS];
            let mut ts = [0.0f64; ROUNDS];
            let mut tg = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            let mut tp = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                for k in 0..5 {
                    let which = (k + r) % 5;
                    let res = match which {
                        0 => time_kernel_us(stream, f_exact, g_exact, b_exact, &mut a_exact, 3, reps),
                        1 => time_kernel_us(stream, f_split, g_split, b_split, &mut a_split, 3, reps),
                        2 => time_kernel_us(stream, f_gqa8, g_gqa8, b_gqa8, &mut a_gqa8, 3, reps),
                        3 => time_kernel_us(stream, f_wmma, g_wmma, b_wmma, &mut a_wmma, 3, reps),
                        _ => time_kernel_us(stream, f_pair, g_pair, b_pair, &mut a_pair, 3, reps),
                    };
                    match res {
                        Ok(us) => match which {
                            0 => te[r] = us,
                            1 => ts[r] = us,
                            2 => tg[r] = us,
                            3 => tw[r] = us,
                            _ => tp[r] = us,
                        },
                        Err(e) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("Suite 3 {} T={t} timing: {e}", fx.name));
                            return;
                        }
                    }
                }
            }
            timings.push(RowTiming {
                fixture: fx.name,
                t,
                exact_us: median_f64(&mut te),
                split_us: median_f64(&mut ts),
                gqa8_us: median_f64(&mut tg),
                wmma_us: median_f64(&mut tw),
                pair_us: median_f64(&mut tp),
            });
        }
    }

    println!("\n--- Suite 3 Timing Table (n_total_pages=15000, n_sel=512) ---");
    println!(
        "  {:>8} | {:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9}",
        "fixture",
        "T",
        "exact us/L",
        "split us/L",
        "gqa8 us/L",
        "wmma us/L",
        "pair us/L",
        "split x10",
        "wmma x10",
        "pair x10",
        "wmma/pair"
    );
    for r in &timings {
        println!(
            "  {:>8} | {:>4} | {:>10.2} | {:>10.2} | {:>10.2} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2} ms | {:>8.2}x",
            r.fixture,
            r.t,
            r.exact_us,
            r.split_us,
            r.gqa8_us,
            r.wmma_us,
            r.pair_us,
            r.split_us * 10.0 / 1000.0,
            r.wmma_us * 10.0 / 1000.0,
            r.pair_us * 10.0 / 1000.0,
            r.wmma_us / r.pair_us,
        );
    }
}

// ===========================================================================
// Suite 4: MoE Group Builder (`ferrite_perf_fused.hip`)
// ===========================================================================

struct CpuGroups {
    exp_ids: Vec<u32>,
    counts: Vec<u32>,
    tok_ids: Vec<u32>,
    out_slots: Vec<u32>,
    weights: Vec<f32>,
    total_groups: usize,
}

fn cpu_build_groups_m16(router_ids: &[i32], router_weights: &[f32], max_groups: usize) -> CpuGroups {
    let n_slots = router_ids.len();
    let mut exp_ids = vec![0u32; max_groups];
    let mut counts = vec![0u32; max_groups];
    let mut tok_ids = vec![0u32; max_groups * 16];
    let mut out_slots = vec![0u32; max_groups * 16];
    let mut weights = vec![0.0f32; max_groups * 16];

    let mut g = 0usize;
    for e in 0..256u32 {
        let mut within = 0usize;
        for s in 0..n_slots {
            if router_ids[s] as u32 != e {
                continue;
            }
            tok_ids[g * 16 + within] = (s >> 3) as u32;
            out_slots[g * 16 + within] = s as u32;
            weights[g * 16 + within] = router_weights[s];
            within += 1;
            if within == 16 {
                exp_ids[g] = e;
                counts[g] = 16;
                within = 0;
                g += 1;
            }
        }
        if within != 0 {
            exp_ids[g] = e;
            counts[g] = within as u32;
            g += 1;
        }
    }
    let total_groups = g;
    CpuGroups {
        exp_ids,
        counts,
        tok_ids,
        out_slots,
        weights,
        total_groups,
    }
}

fn make_router_fixture(t_count: usize, seed: u64) -> (Vec<i32>, Vec<f32>) {
    const TOP_K: usize = 8;
    let n_slots = t_count * TOP_K;
    let mut ids = vec![0i32; n_slots];
    let mut weights = vec![0.0f32; n_slots];
    let mut rng = Rng::new(seed);

    for tok in 0..t_count {
        let mut chosen = [0i32; TOP_K];
        for s in 0..TOP_K {
            loop {
                // Mix hot experts (0..16, >16 hits at T=128/256 to exercise multi-tile &
                // 512-slot LDS chunk boundaries) with full-range 0..256 experts.
                let cand = if s < 3 {
                    (rng.next_u32() % 16) as i32
                } else {
                    (rng.next_u32() % 256) as i32
                };
                if !chosen[..s].contains(&cand) {
                    chosen[s] = cand;
                    break;
                }
            }
        }
        let mut w_sum = 0.0f32;
        let mut raw_w = [0.0f32; TOP_K];
        for s in 0..TOP_K {
            let w = rng.next_f32_range(0.05, 1.0);
            raw_w[s] = w;
            w_sum += w;
        }
        for s in 0..TOP_K {
            ids[tok * TOP_K + s] = chosen[s];
            weights[tok * TOP_K + s] = raw_w[s] / w_sum;
        }
    }
    (ids, weights)
}

fn run_suite4_moe_build_groups(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 4: MoE Group Builder (ferrite_moe_build_groups_m16 & ferrite_w81_moe_build_groups_m16_fast vs CPU) ==="
    );

    let f_build = match kernels.kernel("ferrite_moe_build_groups_m16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_moe_build_groups_m16: {e}"));
            return;
        }
    };
    let f_fast = match kernels.kernel("ferrite_w81_moe_build_groups_m16_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_build_groups_m16_fast: {e}"));
            return;
        }
    };

    const T_MAX: usize = 256;
    const MAX_SLOTS: usize = T_MAX * 8; // 2048
    const MAX_G: usize = MAX_SLOTS;

    let out_bytes_one = MAX_G * 4 // grp_exp_ids
        + MAX_G * 4 // grp_counts
        + MAX_G * 16 * 4 // grp_tok_ids
        + MAX_G * 16 * 4 // grp_out_slots
        + MAX_G * 16 * 4; // grp_weights
    let cap = align_up(
        MAX_SLOTS * 4 // router_ids
            + MAX_SLOTS * 4 // router_weights
            + 2 * out_bytes_one
            + 16_384,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 4 VramBuffer::alloc: {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_rids = arena.take(MAX_SLOTS * 4);
    let p_rw = arena.take(MAX_SLOTS * 4);

    let p_gexp_b = arena.take(MAX_G * 4);
    let p_gcnt_b = arena.take(MAX_G * 4);
    let p_gtok_b = arena.take(MAX_G * 16 * 4);
    let p_gout_b = arena.take(MAX_G * 16 * 4);
    let p_gw_b = arena.take(MAX_G * 16 * 4);

    let p_gexp_f = arena.take(MAX_G * 4);
    let p_gcnt_f = arena.take(MAX_G * 4);
    let p_gtok_f = arena.take(MAX_G * 16 * 4);
    let p_gout_f = arena.take(MAX_G * 16 * 4);
    let p_gw_f = arena.take(MAX_G * 16 * 4);

    let sentinel_u32 = vec![0xDEAD_BEEFu32; MAX_G];

    println!(
        "  {:>14} | {:>6} | {:>9} | {:>9} | {:>8} | {:>20}",
        "case", "groups", "base (us)", "fast (us)", "speedup", "fast_diffs(e/c/t/o/w)"
    );

    struct MoeCase {
        t: usize,
        all_same_exp: bool,
        label: &'static str,
    }
    let cases = [
        MoeCase {
            t: 8,
            all_same_exp: false,
            label: "T=8",
        },
        MoeCase {
            t: 32,
            all_same_exp: false,
            label: "T=32",
        },
        MoeCase {
            t: 128,
            all_same_exp: false,
            label: "T=128",
        },
        MoeCase {
            t: 256,
            all_same_exp: false,
            label: "T=256",
        },
        MoeCase {
            t: 128,
            all_same_exp: true,
            label: "T=128_all_exp7",
        },
    ];

    for c in &cases {
        let t = c.t;
        let n_slots = t * 8;
        let max_groups = n_slots;
        let (rids, rw) = if c.all_same_exp {
            (
                vec![7i32; n_slots],
                synth_f32(n_slots, 0x4BAD_0007, 0.01, 0.25),
            )
        } else {
            make_router_fixture(t, 0x4000u64 + t as u64)
        };
        let cpu = cpu_build_groups_m16(&rids, &rw, max_groups);

        let run_base = n_slots <= 512;
        let mut args_b = KernelArgs::new();
        args_b
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_b)
            .push(p_gcnt_b)
            .push(p_gtok_b)
            .push(p_gout_b)
            .push(p_gw_b)
            .push(t as u32)
            .push(max_groups as u32);
        let mut args_f = KernelArgs::new();
        args_f
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_f)
            .push(p_gcnt_f)
            .push(p_gtok_f)
            .push(p_gout_f)
            .push(p_gw_f)
            .push(t as u32)
            .push(max_groups as u32);
        let grid = [1u32, 1, 1];
        let block = [256u32, 1, 1];

        // Pre-fill grp_counts with non-zero sentinel so trailing zero-fill is verified too.
        let mut run_res = htod_slice(rt, stream, p_rids, &rids)
            .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
            .and_then(|_| htod_slice(rt, stream, p_gcnt_f, &sentinel_u32[..max_groups]));
        if run_base {
            run_res =
                run_res.and_then(|_| htod_slice(rt, stream, p_gcnt_b, &sentinel_u32[..max_groups]));
        }
        run_res = run_res.and_then(|_| stream.synchronize());
        if run_base {
            run_res = run_res
                .and_then(|_| launch_kernel(f_build, grid, block, 0, stream.handle(), &mut args_b));
        }
        run_res = run_res
            .and_then(|_| launch_kernel(f_fast, grid, block, 0, stream.handle(), &mut args_f))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 4 {} launch: {e}", c.label));
            return;
        }

        let mut verify_one = |tag: &str,
                          p_gexp: u64,
                          p_gcnt: u64,
                          p_gtok: u64,
                          p_gout: u64,
                          p_gw: u64|
         -> Result<(usize, usize, usize, usize, usize, usize), ()> {
            let g_exp = match dtoh_vec::<u32>(rt, stream, p_gexp, max_groups) {
                Ok(v) => v,
                Err(e) => {
                    tally.fail(&format!("Suite 4 {} {tag} dtoh exp: {e}", c.label));
                    return Err(());
                }
            };
            let g_cnt = match dtoh_vec::<u32>(rt, stream, p_gcnt, max_groups) {
                Ok(v) => v,
                Err(e) => {
                    tally.fail(&format!("Suite 4 {} {tag} dtoh cnt: {e}", c.label));
                    return Err(());
                }
            };
            let g_tok = match dtoh_vec::<u32>(rt, stream, p_gtok, max_groups * 16) {
                Ok(v) => v,
                Err(e) => {
                    tally.fail(&format!("Suite 4 {} {tag} dtoh tok: {e}", c.label));
                    return Err(());
                }
            };
            let g_out = match dtoh_vec::<u32>(rt, stream, p_gout, max_groups * 16) {
                Ok(v) => v,
                Err(e) => {
                    tally.fail(&format!("Suite 4 {} {tag} dtoh out: {e}", c.label));
                    return Err(());
                }
            };
            let g_w = match dtoh_vec::<f32>(rt, stream, p_gw, max_groups * 16) {
                Ok(v) => v,
                Err(e) => {
                    tally.fail(&format!("Suite 4 {} {tag} dtoh weights: {e}", c.label));
                    return Err(());
                }
            };

            let mut bad_exp = 0usize;
            let mut bad_cnt = 0usize;
            let mut bad_tok = 0usize;
            let mut bad_out = 0usize;
            let mut bad_w = 0usize;
            let mut routed_sum = 0usize;

            for g in 0..max_groups {
                if g_cnt[g] != cpu.counts[g] {
                    bad_cnt += 1;
                }
                routed_sum += g_cnt[g] as usize;
                let cnt_g = cpu.counts[g] as usize;
                if cnt_g > 0 {
                    if g_exp[g] != cpu.exp_ids[g] {
                        bad_exp += 1;
                    }
                    for m in 0..cnt_g {
                        let idx = g * 16 + m;
                        if g_tok[idx] != cpu.tok_ids[idx] {
                            bad_tok += 1;
                        }
                        if g_out[idx] != cpu.out_slots[idx] {
                            bad_out += 1;
                        }
                        if g_w[idx].to_bits() != cpu.weights[idx].to_bits() {
                            bad_w += 1;
                        }
                    }
                }
            }
            Ok((bad_exp, bad_cnt, bad_tok, bad_out, bad_w, routed_sum))
        };

        let base_verify = if run_base {
            let Ok(res) = verify_one("base", p_gexp_b, p_gcnt_b, p_gtok_b, p_gout_b, p_gw_b) else {
                buf.mark_faulted();
                stream.mark_faulted();
                return;
            };
            Some(res)
        } else {
            None
        };
        let Ok((be_f, bc_f, bt_f, bo_f, bw_f, sum_f)) =
            verify_one("fast", p_gexp_f, p_gcnt_f, p_gtok_f, p_gout_f, p_gw_f)
        else {
            buf.mark_faulted();
            stream.mark_faulted();
            return;
        };

        let reps = 100usize;
        let mut tb = [0.0f64; ROUNDS];
        let mut tf = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            if run_base {
                let (rb, rf) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_build, grid, block, &mut args_b, 5, reps);
                    let f = time_kernel_us(stream, f_fast, grid, block, &mut args_f, 5, reps);
                    (b, f)
                } else {
                    let f = time_kernel_us(stream, f_fast, grid, block, &mut args_f, 5, reps);
                    let b = time_kernel_us(stream, f_build, grid, block, &mut args_b, 5, reps);
                    (b, f)
                };
                match (rb, rf) {
                    (Ok(b), Ok(f)) => {
                        tb[r] = b;
                        tf[r] = f;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 4 {} timing: {e}", c.label));
                        return;
                    }
                }
            } else {
                match time_kernel_us(stream, f_fast, grid, block, &mut args_f, 5, reps) {
                    Ok(f) => tf[r] = f,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 4 {} timing: {e}", c.label));
                        return;
                    }
                }
            }
        }
        let fast_us = median_f64(&mut tf);
        let total_bad_f = be_f + bc_f + bt_f + bo_f + bw_f;

        if let Some((be_b, bc_b, bt_b, bo_b, bw_b, sum_b)) = base_verify {
            let base_us = median_f64(&mut tb);
            let speedup = base_us / fast_us;

            println!(
                "  {:>14} | {:>6} | {:>9.2} | {:>9.2} | {:>7.2}x | {:>3}/{:>3}/{:>3}/{:>3}/{:>3}",
                c.label, cpu.total_groups, base_us, fast_us, speedup, be_f, bc_f, bt_f, bo_f, bw_f
            );

            let total_bad_b = be_b + bc_b + bt_b + bo_b + bw_b;
            tally.check(
                &format!(
                    "4 moe_build_groups_m16 {} (groups={}, slots={sum_b}/{n_slots}): exp={be_b}, cnt={bc_b}, tok={bt_b}, out={bo_b}, wt={bw_b}",
                    c.label, cpu.total_groups
                ),
                total_bad_b == 0 && sum_b == n_slots,
            );
            tally.check(
                &format!(
                    "4 w81_moe_build_groups_m16_fast {} BIT-EXACT (groups={}, slots={sum_f}/{n_slots}, {speedup:.2}x): exp={be_f}, cnt={bc_f}, tok={bt_f}, out={bo_f}, wt={bw_f}",
                    c.label, cpu.total_groups
                ),
                total_bad_f == 0 && sum_f == n_slots,
            );
        } else {
            println!(
                "  {:>14} | {:>6} | {:>9} | {:>9.2} | {:>8} | {:>3}/{:>3}/{:>3}/{:>3}/{:>3}",
                c.label, cpu.total_groups, "N/A", fast_us, "N/A", be_f, bc_f, bt_f, bo_f, bw_f
            );
            tally.check(
                &format!(
                    "4 w81_moe_build_groups_m16_fast {} BIT-EXACT (groups={}, slots={sum_f}/{n_slots}, base=N/A): exp={be_f}, cnt={bc_f}, tok={bt_f}, out={bo_f}, wt={bw_f}",
                    c.label, cpu.total_groups
                ),
                total_bad_f == 0 && sum_f == n_slots,
            );
        }
    }
}

#[inline]
fn exact_moe_max_groups_m16(n_tokens: u32) -> u32 {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 16);
    if mg < slots {
        while mg < slots {
            let w_dn = (mg as u64 * 128) % 2048;
            let w_gu = (mg as u64 * 32) % 2048;
            if (w_dn != 0 && w_dn <= 2016) && (w_gu != 0 && w_gu <= 2016) {
                break;
            }
            mg += 1;
        }
    }
    mg
}

#[inline]
fn exact_moe_max_groups_m64(n_tokens: u32) -> u32 {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 64);
    while mg < slots {
        let w_dn = (mg as u64 * 128) % 2048;
        let w_gu = (mg as u64 * 32) % 2048;
        if (w_dn != 0 && w_dn <= 2016) && (w_gu != 0 && w_gu <= 2016) {
            break;
        }
        mg += 1;
    }
    mg
}

fn cpu_build_groups_m64(router_ids: &[i32], router_weights: &[f32], max_groups: usize) -> CpuGroups {
    let n_slots = router_ids.len();
    let mut exp_ids = vec![0u32; max_groups];
    let mut counts = vec![0u32; max_groups];
    let mut tok_ids = vec![0u32; max_groups * 64];
    let mut out_slots = vec![0u32; max_groups * 64];
    let mut weights = vec![0.0f32; max_groups * 64];

    let mut g = 0usize;
    for e in 0..256u32 {
        let mut within = 0usize;
        for s in 0..n_slots {
            if router_ids[s] as u32 != e {
                continue;
            }
            tok_ids[g * 64 + within] = (s >> 3) as u32;
            out_slots[g * 64 + within] = s as u32;
            weights[g * 64 + within] = router_weights[s];
            within += 1;
            if within == 64 {
                exp_ids[g] = e;
                counts[g] = 64;
                within = 0;
                g += 1;
            }
        }
        if within != 0 {
            exp_ids[g] = e;
            counts[g] = within as u32;
            g += 1;
        }
    }
    CpuGroups {
        exp_ids,
        counts,
        tok_ids,
        out_slots,
        weights,
        total_groups: g,
    }
}

fn run_suite4b_moe_build_groups_m64(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 4B (Wave 82): MoE M=64 Group Builder (ferrite_w82_moe_build_groups_m64_fast vs CPU & m16_fast) ==="
    );

    let f_m16 = match kernels.kernel("ferrite_w81_moe_build_groups_m16_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_build_groups_m16_fast: {e}"));
            return;
        }
    };
    let f_m64 = match kernels.kernel("ferrite_w82_moe_build_groups_m64_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_build_groups_m64_fast: {e}"));
            return;
        }
    };

    const T_MAX: usize = 2048;
    const MAX_SLOTS: usize = T_MAX * 8; // 16384
    let max_g16_cap = exact_moe_max_groups_m16(T_MAX as u32) as usize;
    let max_g64_cap = exact_moe_max_groups_m64(T_MAX as u32) as usize;

    let cap = align_up(
        MAX_SLOTS * 4
            + MAX_SLOTS * 4
            + max_g16_cap * (4 + 4 + 16 * 4 * 3)
            + max_g64_cap * (4 + 4 + 64 * 4 * 3)
            + 32_768,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 4B VramBuffer::alloc: {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_rids = arena.take(MAX_SLOTS * 4);
    let p_rw = arena.take(MAX_SLOTS * 4);

    let p_gexp_16 = arena.take(max_g16_cap * 4);
    let p_gcnt_16 = arena.take(max_g16_cap * 4);
    let p_gtok_16 = arena.take(max_g16_cap * 16 * 4);
    let p_gout_16 = arena.take(max_g16_cap * 16 * 4);
    let p_gw_16 = arena.take(max_g16_cap * 16 * 4);

    let p_gexp_64 = arena.take(max_g64_cap * 4);
    let p_gcnt_64 = arena.take(max_g64_cap * 4);
    let p_gtok_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gout_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gw_64 = arena.take(max_g64_cap * 64 * 4);

    let sentinel_u32 = vec![0xDEAD_BEEFu32; max_g64_cap];

    println!(
        "  {:>15} | {:>7} | {:>7} | {:>10} | {:>10} | {:>8} | {:>20}",
        "case", "grp_m16", "grp_m64", "m16 (us)", "m64 (us)", "speedup", "m64_diffs(e/c/t/o/w)"
    );

    struct Case4B {
        t: usize,
        all_same_exp17: bool,
        label: &'static str,
    }
    let cases = [
        Case4B {
            t: 256,
            all_same_exp17: false,
            label: "T=256",
        },
        Case4B {
            t: 1024,
            all_same_exp17: false,
            label: "T=1024",
        },
        Case4B {
            t: 2048,
            all_same_exp17: false,
            label: "T=2048",
        },
        Case4B {
            t: 256,
            all_same_exp17: true,
            label: "T=256_all_exp17",
        },
    ];

    for c in &cases {
        let t = c.t;
        let n_slots = t * 8;
        let max_g16 = exact_moe_max_groups_m16(t as u32) as usize;
        let max_g64 = exact_moe_max_groups_m64(t as u32) as usize;
        let (rids, rw) = if c.all_same_exp17 {
            (
                vec![17i32; n_slots],
                synth_f32(n_slots, 0x4BAD_0017, 0.01, 0.25),
            )
        } else {
            make_router_fixture(t, 0x4B00u64 + t as u64)
        };
        let cpu64 = cpu_build_groups_m64(&rids, &rw, max_g64);
        assert!(
            cpu64.total_groups <= max_g64,
            "cpu64.total_groups={} > max_g64={max_g64}",
            cpu64.total_groups
        );

        let mut args_16 = KernelArgs::new();
        args_16
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_16)
            .push(p_gcnt_16)
            .push(p_gtok_16)
            .push(p_gout_16)
            .push(p_gw_16)
            .push(t as u32)
            .push(max_g16 as u32);
        let mut args_64 = KernelArgs::new();
        args_64
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_64)
            .push(p_gcnt_64)
            .push(p_gtok_64)
            .push(p_gout_64)
            .push(p_gw_64)
            .push(t as u32)
            .push(max_g64 as u32);
        let grid = [1u32, 1, 1];
        let block = [256u32, 1, 1];

        // Pre-fill BOTH grp_exp_ids and grp_counts with sentinel so trailing 0-fill is verified.
        let run_res = htod_slice(rt, stream, p_rids, &rids)
            .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
            .and_then(|_| htod_slice(rt, stream, p_gexp_64, &sentinel_u32[..max_g64]))
            .and_then(|_| htod_slice(rt, stream, p_gcnt_64, &sentinel_u32[..max_g64]))
            .and_then(|_| stream.synchronize())
            .and_then(|_| launch_kernel(f_m64, grid, block, 0, stream.handle(), &mut args_64))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 4B {} launch: {e}", c.label));
            return;
        }

        let g_exp = match dtoh_vec::<u32>(rt, stream, p_gexp_64, max_g64) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 4B {} dtoh exp: {e}", c.label));
                return;
            }
        };
        let g_cnt = match dtoh_vec::<u32>(rt, stream, p_gcnt_64, max_g64) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 4B {} dtoh cnt: {e}", c.label));
                return;
            }
        };
        let g_tok = match dtoh_vec::<u32>(rt, stream, p_gtok_64, max_g64 * 64) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 4B {} dtoh tok: {e}", c.label));
                return;
            }
        };
        let g_out = match dtoh_vec::<u32>(rt, stream, p_gout_64, max_g64 * 64) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 4B {} dtoh out: {e}", c.label));
                return;
            }
        };
        let g_w = match dtoh_vec::<f32>(rt, stream, p_gw_64, max_g64 * 64) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 4B {} dtoh weights: {e}", c.label));
                return;
            }
        };

        let mut bad_exp = 0usize;
        let mut bad_cnt = 0usize;
        let mut bad_tok = 0usize;
        let mut bad_out = 0usize;
        let mut bad_w = 0usize;
        let mut routed_sum = 0usize;
        for g in 0..max_g64 {
            if g_exp[g] != cpu64.exp_ids[g] {
                bad_exp += 1;
            }
            if g_cnt[g] != cpu64.counts[g] {
                bad_cnt += 1;
            }
            routed_sum += g_cnt[g] as usize;
            let cnt_g = cpu64.counts[g] as usize;
            for m in 0..cnt_g {
                let idx = g * 64 + m;
                if g_tok[idx] != cpu64.tok_ids[idx] {
                    bad_tok += 1;
                }
                if g_out[idx] != cpu64.out_slots[idx] {
                    bad_out += 1;
                }
                if g_w[idx].to_bits() != cpu64.weights[idx].to_bits() {
                    bad_w += 1;
                }
            }
        }

        let reps = 80usize;
        let mut t16 = [0.0f64; ROUNDS];
        let mut t64 = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (r16, r64) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_m16, grid, block, &mut args_16, 5, reps);
                let b = time_kernel_us(stream, f_m64, grid, block, &mut args_64, 5, reps);
                (a, b)
            } else {
                let b = time_kernel_us(stream, f_m64, grid, block, &mut args_64, 5, reps);
                let a = time_kernel_us(stream, f_m16, grid, block, &mut args_16, 5, reps);
                (a, b)
            };
            match (r16, r64) {
                (Ok(a), Ok(b)) => {
                    t16[r] = a;
                    t64[r] = b;
                }
                (Err(e), _) | (_, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 4B {} timing: {e}", c.label));
                    return;
                }
            }
        }
        let m16_us = median_f64(&mut t16);
        let m64_us = median_f64(&mut t64);
        let speedup = m16_us / m64_us;

        println!(
            "  {:>15} | {:>7} | {:>7} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>3}/{:>3}/{:>3}/{:>3}/{:>3}",
            c.label,
            max_g16,
            cpu64.total_groups,
            m16_us,
            m64_us,
            speedup,
            bad_exp,
            bad_cnt,
            bad_tok,
            bad_out,
            bad_w
        );

        let total_bad = bad_exp + bad_cnt + bad_tok + bad_out + bad_w;
        tally.check(
            &format!(
                "4B w82_moe_build_groups_m64_fast {} BIT-EXACT (grp={}/{}, slots={routed_sum}/{n_slots}, {speedup:.2}x): exp={bad_exp}, cnt={bad_cnt}, tok={bad_tok}, out={bad_out}, wt={bad_w}",
                c.label, cpu64.total_groups, max_g64
            ),
            total_bad == 0 && routed_sum == n_slots,
        );
    }
}

// ===========================================================================
// Suite 5: Wave 81 Phase-2 Dense Projections, HC WMMA T32, SharedExp 8-Wave
// ===========================================================================

fn run_suite5_phase2_dense_hc(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!("\n=== Suite 5: Wave 81 Phase-2 Dense, HC WMMA T32 & SharedExp 8-Wave ===");

    // ---- 5A: Affine-I8 BF16 T64 ----
    {
        println!("\n--- 5A: ferrite_w81_dense_i8_proj_bf16_t64 vs ferrite_dense_i8_proj_bf16_batched ---");
        let f_bat = match kernels.kernel("ferrite_dense_i8_proj_bf16_batched") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_i8_proj_bf16_batched: {e}"));
                return;
            }
        };
        let f_t64 = match kernels.kernel("ferrite_w81_dense_i8_proj_bf16_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_dense_i8_proj_bf16_t64: {e}"));
                return;
            }
        };

        const K_MAX: usize = 2048;
        const OUT_MAX: usize = 2048;
        const T_MAX: usize = 256;
        let cap = align_up(
            T_MAX * K_MAX
                + T_MAX * (K_MAX / 128) * 4
                + OUT_MAX * K_MAX
                + OUT_MAX * (K_MAX / 128) * 2
                + 2 * (T_MAX * OUT_MAX * 2)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 5A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_MAX);
        let p_xs = arena.take(T_MAX * (K_MAX / 128) * 4);
        let p_w = arena.take(OUT_MAX * K_MAX);
        let p_ws = arena.take(OUT_MAX * (K_MAX / 128) * 2);
        let p_out_b = arena.take(T_MAX * OUT_MAX * 2);
        let p_out_t = arena.take(T_MAX * OUT_MAX * 2);

        let x_host = synth_i8_sym(T_MAX * K_MAX, 0x5A01);
        let xs_host = synth_f32(T_MAX * (K_MAX / 128), 0x5A02, 0.005, 0.02);
        let w_host = synth_i8_sym(OUT_MAX * K_MAX, 0x5A03);
        let ws_host = synth_bf16(OUT_MAX * (K_MAX / 128), 0x5A04, 0.02);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 5A upload: {e}"));
            return;
        }

        println!(
            "  {:>11} | {:>4} | {:>10} | {:>10} | {:>8} | {:>9} | {:>7}",
            "shape", "T", "bat (us)", "t64 (us)", "speedup", "byte_diff", "max_ulp"
        );
        for &(k_dim, out_dim) in &[(2048usize, 2048usize), (2048usize, 512usize)] {
            for &t in &[64usize, 77, 128, 256] {
                let mut a_bat = KernelArgs::new();
                a_bat
                    .push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_b)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g_bat = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(16), 1];
                let b_bat = [256u32, 1, 1];

                let mut a_t64 = KernelArgs::new();
                a_t64
                    .push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_t)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g_t64 = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(64), 1];
                let b_t64 = [256u32, 1, 1];

                let run_res = launch_kernel(f_bat, g_bat, b_bat, 0, stream.handle(), &mut a_bat)
                    .and_then(|_| {
                        launch_kernel(f_t64, g_t64, b_t64, 0, stream.handle(), &mut a_t64)
                    })
                    .and_then(|_| stream.synchronize());
                if let Err(e) = run_res {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5A ({k_dim},{out_dim}) T={t} launch: {e}"));
                    return;
                }

                let n_el = t * out_dim;
                let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5A ({k_dim},{out_dim}) T={t} dtoh bat: {e}"));
                        return;
                    }
                };
                let out_t = match dtoh_vec::<u16>(rt, stream, p_out_t, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5A ({k_dim},{out_dim}) T={t} dtoh t64: {e}"));
                        return;
                    }
                };

                let byte_diffs = diff_bytes_u16(&out_b, &out_t);
                let mut max_ulp = 0i32;
                let mut non_finite = 0usize;
                for (&rb, &rt_v) in out_b.iter().zip(out_t.iter()) {
                    let fb = bf16_to_f32(rb);
                    let ft = bf16_to_f32(rt_v);
                    if !fb.is_finite() || !ft.is_finite() {
                        non_finite += 1;
                    } else {
                        max_ulp = max_ulp.max(bf16_ulp_diff(rb, rt_v));
                    }
                }

                let reps = 30usize;
                let mut tb = [0.0f64; ROUNDS];
                let mut tt = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (rb, rt_us) = if r % 2 == 0 {
                        let b = time_kernel_us(stream, f_bat, g_bat, b_bat, &mut a_bat, 5, reps);
                        let t6 = time_kernel_us(stream, f_t64, g_t64, b_t64, &mut a_t64, 5, reps);
                        (b, t6)
                    } else {
                        let t6 = time_kernel_us(stream, f_t64, g_t64, b_t64, &mut a_t64, 5, reps);
                        let b = time_kernel_us(stream, f_bat, g_bat, b_bat, &mut a_bat, 5, reps);
                        (b, t6)
                    };
                    match (rb, rt_us) {
                        (Ok(b), Ok(t6)) => {
                            tb[r] = b;
                            tt[r] = t6;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("5A ({k_dim},{out_dim}) T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let bat_us = median_f64(&mut tb);
                let t64_us = median_f64(&mut tt);
                let speedup = bat_us / t64_us;
                let shape_lbl = format!("{k_dim}->{out_dim}");
                println!(
                    "  {:>11} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>9} | {:>7}",
                    shape_lbl, t, bat_us, t64_us, speedup, byte_diffs, max_ulp
                );

                tally.check(
                    &format!(
                        "5A dense_i8_proj_bf16_t64 ({shape_lbl}) T={t}: byte_diffs={byte_diffs}B, max_ulp={max_ulp}, non_finite={non_finite}, {speedup:.2}x"
                    ),
                    non_finite == 0 && max_ulp <= 1,
                );
            }
        }
    }

    // ---- 5B: Affine-I8 F32 T64 ----
    {
        println!("\n--- 5B: ferrite_w81_dense_i8_proj_f32_t64 vs ferrite_dense_i8_proj_f32_batched (k=512, out=2048) ---");
        let f_bat = match kernels.kernel("ferrite_dense_i8_proj_f32_batched") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_i8_proj_f32_batched: {e}"));
                return;
            }
        };
        let f_t64 = match kernels.kernel("ferrite_w81_dense_i8_proj_f32_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_dense_i8_proj_f32_t64: {e}"));
                return;
            }
        };

        const K_DIM: usize = 512;
        const OUT_DIM: usize = 2048;
        const T_MAX: usize = 256;
        let cap = align_up(
            T_MAX * K_DIM
                + T_MAX * (K_DIM / 128) * 4
                + OUT_DIM * K_DIM
                + OUT_DIM * (K_DIM / 128) * 2
                + 2 * (T_MAX * OUT_DIM * 4)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 5B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM);
        let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_w = arena.take(OUT_DIM * K_DIM);
        let p_ws = arena.take(OUT_DIM * (K_DIM / 128) * 2);
        let p_out_b = arena.take(T_MAX * OUT_DIM * 4);
        let p_out_t = arena.take(T_MAX * OUT_DIM * 4);

        let x_host = synth_i8_sym(T_MAX * K_DIM, 0x5B01);
        let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x5B02, 0.005, 0.02);
        let w_host = synth_i8_sym(OUT_DIM * K_DIM, 0x5B03);
        let ws_host = synth_bf16(OUT_DIM * (K_DIM / 128), 0x5B04, 0.02);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 5B upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>8} | {:>9} | {:>10}",
            "T", "bat (us)", "t64 (us)", "speedup", "byte_diff", "max_abs"
        );
        for &t in &[77usize, 128, 256] {
            let mut a_bat = KernelArgs::new();
            a_bat
                .push(p_x)
                .push(p_xs)
                .push(p_w)
                .push(p_ws)
                .push(p_out_b)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_bat = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(16), 1];
            let b_bat = [256u32, 1, 1];

            let mut a_t64 = KernelArgs::new();
            a_t64
                .push(p_x)
                .push(p_xs)
                .push(p_w)
                .push(p_ws)
                .push(p_out_t)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_t64 = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(64), 1];
            let b_t64 = [256u32, 1, 1];

            let run_res = launch_kernel(f_bat, g_bat, b_bat, 0, stream.handle(), &mut a_bat)
                .and_then(|_| launch_kernel(f_t64, g_t64, b_t64, 0, stream.handle(), &mut a_t64))
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("5B T={t} launch: {e}"));
                return;
            }

            let n_el = t * OUT_DIM;
            let out_b = match dtoh_vec::<f32>(rt, stream, p_out_b, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5B T={t} dtoh bat: {e}"));
                    return;
                }
            };
            let out_t = match dtoh_vec::<f32>(rt, stream, p_out_t, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5B T={t} dtoh t64: {e}"));
                    return;
                }
            };

            let byte_diffs = diff_bytes_f32(&out_b, &out_t);
            let mut max_abs = 0.0f32;
            let mut non_finite = 0usize;
            for (&fb, &ft) in out_b.iter().zip(out_t.iter()) {
                if !fb.is_finite() || !ft.is_finite() {
                    non_finite += 1;
                } else {
                    max_abs = max_abs.max((fb - ft).abs());
                }
            }

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tt = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rt_us) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_bat, g_bat, b_bat, &mut a_bat, 5, reps);
                    let t6 = time_kernel_us(stream, f_t64, g_t64, b_t64, &mut a_t64, 5, reps);
                    (b, t6)
                } else {
                    let t6 = time_kernel_us(stream, f_t64, g_t64, b_t64, &mut a_t64, 5, reps);
                    let b = time_kernel_us(stream, f_bat, g_bat, b_bat, &mut a_bat, 5, reps);
                    (b, t6)
                };
                match (rb, rt_us) {
                    (Ok(b), Ok(t6)) => {
                        tb[r] = b;
                        tt[r] = t6;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5B T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let bat_us = median_f64(&mut tb);
            let t64_us = median_f64(&mut tt);
            let speedup = bat_us / t64_us;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>9} | {:>10.3e}",
                t, bat_us, t64_us, speedup, byte_diffs, max_abs
            );

            tally.check(
                &format!(
                    "5B dense_i8_proj_f32_t64 T={t}: max_abs={max_abs:.3e}, byte_diffs={byte_diffs}B, non_finite={non_finite}, {speedup:.2}x"
                ),
                non_finite == 0 && max_abs <= 1e-4,
            );
        }
    }

    // ---- 5C: HC WMMA T32 & LDS ----
    {
        println!(
            "\n--- 5C: HC WMMA (hc_down_inj_fp8_wmma_t32, hc_down_inj_fp8_wmma_lds & hc_up_mix_quant_i8_wmma_t32) ---"
        );
        let f_down_b = match kernels.kernel("ferrite_hc_down_inj_fp8_wmma") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_down_inj_fp8_wmma: {e}"));
                return;
            }
        };
        let f_down_t = match kernels.kernel("ferrite_w81_hc_down_inj_fp8_wmma_t32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_down_inj_fp8_wmma_t32: {e}"));
                return;
            }
        };
        let f_down_lds = match kernels.kernel("ferrite_w81_hc_down_inj_fp8_wmma_lds") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_down_inj_fp8_wmma_lds: {e}"));
                return;
            }
        };
        let f_up_b = match kernels.kernel("ferrite_hc_up_mix_quant_i8_wmma") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_up_mix_quant_i8_wmma: {e}"));
                return;
            }
        };
        let f_up_t = match kernels.kernel("ferrite_w81_hc_up_mix_quant_i8_wmma_t32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_up_mix_quant_i8_wmma_t32: {e}"));
                return;
            }
        };

        const HN: usize = 8192;
        const N: usize = 2048;
        const LR: usize = 256;
        const HC: usize = 4;
        const INV_HC: f32 = 0.25;
        const DO_FWHT: i32 = 1;
        const T_MAX: usize = 256;

        let cap = align_up(
            T_MAX * HN * 2 // norm_bf16
                + LR * HN // w_down
                + LR * (HN / 128) * 4 // ws_down
                + HC * HN * 2 // w_inj
                + 3 * (T_MAX * LR * 4) // out_z_b + out_z_t + out_z_lds
                + 3 * (T_MAX * HC * 4) // out_inj_b + out_inj_t + out_inj_lds
                + HN * LR // w_up
                + HN * 4 * 4 // ws_up
                + 2 * (T_MAX * N * 2) // out_x_b + out_x_t
                + 2 * (T_MAX * N) // out_i8_b + out_i8_t
                + 2 * (T_MAX * (N / 128) * 4) // out_sc_b + out_sc_t
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 5C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_norm = arena.take(T_MAX * HN * 2);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_z_b = arena.take(T_MAX * LR * 4);
        let p_z_t = arena.take(T_MAX * LR * 4);
        let p_z_lds = arena.take(T_MAX * LR * 4);
        let p_inj_b = arena.take(T_MAX * HC * 4);
        let p_inj_t = arena.take(T_MAX * HC * 4);
        let p_inj_lds = arena.take(T_MAX * HC * 4);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_ox_b = arena.take(T_MAX * N * 2);
        let p_ox_t = arena.take(T_MAX * N * 2);
        let p_oi8_b = arena.take(T_MAX * N);
        let p_oi8_t = arena.take(T_MAX * N);
        let p_osc_b = arena.take(T_MAX * (N / 128) * 4);
        let p_osc_t = arena.take(T_MAX * (N / 128) * 4);

        let norm_host = synth_bf16(T_MAX * HN, 0x5C01, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x5C02);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x5C03, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x5C04, 0.25);
        let w_up_host = synth_e4m3(HN * LR, 0x5C05);
        let ws_up_host = synth_f32(HN * 4, 0x5C06, 0.005, 0.02);

        if let Err(e) = htod_slice(rt, stream, p_norm, &norm_host)
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 5C upload: {e}"));
            return;
        }

        let make_down_args = |t: usize, p_z: u64, p_inj: u64| -> KernelArgs {
            let mut a = KernelArgs::new();
            a.push(p_norm)
                .push(p_w_down)
                .push(p_ws_down)
                .push(p_w_inj)
                .push(p_z)
                .push(p_inj)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32);
            a
        };

        println!(
            "  {:>7} | {:>4} | {:>10} | {:>10} | {:>8} | {:>18}",
            "kernel", "T", "t16 (us)", "t32 (us)", "speedup", "parity"
        );
        for &t in &[45usize, 128, 256] {
            // -- hc_down_inj_fp8_wmma vs t32 --
            let mut a_db = make_down_args(t, p_z_b, p_inj_b);
            let g_db = [17u32, (t as u32).div_ceil(16), 1];
            let mut a_dt = make_down_args(t, p_z_t, p_inj_t);
            let g_dt = [17u32, (t as u32).div_ceil(32), 1];
            let blk = [256u32, 1, 1];

            let run_down = launch_kernel(f_down_b, g_db, blk, 0, stream.handle(), &mut a_db)
                .and_then(|_| launch_kernel(f_down_t, g_dt, blk, 0, stream.handle(), &mut a_dt))
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_down {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("5C hc_down T={t} launch: {e}"));
                return;
            }

            let zb = match dtoh_vec::<f32>(rt, stream, p_z_b, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down T={t} dtoh zb: {e}"));
                    return;
                }
            };
            let zt = match dtoh_vec::<f32>(rt, stream, p_z_t, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down T={t} dtoh zt: {e}"));
                    return;
                }
            };
            let ib = match dtoh_vec::<f32>(rt, stream, p_inj_b, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down T={t} dtoh ib: {e}"));
                    return;
                }
            };
            let it = match dtoh_vec::<f32>(rt, stream, p_inj_t, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down T={t} dtoh it: {e}"));
                    return;
                }
            };

            let dz_bytes = diff_bytes_f32(&zb, &zt);
            let di_bytes = diff_bytes_f32(&ib, &it);
            let mut max_abs_z = 0.0f32;
            let mut max_abs_inj = 0.0f32;
            let mut nf_down = 0usize;
            for (&a, &b) in zb.iter().zip(zt.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_down += 1;
                } else {
                    max_abs_z = max_abs_z.max((a - b).abs());
                }
            }
            for (&a, &b) in ib.iter().zip(it.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_down += 1;
                } else {
                    max_abs_inj = max_abs_inj.max((a - b).abs());
                }
            }

            let reps = 40usize;
            let mut t_db = [0.0f64; ROUNDS];
            let mut t_dt = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rt_us) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_down_b, g_db, blk, &mut a_db, 5, reps);
                    let t3 = time_kernel_us(stream, f_down_t, g_dt, blk, &mut a_dt, 5, reps);
                    (b, t3)
                } else {
                    let t3 = time_kernel_us(stream, f_down_t, g_dt, blk, &mut a_dt, 5, reps);
                    let b = time_kernel_us(stream, f_down_b, g_db, blk, &mut a_db, 5, reps);
                    (b, t3)
                };
                match (rb, rt_us) {
                    (Ok(b), Ok(t3)) => {
                        t_db[r] = b;
                        t_dt[r] = t3;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5C hc_down T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let db_us = median_f64(&mut t_db);
            let dt_us = median_f64(&mut t_dt);
            let sp_down = db_us / dt_us;
            println!(
                "  {:>7} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | z={dz_bytes}B,inj={di_bytes}B",
                "hc_down", t, db_us, dt_us, sp_down
            );
            tally.check(
                &format!(
                    "5C hc_down_inj_fp8_wmma_t32 T={t}: z={dz_bytes}B(max={max_abs_z:.2e}), inj={di_bytes}B(max={max_abs_inj:.2e}), nf={nf_down}, {sp_down:.2}x"
                ),
                nf_down == 0 && max_abs_z <= 1e-5 && max_abs_inj <= 1e-5,
            );

            // -- hc_up_mix_quant_i8_wmma vs t32 (reads p_z_b produced above) --
            let make_up_args = |p_ox: u64, p_oi8: u64, p_osc: u64| -> KernelArgs {
                let mut a = KernelArgs::new();
                a.push(p_norm)
                    .push(p_z_b)
                    .push(p_w_up)
                    .push(p_ws_up)
                    .push(p_ox)
                    .push(p_oi8)
                    .push(p_osc)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(t as u32);
                a
            };
            let mut a_ub = make_up_args(p_ox_b, p_oi8_b, p_osc_b);
            let g_ub = [16u32, (t as u32).div_ceil(16), 1];
            let mut a_ut = make_up_args(p_ox_t, p_oi8_t, p_osc_t);
            let g_ut = [16u32, (t as u32).div_ceil(32), 1];

            let run_up = launch_kernel(f_up_b, g_ub, blk, 0, stream.handle(), &mut a_ub)
                .and_then(|_| launch_kernel(f_up_t, g_ut, blk, 0, stream.handle(), &mut a_ut))
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_up {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("5C hc_up T={t} launch: {e}"));
                return;
            }

            let ox_b = match dtoh_vec::<u16>(rt, stream, p_ox_b, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh ox_b: {e}"));
                    return;
                }
            };
            let ox_t = match dtoh_vec::<u16>(rt, stream, p_ox_t, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh ox_t: {e}"));
                    return;
                }
            };
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_b, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh oi8_b: {e}"));
                    return;
                }
            };
            let oi8_t = match dtoh_vec::<i8>(rt, stream, p_oi8_t, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh oi8_t: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_b, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh osc_b: {e}"));
                    return;
                }
            };
            let osc_t = match dtoh_vec::<f32>(rt, stream, p_osc_t, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_up T={t} dtoh osc_t: {e}"));
                    return;
                }
            };

            let dx_bytes = diff_bytes_u16(&ox_b, &ox_t);
            let di8_bytes = diff_bytes_i8(&oi8_b, &oi8_t);
            let dsc_bytes = diff_bytes_f32(&osc_b, &osc_t);
            let mut max_ulp_x = 0i32;
            let mut nf_up = 0usize;
            for (&a, &b) in ox_b.iter().zip(ox_t.iter()) {
                if !bf16_to_f32(a).is_finite() || !bf16_to_f32(b).is_finite() {
                    nf_up += 1;
                } else {
                    max_ulp_x = max_ulp_x.max(bf16_ulp_diff(a, b));
                }
            }
            let mut max_i8_d = 0i32;
            for (&a, &b) in oi8_b.iter().zip(oi8_t.iter()) {
                max_i8_d = max_i8_d.max((a as i32 - b as i32).abs());
            }
            let mut max_sc_rel = 0.0f32;
            for (&a, &b) in osc_b.iter().zip(osc_t.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_up += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((a - b).abs() / a.abs().max(1e-12));
                }
            }

            let mut t_ub = [0.0f64; ROUNDS];
            let mut t_ut = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rt_us) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_up_b, g_ub, blk, &mut a_ub, 5, reps);
                    let t3 = time_kernel_us(stream, f_up_t, g_ut, blk, &mut a_ut, 5, reps);
                    (b, t3)
                } else {
                    let t3 = time_kernel_us(stream, f_up_t, g_ut, blk, &mut a_ut, 5, reps);
                    let b = time_kernel_us(stream, f_up_b, g_ub, blk, &mut a_ub, 5, reps);
                    (b, t3)
                };
                match (rb, rt_us) {
                    (Ok(b), Ok(t3)) => {
                        t_ub[r] = b;
                        t_ut[r] = t3;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5C hc_up T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let ub_us = median_f64(&mut t_ub);
            let ut_us = median_f64(&mut t_ut);
            let sp_up = ub_us / ut_us;
            println!(
                "  {:>7} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | x={dx_bytes}B,i8={di8_bytes}B,sc={dsc_bytes}B",
                "hc_up", t, ub_us, ut_us, sp_up
            );
            tally.check(
                &format!(
                    "5C hc_up_mix_quant_i8_wmma_t32 T={t}: x={dx_bytes}B(ulp={max_ulp_x}), i8={di8_bytes}B(d={max_i8_d}), sc={dsc_bytes}B(rel={max_sc_rel:.2e}), nf={nf_up}, {sp_up:.2}x"
                ),
                nf_up == 0 && max_ulp_x <= 1 && max_i8_d == 0 && max_sc_rel <= 1e-5,
            );
        }

        // -- hc_down_inj_fp8_wmma vs lds (grid=[5, ceil(T/16), 1], block=[128, 1, 1]) --
        println!(
            "\n  {:>11} | {:>4} | {:>10} | {:>10} | {:>8} | {:>32}",
            "kernel", "T", "t16 (us)", "lds (us)", "speedup", "parity"
        );
        for &t in &[45usize, 128, 256] {
            let mut a_db = make_down_args(t, p_z_b, p_inj_b);
            let g_db = [17u32, (t as u32).div_ceil(16), 1];
            let blk_db = [256u32, 1, 1];
            let mut a_dlds = make_down_args(t, p_z_lds, p_inj_lds);
            let g_dlds = [5u32, (t as u32).div_ceil(16), 1];
            let blk_lds = [128u32, 1, 1];

            let run_lds = launch_kernel(f_down_b, g_db, blk_db, 0, stream.handle(), &mut a_db)
                .and_then(|_| {
                    launch_kernel(f_down_lds, g_dlds, blk_lds, 0, stream.handle(), &mut a_dlds)
                })
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_lds {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("5C hc_down_lds T={t} launch: {e}"));
                return;
            }

            let zb = match dtoh_vec::<f32>(rt, stream, p_z_b, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down_lds T={t} dtoh zb: {e}"));
                    return;
                }
            };
            let zlds = match dtoh_vec::<f32>(rt, stream, p_z_lds, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down_lds T={t} dtoh zlds: {e}"));
                    return;
                }
            };
            let ib = match dtoh_vec::<f32>(rt, stream, p_inj_b, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down_lds T={t} dtoh ib: {e}"));
                    return;
                }
            };
            let ilds = match dtoh_vec::<f32>(rt, stream, p_inj_lds, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("5C hc_down_lds T={t} dtoh ilds: {e}"));
                    return;
                }
            };

            let dz_bytes = diff_bytes_f32(&zb, &zlds);
            let di_bytes = diff_bytes_f32(&ib, &ilds);
            let mut max_abs_z = 0.0f32;
            let mut max_ulp_z = 0i32;
            let mut bad_z = 0usize;
            let mut max_abs_inj = 0.0f32;
            let mut nf_down = 0usize;
            for (&a, &b) in zb.iter().zip(zlds.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_down += 1;
                } else {
                    let ad = (a - b).abs();
                    max_abs_z = max_abs_z.max(ad);
                    let ulp = bf16_ulp_diff(f32_to_bf16(a), f32_to_bf16(b));
                    max_ulp_z = max_ulp_z.max(ulp);
                    if ad > 1e-2 && ulp > 1 {
                        bad_z += 1;
                    }
                }
            }
            for (&a, &b) in ib.iter().zip(ilds.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_down += 1;
                } else {
                    max_abs_inj = max_abs_inj.max((a - b).abs());
                }
            }

            let reps = 40usize;
            let mut t_db = [0.0f64; ROUNDS];
            let mut t_dlds = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rlds) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_down_b, g_db, blk_db, &mut a_db, 5, reps);
                    let l = time_kernel_us(
                        stream,
                        f_down_lds,
                        g_dlds,
                        blk_lds,
                        &mut a_dlds,
                        5,
                        reps,
                    );
                    (b, l)
                } else {
                    let l = time_kernel_us(
                        stream,
                        f_down_lds,
                        g_dlds,
                        blk_lds,
                        &mut a_dlds,
                        5,
                        reps,
                    );
                    let b = time_kernel_us(stream, f_down_b, g_db, blk_db, &mut a_db, 5, reps);
                    (b, l)
                };
                match (rb, rlds) {
                    (Ok(b), Ok(l)) => {
                        t_db[r] = b;
                        t_dlds[r] = l;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("5C hc_down_lds T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let db_us = median_f64(&mut t_db);
            let dlds_us = median_f64(&mut t_dlds);
            let sp_lds = db_us / dlds_us;
            println!(
                "  {:>11} | {:>4} | {:>10.2} | {:>10.2} | {:>7.2}x | z={dz_bytes}B(max={max_abs_z:.2e},ulp={max_ulp_z}),inj={di_bytes}B(max={max_abs_inj:.2e})",
                "hc_down_lds", t, db_us, dlds_us, sp_lds
            );
            tally.check(
                &format!(
                    "5C hc_down_inj_fp8_wmma_lds T={t}: z={dz_bytes}B(max={max_abs_z:.2e},ulp={max_ulp_z},bad={bad_z}), inj={di_bytes}B(max={max_abs_inj:.2e}), nf={nf_down}, {sp_lds:.2}x"
                ),
                nf_down == 0 && bad_z == 0 && max_abs_inj <= 1e-4,
            );
        }
    }

    // ---- 5D: SharedExp 8-wave epilogue ----
    {
        println!(
            "\n--- 5D: ferrite_shexp_i8_gate_up_silu_had_batched (8-wave DPP epilogue) vs ferrite_shexp_i8_gate_up_silu_had (T=128, k=2048, inter=512) ---"
        );
        let f_single = match kernels.kernel("ferrite_shexp_i8_gate_up_silu_had") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_shexp_i8_gate_up_silu_had: {e}"));
                return;
            }
        };
        let f_batched = match kernels.kernel("ferrite_shexp_i8_gate_up_silu_had_batched") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_shexp_i8_gate_up_silu_had_batched: {e}"));
                return;
            }
        };

        const T: usize = 128;
        const K_DIM: usize = 2048;
        const INTER: usize = 512;

        let cap = align_up(
            T * K_DIM // x_i8
                + T * (K_DIM / 128) * 4 // x_scales
                + 2 * INTER * K_DIM // w_gate_up_i8
                + 2 * INTER * (K_DIM / 128) * 2 // ws_gate_up_bf16
                + T * 4 // shexp_gate_scalar
                + 2 * (T * INTER) // out_i8 (x2)
                + 2 * (T * (INTER / 128) * 4) // out_scales (x2)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 5D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T * K_DIM);
        let p_xs = arena.take(T * (K_DIM / 128) * 4);
        let p_w = arena.take(2 * INTER * K_DIM);
        let p_ws = arena.take(2 * INTER * (K_DIM / 128) * 2);
        let p_gsc = arena.take(T * 4);
        let p_oi8_s = arena.take(T * INTER);
        let p_osc_s = arena.take(T * (INTER / 128) * 4);
        let p_oi8_b = arena.take(T * INTER);
        let p_osc_b = arena.take(T * (INTER / 128) * 4);

        let x_host = synth_i8_sym(T * K_DIM, 0x5D01);
        let xs_host = synth_f32(T * (K_DIM / 128), 0x5D02, 0.002, 0.01);
        let w_host = synth_i8_sym(2 * INTER * K_DIM, 0x5D03);
        let ws_host = synth_bf16(2 * INTER * (K_DIM / 128), 0x5D04, 0.01);
        let gsc_host = synth_f32(T, 0x5D05, 0.2, 0.9);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| htod_slice(rt, stream, p_gsc, &gsc_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 5D upload: {e}"));
            return;
        }

        let mut a_single = KernelArgs::new();
        a_single
            .push(p_x)
            .push(p_xs)
            .push(p_w)
            .push(p_ws)
            .push(p_gsc)
            .push(p_oi8_s)
            .push(p_osc_s)
            .push(K_DIM as u32)
            .push(INTER as u32);
        let g_single = [4u32, T as u32, 1];
        let blk = [256u32, 1, 1];

        let mut a_batched = KernelArgs::new();
        a_batched
            .push(p_x)
            .push(p_xs)
            .push(p_w)
            .push(p_ws)
            .push(p_gsc)
            .push(p_oi8_b)
            .push(p_osc_b)
            .push(K_DIM as u32)
            .push(INTER as u32)
            .push(T as u32);
        let g_batched = [4u32, (T as u32).div_ceil(16), 1];

        let run_res = launch_kernel(f_single, g_single, blk, 0, stream.handle(), &mut a_single)
            .and_then(|_| {
                launch_kernel(f_batched, g_batched, blk, 0, stream.handle(), &mut a_batched)
            })
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 5D launch: {e}"));
            return;
        }

        let n_i8 = T * INTER;
        let n_sc = T * (INTER / 128);
        let oi8_s = match dtoh_vec::<i8>(rt, stream, p_oi8_s, n_i8) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 5D dtoh single i8: {e}"));
                return;
            }
        };
        let osc_s = match dtoh_vec::<f32>(rt, stream, p_osc_s, n_sc) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 5D dtoh single sc: {e}"));
                return;
            }
        };
        let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_b, n_i8) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 5D dtoh batched i8: {e}"));
                return;
            }
        };
        let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_b, n_sc) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 5D dtoh batched sc: {e}"));
                return;
            }
        };

        let mut i8_diffs = 0usize;
        let mut max_i8_ulp = 0i32;
        for (&a, &b) in oi8_s.iter().zip(oi8_b.iter()) {
            let d = (a as i32 - b as i32).abs();
            if d > 0 {
                i8_diffs += 1;
                max_i8_ulp = max_i8_ulp.max(d);
            }
        }
        let mut non_finite = 0usize;
        let mut max_sc_rel = 0.0f32;
        for (&sa, &sb) in osc_s.iter().zip(osc_b.iter()) {
            if !sa.is_finite() || !sb.is_finite() {
                non_finite += 1;
            } else {
                max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
            }
        }

        let reps = 40usize;
        let mut ts = [0.0f64; ROUNDS];
        let mut tb = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (rs, rb) = if r % 2 == 0 {
                let s = time_kernel_us(stream, f_single, g_single, blk, &mut a_single, 5, reps);
                let b = time_kernel_us(stream, f_batched, g_batched, blk, &mut a_batched, 5, reps);
                (s, b)
            } else {
                let b = time_kernel_us(stream, f_batched, g_batched, blk, &mut a_batched, 5, reps);
                let s = time_kernel_us(stream, f_single, g_single, blk, &mut a_single, 5, reps);
                (s, b)
            };
            match (rs, rb) {
                (Ok(s), Ok(b)) => {
                    ts[r] = s;
                    tb[r] = b;
                }
                (Err(e), _) | (_, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 5D timing: {e}"));
                    return;
                }
            }
        }
        let single_us = median_f64(&mut ts);
        let batched_us = median_f64(&mut tb);
        let speedup = single_us / batched_us;

        println!(
            "  {:>4} | {:>11} | {:>11} | {:>8} | {:>14} | {:>10}",
            "T", "single (us)", "batched(us)", "speedup", "i8_diffs", "max_sc_rel"
        );
        println!(
            "  {:>4} | {:>11.2} | {:>11.2} | {:>7.2}x | {:>6}/{:<7} | {:>10.3e}",
            T, single_us, batched_us, speedup, i8_diffs, n_i8, max_sc_rel
        );
        tally.check(
            &format!(
                "5D shexp_i8_gate_up_silu_had_batched T={T}: i8_diffs={i8_diffs}/{n_i8} (max_ulp={max_i8_ulp}), max_sc_rel={max_sc_rel:.3e}, nf={non_finite}, {speedup:.2}x"
            ),
            non_finite == 0 && i8_diffs * 100 <= n_i8 && max_sc_rel < 2e-2,
        );
    }
}

// ===========================================================================
// Suite 6: Wave 81 Phase-3 Wide-Prefill MoE gate_up (`ferrite_moe_trellis_grouped_exact.hip`)
// ===========================================================================

fn build_moe_gu_groups(
    t_count: usize,
    max_groups: usize,
    n_experts: usize,
    top_k: usize,
) -> (Vec<i32>, Vec<u32>, Vec<i32>, Vec<i32>) {
    // Mix m_cnt in {1, 2, 3, 8, 16} across all `n_experts` so both dot_run (m_cnt <= 2)
    // and WMMA (m_cnt >= 3) paths are exercised, plus trailing m_cnt = 0 padding up to `max_groups`.
    let plan: &[(u32, usize)] = match t_count {
        128 => &[
            (16, 30), // 480 slots
            (8, 20),  // 160 slots
            (3, 30),  //  90 slots
            (2, 60),  // 120 slots
            (1, 174), // 174 slots -> 1024 slots, 314 active groups <= 321
        ],
        256 => &[
            (16, 84), // 1344 slots
            (8, 40),  //  320 slots
            (3, 40),  //  120 slots
            (2, 50),  //  100 slots
            (1, 164), //  164 slots -> 2048 slots, 378 active groups <= 385
        ],
        _ => unreachable!(),
    };

    let mut group_sizes: Vec<(i32, u32)> = Vec::with_capacity(max_groups);
    let mut g_idx = 0usize;
    for &(cnt, n_grp) in plan {
        for _ in 0..n_grp {
            group_sizes.push(((g_idx % n_experts) as i32, cnt));
            g_idx += 1;
        }
    }
    // Sort by exp_id to mirror `ferrite_moe_build_groups_m16` L2 locality.
    group_sizes.sort_by_key(|&(e, _)| e);

    let total_slots = t_count * top_k;
    assert_eq!(
        group_sizes.iter().map(|&(_, c)| c as usize).sum::<usize>(),
        total_slots
    );
    assert!(group_sizes.len() <= max_groups);

    let mut exp_ids = vec![0i32; max_groups];
    let mut counts = vec![0u32; max_groups];
    let mut tok_ids = vec![0i32; max_groups * 16];
    let mut out_slots = vec![0i32; max_groups * 16];

    let mut cursor = 0usize;
    for (g, &(exp_id, cnt)) in group_sizes.iter().enumerate() {
        exp_ids[g] = exp_id;
        counts[g] = cnt;
        for m in 0..(cnt as usize) {
            // Bijection over 0..total_slots with distinct tok_ids inside every group.
            let tok = cursor % t_count;
            let k = cursor / t_count;
            let slot = tok * top_k + k;
            tok_ids[g * 16 + m] = tok as i32;
            out_slots[g * 16 + m] = slot as i32;
            cursor += 1;
        }
    }
    assert_eq!(cursor, total_slots);

    (exp_ids, counts, tok_ids, out_slots)
}

fn run_suite6_moe_gu_kw1(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 6: Wave 81 Phase-3 Wide-Prefill MoE gate_up (k=2048, inter=512, n_exp=32) ==="
    );

    let f_w65 = match kernels.kernel("ferrite_w65_moe_dotrun_gate_up") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w65_moe_dotrun_gate_up: {e}"));
            return;
        }
    };
    let f_kw1 = match kernels.kernel("ferrite_w81_moe_dotrun_gu_kw1") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_dotrun_gu_kw1: {e}"));
            return;
        }
    };
    let f_kw1_pf = match kernels.kernel("ferrite_w81_moe_dotrun_gu_kw1_pf") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_dotrun_gu_kw1_pf: {e}"));
            return;
        }
    };

    const K_DIM: usize = 2048;
    const INTER_DIM: usize = 512;
    const GU_ROWS: usize = 2 * INTER_DIM; // 1024
    const TOP_K: usize = 8;
    const N_EXPERTS: usize = 32;
    const T_MAX: usize = 256;
    const MAX_SLOTS: usize = T_MAX * TOP_K; // 2048
    const MAX_GROUPS_CAP: usize = 385;
    const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2); // 1,048,576 B (64 * 16 * 1024)
    const GU_SCALE_BYTES: usize = GU_ROWS * 4; // 4,096 B
    const EXP_STRIDE_BYTES: usize = GU_CODE_BYTES + GU_SCALE_BYTES; // 1,052,672 B

    let blob_bytes = N_EXPERTS * EXP_STRIDE_BYTES; // ~32.1 MiB
    let out_f32_bytes = MAX_SLOTS * INTER_DIM * 4; // 4.0 MiB each
    let cap = align_up(
        T_MAX * K_DIM
            + T_MAX * (K_DIM / 128) * 4
            + blob_bytes
            + MAX_GROUPS_CAP * 4
            + MAX_GROUPS_CAP * 4
            + MAX_GROUPS_CAP * 16 * 4
            + MAX_GROUPS_CAP * 16 * 4
            + 3 * out_f32_bytes
            + 32_768,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 6 VramBuffer::alloc ({cap} B): {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_x = arena.take(T_MAX * K_DIM);
    let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
    let p_gu_blob = arena.take(blob_bytes);
    let p_codes = p_gu_blob;
    let p_row_scales = p_gu_blob + GU_CODE_BYTES as u64;
    let p_exp_ids = arena.take(MAX_GROUPS_CAP * 4);
    let p_counts = arena.take(MAX_GROUPS_CAP * 4);
    let p_tok_ids = arena.take(MAX_GROUPS_CAP * 16 * 4);
    let p_out_slots = arena.take(MAX_GROUPS_CAP * 16 * 4);
    let p_out_w65 = arena.take(out_f32_bytes);
    let p_out_kw1 = arena.take(out_f32_bytes);
    let p_out_pf = arena.take(out_f32_bytes);

    let x_host = synth_i8_sym(T_MAX * K_DIM, 0x6001);
    let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x6002, 0.002, 0.01);
    let mut gu_blob_host = vec![0u8; blob_bytes];
    let mut rng = Rng::new(0x6003);
    for e in 0..N_EXPERTS {
        let exp_slice = &mut gu_blob_host[e * EXP_STRIDE_BYTES..(e + 1) * EXP_STRIDE_BYTES];
        let (code_slice, scale_bytes) = exp_slice.split_at_mut(GU_CODE_BYTES);
        let mut i = 0usize;
        while i + 8 <= code_slice.len() {
            code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
            i += 8;
        }
        for r in 0..GU_ROWS {
            let sc = rng.next_f32_range(1.0e-4, 4.0e-4);
            scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
        }
    }

    if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
        .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
        .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 6 upload: {e}"));
        return;
    }

    struct MoeGuRow {
        t: usize,
        max_groups: usize,
        w65_us: f64,
        kw1_us: f64,
        pf_us: f64,
    }
    let mut rows: Vec<MoeGuRow> = Vec::new();

    for &(t, max_groups) in &[(128usize, 321usize), (256usize, 385usize)] {
        let (exp_ids, counts, tok_ids, out_slots) =
            build_moe_gu_groups(t, max_groups, N_EXPERTS, TOP_K);

        if let Err(e) = htod_slice(rt, stream, p_exp_ids, &exp_ids)
            .and_then(|_| htod_slice(rt, stream, p_counts, &counts))
            .and_then(|_| htod_slice(rt, stream, p_tok_ids, &tok_ids))
            .and_then(|_| htod_slice(rt, stream, p_out_slots, &out_slots))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 6 T={t} desc upload: {e}"));
            return;
        }

        let make_args = |p_out: u64| -> KernelArgs {
            let mut a = KernelArgs::new();
            a.push(p_x)
                .push(p_xs)
                .push(p_codes)
                .push(p_row_scales)
                .push(0u64) // colf = nullptr
                .push(p_exp_ids)
                .push(p_counts)
                .push(p_tok_ids)
                .push(p_out_slots)
                .push(p_out)
                .push(K_DIM as u32)
                .push(INTER_DIM as u32)
                .push(EXP_STRIDE_BYTES as u64);
            a
        };

        let mut a_w65 = make_args(p_out_w65);
        let g_w65 = [(INTER_DIM / 32) as u32, max_groups as u32, 1];
        let blk = [128u32, 1, 1];

        let mut a_kw1 = make_args(p_out_kw1);
        let g_kw1 = [(INTER_DIM / 64) as u32, max_groups as u32, 1];

        let mut a_pf = make_args(p_out_pf);
        let g_pf = [(INTER_DIM / 64) as u32, max_groups as u32, 1];

        let run_res = launch_kernel(f_w65, g_w65, blk, 0, stream.handle(), &mut a_w65)
            .and_then(|_| launch_kernel(f_kw1, g_kw1, blk, 0, stream.handle(), &mut a_kw1))
            .and_then(|_| launch_kernel(f_kw1_pf, g_pf, blk, 0, stream.handle(), &mut a_pf))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 6 T={t} launch: {e}"));
            return;
        }

        let n_out = t * TOP_K * INTER_DIM;
        let out_w65 = match dtoh_vec::<f32>(rt, stream, p_out_w65, n_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6 T={t} dtoh w65: {e}"));
                return;
            }
        };
        let out_kw1 = match dtoh_vec::<f32>(rt, stream, p_out_kw1, n_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6 T={t} dtoh kw1: {e}"));
                return;
            }
        };
        let out_pf = match dtoh_vec::<f32>(rt, stream, p_out_pf, n_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6 T={t} dtoh kw1_pf: {e}"));
                return;
            }
        };

        // Tag each output slot by whether its group took the WMMA (m>=3) vs dot_run (m<=2) path.
        let mut slot_is_wmma = vec![false; t * TOP_K];
        for g in 0..max_groups {
            let cnt = counts[g] as usize;
            if cnt >= 3 {
                for m in 0..cnt {
                    let s = out_slots[g * 16 + m] as usize;
                    if s < slot_is_wmma.len() {
                        slot_is_wmma[s] = true;
                    }
                }
            }
        }
        let check_f32 = |cand: &[f32]| -> (f32, f32, f32, f32, usize) {
            let mut max_abs_wmma = 0.0f32;
            let mut max_abs_dr = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut nf = 0usize;
            for (idx, (&a, &b)) in out_w65.iter().zip(cand.iter()).enumerate() {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_ref = max_ref.max(a.abs());
                    let d = (a - b).abs();
                    if slot_is_wmma[idx / INTER_DIM] {
                        max_abs_wmma = max_abs_wmma.max(d);
                    } else {
                        max_abs_dr = max_abs_dr.max(d);
                    }
                }
            }
            let rel_dr = max_abs_dr / max_ref.max(1e-12);
            (max_abs_wmma, max_abs_dr, max_ref, rel_dr, nf)
        };
        let (wmma_kw1, dr_kw1, ref_kw1, rel_dr_kw1, nf_kw1) = check_f32(&out_kw1);
        let (wmma_pf, dr_pf, ref_pf, rel_dr_pf, nf_pf) = check_f32(&out_pf);

        // WMMA (m>=3) must match within 1e-4 (pure K-summation order); dot_run (m<=2) uses
        // the 0x4B400000 magic-float trick with K-flush cadence (16 vs 8) -> <= 5e-3 rel.
        tally.check(
            &format!("6 MoE gate_up T={t} (G={max_groups}) kw1 vs w65: wmma_abs={wmma_kw1:.3e}, dotrun_abs={dr_kw1:.3e} (max_ref={ref_kw1:.3e}, rel={rel_dr_kw1:.3e}), nf={nf_kw1}"),
            nf_kw1 == 0 && wmma_kw1 <= 1e-4 && rel_dr_kw1 <= 5e-3,
        );
        tally.check(
            &format!("6 MoE gate_up T={t} (G={max_groups}) kw1_pf vs w65: wmma_abs={wmma_pf:.3e}, dotrun_abs={dr_pf:.3e} (max_ref={ref_pf:.3e}, rel={rel_dr_pf:.3e}), nf={nf_pf}"),
            nf_pf == 0 && wmma_pf <= 1e-4 && rel_dr_pf <= 5e-3,
        );

        let reps = 20usize;
        let mut tw65 = [0.0f64; ROUNDS];
        let mut tkw1 = [0.0f64; ROUNDS];
        let mut tpf = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            for k in 0..3 {
                let which = (k + r) % 3;
                let res = match which {
                    0 => time_kernel_us(stream, f_w65, g_w65, blk, &mut a_w65, 5, reps),
                    1 => time_kernel_us(stream, f_kw1, g_kw1, blk, &mut a_kw1, 5, reps),
                    _ => time_kernel_us(stream, f_kw1_pf, g_pf, blk, &mut a_pf, 5, reps),
                };
                match res {
                    Ok(us) => match which {
                        0 => tw65[r] = us,
                        1 => tkw1[r] = us,
                        _ => tpf[r] = us,
                    },
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 6 T={t} timing: {e}"));
                        return;
                    }
                }
            }
        }

        rows.push(MoeGuRow {
            t,
            max_groups,
            w65_us: median_f64(&mut tw65),
            kw1_us: median_f64(&mut tkw1),
            pf_us: median_f64(&mut tpf),
        });
    }

    println!("\n--- Suite 6 Timing Table (MoE gate_up: k=2048, inter=512, n_exp=32) ---");
    println!(
        "  {:>4} | {:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8}",
        "T",
        "max_g",
        "w65 (us)",
        "kw1 (us)",
        "kw1_pf(us)",
        "w65 x40",
        "kw1 x40",
        "pf x40",
        "w65/kw1",
        "w65/pf"
    );
    for r in &rows {
        println!(
            "  {:>4} | {:>5} | {:>10.2} | {:>10.2} | {:>10.2} | {:>7.2} ms | {:>7.2} ms | {:>7.2} ms | {:>7.2}x | {:>7.2}x",
            r.t,
            r.max_groups,
            r.w65_us,
            r.kw1_us,
            r.pf_us,
            r.w65_us * 40.0 / 1000.0,
            r.kw1_us * 40.0 / 1000.0,
            r.pf_us * 40.0 / 1000.0,
            r.w65_us / r.kw1_us,
            r.w65_us / r.pf_us,
        );
    }
}

// ===========================================================================
// Suite 6B: Wave 82 M=64 Wide-Prefill MoE gate_up & down
// ===========================================================================

fn make_skewed_router_fixture_6b(t_count: usize, seed: u64) -> (Vec<i32>, Vec<f32>, [usize; 256]) {
    const TOP_K: usize = 8;
    const N_EXP: usize = 256;
    let total_slots = t_count * TOP_K;
    let mut counts = [0usize; N_EXP];

    // Explicitly populate every histogram bucket:
    //   m_cnt > 64, 49..=64, 33..=48, 17..=32, 3..=16, 2, 1.
    let hot_base: &[(usize, usize)] = &[
        (0, 96.min(t_count)), // >64
        (1, 72.min(t_count)), // >64
        (2, 56.min(t_count)), // 49..=64
        (3, 40.min(t_count)), // 33..=48
        (4, 24.min(t_count)), // 17..=32
        (5, 16),              // 3..=16
        (6, 11),              // 3..=16
        (7, 5),               // 3..=16
        (8, 3),               // 3..=16
        (9, 2),               // 2
        (10, 2),              // 2
        (11, 1),              // 1
        (12, 1),              // 1
    ];
    let mut used = 0usize;
    for &(e, c) in hot_base {
        counts[e] = c;
        used += c;
    }
    // Add extra scaled hot experts at wider T while reserving enough slots for 1/2/3..16 tail.
    if t_count >= 1024 {
        for (idx, &c) in [192usize, 128, 64, 52, 36, 20].iter().enumerate() {
            let e = 13 + idx;
            counts[e] = c;
            used += c;
        }
    }
    if t_count >= 2048 {
        for (idx, &c) in [320usize, 144, 60, 44, 28, 18].iter().enumerate() {
            let e = 19 + idx;
            counts[e] = c;
            used += c;
        }
    }

    let mut rng = Rng::new(seed);
    let tail_start = if t_count >= 2048 {
        25
    } else if t_count >= 1024 {
        19
    } else {
        13
    };
    let mut rem = total_slots - used;
    while rem > 0 {
        // Skew remainder toward lower-numbered tail experts so multi-tier counts appear naturally.
        let r = rng.next_u32();
        let e = if (r % 4) == 0 {
            tail_start + ((rng.next_u32() as usize) % 24)
        } else {
            tail_start + ((rng.next_u32() as usize) % (N_EXP - tail_start))
        };
        if counts[e] < t_count {
            counts[e] += 1;
            rem -= 1;
        }
    }

    // Verify all 7 histogram buckets are represented.
    assert!(counts.iter().any(|&c| c == 1), "missing m_cnt=1 at T={t_count}");
    assert!(counts.iter().any(|&c| c == 2), "missing m_cnt=2 at T={t_count}");
    assert!(
        counts.iter().any(|&c| (3..=16).contains(&c)),
        "missing m_cnt=3..16 at T={t_count}"
    );
    assert!(
        counts.iter().any(|&c| (17..=32).contains(&c)),
        "missing m_cnt=17..32 at T={t_count}"
    );
    assert!(
        counts.iter().any(|&c| (33..=48).contains(&c)),
        "missing m_cnt=33..48 at T={t_count}"
    );
    assert!(
        counts.iter().any(|&c| (49..=64).contains(&c)),
        "missing m_cnt=49..64 at T={t_count}"
    );
    assert!(counts.iter().any(|&c| c > 64), "missing m_cnt>64 at T={t_count}");

    // Assign expert occurrences round-robin over tokens so every token gets 8 distinct experts.
    let mut ids = vec![0i32; total_slots];
    let mut cursor = 0usize;
    for (e, &c) in counts.iter().enumerate() {
        for _ in 0..c {
            let tok = cursor % t_count;
            let k = cursor / t_count;
            ids[tok * TOP_K + k] = e as i32;
            cursor += 1;
        }
    }
    assert_eq!(cursor, total_slots);

    let mut weights = vec![0.0f32; total_slots];
    for tok in 0..t_count {
        rng.shuffle(&mut ids[tok * TOP_K..(tok + 1) * TOP_K]);
        let mut w_sum = 0.0f32;
        let mut raw_w = [0.0f32; TOP_K];
        for k in 0..TOP_K {
            let w = rng.next_f32_range(0.05, 1.0);
            raw_w[k] = w;
            w_sum += w;
        }
        for k in 0..TOP_K {
            weights[tok * TOP_K + k] = raw_w[k] / w_sum;
        }
    }
    (ids, weights, counts)
}

fn make_pure_wmma_router_fixture_6b(seed: u64) -> (Vec<i32>, Vec<f32>, [usize; 256]) {
    // T = 256, 32 experts each receiving exactly 64 slots (= 2048 slots total):
    // every group in both M=16 (128x16) and M=64 (32x64) is >= 3 slots (pure WMMA).
    const T: usize = 256;
    const TOP_K: usize = 8;
    let total_slots = T * TOP_K;
    let mut counts = [0usize; 256];
    for c in counts.iter_mut().take(32) {
        *c = 64;
    }
    let mut ids = vec![0i32; total_slots];
    let mut cursor = 0usize;
    for (e, &c) in counts.iter().enumerate() {
        for _ in 0..c {
            let tok = cursor % T;
            let k = cursor / T;
            ids[tok * TOP_K + k] = e as i32;
            cursor += 1;
        }
    }
    let mut rng = Rng::new(seed);
    let mut weights = vec![0.0f32; total_slots];
    for tok in 0..T {
        rng.shuffle(&mut ids[tok * TOP_K..(tok + 1) * TOP_K]);
        let mut w_sum = 0.0f32;
        let mut raw_w = [0.0f32; TOP_K];
        for k in 0..TOP_K {
            let w = rng.next_f32_range(0.05, 1.0);
            raw_w[k] = w;
            w_sum += w;
        }
        for k in 0..TOP_K {
            weights[tok * TOP_K + k] = raw_w[k] / w_sum;
        }
    }
    (ids, weights, counts)
}

fn run_suite6b_moe_m64(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 6B (Wave 82): M=64 Wide-Prefill MoE gate_up & down (k=2048, inter=512, hidden=2048, n_exp=256) ==="
    );

    let f_b16 = match kernels.kernel("ferrite_w81_moe_build_groups_m16_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_build_groups_m16_fast: {e}"));
            return;
        }
    };
    let f_b64 = match kernels.kernel("ferrite_w82_moe_build_groups_m64_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_build_groups_m64_fast: {e}"));
            return;
        }
    };
    let f_gu_w65 = match kernels.kernel("ferrite_w65_moe_dotrun_gate_up") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w65_moe_dotrun_gate_up: {e}"));
            return;
        }
    };
    let f_gu_kw1 = match kernels.kernel("ferrite_w81_moe_dotrun_gu_kw1") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w81_moe_dotrun_gu_kw1: {e}"));
            return;
        }
    };
    let f_gu_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_gu_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_gu_m64: {e}"));
            return;
        }
    };
    let f_dn_w65 = match kernels.kernel("ferrite_w65_moe_dotrun_down") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w65_moe_dotrun_down: {e}"));
            return;
        }
    };
    let f_dn_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_dn_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_dn_m64: {e}"));
            return;
        }
    };

    const K_DIM: usize = 2048;
    const INTER_DIM: usize = 512;
    const HIDDEN_DIM: usize = 2048;
    const GU_ROWS: usize = 2 * INTER_DIM; // 1024
    const TOP_K: usize = 8;
    const N_EXPERTS: usize = 256;
    const T_MAX: usize = 2048;
    const MAX_SLOTS: usize = T_MAX * TOP_K; // 16384

    const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2); // 1,048,576 B
    const GU_SCALE_BYTES: usize = GU_ROWS * 4; // 4,096 B
    const GU_EXP_STRIDE: usize = GU_CODE_BYTES + GU_SCALE_BYTES; // 1,052,672 B

    const DN_CODE_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 2); // 524,288 B
    const DN_SCALE_BYTES: usize = HIDDEN_DIM * 4; // 8,192 B
    const DN_EXP_STRIDE: usize = DN_CODE_BYTES + DN_SCALE_BYTES; // 532,480 B

    let gu_blob_bytes = N_EXPERTS * GU_EXP_STRIDE; // ~257 MiB
    let dn_blob_bytes = N_EXPERTS * DN_EXP_STRIDE; // ~130 MiB
    let max_g16_cap = exact_moe_max_groups_m16(T_MAX as u32) as usize;
    let max_g64_cap = exact_moe_max_groups_m64(T_MAX as u32) as usize;
    let gu_out_bytes = MAX_SLOTS * INTER_DIM * 4; // 32 MiB
    let dn_out_bytes = MAX_SLOTS * HIDDEN_DIM * 4; // 128 MiB

    let cap = align_up(
        T_MAX * K_DIM
            + T_MAX * (K_DIM / 128) * 4
            + MAX_SLOTS * INTER_DIM
            + MAX_SLOTS * (INTER_DIM / 128) * 4
            + gu_blob_bytes
            + dn_blob_bytes
            + MAX_SLOTS * 4
            + MAX_SLOTS * 4
            + max_g16_cap * (4 + 4 + 16 * 4 * 3)
            + max_g64_cap * (4 + 4 + 64 * 4 * 3)
            + 2 * gu_out_bytes
            + 2 * dn_out_bytes
            + 65_536,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 6B VramBuffer::alloc ({cap} B): {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_x = arena.take(T_MAX * K_DIM);
    let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
    let p_mid = arena.take(MAX_SLOTS * INTER_DIM);
    let p_mids = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);

    let p_gu_blob = arena.take(gu_blob_bytes);
    let p_gu_codes = p_gu_blob;
    let p_gu_scales = p_gu_blob + GU_CODE_BYTES as u64;

    let p_dn_blob = arena.take(dn_blob_bytes);
    let p_dn_codes = p_dn_blob;
    let p_dn_scales = p_dn_blob + DN_CODE_BYTES as u64;

    let p_rids = arena.take(MAX_SLOTS * 4);
    let p_rw = arena.take(MAX_SLOTS * 4);

    let p_gexp_16 = arena.take(max_g16_cap * 4);
    let p_gcnt_16 = arena.take(max_g16_cap * 4);
    let p_gtok_16 = arena.take(max_g16_cap * 16 * 4);
    let p_gout_16 = arena.take(max_g16_cap * 16 * 4);
    let p_gw_16 = arena.take(max_g16_cap * 16 * 4);

    let p_gexp_64 = arena.take(max_g64_cap * 4);
    let p_gcnt_64 = arena.take(max_g64_cap * 4);
    let p_gtok_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gout_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gw_64 = arena.take(max_g64_cap * 64 * 4);

    let p_out_gu_w65 = arena.take(gu_out_bytes);
    let p_out_gu_m64 = arena.take(gu_out_bytes);
    let p_out_dn_w65 = arena.take(dn_out_bytes);
    let p_out_dn_m64 = arena.take(dn_out_bytes);

    let x_host = synth_i8_sym(T_MAX * K_DIM, 0x6B01);
    let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x6B02, 0.002, 0.01);
    let mid_host = synth_i8_sym(MAX_SLOTS * INTER_DIM, 0x6B03);
    let mids_host = synth_f32(MAX_SLOTS * (INTER_DIM / 128), 0x6B04, 0.002, 0.01);

    let fill_trellis_blob =
        |blob_bytes: usize, code_bytes: usize, n_rows: usize, exp_stride: usize, seed: u64| {
            let mut blob = vec![0u8; blob_bytes];
            let mut rng = Rng::new(seed);
            for e in 0..N_EXPERTS {
                let exp_slice = &mut blob[e * exp_stride..(e + 1) * exp_stride];
                let (code_slice, scale_bytes) = exp_slice.split_at_mut(code_bytes);
                let mut i = 0usize;
                while i + 8 <= code_slice.len() {
                    code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                    i += 8;
                }
                for r in 0..n_rows {
                    let sc = rng.next_f32_range(1.0e-4, 4.0e-4);
                    scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                }
            }
            blob
        };

    let gu_blob_host =
        fill_trellis_blob(gu_blob_bytes, GU_CODE_BYTES, GU_ROWS, GU_EXP_STRIDE, 0x6B05);
    let dn_blob_host = fill_trellis_blob(
        dn_blob_bytes,
        DN_CODE_BYTES,
        HIDDEN_DIM,
        DN_EXP_STRIDE,
        0x6B06,
    );

    if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
        .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
        .and_then(|_| htod_slice(rt, stream, p_mid, &mid_host))
        .and_then(|_| htod_slice(rt, stream, p_mids, &mids_host))
        .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
        .and_then(|_| htod_slice(rt, stream, p_dn_blob, &dn_blob_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 6B upload: {e}"));
        return;
    }

    struct GuRow6B {
        t: usize,
        mg16: usize,
        mg64: usize,
        w65_us: f64,
        kw1_us: f64,
        m64_us: f64,
    }
    struct DnRow6B {
        t: usize,
        mg16: usize,
        mg64: usize,
        w65_us: f64,
        m64_us: f64,
    }
    let mut gu_rows: Vec<GuRow6B> = Vec::new();
    let mut dn_rows: Vec<DnRow6B> = Vec::new();

    struct Case6B {
        t: usize,
        pure_wmma: bool,
        label: &'static str,
    }
    let cases = [
        Case6B {
            t: 256,
            pure_wmma: false,
            label: "T=256_skewed",
        },
        Case6B {
            t: 1024,
            pure_wmma: false,
            label: "T=1024_skewed",
        },
        Case6B {
            t: 2048,
            pure_wmma: false,
            label: "T=2048_skewed",
        },
        Case6B {
            t: 256,
            pure_wmma: true,
            label: "T=256_pure_wmma",
        },
    ];

    for c in &cases {
        let t = c.t;
        let n_slots = t * TOP_K;
        let max_g16 = exact_moe_max_groups_m16(t as u32) as usize;
        let max_g64 = exact_moe_max_groups_m64(t as u32) as usize;
        let (rids, rw, _exp_hist) = if c.pure_wmma {
            make_pure_wmma_router_fixture_6b(0x6B64_0256)
        } else {
            make_skewed_router_fixture_6b(t, 0x6B00u64 + t as u64)
        };

        let cpu16 = cpu_build_groups_m16(&rids, &rw, max_g16);
        let cpu64 = cpu_build_groups_m64(&rids, &rw, max_g64);

        let mut slot_wmma_16 = vec![false; n_slots];
        for g in 0..cpu16.total_groups {
            let cnt = cpu16.counts[g] as usize;
            if cnt >= 3 {
                for m in 0..cnt {
                    slot_wmma_16[cpu16.out_slots[g * 16 + m] as usize] = true;
                }
            }
        }
        let mut slot_wmma_64 = vec![false; n_slots];
        for g in 0..cpu64.total_groups {
            let cnt = cpu64.counts[g] as usize;
            if cnt >= 3 {
                for m in 0..cnt {
                    slot_wmma_64[cpu64.out_slots[g * 64 + m] as usize] = true;
                }
            }
        }
        let slot_both_wmma: Vec<bool> = slot_wmma_16
            .iter()
            .zip(slot_wmma_64.iter())
            .map(|(&a, &b)| a && b)
            .collect();
        let n_both_wmma = slot_both_wmma.iter().filter(|&&b| b).count();
        if c.pure_wmma {
            assert_eq!(n_both_wmma, n_slots, "pure_wmma must cover all slots");
        }

        let mut a_b16 = KernelArgs::new();
        a_b16
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_16)
            .push(p_gcnt_16)
            .push(p_gtok_16)
            .push(p_gout_16)
            .push(p_gw_16)
            .push(t as u32)
            .push(max_g16 as u32);
        let mut a_b64 = KernelArgs::new();
        a_b64
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_64)
            .push(p_gcnt_64)
            .push(p_gtok_64)
            .push(p_gout_64)
            .push(p_gw_64)
            .push(t as u32)
            .push(max_g64 as u32);

        let make_gu_args = |p_exp: u64, p_cnt: u64, p_tok: u64, p_out_s: u64, p_out: u64| {
            let mut a = KernelArgs::new();
            a.push(p_x)
                .push(p_xs)
                .push(p_gu_codes)
                .push(p_gu_scales)
                .push(0u64)
                .push(p_exp)
                .push(p_cnt)
                .push(p_tok)
                .push(p_out_s)
                .push(p_out)
                .push(K_DIM as u32)
                .push(INTER_DIM as u32)
                .push(GU_EXP_STRIDE as u64);
            a
        };
        let make_dn_args =
            |p_exp: u64, p_cnt: u64, p_in_s: u64, p_tok: u64, p_gw: u64, p_out: u64| {
                let mut a = KernelArgs::new();
                a.push(p_mid)
                    .push(p_mids)
                    .push(p_dn_codes)
                    .push(p_dn_scales)
                    .push(0u64)
                    .push(p_exp)
                    .push(p_cnt)
                    .push(p_in_s)
                    .push(p_tok)
                    .push(p_gw)
                    .push(p_out)
                    .push(HIDDEN_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(DN_EXP_STRIDE as u64);
                a
            };

        let mut a_gu_w65 = make_gu_args(p_gexp_16, p_gcnt_16, p_gtok_16, p_gout_16, p_out_gu_w65);
        let mut a_gu_kw1 = make_gu_args(p_gexp_16, p_gcnt_16, p_gtok_16, p_gout_16, p_out_gu_w65);
        let mut a_gu_m64 = make_gu_args(p_gexp_64, p_gcnt_64, p_gtok_64, p_gout_64, p_out_gu_m64);

        let mut a_dn_w65 = make_dn_args(
            p_gexp_16,
            p_gcnt_16,
            p_gout_16,
            p_gtok_16,
            p_gw_16,
            p_out_dn_w65,
        );
        let mut a_dn_m64 = make_dn_args(
            p_gexp_64,
            p_gcnt_64,
            p_gout_64,
            p_gtok_64,
            p_gw_64,
            p_out_dn_m64,
        );

        let blk_b = [256u32, 1, 1];
        let blk_m = [128u32, 1, 1];
        let g_gu_w65 = [(INTER_DIM / 32) as u32, max_g16 as u32, 1];
        let g_gu_kw1 = [(INTER_DIM / 64) as u32, max_g16 as u32, 1];
        let g_gu_m64 = [(INTER_DIM / 64) as u32, max_g64 as u32, 1];
        let g_dn_w65 = [(HIDDEN_DIM / 64) as u32, max_g16 as u32, 1];
        let g_dn_m64 = [(HIDDEN_DIM / 64) as u32, max_g64 as u32, 1];

        let run_res = htod_slice(rt, stream, p_rids, &rids)
            .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
            .and_then(|_| stream.synchronize())
            .and_then(|_| launch_kernel(f_b16, [1, 1, 1], blk_b, 0, stream.handle(), &mut a_b16))
            .and_then(|_| launch_kernel(f_b64, [1, 1, 1], blk_b, 0, stream.handle(), &mut a_b64))
            .and_then(|_| launch_kernel(f_gu_w65, g_gu_w65, blk_m, 0, stream.handle(), &mut a_gu_w65))
            .and_then(|_| launch_kernel(f_gu_m64, g_gu_m64, blk_m, 0, stream.handle(), &mut a_gu_m64))
            .and_then(|_| launch_kernel(f_dn_w65, g_dn_w65, blk_m, 0, stream.handle(), &mut a_dn_w65))
            .and_then(|_| launch_kernel(f_dn_m64, g_dn_m64, blk_m, 0, stream.handle(), &mut a_dn_m64))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 6B {} launch: {e}", c.label));
            return;
        }

        let n_gu_out = n_slots * INTER_DIM;
        let out_gu_w65 = match dtoh_vec::<f32>(rt, stream, p_out_gu_w65, n_gu_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6B {} dtoh gu_w65: {e}", c.label));
                return;
            }
        };
        let out_gu_m64 = match dtoh_vec::<f32>(rt, stream, p_out_gu_m64, n_gu_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6B {} dtoh gu_m64: {e}", c.label));
                return;
            }
        };
        let n_dn_out = n_slots * HIDDEN_DIM;
        let out_dn_w65 = match dtoh_vec::<f32>(rt, stream, p_out_dn_w65, n_dn_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6B {} dtoh dn_w65: {e}", c.label));
                return;
            }
        };
        let out_dn_m64 = match dtoh_vec::<f32>(rt, stream, p_out_dn_m64, n_dn_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 6B {} dtoh dn_m64: {e}", c.label));
                return;
            }
        };

        let check_m64_parity = |ref_v: &[f32], cand_v: &[f32], out_cols: usize| -> (f32, f32, f32, f32, usize) {
            let mut max_abs_wmma = 0.0f32;
            let mut max_abs_all = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut nf = 0usize;
            for (idx, (&a, &b)) in ref_v.iter().zip(cand_v.iter()).enumerate() {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_ref = max_ref.max(a.abs());
                    let d = (a - b).abs();
                    max_abs_all = max_abs_all.max(d);
                    if slot_both_wmma[idx / out_cols] {
                        max_abs_wmma = max_abs_wmma.max(d);
                    }
                }
            }
            let rel_all = max_abs_all / max_ref.max(1e-12);
            (max_abs_wmma, max_abs_all, max_ref, rel_all, nf)
        };

        let (gu_wmma_abs, gu_all_abs, gu_ref, gu_rel, gu_nf) =
            check_m64_parity(&out_gu_w65, &out_gu_m64, INTER_DIM);
        let (dn_wmma_abs, dn_all_abs, dn_ref, dn_rel, dn_nf) =
            check_m64_parity(&out_dn_w65, &out_dn_m64, HIDDEN_DIM);

        tally.check(
            &format!(
                "6B MoE gu_m64 vs w65 {} (G16={max_g16}->G64={max_g64}, wmma_slots={n_both_wmma}/{n_slots}): wmma_abs={gu_wmma_abs:.3e}, all_abs={gu_all_abs:.3e} (ref={gu_ref:.3e}, rel={gu_rel:.3e}), nf={gu_nf}",
                c.label
            ),
            gu_nf == 0 && gu_wmma_abs <= 1e-4 && gu_rel <= 5e-3,
        );
        tally.check(
            &format!(
                "6B MoE dn_m64 vs w65_down {} (G16={max_g16}->G64={max_g64}, wmma_slots={n_both_wmma}/{n_slots}): wmma_abs={dn_wmma_abs:.3e}, all_abs={dn_all_abs:.3e} (ref={dn_ref:.3e}, rel={dn_rel:.3e}), nf={dn_nf}",
                c.label
            ),
            dn_nf == 0 && dn_wmma_abs <= 1e-4 && dn_rel <= 5e-3,
        );

        if !c.pure_wmma {
            let reps = 15usize;
            let mut t_gu_w65 = [0.0f64; ROUNDS];
            let mut t_gu_kw1 = [0.0f64; ROUNDS];
            let mut t_gu_m64 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                for k in 0..3 {
                    let which = (k + r) % 3;
                    let res = match which {
                        0 => time_kernel_us(stream, f_gu_w65, g_gu_w65, blk_m, &mut a_gu_w65, 5, reps),
                        1 => time_kernel_us(stream, f_gu_kw1, g_gu_kw1, blk_m, &mut a_gu_kw1, 5, reps),
                        _ => time_kernel_us(stream, f_gu_m64, g_gu_m64, blk_m, &mut a_gu_m64, 5, reps),
                    };
                    match res {
                        Ok(us) => match which {
                            0 => t_gu_w65[r] = us,
                            1 => t_gu_kw1[r] = us,
                            _ => t_gu_m64[r] = us,
                        },
                        Err(e) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("Suite 6B {} gu timing: {e}", c.label));
                            return;
                        }
                    }
                }
            }
            gu_rows.push(GuRow6B {
                t,
                mg16: max_g16,
                mg64: max_g64,
                w65_us: median_f64(&mut t_gu_w65),
                kw1_us: median_f64(&mut t_gu_kw1),
                m64_us: median_f64(&mut t_gu_m64),
            });

            let mut t_dn_w65 = [0.0f64; ROUNDS];
            let mut t_dn_m64 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_dn_w65, g_dn_w65, blk_m, &mut a_dn_w65, 5, reps);
                    let b = time_kernel_us(stream, f_dn_m64, g_dn_m64, blk_m, &mut a_dn_m64, 5, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_dn_m64, g_dn_m64, blk_m, &mut a_dn_m64, 5, reps);
                    let a = time_kernel_us(stream, f_dn_w65, g_dn_w65, blk_m, &mut a_dn_w65, 5, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_dn_w65[r] = a;
                        t_dn_m64[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 6B {} dn timing: {e}", c.label));
                        return;
                    }
                }
            }
            dn_rows.push(DnRow6B {
                t,
                mg16: max_g16,
                mg64: max_g64,
                w65_us: median_f64(&mut t_dn_w65),
                m64_us: median_f64(&mut t_dn_m64),
            });
        }
    }

    println!("\n--- Suite 6B Timing Table (MoE gate_up: w65 vs gu_kw1 vs gu_m64) ---");
    println!(
        "  {:>4} | {:>5} | {:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8}",
        "T", "mg16", "mg64", "w65 (us)", "kw1 (us)", "m64 (us)", "kw1 x40", "m64 x40", "w65/m64", "kw1/m64"
    );
    for r in &gu_rows {
        println!(
            "  {:>4} | {:>5} | {:>5} | {:>10.2} | {:>10.2} | {:>10.2} | {:>7.2} ms | {:>7.2} ms | {:>7.2}x | {:>7.2}x",
            r.t,
            r.mg16,
            r.mg64,
            r.w65_us,
            r.kw1_us,
            r.m64_us,
            r.kw1_us * 40.0 / 1000.0,
            r.m64_us * 40.0 / 1000.0,
            r.w65_us / r.m64_us,
            r.kw1_us / r.m64_us,
        );
    }

    println!("\n--- Suite 6B Timing Table (MoE down: w65_down vs dn_m64) ---");
    println!(
        "  {:>4} | {:>5} | {:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8}",
        "T", "mg16", "mg64", "w65 (us)", "m64 (us)", "w65 x40", "m64 x40", "w65/m64"
    );
    for r in &dn_rows {
        println!(
            "  {:>4} | {:>5} | {:>5} | {:>10.2} | {:>10.2} | {:>7.2} ms | {:>7.2} ms | {:>7.2}x",
            r.t,
            r.mg16,
            r.mg64,
            r.w65_us,
            r.m64_us,
            r.w65_us * 40.0 / 1000.0,
            r.m64_us * 40.0 / 1000.0,
            r.w65_us / r.m64_us,
        );
    }
}

// ===========================================================================
// Suite 7: Wave 83 Dense Trunk (`ferrite_dense_trunk.hip`)
// ===========================================================================

fn run_suite7_w83_dense_trunk(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!("\n=== Suite 7: Wave 83 Dense Trunk (ferrite_dense_trunk.hip) ===");

    // ---- 7A: ferrite_w83_trellis_u5_decode_i8 + ferrite_w83_dense_i8_rowscale_bf16_t128 vs ferrite_w81_trellis_u5_wmma_t64 ----
    {
        println!(
            "\n--- 7A: w83_trellis_u5_decode_i8 + w83_dense_i8_rowscale_bf16_t128 vs w81_trellis_u5_wmma_t64 ---"
        );
        let f_t64 = match kernels.kernel("ferrite_w81_trellis_u5_wmma_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_trellis_u5_wmma_t64: {e}"));
                return;
            }
        };
        let f_dec = match kernels.kernel("ferrite_w83_trellis_u5_decode_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_trellis_u5_decode_i8: {e}"));
                return;
            }
        };
        let f_gemm = match kernels.kernel("ferrite_w83_dense_i8_rowscale_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_rowscale_bf16_t128: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const OUT_MAX: usize = 12288;
        const T_MAX: usize = 1024;
        const MAX_CODE_BYTES: usize = (OUT_MAX / 16) * (K_DIM / 128) * 1280;

        let cap = align_up(
            T_MAX * K_DIM
                + T_MAX * (K_DIM / 128) * 4
                + MAX_CODE_BYTES
                + OUT_MAX * K_DIM
                + OUT_MAX * 4
                + 2 * (T_MAX * OUT_MAX * 2)
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 7A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM);
        let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_codes = arena.take(MAX_CODE_BYTES);
        let p_wi8 = arena.take(OUT_MAX * K_DIM);
        let p_rs = arena.take(OUT_MAX * 4);
        let p_out_t64 = arena.take(T_MAX * OUT_MAX * 2);
        let p_out_t128 = arena.take(T_MAX * OUT_MAX * 2);

        let x_host = synth_i8_sym(T_MAX * K_DIM, 0x7A01);
        let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x7A02, 0.002, 0.008);
        let rs_host = synth_f32(OUT_MAX, 0x7A03, 5.0e-5, 2.0e-4);
        let mut codes_host = vec![0u8; MAX_CODE_BYTES];
        {
            let mut rng = Rng::new(0x7A04);
            let mut i = 0usize;
            while i + 8 <= codes_host.len() {
                codes_host[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                i += 8;
            }
        }

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_codes, &codes_host))
            .and_then(|_| htod_slice(rt, stream, p_rs, &rs_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 7A upload: {e}"));
            return;
        }

        println!(
            "  {:>11} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8} | {:>9} | {:>9} | {:>7}",
            "shape",
            "T",
            "t64 (us)",
            "dec (us)",
            "gemm(us)",
            "w83 (us)",
            "speedup",
            "max_abs",
            "max_rel",
            "bad_tol"
        );
        let blk = [256u32, 1, 1];
        for &out_dim in &[12288usize, 8192usize] {
            for &t in &[256usize, 1024usize] {
                let mut a_t64 = KernelArgs::new();
                a_t64
                    .push(p_x)
                    .push(p_xs)
                    .push(p_codes)
                    .push(p_rs)
                    .push(p_out_t64)
                    .push(K_DIM as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g_t64 = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(64), 1];

                let mut a_dec = KernelArgs::new();
                a_dec
                    .push(p_codes)
                    .push(p_wi8)
                    .push(K_DIM as u32)
                    .push(out_dim as u32);
                let g_dec = [(out_dim as u32).div_ceil(128), (K_DIM / 128) as u32, 1];

                let mut a_gemm = KernelArgs::new();
                a_gemm
                    .push(p_x)
                    .push(p_xs)
                    .push(p_wi8)
                    .push(p_rs)
                    .push(p_out_t128)
                    .push(K_DIM as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g_gemm = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(128), 1];

                let run_res = launch_kernel(f_t64, g_t64, blk, 0, stream.handle(), &mut a_t64)
                    .and_then(|_| launch_kernel(f_dec, g_dec, blk, 0, stream.handle(), &mut a_dec))
                    .and_then(|_| launch_kernel(f_gemm, g_gemm, blk, 0, stream.handle(), &mut a_gemm))
                    .and_then(|_| stream.synchronize());
                if let Err(e) = run_res {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7A ({K_DIM}->{out_dim}) T={t} launch: {e}"));
                    return;
                }

                let n_el = t * out_dim;
                let out_a = match dtoh_vec::<u16>(rt, stream, p_out_t64, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7A ({K_DIM}->{out_dim}) T={t} dtoh t64: {e}"));
                        return;
                    }
                };
                let out_b = match dtoh_vec::<u16>(rt, stream, p_out_t128, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7A ({K_DIM}->{out_dim}) T={t} dtoh w83: {e}"));
                        return;
                    }
                };

                let mut max_abs = 0.0f32;
                let mut max_ref = 0.0f32;
                let mut max_ulp = 0i32;
                let mut bad_tol = 0usize;
                let mut non_finite = 0usize;
                for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        non_finite += 1;
                    } else {
                        let abs_diff = (fa - fb).abs();
                        let ulp_diff = bf16_ulp_diff(ra, rb);
                        max_abs = max_abs.max(abs_diff);
                        max_ref = max_ref.max(fa.abs());
                        max_ulp = max_ulp.max(ulp_diff);
                        if ulp_diff > 1 && abs_diff > 1e-5 {
                            bad_tol += 1;
                        }
                    }
                }
                let max_rel = max_abs / max_ref.max(1e-12);

                let reps = 20usize;
                let mut tt64 = [0.0f64; ROUNDS];
                let mut tdec = [0.0f64; ROUNDS];
                let mut tgemm = [0.0f64; ROUNDS];
                let mut tw83 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r64, r83) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_t64, g_t64, blk, &mut a_t64, 4, reps);
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(f_dec, g_dec, blk, 0, stream.handle(), &mut a_dec)?;
                            launch_kernel(f_gemm, g_gemm, blk, 0, stream.handle(), &mut a_gemm)
                        });
                        (a, b)
                    } else {
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(f_dec, g_dec, blk, 0, stream.handle(), &mut a_dec)?;
                            launch_kernel(f_gemm, g_gemm, blk, 0, stream.handle(), &mut a_gemm)
                        });
                        let a = time_kernel_us(stream, f_t64, g_t64, blk, &mut a_t64, 4, reps);
                        (a, b)
                    };
                    let rd = time_kernel_us(stream, f_dec, g_dec, blk, &mut a_dec, 4, reps);
                    let rg = time_kernel_us(stream, f_gemm, g_gemm, blk, &mut a_gemm, 4, reps);
                    match (r64, r83, rd, rg) {
                        (Ok(a), Ok(b), Ok(d), Ok(g)) => {
                            tt64[r] = a;
                            tw83[r] = b;
                            tdec[r] = d;
                            tgemm[r] = g;
                        }
                        (Err(e), _, _, _)
                        | (_, Err(e), _, _)
                        | (_, _, Err(e), _)
                        | (_, _, _, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("7A ({K_DIM}->{out_dim}) T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let t64_us = median_f64(&mut tt64);
                let dec_us = median_f64(&mut tdec);
                let gemm_us = median_f64(&mut tgemm);
                let w83_us = median_f64(&mut tw83);
                let sp = t64_us / w83_us;
                let shape_lbl = format!("{K_DIM}->{out_dim}");
                println!(
                    "  {:>11} | {:>4} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>7.2}x | {:>9.3e} | {:>9.3e} | {:>7}",
                    shape_lbl, t, t64_us, dec_us, gemm_us, w83_us, sp, max_abs, max_rel, bad_tol
                );
                tally.check(
                    &format!(
                        "7A trellis_u5_decode+rowscale_t128 ({shape_lbl}) T={t}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, bad_tol={bad_tol}, max_ulp={max_ulp}, nf={non_finite}, {sp:.2}x"
                    ),
                    non_finite == 0 && bad_tol == 0 && max_rel <= 1e-2,
                );
            }
        }
    }

    // ---- 7B: dense_i8_proj_bf16_t128 vs t64 & dense_i8_proj_f32_t128 vs t64 ----
    {
        println!(
            "\n--- 7B: w83_dense_i8_proj_{{bf16,f32}}_t128 vs w81_dense_i8_proj_{{bf16,f32}}_t64 ---"
        );
        let f_bf16_64 = match kernels.kernel("ferrite_w81_dense_i8_proj_bf16_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_dense_i8_proj_bf16_t64: {e}"));
                return;
            }
        };
        let f_bf16_128 = match kernels.kernel("ferrite_w83_dense_i8_proj_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_proj_bf16_t128: {e}"));
                return;
            }
        };
        let f_f32_64 = match kernels.kernel("ferrite_w81_dense_i8_proj_f32_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_dense_i8_proj_f32_t64: {e}"));
                return;
            }
        };
        let f_f32_128 = match kernels.kernel("ferrite_w83_dense_i8_proj_f32_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_proj_f32_t128: {e}"));
                return;
            }
        };

        const K_MAX: usize = 2048;
        const OUT_DIM: usize = 2048;
        const T_MAX: usize = 1024;
        let cap = align_up(
            T_MAX * K_MAX
                + T_MAX * (K_MAX / 128) * 4
                + OUT_DIM * K_MAX
                + OUT_DIM * (K_MAX / 128) * 2
                + 2 * (T_MAX * OUT_DIM * 4)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 7B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_MAX);
        let p_xs = arena.take(T_MAX * (K_MAX / 128) * 4);
        let p_w = arena.take(OUT_DIM * K_MAX);
        let p_ws = arena.take(OUT_DIM * (K_MAX / 128) * 2);
        let p_out_a = arena.take(T_MAX * OUT_DIM * 4);
        let p_out_b = arena.take(T_MAX * OUT_DIM * 4);

        let x_host = synth_i8_sym(T_MAX * K_MAX, 0x7B01);
        let xs_host = synth_f32(T_MAX * (K_MAX / 128), 0x7B02, 0.005, 0.02);
        let w_host = synth_i8_sym(OUT_DIM * K_MAX, 0x7B03);
        let ws_host = synth_bf16(OUT_DIM * (K_MAX / 128), 0x7B04, 0.02);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 7B upload: {e}"));
            return;
        }

        println!(
            "  {:>16} | {:>4} | {:>9} | {:>9} | {:>8} | {:>9} | {:>10}",
            "variant", "T", "t64 (us)", "t128(us)", "speedup", "byte_diff", "max_abs"
        );
        let blk = [256u32, 1, 1];
        for &t in &[256usize, 1024usize] {
            // BF16 (k=2048, out=2048)
            {
                const K_DIM: usize = 2048;
                let mut a64 = KernelArgs::new();
                a64.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_a)
                    .push(K_DIM as u32)
                    .push(OUT_DIM as u32)
                    .push(t as u32);
                let g64 = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(64), 1];

                let mut a128 = KernelArgs::new();
                a128.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_b)
                    .push(K_DIM as u32)
                    .push(OUT_DIM as u32)
                    .push(t as u32);
                let g128 = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(128), 1];

                if let Err(e) = launch_kernel(f_bf16_64, g64, blk, 0, stream.handle(), &mut a64)
                    .and_then(|_| launch_kernel(f_bf16_128, g128, blk, 0, stream.handle(), &mut a128))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7B bf16 T={t} launch: {e}"));
                    return;
                }

                let n_el = t * OUT_DIM;
                let oa = match dtoh_vec::<u16>(rt, stream, p_out_a, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7B bf16 T={t} dtoh a: {e}"));
                        return;
                    }
                };
                let ob = match dtoh_vec::<u16>(rt, stream, p_out_b, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7B bf16 T={t} dtoh b: {e}"));
                        return;
                    }
                };
                let byte_diffs = diff_bytes_u16(&oa, &ob);
                let mut max_abs = 0.0f32;
                let mut nf = 0usize;
                for (&ra, &rb) in oa.iter().zip(ob.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((fa - fb).abs());
                    }
                }

                let reps = 25usize;
                let mut t64 = [0.0f64; ROUNDS];
                let mut t128 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (ra, rb) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_bf16_64, g64, blk, &mut a64, 4, reps);
                        let b = time_kernel_us(stream, f_bf16_128, g128, blk, &mut a128, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_bf16_128, g128, blk, &mut a128, 4, reps);
                        let a = time_kernel_us(stream, f_bf16_64, g64, blk, &mut a64, 4, reps);
                        (a, b)
                    };
                    match (ra, rb) {
                        (Ok(a), Ok(b)) => {
                            t64[r] = a;
                            t128[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("7B bf16 T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us64 = median_f64(&mut t64);
                let us128 = median_f64(&mut t128);
                let sp = us64 / us128;
                println!(
                    "  {:>16} | {:>4} | {:>9.2} | {:>9.2} | {:>7.2}x | {:>9} | {:>10.3e}",
                    "bf16 2048->2048", t, us64, us128, sp, byte_diffs, max_abs
                );
                tally.check(
                    &format!(
                        "7B dense_i8_proj_bf16_t128 T={t}: max_abs={max_abs:.3e}, bytes={byte_diffs}B, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && max_abs <= 1e-4,
                );
            }

            // F32 (k=512, out=2048)
            {
                const K_DIM: usize = 512;
                let mut a64 = KernelArgs::new();
                a64.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_a)
                    .push(K_DIM as u32)
                    .push(OUT_DIM as u32)
                    .push(t as u32);
                let g64 = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(64), 1];

                let mut a128 = KernelArgs::new();
                a128.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_out_b)
                    .push(K_DIM as u32)
                    .push(OUT_DIM as u32)
                    .push(t as u32);
                let g128 = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(128), 1];

                if let Err(e) = launch_kernel(f_f32_64, g64, blk, 0, stream.handle(), &mut a64)
                    .and_then(|_| launch_kernel(f_f32_128, g128, blk, 0, stream.handle(), &mut a128))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7B f32 T={t} launch: {e}"));
                    return;
                }

                let n_el = t * OUT_DIM;
                let oa = match dtoh_vec::<f32>(rt, stream, p_out_a, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7B f32 T={t} dtoh a: {e}"));
                        return;
                    }
                };
                let ob = match dtoh_vec::<f32>(rt, stream, p_out_b, n_el) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7B f32 T={t} dtoh b: {e}"));
                        return;
                    }
                };
                let byte_diffs = diff_bytes_f32(&oa, &ob);
                let mut max_abs = 0.0f32;
                let mut nf = 0usize;
                for (&fa, &fb) in oa.iter().zip(ob.iter()) {
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((fa - fb).abs());
                    }
                }

                let reps = 25usize;
                let mut t64 = [0.0f64; ROUNDS];
                let mut t128 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (ra, rb) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_f32_64, g64, blk, &mut a64, 4, reps);
                        let b = time_kernel_us(stream, f_f32_128, g128, blk, &mut a128, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_f32_128, g128, blk, &mut a128, 4, reps);
                        let a = time_kernel_us(stream, f_f32_64, g64, blk, &mut a64, 4, reps);
                        (a, b)
                    };
                    match (ra, rb) {
                        (Ok(a), Ok(b)) => {
                            t64[r] = a;
                            t128[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("7B f32 T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us64 = median_f64(&mut t64);
                let us128 = median_f64(&mut t128);
                let sp = us64 / us128;
                println!(
                    "  {:>16} | {:>4} | {:>9.2} | {:>9.2} | {:>7.2}x | {:>9} | {:>10.3e}",
                    "f32 512->2048", t, us64, us128, sp, byte_diffs, max_abs
                );
                tally.check(
                    &format!(
                        "7B dense_i8_proj_f32_t128 T={t}: max_abs={max_abs:.3e}, bytes={byte_diffs}B, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && max_abs <= 1e-4,
                );
            }
        }
    }

    // ---- 7C: ferrite_w83_dense_bf16_proj_wmma_t32 vs ferrite_dense_bf16_proj (k=2048, out=64) ----
    {
        println!(
            "\n--- 7C: w83_dense_bf16_proj_wmma_t32 vs ferrite_dense_bf16_proj (k=2048, out=64) ---"
        );
        let f_base = match kernels.kernel("ferrite_dense_bf16_proj") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_bf16_proj: {e}"));
                return;
            }
        };
        let f_wmma = match kernels.kernel("ferrite_w83_dense_bf16_proj_wmma_t32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_bf16_proj_wmma_t32: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const OUT_DIM: usize = 64;
        const T_MAX: usize = 1024;
        let cap = align_up(
            T_MAX * K_DIM * 2 + OUT_DIM * K_DIM * 2 + 2 * (T_MAX * OUT_DIM * 4) + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 7C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM * 2);
        let p_w = arena.take(OUT_DIM * K_DIM * 2);
        let p_out_b = arena.take(T_MAX * OUT_DIM * 4);
        let p_out_w = arena.take(T_MAX * OUT_DIM * 4);

        let x_host = synth_bf16(T_MAX * K_DIM, 0x7C01, 0.25);
        let w_host = synth_bf16(OUT_DIM * K_DIM, 0x7C02, 0.25);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 7C upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>10}",
            "T", "base (us)", "wmma (us)", "base x30", "wmma x30", "speedup", "max_rel"
        );
        for &t in &[256usize, 1024usize] {
            let mut a_b = KernelArgs::new();
            a_b.push(p_x)
                .push(p_w)
                .push(p_out_b)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32);
            let g_b = [(OUT_DIM as u32).div_ceil(8), t as u32, 1];
            let blk_b = [256u32, 1, 1];

            let mut a_w = KernelArgs::new();
            a_w.push(p_x)
                .push(p_w)
                .push(p_out_w)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_w = [(OUT_DIM as u32).div_ceil(16), (t as u32).div_ceil(32), 1];
            let blk_w = [128u32, 1, 1];

            if let Err(e) = launch_kernel(f_base, g_b, blk_b, 0, stream.handle(), &mut a_b)
                .and_then(|_| launch_kernel(f_wmma, g_w, blk_w, 0, stream.handle(), &mut a_w))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("7C T={t} launch: {e}"));
                return;
            }

            let n_el = t * OUT_DIM;
            let ob = match dtoh_vec::<f32>(rt, stream, p_out_b, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7C T={t} dtoh base: {e}"));
                    return;
                }
            };
            let ow = match dtoh_vec::<f32>(rt, stream, p_out_w, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7C T={t} dtoh wmma: {e}"));
                    return;
                }
            };

            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut nf = 0usize;
            for (&fb, &fw) in ob.iter().zip(ow.iter()) {
                if !fb.is_finite() || !fw.is_finite() {
                    nf += 1;
                } else {
                    max_abs = max_abs.max((fb - fw).abs());
                    max_ref = max_ref.max(fb.abs());
                }
            }
            let max_rel = max_abs / max_ref.max(1e-12);

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_base, g_b, blk_b, &mut a_b, 5, reps);
                    let w = time_kernel_us(stream, f_wmma, g_w, blk_w, &mut a_w, 5, reps);
                    (b, w)
                } else {
                    let w = time_kernel_us(stream, f_wmma, g_w, blk_w, &mut a_w, 5, reps);
                    let b = time_kernel_us(stream, f_base, g_b, blk_b, &mut a_b, 5, reps);
                    (b, w)
                };
                match (rb, rw) {
                    (Ok(b), Ok(w)) => {
                        tb[r] = b;
                        tw[r] = w;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7C T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let wmma_us = median_f64(&mut tw);
            let sp = base_us / wmma_us;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {:>10.3e}",
                t,
                base_us,
                wmma_us,
                base_us * 30.0 / 1000.0,
                wmma_us * 30.0 / 1000.0,
                sp,
                max_rel
            );
            tally.check(
                &format!(
                    "7C dense_bf16_proj_wmma_t32 T={t}: max_rel={max_rel:.3e} (max_abs={max_abs:.3e}), nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_rel <= 1e-3,
            );
        }
    }

    // ---- 7D: ferrite_w83_shexp_i8_gate_up_silu_had_t64 vs batched (k=2048, inter=512) ----
    {
        println!(
            "\n--- 7D: w83_shexp_i8_gate_up_silu_had_t64 vs shexp_i8_gate_up_silu_had_batched (k=2048, inter=512) ---"
        );
        let f_bat = match kernels.kernel("ferrite_shexp_i8_gate_up_silu_had_batched") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_shexp_i8_gate_up_silu_had_batched: {e}"));
                return;
            }
        };
        let f_t64 = match kernels.kernel("ferrite_w83_shexp_i8_gate_up_silu_had_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_shexp_i8_gate_up_silu_had_t64: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const INTER: usize = 512;
        const T_MAX: usize = 1024;
        let cap = align_up(
            T_MAX * K_DIM
                + T_MAX * (K_DIM / 128) * 4
                + 2 * INTER * K_DIM
                + 2 * INTER * (K_DIM / 128) * 2
                + T_MAX * 4
                + 2 * (T_MAX * INTER)
                + 2 * (T_MAX * (INTER / 128) * 4)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 7D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM);
        let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_w = arena.take(2 * INTER * K_DIM);
        let p_ws = arena.take(2 * INTER * (K_DIM / 128) * 2);
        let p_gsc = arena.take(T_MAX * 4);
        let p_oi8_b = arena.take(T_MAX * INTER);
        let p_osc_b = arena.take(T_MAX * (INTER / 128) * 4);
        let p_oi8_t = arena.take(T_MAX * INTER);
        let p_osc_t = arena.take(T_MAX * (INTER / 128) * 4);

        let x_host = synth_i8_sym(T_MAX * K_DIM, 0x7D01);
        let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x7D02, 0.002, 0.01);
        let w_host = synth_i8_sym(2 * INTER * K_DIM, 0x7D03);
        let ws_host = synth_bf16(2 * INTER * (K_DIM / 128), 0x7D04, 0.01);
        let gsc_host = synth_f32(T_MAX, 0x7D05, 0.2, 0.9);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| htod_slice(rt, stream, p_gsc, &gsc_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 7D upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>8} | {:>10}",
            "T", "bat (us)", "t64 (us)", "bat x40", "t64 x40", "speedup", "max_i8_d", "max_sc_rel"
        );
        let blk = [256u32, 1, 1];
        for &t in &[256usize, 1024usize] {
            let mut a_bat = KernelArgs::new();
            a_bat
                .push(p_x)
                .push(p_xs)
                .push(p_w)
                .push(p_ws)
                .push(p_gsc)
                .push(p_oi8_b)
                .push(p_osc_b)
                .push(K_DIM as u32)
                .push(INTER as u32)
                .push(t as u32);
            let g_bat = [4u32, (t as u32).div_ceil(16), 1];

            let mut a_t64 = KernelArgs::new();
            a_t64
                .push(p_x)
                .push(p_xs)
                .push(p_w)
                .push(p_ws)
                .push(p_gsc)
                .push(p_oi8_t)
                .push(p_osc_t)
                .push(K_DIM as u32)
                .push(INTER as u32)
                .push(t as u32);
            let g_t64 = [4u32, (t as u32).div_ceil(64), 1];

            if let Err(e) = launch_kernel(f_bat, g_bat, blk, 0, stream.handle(), &mut a_bat)
                .and_then(|_| launch_kernel(f_t64, g_t64, blk, 0, stream.handle(), &mut a_t64))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("7D T={t} launch: {e}"));
                return;
            }

            let n_i8 = t * INTER;
            let n_sc = t * (INTER / 128);
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_b, n_i8) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7D T={t} dtoh bat i8: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_b, n_sc) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7D T={t} dtoh bat sc: {e}"));
                    return;
                }
            };
            let oi8_t = match dtoh_vec::<i8>(rt, stream, p_oi8_t, n_i8) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7D T={t} dtoh t64 i8: {e}"));
                    return;
                }
            };
            let osc_t = match dtoh_vec::<f32>(rt, stream, p_osc_t, n_sc) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("7D T={t} dtoh t64 sc: {e}"));
                    return;
                }
            };

            let mut max_i8_diff = 0i32;
            for (&a, &b) in oi8_b.iter().zip(oi8_t.iter()) {
                max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
            }
            let mut nf = 0usize;
            let mut max_sc_rel = 0.0f32;
            for (&sa, &sb) in osc_b.iter().zip(osc_t.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                }
            }

            let reps = 30usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tt = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rt64) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_bat, g_bat, blk, &mut a_bat, 5, reps);
                    let t6 = time_kernel_us(stream, f_t64, g_t64, blk, &mut a_t64, 5, reps);
                    (b, t6)
                } else {
                    let t6 = time_kernel_us(stream, f_t64, g_t64, blk, &mut a_t64, 5, reps);
                    let b = time_kernel_us(stream, f_bat, g_bat, blk, &mut a_bat, 5, reps);
                    (b, t6)
                };
                match (rb, rt64) {
                    (Ok(b), Ok(t6)) => {
                        tb[r] = b;
                        tt[r] = t6;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("7D T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let bat_us = median_f64(&mut tb);
            let t64_us = median_f64(&mut tt);
            let sp = bat_us / t64_us;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {:>8} | {:>10.3e}",
                t,
                bat_us,
                t64_us,
                bat_us * 40.0 / 1000.0,
                t64_us * 40.0 / 1000.0,
                sp,
                max_i8_diff,
                max_sc_rel
            );
            tally.check(
                &format!(
                    "7D shexp_i8_gate_up_silu_had_t64 T={t}: max_i8_diff={max_i8_diff}, max_sc_rel={max_sc_rel:.3e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_i8_diff <= 1 && max_sc_rel <= 1e-3,
            );
        }
    }
}

// ===========================================================================
// Suite 8: Wave 83 HC Wide T=64 + 1-CTA Slot Write + WMMA Router
// ===========================================================================

fn run_suite8_w83_hc_router(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 8: Wave 83 HC Wide T=64 + 1-CTA Slot Write + WMMA Router ==="
    );

    // ---- 8A & 8B: hc_down_inj_fp8_wmma_t64 & hc_up_mix_quant_i8_wmma_t64 ----
    {
        println!(
            "\n--- 8A/8B: w83_hc_down_inj_fp8_wmma_t64 vs lds & w83_hc_up_mix_quant_i8_wmma_t64 vs t32 ---"
        );
        let f_down_lds = match kernels.kernel("ferrite_w81_hc_down_inj_fp8_wmma_lds") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_down_inj_fp8_wmma_lds: {e}"));
                return;
            }
        };
        let f_down_t64 = match kernels.kernel("ferrite_w83_hc_down_inj_fp8_wmma_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_hc_down_inj_fp8_wmma_t64: {e}"));
                return;
            }
        };
        let f_up_t32 = match kernels.kernel("ferrite_w81_hc_up_mix_quant_i8_wmma_t32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_up_mix_quant_i8_wmma_t32: {e}"));
                return;
            }
        };
        let f_up_t64 = match kernels.kernel("ferrite_w83_hc_up_mix_quant_i8_wmma_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_hc_up_mix_quant_i8_wmma_t64: {e}"));
                return;
            }
        };

        const HN: usize = 8192;
        const N: usize = 2048;
        const LR: usize = 256;
        const HC: usize = 4;
        const INV_HC: f32 = 0.25;
        const DO_FWHT: i32 = 1;
        const T_MAX: usize = 1024;

        let cap = align_up(
            T_MAX * HN * 2
                + LR * HN
                + LR * (HN / 128) * 4
                + HC * HN * 2
                + 2 * (T_MAX * LR * 4)
                + 2 * (T_MAX * HC * 4)
                + HN * LR
                + HN * 4 * 4
                + 2 * (T_MAX * N * 2)
                + 2 * (T_MAX * N)
                + 2 * (T_MAX * (N / 128) * 4)
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 8A/8B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_norm = arena.take(T_MAX * HN * 2);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_z_lds = arena.take(T_MAX * LR * 4);
        let p_z_t64 = arena.take(T_MAX * LR * 4);
        let p_inj_lds = arena.take(T_MAX * HC * 4);
        let p_inj_t64 = arena.take(T_MAX * HC * 4);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_ox_32 = arena.take(T_MAX * N * 2);
        let p_ox_64 = arena.take(T_MAX * N * 2);
        let p_oi8_32 = arena.take(T_MAX * N);
        let p_oi8_64 = arena.take(T_MAX * N);
        let p_osc_32 = arena.take(T_MAX * (N / 128) * 4);
        let p_osc_64 = arena.take(T_MAX * (N / 128) * 4);

        let norm_host = synth_bf16(T_MAX * HN, 0x8A01, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x8A02);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x8A03, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x8A04, 0.25);
        let w_up_host = synth_e4m3(HN * LR, 0x8A05);
        let ws_up_host = synth_f32(HN * 4, 0x8A06, 0.005, 0.02);

        if let Err(e) = htod_slice(rt, stream, p_norm, &norm_host)
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 8A/8B upload: {e}"));
            return;
        }

        println!(
            "  {:>7} | {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>24}",
            "kernel", "T", "base (us)", "w83 (us)", "base x80", "w83 x80", "speedup", "parity"
        );
        for &t in &[256usize, 1024usize] {
            // 8A: hc_down_inj_fp8_wmma_t64 vs lds
            let make_down_args = |p_z: u64, p_inj: u64| -> KernelArgs {
                let mut a = KernelArgs::new();
                a.push(p_norm)
                    .push(p_w_down)
                    .push(p_ws_down)
                    .push(p_w_inj)
                    .push(p_z)
                    .push(p_inj)
                    .push(INV_HC)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(HC as u32)
                    .push(t as u32);
                a
            };
            let mut a_dlds = make_down_args(p_z_lds, p_inj_lds);
            let g_dlds = [5u32, (t as u32).div_ceil(16), 1];
            let blk_lds = [128u32, 1, 1];
            let mut a_dt64 = make_down_args(p_z_t64, p_inj_t64);
            let g_dt64 = [5u32, (t as u32).div_ceil(64), 1];
            let blk_256 = [256u32, 1, 1];

            if let Err(e) = launch_kernel(f_down_lds, g_dlds, blk_lds, 0, stream.handle(), &mut a_dlds)
                .and_then(|_| launch_kernel(f_down_t64, g_dt64, blk_256, 0, stream.handle(), &mut a_dt64))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("8A T={t} launch: {e}"));
                return;
            }

            let z_a = match dtoh_vec::<f32>(rt, stream, p_z_lds, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8A T={t} dtoh z_lds: {e}"));
                    return;
                }
            };
            let z_b = match dtoh_vec::<f32>(rt, stream, p_z_t64, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8A T={t} dtoh z_t64: {e}"));
                    return;
                }
            };
            let i_a = match dtoh_vec::<f32>(rt, stream, p_inj_lds, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8A T={t} dtoh inj_lds: {e}"));
                    return;
                }
            };
            let i_b = match dtoh_vec::<f32>(rt, stream, p_inj_t64, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8A T={t} dtoh inj_t64: {e}"));
                    return;
                }
            };

            let mut max_abs_z = 0.0f32;
            let mut max_abs_i = 0.0f32;
            let mut nf_d = 0usize;
            for (&a, &b) in z_a.iter().zip(z_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_d += 1;
                } else {
                    max_abs_z = max_abs_z.max((a - b).abs());
                }
            }
            for (&a, &b) in i_a.iter().zip(i_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_d += 1;
                } else {
                    max_abs_i = max_abs_i.max((a - b).abs());
                }
            }

            let reps = 30usize;
            let mut td_a = [0.0f64; ROUNDS];
            let mut td_b = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_down_lds, g_dlds, blk_lds, &mut a_dlds, 4, reps);
                    let b = time_kernel_us(stream, f_down_t64, g_dt64, blk_256, &mut a_dt64, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_down_t64, g_dt64, blk_256, &mut a_dt64, 4, reps);
                    let a = time_kernel_us(stream, f_down_lds, g_dlds, blk_lds, &mut a_dlds, 4, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        td_a[r] = a;
                        td_b[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("8A T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let lds_us = median_f64(&mut td_a);
            let t64_us = median_f64(&mut td_b);
            let sp_d = lds_us / t64_us;
            println!(
                "  {:>7} | {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | z={max_abs_z:.2e},inj={max_abs_i:.2e}",
                "hc_down",
                t,
                lds_us,
                t64_us,
                lds_us * 80.0 / 1000.0,
                t64_us * 80.0 / 1000.0,
                sp_d
            );
            tally.check(
                &format!(
                    "8A hc_down_inj_fp8_wmma_t64 T={t}: max_z={max_abs_z:.3e}, max_inj={max_abs_i:.3e}, nf={nf_d}, {sp_d:.2}x"
                ),
                nf_d == 0 && max_abs_z <= 1e-3 && max_abs_i <= 1e-3,
            );

            // 8B: hc_up_mix_quant_i8_wmma_t64 vs t32 (reads p_z_lds produced above)
            let make_up_args = |p_ox: u64, p_oi8: u64, p_osc: u64| -> KernelArgs {
                let mut a = KernelArgs::new();
                a.push(p_norm)
                    .push(p_z_lds)
                    .push(p_w_up)
                    .push(p_ws_up)
                    .push(p_ox)
                    .push(p_oi8)
                    .push(p_osc)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(t as u32);
                a
            };
            let mut a_u32 = make_up_args(p_ox_32, p_oi8_32, p_osc_32);
            let g_u32 = [16u32, (t as u32).div_ceil(32), 1];
            let mut a_u64 = make_up_args(p_ox_64, p_oi8_64, p_osc_64);
            let g_u64 = [16u32, (t as u32).div_ceil(64), 1];

            if let Err(e) = launch_kernel(f_up_t32, g_u32, blk_256, 0, stream.handle(), &mut a_u32)
                .and_then(|_| launch_kernel(f_up_t64, g_u64, blk_256, 0, stream.handle(), &mut a_u64))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("8B T={t} launch: {e}"));
                return;
            }

            let ox_a = match dtoh_vec::<u16>(rt, stream, p_ox_32, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh ox32: {e}"));
                    return;
                }
            };
            let ox_b = match dtoh_vec::<u16>(rt, stream, p_ox_64, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh ox64: {e}"));
                    return;
                }
            };
            let oi8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_32, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh oi8_32: {e}"));
                    return;
                }
            };
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_64, t * N) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh oi8_64: {e}"));
                    return;
                }
            };
            let osc_a = match dtoh_vec::<f32>(rt, stream, p_osc_32, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh osc32: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_64, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8B T={t} dtoh osc64: {e}"));
                    return;
                }
            };

            let mut max_ulp_x = 0i32;
            let mut max_abs_x = 0.0f32;
            let mut max_ref_x = 0.0f32;
            let mut nf_u = 0usize;
            for (&a, &b) in ox_a.iter().zip(ox_b.iter()) {
                let fa = bf16_to_f32(a);
                let fb = bf16_to_f32(b);
                if !fa.is_finite() || !fb.is_finite() {
                    nf_u += 1;
                } else {
                    max_ulp_x = max_ulp_x.max(bf16_ulp_diff(a, b));
                    max_abs_x = max_abs_x.max((fa - fb).abs());
                    max_ref_x = max_ref_x.max(fa.abs());
                }
            }
            let x_rel = max_abs_x / max_ref_x.max(1e-12);
            let mut max_i8_d = 0i32;
            for (&a, &b) in oi8_a.iter().zip(oi8_b.iter()) {
                max_i8_d = max_i8_d.max((a as i32 - b as i32).abs());
            }
            let mut max_sc_rel = 0.0f32;
            for (&a, &b) in osc_a.iter().zip(osc_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf_u += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((a - b).abs() / a.abs().max(1e-12));
                }
            }

            let mut tu_a = [0.0f64; ROUNDS];
            let mut tu_b = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_up_t32, g_u32, blk_256, &mut a_u32, 4, reps);
                    let b = time_kernel_us(stream, f_up_t64, g_u64, blk_256, &mut a_u64, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_up_t64, g_u64, blk_256, &mut a_u64, 4, reps);
                    let a = time_kernel_us(stream, f_up_t32, g_u32, blk_256, &mut a_u32, 4, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        tu_a[r] = a;
                        tu_b[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("8B T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let t32_us = median_f64(&mut tu_a);
            let t64_us = median_f64(&mut tu_b);
            let sp_u = t32_us / t64_us;
            println!(
                "  {:>7} | {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | x_ulp={max_ulp_x},i8={max_i8_d},sc={max_sc_rel:.1e}",
                "hc_up",
                t,
                t32_us,
                t64_us,
                t32_us * 80.0 / 1000.0,
                t64_us * 80.0 / 1000.0,
                sp_u
            );
            tally.check(
                &format!(
                    "8B hc_up_mix_quant_i8_wmma_t64 T={t}: x_ulp={max_ulp_x} (rel={x_rel:.2e}), max_i8={max_i8_d}, sc_rel={max_sc_rel:.2e}, nf={nf_u}, {sp_u:.2}x"
                ),
                nf_u == 0 && (max_ulp_x <= 1 || x_rel <= 1e-3) && max_i8_d <= 1 && max_sc_rel <= 1e-3,
            );
        }
    }

    // ---- 8C: ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta vs 4-CTA (0 B BIT-EXACT) ----
    {
        println!(
            "\n--- 8C: w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta vs 4-CTA (0 B BIT-EXACT) ---"
        );
        let f_4cta = match kernels.kernel("ferrite_hc_write_f32_and_grouped_rmsnorm_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_hc_write_f32_and_grouped_rmsnorm_slots: {e}"
                ));
                return;
            }
        };
        let f_1cta = match kernels.kernel("ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta: {e}"
                ));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const TOP_K: usize = 8;
        const T_MAX: usize = 1024;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * TOP_K * N * 4 // moe_slot_f32
                + T_MAX * N * 4 // y_b_f32
                + T_MAX * 4 * 4 // inj_f32
                + HN * 2 // norm_w
                + 2 * (T_MAX * HN * 2) // out_norm x 2
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 8C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_a = arena.take(T_MAX * HN * 2);
        let p_res_b = arena.take(T_MAX * HN * 2);
        let p_moe = arena.take(T_MAX * TOP_K * N * 4);
        let p_yb = arena.take(T_MAX * N * 4);
        let p_inj = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_out_a = arena.take(T_MAX * HN * 2);
        let p_out_b = arena.take(T_MAX * HN * 2);

        let res_init = synth_bf16(T_MAX * HN, 0x8C01, 1.0);
        let moe_host = synth_f32(T_MAX * TOP_K * N, 0x8C02, -0.02, 0.02);
        let yb_host = synth_f32(T_MAX * N, 0x8C03, -0.02, 0.02);
        let inj_host = synth_f32(T_MAX * 4, 0x8C04, 0.5, 1.5);
        let nw_host = synth_bf16(HN, 0x8C05, 0.5);

        if let Err(e) = htod_slice(rt, stream, p_moe, &moe_host)
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb_host))
            .and_then(|_| htod_slice(rt, stream, p_inj, &inj_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 8C upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>20}",
            "T", "4cta (us)", "1cta (us)", "4cta x38", "1cta x38", "speedup", "bit_diff(res/norm)"
        );
        let blk = [256u32, 1, 1];
        for &t in &[256usize, 1024usize] {
            let mut a_4 = KernelArgs::new();
            a_4.push(p_res_a)
                .push(p_moe)
                .push(p_yb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_a)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);
            let g_4 = [4u32, t as u32, 1];

            let mut a_1 = KernelArgs::new();
            a_1.push(p_res_b)
                .push(p_moe)
                .push(p_yb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_b)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);
            let g_1 = [t as u32, 1, 1];

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_4cta, g_4, blk, 0, stream.handle(), &mut a_4))
                .and_then(|_| launch_kernel(f_1cta, g_1, blk, 0, stream.handle(), &mut a_1))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("8C T={t} launch: {e}"));
                return;
            }

            let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8C T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8C T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let out_a = match dtoh_vec::<u16>(rt, stream, p_out_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8C T={t} dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8C T={t} dtoh out_b: {e}"));
                    return;
                }
            };

            let d_res = diff_bytes_u16(&res_a, &res_b);
            let d_out = diff_bytes_u16(&out_a, &out_b);

            let reps = 25usize;
            let mut t4 = [0.0f64; ROUNDS];
            let mut t1 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r4, r1) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_4cta, g_4, blk, &mut a_4, 4, reps);
                    let b = time_kernel_us(stream, f_1cta, g_1, blk, &mut a_1, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_1cta, g_1, blk, &mut a_1, 4, reps);
                    let a = time_kernel_us(stream, f_4cta, g_4, blk, &mut a_4, 4, reps);
                    (a, b)
                };
                match (r4, r1) {
                    (Ok(a), Ok(b)) => {
                        t4[r] = a;
                        t1[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("8C T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us4 = median_f64(&mut t4);
            let us1 = median_f64(&mut t1);
            let sp = us4 / us1;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {d_res} B / {d_out} B",
                t,
                us4,
                us1,
                us4 * 38.0 / 1000.0,
                us1 * 38.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "8C hc_write_f32_and_grouped_rmsnorm_slots_1cta T={t} BIT-EXACT: res={d_res}B, norm={d_out}B, {sp:.2}x"
                ),
                d_res == 0 && d_out == 0,
            );
        }
    }

    // ---- 8D: ferrite_w83_router_topk8_wmma_t16 vs ferrite_router_topk8_fused ----
    {
        println!(
            "\n--- 8D: w83_router_topk8_wmma_t16 vs ferrite_router_topk8_fused (hidden=2048, n_exp=256) ---"
        );
        let f_base = match kernels.kernel("ferrite_router_topk8_fused") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_router_topk8_fused: {e}"));
                return;
            }
        };
        let f_wmma = match kernels.kernel("ferrite_w83_router_topk8_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_router_topk8_wmma_t16: {e}"));
                return;
            }
        };

        const HIDDEN: usize = 2048;
        const N_EXP: usize = 256;
        const TOP_K: usize = 8;
        const T_MAX: usize = 1024;

        let cap = align_up(
            T_MAX * HIDDEN * 2
                + N_EXP * HIDDEN * 2
                + 2 * (T_MAX * TOP_K * 4)
                + 2 * (T_MAX * TOP_K * 4)
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 8D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * HIDDEN * 2);
        let p_w = arena.take(N_EXP * HIDDEN * 2);
        let p_ids_b = arena.take(T_MAX * TOP_K * 4);
        let p_ids_w = arena.take(T_MAX * TOP_K * 4);
        let p_wt_b = arena.take(T_MAX * TOP_K * 4);
        let p_wt_w = arena.take(T_MAX * TOP_K * 4);

        // Well-separated deterministic fixture: small dense random background plus
        // distinct positive margin on 8 rotating experts per token so top-8 IDs are
        // unambiguously separated across f32 vs BF16-WMMA summation order.
        let mut x_host = synth_bf16(T_MAX * HIDDEN, 0x8D01, 0.05);
        let mut w_host = synth_bf16(N_EXP * HIDDEN, 0x8D02, 0.05);
        for e in 0..N_EXP {
            let base = e * HIDDEN + e * 8;
            for k in 0..8 {
                w_host[base + k] = f32_to_bf16(1.0);
            }
        }
        for tok in 0..T_MAX {
            for r in 0..TOP_K {
                let e = (tok * 7 + r * 31) % N_EXP;
                let margin = 1.5f32 - (r as f32) * 0.12;
                let base = tok * HIDDEN + e * 8;
                for k in 0..8 {
                    x_host[base + k] = f32_to_bf16(margin);
                }
            }
        }

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 8D upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>8} | {:>10}",
            "T", "base (us)", "wmma (us)", "base x40", "wmma x40", "speedup", "id_diffs", "max_wt_abs"
        );
        for &t in &[256usize, 1024usize] {
            let mut a_b = KernelArgs::new();
            a_b.push(p_x)
                .push(p_w)
                .push(p_ids_b)
                .push(p_wt_b)
                .push(HIDDEN as u32);
            let g_b = [t as u32, 1, 1];
            let blk_b = [1024u32, 1, 1];

            let mut a_w = KernelArgs::new();
            a_w.push(p_x)
                .push(p_w)
                .push(p_ids_w)
                .push(p_wt_w)
                .push(HIDDEN as u32)
                .push(t as u32);
            let g_w = [(t as u32).div_ceil(16), 1, 1];
            let blk_w = [256u32, 1, 1];

            if let Err(e) = launch_kernel(f_base, g_b, blk_b, 0, stream.handle(), &mut a_b)
                .and_then(|_| launch_kernel(f_wmma, g_w, blk_w, 0, stream.handle(), &mut a_w))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("8D T={t} launch: {e}"));
                return;
            }

            let n_el = t * TOP_K;
            let ids_b = match dtoh_vec::<i32>(rt, stream, p_ids_b, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8D T={t} dtoh ids_b: {e}"));
                    return;
                }
            };
            let ids_w = match dtoh_vec::<i32>(rt, stream, p_ids_w, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8D T={t} dtoh ids_w: {e}"));
                    return;
                }
            };
            let wt_b = match dtoh_vec::<f32>(rt, stream, p_wt_b, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8D T={t} dtoh wt_b: {e}"));
                    return;
                }
            };
            let wt_w = match dtoh_vec::<f32>(rt, stream, p_wt_w, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("8D T={t} dtoh wt_w: {e}"));
                    return;
                }
            };

            let id_diffs = ids_b
                .iter()
                .zip(ids_w.iter())
                .filter(|(a, b)| a != b)
                .count();
            let mut max_wt_abs = 0.0f32;
            let mut nf = 0usize;
            for (&a, &b) in wt_b.iter().zip(wt_w.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_wt_abs = max_wt_abs.max((a - b).abs());
                }
            }

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_base, g_b, blk_b, &mut a_b, 5, reps);
                    let w = time_kernel_us(stream, f_wmma, g_w, blk_w, &mut a_w, 5, reps);
                    (b, w)
                } else {
                    let w = time_kernel_us(stream, f_wmma, g_w, blk_w, &mut a_w, 5, reps);
                    let b = time_kernel_us(stream, f_base, g_b, blk_b, &mut a_b, 5, reps);
                    (b, w)
                };
                match (rb, rw) {
                    (Ok(b), Ok(w)) => {
                        tb[r] = b;
                        tw[r] = w;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("8D T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let wmma_us = median_f64(&mut tw);
            let sp = base_us / wmma_us;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {:>8} | {:>10.3e}",
                t,
                base_us,
                wmma_us,
                base_us * 40.0 / 1000.0,
                wmma_us * 40.0 / 1000.0,
                sp,
                id_diffs,
                max_wt_abs
            );
            tally.check(
                &format!(
                    "8D router_topk8_wmma_t16 T={t}: id_diffs={id_diffs}, max_wt_abs={max_wt_abs:.3e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && id_diffs == 0 && max_wt_abs <= 1e-3,
            );
        }
    }
}

// ===========================================================================
// Suite 9: Wave 83 QSA Indexer + pair_splitkv_i8
// ===========================================================================

fn verify_strictly_ascending(sel: &[i32], num_sel: u32) -> Result<(), String> {
    let n = num_sel as usize;
    for i in 1..n {
        if sel[i - 1] >= sel[i] {
            return Err(format!(
                "not strictly ascending at [{i}]: {} >= {}",
                sel[i - 1],
                sel[i]
            ));
        }
    }
    Ok(())
}

fn run_suite9_w83_qsa_idx_attn(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 9: Wave 83 QSA Indexer (Sorted + Split-Block select_top512, qk_proj_t64) + pair_splitkv_i8 ==="
    );

    // ---- 9A & 9B: Sorted ferrite_qsa_select_top512 + split-block local/merge ----
    {
        println!(
            "\n--- 9A/9B: qsa_select_top512 sorted ascending (pos=30000) & split-block local+merge (n_chunks=8, pos=52000) ---"
        );
        let f_sel = match kernels.kernel("ferrite_qsa_select_top512") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_qsa_select_top512: {e}"));
                return;
            }
        };
        let f_local = match kernels.kernel("ferrite_w83_qsa_select_top512_local") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_qsa_select_top512_local: {e}"));
                return;
            }
        };
        let f_merge = match kernels.kernel("ferrite_w83_qsa_select_top512_merge") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_qsa_select_top512_merge: {e}"));
                return;
            }
        };

        const BUDGET: usize = 512;
        const T_MAX: usize = 256;
        const MAX_STRIDE: usize = 16_384;
        const N_CHUNKS: usize = 8;

        let cap = align_up(
            T_MAX * MAX_STRIDE * 4
                + T_MAX * 4
                + 2 * (T_MAX * BUDGET * 4)
                + 2 * (T_MAX * 4)
                + 16 * N_CHUNKS * BUDGET * 4
                + 16 * N_CHUNKS * BUDGET * 4
                + 16 * N_CHUNKS * 4
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 9A/9B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_scores = arena.take(T_MAX * MAX_STRIDE * 4);
        let p_pos = arena.take(T_MAX * 4);
        let p_sel_base = arena.take(T_MAX * BUDGET * 4);
        let p_sel_split = arena.take(T_MAX * BUDGET * 4);
        let p_nsel_base = arena.take(T_MAX * 4);
        let p_nsel_split = arena.take(T_MAX * 4);
        let p_chunk_ids = arena.take(16 * N_CHUNKS * BUDGET * 4);
        let p_chunk_sc = arena.take(16 * N_CHUNKS * BUDGET * 4);
        let p_chunk_cnt = arena.take(16 * N_CHUNKS * 4);

        let sentinel_sel = vec![-999i32; T_MAX * BUDGET];
        let sentinel_nsel = vec![0xDEAD_BEEFu32; T_MAX];
        let blk = [256u32, 1, 1];

        // 9A: ferrite_qsa_select_top512 sorted ascending at pos=30000 (T=8, 256)
        const POS_30K: u32 = 30_000;
        const STRIDE_30K: usize = 8192;
        for &t in &[8usize, 256usize] {
            let pos_host: Vec<u32> = (0..t).map(|i| POS_30K + i as u32).collect();
            let scores_host = fill_top512_scores(0, t, STRIDE_30K, &pos_host);
            let mut a_sel = KernelArgs::new();
            a_sel
                .push(p_scores)
                .push(p_pos)
                .push(p_sel_base)
                .push(p_nsel_base)
                .push(STRIDE_30K as u32);

            if let Err(e) = htod_slice(rt, stream, p_scores, &scores_host)
                .and_then(|_| htod_slice(rt, stream, p_pos, &pos_host))
                .and_then(|_| htod_slice(rt, stream, p_sel_base, &sentinel_sel[..t * BUDGET]))
                .and_then(|_| htod_slice(rt, stream, p_nsel_base, &sentinel_nsel[..t]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| {
                    launch_kernel(f_sel, [t as u32, 1, 1], blk, 0, stream.handle(), &mut a_sel)
                })
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9A T={t} launch: {e}"));
                return;
            }

            let gpu_sel = match dtoh_vec::<i32>(rt, stream, p_sel_base, t * BUDGET) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9A T={t} dtoh sel: {e}"));
                    return;
                }
            };
            let gpu_nsel = match dtoh_vec::<u32>(rt, stream, p_nsel_base, t) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9A T={t} dtoh nsel: {e}"));
                    return;
                }
            };

            let mut err_msg: Option<String> = None;
            for tok in 0..t {
                let row = &scores_host[tok * STRIDE_30K..(tok + 1) * STRIDE_30K];
                let sel_row = &gpu_sel[tok * BUDGET..(tok + 1) * BUDGET];
                if let Err(m) = verify_top512_cpu(row, pos_host[tok], sel_row, gpu_nsel[tok]) {
                    err_msg = Some(format!("tok={tok}: {m}"));
                    break;
                }
                if let Err(m) = verify_strictly_ascending(sel_row, gpu_nsel[tok]) {
                    err_msg = Some(format!("tok={tok}: {m}"));
                    break;
                }
            }
            tally.check(
                &format!(
                    "9A qsa_select_top512 T={t} pos={POS_30K} strictly ascending + CPU exact{}",
                    err_msg
                        .as_deref()
                        .map(|s| format!(" ({s})"))
                        .unwrap_or_default()
                ),
                err_msg.is_none(),
            );
        }

        // 9B: w83_qsa_select_top512_local + merge (n_chunks=8, T=8, pos=52000, n_pages=13000) vs ferrite_qsa_select_top512
        {
            const T: usize = 8;
            const POS_52K: u32 = 52_000;
            const N_PAGES_52K: usize = 13_000;
            // Ensure pos=52000..52007 fits inside N_PAGES_52K complete pages -> use POS_52K - 4..POS_52K + 3
            // or N_PAGES_52K = 13002; wait: pos=52000 has n_complete=13000, pos=52003 has n_complete=13001,
            // so pass pos = [51996..52003] or N_PAGES_52K = 13000 with pos = 52000 for all or 51996..52003.
            // Using pos = [52000, 52000, ...] tests exact pos=52000 & n_pages=13000; let's vary across 51996..52000!
            let pos_host: Vec<u32> = (0..T)
                .map(|i| match i % 4 {
                    0 => POS_52K,     // 52000 -> n_complete=13000, tail=13000
                    1 => POS_52K - 1, // 51999 -> n_complete=13000, no tail
                    2 => POS_52K - 4, // 51996 -> n_complete=12999, tail=12999
                    _ => POS_52K - 5, // 51995 -> n_complete=12999, no tail
                })
                .collect();

            println!(
                "  {:>4} | {:<24} | {:>9} | {:>9} | {:>9} | {:>8} | {:>14}",
                "T", "dist", "base (us)", "w83 (us)", "w83 x10", "speedup", "diff (sel/n)"
            );
            for &(dist_idx, dist_name) in &[
                (0usize, "a_rand_pos"),
                (1usize, "b_sparse90_zeros"),
                (2usize, "c_all_zeros"),
                (3usize, "d_clustered_msb"),
            ] {
                let scores_host = fill_top512_scores(dist_idx, T, N_PAGES_52K, &pos_host);
                let mut a_base = KernelArgs::new();
                a_base
                    .push(p_scores)
                    .push(p_pos)
                    .push(p_sel_base)
                    .push(p_nsel_base)
                    .push(N_PAGES_52K as u32);
                let g_base = [T as u32, 1, 1];

                let mut a_loc = KernelArgs::new();
                a_loc
                    .push(p_scores)
                    .push(p_pos)
                    .push(p_chunk_ids)
                    .push(p_chunk_sc)
                    .push(p_chunk_cnt)
                    .push(N_PAGES_52K as u32)
                    .push(N_CHUNKS as u32);
                let g_loc = [N_CHUNKS as u32, T as u32, 1];

                let mut a_mrg = KernelArgs::new();
                a_mrg
                    .push(p_chunk_ids)
                    .push(p_chunk_sc)
                    .push(p_chunk_cnt)
                    .push(p_pos)
                    .push(p_sel_split)
                    .push(p_nsel_split)
                    .push(N_CHUNKS as u32);
                let g_mrg = [T as u32, 1, 1];

                let run_res = htod_slice(rt, stream, p_scores, &scores_host)
                    .and_then(|_| htod_slice(rt, stream, p_pos, &pos_host))
                    .and_then(|_| htod_slice(rt, stream, p_sel_base, &sentinel_sel[..T * BUDGET]))
                    .and_then(|_| htod_slice(rt, stream, p_sel_split, &sentinel_sel[..T * BUDGET]))
                    .and_then(|_| htod_slice(rt, stream, p_nsel_base, &sentinel_nsel[..T]))
                    .and_then(|_| htod_slice(rt, stream, p_nsel_split, &sentinel_nsel[..T]))
                    .and_then(|_| stream.synchronize())
                    .and_then(|_| {
                        launch_kernel(f_sel, g_base, blk, 0, stream.handle(), &mut a_base)
                    })
                    .and_then(|_| {
                        launch_kernel(f_local, g_loc, blk, 0, stream.handle(), &mut a_loc)
                    })
                    .and_then(|_| {
                        launch_kernel(f_merge, g_mrg, blk, 0, stream.handle(), &mut a_mrg)
                    })
                    .and_then(|_| stream.synchronize());
                if let Err(e) = run_res {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9B {dist_name} launch: {e}"));
                    return;
                }

                let sel_a = match dtoh_vec::<i32>(rt, stream, p_sel_base, T * BUDGET) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("9B {dist_name} dtoh sel_a: {e}"));
                        return;
                    }
                };
                let sel_b = match dtoh_vec::<i32>(rt, stream, p_sel_split, T * BUDGET) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("9B {dist_name} dtoh sel_b: {e}"));
                        return;
                    }
                };
                let nsel_a = match dtoh_vec::<u32>(rt, stream, p_nsel_base, T) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("9B {dist_name} dtoh nsel_a: {e}"));
                        return;
                    }
                };
                let nsel_b = match dtoh_vec::<u32>(rt, stream, p_nsel_split, T) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("9B {dist_name} dtoh nsel_b: {e}"));
                        return;
                    }
                };

                let sel_diffs = sel_a.iter().zip(sel_b.iter()).filter(|(a, b)| a != b).count();
                let nsel_diffs = nsel_a
                    .iter()
                    .zip(nsel_b.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                let mut asc_ok = true;
                for tok in 0..T {
                    if verify_strictly_ascending(
                        &sel_b[tok * BUDGET..(tok + 1) * BUDGET],
                        nsel_b[tok],
                    )
                    .is_err()
                    {
                        asc_ok = false;
                        break;
                    }
                }

                let reps = 50usize;
                let mut tb = [0.0f64; ROUNDS];
                let mut tw = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (rb, rw) = if r % 2 == 0 {
                        let b = time_kernel_us(stream, f_sel, g_base, blk, &mut a_base, 5, reps);
                        let w = time_closure_us(stream, 5, reps, || {
                            launch_kernel(f_local, g_loc, blk, 0, stream.handle(), &mut a_loc)?;
                            launch_kernel(f_merge, g_mrg, blk, 0, stream.handle(), &mut a_mrg)
                        });
                        (b, w)
                    } else {
                        let w = time_closure_us(stream, 5, reps, || {
                            launch_kernel(f_local, g_loc, blk, 0, stream.handle(), &mut a_loc)?;
                            launch_kernel(f_merge, g_mrg, blk, 0, stream.handle(), &mut a_mrg)
                        });
                        let b = time_kernel_us(stream, f_sel, g_base, blk, &mut a_base, 5, reps);
                        (b, w)
                    };
                    match (rb, rw) {
                        (Ok(b), Ok(w)) => {
                            tb[r] = b;
                            tw[r] = w;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("9B {dist_name} timing: {e}"));
                            return;
                        }
                    }
                }
                let base_us = median_f64(&mut tb);
                let w83_us = median_f64(&mut tw);
                let sp = base_us / w83_us;
                println!(
                    "  {:>4} | {:<24} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>7.2}x | {sel_diffs} / {nsel_diffs}",
                    T,
                    dist_name,
                    base_us,
                    w83_us,
                    w83_us * 10.0 / 1000.0,
                    sp
                );
                tally.check(
                    &format!(
                        "9B w83_qsa_select_top512_{{local,merge}} T={T} {dist_name} BIT-EXACT: sel_diffs={sel_diffs}, nsel_diffs={nsel_diffs}, asc={asc_ok}, {sp:.2}x"
                    ),
                    sel_diffs == 0 && nsel_diffs == 0 && asc_ok,
                );
            }
        }
    }

    // ---- 9C: ferrite_w83_qsa_qk_proj_bf16_wmma_t64 vs ferrite_qsa_qk_proj_bf16_wmma ----
    {
        println!(
            "\n--- 9C: w83_qsa_qk_proj_bf16_wmma_t64 vs ferrite_qsa_qk_proj_bf16_wmma (in=2048, out=640) ---"
        );
        let f_t16 = match kernels.kernel("ferrite_qsa_qk_proj_bf16_wmma") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_qsa_qk_proj_bf16_wmma: {e}"));
                return;
            }
        };
        let f_t64 = match kernels.kernel("ferrite_w83_qsa_qk_proj_bf16_wmma_t64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_qsa_qk_proj_bf16_wmma_t64: {e}"));
                return;
            }
        };

        const IN_DIM: usize = 2048;
        const OUT_DIM: usize = 640;
        const T_MAX: usize = 2048;
        let cap = align_up(
            T_MAX * IN_DIM * 2 + OUT_DIM * IN_DIM * 2 + 2 * (T_MAX * OUT_DIM * 2) + 8192,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 9C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * IN_DIM * 2);
        let p_w = arena.take(OUT_DIM * IN_DIM * 2);
        let p_out_16 = arena.take(T_MAX * OUT_DIM * 2);
        let p_out_64 = arena.take(T_MAX * OUT_DIM * 2);

        let x_host = synth_bf16(T_MAX * IN_DIM, 0x9C01, 0.125);
        let w_host = synth_bf16(OUT_DIM * IN_DIM, 0x9C02, 0.125);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 9C upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8} | {:>10}",
            "T", "t16 (us)", "t64 (us)", "t16 x10", "t64 x10", "speedup", "max_abs"
        );
        let blk = [128u32, 1, 1];
        for &t in &[256usize, 1024usize, 2048usize] {
            let mut a_16 = KernelArgs::new();
            a_16.push(p_x)
                .push(p_w)
                .push(p_out_16)
                .push(IN_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_16 = [(OUT_DIM as u32).div_ceil(16), (t as u32).div_ceil(16), 1];

            let mut a_64 = KernelArgs::new();
            a_64.push(p_x)
                .push(p_w)
                .push(p_out_64)
                .push(IN_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);
            let g_64 = [(OUT_DIM as u32).div_ceil(32), (t as u32).div_ceil(64), 1];

            if let Err(e) = launch_kernel(f_t16, g_16, blk, 0, stream.handle(), &mut a_16)
                .and_then(|_| launch_kernel(f_t64, g_64, blk, 0, stream.handle(), &mut a_64))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9C T={t} launch: {e}"));
                return;
            }

            let n_el = t * OUT_DIM;
            let o16 = match dtoh_vec::<u16>(rt, stream, p_out_16, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9C T={t} dtoh o16: {e}"));
                    return;
                }
            };
            let o64 = match dtoh_vec::<u16>(rt, stream, p_out_64, n_el) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9C T={t} dtoh o64: {e}"));
                    return;
                }
            };
            let mut max_abs = 0.0f32;
            let mut nf = 0usize;
            for (&ra, &rb) in o16.iter().zip(o64.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs = max_abs.max((fa - fb).abs());
                }
            }

            let reps = 40usize;
            let mut t16 = [0.0f64; ROUNDS];
            let mut t64 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_t16, g_16, blk, &mut a_16, 5, reps);
                    let b = time_kernel_us(stream, f_t64, g_64, blk, &mut a_64, 5, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_t64, g_64, blk, &mut a_64, 5, reps);
                    let a = time_kernel_us(stream, f_t16, g_16, blk, &mut a_16, 5, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t16[r] = a;
                        t64[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("9C T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us16 = median_f64(&mut t16);
            let us64 = median_f64(&mut t64);
            let sp = us16 / us64;
            println!(
                "  {:>4} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {:>10.3e}",
                t,
                us16,
                us64,
                us16 * 10.0 / 1000.0,
                us64 * 10.0 / 1000.0,
                sp,
                max_abs
            );
            tally.check(
                &format!(
                    "9C qsa_qk_proj_bf16_wmma_t64 T={t}: max_abs={max_abs:.3e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_abs <= 1e-2,
            );
        }
    }

    // ---- 9D: ferrite_w83_attn_qsa_pair_splitkv_i8 + combine vs splitkv4 (T=8, pos=52000, n_splits=8) ----
    {
        println!(
            "\n--- 9D: w83_attn_qsa_pair_splitkv_{{i8,combine}} (n_splits=8, T=8, pos=52000) vs splitkv4 ---"
        );
        let f_split4 = match kernels.kernel("ferrite_w79c_attn_qsa_exact_i8_splitkv4") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w79c_attn_qsa_exact_i8_splitkv4: {e}"));
                return;
            }
        };
        let f_pair_skv = match kernels.kernel("ferrite_w83_attn_qsa_pair_splitkv_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_attn_qsa_pair_splitkv_i8: {e}"));
                return;
            }
        };
        let f_pair_cmb = match kernels.kernel("ferrite_w83_attn_qsa_pair_splitkv_combine") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_attn_qsa_pair_splitkv_combine: {e}"));
                return;
            }
        };

        const T: usize = 8;
        const N_SPLITS: usize = 8;
        const POS_BASE: usize = 52_000;
        const N_TOTAL_PAGES: usize = 13_008;
        const N_SEL: usize = 512;
        const N_Q_HEADS: usize = 16;
        const N_KV_HEADS: usize = 2;
        const PAGE_SLOTS: usize = 4;
        const HEAD_DIM: usize = 256;
        const QG_WIDTH: usize = 512;
        const ATTN_SCALE: f32 = 0.0625;

        let kv_bytes = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS * HEAD_DIM;
        let kv_sc_el = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS;
        let q_el = T * N_Q_HEADS * HEAD_DIM;
        let qg_el = T * N_Q_HEADS * QG_WIDTH;
        let sel_el = T * N_SEL;
        let oi8_el = T * N_Q_HEADS * HEAD_DIM;
        let osc_el = T * N_Q_HEADS * 2;
        let o_part_el = T * N_Q_HEADS * N_SPLITS * HEAD_DIM;
        let ml_part_el = T * N_Q_HEADS * N_SPLITS;

        let cap = align_up(
            2 * kv_bytes
                + 2 * kv_sc_el * 4
                + q_el * 2
                + qg_el * 2
                + sel_el * 4
                + T * 4
                + T * 4
                + o_part_el * 4
                + 2 * ml_part_el * 4
                + 2 * oi8_el
                + 2 * osc_el * 4
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 9D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(q_el * 2);
        let p_qg = arena.take(qg_el * 2);
        let p_k_pages = arena.take(kv_bytes);
        let p_k_scales = arena.take(kv_sc_el * 4);
        let p_v_pages = arena.take(kv_bytes);
        let p_v_scales = arena.take(kv_sc_el * 4);
        let p_sel_pages = arena.take(sel_el * 4);
        let p_num_sel = arena.take(T * 4);
        let p_pos = arena.take(T * 4);
        let p_o_part = arena.take(o_part_el * 4);
        let p_m_part = arena.take(ml_part_el * 4);
        let p_l_part = arena.take(ml_part_el * 4);
        let p_oi8_skv4 = arena.take(oi8_el);
        let p_osc_skv4 = arena.take(osc_el * 4);
        let p_oi8_pair = arena.take(oi8_el);
        let p_osc_pair = arena.take(osc_el * 4);

        let q_host = synth_bf16(q_el, 0x9D01, 0.75);
        let qg_host = synth_bf16(qg_el, 0x9D02, 1.0);
        let k_pages_host = synth_i8_sym(kv_bytes, 0x9D03);
        let v_pages_host = synth_i8_sym(kv_bytes, 0x9D04);
        let k_scales_host = synth_f32(kv_sc_el, 0x9D05, 0.005, 0.02);
        let v_scales_host = synth_f32(kv_sc_el, 0x9D06, 0.005, 0.02);
        let positions_host: Vec<u32> = (0..T).map(|tok| (POS_BASE + tok) as u32).collect();
        let num_sel_host = vec![N_SEL as u32; T];

        // Sorted ascending 512-page lists with ~68% shared pages + causal boundary page.
        let mut sel_pages_host = vec![0i32; sel_el];
        let mut rng = Rng::new(0x9D07);
        let mut seen = vec![0u32; N_TOTAL_PAGES];
        const SHARED_KEEP: usize = 350;
        for tok in 0..T {
            let boundary = (positions_host[tok] as usize) / PAGE_SLOTS;
            let tag = (tok + 1) as u32;
            let mut tmp = [0i32; N_SEL];
            let mut filled = 0usize;
            if tok > 0 {
                let prev = &sel_pages_host[(tok - 1) * N_SEL..tok * N_SEL];
                for &p in prev {
                    if filled == SHARED_KEEP {
                        break;
                    }
                    let pu = p as usize;
                    if pu < boundary && seen[pu] != tag {
                        seen[pu] = tag;
                        tmp[filled] = p;
                        filled += 1;
                    }
                }
            }
            while filled < N_SEL - 1 {
                let cand = (rng.next_u64() as usize) % boundary;
                if seen[cand] != tag {
                    seen[cand] = tag;
                    tmp[filled] = cand as i32;
                    filled += 1;
                }
            }
            tmp[N_SEL - 1] = boundary as i32;
            tmp.sort_unstable();
            sel_pages_host[tok * N_SEL..(tok + 1) * N_SEL].copy_from_slice(&tmp);
        }

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_qg, &qg_host))
            .and_then(|_| htod_slice(rt, stream, p_k_pages, &k_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_k_scales, &k_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_v_pages, &v_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_v_scales, &v_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_sel_pages, &sel_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_num_sel, &num_sel_host))
            .and_then(|_| htod_slice(rt, stream, p_pos, &positions_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 9D upload: {e}"));
            return;
        }

        let mut a_skv4 = KernelArgs::new();
        a_skv4
            .push(p_q)
            .push(p_qg)
            .push(p_k_pages)
            .push(p_k_scales)
            .push(p_v_pages)
            .push(p_v_scales)
            .push(p_sel_pages)
            .push(p_num_sel)
            .push(p_pos)
            .push(p_oi8_skv4)
            .push(p_osc_skv4)
            .push(ATTN_SCALE);
        let g_skv4 = [N_Q_HEADS as u32, T as u32, 1];
        let b_skv4 = [128u32, 1, 1];

        let mut a_pair = KernelArgs::new();
        a_pair
            .push(p_q)
            .push(p_k_pages)
            .push(p_k_scales)
            .push(p_v_pages)
            .push(p_v_scales)
            .push(p_sel_pages)
            .push(p_num_sel)
            .push(p_pos)
            .push(p_o_part)
            .push(p_m_part)
            .push(p_l_part)
            .push(ATTN_SCALE)
            .push(T as u32);
        let g_pair = [N_KV_HEADS as u32, (T as u32).div_ceil(2), N_SPLITS as u32];
        let b_pair = [32u32, 1, 1];

        let mut a_cmb = KernelArgs::new();
        a_cmb
            .push(p_o_part)
            .push(p_m_part)
            .push(p_l_part)
            .push(p_qg)
            .push(p_oi8_pair)
            .push(p_osc_pair)
            .push(N_SPLITS as u32);
        let g_cmb = [N_Q_HEADS as u32, T as u32, 1];
        let b_cmb = [64u32, 1, 1];

        let run_res = launch_kernel(f_split4, g_skv4, b_skv4, 0, stream.handle(), &mut a_skv4)
            .and_then(|_| launch_kernel(f_pair_skv, g_pair, b_pair, 0, stream.handle(), &mut a_pair))
            .and_then(|_| launch_kernel(f_pair_cmb, g_cmb, b_cmb, 0, stream.handle(), &mut a_cmb))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("9D launch: {e}"));
            return;
        }

        let oi8_s = match dtoh_vec::<i8>(rt, stream, p_oi8_skv4, oi8_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9D dtoh skv4 i8: {e}"));
                return;
            }
        };
        let osc_s = match dtoh_vec::<f32>(rt, stream, p_osc_skv4, osc_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9D dtoh skv4 sc: {e}"));
                return;
            }
        };
        let oi8_p = match dtoh_vec::<i8>(rt, stream, p_oi8_pair, oi8_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9D dtoh pair i8: {e}"));
                return;
            }
        };
        let osc_p = match dtoh_vec::<f32>(rt, stream, p_osc_pair, osc_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("9D dtoh pair sc: {e}"));
                return;
            }
        };

        let mut nf = 0usize;
        let mut max_deq_abs = 0.0f32;
        let mut max_deq_ref = 0.0f32;
        let mut max_i8_d = 0i32;
        for g in 0..osc_el {
            let ss = osc_s[g];
            let sp = osc_p[g];
            if !ss.is_finite() || !sp.is_finite() {
                nf += 1;
                continue;
            }
            for j in 0..128 {
                let idx = g * 128 + j;
                max_i8_d = max_i8_d.max((oi8_s[idx] as i32 - oi8_p[idx] as i32).abs());
                let vs = oi8_s[idx] as f32 * ss;
                let vp = oi8_p[idx] as f32 * sp;
                max_deq_abs = max_deq_abs.max((vs - vp).abs());
                max_deq_ref = max_deq_ref.max(vs.abs());
            }
        }
        let deq_rel = max_deq_abs / max_deq_ref.max(1e-12);

        let reps = 40usize;
        let mut t_s4 = [0.0f64; ROUNDS];
        let mut t_pr = [0.0f64; ROUNDS];
        let mut t_p1 = [0.0f64; ROUNDS];
        let mut t_p2 = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (rs4, rpr) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_split4, g_skv4, b_skv4, &mut a_skv4, 5, reps);
                let b = time_closure_us(stream, 5, reps, || {
                    launch_kernel(f_pair_skv, g_pair, b_pair, 0, stream.handle(), &mut a_pair)?;
                    launch_kernel(f_pair_cmb, g_cmb, b_cmb, 0, stream.handle(), &mut a_cmb)
                });
                (a, b)
            } else {
                let b = time_closure_us(stream, 5, reps, || {
                    launch_kernel(f_pair_skv, g_pair, b_pair, 0, stream.handle(), &mut a_pair)?;
                    launch_kernel(f_pair_cmb, g_cmb, b_cmb, 0, stream.handle(), &mut a_cmb)
                });
                let a = time_kernel_us(stream, f_split4, g_skv4, b_skv4, &mut a_skv4, 5, reps);
                (a, b)
            };
            let rp1 = time_kernel_us(stream, f_pair_skv, g_pair, b_pair, &mut a_pair, 5, reps);
            let rp2 = time_kernel_us(stream, f_pair_cmb, g_cmb, b_cmb, &mut a_cmb, 5, reps);
            match (rs4, rpr, rp1, rp2) {
                (Ok(a), Ok(b), Ok(c), Ok(d)) => {
                    t_s4[r] = a;
                    t_pr[r] = b;
                    t_p1[r] = c;
                    t_p2[r] = d;
                }
                (Err(e), _, _, _)
                | (_, Err(e), _, _)
                | (_, _, Err(e), _)
                | (_, _, _, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("9D timing: {e}"));
                    return;
                }
            }
        }
        let s4_us = median_f64(&mut t_s4);
        let pr_us = median_f64(&mut t_pr);
        let p1_us = median_f64(&mut t_p1);
        let p2_us = median_f64(&mut t_p2);
        let sp = s4_us / pr_us;
        println!(
            "  {:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8}",
            "T", "skv4 (us)", "pair (us)", "comb (us)", "w83 (us)", "skv4 x10", "w83 x10", "speedup"
        );
        println!(
            "  {:>4} | {:>10.2} | {:>10.2} | {:>10.2} | {:>10.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x",
            T,
            s4_us,
            p1_us,
            p2_us,
            pr_us,
            s4_us * 10.0 / 1000.0,
            pr_us * 10.0 / 1000.0,
            sp
        );
        tally.check(
            &format!(
                "9D pair_splitkv_i8+combine vs splitkv4 T={T}: max_deq_abs={max_deq_abs:.3e}, deq_rel={deq_rel:.3e}, max_i8={max_i8_d}, nf={nf}, {sp:.2}x"
            ),
            nf == 0 && (max_deq_abs <= 2e-2 || deq_rel <= 1e-2),
        );
    }
}

// ===========================================================================
// Suite 10: Wave 83 MoE M=128 (`ferrite_moe_trellis_grouped_exact.hip`)
// ===========================================================================

#[inline]
fn exact_moe_max_groups_m128(n_tokens: u32) -> u32 {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 128);
    while mg < slots {
        let w_dn = (mg as u64 * 128) % 2048;
        let w_gu = (mg as u64 * 32) % 2048;
        if (w_dn != 0 && w_dn <= 2016) && (w_gu != 0 && w_gu <= 2016) {
            break;
        }
        mg += 1;
    }
    mg
}

fn cpu_build_groups_m128(router_ids: &[i32], router_weights: &[f32], max_groups: usize) -> CpuGroups {
    let n_slots = router_ids.len();
    let mut exp_ids = vec![0u32; max_groups];
    let mut counts = vec![0u32; max_groups];
    let mut tok_ids = vec![0u32; max_groups * 128];
    let mut out_slots = vec![0u32; max_groups * 128];
    let mut weights = vec![0.0f32; max_groups * 128];

    let mut g = 0usize;
    for e in 0..256u32 {
        let mut within = 0usize;
        for s in 0..n_slots {
            if router_ids[s] as u32 != e {
                continue;
            }
            tok_ids[g * 128 + within] = (s >> 3) as u32;
            out_slots[g * 128 + within] = s as u32;
            weights[g * 128 + within] = router_weights[s];
            within += 1;
            if within == 128 {
                exp_ids[g] = e;
                counts[g] = 128;
                within = 0;
                g += 1;
            }
        }
        if within != 0 {
            exp_ids[g] = e;
            counts[g] = within as u32;
            g += 1;
        }
    }
    CpuGroups {
        exp_ids,
        counts,
        tok_ids,
        out_slots,
        weights,
        total_groups: g,
    }
}

fn make_pure_wmma_router_fixture_t512(seed: u64) -> (Vec<i32>, Vec<f32>, [usize; 256]) {
    const T: usize = 512;
    const TOP_K: usize = 8;
    let total_slots = T * TOP_K; // 4096
    let mut counts = [0usize; 256];
    // 32 experts x 128 slots = 4096 slots -> every group in M=64 (2x64) and M=128 (1x128) is pure WMMA.
    for c in counts.iter_mut().take(32) {
        *c = 128;
    }
    let mut ids = vec![0i32; total_slots];
    let mut cursor = 0usize;
    for (e, &c) in counts.iter().enumerate() {
        for _ in 0..c {
            let tok = cursor % T;
            let k = cursor / T;
            ids[tok * TOP_K + k] = e as i32;
            cursor += 1;
        }
    }
    let mut rng = Rng::new(seed);
    let mut weights = vec![0.0f32; total_slots];
    for tok in 0..T {
        rng.shuffle(&mut ids[tok * TOP_K..(tok + 1) * TOP_K]);
        let mut w_sum = 0.0f32;
        let mut raw_w = [0.0f32; TOP_K];
        for k in 0..TOP_K {
            let w = rng.next_f32_range(0.05, 1.0);
            raw_w[k] = w;
            w_sum += w;
        }
        for k in 0..TOP_K {
            weights[tok * TOP_K + k] = raw_w[k] / w_sum;
        }
    }
    (ids, weights, counts)
}

fn run_suite10_w83_moe_m128(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 10: Wave 83 MoE M=128 (ferrite_moe_trellis_grouped_exact.hip) ==="
    );

    let f_b64 = match kernels.kernel("ferrite_w82_moe_build_groups_m64_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_build_groups_m64_fast: {e}"));
            return;
        }
    };
    let f_b128 = match kernels.kernel("ferrite_w83_moe_build_groups_m128_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_build_groups_m128_fast: {e}"));
            return;
        }
    };
    let f_gu_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_gu_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_gu_m64: {e}"));
            return;
        }
    };
    let f_gu_m128 = match kernels.kernel("ferrite_w83_moe_dotrun_gu_m128") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_dotrun_gu_m128: {e}"));
            return;
        }
    };
    let f_dn_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_dn_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_dn_m64: {e}"));
            return;
        }
    };
    let f_dn_m128 = match kernels.kernel("ferrite_w83_moe_dotrun_dn_m128") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_dotrun_dn_m128: {e}"));
            return;
        }
    };

    const K_DIM: usize = 2048;
    const INTER_DIM: usize = 512;
    const HIDDEN_DIM: usize = 2048;
    const GU_ROWS: usize = 2 * INTER_DIM;
    const TOP_K: usize = 8;
    const N_EXPERTS: usize = 256;
    const T_MAX: usize = 2048;
    const MAX_SLOTS: usize = T_MAX * TOP_K;

    const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2);
    const GU_SCALE_BYTES: usize = GU_ROWS * 4;
    const GU_EXP_STRIDE: usize = GU_CODE_BYTES + GU_SCALE_BYTES;

    const DN_CODE_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 2);
    const DN_SCALE_BYTES: usize = HIDDEN_DIM * 4;
    const DN_EXP_STRIDE: usize = DN_CODE_BYTES + DN_SCALE_BYTES;

    let gu_blob_bytes = N_EXPERTS * GU_EXP_STRIDE;
    let dn_blob_bytes = N_EXPERTS * DN_EXP_STRIDE;
    let max_g64_cap = exact_moe_max_groups_m64(T_MAX as u32) as usize;
    let max_g128_cap = exact_moe_max_groups_m128(T_MAX as u32) as usize;
    let gu_out_bytes = MAX_SLOTS * INTER_DIM * 4;
    let dn_out_bytes = MAX_SLOTS * HIDDEN_DIM * 4;

    let cap = align_up(
        T_MAX * K_DIM
            + T_MAX * (K_DIM / 128) * 4
            + MAX_SLOTS * INTER_DIM
            + MAX_SLOTS * (INTER_DIM / 128) * 4
            + gu_blob_bytes
            + dn_blob_bytes
            + MAX_SLOTS * 4
            + MAX_SLOTS * 4
            + max_g64_cap * (4 + 4 + 64 * 4 * 3)
            + max_g128_cap * (4 + 4 + 128 * 4 * 3)
            + 2 * gu_out_bytes
            + 2 * dn_out_bytes
            + 65_536,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 10 VramBuffer::alloc ({cap} B): {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_x = arena.take(T_MAX * K_DIM);
    let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
    let p_mid = arena.take(MAX_SLOTS * INTER_DIM);
    let p_mids = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);

    let p_gu_blob = arena.take(gu_blob_bytes);
    let p_gu_codes = p_gu_blob;
    let p_gu_scales = p_gu_blob + GU_CODE_BYTES as u64;

    let p_dn_blob = arena.take(dn_blob_bytes);
    let p_dn_codes = p_dn_blob;
    let p_dn_scales = p_dn_blob + DN_CODE_BYTES as u64;

    let p_rids = arena.take(MAX_SLOTS * 4);
    let p_rw = arena.take(MAX_SLOTS * 4);

    let p_gexp_64 = arena.take(max_g64_cap * 4);
    let p_gcnt_64 = arena.take(max_g64_cap * 4);
    let p_gtok_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gout_64 = arena.take(max_g64_cap * 64 * 4);
    let p_gw_64 = arena.take(max_g64_cap * 64 * 4);

    let p_gexp_128 = arena.take(max_g128_cap * 4);
    let p_gcnt_128 = arena.take(max_g128_cap * 4);
    let p_gtok_128 = arena.take(max_g128_cap * 128 * 4);
    let p_gout_128 = arena.take(max_g128_cap * 128 * 4);
    let p_gw_128 = arena.take(max_g128_cap * 128 * 4);

    let p_out_gu_m64 = arena.take(gu_out_bytes);
    let p_out_gu_m128 = arena.take(gu_out_bytes);
    let p_out_dn_m64 = arena.take(dn_out_bytes);
    let p_out_dn_m128 = arena.take(dn_out_bytes);

    let x_host = synth_i8_sym(T_MAX * K_DIM, 0x1001);
    let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x1002, 0.002, 0.01);
    let mid_host = synth_i8_sym(MAX_SLOTS * INTER_DIM, 0x1003);
    let mids_host = synth_f32(MAX_SLOTS * (INTER_DIM / 128), 0x1004, 0.002, 0.01);

    let fill_trellis_blob =
        |blob_bytes: usize, code_bytes: usize, n_rows: usize, exp_stride: usize, seed: u64| {
            let mut blob = vec![0u8; blob_bytes];
            let mut rng = Rng::new(seed);
            for e in 0..N_EXPERTS {
                let exp_slice = &mut blob[e * exp_stride..(e + 1) * exp_stride];
                let (code_slice, scale_bytes) = exp_slice.split_at_mut(code_bytes);
                let mut i = 0usize;
                while i + 8 <= code_slice.len() {
                    code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                    i += 8;
                }
                for r in 0..n_rows {
                    let sc = rng.next_f32_range(1.0e-4, 4.0e-4);
                    scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                }
            }
            blob
        };

    let gu_blob_host =
        fill_trellis_blob(gu_blob_bytes, GU_CODE_BYTES, GU_ROWS, GU_EXP_STRIDE, 0x1005);
    let dn_blob_host = fill_trellis_blob(
        dn_blob_bytes,
        DN_CODE_BYTES,
        HIDDEN_DIM,
        DN_EXP_STRIDE,
        0x1006,
    );

    if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
        .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
        .and_then(|_| htod_slice(rt, stream, p_mid, &mid_host))
        .and_then(|_| htod_slice(rt, stream, p_mids, &mids_host))
        .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
        .and_then(|_| htod_slice(rt, stream, p_dn_blob, &dn_blob_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 10 upload: {e}"));
        return;
    }

    let sentinel_u32 = vec![0xDEAD_BEEFu32; max_g128_cap];

    struct Row10 {
        t: usize,
        mg64: usize,
        mg128: usize,
        b64_us: f64,
        b128_us: f64,
        gu64_us: f64,
        gu128_us: f64,
        dn64_us: f64,
        dn128_us: f64,
    }
    let mut rows10: Vec<Row10> = Vec::new();

    struct Case10 {
        t: usize,
        pure_wmma: bool,
        label: &'static str,
    }
    let cases = [
        Case10 {
            t: 512,
            pure_wmma: false,
            label: "T=512_skewed",
        },
        Case10 {
            t: 1024,
            pure_wmma: false,
            label: "T=1024_skewed",
        },
        Case10 {
            t: 2048,
            pure_wmma: false,
            label: "T=2048_skewed",
        },
        Case10 {
            t: 512,
            pure_wmma: true,
            label: "T=512_pure_wmma",
        },
    ];

    for c in &cases {
        let t = c.t;
        let n_slots = t * TOP_K;
        let max_g64 = exact_moe_max_groups_m64(t as u32) as usize;
        let max_g128 = exact_moe_max_groups_m128(t as u32) as usize;
        let (rids, rw, _) = if c.pure_wmma {
            make_pure_wmma_router_fixture_t512(0x1083_0512)
        } else {
            make_skewed_router_fixture_6b(t, 0x1083_0000u64 + t as u64)
        };

        let cpu64 = cpu_build_groups_m64(&rids, &rw, max_g64);
        let cpu128 = cpu_build_groups_m128(&rids, &rw, max_g128);
        assert!(
            cpu128.total_groups <= max_g128,
            "cpu128.total_groups={} > max_g128={max_g128}",
            cpu128.total_groups
        );

        let mut slot_wmma_64 = vec![false; n_slots];
        for g in 0..cpu64.total_groups {
            let cnt = cpu64.counts[g] as usize;
            if cnt >= 3 {
                for m in 0..cnt {
                    slot_wmma_64[cpu64.out_slots[g * 64 + m] as usize] = true;
                }
            }
        }
        let mut slot_wmma_128 = vec![false; n_slots];
        for g in 0..cpu128.total_groups {
            let cnt = cpu128.counts[g] as usize;
            if cnt >= 3 {
                for m in 0..cnt {
                    slot_wmma_128[cpu128.out_slots[g * 128 + m] as usize] = true;
                }
            }
        }
        let slot_both_wmma: Vec<bool> = slot_wmma_64
            .iter()
            .zip(slot_wmma_128.iter())
            .map(|(&a, &b)| a && b)
            .collect();
        let n_both_wmma = slot_both_wmma.iter().filter(|&&b| b).count();
        if c.pure_wmma {
            assert_eq!(n_both_wmma, n_slots, "pure_wmma must cover all slots");
        }

        let mut a_b64 = KernelArgs::new();
        a_b64
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_64)
            .push(p_gcnt_64)
            .push(p_gtok_64)
            .push(p_gout_64)
            .push(p_gw_64)
            .push(t as u32)
            .push(max_g64 as u32);
        let mut a_b128 = KernelArgs::new();
        a_b128
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp_128)
            .push(p_gcnt_128)
            .push(p_gtok_128)
            .push(p_gout_128)
            .push(p_gw_128)
            .push(t as u32)
            .push(max_g128 as u32);

        let make_gu_args = |p_exp: u64, p_cnt: u64, p_tok: u64, p_out_s: u64, p_out: u64| {
            let mut a = KernelArgs::new();
            a.push(p_x)
                .push(p_xs)
                .push(p_gu_codes)
                .push(p_gu_scales)
                .push(0u64)
                .push(p_exp)
                .push(p_cnt)
                .push(p_tok)
                .push(p_out_s)
                .push(p_out)
                .push(K_DIM as u32)
                .push(INTER_DIM as u32)
                .push(GU_EXP_STRIDE as u64);
            a
        };
        let make_dn_args =
            |p_exp: u64, p_cnt: u64, p_in_s: u64, p_tok: u64, p_gw: u64, p_out: u64| {
                let mut a = KernelArgs::new();
                a.push(p_mid)
                    .push(p_mids)
                    .push(p_dn_codes)
                    .push(p_dn_scales)
                    .push(0u64)
                    .push(p_exp)
                    .push(p_cnt)
                    .push(p_in_s)
                    .push(p_tok)
                    .push(p_gw)
                    .push(p_out)
                    .push(HIDDEN_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(DN_EXP_STRIDE as u64);
                a
            };

        let mut a_gu_64 = make_gu_args(p_gexp_64, p_gcnt_64, p_gtok_64, p_gout_64, p_out_gu_m64);
        let mut a_gu_128 =
            make_gu_args(p_gexp_128, p_gcnt_128, p_gtok_128, p_gout_128, p_out_gu_m128);
        let mut a_dn_64 = make_dn_args(
            p_gexp_64,
            p_gcnt_64,
            p_gout_64,
            p_gtok_64,
            p_gw_64,
            p_out_dn_m64,
        );
        let mut a_dn_128 = make_dn_args(
            p_gexp_128,
            p_gcnt_128,
            p_gout_128,
            p_gtok_128,
            p_gw_128,
            p_out_dn_m128,
        );

        let blk_b = [256u32, 1, 1];
        let blk_m = [128u32, 1, 1];
        let g_gu_64 = [(INTER_DIM / 64) as u32, max_g64 as u32, 1];
        let g_gu_128 = [(INTER_DIM / 64) as u32, max_g128 as u32, 1];
        let g_dn_64 = [(HIDDEN_DIM / 64) as u32, max_g64 as u32, 1];
        let g_dn_128 = [(HIDDEN_DIM / 64) as u32, max_g128 as u32, 1];

        let run_res = htod_slice(rt, stream, p_rids, &rids)
            .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
            .and_then(|_| htod_slice(rt, stream, p_gexp_128, &sentinel_u32[..max_g128]))
            .and_then(|_| htod_slice(rt, stream, p_gcnt_128, &sentinel_u32[..max_g128]))
            .and_then(|_| stream.synchronize())
            .and_then(|_| launch_kernel(f_b64, [1, 1, 1], blk_b, 0, stream.handle(), &mut a_b64))
            .and_then(|_| launch_kernel(f_b128, [1, 1, 1], blk_b, 0, stream.handle(), &mut a_b128))
            .and_then(|_| launch_kernel(f_gu_m64, g_gu_64, blk_m, 0, stream.handle(), &mut a_gu_64))
            .and_then(|_| launch_kernel(f_gu_m128, g_gu_128, blk_m, 0, stream.handle(), &mut a_gu_128))
            .and_then(|_| launch_kernel(f_dn_m64, g_dn_64, blk_m, 0, stream.handle(), &mut a_dn_64))
            .and_then(|_| launch_kernel(f_dn_m128, g_dn_128, blk_m, 0, stream.handle(), &mut a_dn_128))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 10 {} launch: {e}", c.label));
            return;
        }

        // Verify build_groups_m128_fast vs CPU M=128 oracle (0 diffs).
        let g_exp = match dtoh_vec::<u32>(rt, stream, p_gexp_128, max_g128) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh exp: {e}", c.label));
                return;
            }
        };
        let g_cnt = match dtoh_vec::<u32>(rt, stream, p_gcnt_128, max_g128) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh cnt: {e}", c.label));
                return;
            }
        };
        let g_tok = match dtoh_vec::<u32>(rt, stream, p_gtok_128, max_g128 * 128) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh tok: {e}", c.label));
                return;
            }
        };
        let g_out = match dtoh_vec::<u32>(rt, stream, p_gout_128, max_g128 * 128) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh out: {e}", c.label));
                return;
            }
        };
        let g_w = match dtoh_vec::<f32>(rt, stream, p_gw_128, max_g128 * 128) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh wt: {e}", c.label));
                return;
            }
        };

        let mut bad_exp = 0usize;
        let mut bad_cnt = 0usize;
        let mut bad_tok = 0usize;
        let mut bad_out = 0usize;
        let mut bad_w = 0usize;
        let mut routed_sum = 0usize;
        for g in 0..max_g128 {
            if g_exp[g] != cpu128.exp_ids[g] {
                bad_exp += 1;
            }
            if g_cnt[g] != cpu128.counts[g] {
                bad_cnt += 1;
            }
            routed_sum += g_cnt[g] as usize;
            let cnt_g = cpu128.counts[g] as usize;
            for m in 0..cnt_g {
                let idx = g * 128 + m;
                if g_tok[idx] != cpu128.tok_ids[idx] {
                    bad_tok += 1;
                }
                if g_out[idx] != cpu128.out_slots[idx] {
                    bad_out += 1;
                }
                if g_w[idx].to_bits() != cpu128.weights[idx].to_bits() {
                    bad_w += 1;
                }
            }
        }
        let total_bad_b = bad_exp + bad_cnt + bad_tok + bad_out + bad_w;
        tally.check(
            &format!(
                "10 moe_build_groups_m128_fast {} BIT-EXACT (grp={}/{}, slots={routed_sum}/{n_slots}): exp={bad_exp}, cnt={bad_cnt}, tok={bad_tok}, out={bad_out}, wt={bad_w}",
                c.label, cpu128.total_groups, max_g128
            ),
            total_bad_b == 0 && routed_sum == n_slots,
        );

        let n_gu_out = n_slots * INTER_DIM;
        let out_gu_64 = match dtoh_vec::<f32>(rt, stream, p_out_gu_m64, n_gu_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh gu64: {e}", c.label));
                return;
            }
        };
        let out_gu_128 = match dtoh_vec::<f32>(rt, stream, p_out_gu_m128, n_gu_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh gu128: {e}", c.label));
                return;
            }
        };
        let n_dn_out = n_slots * HIDDEN_DIM;
        let out_dn_64 = match dtoh_vec::<f32>(rt, stream, p_out_dn_m64, n_dn_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh dn64: {e}", c.label));
                return;
            }
        };
        let out_dn_128 = match dtoh_vec::<f32>(rt, stream, p_out_dn_m128, n_dn_out) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 10 {} dtoh dn128: {e}", c.label));
                return;
            }
        };

        let check_m128_parity = |ref_v: &[f32], cand_v: &[f32], out_cols: usize| -> (f32, f32, f32, f32, usize) {
            let mut max_abs_wmma = 0.0f32;
            let mut max_abs_all = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut nf = 0usize;
            for (idx, (&a, &b)) in ref_v.iter().zip(cand_v.iter()).enumerate() {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_ref = max_ref.max(a.abs());
                    let d = (a - b).abs();
                    max_abs_all = max_abs_all.max(d);
                    if slot_both_wmma[idx / out_cols] {
                        max_abs_wmma = max_abs_wmma.max(d);
                    }
                }
            }
            let rel_all = max_abs_all / max_ref.max(1e-12);
            (max_abs_wmma, max_abs_all, max_ref, rel_all, nf)
        };

        let (gu_wmma_abs, gu_all_abs, gu_ref, gu_rel, gu_nf) =
            check_m128_parity(&out_gu_64, &out_gu_128, INTER_DIM);
        let (dn_wmma_abs, dn_all_abs, dn_ref, dn_rel, dn_nf) =
            check_m128_parity(&out_dn_64, &out_dn_128, HIDDEN_DIM);

        tally.check(
            &format!(
                "10 MoE gu_m128 vs gu_m64 {} (G64={max_g64}->G128={max_g128}, wmma_slots={n_both_wmma}/{n_slots}): wmma_abs={gu_wmma_abs:.3e}, all_abs={gu_all_abs:.3e} (ref={gu_ref:.3e}, rel={gu_rel:.3e}), nf={gu_nf}",
                c.label
            ),
            gu_nf == 0 && gu_wmma_abs <= 1e-4 && gu_rel <= 5e-3,
        );
        tally.check(
            &format!(
                "10 MoE dn_m128 vs dn_m64 {} (G64={max_g64}->G128={max_g128}, wmma_slots={n_both_wmma}/{n_slots}): wmma_abs={dn_wmma_abs:.3e}, all_abs={dn_all_abs:.3e} (ref={dn_ref:.3e}, rel={dn_rel:.3e}), nf={dn_nf}",
                c.label
            ),
            dn_nf == 0 && dn_wmma_abs <= 1e-4 && dn_rel <= 5e-3,
        );

        if !c.pure_wmma {
            let reps_b = 60usize;
            let mut tb64 = [0.0f64; ROUNDS];
            let mut tb128 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_b64, [1, 1, 1], blk_b, &mut a_b64, 5, reps_b);
                    let b = time_kernel_us(stream, f_b128, [1, 1, 1], blk_b, &mut a_b128, 5, reps_b);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_b128, [1, 1, 1], blk_b, &mut a_b128, 5, reps_b);
                    let a = time_kernel_us(stream, f_b64, [1, 1, 1], blk_b, &mut a_b64, 5, reps_b);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        tb64[r] = a;
                        tb128[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 10 {} build timing: {e}", c.label));
                        return;
                    }
                }
            }

            let reps_m = 15usize;
            let mut tgu64 = [0.0f64; ROUNDS];
            let mut tgu128 = [0.0f64; ROUNDS];
            let mut tdn64 = [0.0f64; ROUNDS];
            let mut tdn128 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_gu_m64, g_gu_64, blk_m, &mut a_gu_64, 4, reps_m);
                    let b = time_kernel_us(stream, f_gu_m128, g_gu_128, blk_m, &mut a_gu_128, 4, reps_m);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_gu_m128, g_gu_128, blk_m, &mut a_gu_128, 4, reps_m);
                    let a = time_kernel_us(stream, f_gu_m64, g_gu_64, blk_m, &mut a_gu_64, 4, reps_m);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        tgu64[r] = a;
                        tgu128[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 10 {} gu timing: {e}", c.label));
                        return;
                    }
                }
                let (rc, rd) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_dn_m64, g_dn_64, blk_m, &mut a_dn_64, 4, reps_m);
                    let b = time_kernel_us(stream, f_dn_m128, g_dn_128, blk_m, &mut a_dn_128, 4, reps_m);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_dn_m128, g_dn_128, blk_m, &mut a_dn_128, 4, reps_m);
                    let a = time_kernel_us(stream, f_dn_m64, g_dn_64, blk_m, &mut a_dn_64, 4, reps_m);
                    (a, b)
                };
                match (rc, rd) {
                    (Ok(a), Ok(b)) => {
                        tdn64[r] = a;
                        tdn128[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 10 {} dn timing: {e}", c.label));
                        return;
                    }
                }
            }
            rows10.push(Row10 {
                t,
                mg64: max_g64,
                mg128: max_g128,
                b64_us: median_f64(&mut tb64),
                b128_us: median_f64(&mut tb128),
                gu64_us: median_f64(&mut tgu64),
                gu128_us: median_f64(&mut tgu128),
                dn64_us: median_f64(&mut tdn64),
                dn128_us: median_f64(&mut tdn128),
            });
        }
    }

    println!("\n--- Suite 10 Timing Table (MoE M=64 vs M=128) ---");
    println!(
        "  {:>4} | {:>5} | {:>5} | {:>8} | {:>8} | {:>7} | {:>9} | {:>9} | {:>9} | {:>7} | {:>9} | {:>9} | {:>9} | {:>7}",
        "T",
        "mg64",
        "mg128",
        "b64(us)",
        "b128(us)",
        "b_sp",
        "gu64(us)",
        "gu128(us)",
        "gu128x40",
        "gu_sp",
        "dn64(us)",
        "dn128(us)",
        "dn128x40",
        "dn_sp"
    );
    for r in &rows10 {
        println!(
            "  {:>4} | {:>5} | {:>5} | {:>8.2} | {:>8.2} | {:>6.2}x | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2}x | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2}x",
            r.t,
            r.mg64,
            r.mg128,
            r.b64_us,
            r.b128_us,
            r.b64_us / r.b128_us,
            r.gu64_us,
            r.gu128_us,
            r.gu128_us * 40.0 / 1000.0,
            r.gu64_us / r.gu128_us,
            r.dn64_us,
            r.dn128_us,
            r.dn128_us * 40.0 / 1000.0,
            r.dn64_us / r.dn128_us,
        );
    }
}

// ===========================================================================
// Suite 11: Wave 84 QSA Select block=1024 (`ferrite_w84_qsa_select_top512_1024`)
// ===========================================================================

fn run_suite11_w84_qsa_select(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 11: Wave 84 QSA Select block=1024 (ferrite_w84_qsa_select_top512_1024 vs ferrite_qsa_select_top512) ==="
    );

    let f_base = match kernels.kernel("ferrite_qsa_select_top512") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_qsa_select_top512: {e}"));
            return;
        }
    };
    let f_w84 = match kernels.kernel("ferrite_w84_qsa_select_top512_1024") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w84_qsa_select_top512_1024: {e}"));
            return;
        }
    };

    const BUDGET: usize = 512;
    const T_MAX: usize = 128;
    const MAX_STRIDE: usize = 13_312;

    let cap = align_up(
        T_MAX * MAX_STRIDE * 4
            + T_MAX * 4
            + 2 * (T_MAX * BUDGET * 4)
            + 2 * (T_MAX * 4)
            + 32_768,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 11 VramBuffer::alloc: {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_scores = arena.take(T_MAX * MAX_STRIDE * 4);
    let p_pos = arena.take(T_MAX * 4);
    let p_sel_base = arena.take(T_MAX * BUDGET * 4);
    let p_sel_w84 = arena.take(T_MAX * BUDGET * 4);
    let p_nsel_base = arena.take(T_MAX * 4);
    let p_nsel_w84 = arena.take(T_MAX * 4);

    let sentinel_sel = vec![-999i32; T_MAX * BUDGET];
    let sentinel_nsel = vec![0xDEAD_BEEFu32; T_MAX];
    let blk_base = [256u32, 1, 1];
    let blk_w84 = [1024u32, 1, 1];

    let configs = [
        (8usize, 52_000u32, 13_312usize),
        (32usize, 30_000u32, 8_192usize),
        (128usize, 30_000u32, 8_192usize),
    ];
    let dists = [
        (0usize, "a_rand_pos"),
        (1usize, "b_sparse90_zeros"),
        (2usize, "c_all_zeros"),
        (3usize, "d_clustered_msb"),
    ];

    println!(
        "  {:>4} | {:>5} | {:>6} | {:<18} | {:>9} | {:>11} | {:>9} | {:>8} | {:>14}",
        "T", "pos", "max_pg", "dist", "base (us)", "w84_1024(us)", "w84 x10", "speedup", "diff (sel/n)"
    );

    for &(t, pos_base, max_pages) in &configs {
        let pos_host: Vec<u32> = (0..t).map(|i| pos_base + i as u32).collect();
        let grid = [t as u32, 1, 1];

        for &(dist_idx, dist_name) in &dists {
            let scores_host = fill_top512_scores(dist_idx, t, max_pages, &pos_host);

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_scores)
                .push(p_pos)
                .push(p_sel_base)
                .push(p_nsel_base)
                .push(max_pages as u32);

            let mut a_w84 = KernelArgs::new();
            a_w84
                .push(p_scores)
                .push(p_pos)
                .push(p_sel_w84)
                .push(p_nsel_w84)
                .push(max_pages as u32);

            let run_res = htod_slice(rt, stream, p_scores, &scores_host)
                .and_then(|_| htod_slice(rt, stream, p_pos, &pos_host))
                .and_then(|_| htod_slice(rt, stream, p_sel_base, &sentinel_sel[..t * BUDGET]))
                .and_then(|_| htod_slice(rt, stream, p_sel_w84, &sentinel_sel[..t * BUDGET]))
                .and_then(|_| htod_slice(rt, stream, p_nsel_base, &sentinel_nsel[..t]))
                .and_then(|_| htod_slice(rt, stream, p_nsel_w84, &sentinel_nsel[..t]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| {
                    launch_kernel(f_base, grid, blk_base, 0, stream.handle(), &mut a_base)
                })
                .and_then(|_| {
                    launch_kernel(f_w84, grid, blk_w84, 0, stream.handle(), &mut a_w84)
                })
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 11 T={t} {dist_name} launch: {e}"));
                return;
            }

            let sel_a = match dtoh_vec::<i32>(rt, stream, p_sel_base, t * BUDGET) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 11 T={t} {dist_name} dtoh sel_a: {e}"));
                    return;
                }
            };
            let sel_b = match dtoh_vec::<i32>(rt, stream, p_sel_w84, t * BUDGET) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 11 T={t} {dist_name} dtoh sel_b: {e}"));
                    return;
                }
            };
            let nsel_a = match dtoh_vec::<u32>(rt, stream, p_nsel_base, t) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 11 T={t} {dist_name} dtoh nsel_a: {e}"));
                    return;
                }
            };
            let nsel_b = match dtoh_vec::<u32>(rt, stream, p_nsel_w84, t) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 11 T={t} {dist_name} dtoh nsel_b: {e}"));
                    return;
                }
            };

            let nsel_diffs = nsel_a
                .iter()
                .zip(nsel_b.iter())
                .filter(|(a, b)| a != b)
                .count();
            let mut sel_diffs = 0usize;
            let mut asc_ok = true;
            let mut cpu_ok = true;
            for tok in 0..t {
                let n_a = nsel_a[tok].min(BUDGET as u32) as usize;
                let n_b = nsel_b[tok].min(BUDGET as u32) as usize;
                let row_a = &sel_a[tok * BUDGET..(tok + 1) * BUDGET];
                let row_b = &sel_b[tok * BUDGET..(tok + 1) * BUDGET];
                for i in 0..n_a.max(n_b) {
                    if row_a[i] != row_b[i] {
                        sel_diffs += 1;
                    }
                }
                if verify_strictly_ascending(row_b, nsel_b[tok]).is_err() {
                    asc_ok = false;
                }
                let score_row = &scores_host[tok * max_pages..(tok + 1) * max_pages];
                if verify_top512_cpu(score_row, pos_host[tok], row_b, nsel_b[tok]).is_err() {
                    cpu_ok = false;
                }
            }

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let b = time_kernel_us(stream, f_base, grid, blk_base, &mut a_base, 5, reps);
                    let w = time_kernel_us(stream, f_w84, grid, blk_w84, &mut a_w84, 5, reps);
                    (b, w)
                } else {
                    let w = time_kernel_us(stream, f_w84, grid, blk_w84, &mut a_w84, 5, reps);
                    let b = time_kernel_us(stream, f_base, grid, blk_base, &mut a_base, 5, reps);
                    (b, w)
                };
                match (rb, rw) {
                    (Ok(b), Ok(w)) => {
                        tb[r] = b;
                        tw[r] = w;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("Suite 11 T={t} {dist_name} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let w84_us = median_f64(&mut tw);
            let sp = base_us / w84_us;
            println!(
                "  {:>4} | {:>5} | {:>6} | {:<18} | {:>9.2} | {:>11.2} | {:>6.2} ms | {:>7.2}x | {sel_diffs} / {nsel_diffs}",
                t,
                pos_base,
                max_pages,
                dist_name,
                base_us,
                w84_us,
                w84_us * 10.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "11 qsa_select_top512_1024 T={t} pos={pos_base} {dist_name}: sel_diffs={sel_diffs}, nsel_diffs={nsel_diffs}, asc={asc_ok}, cpu={cpu_ok}, {sp:.2}x"
                ),
                sel_diffs == 0 && nsel_diffs == 0 && asc_ok && cpu_ok,
            );
        }
    }
}

// ===========================================================================
// Suite 12: Wave 84/85 HC Write + Wave 85 HC PF2-Bal + PF4 Pipeline
// ===========================================================================

fn run_suite12_w85_hc(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!("\n=== Suite 12: Wave 84/85 HC Write + Wave 85 HC PF2-Bal + PF4 Pipeline ===");

    // ---- 12A: hc_write_f32_combined_rmsnorm_1cta & hc_write_residual_f32_combined ----
    {
        println!(
            "\n--- 12A: w84_hc_write_f32_combined_rmsnorm_1cta & write_residual_f32_combined vs 4-CTA/tok_slots ---"
        );
        let f_4cta = match kernels.kernel("ferrite_hc_write_f32_and_grouped_rmsnorm_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_hc_write_f32_and_grouped_rmsnorm_slots: {e}"
                ));
                return;
            }
        };
        let f_1cta_comb = match kernels.kernel("ferrite_w84_hc_write_f32_combined_rmsnorm_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_w84_hc_write_f32_combined_rmsnorm_1cta: {e}"
                ));
                return;
            }
        };
        let f_res_slots = match kernels.kernel("ferrite_hc_write_residual_f32_tok_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_write_residual_f32_tok_slots: {e}"));
                return;
            }
        };
        let f_res_comb = match kernels.kernel("ferrite_w84_hc_write_residual_f32_combined") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w84_hc_write_residual_f32_combined: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const TOP_K: usize = 8;
        const T_MAX: usize = 2048;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * TOP_K * N * 4 // moe_slot_f32
                + T_MAX * N * 4 // y_b_f32
                + T_MAX * N * 4 // y_combined_f32
                + T_MAX * 4 * 4 // inj_f32
                + HN * 2 // norm_w
                + 2 * (T_MAX * HN * 2) // out_norm x 2
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 12A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_a = arena.take(T_MAX * HN * 2);
        let p_res_b = arena.take(T_MAX * HN * 2);
        let p_moe = arena.take(T_MAX * TOP_K * N * 4);
        let p_yb = arena.take(T_MAX * N * 4);
        let p_ycomb = arena.take(T_MAX * N * 4);
        let p_inj = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_out_a = arena.take(T_MAX * HN * 2);
        let p_out_b = arena.take(T_MAX * HN * 2);

        let res_init = synth_bf16(T_MAX * HN, 0x12A1, 1.0);
        let moe_host = synth_f32(T_MAX * TOP_K * N, 0x12A2, -0.02, 0.02);
        let yb_host = synth_f32(T_MAX * N, 0x12A3, -0.02, 0.02);
        let inj_host = synth_f32(T_MAX * 4, 0x12A4, 0.5, 1.5);
        let nw_host = synth_bf16(HN, 0x12A5, 0.5);

        // Exact 0..7 + y_b summation order matching ferrite_hc_write_*_slots.
        let mut ycomb_host = vec![0.0f32; T_MAX * N];
        for tok in 0..T_MAX {
            for d in 0..N {
                let mut acc = 0.0f32;
                for k in 0..TOP_K {
                    acc += moe_host[(tok * TOP_K + k) * N + d];
                }
                acc += yb_host[tok * N + d];
                ycomb_host[tok * N + d] = acc;
            }
        }

        if let Err(e) = htod_slice(rt, stream, p_moe, &moe_host)
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb_host))
            .and_then(|_| htod_slice(rt, stream, p_ycomb, &ycomb_host))
            .and_then(|_| htod_slice(rt, stream, p_inj, &inj_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 12A upload: {e}"));
            return;
        }

        println!(
            "  {:>11} | {:>4} | {:>10} | {:>11} | {:>9} | {:>9} | {:>8} | {:>18}",
            "kernel", "T", "4cta (us)", "w84_cmb(us)", "4cta x38", "w84 x38", "speedup", "bit_diff"
        );
        let blk_256 = [256u32, 1, 1];
        let blk_32 = [32u32, 1, 1];
        for &t in &[256usize, 1024usize, 2048usize] {
            // 1. write_f32_combined_rmsnorm_1cta vs 4-CTA
            let mut a_4 = KernelArgs::new();
            a_4.push(p_res_a)
                .push(p_moe)
                .push(p_yb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_a)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);
            let g_4 = [4u32, t as u32, 1];

            let mut a_1c = KernelArgs::new();
            a_1c.push(p_res_b)
                .push(p_ycomb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_b)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32);
            let g_1c = [t as u32, 1, 1];

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_4cta, g_4, blk_256, 0, stream.handle(), &mut a_4))
                .and_then(|_| launch_kernel(f_1cta_comb, g_1c, blk_256, 0, stream.handle(), &mut a_1c))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("12A rmsnorm T={t} launch: {e}"));
                return;
            }

            let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A rmsnorm T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A rmsnorm T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let out_a = match dtoh_vec::<u16>(rt, stream, p_out_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A rmsnorm T={t} dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A rmsnorm T={t} dtoh out_b: {e}"));
                    return;
                }
            };

            let d_res = diff_bytes_u16(&res_a, &res_b);
            let d_out = diff_bytes_u16(&out_a, &out_b);
            let mut norm_max_ulp = 0i32;
            let mut norm_bad_tol = 0usize;
            let mut norm_nf = 0usize;
            for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    norm_nf += 1;
                } else {
                    let ulp = bf16_ulp_diff(ra, rb);
                    norm_max_ulp = norm_max_ulp.max(ulp);
                    if ulp > 1 && (fa - fb).abs() > 1e-4 {
                        norm_bad_tol += 1;
                    }
                }
            }

            let reps = 25usize;
            let mut t4 = [0.0f64; ROUNDS];
            let mut t1 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r4, r1) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_4cta, g_4, blk_256, &mut a_4, 4, reps);
                    let b = time_kernel_us(stream, f_1cta_comb, g_1c, blk_256, &mut a_1c, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_1cta_comb, g_1c, blk_256, &mut a_1c, 4, reps);
                    let a = time_kernel_us(stream, f_4cta, g_4, blk_256, &mut a_4, 4, reps);
                    (a, b)
                };
                match (r4, r1) {
                    (Ok(a), Ok(b)) => {
                        t4[r] = a;
                        t1[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("12A rmsnorm T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us4 = median_f64(&mut t4);
            let us1 = median_f64(&mut t1);
            let sp = us4 / us1;
            println!(
                "  {:>11} | {:>4} | {:>10.2} | {:>11.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {d_res} B / {d_out} B (ulp={norm_max_ulp})",
                "hc_rmsnorm",
                t,
                us4,
                us1,
                us4 * 38.0 / 1000.0,
                us1 * 38.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "12A hc_write_f32_combined_rmsnorm_1cta T={t}: res={d_res}B, norm={d_out}B(ulp={norm_max_ulp},bad={norm_bad_tol},nf={norm_nf}), {sp:.2}x"
                ),
                d_res == 0 && norm_nf == 0 && norm_bad_tol == 0,
            );

            // 2. write_residual_f32_combined vs write_residual_f32_tok_slots
            let mut a_rs = KernelArgs::new();
            a_rs.push(p_res_a)
                .push(p_moe)
                .push(p_yb)
                .push(p_inj)
                .push(N as u32)
                .push(TOP_K as u32);
            let g_rs = [(N / 128) as u32, t as u32, 1];

            let mut a_rc = KernelArgs::new();
            a_rc.push(p_res_b)
                .push(p_ycomb)
                .push(p_inj)
                .push(N as u32);

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_res_slots, g_rs, blk_32, 0, stream.handle(), &mut a_rs))
                .and_then(|_| launch_kernel(f_res_comb, g_rs, blk_32, 0, stream.handle(), &mut a_rc))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("12A residual T={t} launch: {e}"));
                return;
            }

            let res_ra = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A residual T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_rb = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12A residual T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let d_res_r = diff_bytes_u16(&res_ra, &res_rb);

            let mut tr_a = [0.0f64; ROUNDS];
            let mut tr_b = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_res_slots, g_rs, blk_32, &mut a_rs, 4, reps);
                    let b = time_kernel_us(stream, f_res_comb, g_rs, blk_32, &mut a_rc, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_res_comb, g_rs, blk_32, &mut a_rc, 4, reps);
                    let a = time_kernel_us(stream, f_res_slots, g_rs, blk_32, &mut a_rs, 4, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        tr_a[r] = a;
                        tr_b[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("12A residual T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_ra = median_f64(&mut tr_a);
            let us_rb = median_f64(&mut tr_b);
            let sp_r = us_ra / us_rb;
            println!(
                "  {:>11} | {:>4} | {:>10.2} | {:>11.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {d_res_r} B",
                "hc_residual",
                t,
                us_ra,
                us_rb,
                us_ra * 38.0 / 1000.0,
                us_rb * 38.0 / 1000.0,
                sp_r
            );
            tally.check(
                &format!(
                    "12A hc_write_residual_f32_combined T={t} BIT-EXACT: res={d_res_r}B, {sp_r:.2}x"
                ),
                d_res_r == 0,
            );
        }
    }

    // ---- 12B: Wave 85 HC PF2-Bal + PF4 pipeline ----
    {
        println!(
            "\n--- 12B: w85_hc_{{pf2_prep_fp8, down_inj_pf2_bal, down_reduce, up_mix_pf4_quant_i8}} vs w81_hc_{{down_inj_lds, up_mix_quant_t32}} ---"
        );
        let f_down_base = match kernels.kernel("ferrite_w81_hc_down_inj_fp8_wmma_lds") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_down_inj_fp8_wmma_lds: {e}"));
                return;
            }
        };
        let f_up_base = match kernels.kernel("ferrite_w81_hc_up_mix_quant_i8_wmma_t32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_hc_up_mix_quant_i8_wmma_t32: {e}"));
                return;
            }
        };
        let f_prep = match kernels.kernel("ferrite_w85_hc_pf2_prep_fp8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_pf2_prep_fp8: {e}"));
                return;
            }
        };
        let f_down_bal = match kernels.kernel("ferrite_w85_hc_down_inj_pf2_bal") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_inj_pf2_bal: {e}"));
                return;
            }
        };
        let f_down_red = match kernels.kernel("ferrite_w85_hc_down_reduce") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_reduce: {e}"));
                return;
            }
        };
        let f_up_pf4 = match kernels.kernel("ferrite_w85_hc_up_mix_pf4_quant_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_up_mix_pf4_quant_i8: {e}"));
                return;
            }
        };

        const HN: usize = 8192;
        const N: usize = 2048;
        const LR: usize = 256;
        const HC: usize = 4;
        const INV_HC: f32 = 0.25;
        const T_MAX: usize = 2048;

        let cap = align_up(
            T_MAX * HN * 2 // norm_bf16
                + LR * HN // w_down fp8
                + LR * (HN / 128) * 4 // ws_down
                + HC * HN * 2 // w_inj bf16
                + HN * LR // w_up fp8
                + HN * 4 * 4 // ws_up
                + LR * HN * 2 // w_down_plane_bf16
                + HN * LR * 2 // w_up_udec_bf16
                + 2 * (T_MAX * LR * 4) // out_z x 2
                + 2 * (T_MAX * HC * 4) // out_inj x 2
                + 2 * (T_MAX * N * 2) // out_x x 2
                + 2 * (T_MAX * N) // out_i8 x 2
                + 2 * (T_MAX * (N / 128) * 4) // out_scales x 2
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 12B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_norm = arena.take(T_MAX * HN * 2);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_w_down_bf16 = arena.take(LR * HN * 2);
        let p_w_up_bf16 = arena.take(HN * LR * 2);
        let p_z_base = arena.take(T_MAX * LR * 4);
        let p_z_w85 = arena.take(T_MAX * LR * 4);
        let p_inj_base = arena.take(T_MAX * HC * 4);
        let p_inj_w85 = arena.take(T_MAX * HC * 4);
        let p_ox_base = arena.take(T_MAX * N * 2);
        let p_ox_w85 = arena.take(T_MAX * N * 2);
        let p_oi8_base = arena.take(T_MAX * N);
        let p_oi8_w85 = arena.take(T_MAX * N);
        let p_osc_base = arena.take(T_MAX * (N / 128) * 4);
        let p_osc_w85 = arena.take(T_MAX * (N / 128) * 4);

        let norm_host = synth_bf16(T_MAX * HN, 0x12B1, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x12B2);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x12B3, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x12B4, 0.25);
        let w_up_host = synth_e4m3(HN * LR, 0x12B5);
        let ws_up_host = synth_f32(HN * 4, 0x12B6, 0.005, 0.02);

        if let Err(e) = htod_slice(rt, stream, p_norm, &norm_host)
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 12B upload: {e}"));
            return;
        }

        let mut a_prep = KernelArgs::new();
        a_prep
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_w_down_bf16)
            .push(p_w_up_bf16)
            .push(HN as u32)
            .push(LR as u32);
        let g_prep = [256u32, 1, 1];
        let blk_256 = [256u32, 1, 1];
        let blk_128 = [128u32, 1, 1];

        if let Err(e) = launch_kernel(f_prep, g_prep, blk_256, 0, stream.handle(), &mut a_prep)
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("12B w85_hc_pf2_prep_fp8 launch: {e}"));
            return;
        }
        let mut t_prep = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            match time_kernel_us(stream, f_prep, g_prep, blk_256, &mut a_prep, 4, 30) {
                Ok(us) => t_prep[r] = us,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B w85_hc_pf2_prep_fp8 timing: {e}"));
                    return;
                }
            }
        }
        let prep_us = median_f64(&mut t_prep);

        println!(
            "  {:>4} | {:>4} | {:>8} | {:>8} | {:>7} | {:>8} | {:>9} | {:>9} | {:>8} | {:>8} | {:>44}",
            "T",
            "fwht",
            "prep(us)",
            "down_bal",
            "red(us)",
            "up_pf4",
            "total(us)",
            "base(us)",
            "w85 x80",
            "speedup",
            "parity"
        );

        let cases_12b = [(256usize, 1i32), (256usize, 0i32), (1024usize, 1i32), (2048usize, 1i32)];
        for &(t, do_fwht) in &cases_12b {
            let ks: u32 = if t >= 2048 { 2 } else { 4 };
            let live_before_part = rt.counters.live_bytes();
            let part_bytes = align_up((ks as usize) * t * (LR + 4) * 4, 4096);
            let mut part_buf = match VramBuffer::alloc(rt, part_bytes) {
                Ok(b) => b,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} part_f32 VramBuffer::alloc: {e}"));
                    return;
                }
            };
            let p_part_f32 = part_buf.ptr() as u64;

            let mut a_db = KernelArgs::new();
            a_db.push(p_norm)
                .push(p_w_down)
                .push(p_ws_down)
                .push(p_w_inj)
                .push(p_z_base)
                .push(p_inj_base)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32);
            let g_db = [5u32, (t as u32).div_ceil(16), 1];

            let mut a_ub = KernelArgs::new();
            a_ub.push(p_norm)
                .push(p_z_base)
                .push(p_w_up)
                .push(p_ws_up)
                .push(p_ox_base)
                .push(p_oi8_base)
                .push(p_osc_base)
                .push(do_fwht)
                .push(INV_HC)
                .push(N as u32)
                .push(HN as u32)
                .push(LR as u32)
                .push(t as u32);
            let g_ub = [16u32, (t as u32).div_ceil(32), 1];

            let mut a_dw = KernelArgs::new();
            a_dw.push(p_norm)
                .push(p_w_down_bf16)
                .push(p_w_inj)
                .push(p_part_f32)
                .push(p_z_w85)
                .push(p_inj_w85)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);
            let g_dw = [(t as u32).div_ceil(64), ks, 1];

            let mut a_rw = KernelArgs::new();
            a_rw.push(p_part_f32)
                .push(p_z_w85)
                .push(p_inj_w85)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);
            let g_rw = [t as u32, 1, 1];

            let mut a_uw = KernelArgs::new();
            a_uw.push(p_norm)
                .push(p_z_w85)
                .push(p_w_up_bf16)
                .push(p_ox_w85)
                .push(p_oi8_w85)
                .push(p_osc_w85)
                .push(INV_HC)
                .push(do_fwht)
                .push(N as u32)
                .push(HN as u32)
                .push(LR as u32)
                .push(t as u32);
            let g_uw = [(N / 128) as u32, (t as u32).div_ceil(32), 1];

            if let Err(e) = launch_kernel(f_down_base, g_db, blk_128, 0, stream.handle(), &mut a_db)
                .and_then(|_| launch_kernel(f_up_base, g_ub, blk_256, 0, stream.handle(), &mut a_ub))
                .and_then(|_| launch_kernel(f_down_bal, g_dw, blk_256, 0, stream.handle(), &mut a_dw))
                .and_then(|_| launch_kernel(f_down_red, g_rw, blk_256, 0, stream.handle(), &mut a_rw))
                .and_then(|_| launch_kernel(f_up_pf4, g_uw, blk_256, 0, stream.handle(), &mut a_uw))
                .and_then(|_| stream.synchronize())
            {
                part_buf.mark_faulted();
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("12B T={t} fwht={do_fwht} launch: {e}"));
                return;
            }

            let z_a = match dtoh_vec::<f32>(rt, stream, p_z_base, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh z_base: {e}"));
                    return;
                }
            };
            let z_b = match dtoh_vec::<f32>(rt, stream, p_z_w85, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh z_w85: {e}"));
                    return;
                }
            };
            let inj_a = match dtoh_vec::<f32>(rt, stream, p_inj_base, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh inj_base: {e}"));
                    return;
                }
            };
            let inj_b = match dtoh_vec::<f32>(rt, stream, p_inj_w85, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh inj_w85: {e}"));
                    return;
                }
            };
            let ox_a = match dtoh_vec::<u16>(rt, stream, p_ox_base, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh ox_base: {e}"));
                    return;
                }
            };
            let ox_b = match dtoh_vec::<u16>(rt, stream, p_ox_w85, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh ox_w85: {e}"));
                    return;
                }
            };
            let oi8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_base, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh oi8_base: {e}"));
                    return;
                }
            };
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_w85, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh oi8_w85: {e}"));
                    return;
                }
            };
            let osc_a = match dtoh_vec::<f32>(rt, stream, p_osc_base, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh osc_base: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_w85, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12B T={t} dtoh osc_w85: {e}"));
                    return;
                }
            };

            let mut max_abs_z = 0.0f32;
            let mut max_ref_z = 0.0f32;
            let mut max_abs_inj = 0.0f32;
            let mut nf = 0usize;
            for (&a, &b) in z_a.iter().zip(z_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_z = max_abs_z.max((a - b).abs());
                    max_ref_z = max_ref_z.max(a.abs());
                }
            }
            let z_rel = max_abs_z / max_ref_z.max(1e-12);

            for (&a, &b) in inj_a.iter().zip(inj_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_inj = max_abs_inj.max((a - b).abs());
                }
            }

            let mut max_abs_x = 0.0f32;
            let mut max_ref_x = 0.0f32;
            for (&ra, &rb) in ox_a.iter().zip(ox_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs_x = max_abs_x.max((fa - fb).abs());
                    max_ref_x = max_ref_x.max(fa.abs());
                }
            }
            let x_rel = max_abs_x / max_ref_x.max(1e-12);

            let n_grp = N / 128;
            let mut max_deq_abs = 0.0f32;
            let mut max_deq_ref = 0.0f32;
            for tok in 0..t {
                for g in 0..n_grp {
                    let sa = osc_a[tok * n_grp + g];
                    let sb = osc_b[tok * n_grp + g];
                    if !sa.is_finite() || !sb.is_finite() {
                        nf += 1;
                        continue;
                    }
                    for c in 0..128 {
                        let idx = tok * N + g * 128 + c;
                        let va = (oi8_a[idx] as f32) * sa;
                        let vb = (oi8_b[idx] as f32) * sb;
                        max_deq_abs = max_deq_abs.max((va - vb).abs());
                        max_deq_ref = max_deq_ref.max(va.abs());
                    }
                }
            }
            let deq_i8_rel = max_deq_abs / max_deq_ref.max(1e-12);

            let reps = 25usize;
            let mut t_db = [0.0f64; ROUNDS];
            let mut t_ub = [0.0f64; ROUNDS];
            let mut t_dw = [0.0f64; ROUNDS];
            let mut t_rw = [0.0f64; ROUNDS];
            let mut t_uw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (db, dw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_down_base, g_db, blk_128, &mut a_db, 4, reps);
                    let b = time_kernel_us(stream, f_down_bal, g_dw, blk_256, &mut a_dw, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_down_bal, g_dw, blk_256, &mut a_dw, 4, reps);
                    let a = time_kernel_us(stream, f_down_base, g_db, blk_128, &mut a_db, 4, reps);
                    (a, b)
                };
                let rw = time_kernel_us(stream, f_down_red, g_rw, blk_256, &mut a_rw, 4, reps);
                let (ub, uw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_up_base, g_ub, blk_256, &mut a_ub, 4, reps);
                    let b = time_kernel_us(stream, f_up_pf4, g_uw, blk_256, &mut a_uw, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_up_pf4, g_uw, blk_256, &mut a_uw, 4, reps);
                    let a = time_kernel_us(stream, f_up_base, g_ub, blk_256, &mut a_ub, 4, reps);
                    (a, b)
                };
                match (db, ub, dw, rw, uw) {
                    (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => {
                        t_db[r] = a;
                        t_ub[r] = b;
                        t_dw[r] = c;
                        t_rw[r] = d;
                        t_uw[r] = e;
                    }
                    (Err(e), _, _, _, _)
                    | (_, Err(e), _, _, _)
                    | (_, _, Err(e), _, _)
                    | (_, _, _, Err(e), _)
                    | (_, _, _, _, Err(e)) => {
                        part_buf.mark_faulted();
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("12B T={t} fwht={do_fwht} timing: {e}"));
                        return;
                    }
                }
            }

            let base_tot = median_f64(&mut t_db) + median_f64(&mut t_ub);
            let down_us = median_f64(&mut t_dw);
            let red_us = median_f64(&mut t_rw);
            let up_us = median_f64(&mut t_uw);
            let total_us = down_us + red_us + up_us;
            let sp = base_tot / total_us;

            println!(
                "  {:>4} | {:>4} | {:>8.2} | {:>8.2} | {:>7.2} | {:>8.2} | {:>9.2} | {:>9.2} | {:>5.2} ms | {:>7.2}x | max_z={max_abs_z:.1e},max_inj={max_abs_inj:.1e},x_rel={x_rel:.1e},deq_rel={deq_i8_rel:.1e}",
                t,
                do_fwht,
                prep_us,
                down_us,
                red_us,
                up_us,
                total_us,
                base_tot,
                total_us * 80.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "12B w85_hc_pf2_bal_pf4 T={t} fwht={do_fwht} ks={ks}: z_rel={z_rel:.2e}(max_z={max_abs_z:.2e}), max_inj={max_abs_inj:.2e}, x_rel={x_rel:.2e}, deq_rel={deq_i8_rel:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0
                    && z_rel <= 2e-2
                    && max_abs_inj <= 1e-3
                    && x_rel <= 2e-2
                    && deq_i8_rel <= 2.5e-2,
            );

            drop(part_buf);
            let live_after_part = rt.counters.live_bytes();
            tally.check(
                &format!(
                    "12B part_f32 scratch freed T={t} fwht={do_fwht} (before={live_before_part}, after={live_after_part})"
                ),
                live_after_part == live_before_part,
            );
        }
    }

    // ---- 12C: w85_hc_write_bf16_slots_rmsnorm_1cta & write_residual_bf16_slots ----
    {
        println!(
            "\n--- 12C: w85_hc_write_bf16_slots_rmsnorm_1cta & write_residual_bf16_slots vs 4-CTA/tok_slots ---"
        );
        let f_4cta = match kernels.kernel("ferrite_hc_write_f32_and_grouped_rmsnorm_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_hc_write_f32_and_grouped_rmsnorm_slots: {e}"
                ));
                return;
            }
        };
        let f_1cta_bf16 = match kernels.kernel("ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!(
                    "load ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta: {e}"
                ));
                return;
            }
        };
        let f_res_slots = match kernels.kernel("ferrite_hc_write_residual_f32_tok_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_write_residual_f32_tok_slots: {e}"));
                return;
            }
        };
        let f_res_bf16 = match kernels.kernel("ferrite_w85_hc_write_residual_bf16_slots") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_write_residual_bf16_slots: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const TOP_K: usize = 8;
        const T_MAX: usize = 2048;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * TOP_K * N * 4 // moe_slot_f32 (dequantized from BF16)
                + T_MAX * TOP_K * N * 2 // moe_slot_bf16
                + T_MAX * N * 4 // y_b_f32
                + T_MAX * 4 * 4 // inj_f32
                + HN * 2 // norm_w
                + 2 * (T_MAX * HN * 2) // out_norm x 2
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 12C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_a = arena.take(T_MAX * HN * 2);
        let p_res_b = arena.take(T_MAX * HN * 2);
        let p_moe_f32 = arena.take(T_MAX * TOP_K * N * 4);
        let p_moe_bf16 = arena.take(T_MAX * TOP_K * N * 2);
        let p_yb = arena.take(T_MAX * N * 4);
        let p_inj = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_out_a = arena.take(T_MAX * HN * 2);
        let p_out_b = arena.take(T_MAX * HN * 2);

        let res_init = synth_bf16(T_MAX * HN, 0x12C1, 1.0);
        let moe_bf16_host = synth_bf16(T_MAX * TOP_K * N, 0x12C2, 0.05);
        let moe_f32_host: Vec<f32> = moe_bf16_host.iter().map(|&v| bf16_to_f32(v)).collect();
        let yb_host = synth_f32(T_MAX * N, 0x12C3, -0.02, 0.02);
        let inj_host = synth_f32(T_MAX * 4, 0x12C4, 0.5, 1.5);
        let nw_host = synth_bf16(HN, 0x12C5, 0.5);

        if let Err(e) = htod_slice(rt, stream, p_moe_f32, &moe_f32_host)
            .and_then(|_| htod_slice(rt, stream, p_moe_bf16, &moe_bf16_host))
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb_host))
            .and_then(|_| htod_slice(rt, stream, p_inj, &inj_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 12C upload: {e}"));
            return;
        }

        println!(
            "  {:>11} | {:>4} | {:>10} | {:>12} | {:>9} | {:>9} | {:>8} | {:>22}",
            "kernel",
            "T",
            "4cta (us)",
            "w85_bf16(us)",
            "4cta x38",
            "w85 x38",
            "speedup",
            "bit_diff"
        );
        let blk_256 = [256u32, 1, 1];
        let blk_32 = [32u32, 1, 1];
        for &t in &[256usize, 1024usize, 2048usize] {
            // 1. write_bf16_slots_rmsnorm_1cta vs 4-CTA
            let mut a_4 = KernelArgs::new();
            a_4.push(p_res_a)
                .push(p_moe_f32)
                .push(p_yb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_a)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);
            let g_4 = [4u32, t as u32, 1];

            let mut a_1c = KernelArgs::new();
            a_1c.push(p_res_b)
                .push(p_moe_bf16)
                .push(p_yb)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_b)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);
            let g_1c = [t as u32, 1, 1];

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_4cta, g_4, blk_256, 0, stream.handle(), &mut a_4))
                .and_then(|_| launch_kernel(f_1cta_bf16, g_1c, blk_256, 0, stream.handle(), &mut a_1c))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("12C rmsnorm T={t} launch: {e}"));
                return;
            }

            let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C rmsnorm T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C rmsnorm T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let out_a = match dtoh_vec::<u16>(rt, stream, p_out_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C rmsnorm T={t} dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C rmsnorm T={t} dtoh out_b: {e}"));
                    return;
                }
            };

            let d_res = diff_bytes_u16(&res_a, &res_b);
            let d_out = diff_bytes_u16(&out_a, &out_b);
            let mut norm_max_ulp = 0i32;
            let mut norm_bad_tol = 0usize;
            let mut norm_nf = 0usize;
            for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    norm_nf += 1;
                } else {
                    let ulp = bf16_ulp_diff(ra, rb);
                    norm_max_ulp = norm_max_ulp.max(ulp);
                    if ulp > 1 && (fa - fb).abs() > 1e-4 {
                        norm_bad_tol += 1;
                    }
                }
            }

            let reps = 25usize;
            let mut t4 = [0.0f64; ROUNDS];
            let mut t1 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r4, r1) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_4cta, g_4, blk_256, &mut a_4, 4, reps);
                    let b = time_kernel_us(stream, f_1cta_bf16, g_1c, blk_256, &mut a_1c, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_1cta_bf16, g_1c, blk_256, &mut a_1c, 4, reps);
                    let a = time_kernel_us(stream, f_4cta, g_4, blk_256, &mut a_4, 4, reps);
                    (a, b)
                };
                match (r4, r1) {
                    (Ok(a), Ok(b)) => {
                        t4[r] = a;
                        t1[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("12C rmsnorm T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us4 = median_f64(&mut t4);
            let us1 = median_f64(&mut t1);
            let sp = us4 / us1;
            println!(
                "  {:>11} | {:>4} | {:>10.2} | {:>12.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {d_res} B / {d_out} B (ulp={norm_max_ulp})",
                "hc_rmsnorm",
                t,
                us4,
                us1,
                us4 * 38.0 / 1000.0,
                us1 * 38.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "12C w85_hc_write_bf16_slots_rmsnorm_1cta T={t}: res={d_res}B, norm={d_out}B(ulp={norm_max_ulp},bad={norm_bad_tol},nf={norm_nf}), {sp:.2}x"
                ),
                d_res == 0 && norm_nf == 0 && norm_bad_tol == 0,
            );

            // 2. write_residual_bf16_slots vs write_residual_f32_tok_slots
            let mut a_rs = KernelArgs::new();
            a_rs.push(p_res_a)
                .push(p_moe_f32)
                .push(p_yb)
                .push(p_inj)
                .push(N as u32)
                .push(TOP_K as u32);
            let g_rs = [(N / 128) as u32, t as u32, 1];

            let mut a_rb = KernelArgs::new();
            a_rb.push(p_res_b)
                .push(p_moe_bf16)
                .push(p_yb)
                .push(p_inj)
                .push(N as u32)
                .push(TOP_K as u32);
            let g_rw85 = [(N / 256) as u32, t as u32, 1];

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_res_slots, g_rs, blk_32, 0, stream.handle(), &mut a_rs))
                .and_then(|_| launch_kernel(f_res_bf16, g_rw85, blk_32, 0, stream.handle(), &mut a_rb))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("12C residual T={t} launch: {e}"));
                return;
            }

            let res_ra = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C residual T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_rb = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("12C residual T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let d_res_r = diff_bytes_u16(&res_ra, &res_rb);

            let mut tr_a = [0.0f64; ROUNDS];
            let mut tr_b = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_res_slots, g_rs, blk_32, &mut a_rs, 4, reps);
                    let b = time_kernel_us(stream, f_res_bf16, g_rw85, blk_32, &mut a_rb, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_res_bf16, g_rw85, blk_32, &mut a_rb, 4, reps);
                    let a = time_kernel_us(stream, f_res_slots, g_rs, blk_32, &mut a_rs, 4, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        tr_a[r] = a;
                        tr_b[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("12C residual T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_ra = median_f64(&mut tr_a);
            let us_rb = median_f64(&mut tr_b);
            let sp_r = us_ra / us_rb;
            println!(
                "  {:>11} | {:>4} | {:>10.2} | {:>12.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x | {d_res_r} B",
                "hc_residual",
                t,
                us_ra,
                us_rb,
                us_ra * 38.0 / 1000.0,
                us_rb * 38.0 / 1000.0,
                sp_r
            );
            tally.check(
                &format!(
                    "12C w85_hc_write_residual_bf16_slots T={t} BIT-EXACT: res={d_res_r}B, {sp_r:.2}x"
                ),
                d_res_r == 0,
            );
        }
    }
}

// ===========================================================================
// Suite 13: Wave 85 MoE Split-GU BF16 + Fast FWQ + Zero-Atomic BF16-Slot Down
// ===========================================================================

fn run_suite13_w85_moe(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 13: Wave 85 MoE Split-GU BF16 + Fast FWQ + Zero-Atomic BF16-Slot Down ==="
    );

    let f_b64 = match kernels.kernel("ferrite_w82_moe_build_groups_m64_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_build_groups_m64_fast: {e}"));
            return;
        }
    };
    let f_b128 = match kernels.kernel("ferrite_w83_moe_build_groups_m128_fast") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_build_groups_m128_fast: {e}"));
            return;
        }
    };
    let f_gu_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_gu_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_gu_m64: {e}"));
            return;
        }
    };
    let f_gu_m128 = match kernels.kernel("ferrite_w83_moe_dotrun_gu_m128") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_dotrun_gu_m128: {e}"));
            return;
        }
    };
    let f_fwq_old = match kernels.kernel("ferrite_moe_mid_fwht128_quant_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_moe_mid_fwht128_quant_i8: {e}"));
            return;
        }
    };
    let f_dn_m64 = match kernels.kernel("ferrite_w82_moe_dotrun_dn_m64") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w82_moe_dotrun_dn_m64: {e}"));
            return;
        }
    };
    let f_dn_m128 = match kernels.kernel("ferrite_w83_moe_dotrun_dn_m128") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w83_moe_dotrun_dn_m128: {e}"));
            return;
        }
    };
    let f_gu_m64_split = match kernels.kernel("ferrite_w84_moe_dotrun_gu_m64_split_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!(
                "load ferrite_w84_moe_dotrun_gu_m64_split_bf16: {e}"
            ));
            return;
        }
    };
    let f_gu_m128_split = match kernels.kernel("ferrite_w84_moe_dotrun_gu_m128_split_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!(
                "load ferrite_w84_moe_dotrun_gu_m128_split_bf16: {e}"
            ));
            return;
        }
    };
    let f_fwq_bf16 = match kernels.kernel("ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!(
                "load ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8: {e}"
            ));
            return;
        }
    };
    let f_dn_m64_bf16 = match kernels.kernel("ferrite_w85_moe_dotrun_dn_m64_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w85_moe_dotrun_dn_m64_bf16: {e}"));
            return;
        }
    };
    let f_dn_m128_bf16 = match kernels.kernel("ferrite_w85_moe_dotrun_dn_m128_bf16") {
        Ok(f) => f,
        Err(e) => {
            tally.fail(&format!("load ferrite_w85_moe_dotrun_dn_m128_bf16: {e}"));
            return;
        }
    };

    const K_DIM: usize = 2048;
    const INTER_DIM: usize = 512;
    const HIDDEN_DIM: usize = 2048;
    const GU_ROWS: usize = 2 * INTER_DIM;
    const TOP_K: usize = 8;
    const N_EXPERTS: usize = 256;
    const T_MAX: usize = 2048;
    const MAX_SLOTS: usize = T_MAX * TOP_K;

    const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2);
    const GU_SCALE_BYTES: usize = GU_ROWS * 4;
    const GU_EXP_STRIDE: usize = GU_CODE_BYTES + GU_SCALE_BYTES;

    const DN_CODE_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 2);
    const DN_SCALE_BYTES: usize = HIDDEN_DIM * 4;
    const DN_EXP_STRIDE: usize = DN_CODE_BYTES + DN_SCALE_BYTES;

    let gu_blob_bytes = N_EXPERTS * GU_EXP_STRIDE;
    let dn_blob_bytes = N_EXPERTS * DN_EXP_STRIDE;
    let max_g64_cap = exact_moe_max_groups_m64(T_MAX as u32) as usize;
    let max_g128_cap = exact_moe_max_groups_m128(T_MAX as u32) as usize;
    let max_g_cap = max_g64_cap.max(max_g128_cap);
    let max_m_cap = 128usize;

    let cap = align_up(
        T_MAX * K_DIM // x_i8
            + T_MAX * (K_DIM / 128) * 4 // x_scales
            + gu_blob_bytes
            + dn_blob_bytes
            + MAX_SLOTS * 4 // router_ids
            + MAX_SLOTS * 4 // router_weights
            + max_g_cap * (4 + 4 + max_m_cap * 4 * 3) // grp arrays
            + MAX_SLOTS * INTER_DIM * 4 // out_gu_f32 (old)
            + MAX_SLOTS * (2 * INTER_DIM) * 2 // out_gu_bf16 (w84)
            + 2 * (MAX_SLOTS * INTER_DIM) // mid_i8 x 2
            + 2 * (MAX_SLOTS * (INTER_DIM / 128) * 4) // mid_scales x 2
            + MAX_SLOTS * HIDDEN_DIM * 4 // out_dn_slots_f32 (old)
            + MAX_SLOTS * HIDDEN_DIM * 2 // out_slot_bf16 (w85)
            + 65_536,
        4096,
    );
    let mut buf = match VramBuffer::alloc(rt, cap) {
        Ok(b) => b,
        Err(e) => {
            tally.fail(&format!("Suite 13 VramBuffer::alloc ({cap} B): {e}"));
            return;
        }
    };
    let mut arena = BumpArena::new(&buf);
    let p_x = arena.take(T_MAX * K_DIM);
    let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);

    let p_gu_blob = arena.take(gu_blob_bytes);
    let p_gu_codes = p_gu_blob;
    let p_gu_scales = p_gu_blob + GU_CODE_BYTES as u64;

    let p_dn_blob = arena.take(dn_blob_bytes);
    let p_dn_codes = p_dn_blob;
    let p_dn_scales = p_dn_blob + DN_CODE_BYTES as u64;

    let p_rids = arena.take(MAX_SLOTS * 4);
    let p_rw = arena.take(MAX_SLOTS * 4);

    let p_gexp = arena.take(max_g_cap * 4);
    let p_gcnt = arena.take(max_g_cap * 4);
    let p_gtok = arena.take(max_g_cap * max_m_cap * 4);
    let p_gout = arena.take(max_g_cap * max_m_cap * 4);
    let p_gw = arena.take(max_g_cap * max_m_cap * 4);

    let p_out_gu_f32 = arena.take(MAX_SLOTS * INTER_DIM * 4);
    let p_out_gu_bf16 = arena.take(MAX_SLOTS * (2 * INTER_DIM) * 2);
    let p_mid_i8_old = arena.take(MAX_SLOTS * INTER_DIM);
    let p_mid_i8_w84 = arena.take(MAX_SLOTS * INTER_DIM);
    let p_mid_sc_old = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);
    let p_mid_sc_w84 = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);
    let p_out_dn_slots = arena.take(MAX_SLOTS * HIDDEN_DIM * 4);
    let p_out_dn_bf16 = arena.take(MAX_SLOTS * HIDDEN_DIM * 2);

    let x_host = synth_i8_sym(T_MAX * K_DIM, 0x1301);
    let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x1302, 0.004, 0.012);

    let fill_trellis_blob =
        |blob_bytes: usize, code_bytes: usize, n_rows: usize, exp_stride: usize, seed: u64| {
            let mut blob = vec![0u8; blob_bytes];
            let mut rng = Rng::new(seed);
            for e in 0..N_EXPERTS {
                let exp_slice = &mut blob[e * exp_stride..(e + 1) * exp_stride];
                let (code_slice, scale_bytes) = exp_slice.split_at_mut(code_bytes);
                let mut i = 0usize;
                while i + 8 <= code_slice.len() {
                    code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                    i += 8;
                }
                for r in 0..n_rows {
                    let sc = rng.next_f32_range(2.0e-3, 5.0e-3);
                    scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                }
            }
            blob
        };

    let gu_blob_host =
        fill_trellis_blob(gu_blob_bytes, GU_CODE_BYTES, GU_ROWS, GU_EXP_STRIDE, 0x1305);
    let dn_blob_host = fill_trellis_blob(
        dn_blob_bytes,
        DN_CODE_BYTES,
        HIDDEN_DIM,
        DN_EXP_STRIDE,
        0x1306,
    );

    if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
        .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
        .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
        .and_then(|_| htod_slice(rt, stream, p_dn_blob, &dn_blob_host))
        .and_then(|_| stream.synchronize())
    {
        buf.mark_faulted();
        stream.mark_faulted();
        tally.fail(&format!("Suite 13 upload: {e}"));
        return;
    }

    struct Row13 {
        t: usize,
        m_blk: usize,
        gu_old_us: f64,
        gu_split_us: f64,
        fwq_old_us: f64,
        fwq_bf16_us: f64,
        dn_old_us: f64,
        dn_bf16_us: f64,
    }
    let mut rows13: Vec<Row13> = Vec::new();

    for &t in &[256usize, 512usize, 1024usize, 2048usize] {
        let use_m128 = t >= 1024;
        let m_blk = if use_m128 { 128usize } else { 64usize };
        let n_slots = t * TOP_K;
        let max_g = if use_m128 {
            exact_moe_max_groups_m128(t as u32) as usize
        } else {
            exact_moe_max_groups_m64(t as u32) as usize
        };
        let (rids, rw, _) = make_skewed_router_fixture_6b(t, 0x1384_0000u64 + t as u64);

        let f_build = if use_m128 { f_b128 } else { f_b64 };
        let f_gu_old = if use_m128 { f_gu_m128 } else { f_gu_m64 };
        let f_gu_new = if use_m128 { f_gu_m128_split } else { f_gu_m64_split };
        let f_dn_old = if use_m128 { f_dn_m128 } else { f_dn_m64 };
        let f_dn_new = if use_m128 { f_dn_m128_bf16 } else { f_dn_m64_bf16 };

        let mut a_build = KernelArgs::new();
        a_build
            .push(p_rids)
            .push(p_rw)
            .push(p_gexp)
            .push(p_gcnt)
            .push(p_gtok)
            .push(p_gout)
            .push(p_gw)
            .push(t as u32)
            .push(max_g as u32);

        let mut a_gu_old = KernelArgs::new();
        a_gu_old
            .push(p_x)
            .push(p_xs)
            .push(p_gu_codes)
            .push(p_gu_scales)
            .push(0u64)
            .push(p_gexp)
            .push(p_gcnt)
            .push(p_gtok)
            .push(p_gout)
            .push(p_out_gu_f32)
            .push(K_DIM as u32)
            .push(INTER_DIM as u32)
            .push(GU_EXP_STRIDE as u64);

        let mut a_gu_new = KernelArgs::new();
        a_gu_new
            .push(p_x)
            .push(p_xs)
            .push(p_gu_codes)
            .push(p_gu_scales)
            .push(0u64)
            .push(p_gexp)
            .push(p_gcnt)
            .push(p_gtok)
            .push(p_gout)
            .push(p_out_gu_bf16)
            .push(K_DIM as u32)
            .push(INTER_DIM as u32)
            .push(GU_EXP_STRIDE as u64);

        let mut a_fwq_old = KernelArgs::new();
        a_fwq_old
            .push(p_out_gu_f32)
            .push(p_mid_i8_old)
            .push(p_mid_sc_old)
            .push(INTER_DIM as u32);

        let mut a_fwq_new = KernelArgs::new();
        a_fwq_new
            .push(p_out_gu_bf16)
            .push(p_mid_i8_w84)
            .push(p_mid_sc_w84)
            .push(INTER_DIM as u32);

        let mut a_dn_old = KernelArgs::new();
        a_dn_old
            .push(p_mid_i8_old)
            .push(p_mid_sc_old)
            .push(p_dn_codes)
            .push(p_dn_scales)
            .push(0u64)
            .push(p_gexp)
            .push(p_gcnt)
            .push(p_gout)
            .push(p_gtok)
            .push(p_gw)
            .push(p_out_dn_slots)
            .push(HIDDEN_DIM as u32)
            .push(INTER_DIM as u32)
            .push(DN_EXP_STRIDE as u64);

        let mut a_dn_new = KernelArgs::new();
        a_dn_new
            .push(p_mid_i8_w84)
            .push(p_mid_sc_w84)
            .push(p_dn_codes)
            .push(p_dn_scales)
            .push(0u64)
            .push(p_gexp)
            .push(p_gcnt)
            .push(p_gout)
            .push(p_gw)
            .push(p_out_dn_bf16)
            .push(HIDDEN_DIM as u32)
            .push(INTER_DIM as u32)
            .push(DN_EXP_STRIDE as u64);

        let blk_b = [256u32, 1, 1];
        let blk_m = [128u32, 1, 1];
        let g_gu_old = [((INTER_DIM + 63) / 64) as u32, max_g as u32, 1];
        let g_gu_new = [(2 * ((INTER_DIM + 63) / 64)) as u32, max_g as u32, 1];
        let g_fwq = [n_slots as u32, 1, 1];
        let g_dn = [((HIDDEN_DIM + 63) / 64) as u32, max_g as u32, 1];

        let run_res = htod_slice(rt, stream, p_rids, &rids)
            .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
            .and_then(|_| stream.synchronize())
            .and_then(|_| launch_kernel(f_build, [1, 1, 1], blk_b, 0, stream.handle(), &mut a_build))
            .and_then(|_| launch_kernel(f_gu_old, g_gu_old, blk_m, 0, stream.handle(), &mut a_gu_old))
            .and_then(|_| launch_kernel(f_fwq_old, g_fwq, blk_m, 0, stream.handle(), &mut a_fwq_old))
            .and_then(|_| launch_kernel(f_dn_old, g_dn, blk_m, 0, stream.handle(), &mut a_dn_old))
            .and_then(|_| launch_kernel(f_gu_new, g_gu_new, blk_m, 0, stream.handle(), &mut a_gu_new))
            .and_then(|_| launch_kernel(f_fwq_bf16, g_fwq, blk_m, 0, stream.handle(), &mut a_fwq_new))
            .and_then(|_| launch_kernel(f_dn_new, g_dn, blk_m, 0, stream.handle(), &mut a_dn_new))
            .and_then(|_| stream.synchronize());
        if let Err(e) = run_res {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 13 T={t} launch: {e}"));
            return;
        }

        let n_mid_grp = INTER_DIM / 128;
        let mid_i8_a = match dtoh_vec::<i8>(rt, stream, p_mid_i8_old, n_slots * INTER_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh mid_i8_old: {e}"));
                return;
            }
        };
        let mid_i8_b = match dtoh_vec::<i8>(rt, stream, p_mid_i8_w84, n_slots * INTER_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh mid_i8_w84: {e}"));
                return;
            }
        };
        let mid_sc_a = match dtoh_vec::<f32>(rt, stream, p_mid_sc_old, n_slots * n_mid_grp) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh mid_sc_old: {e}"));
                return;
            }
        };
        let mid_sc_b = match dtoh_vec::<f32>(rt, stream, p_mid_sc_w84, n_slots * n_mid_grp) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh mid_sc_w84: {e}"));
                return;
            }
        };
        let dn_slots_a = match dtoh_vec::<f32>(rt, stream, p_out_dn_slots, n_slots * HIDDEN_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh dn_slots: {e}"));
                return;
            }
        };
        let dn_slots_b = match dtoh_vec::<u16>(rt, stream, p_out_dn_bf16, n_slots * HIDDEN_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("Suite 13 T={t} dtoh out_slot_bf16: {e}"));
                return;
            }
        };

        // Verify intermediate dequantized mid (rel_l2 < 1.5e-2, nf == 0).
        let mut mid_err2 = 0.0f64;
        let mut mid_ref2 = 0.0f64;
        let mut mid_nf = 0usize;
        for slot in 0..n_slots {
            for g in 0..n_mid_grp {
                let sa = mid_sc_a[slot * n_mid_grp + g];
                let sb = mid_sc_b[slot * n_mid_grp + g];
                if !sa.is_finite() || !sb.is_finite() {
                    mid_nf += 1;
                    continue;
                }
                for c in 0..128 {
                    let idx = slot * INTER_DIM + g * 128 + c;
                    let va = (mid_i8_a[idx] as f32 * sa) as f64;
                    let vb = (mid_i8_b[idx] as f32 * sb) as f64;
                    let d = va - vb;
                    mid_err2 += d * d;
                    mid_ref2 += va * va;
                }
            }
        }
        let mid_rel_l2 = (mid_err2 / mid_ref2.max(1e-24)).sqrt();

        // Verify out_slot_bf16 vs dn_old f32 slots (rel_l2 < 1.5e-2, nf == 0).
        let mut out_err2 = 0.0f64;
        let mut out_ref2 = 0.0f64;
        let mut out_nf = 0usize;
        for (&ref_v, &cand_raw) in dn_slots_a.iter().zip(dn_slots_b.iter()) {
            let cand_v = bf16_to_f32(cand_raw);
            if !ref_v.is_finite() || !cand_v.is_finite() {
                out_nf += 1;
            } else {
                let diff = (ref_v as f64) - (cand_v as f64);
                out_err2 += diff * diff;
                out_ref2 += (ref_v as f64) * (ref_v as f64);
            }
        }
        let out_rel_l2 = (out_err2 / out_ref2.max(1e-24)).sqrt();

        tally.check(
            &format!(
                "13 MoE M={m_blk} T={t} mid_i8 dequant: rel_l2={mid_rel_l2:.3e}, nf={mid_nf}"
            ),
            mid_nf == 0 && mid_rel_l2 < 1.5e-2,
        );
        tally.check(
            &format!(
                "13 MoE M={m_blk} T={t} out_slot_bf16: rel_l2={out_rel_l2:.3e}, nf={out_nf}"
            ),
            out_nf == 0 && out_rel_l2 < 1.5e-2,
        );

        // Timing: gu_old vs gu_split, fwq_old vs fwq_bf16, dn_old vs dn_bf16
        let reps_m = 15usize;
        let reps_f = 30usize;
        let mut t_gu_o = [0.0f64; ROUNDS];
        let mut t_gu_n = [0.0f64; ROUNDS];
        let mut t_fw_o = [0.0f64; ROUNDS];
        let mut t_fw_n = [0.0f64; ROUNDS];
        let mut t_dn_o = [0.0f64; ROUNDS];
        let mut t_dn_n = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (go, gn) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_gu_old, g_gu_old, blk_m, &mut a_gu_old, 4, reps_m);
                let b = time_kernel_us(stream, f_gu_new, g_gu_new, blk_m, &mut a_gu_new, 4, reps_m);
                (a, b)
            } else {
                let b = time_kernel_us(stream, f_gu_new, g_gu_new, blk_m, &mut a_gu_new, 4, reps_m);
                let a = time_kernel_us(stream, f_gu_old, g_gu_old, blk_m, &mut a_gu_old, 4, reps_m);
                (a, b)
            };
            let (fo, fn_) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_fwq_old, g_fwq, blk_m, &mut a_fwq_old, 4, reps_f);
                let b = time_kernel_us(stream, f_fwq_bf16, g_fwq, blk_m, &mut a_fwq_new, 4, reps_f);
                (a, b)
            } else {
                let b = time_kernel_us(stream, f_fwq_bf16, g_fwq, blk_m, &mut a_fwq_new, 4, reps_f);
                let a = time_kernel_us(stream, f_fwq_old, g_fwq, blk_m, &mut a_fwq_old, 4, reps_f);
                (a, b)
            };
            let (do_, dn) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_dn_old, g_dn, blk_m, &mut a_dn_old, 4, reps_m);
                let b = time_kernel_us(stream, f_dn_new, g_dn, blk_m, &mut a_dn_new, 4, reps_m);
                (a, b)
            } else {
                let b = time_kernel_us(stream, f_dn_new, g_dn, blk_m, &mut a_dn_new, 4, reps_m);
                let a = time_kernel_us(stream, f_dn_old, g_dn, blk_m, &mut a_dn_old, 4, reps_m);
                (a, b)
            };
            match (go, gn, fo, fn_, do_, dn) {
                (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => {
                    t_gu_o[r] = a;
                    t_gu_n[r] = b;
                    t_fw_o[r] = c;
                    t_fw_n[r] = d;
                    t_dn_o[r] = e;
                    t_dn_n[r] = f;
                }
                (Err(e), _, _, _, _, _)
                | (_, Err(e), _, _, _, _)
                | (_, _, Err(e), _, _, _)
                | (_, _, _, Err(e), _, _)
                | (_, _, _, _, Err(e), _)
                | (_, _, _, _, _, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("Suite 13 T={t} timing: {e}"));
                    return;
                }
            }
        }
        rows13.push(Row13 {
            t,
            m_blk,
            gu_old_us: median_f64(&mut t_gu_o),
            gu_split_us: median_f64(&mut t_gu_n),
            fwq_old_us: median_f64(&mut t_fw_o),
            fwq_bf16_us: median_f64(&mut t_fw_n),
            dn_old_us: median_f64(&mut t_dn_o),
            dn_bf16_us: median_f64(&mut t_dn_n),
        });
    }

    println!(
        "\n--- Suite 13 Timing Table (Wave 85 MoE Split-GU BF16 + Fast FWQ + Zero-Atomic BF16-Slot Down) ---"
    );
    println!(
        "  {:>4} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "T",
        "M",
        "gu_old",
        "gu_split",
        "fwq_old",
        "fwq_bf16",
        "dn_old",
        "dn_bf16",
        "old x40",
        "w85 x40",
        "speedup"
    );
    for r in &rows13 {
        let old_tot = r.gu_old_us + r.fwq_old_us + r.dn_old_us;
        let new_tot = r.gu_split_us + r.fwq_bf16_us + r.dn_bf16_us;
        let sp = old_tot / new_tot;
        println!(
            "  {:>4} | {:>4} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>7.2}x",
            r.t,
            r.m_blk,
            r.gu_old_us,
            r.gu_split_us,
            r.fwq_old_us,
            r.fwq_bf16_us,
            r.dn_old_us,
            r.dn_bf16_us,
            old_tot * 40.0 / 1000.0,
            new_tot * 40.0 / 1000.0,
            sp
        );
    }
}

// ===========================================================================
// Suite 14: Wave 87 OutNorm-Elimination + LM-Head Argmax Fold + DFlash2 GQA-8
// ===========================================================================

fn cpu_hc_grouped_rmsnorm_scales(h_bf16: &[u16], t: usize, n: usize, hn: usize, eps: f32) -> Vec<f32> {
    let mut scales = vec![0.0f32; t * 4];
    for tok in 0..t {
        for b in 0..4 {
            let row = tok * hn + b * n;
            let mut acc = 0.0f64;
            for i in 0..n {
                let v = bf16_to_f32(h_bf16[row + i]) as f64;
                acc += v * v;
            }
            scales[tok * 4 + b] = (1.0f64 / (acc / (n as f64) + eps as f64).sqrt()) as f32;
        }
    }
    scales
}

fn cpu_lm_head_argmax(partial_logits: &[f32], partial_ids: &[i32], n_chunks: usize, t_total: usize) -> (Vec<f32>, Vec<i32>) {
    let mut out_logits = Vec::with_capacity(t_total);
    let mut out_ids = Vec::with_capacity(t_total);
    for t in 0..t_total {
        let row_l = &partial_logits[t * n_chunks..(t + 1) * n_chunks];
        let row_id = &partial_ids[t * n_chunks..(t + 1) * n_chunks];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = -1i32;
        for (&cand_v, &cand_id) in row_l.iter().zip(row_id.iter()) {
            if !cand_v.is_nan() && cand_id >= 0 {
                if best_id < 0 || cand_v > best_v || (cand_v == best_v && cand_id < best_id) {
                    best_v = cand_v;
                    best_id = cand_id;
                }
            }
        }
        out_logits.push(best_v);
        out_ids.push(best_id);
    }
    (out_logits, out_ids)
}

fn run_suite14_w87(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 14: Wave 87 OutNorm-Elimination + LM-Head Argmax Fold + DFlash2 GQA-8 ==="
    );
    let blk_256 = [256u32, 1, 1];
    let blk_32 = [32u32, 1, 1];

    // ---- 14A: OutNorm-Elimination Full FFN-Write + PF2-Bal + PF4 Pipeline ----
    {
        println!(
            "\n--- 14A: OutNorm-Elimination Full FFN-Write + PF2-Bal + PF4 Pipeline (T = 1024, 2048) ---"
        );
        let f_wr85 = match kernels.kernel("ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta: {e}"));
                return;
            }
        };
        let f_wr87 = match kernels.kernel("ferrite_w87_hc_write_bf16_slots_scale_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_write_bf16_slots_scale_1cta: {e}"));
                return;
            }
        };
        let f_prep = match kernels.kernel("ferrite_w85_hc_pf2_prep_fp8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_pf2_prep_fp8: {e}"));
                return;
            }
        };
        let f_dw85 = match kernels.kernel("ferrite_w85_hc_down_inj_pf2_bal") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_inj_pf2_bal: {e}"));
                return;
            }
        };
        let f_dw87 = match kernels.kernel("ferrite_w87_hc_down_inj_pf2_bal_nonorm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_down_inj_pf2_bal_nonorm: {e}"));
                return;
            }
        };
        let f_dw_red = match kernels.kernel("ferrite_w85_hc_down_reduce") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_reduce: {e}"));
                return;
            }
        };
        let f_up85 = match kernels.kernel("ferrite_w85_hc_up_mix_pf4_quant_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_up_mix_pf4_quant_i8: {e}"));
                return;
            }
        };
        let f_up87 = match kernels.kernel("ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const LR: usize = 256;
        const HC: usize = 4;
        const TOP_K: usize = 8;
        const T_MAX: usize = 2048;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;
        const INV_HC: f32 = 0.25;
        const DO_FWHT: i32 = 1;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * TOP_K * N * 2 // moe_slot_bf16
                + T_MAX * N * 4 // y_b_f32
                + T_MAX * 4 * 4 // inj_f32 (write gains)
                + HN * 2 // norm_w
                + T_MAX * HN * 2 // out_norm_bf16 (w85)
                + T_MAX * 4 * 4 // out_scales_f32 (w87)
                + LR * HN // w_down fp8
                + LR * (HN / 128) * 4 // ws_down
                + HC * HN * 2 // w_inj bf16
                + HN * LR // w_up fp8
                + HN * 4 * 4 // ws_up
                + LR * HN * 2 // w_down_plane_bf16
                + HN * LR * 2 // w_up_udec_bf16
                + 2 * (T_MAX * LR * 4) // out_z x 2
                + 2 * (T_MAX * HC * 4) // out_inj x 2
                + 2 * (T_MAX * N * 2) // out_x x 2
                + 2 * (T_MAX * N) // out_i8 x 2
                + 2 * (T_MAX * (N / 128) * 4) // out_scales x 2
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 14A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_85 = arena.take(T_MAX * HN * 2);
        let p_res_87 = arena.take(T_MAX * HN * 2);
        let p_moe_bf16 = arena.take(T_MAX * TOP_K * N * 2);
        let p_yb = arena.take(T_MAX * N * 4);
        let p_inj_w = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_norm_85 = arena.take(T_MAX * HN * 2);
        let p_sc_87 = arena.take(T_MAX * 4 * 4);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_w_down_bf16 = arena.take(LR * HN * 2);
        let p_w_up_bf16 = arena.take(HN * LR * 2);
        let p_z_85 = arena.take(T_MAX * LR * 4);
        let p_z_87 = arena.take(T_MAX * LR * 4);
        let p_inj_85 = arena.take(T_MAX * HC * 4);
        let p_inj_87 = arena.take(T_MAX * HC * 4);
        let p_ox_85 = arena.take(T_MAX * N * 2);
        let p_ox_87 = arena.take(T_MAX * N * 2);
        let p_oi8_85 = arena.take(T_MAX * N);
        let p_oi8_87 = arena.take(T_MAX * N);
        let p_osc_85 = arena.take(T_MAX * (N / 128) * 4);
        let p_osc_87 = arena.take(T_MAX * (N / 128) * 4);

        let res_init = synth_bf16(T_MAX * HN, 0x14A1, 1.0);
        let moe_bf16_host = synth_bf16(T_MAX * TOP_K * N, 0x14A2, 0.05);
        let yb_host = synth_f32(T_MAX * N, 0x14A3, -0.02, 0.02);
        let inj_w_host = synth_f32(T_MAX * 4, 0x14A4, 0.5, 1.5);
        let nw_host = synth_bf16(HN, 0x14A5, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x14A6);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x14A7, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x14A8, 0.25);
        let w_up_host = synth_e4m3(HN * LR, 0x14A9);
        let ws_up_host = synth_f32(HN * 4, 0x14AA, 0.005, 0.02);

        if let Err(e) = htod_slice(rt, stream, p_moe_bf16, &moe_bf16_host)
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb_host))
            .and_then(|_| htod_slice(rt, stream, p_inj_w, &inj_w_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 14A upload: {e}"));
            return;
        }

        let mut a_prep = KernelArgs::new();
        a_prep
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_w_down_bf16)
            .push(p_w_up_bf16)
            .push(HN as u32)
            .push(LR as u32);
        if let Err(e) = launch_kernel(f_prep, [256, 1, 1], blk_256, 0, stream.handle(), &mut a_prep)
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("14A w85_hc_pf2_prep_fp8 launch: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>2} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7}",
            "T",
            "ks",
            "wr85",
            "wr87",
            "dw85",
            "dw87",
            "up85",
            "up87",
            "tot85",
            "tot87",
            "x38 ms",
            "speedup"
        );

        for &(t, ks) in &[(1024usize, 4u32), (2048usize, 2u32)] {
            let live_before_part = rt.counters.live_bytes();
            let part_bytes = align_up((ks as usize) * t * (LR + 4) * 4, 4096);
            let mut part_buf = match VramBuffer::alloc(rt, part_bytes) {
                Ok(b) => b,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} part_f32 VramBuffer::alloc: {e}"));
                    return;
                }
            };
            let p_part = part_buf.ptr() as u64;

            let g_wr = [t as u32, 1, 1];
            let g_dw = [(t as u32).div_ceil(64), ks, 1];
            let g_red = [t as u32, 1, 1];
            let g_up = [(N / 128) as u32, (t as u32).div_ceil(32), 1];

            let mut a_wr85 = KernelArgs::new();
            a_wr85
                .push(p_res_85)
                .push(p_moe_bf16)
                .push(p_yb)
                .push(p_inj_w)
                .push(p_nw)
                .push(p_norm_85)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);

            let mut a_wr87 = KernelArgs::new();
            a_wr87
                .push(p_res_87)
                .push(p_moe_bf16)
                .push(p_yb)
                .push(p_inj_w)
                .push(p_sc_87)
                .push(EPS)
                .push(N as u32)
                .push(HN as u32)
                .push(TOP_K as u32);

            let mut a_dw85 = KernelArgs::new();
            a_dw85
                .push(p_norm_85)
                .push(p_w_down_bf16)
                .push(p_w_inj)
                .push(p_part)
                .push(p_z_85)
                .push(p_inj_85)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);

            let mut a_red85 = KernelArgs::new();
            a_red85
                .push(p_part)
                .push(p_z_85)
                .push(p_inj_85)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);

            let mut a_up85 = KernelArgs::new();
            a_up85
                .push(p_norm_85)
                .push(p_z_85)
                .push(p_w_up_bf16)
                .push(p_ox_85)
                .push(p_oi8_85)
                .push(p_osc_85)
                .push(INV_HC)
                .push(DO_FWHT)
                .push(N as u32)
                .push(HN as u32)
                .push(LR as u32)
                .push(t as u32);

            let mut a_dw87 = KernelArgs::new();
            a_dw87
                .push(p_res_87)
                .push(p_sc_87)
                .push(p_nw)
                .push(p_w_down_bf16)
                .push(p_w_inj)
                .push(p_part)
                .push(p_z_87)
                .push(p_inj_87)
                .push(WADD)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);

            let mut a_red87 = KernelArgs::new();
            a_red87
                .push(p_part)
                .push(p_z_87)
                .push(p_inj_87)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks);

            let mut a_up87 = KernelArgs::new();
            a_up87
                .push(p_res_87)
                .push(p_sc_87)
                .push(p_nw)
                .push(p_z_87)
                .push(p_w_up_bf16)
                .push(p_ox_87)
                .push(p_oi8_87)
                .push(p_osc_87)
                .push(WADD)
                .push(INV_HC)
                .push(DO_FWHT)
                .push(N as u32)
                .push(HN as u32)
                .push(LR as u32)
                .push(t as u32);

            if let Err(e) = htod_slice(rt, stream, p_res_85, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_87, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_wr85, g_wr, blk_256, 0, stream.handle(), &mut a_wr85))
                .and_then(|_| launch_kernel(f_dw85, g_dw, blk_256, 0, stream.handle(), &mut a_dw85))
                .and_then(|_| launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red85))
                .and_then(|_| launch_kernel(f_up85, g_up, blk_256, 0, stream.handle(), &mut a_up85))
                .and_then(|_| launch_kernel(f_wr87, g_wr, blk_256, 0, stream.handle(), &mut a_wr87))
                .and_then(|_| launch_kernel(f_dw87, g_dw, blk_256, 0, stream.handle(), &mut a_dw87))
                .and_then(|_| launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red87))
                .and_then(|_| launch_kernel(f_up87, g_up, blk_256, 0, stream.handle(), &mut a_up87))
                .and_then(|_| stream.synchronize())
            {
                part_buf.mark_faulted();
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("14A T={t} launch: {e}"));
                return;
            }

            let res_a = match dtoh_vec::<u16>(rt, stream, p_res_85, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh res_85: {e}"));
                    return;
                }
            };
            let res_b = match dtoh_vec::<u16>(rt, stream, p_res_87, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh res_87: {e}"));
                    return;
                }
            };
            let z_a = match dtoh_vec::<f32>(rt, stream, p_z_85, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh z_85: {e}"));
                    return;
                }
            };
            let z_b = match dtoh_vec::<f32>(rt, stream, p_z_87, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh z_87: {e}"));
                    return;
                }
            };
            let inj_a = match dtoh_vec::<f32>(rt, stream, p_inj_85, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh inj_85: {e}"));
                    return;
                }
            };
            let inj_b = match dtoh_vec::<f32>(rt, stream, p_inj_87, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh inj_87: {e}"));
                    return;
                }
            };
            let ox_a = match dtoh_vec::<u16>(rt, stream, p_ox_85, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh ox_85: {e}"));
                    return;
                }
            };
            let ox_b = match dtoh_vec::<u16>(rt, stream, p_ox_87, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh ox_87: {e}"));
                    return;
                }
            };
            let oi8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_85, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh oi8_85: {e}"));
                    return;
                }
            };
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_87, t * N) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh oi8_87: {e}"));
                    return;
                }
            };
            let osc_a = match dtoh_vec::<f32>(rt, stream, p_osc_85, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh osc_85: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_87, t * (N / 128)) {
                Ok(v) => v,
                Err(e) => {
                    part_buf.mark_faulted();
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14A T={t} dtoh osc_87: {e}"));
                    return;
                }
            };

            let d_res = diff_bytes_u16(&res_a, &res_b);
            let mut nf = 0usize;
            let mut max_abs_z = 0.0f32;
            for (&a, &b) in z_a.iter().zip(z_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_z = max_abs_z.max((a - b).abs());
                }
            }
            let mut max_abs_inj = 0.0f32;
            for (&a, &b) in inj_a.iter().zip(inj_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_inj = max_abs_inj.max((a - b).abs());
                }
            }
            let mut x_max_ulp = 0i32;
            let mut x_bad_tol = 0usize;
            for (&ra, &rb) in ox_a.iter().zip(ox_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    let ulp = bf16_ulp_diff(ra, rb);
                    x_max_ulp = x_max_ulp.max(ulp);
                    if ulp > 1 && (fa - fb).abs() > 1e-4 {
                        x_bad_tol += 1;
                    }
                }
            }
            let mut max_i8_diff = 0i32;
            for (&a, &b) in oi8_a.iter().zip(oi8_b.iter()) {
                max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
            }
            let mut max_sc_rel = 0.0f32;
            for (&sa, &sb) in osc_a.iter().zip(osc_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                }
            }

            let reps = 25usize;
            let mut t_wr85 = [0.0f64; ROUNDS];
            let mut t_wr87 = [0.0f64; ROUNDS];
            let mut t_dw85 = [0.0f64; ROUNDS];
            let mut t_dw87 = [0.0f64; ROUNDS];
            let mut t_up85 = [0.0f64; ROUNDS];
            let mut t_up87 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (w85, w87) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_wr85, g_wr, blk_256, &mut a_wr85, 4, reps);
                    let b = time_kernel_us(stream, f_wr87, g_wr, blk_256, &mut a_wr87, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_wr87, g_wr, blk_256, &mut a_wr87, 4, reps);
                    let a = time_kernel_us(stream, f_wr85, g_wr, blk_256, &mut a_wr85, 4, reps);
                    (a, b)
                };
                let (d85, d87) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw85, g_dw, blk_256, 0, stream.handle(), &mut a_dw85)?;
                        launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red85)
                    });
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw87, g_dw, blk_256, 0, stream.handle(), &mut a_dw87)?;
                        launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red87)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw87, g_dw, blk_256, 0, stream.handle(), &mut a_dw87)?;
                        launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red87)
                    });
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw85, g_dw, blk_256, 0, stream.handle(), &mut a_dw85)?;
                        launch_kernel(f_dw_red, g_red, blk_256, 0, stream.handle(), &mut a_red85)
                    });
                    (a, b)
                };
                let (u85, u87) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_up85, g_up, blk_256, &mut a_up85, 4, reps);
                    let b = time_kernel_us(stream, f_up87, g_up, blk_256, &mut a_up87, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_up87, g_up, blk_256, &mut a_up87, 4, reps);
                    let a = time_kernel_us(stream, f_up85, g_up, blk_256, &mut a_up85, 4, reps);
                    (a, b)
                };
                match (w85, w87, d85, d87, u85, u87) {
                    (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => {
                        t_wr85[r] = a;
                        t_wr87[r] = b;
                        t_dw85[r] = c;
                        t_dw87[r] = d;
                        t_up85[r] = e;
                        t_up87[r] = f;
                    }
                    (Err(e), _, _, _, _, _)
                    | (_, Err(e), _, _, _, _)
                    | (_, _, Err(e), _, _, _)
                    | (_, _, _, Err(e), _, _)
                    | (_, _, _, _, Err(e), _)
                    | (_, _, _, _, _, Err(e)) => {
                        part_buf.mark_faulted();
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14A T={t} timing: {e}"));
                        return;
                    }
                }
            }

            let wr85 = median_f64(&mut t_wr85);
            let wr87 = median_f64(&mut t_wr87);
            let dw85 = median_f64(&mut t_dw85);
            let dw87 = median_f64(&mut t_dw87);
            let up85 = median_f64(&mut t_up85);
            let up87 = median_f64(&mut t_up87);
            let tot85 = wr85 + dw85 + up85;
            let tot87 = wr87 + dw87 + up87;
            let x38_ms = tot87 * 38.0 / 1000.0;
            let sp = tot85 / tot87;

            println!(
                "  {:>4} | {:>2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>8.2} | {:>8.2} | {:>5.2} ms | {:>6.2}x",
                t, ks, wr85, wr87, dw85, dw87, up85, up87, tot85, tot87, x38_ms, sp
            );
            tally.check(
                &format!(
                    "14A w87_outnorm_elim T={t} ks={ks}: res={d_res}B, max_z={max_abs_z:.2e}, max_inj={max_abs_inj:.2e}, x_bad={x_bad_tol}(ulp={x_max_ulp}), i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, nf={nf}, {sp:.2}x"
                ),
                d_res == 0
                    && nf == 0
                    && max_abs_z <= 1e-4
                    && max_abs_inj <= 1e-4
                    && x_bad_tol == 0
                    && max_i8_diff <= 1
                    && max_sc_rel <= 1e-3,
            );

            drop(part_buf);
            let live_after_part = rt.counters.live_bytes();
            tally.check(
                &format!(
                    "14A part_f32 scratch freed T={t} (before={live_before_part}, after={live_after_part})"
                ),
                live_after_part == live_before_part,
            );
        }
    }

    // ---- 14B: Attn Scale-Write & Standalone Scale-Only RMSNorm ----
    {
        println!(
            "\n--- 14B: Attn Scale-Write & Standalone Scale-Only RMSNorm (T = 1024, 2048) ---"
        );
        let f_attn_base = match kernels.kernel("ferrite_hc_write_and_grouped_rmsnorm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_write_and_grouped_rmsnorm: {e}"));
                return;
            }
        };
        let f_attn_w87 = match kernels.kernel("ferrite_w87_hc_write_attn_scale_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_write_attn_scale_1cta: {e}"));
                return;
            }
        };
        let f_rms_base = match kernels.kernel("ferrite_hc_grouped_rmsnorm_f32") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_hc_grouped_rmsnorm_f32: {e}"));
                return;
            }
        };
        let f_rms_w87 = match kernels.kernel("ferrite_w87_hc_grouped_rmsnorm_scale_only") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_grouped_rmsnorm_scale_only: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const T_MAX: usize = 2048;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * N * 2 // y_bf16
                + T_MAX * 4 * 4 // inj_f32
                + HN * 2 // norm_w
                + T_MAX * HN * 2 // out_norm
                + 2 * (T_MAX * 4 * 4) // out_scales x 2
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 14B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_a = arena.take(T_MAX * HN * 2);
        let p_res_b = arena.take(T_MAX * HN * 2);
        let p_y_bf16 = arena.take(T_MAX * N * 2);
        let p_inj = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_out_norm = arena.take(T_MAX * HN * 2);
        let p_sc_attn = arena.take(T_MAX * 4 * 4);
        let p_sc_only = arena.take(T_MAX * 4 * 4);

        let res_init = synth_bf16(T_MAX * HN, 0x14B1, 1.0);
        let y_bf16_host = synth_bf16(T_MAX * N, 0x14B2, 0.25);
        let inj_host = synth_f32(T_MAX * 4, 0x14B3, 0.5, 1.5);
        let nw_host = synth_bf16(HN, 0x14B4, 0.5);

        if let Err(e) = htod_slice(rt, stream, p_y_bf16, &y_bf16_host)
            .and_then(|_| htod_slice(rt, stream, p_inj, &inj_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 14B upload: {e}"));
            return;
        }

        println!(
            "  {:>16} | {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>24}",
            "kernel", "T", "base(us)", "w87(us)", "base x40", "w87 x40", "speedup", "parity"
        );

        for &t in &[1024usize, 2048usize] {
            let g_4cta = [4u32, t as u32, 1];
            let g_1cta = [t as u32, 1, 1];

            let mut a_attn_base = KernelArgs::new();
            a_attn_base
                .push(p_res_a)
                .push(p_y_bf16)
                .push(p_inj)
                .push(p_nw)
                .push(p_out_norm)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32);

            let mut a_attn_w87 = KernelArgs::new();
            a_attn_w87
                .push(p_res_b)
                .push(p_y_bf16)
                .push(p_inj)
                .push(p_sc_attn)
                .push(EPS)
                .push(N as u32)
                .push(HN as u32);

            let mut a_rms_base = KernelArgs::new();
            a_rms_base
                .push(p_res_b)
                .push(p_nw)
                .push(p_out_norm)
                .push(EPS)
                .push(WADD)
                .push(N as u32)
                .push(HN as u32);

            let mut a_rms_w87 = KernelArgs::new();
            a_rms_w87
                .push(p_res_b)
                .push(p_sc_only)
                .push(EPS)
                .push(N as u32)
                .push(HN as u32);

            if let Err(e) = htod_slice(rt, stream, p_res_a, &res_init[..t * HN])
                .and_then(|_| htod_slice(rt, stream, p_res_b, &res_init[..t * HN]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_attn_base, g_4cta, blk_256, 0, stream.handle(), &mut a_attn_base))
                .and_then(|_| launch_kernel(f_attn_w87, g_1cta, blk_256, 0, stream.handle(), &mut a_attn_w87))
                .and_then(|_| launch_kernel(f_rms_base, g_4cta, blk_256, 0, stream.handle(), &mut a_rms_base))
                .and_then(|_| launch_kernel(f_rms_w87, g_1cta, blk_256, 0, stream.handle(), &mut a_rms_w87))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("14B T={t} launch: {e}"));
                return;
            }

            let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14B T={t} dtoh res_a: {e}"));
                    return;
                }
            };
            let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14B T={t} dtoh res_b: {e}"));
                    return;
                }
            };
            let sc_attn = match dtoh_vec::<f32>(rt, stream, p_sc_attn, t * 4) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14B T={t} dtoh sc_attn: {e}"));
                    return;
                }
            };
            let sc_only = match dtoh_vec::<f32>(rt, stream, p_sc_only, t * 4) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14B T={t} dtoh sc_only: {e}"));
                    return;
                }
            };

            let d_res = diff_bytes_u16(&res_a, &res_b);
            let sc_cpu = cpu_hc_grouped_rmsnorm_scales(&res_b, t, N, HN, EPS);
            let mut max_sc_attn = 0.0f32;
            let mut nf_attn = 0usize;
            for (&g, &c) in sc_attn.iter().zip(sc_cpu.iter()) {
                if !g.is_finite() || !c.is_finite() {
                    nf_attn += 1;
                } else {
                    max_sc_attn = max_sc_attn.max((g - c).abs());
                }
            }
            let mut max_sc_only = 0.0f32;
            let mut nf_only = 0usize;
            for (&g, &c) in sc_only.iter().zip(sc_cpu.iter()) {
                if !g.is_finite() || !c.is_finite() {
                    nf_only += 1;
                } else {
                    max_sc_only = max_sc_only.max((g - c).abs());
                }
            }

            let reps = 25usize;
            let mut t_ab = [0.0f64; ROUNDS];
            let mut t_aw = [0.0f64; ROUNDS];
            let mut t_rb = [0.0f64; ROUNDS];
            let mut t_rw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ab, aw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_attn_base, g_4cta, blk_256, &mut a_attn_base, 4, reps);
                    let b = time_kernel_us(stream, f_attn_w87, g_1cta, blk_256, &mut a_attn_w87, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_attn_w87, g_1cta, blk_256, &mut a_attn_w87, 4, reps);
                    let a = time_kernel_us(stream, f_attn_base, g_4cta, blk_256, &mut a_attn_base, 4, reps);
                    (a, b)
                };
                let (rb, rw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_rms_base, g_4cta, blk_256, &mut a_rms_base, 4, reps);
                    let b = time_kernel_us(stream, f_rms_w87, g_1cta, blk_256, &mut a_rms_w87, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_rms_w87, g_1cta, blk_256, &mut a_rms_w87, 4, reps);
                    let a = time_kernel_us(stream, f_rms_base, g_4cta, blk_256, &mut a_rms_base, 4, reps);
                    (a, b)
                };
                match (ab, aw, rb, rw) {
                    (Ok(a), Ok(b), Ok(c), Ok(d)) => {
                        t_ab[r] = a;
                        t_aw[r] = b;
                        t_rb[r] = c;
                        t_rw[r] = d;
                    }
                    (Err(e), _, _, _)
                    | (_, Err(e), _, _)
                    | (_, _, Err(e), _)
                    | (_, _, _, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14B T={t} timing: {e}"));
                        return;
                    }
                }
            }

            let ab_us = median_f64(&mut t_ab);
            let aw_us = median_f64(&mut t_aw);
            let sp_a = ab_us / aw_us;
            println!(
                "  {:>16} | {:>4} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2}x | res={d_res}B sc_err={max_sc_attn:.2e}",
                "write_attn_scale", t, ab_us, aw_us, ab_us * 40.0 / 1000.0, aw_us * 40.0 / 1000.0, sp_a
            );
            tally.check(
                &format!(
                    "14B w87_hc_write_attn_scale_1cta T={t}: res={d_res}B, sc_err={max_sc_attn:.2e}, nf={nf_attn}, {sp_a:.2}x"
                ),
                d_res == 0 && nf_attn == 0 && max_sc_attn < 1e-6,
            );

            let rb_us = median_f64(&mut t_rb);
            let rw_us = median_f64(&mut t_rw);
            let sp_r = rb_us / rw_us;
            println!(
                "  {:>16} | {:>4} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2}x | sc_err={max_sc_only:.2e}",
                "rmsnorm_scale", t, rb_us, rw_us, rb_us * 40.0 / 1000.0, rw_us * 40.0 / 1000.0, sp_r
            );
            tally.check(
                &format!(
                    "14B w87_hc_grouped_rmsnorm_scale_only T={t}: sc_err={max_sc_only:.2e}, nf={nf_only}, {sp_r:.2}x"
                ),
                nf_only == 0 && max_sc_only < 1e-6,
            );
        }
    }

    // ---- 14C: On-GPU LM-Head Argmax Fold ----
    {
        println!(
            "\n--- 14C: On-GPU LM-Head Argmax Fold (ferrite_w87_lm_head_reduce_argmax, n_chunks = 7753) ---"
        );
        let f_argmax = match kernels.kernel("ferrite_w87_lm_head_reduce_argmax") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_lm_head_reduce_argmax: {e}"));
                return;
            }
        };

        const N_CHUNKS: usize = 7753;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * N_CHUNKS * 4 // partial_logits
                + T_MAX * N_CHUNKS * 4 // partial_ids
                + T_MAX * 4 // out_logits
                + T_MAX * 4 // out_ids
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 14C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_part_l = arena.take(T_MAX * N_CHUNKS * 4);
        let p_part_id = arena.take(T_MAX * N_CHUNKS * 4);
        let p_out_l = arena.take(T_MAX * 4);
        let p_out_id = arena.take(T_MAX * 4);

        let build_fixture = |t_total: usize, all_invalid: bool, seed: u64| -> (Vec<f32>, Vec<i32>) {
            let mut rng = Rng::new(seed);
            let mut logits = vec![0.0f32; t_total * N_CHUNKS];
            let mut ids = vec![0i32; t_total * N_CHUNKS];
            for row in 0..t_total {
                let off = row * N_CHUNKS;
                for c in 0..N_CHUNKS {
                    if all_invalid || (t_total == 8 && row == 5) {
                        if c % 2 == 0 {
                            logits[off + c] = f32::NAN;
                            ids[off + c] = (c * 32) as i32;
                        } else {
                            logits[off + c] = 50.0;
                            ids[off + c] = -1;
                        }
                    } else {
                        logits[off + c] = rng.next_f32_range(-12.0, 12.0);
                        ids[off + c] = (c as i32) * 32 + ((rng.next_u32() % 31) as i32);
                    }
                }
                if all_invalid || (t_total == 8 && row == 5) {
                    continue;
                }
                // Inject NaN chunks with valid IDs & -1 IDs with huge logits
                for &nc in &[17usize, 256, 4097, 7752] {
                    logits[off + nc] = f32::NAN;
                    ids[off + nc] = nc as i32;
                }
                for &ic in &[5usize, 300, 4000, 7001] {
                    logits[off + ic] = 999.0;
                    ids[off + ic] = -1;
                }
                // Inject explicit ties across different edge patterns
                if t_total == 1 || row == 0 {
                    // Cross-warp tie where higher chunk index has lower vocab ID -> lower ID wins
                    logits[off + 100] = 25.5;
                    ids[off + 100] = 80_000;
                    logits[off + 5000] = 25.5;
                    ids[off + 5000] = 12_345;
                } else if row == 1 {
                    // Same-thread stride-256 tie (tid = 13)
                    logits[off + 13] = 31.25;
                    ids[off + 13] = 77_777;
                    logits[off + 13 + 256] = 31.25;
                    ids[off + 13 + 256] = 44_444;
                } else if row == 2 {
                    // Tie with lower chunk having lower ID
                    logits[off + 3] = 19.75;
                    ids[off + 3] = 101;
                    logits[off + 7750] = 19.75;
                    ids[off + 7750] = 202_000;
                } else if row == 3 {
                    // All remaining valid entries strictly negative
                    for c in 0..N_CHUNKS {
                        if ids[off + c] >= 0 && !logits[off + c].is_nan() {
                            logits[off + c] = -10.0 - (c % 97) as f32 * 0.125;
                        }
                    }
                    logits[off + 6123] = -3.25;
                    ids[off + 6123] = 196_000;
                } else if row == 4 {
                    // Single valid entry at final tail chunk 7752
                    for c in 0..N_CHUNKS {
                        logits[off + c] = if c % 2 == 0 { f32::NAN } else { 100.0 };
                        ids[off + c] = if c % 2 == 0 { c as i32 } else { -1 };
                    }
                    logits[off + 7752] = -0.5;
                    ids[off + 7752] = 248_000;
                } else if row == 6 {
                    // Signed zero tie: -0.0 == +0.0, lower ID wins
                    for c in 0..N_CHUNKS {
                        if ids[off + c] >= 0 && !logits[off + c].is_nan() {
                            logits[off + c] = -5.0;
                        }
                    }
                    logits[off + 64] = -0.0;
                    ids[off + 64] = 900;
                    logits[off + 512] = 0.0;
                    ids[off + 512] = 450;
                }
            }
            (logits, ids)
        };

        let cases_14c = [
            (1usize, false, "T=1 tie+nan+neg1", 0x14C1u64),
            (1usize, true, "T=1 all_invalid", 0x14C2u64),
            (8usize, false, "T=8 mixed_edges", 0x14C3u64),
        ];
        for &(t_total, all_invalid, label, seed) in &cases_14c {
            let (part_l, part_id) = build_fixture(t_total, all_invalid, seed);
            let (cpu_l, cpu_id) = cpu_lm_head_argmax(&part_l, &part_id, N_CHUNKS, t_total);

            if let Err(e) = htod_slice(rt, stream, p_part_l, &part_l)
                .and_then(|_| htod_slice(rt, stream, p_part_id, &part_id))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("14C {label} upload: {e}"));
                return;
            }

            let g_arg = [t_total as u32, 1, 1];
            let mut a_arg = KernelArgs::new();
            a_arg
                .push(p_part_l)
                .push(p_part_id)
                .push(p_out_l)
                .push(p_out_id)
                .push(N_CHUNKS as u32)
                .push(t_total as u32);

            if let Err(e) = launch_kernel(f_argmax, g_arg, blk_256, 0, stream.handle(), &mut a_arg)
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("14C {label} launch: {e}"));
                return;
            }

            let gpu_l = match dtoh_vec::<f32>(rt, stream, p_out_l, t_total) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14C {label} dtoh out_logits: {e}"));
                    return;
                }
            };
            let gpu_id = match dtoh_vec::<i32>(rt, stream, p_out_id, t_total) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14C {label} dtoh out_ids: {e}"));
                    return;
                }
            };

            let id_diffs = gpu_id
                .iter()
                .zip(cpu_id.iter())
                .filter(|(g, c)| g != c)
                .count();
            let logit_diffs = diff_bytes_f32(&gpu_l, &cpu_l);

            let mut t_us = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                match time_kernel_us(stream, f_argmax, g_arg, blk_256, &mut a_arg, 4, 50) {
                    Ok(us) => t_us[r] = us,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14C {label} timing: {e}"));
                        return;
                    }
                }
            }
            let us = median_f64(&mut t_us);
            println!("  {label:>18}: id_diffs={id_diffs}, logit_diffs={logit_diffs}B, time={us:.2} us");
            tally.check(
                &format!("14C w87_lm_head_reduce_argmax {label}: id_diffs={id_diffs}, logit_diffs={logit_diffs}B, {us:.2}us"),
                id_diffs == 0 && logit_diffs == 0,
            );
        }
    }

    // ---- 14D: DFlash2 GQA-8 Shared-KV Cross-Self Attention ----
    {
        println!(
            "\n--- 14D: DFlash2 GQA-8 Shared-KV Cross-Self Attention (n_block=8, n_q=16, n_kv=2, h=128) ---"
        );
        let f_base = match kernels.kernel("ferrite_dflash_cross_self_attn_h128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dflash_cross_self_attn_h128: {e}"));
                return;
            }
        };
        let f_gqa8 = match kernels.kernel("ferrite_w87_dflash_cross_self_attn_gqa8_h128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_dflash_cross_self_attn_gqa8_h128: {e}"));
                return;
            }
        };

        const N_BLOCK: usize = 8;
        const N_Q: usize = 16;
        const N_KV: usize = 2;
        const HEAD_DIM: usize = 128;
        const MAX_CTX: usize = 2048;
        let scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();

        let cap = align_up(
            N_BLOCK * N_Q * HEAD_DIM * 2 // q
                + (MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2 // kc
                + (MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2 // vc
                + 2 * (N_BLOCK * N_Q * HEAD_DIM * 2) // out_bf16 x 2
                + 2 * (N_BLOCK * N_Q * HEAD_DIM) // out_i8 x 2
                + 2 * (N_BLOCK * N_Q * 4) // out_scales x 2
                + 2 * 16 // desc x 2 ([u64; 2])
                + 64 // n_ctx_p
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 14D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_kc = arena.take((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2);
        let p_vc = arena.take((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2);
        let p_out_bf16_a = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_out_bf16_b = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_ai8_a = arena.take(N_BLOCK * N_Q * HEAD_DIM);
        let p_ai8_b = arena.take(N_BLOCK * N_Q * HEAD_DIM);
        let p_as_a = arena.take(N_BLOCK * N_Q * 4);
        let p_as_b = arena.take(N_BLOCK * N_Q * 4);
        let p_desc_a = arena.take(16);
        let p_desc_b = arena.take(16);
        let p_n_ctx = arena.take(64);

        let q_host = synth_bf16(N_BLOCK * N_Q * HEAD_DIM, 0x14D1, 1.0);
        let kc_host = synth_bf16((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM, 0x14D2, 1.0);
        let vc_host = synth_bf16((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM, 0x14D3, 0.5);
        let desc_a = [p_ai8_a, p_as_a];
        let desc_b = [p_ai8_b, p_as_b];

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_kc, &kc_host))
            .and_then(|_| htod_slice(rt, stream, p_vc, &vc_host))
            .and_then(|_| htod_slice(rt, stream, p_desc_a, &desc_a))
            .and_then(|_| htod_slice(rt, stream, p_desc_b, &desc_b))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 14D upload: {e}"));
            return;
        }

        println!(
            "  {:>7} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>28}",
            "ctx_len", "mode", "base(us)", "gqa8(us)", "base x5", "gqa8 x5", "speedup", "parity"
        );

        let g_base = [N_Q as u32, N_BLOCK as u32, 1];
        let g_gqa8 = [N_KV as u32, N_BLOCK as u32, 1];

        for &ctx_len in &[0usize, 256usize, 2048usize] {
            if let Err(e) = htod_slice(rt, stream, p_n_ctx, &[ctx_len as u32])
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("14D ctx={ctx_len} upload n_ctx: {e}"));
                return;
            }

            // Mode 1: standard BF16 output
            {
                let mut a_b = KernelArgs::new();
                a_b.push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_out_bf16_a)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(N_BLOCK as u32)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                let mut a_g = KernelArgs::new();
                a_g.push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_out_bf16_b)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(N_BLOCK as u32)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                if let Err(e) = launch_kernel(f_base, g_base, blk_32, 0, stream.handle(), &mut a_b)
                    .and_then(|_| launch_kernel(f_gqa8, g_gqa8, blk_256, 0, stream.handle(), &mut a_g))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14D ctx={ctx_len} bf16 launch: {e}"));
                    return;
                }

                let out_a = match dtoh_vec::<u16>(rt, stream, p_out_bf16_a, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh out_bf16_a: {e}"));
                        return;
                    }
                };
                let out_b = match dtoh_vec::<u16>(rt, stream, p_out_bf16_b, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh out_bf16_b: {e}"));
                        return;
                    }
                };

                let mut max_abs = 0.0f32;
                let mut nf = 0usize;
                for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((fa - fb).abs());
                    }
                }

                let reps = 25usize;
                let mut t_b = [0.0f64; ROUNDS];
                let mut t_g = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (rb, rg) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_base, g_base, blk_32, &mut a_b, 4, reps);
                        let b = time_kernel_us(stream, f_gqa8, g_gqa8, blk_256, &mut a_g, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_gqa8, g_gqa8, blk_256, &mut a_g, 4, reps);
                        let a = time_kernel_us(stream, f_base, g_base, blk_32, &mut a_b, 4, reps);
                        (a, b)
                    };
                    match (rb, rg) {
                        (Ok(a), Ok(b)) => {
                            t_b[r] = a;
                            t_g[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("14D ctx={ctx_len} bf16 timing: {e}"));
                            return;
                        }
                    }
                }
                let b_us = median_f64(&mut t_b);
                let g_us = median_f64(&mut t_g);
                let sp = b_us / g_us;
                println!(
                    "  {:>7} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, nf={nf}",
                    ctx_len, "bf16", b_us, g_us, b_us * 5.0, g_us * 5.0, sp
                );
                tally.check(
                    &format!("14D dflash_gqa8 ctx={ctx_len} bf16: max_abs={max_abs:.2e}, nf={nf}, {sp:.2}x"),
                    nf == 0 && max_abs <= 2e-3,
                );
            }

            // Mode 2: fused FWHT-128 + i8 quant (`n_block | 0x8000_0000`)
            {
                let n_block_fused = (N_BLOCK as u32) | 0x8000_0000u32;
                let mut a_b = KernelArgs::new();
                a_b.push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_desc_a)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(n_block_fused)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                let mut a_g = KernelArgs::new();
                a_g.push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_desc_b)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(n_block_fused)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                if let Err(e) = launch_kernel(f_base, g_base, blk_32, 0, stream.handle(), &mut a_b)
                    .and_then(|_| launch_kernel(f_gqa8, g_gqa8, blk_256, 0, stream.handle(), &mut a_g))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("14D ctx={ctx_len} fwht_i8 launch: {e}"));
                    return;
                }

                let i8_a = match dtoh_vec::<i8>(rt, stream, p_ai8_a, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh ai8_a: {e}"));
                        return;
                    }
                };
                let i8_b = match dtoh_vec::<i8>(rt, stream, p_ai8_b, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh ai8_b: {e}"));
                        return;
                    }
                };
                let sc_a = match dtoh_vec::<f32>(rt, stream, p_as_a, N_BLOCK * N_Q) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh as_a: {e}"));
                        return;
                    }
                };
                let sc_b = match dtoh_vec::<f32>(rt, stream, p_as_b, N_BLOCK * N_Q) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("14D ctx={ctx_len} dtoh as_b: {e}"));
                        return;
                    }
                };

                let mut max_i8_diff = 0i32;
                for (&a, &b) in i8_a.iter().zip(i8_b.iter()) {
                    max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
                }
                let mut nf = 0usize;
                let mut max_sc_rel = 0.0f32;
                for (&sa, &sb) in sc_a.iter().zip(sc_b.iter()) {
                    if !sa.is_finite() || !sb.is_finite() {
                        nf += 1;
                    } else {
                        max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                    }
                }

                let reps = 25usize;
                let mut t_b = [0.0f64; ROUNDS];
                let mut t_g = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (rb, rg) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_base, g_base, blk_32, &mut a_b, 4, reps);
                        let b = time_kernel_us(stream, f_gqa8, g_gqa8, blk_256, &mut a_g, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_gqa8, g_gqa8, blk_256, &mut a_g, 4, reps);
                        let a = time_kernel_us(stream, f_base, g_base, blk_32, &mut a_b, 4, reps);
                        (a, b)
                    };
                    match (rb, rg) {
                        (Ok(a), Ok(b)) => {
                            t_b[r] = a;
                            t_g[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("14D ctx={ctx_len} fwht_i8 timing: {e}"));
                            return;
                        }
                    }
                }
                let b_us = median_f64(&mut t_b);
                let g_us = median_f64(&mut t_g);
                let sp = b_us / g_us;
                println!(
                    "  {:>7} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}",
                    ctx_len, "fwht_i8", b_us, g_us, b_us * 5.0, g_us * 5.0, sp
                );
                tally.check(
                    &format!("14D dflash_gqa8 ctx={ctx_len} fwht_i8: i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, nf={nf}, {sp:.2}x"),
                    nf == 0 && max_i8_diff <= 1 && max_sc_rel <= 2e-3,
                );
            }
        }
    }
}

// ===========================================================================
// Suite 15: Wave 88 Folded-Norm HC + 120-VGPR/NT MoE + High-Occ Dense +
//           QSA LDS-qf + GDN WY 4xV + On-GPU LM-Head Top-64
// ===========================================================================

fn cpu_lm_head_topk64(
    partial_logits: &[f32],
    partial_ids: &[i32],
    n_chunks: usize,
    t_total: usize,
) -> (Vec<f32>, Vec<i32>) {
    let mut out_logits = Vec::with_capacity(t_total * 64);
    let mut out_ids = Vec::with_capacity(t_total * 64);
    for t in 0..t_total {
        let row_l = &partial_logits[t * n_chunks..(t + 1) * n_chunks];
        let row_id = &partial_ids[t * n_chunks..(t + 1) * n_chunks];
        let mut valid: Vec<(f32, i32)> = row_l
            .iter()
            .zip(row_id.iter())
            .filter_map(|(&v, &id)| (!v.is_nan() && id >= 0).then_some((v, id)))
            .collect();
        // Match `ferrite_w88_beats` exact total order (including -0.0 == +0.0 -> lower id wins).
        valid.sort_by(|&(av, aid), &(bv, bid)| {
            if av > bv {
                std::cmp::Ordering::Less
            } else if av < bv {
                std::cmp::Ordering::Greater
            } else {
                aid.cmp(&bid)
            }
        });
        for k in 0..64 {
            if k < valid.len() {
                out_logits.push(valid[k].0);
                out_ids.push(valid[k].1);
            } else {
                out_logits.push(f32::NEG_INFINITY);
                out_ids.push(-1);
            }
        }
    }
    (out_logits, out_ids)
}

fn run_suite15_w88(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 15: Wave 88 Folded-Norm HC + 120-VGPR/NT MoE + High-Occ Dense + QSA LDS + GDN WY v4 + LM-Head Top-64 ==="
    );
    let blk_256 = [256u32, 1, 1];
    let blk_32 = [32u32, 1, 1];

    // ---- 15A: HC Folded-Norm Pipeline (T = 1024, 2048) ----
    {
        println!(
            "\n--- 15A: HC Folded-Norm Pipeline (w88_hc_pf2_prep_fp8_norm + w88_hc_down_inj_pf2_bal_folded + w85_hc_down_reduce vs w87) ---"
        );
        let f_rms_sc = match kernels.kernel("ferrite_w87_hc_grouped_rmsnorm_scale_only") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_grouped_rmsnorm_scale_only: {e}"));
                return;
            }
        };
        let f_prep85 = match kernels.kernel("ferrite_w85_hc_pf2_prep_fp8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_pf2_prep_fp8: {e}"));
                return;
            }
        };
        let f_prep88 = match kernels.kernel("ferrite_w88_hc_pf2_prep_fp8_norm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_hc_pf2_prep_fp8_norm: {e}"));
                return;
            }
        };
        let f_dw87 = match kernels.kernel("ferrite_w87_hc_down_inj_pf2_bal_nonorm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_down_inj_pf2_bal_nonorm: {e}"));
                return;
            }
        };
        let f_dw88 = match kernels.kernel("ferrite_w88_hc_down_inj_pf2_bal_folded") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_hc_down_inj_pf2_bal_folded: {e}"));
                return;
            }
        };
        let f_red = match kernels.kernel("ferrite_w85_hc_down_reduce") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_reduce: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const LR: usize = 256;
        const HC: usize = 4;
        const T_MAX: usize = 2048;
        const KS_MAX: usize = 4;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;
        const INV_HC: f32 = 0.25;

        let cap = align_up(
            T_MAX * HN * 2 // res_bf16
                + HN * 2 // norm_w
                + T_MAX * 4 * 4 // norm_scales_f32
                + LR * HN // w_down_fp8
                + LR * (HN / 128) * 4 // ws_down
                + HN * LR // w_up_fp8
                + HN * 4 * 4 // ws_up
                + HC * HN * 2 // w_inj_in
                + 3 * (LR * HN * 2) // w_down_bf16 (w87, w88, tail)
                + 3 * (HN * LR * 2) // w_up_bf16 (w87, w88, tail)
                + HC * HN * 2 // w_inj_bf16_out (65536 B)
                + 2 * (KS_MAX * T_MAX * (LR + 4) * 4) // part_f32 (w87, w88)
                + 3 * (T_MAX * LR * 4) // out_z (w87, w88, tail)
                + 2 * (T_MAX * HC * 4) // out_inj (w87, w88)
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res = arena.take(T_MAX * HN * 2);
        let p_nw = arena.take(HN * 2);
        let p_sc = arena.take(T_MAX * 4 * 4);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_wd_87 = arena.take(LR * HN * 2);
        let p_wu_87 = arena.take(HN * LR * 2);
        let p_wd_88 = arena.take(LR * HN * 2);
        let p_wu_88 = arena.take(HN * LR * 2);
        let p_wd_tail = arena.take(LR * HN * 2);
        let p_wu_tail = arena.take(HN * LR * 2);
        let p_w_inj_88 = arena.take(HC * HN * 2);
        let p_part_87 = arena.take(KS_MAX * T_MAX * (LR + 4) * 4);
        let p_part_88 = arena.take(KS_MAX * T_MAX * (LR + 4) * 4);
        let p_z_87 = arena.take(T_MAX * LR * 4);
        let p_z_88 = arena.take(T_MAX * LR * 4);
        let p_z_tail = arena.take(T_MAX * LR * 4);
        let p_inj_87 = arena.take(T_MAX * HC * 4);
        let p_inj_88 = arena.take(T_MAX * HC * 4);

        let res_host = synth_bf16(T_MAX * HN, 0x15A1, 1.0);
        let nw_host = synth_bf16(HN, 0x15A2, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x15A3);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x15A4, 0.005, 0.02);
        let w_up_host = synth_e4m3(HN * LR, 0x15A5);
        let ws_up_host = synth_f32(HN * 4, 0x15A6, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x15A7, 0.25);

        if let Err(e) = htod_slice(rt, stream, p_res, &res_host)
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 15A upload: {e}"));
            return;
        }

        let mut a_rms = KernelArgs::new();
        a_rms
            .push(p_res)
            .push(p_sc)
            .push(EPS)
            .push(N as u32)
            .push(HN as u32);

        let mut a_prep85 = KernelArgs::new();
        a_prep85
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_wd_87)
            .push(p_wu_87)
            .push(HN as u32)
            .push(LR as u32);

        let mut a_prep88 = KernelArgs::new();
        a_prep88
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_nw)
            .push(WADD)
            .push(p_w_inj)
            .push(p_wd_88)
            .push(p_wu_88)
            .push(p_w_inj_88)
            .push(HN as u32)
            .push(LR as u32);

        let mut a_prep_tail = KernelArgs::new();
        a_prep_tail
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_nw)
            .push(WADD)
            .push(0u64)
            .push(p_wd_tail)
            .push(p_wu_tail)
            .push(0u64)
            .push(HN as u32)
            .push(LR as u32);

        if let Err(e) = launch_kernel(f_rms_sc, [T_MAX as u32, 1, 1], blk_256, 0, stream.handle(), &mut a_rms)
            .and_then(|_| launch_kernel(f_prep85, [256, 1, 1], blk_256, 0, stream.handle(), &mut a_prep85))
            .and_then(|_| launch_kernel(f_prep88, [256, 1, 1], blk_256, 0, stream.handle(), &mut a_prep88))
            .and_then(|_| launch_kernel(f_prep88, [256, 1, 1], blk_256, 0, stream.handle(), &mut a_prep_tail))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("15A prep launch: {e}"));
            return;
        }

        let wu_87 = match dtoh_vec::<u16>(rt, stream, p_wu_87, HN * LR) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15A dtoh wu_87: {e}"));
                return;
            }
        };
        let wu_88 = match dtoh_vec::<u16>(rt, stream, p_wu_88, HN * LR) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15A dtoh wu_88: {e}"));
                return;
            }
        };
        let wu_diffs = diff_bytes_u16(&wu_87, &wu_88);
        tally.check(
            &format!("15A w88_hc_pf2_prep_fp8_norm w_up BIT-EXACT vs w85: {wu_diffs}B"),
            wu_diffs == 0,
        );

        println!(
            "  {:>4} | {:>5} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7} | {:>36}",
            "T", "ks87", "w87 (us)", "w88 (us)", "w87 x78", "w88 x78", "speedup", "parity"
        );

        for &t in &[1024usize, 2048usize] {
            let ks87 = if t >= 2048 { 2u32 } else { 4u32 };
            let ks88 = 4u32;
            let g_dw87 = [(t as u32).div_ceil(64), ks87, 1];
            let g_dw88 = [(t as u32).div_ceil(64), ks88, 1];
            let g_red = [t as u32, 1, 1];

            let mut a_dw87 = KernelArgs::new();
            a_dw87
                .push(p_res)
                .push(p_sc)
                .push(p_nw)
                .push(p_wd_87)
                .push(p_w_inj)
                .push(p_part_87)
                .push(0u64)
                .push(0u64)
                .push(WADD)
                .push(INV_HC)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks87);

            let mut a_red87 = KernelArgs::new();
            a_red87
                .push(p_part_87)
                .push(p_z_87)
                .push(p_inj_87)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks87);

            let mut a_dw88 = KernelArgs::new();
            a_dw88
                .push(p_res)
                .push(p_sc)
                .push(p_wd_88)
                .push(p_w_inj_88)
                .push(p_part_88)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks88);

            let mut a_red88 = KernelArgs::new();
            a_red88
                .push(p_part_88)
                .push(p_z_88)
                .push(p_inj_88)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks88);

            let mut a_dw_tail = KernelArgs::new();
            a_dw_tail
                .push(p_res)
                .push(p_sc)
                .push(p_wd_tail)
                .push(0u64)
                .push(p_part_88)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks88);

            let mut a_red_tail = KernelArgs::new();
            a_red_tail
                .push(p_part_88)
                .push(p_z_tail)
                .push(0u64)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(ks88);

            if let Err(e) = launch_kernel(f_dw87, g_dw87, blk_256, 0, stream.handle(), &mut a_dw87)
                .and_then(|_| launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red87))
                .and_then(|_| launch_kernel(f_dw88, g_dw88, blk_256, 0, stream.handle(), &mut a_dw88))
                .and_then(|_| launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red88))
                .and_then(|_| launch_kernel(f_dw88, g_dw88, blk_256, 0, stream.handle(), &mut a_dw_tail))
                .and_then(|_| launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red_tail))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15A T={t} launch: {e}"));
                return;
            }

            let z87 = match dtoh_vec::<f32>(rt, stream, p_z_87, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15A T={t} dtoh z87: {e}"));
                    return;
                }
            };
            let z88 = match dtoh_vec::<f32>(rt, stream, p_z_88, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15A T={t} dtoh z88: {e}"));
                    return;
                }
            };
            let z_tail = match dtoh_vec::<f32>(rt, stream, p_z_tail, t * LR) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15A T={t} dtoh z_tail: {e}"));
                    return;
                }
            };
            let inj87 = match dtoh_vec::<f32>(rt, stream, p_inj_87, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15A T={t} dtoh inj87: {e}"));
                    return;
                }
            };
            let inj88 = match dtoh_vec::<f32>(rt, stream, p_inj_88, t * HC) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15A T={t} dtoh inj88: {e}"));
                    return;
                }
            };

            let mut nf = 0usize;
            let mut max_abs_z = 0.0f32;
            let mut max_ref_z = 0.0f32;
            for (&a, &b) in z87.iter().zip(z88.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_z = max_abs_z.max((a - b).abs());
                    max_ref_z = max_ref_z.max(a.abs());
                }
            }
            let rel_z = max_abs_z / max_ref_z.max(1e-12);

            let mut max_abs_inj = 0.0f32;
            let mut max_ref_inj = 0.0f32;
            for (&a, &b) in inj87.iter().zip(inj88.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_abs_inj = max_abs_inj.max((a - b).abs());
                    max_ref_inj = max_ref_inj.max(a.abs());
                }
            }
            let rel_inj = max_abs_inj / max_ref_inj.max(1e-12);
            let tail_diffs = diff_bytes_f32(&z88, &z_tail);

            let reps = 25usize;
            let mut t87 = [0.0f64; ROUNDS];
            let mut t88 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r87, r88) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw87, g_dw87, blk_256, 0, stream.handle(), &mut a_dw87)?;
                        launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red87)
                    });
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw88, g_dw88, blk_256, 0, stream.handle(), &mut a_dw88)?;
                        launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red88)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw88, g_dw88, blk_256, 0, stream.handle(), &mut a_dw88)?;
                        launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red88)
                    });
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dw87, g_dw87, blk_256, 0, stream.handle(), &mut a_dw87)?;
                        launch_kernel(f_red, g_red, blk_256, 0, stream.handle(), &mut a_red87)
                    });
                    (a, b)
                };
                match (r87, r88) {
                    (Ok(a), Ok(b)) => {
                        t87[r] = a;
                        t88[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15A T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us87 = median_f64(&mut t87);
            let us88 = median_f64(&mut t88);
            let sp = us87 / us88;
            println!(
                "  {:>4} | {:>5} | {:>9.2} | {:>9.2} | {:>5.2} ms | {:>5.2} ms | {:>6.2}x | rel_z={rel_z:.2e}, rel_inj={rel_inj:.2e}, tail={tail_diffs}B",
                t,
                ks87,
                us87,
                us88,
                us87 * 78.0 / 1000.0,
                us88 * 78.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "15A w88_hc_folded T={t}: rel_z={rel_z:.2e}, rel_inj={rel_inj:.2e}, tail_null={tail_diffs}B, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && rel_z < 1e-2 && rel_inj < 1e-2 && tail_diffs == 0,
            );
        }
    }

    // ---- 15B: MoE 120-VGPR gu_m128 + NT dn_m128_bf16_nt & hc_write_nt + pk_bf16_atomic ----
    {
        println!(
            "\n--- 15B: MoE 120-VGPR gu_m128 + Non-Temporal dn/wr + pk_bf16_atomic (T = 1024, 2048) ---"
        );
        let f_b128 = match kernels.kernel("ferrite_w83_moe_build_groups_m128_fast") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_moe_build_groups_m128_fast: {e}"));
                return;
            }
        };
        let f_gu84 = match kernels.kernel("ferrite_w84_moe_dotrun_gu_m128_split_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w84_moe_dotrun_gu_m128_split_bf16: {e}"));
                return;
            }
        };
        let f_gu88 = match kernels.kernel("ferrite_w88_moe_dotrun_gu_m128_split_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_moe_dotrun_gu_m128_split_bf16: {e}"));
                return;
            }
        };
        let f_fwq = match kernels.kernel("ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8: {e}"));
                return;
            }
        };
        let f_dn85 = match kernels.kernel("ferrite_w85_moe_dotrun_dn_m128_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_moe_dotrun_dn_m128_bf16: {e}"));
                return;
            }
        };
        let f_dn88_nt = match kernels.kernel("ferrite_w88_moe_dotrun_dn_m128_bf16_nt") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_moe_dotrun_dn_m128_bf16_nt: {e}"));
                return;
            }
        };
        let f_dn88_pk = match kernels.kernel("ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic: {e}"));
                return;
            }
        };
        let f_wr87 = match kernels.kernel("ferrite_w87_hc_write_bf16_slots_scale_1cta") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_hc_write_bf16_slots_scale_1cta: {e}"));
                return;
            }
        };
        let f_wr88_nt = match kernels.kernel("ferrite_w88_hc_write_bf16_slots_scale_1cta_nt") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_hc_write_bf16_slots_scale_1cta_nt: {e}"));
                return;
            }
        };
        let f_prep88 = match kernels.kernel("ferrite_w88_hc_pf2_prep_fp8_norm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_hc_pf2_prep_fp8_norm: {e}"));
                return;
            }
        };
        let f_dw88 = match kernels.kernel("ferrite_w88_hc_down_inj_pf2_bal_folded") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_hc_down_inj_pf2_bal_folded: {e}"));
                return;
            }
        };
        let f_red = match kernels.kernel("ferrite_w85_hc_down_reduce") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w85_hc_down_reduce: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const INTER_DIM: usize = 512;
        const HIDDEN_DIM: usize = 2048;
        const HN: usize = 8192;
        const LR: usize = 256;
        const HC: usize = 4;
        const GU_ROWS: usize = 2 * INTER_DIM;
        const TOP_K: usize = 8;
        const N_EXPERTS: usize = 256;
        const T_MAX: usize = 2048;
        const MAX_SLOTS: usize = T_MAX * TOP_K;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;
        const INV_HC: f32 = 0.25;

        const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2);
        const GU_SCALE_BYTES: usize = GU_ROWS * 4;
        const GU_EXP_STRIDE: usize = GU_CODE_BYTES + GU_SCALE_BYTES;

        const DN_CODE_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 2);
        const DN_SCALE_BYTES: usize = HIDDEN_DIM * 4;
        const DN_EXP_STRIDE: usize = DN_CODE_BYTES + DN_SCALE_BYTES;

        let gu_blob_bytes = N_EXPERTS * GU_EXP_STRIDE;
        let dn_blob_bytes = N_EXPERTS * DN_EXP_STRIDE;
        let max_g128_cap = exact_moe_max_groups_m128(T_MAX as u32) as usize;
        let max_m_cap = 128usize;

        let cap = align_up(
            T_MAX * K_DIM // x_i8
                + T_MAX * (K_DIM / 128) * 4 // x_scales
                + gu_blob_bytes
                + dn_blob_bytes
                + MAX_SLOTS * 4 * 2 // router ids + weights
                + max_g128_cap * (4 + 4 + max_m_cap * 4 * 3)
                + 2 * (MAX_SLOTS * GU_ROWS * 2) // out_gu_bf16 x 2
                + MAX_SLOTS * INTER_DIM // mid_i8
                + MAX_SLOTS * (INTER_DIM / 128) * 4 // mid_scales
                + 2 * (MAX_SLOTS * HIDDEN_DIM * 2) // moe_slot_bf16 x 2
                + T_MAX * HIDDEN_DIM * 2 // out_combined_bf16 (pk_atomic)
                + 2 * (T_MAX * HN * 2) // res_bf16 x 2
                + T_MAX * HIDDEN_DIM * 4 // y_b_f32
                + T_MAX * 4 * 4 // inj_f32
                + 2 * (T_MAX * 4 * 4) // norm_scales x 2
                + HN * 2 // norm_w
                + LR * HN // w_down_fp8
                + LR * (HN / 128) * 4 // ws_down
                + HN * LR // w_up_fp8
                + HN * 4 * 4 // ws_up
                + HC * HN * 2 // w_inj_in
                + LR * HN * 2 // w_down_bf16
                + HN * LR * 2 // w_up_bf16
                + HC * HN * 2 // w_inj_bf16
                + 4 * T_MAX * (LR + 4) * 4 // part_f32
                + T_MAX * LR * 4 // out_z
                + T_MAX * HC * 4 // out_inj
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15B VramBuffer::alloc ({cap} B): {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM);
        let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_gu_blob = arena.take(gu_blob_bytes);
        let p_gu_codes = p_gu_blob;
        let p_gu_scales = p_gu_blob + GU_CODE_BYTES as u64;
        let p_dn_blob = arena.take(dn_blob_bytes);
        let p_dn_codes = p_dn_blob;
        let p_dn_scales = p_dn_blob + DN_CODE_BYTES as u64;
        let p_rids = arena.take(MAX_SLOTS * 4);
        let p_rw = arena.take(MAX_SLOTS * 4);
        let p_gexp = arena.take(max_g128_cap * 4);
        let p_gcnt = arena.take(max_g128_cap * 4);
        let p_gtok = arena.take(max_g128_cap * max_m_cap * 4);
        let p_gout = arena.take(max_g128_cap * max_m_cap * 4);
        let p_gw = arena.take(max_g128_cap * max_m_cap * 4);
        let p_gu_84 = arena.take(MAX_SLOTS * GU_ROWS * 2);
        let p_gu_88 = arena.take(MAX_SLOTS * GU_ROWS * 2);
        let p_mid_i8 = arena.take(MAX_SLOTS * INTER_DIM);
        let p_mid_sc = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);
        let p_dn_85 = arena.take(MAX_SLOTS * HIDDEN_DIM * 2);
        let p_dn_88 = arena.take(MAX_SLOTS * HIDDEN_DIM * 2);
        let p_dn_comb = arena.take(T_MAX * HIDDEN_DIM * 2);
        let p_res_87 = arena.take(T_MAX * HN * 2);
        let p_res_88 = arena.take(T_MAX * HN * 2);
        let p_yb = arena.take(T_MAX * HIDDEN_DIM * 4);
        let p_inj_w = arena.take(T_MAX * 4 * 4);
        let p_sc_87 = arena.take(T_MAX * 4 * 4);
        let p_sc_88 = arena.take(T_MAX * 4 * 4);
        let p_nw = arena.take(HN * 2);
        let p_w_down = arena.take(LR * HN);
        let p_ws_down = arena.take(LR * (HN / 128) * 4);
        let p_w_up = arena.take(HN * LR);
        let p_ws_up = arena.take(HN * 4 * 4);
        let p_w_inj = arena.take(HC * HN * 2);
        let p_wd_bf16 = arena.take(LR * HN * 2);
        let p_wu_bf16 = arena.take(HN * LR * 2);
        let p_w_inj_bf16 = arena.take(HC * HN * 2);
        let p_part = arena.take(4 * T_MAX * (LR + 4) * 4);
        let p_z_dw = arena.take(T_MAX * LR * 4);
        let p_inj_dw = arena.take(T_MAX * HC * 4);

        let x_host = synth_i8_sym(T_MAX * K_DIM, 0x15B1);
        let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x15B2, 0.004, 0.012);
        let fill_trellis_blob =
            |blob_bytes: usize, code_bytes: usize, n_rows: usize, exp_stride: usize, seed: u64| {
                let mut blob = vec![0u8; blob_bytes];
                let mut rng = Rng::new(seed);
                for e in 0..N_EXPERTS {
                    let exp_slice = &mut blob[e * exp_stride..(e + 1) * exp_stride];
                    let (code_slice, scale_bytes) = exp_slice.split_at_mut(code_bytes);
                    let mut i = 0usize;
                    while i + 8 <= code_slice.len() {
                        code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                        i += 8;
                    }
                    for r in 0..n_rows {
                        let sc = rng.next_f32_range(2.0e-3, 5.0e-3);
                        scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                    }
                }
                blob
            };
        let gu_blob_host =
            fill_trellis_blob(gu_blob_bytes, GU_CODE_BYTES, GU_ROWS, GU_EXP_STRIDE, 0x15B3);
        let dn_blob_host = fill_trellis_blob(
            dn_blob_bytes,
            DN_CODE_BYTES,
            HIDDEN_DIM,
            DN_EXP_STRIDE,
            0x15B4,
        );
        let res_init = synth_bf16(T_MAX * HN, 0x15B5, 1.0);
        let yb_host = synth_f32(T_MAX * HIDDEN_DIM, 0x15B6, -0.01, 0.01);
        let inj_w_host = synth_f32(T_MAX * 4, 0x15B7, 0.96, 1.01);
        let nw_host = synth_bf16(HN, 0x15B8, 0.5);
        let w_down_host = synth_e4m3(LR * HN, 0x15B9);
        let ws_down_host = synth_f32(LR * (HN / 128), 0x15BA, 0.005, 0.02);
        let w_up_host = synth_e4m3(HN * LR, 0x15BB);
        let ws_up_host = synth_f32(HN * 4, 0x15BC, 0.005, 0.02);
        let w_inj_host = synth_bf16(HC * HN, 0x15BD, 0.25);

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
            .and_then(|_| htod_slice(rt, stream, p_dn_blob, &dn_blob_host))
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb_host))
            .and_then(|_| htod_slice(rt, stream, p_inj_w, &inj_w_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| htod_slice(rt, stream, p_w_down, &w_down_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_down, &ws_down_host))
            .and_then(|_| htod_slice(rt, stream, p_w_up, &w_up_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_up, &ws_up_host))
            .and_then(|_| htod_slice(rt, stream, p_w_inj, &w_inj_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 15B upload: {e}"));
            return;
        }

        let mut a_prep88 = KernelArgs::new();
        a_prep88
            .push(p_w_down)
            .push(p_ws_down)
            .push(p_w_up)
            .push(p_ws_up)
            .push(p_nw)
            .push(WADD)
            .push(p_w_inj)
            .push(p_wd_bf16)
            .push(p_wu_bf16)
            .push(p_w_inj_bf16)
            .push(HN as u32)
            .push(LR as u32);
        if let Err(e) = launch_kernel(f_prep88, [256, 1, 1], blk_256, 0, stream.handle(), &mut a_prep88)
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("15B hc_prep88 launch: {e}"));
            return;
        }

        let blk_m = [128u32, 1, 1];
        for &t in &[1024usize, 2048usize] {
            let n_slots = t * TOP_K;
            let max_g = exact_moe_max_groups_m128(t as u32) as usize;
            let (rids, rw, _) = make_skewed_router_fixture_6b(t, 0x15B0_0000u64 + t as u64);

            let mut a_build = KernelArgs::new();
            a_build
                .push(p_rids)
                .push(p_rw)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gtok)
                .push(p_gout)
                .push(p_gw)
                .push(t as u32)
                .push(max_g as u32);

            let mut a_gu84 = KernelArgs::new();
            a_gu84
                .push(p_x)
                .push(p_xs)
                .push(p_gu_codes)
                .push(p_gu_scales)
                .push(0u64)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gtok)
                .push(p_gout)
                .push(p_gu_84)
                .push(K_DIM as u32)
                .push(INTER_DIM as u32)
                .push(GU_EXP_STRIDE as u64);

            let mut a_gu88 = KernelArgs::new();
            a_gu88
                .push(p_x)
                .push(p_xs)
                .push(p_gu_codes)
                .push(p_gu_scales)
                .push(0u64)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gtok)
                .push(p_gout)
                .push(p_gu_88)
                .push(K_DIM as u32)
                .push(INTER_DIM as u32)
                .push(GU_EXP_STRIDE as u64);

            let mut a_fwq = KernelArgs::new();
            a_fwq
                .push(p_gu_88)
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(INTER_DIM as u32);

            let mut a_dn85 = KernelArgs::new();
            a_dn85
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(p_dn_codes)
                .push(p_dn_scales)
                .push(0u64)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gout)
                .push(p_gw)
                .push(p_dn_85)
                .push(HIDDEN_DIM as u32)
                .push(INTER_DIM as u32)
                .push(DN_EXP_STRIDE as u64);

            let mut a_dn88_nt = KernelArgs::new();
            a_dn88_nt
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(p_dn_codes)
                .push(p_dn_scales)
                .push(0u64)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gout)
                .push(p_gw)
                .push(p_dn_88)
                .push(HIDDEN_DIM as u32)
                .push(INTER_DIM as u32)
                .push(DN_EXP_STRIDE as u64);

            let mut a_dn88_pk = KernelArgs::new();
            a_dn88_pk
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(p_dn_codes)
                .push(p_dn_scales)
                .push(0u64)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gout)
                .push(p_gtok)
                .push(p_gw)
                .push(p_dn_comb)
                .push(HIDDEN_DIM as u32)
                .push(INTER_DIM as u32)
                .push(DN_EXP_STRIDE as u64);

            let mut a_wr87 = KernelArgs::new();
            a_wr87
                .push(p_res_87)
                .push(p_dn_85)
                .push(p_yb)
                .push(p_inj_w)
                .push(p_sc_87)
                .push(EPS)
                .push(HIDDEN_DIM as u32)
                .push(HN as u32)
                .push(TOP_K as u32);

            let mut a_wr88 = KernelArgs::new();
            a_wr88
                .push(p_res_88)
                .push(p_dn_88)
                .push(p_yb)
                .push(p_inj_w)
                .push(p_sc_88)
                .push(EPS)
                .push(HIDDEN_DIM as u32)
                .push(HN as u32)
                .push(TOP_K as u32);

            let mut a_dw88_87 = KernelArgs::new();
            a_dw88_87
                .push(p_res_87)
                .push(p_sc_87)
                .push(p_wd_bf16)
                .push(p_w_inj_bf16)
                .push(p_part)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(4u32);

            let mut a_dw88_88 = KernelArgs::new();
            a_dw88_88
                .push(p_res_88)
                .push(p_sc_88)
                .push(p_wd_bf16)
                .push(p_w_inj_bf16)
                .push(p_part)
                .push(HN as u32)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(4u32);

            let mut a_red = KernelArgs::new();
            a_red
                .push(p_part)
                .push(p_z_dw)
                .push(p_inj_dw)
                .push(INV_HC)
                .push(LR as u32)
                .push(HC as u32)
                .push(t as u32)
                .push(4u32);

            let g_gu = [(2 * ((INTER_DIM + 63) / 64)) as u32, max_g as u32, 1];
            let g_fwq = [n_slots as u32, 1, 1];
            let g_dn = [((HIDDEN_DIM + 63) / 64) as u32, max_g as u32, 1];
            let g_wr = [t as u32, 1, 1];
            let g_dw = [(t as u32).div_ceil(64), 4u32, 1];

            let run_res = htod_slice(rt, stream, p_rids, &rids)
                .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
                .and_then(|_| htod_slice(rt, stream, p_res_87, &res_init[..t * HN]))
                .and_then(|_| htod_slice(rt, stream, p_res_88, &res_init[..t * HN]))
                .and_then(|_| {
                    rt.memset_async(
                        p_dn_comb as *mut c_void,
                        0,
                        t * HIDDEN_DIM * 2,
                        stream.handle(),
                    )
                })
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_b128, [1, 1, 1], blk_256, 0, stream.handle(), &mut a_build))
                .and_then(|_| launch_kernel(f_gu84, g_gu, blk_m, 0, stream.handle(), &mut a_gu84))
                .and_then(|_| launch_kernel(f_gu88, g_gu, blk_m, 0, stream.handle(), &mut a_gu88))
                .and_then(|_| launch_kernel(f_fwq, g_fwq, blk_m, 0, stream.handle(), &mut a_fwq))
                .and_then(|_| launch_kernel(f_dn85, g_dn, blk_m, 0, stream.handle(), &mut a_dn85))
                .and_then(|_| launch_kernel(f_dn88_nt, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_nt))
                .and_then(|_| launch_kernel(f_dn88_pk, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_pk))
                .and_then(|_| launch_kernel(f_wr87, g_wr, blk_256, 0, stream.handle(), &mut a_wr87))
                .and_then(|_| launch_kernel(f_wr88_nt, g_wr, blk_256, 0, stream.handle(), &mut a_wr88))
                .and_then(|_| stream.synchronize());
            if let Err(e) = run_res {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15B T={t} parity launch: {e}"));
                return;
            }

            let gu_84 = match dtoh_vec::<u16>(rt, stream, p_gu_84, n_slots * GU_ROWS) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh gu_84: {e}"));
                    return;
                }
            };
            let gu_88 = match dtoh_vec::<u16>(rt, stream, p_gu_88, n_slots * GU_ROWS) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh gu_88: {e}"));
                    return;
                }
            };
            let dn_85 = match dtoh_vec::<u16>(rt, stream, p_dn_85, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh dn_85: {e}"));
                    return;
                }
            };
            let dn_88 = match dtoh_vec::<u16>(rt, stream, p_dn_88, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh dn_88: {e}"));
                    return;
                }
            };
            let dn_comb = match dtoh_vec::<u16>(rt, stream, p_dn_comb, t * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh dn_comb: {e}"));
                    return;
                }
            };
            let res_87 = match dtoh_vec::<u16>(rt, stream, p_res_87, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh res_87: {e}"));
                    return;
                }
            };
            let res_88 = match dtoh_vec::<u16>(rt, stream, p_res_88, t * HN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh res_88: {e}"));
                    return;
                }
            };
            let sc_87 = match dtoh_vec::<f32>(rt, stream, p_sc_87, t * 4) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh sc_87: {e}"));
                    return;
                }
            };
            let sc_88 = match dtoh_vec::<f32>(rt, stream, p_sc_88, t * 4) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15B T={t} dtoh sc_88: {e}"));
                    return;
                }
            };

            let gu_byte_diffs = diff_bytes_u16(&gu_84, &gu_88);
            let mut gu_nf = 0usize;
            let mut gu_max_abs = 0.0f32;
            let mut gu_max_ref = 0.0f32;
            for (&a, &b) in gu_84.iter().zip(gu_88.iter()) {
                let fa = bf16_to_f32(a);
                let fb = bf16_to_f32(b);
                if !fa.is_finite() || !fb.is_finite() {
                    gu_nf += 1;
                } else {
                    gu_max_abs = gu_max_abs.max((fa - fb).abs());
                    gu_max_ref = gu_max_ref.max(fa.abs());
                }
            }
            let gu_max_rel = gu_max_abs / gu_max_ref.max(1e-12);

            let dn_nt_diffs = diff_bytes_u16(&dn_85, &dn_88);
            let wr_res_diffs = diff_bytes_u16(&res_87, &res_88);
            let wr_sc_diffs = diff_bytes_f32(&sc_87, &sc_88);

            // Verify pk_bf16_atomic combined output against CPU-summed w85 slots.
            let mut pk_nf = 0usize;
            let mut pk_err2 = 0.0f64;
            let mut pk_ref2 = 0.0f64;
            for tok in 0..t {
                for d in 0..HIDDEN_DIM {
                    let mut sum_ref = 0.0f32;
                    for k in 0..TOP_K {
                        let slot = tok * TOP_K + k;
                        sum_ref += bf16_to_f32(dn_85[slot * HIDDEN_DIM + d]);
                    }
                    let got = bf16_to_f32(dn_comb[tok * HIDDEN_DIM + d]);
                    if !sum_ref.is_finite() || !got.is_finite() {
                        pk_nf += 1;
                    } else {
                        let diff = (sum_ref - got) as f64;
                        pk_err2 += diff * diff;
                        pk_ref2 += (sum_ref as f64) * (sum_ref as f64);
                    }
                }
            }
            let pk_rel_l2 = (pk_err2 / pk_ref2.max(1e-24)).sqrt();

            // Timing: gu84 vs gu88, dn85 vs dn88_nt vs dn88_pk, wr87 vs wr88_nt, and combined dn+wr+dw!
            let reps = 15usize;
            let mut t_gu84 = [0.0f64; ROUNDS];
            let mut t_gu88 = [0.0f64; ROUNDS];
            let mut t_dn85 = [0.0f64; ROUNDS];
            let mut t_dn88 = [0.0f64; ROUNDS];
            let mut t_dnpk = [0.0f64; ROUNDS];
            let mut t_wr87 = [0.0f64; ROUNDS];
            let mut t_wr88 = [0.0f64; ROUNDS];
            let mut t_cmb85 = [0.0f64; ROUNDS];
            let mut t_cmb88 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (g84, g88) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_gu84, g_gu, blk_m, &mut a_gu84, 4, reps);
                    let b = time_kernel_us(stream, f_gu88, g_gu, blk_m, &mut a_gu88, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_gu88, g_gu, blk_m, &mut a_gu88, 4, reps);
                    let a = time_kernel_us(stream, f_gu84, g_gu, blk_m, &mut a_gu84, 4, reps);
                    (a, b)
                };
                let (d85, d88, dpk) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_dn85, g_dn, blk_m, &mut a_dn85, 4, reps);
                    let b = time_kernel_us(stream, f_dn88_nt, g_dn, blk_m, &mut a_dn88_nt, 4, reps);
                    let c = time_closure_us(stream, 4, reps, || {
                        rt.memset_async(
                            p_dn_comb as *mut c_void,
                            0,
                            t * HIDDEN_DIM * 2,
                            stream.handle(),
                        )?;
                        launch_kernel(f_dn88_pk, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_pk)
                    });
                    (a, b, c)
                } else {
                    let c = time_closure_us(stream, 4, reps, || {
                        rt.memset_async(
                            p_dn_comb as *mut c_void,
                            0,
                            t * HIDDEN_DIM * 2,
                            stream.handle(),
                        )?;
                        launch_kernel(f_dn88_pk, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_pk)
                    });
                    let b = time_kernel_us(stream, f_dn88_nt, g_dn, blk_m, &mut a_dn88_nt, 4, reps);
                    let a = time_kernel_us(stream, f_dn85, g_dn, blk_m, &mut a_dn85, 4, reps);
                    (a, b, c)
                };
                let (w87, w88) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_wr87, g_wr, blk_256, &mut a_wr87, 4, reps);
                    let b = time_kernel_us(stream, f_wr88_nt, g_wr, blk_256, &mut a_wr88, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_wr88_nt, g_wr, blk_256, &mut a_wr88, 4, reps);
                    let a = time_kernel_us(stream, f_wr87, g_wr, blk_256, &mut a_wr87, 4, reps);
                    (a, b)
                };
                let (c85, c88) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dn85, g_dn, blk_m, 0, stream.handle(), &mut a_dn85)?;
                        launch_kernel(f_wr87, g_wr, blk_256, 0, stream.handle(), &mut a_wr87)?;
                        launch_kernel(f_dw88, g_dw, blk_256, 0, stream.handle(), &mut a_dw88_87)?;
                        launch_kernel(f_red, g_wr, blk_256, 0, stream.handle(), &mut a_red)
                    });
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dn88_nt, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_nt)?;
                        launch_kernel(f_wr88_nt, g_wr, blk_256, 0, stream.handle(), &mut a_wr88)?;
                        launch_kernel(f_dw88, g_dw, blk_256, 0, stream.handle(), &mut a_dw88_88)?;
                        launch_kernel(f_red, g_wr, blk_256, 0, stream.handle(), &mut a_red)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dn88_nt, g_dn, blk_m, 0, stream.handle(), &mut a_dn88_nt)?;
                        launch_kernel(f_wr88_nt, g_wr, blk_256, 0, stream.handle(), &mut a_wr88)?;
                        launch_kernel(f_dw88, g_dw, blk_256, 0, stream.handle(), &mut a_dw88_88)?;
                        launch_kernel(f_red, g_wr, blk_256, 0, stream.handle(), &mut a_red)
                    });
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(f_dn85, g_dn, blk_m, 0, stream.handle(), &mut a_dn85)?;
                        launch_kernel(f_wr87, g_wr, blk_256, 0, stream.handle(), &mut a_wr87)?;
                        launch_kernel(f_dw88, g_dw, blk_256, 0, stream.handle(), &mut a_dw88_87)?;
                        launch_kernel(f_red, g_wr, blk_256, 0, stream.handle(), &mut a_red)
                    });
                    (a, b)
                };
                match (g84, g88, d85, d88, dpk, w87, w88, c85, c88) {
                    (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(g), Ok(h), Ok(i)) => {
                        t_gu84[r] = a;
                        t_gu88[r] = b;
                        t_dn85[r] = c;
                        t_dn88[r] = d;
                        t_dnpk[r] = e;
                        t_wr87[r] = f;
                        t_wr88[r] = g;
                        t_cmb85[r] = h;
                        t_cmb88[r] = i;
                    }
                    _ => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15B T={t} timing error"));
                        return;
                    }
                }
            }

            let gu84_us = median_f64(&mut t_gu84);
            let gu88_us = median_f64(&mut t_gu88);
            let dn85_us = median_f64(&mut t_dn85);
            let dn88_us = median_f64(&mut t_dn88);
            let dnpk_us = median_f64(&mut t_dnpk);
            let wr87_us = median_f64(&mut t_wr87);
            let wr88_us = median_f64(&mut t_wr88);
            let cmb85_us = median_f64(&mut t_cmb85);
            let cmb88_us = median_f64(&mut t_cmb88);

            println!(
                "  T={t}: gu84={gu84_us:.2}us vs gu88={gu88_us:.2}us ({:.2}x) | dn85={dn85_us:.2}us vs dn88_nt={dn88_us:.2}us ({:.2}x) vs pk_atomic={dnpk_us:.2}us ({:.2}x)",
                gu84_us / gu88_us,
                dn85_us / dn88_us,
                dn85_us / dnpk_us
            );
            println!(
                "          wr87={wr87_us:.2}us vs wr88_nt={wr88_us:.2}us ({:.2}x) | combined(dn+wr+dw): base={cmb85_us:.2}us ({:.2}ms x40) vs nt={cmb88_us:.2}us ({:.2}ms x40, {:.2}x)",
                wr87_us / wr88_us,
                cmb85_us * 40.0 / 1000.0,
                cmb88_us * 40.0 / 1000.0,
                cmb85_us / cmb88_us
            );

            tally.check(
                &format!(
                    "15B w88_moe_gu_m128 T={t}: bytes={gu_byte_diffs}B, max_rel={gu_max_rel:.2e}, nf={gu_nf}, {:.2}x",
                    gu84_us / gu88_us
                ),
                gu_nf == 0 && (gu_byte_diffs == 0 || gu_max_rel < 1e-4),
            );
            tally.check(
                &format!(
                    "15B w88_moe_dn_m128_nt T={t}: BIT-EXACT {dn_nt_diffs}B, {:.2}x | wr_nt res={wr_res_diffs}B sc={wr_sc_diffs}B, combined {:.2}x",
                    dn85_us / dn88_us,
                    cmb85_us / cmb88_us
                ),
                dn_nt_diffs == 0 && wr_res_diffs == 0 && wr_sc_diffs == 0,
            );
            tally.check(
                &format!(
                    "15B w88_moe_dn_m128_pk_atomic T={t}: rel_l2={pk_rel_l2:.2e}, nf={pk_nf}, vs_dn85={:.2}x",
                    dn85_us / dnpk_us
                ),
                pk_nf == 0 && pk_rel_l2 <= 2e-2,
            );
        }
    }

    // ---- 15C: Dense INT8 High-Occupancy w88 vs w83 (T = 256, 1024, 2048) ----
    {
        println!(
            "\n--- 15C: Dense INT8 High-Occupancy w88_dense_i8_*_t128 vs w83 (T = 256, 1024, 2048) ---"
        );
        let f_bf16_83 = match kernels.kernel("ferrite_w83_dense_i8_proj_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_proj_bf16_t128: {e}"));
                return;
            }
        };
        let f_bf16_88 = match kernels.kernel("ferrite_w88_dense_i8_proj_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_dense_i8_proj_bf16_t128: {e}"));
                return;
            }
        };
        let f_f32_83 = match kernels.kernel("ferrite_w83_dense_i8_proj_f32_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_proj_f32_t128: {e}"));
                return;
            }
        };
        let f_f32_88 = match kernels.kernel("ferrite_w88_dense_i8_proj_f32_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_dense_i8_proj_f32_t128: {e}"));
                return;
            }
        };
        let f_rs_83 = match kernels.kernel("ferrite_w83_dense_i8_rowscale_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w83_dense_i8_rowscale_bf16_t128: {e}"));
                return;
            }
        };
        let f_rs_88 = match kernels.kernel("ferrite_w88_dense_i8_rowscale_bf16_t128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_dense_i8_rowscale_bf16_t128: {e}"));
                return;
            }
        };

        const K_MAX: usize = 4096;
        const OUT_MAX: usize = 12288;
        const T_MAX: usize = 2048;
        let cap = align_up(
            T_MAX * K_MAX
                + T_MAX * (K_MAX / 128) * 4
                + OUT_MAX * K_MAX
                + OUT_MAX * (K_MAX / 128) * 2
                + OUT_MAX * 4
                + 2 * (T_MAX * OUT_MAX * 2) // bf16 output (max out=12288*2B = 48MiB; f32 only uses out=2048*4B = 16MiB)
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_MAX);
        let p_xs = arena.take(T_MAX * (K_MAX / 128) * 4);
        let p_w = arena.take(OUT_MAX * K_MAX);
        let p_ws = arena.take(OUT_MAX * (K_MAX / 128) * 2);
        let p_rs = arena.take(OUT_MAX * 4);
        let p_out_a = arena.take(T_MAX * OUT_MAX * 2);
        let p_out_b = arena.take(T_MAX * OUT_MAX * 2);

        let x_host = synth_i8_sym(T_MAX * K_MAX, 0x15C1);
        let xs_host = synth_f32(T_MAX * (K_MAX / 128), 0x15C2, 0.005, 0.02);
        let w_host = synth_i8_sym(OUT_MAX * K_MAX, 0x15C3);
        let ws_host = synth_bf16(OUT_MAX * (K_MAX / 128), 0x15C4, 0.02);
        let rs_host = synth_f32(OUT_MAX, 0x15C5, 5.0e-5, 2.0e-4);

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
            .and_then(|_| htod_slice(rt, stream, p_rs, &rs_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 15C upload: {e}"));
            return;
        }

        #[derive(Clone, Copy)]
        enum DenseKind {
            ProjBf16,
            ProjF32,
            RowscaleBf16,
        }
        let specs = [
            ("gdn_in_proj", 2048usize, 12288usize, 30usize, DenseKind::RowscaleBf16),
            ("gdn_out_proj", 4096usize, 2048usize, 30usize, DenseKind::ProjBf16),
            ("shexp_down", 1024usize, 2048usize, 40usize, DenseKind::ProjF32),
        ];

        println!(
            "  {:>14} | {:>10} | {:>4} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7} | {:>24}",
            "op", "shape", "T", "w83 (us)", "w88 (us)", "w83 xN", "w88 xN", "speedup", "parity"
        );

        for &(op, k_dim, out_dim, calls, kind) in &specs {
            let (f83, f88, p_wsc) = match kind {
                DenseKind::ProjBf16 => (f_bf16_83, f_bf16_88, p_ws),
                DenseKind::ProjF32 => (f_f32_83, f_f32_88, p_ws),
                DenseKind::RowscaleBf16 => (f_rs_83, f_rs_88, p_rs),
            };
            for &t in &[256usize, 1024usize, 2048usize] {
                let mut a83 = KernelArgs::new();
                a83.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_wsc)
                    .push(p_out_a)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g83 = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(128), 1];

                let mut a88 = KernelArgs::new();
                a88.push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_wsc)
                    .push(p_out_b)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);
                let g88 = [(out_dim as u32).div_ceil(128), (t as u32).div_ceil(64), 1];

                if let Err(e) = launch_kernel(f83, g83, blk_256, 0, stream.handle(), &mut a83)
                    .and_then(|_| launch_kernel(f88, g88, blk_256, 0, stream.handle(), &mut a88))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15C {op} T={t} launch: {e}"));
                    return;
                }

                let n_el = t * out_dim;
                let (byte_diffs, max_abs, max_rel, nf) = match kind {
                    DenseKind::ProjF32 => {
                        let oa = match dtoh_vec::<f32>(rt, stream, p_out_a, n_el) {
                            Ok(v) => v,
                            Err(e) => {
                                buf.mark_faulted();
                                stream.mark_faulted();
                                tally.fail(&format!("15C {op} T={t} dtoh a: {e}"));
                                return;
                            }
                        };
                        let ob = match dtoh_vec::<f32>(rt, stream, p_out_b, n_el) {
                            Ok(v) => v,
                            Err(e) => {
                                buf.mark_faulted();
                                stream.mark_faulted();
                                tally.fail(&format!("15C {op} T={t} dtoh b: {e}"));
                                return;
                            }
                        };
                        let bd = diff_bytes_f32(&oa, &ob);
                        let mut ma = 0.0f32;
                        let mut mr = 0.0f32;
                        let mut nfc = 0usize;
                        for (&fa, &fb) in oa.iter().zip(ob.iter()) {
                            if !fa.is_finite() || !fb.is_finite() {
                                nfc += 1;
                            } else {
                                ma = ma.max((fa - fb).abs());
                                mr = mr.max(fa.abs());
                            }
                        }
                        (bd, ma, ma / mr.max(1e-12), nfc)
                    }
                    DenseKind::ProjBf16 | DenseKind::RowscaleBf16 => {
                        let oa = match dtoh_vec::<u16>(rt, stream, p_out_a, n_el) {
                            Ok(v) => v,
                            Err(e) => {
                                buf.mark_faulted();
                                stream.mark_faulted();
                                tally.fail(&format!("15C {op} T={t} dtoh a: {e}"));
                                return;
                            }
                        };
                        let ob = match dtoh_vec::<u16>(rt, stream, p_out_b, n_el) {
                            Ok(v) => v,
                            Err(e) => {
                                buf.mark_faulted();
                                stream.mark_faulted();
                                tally.fail(&format!("15C {op} T={t} dtoh b: {e}"));
                                return;
                            }
                        };
                        let bd = diff_bytes_u16(&oa, &ob);
                        let mut ma = 0.0f32;
                        let mut mr = 0.0f32;
                        let mut nfc = 0usize;
                        for (&ra, &rb) in oa.iter().zip(ob.iter()) {
                            let fa = bf16_to_f32(ra);
                            let fb = bf16_to_f32(rb);
                            if !fa.is_finite() || !fb.is_finite() {
                                nfc += 1;
                            } else {
                                ma = ma.max((fa - fb).abs());
                                mr = mr.max(fa.abs());
                            }
                        }
                        (bd, ma, ma / mr.max(1e-12), nfc)
                    }
                };

                let reps = 20usize;
                let mut t83 = [0.0f64; ROUNDS];
                let mut t88 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r83, r88) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f83, g83, blk_256, &mut a83, 4, reps);
                        let b = time_kernel_us(stream, f88, g88, blk_256, &mut a88, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f88, g88, blk_256, &mut a88, 4, reps);
                        let a = time_kernel_us(stream, f83, g83, blk_256, &mut a83, 4, reps);
                        (a, b)
                    };
                    match (r83, r88) {
                        (Ok(a), Ok(b)) => {
                            t83[r] = a;
                            t88[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("15C {op} T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us83 = median_f64(&mut t83);
                let us88 = median_f64(&mut t88);
                let sp = us83 / us88;
                let shape_lbl = format!("{k_dim}->{out_dim}");
                println!(
                    "  {:>14} | {:>10} | {:>4} | {:>9.2} | {:>9.2} | {:>5.2} ms | {:>5.2} ms | {:>6.2}x | bytes={byte_diffs}B rel={max_rel:.2e}",
                    op,
                    shape_lbl,
                    t,
                    us83,
                    us88,
                    us83 * calls as f64 / 1000.0,
                    us88 * calls as f64 / 1000.0,
                    sp
                );
                tally.check(
                    &format!(
                        "15C w88_dense_t128 {op} ({shape_lbl}) T={t}: bytes={byte_diffs}B, max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && (byte_diffs == 0 || max_rel < 1e-4),
                );
            }
        }
    }

    // ---- 15D: QSA pair_i8 LDS-qf (T = 256, 1024, 2048 at n_sel = 512) ----
    {
        println!(
            "\n--- 15D: QSA pair_i8 LDS-qf (ferrite_w88_attn_qsa_pair_i8_lds vs ferrite_w81_attn_qsa_pair_i8, T = 256, 1024, 2048) ---"
        );
        let f_pair81 = match kernels.kernel("ferrite_w81_attn_qsa_pair_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_attn_qsa_pair_i8: {e}"));
                return;
            }
        };
        let f_pair88 = match kernels.kernel("ferrite_w88_attn_qsa_pair_i8_lds") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_attn_qsa_pair_i8_lds: {e}"));
                return;
            }
        };

        const N_TOTAL_PAGES: usize = 15_000;
        const N_SEL: usize = 512;
        const N_Q_HEADS: usize = 16;
        const N_KV_HEADS: usize = 2;
        const PAGE_SLOTS: usize = 4;
        const HEAD_DIM: usize = 256;
        const QG_WIDTH: usize = 512;
        const T_MAX: usize = 2048;
        const ATTN_SCALE: f32 = 0.0625;

        let kv_bytes = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS * HEAD_DIM;
        let kv_sc_el = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS;
        let q_el = T_MAX * N_Q_HEADS * HEAD_DIM;
        let qg_el = T_MAX * N_Q_HEADS * QG_WIDTH;
        let sel_el = T_MAX * N_SEL;
        let oi8_el = T_MAX * N_Q_HEADS * HEAD_DIM;
        let osc_el = T_MAX * N_Q_HEADS * 2;

        let cap = align_up(
            2 * kv_bytes
                + 2 * kv_sc_el * 4
                + q_el * 2
                + qg_el * 2
                + sel_el * 4
                + T_MAX * 4 * 2
                + 2 * oi8_el
                + 2 * osc_el * 4
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(q_el * 2);
        let p_qg = arena.take(qg_el * 2);
        let p_k_pages = arena.take(kv_bytes);
        let p_k_scales = arena.take(kv_sc_el * 4);
        let p_v_pages = arena.take(kv_bytes);
        let p_v_scales = arena.take(kv_sc_el * 4);
        let p_sel_pages = arena.take(sel_el * 4);
        let p_num_sel = arena.take(T_MAX * 4);
        let p_pos = arena.take(T_MAX * 4);
        let p_oi8_81 = arena.take(oi8_el);
        let p_osc_81 = arena.take(osc_el * 4);
        let p_oi8_88 = arena.take(oi8_el);
        let p_osc_88 = arena.take(osc_el * 4);

        let q_host = synth_bf16(q_el, 0x15D1, 0.75);
        let qg_host = synth_bf16(qg_el, 0x15D2, 1.0);
        let k_pages_host = synth_i8_sym(kv_bytes, 0x15D3);
        let v_pages_host = synth_i8_sym(kv_bytes, 0x15D4);
        let k_scales_host = synth_f32(kv_sc_el, 0x15D5, 0.005, 0.02);
        let v_scales_host = synth_f32(kv_sc_el, 0x15D6, 0.005, 0.02);

        let mut positions_host = Vec::with_capacity(T_MAX);
        let num_sel_host = vec![N_SEL as u32; T_MAX];
        let mut sel_pages_host = vec![0i32; sel_el];
        let mut rng = Rng::new(0x15D7);
        let mut seen_tag = vec![0u32; N_TOTAL_PAGES];
        for tok in 0..T_MAX {
            let pos_q = ((N_TOTAL_PAGES - 1) * PAGE_SLOTS - T_MAX + tok) as u32;
            positions_host.push(pos_q);
            let boundary_page = (pos_q / PAGE_SLOTS as u32) as usize;
            let tag = (tok + 1) as u32;
            let row = &mut sel_pages_host[tok * N_SEL..(tok + 1) * N_SEL];
            let mut filled = 0usize;
            while filled < N_SEL - 1 {
                let cand = (rng.next_u64() as usize) % boundary_page;
                if seen_tag[cand] != tag {
                    seen_tag[cand] = tag;
                    row[filled] = cand as i32;
                    filled += 1;
                }
            }
            row[N_SEL - 1] = boundary_page as i32;
            row.sort_unstable();
        }

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_qg, &qg_host))
            .and_then(|_| htod_slice(rt, stream, p_k_pages, &k_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_k_scales, &k_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_v_pages, &v_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_v_scales, &v_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_sel_pages, &sel_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_num_sel, &num_sel_host))
            .and_then(|_| htod_slice(rt, stream, p_pos, &positions_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 15D upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7} | {:>32}",
            "T", "w81 (us)", "w88 (us)", "w81 x10", "w88 x10", "speedup", "parity"
        );

        for &t in &[256usize, 1024usize, 2048usize] {
            let g_pair = [N_KV_HEADS as u32, (t as u32).div_ceil(2), 1];
            let mut a81 = KernelArgs::new();
            a81.push(p_q)
                .push(p_qg)
                .push(p_k_pages)
                .push(p_k_scales)
                .push(p_v_pages)
                .push(p_v_scales)
                .push(p_sel_pages)
                .push(p_num_sel)
                .push(p_pos)
                .push(p_oi8_81)
                .push(p_osc_81)
                .push(ATTN_SCALE)
                .push(t as u32);

            let mut a88 = KernelArgs::new();
            a88.push(p_q)
                .push(p_qg)
                .push(p_k_pages)
                .push(p_k_scales)
                .push(p_v_pages)
                .push(p_v_scales)
                .push(p_sel_pages)
                .push(p_num_sel)
                .push(p_pos)
                .push(p_oi8_88)
                .push(p_osc_88)
                .push(ATTN_SCALE)
                .push(t as u32);

            if let Err(e) = launch_kernel(f_pair81, g_pair, blk_32, 0, stream.handle(), &mut a81)
                .and_then(|_| launch_kernel(f_pair88, g_pair, blk_32, 0, stream.handle(), &mut a88))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15D T={t} launch: {e}"));
                return;
            }

            let oi8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_81, t * N_Q_HEADS * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15D T={t} dtoh oi8_81: {e}"));
                    return;
                }
            };
            let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_88, t * N_Q_HEADS * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15D T={t} dtoh oi8_88: {e}"));
                    return;
                }
            };
            let osc_a = match dtoh_vec::<f32>(rt, stream, p_osc_81, t * N_Q_HEADS * 2) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15D T={t} dtoh osc_81: {e}"));
                    return;
                }
            };
            let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_88, t * N_Q_HEADS * 2) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15D T={t} dtoh osc_88: {e}"));
                    return;
                }
            };

            let i8_bytes = diff_bytes_i8(&oi8_a, &oi8_b);
            let mut max_i8_diff = 0i32;
            for (&a, &b) in oi8_a.iter().zip(oi8_b.iter()) {
                max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
            }
            let mut nf = 0usize;
            let mut max_sc_rel = 0.0f32;
            for (&sa, &sb) in osc_a.iter().zip(osc_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                }
            }

            let reps = 15usize;
            let mut t81 = [0.0f64; ROUNDS];
            let mut t88 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r81, r88) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_pair81, g_pair, blk_32, &mut a81, 4, reps);
                    let b = time_kernel_us(stream, f_pair88, g_pair, blk_32, &mut a88, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_pair88, g_pair, blk_32, &mut a88, 4, reps);
                    let a = time_kernel_us(stream, f_pair81, g_pair, blk_32, &mut a81, 4, reps);
                    (a, b)
                };
                match (r81, r88) {
                    (Ok(a), Ok(b)) => {
                        t81[r] = a;
                        t88[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15D T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us81 = median_f64(&mut t81);
            let us88 = median_f64(&mut t88);
            let sp = us81 / us88;
            println!(
                "  {:>4} | {:>9.2} | {:>9.2} | {:>5.2} ms | {:>5.2} ms | {:>6.2}x | i8_diff={max_i8_diff} ({i8_bytes}B) sc_rel={max_sc_rel:.2e}",
                t,
                us81,
                us88,
                us81 * 10.0 / 1000.0,
                us88 * 10.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "15D w88_qsa_pair_i8_lds T={t}: max_i8={max_i8_diff} ({i8_bytes}B), sc_rel={max_sc_rel:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_i8_diff <= 1 && max_sc_rel <= 1e-4,
            );
        }
    }

    // ---- 15E: GDN Chunked WY 4-way V-Split (T = 256, 1024, 2048) ----
    {
        println!(
            "\n--- 15E: GDN Chunked WY 4-way V-Split (ferrite_w88_gdn_wy_scan_c64_v4 vs ferrite_w81_gdn_wy_scan_c64, T = 256, 1024, 2048) ---"
        );
        let f_wy81 = match kernels.kernel("ferrite_w81_gdn_wy_scan_c64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_gdn_wy_scan_c64: {e}"));
                return;
            }
        };
        let f_wy88 = match kernels.kernel("ferrite_w88_gdn_wy_scan_c64_v4") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_gdn_wy_scan_c64_v4: {e}"));
                return;
            }
        };

        const N_K_HEADS: usize = 16;
        const N_V_HEADS: usize = 32;
        const HEAD_DIM: usize = 128;
        const CONV_CH: usize = 8192;
        const V_DIM: usize = N_V_HEADS * HEAD_DIM;
        const STATE_EL: usize = N_V_HEADS * HEAD_DIM * HEAD_DIM;
        const T_MAX: usize = 2048;
        let q_scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();

        let cap = align_up(
            std::mem::size_of::<StepControlSlot>()
                + T_MAX * CONV_CH * 2 // conv_out
                + T_MAX * N_V_HEADS * 4 // wy_g
                + T_MAX * N_V_HEADS * 4 // wy_beta
                + T_MAX * N_V_HEADS * 64 * 2 // wy_a
                + 2 * (STATE_EL * 4) // state x 2
                + 2 * (T_MAX * V_DIM * 2) // orow x 2
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15E VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_ctrl = arena.take(std::mem::size_of::<StepControlSlot>());
        let p_conv = arena.take(T_MAX * CONV_CH * 2);
        let p_wy_g = arena.take(T_MAX * N_V_HEADS * 4);
        let p_wy_beta = arena.take(T_MAX * N_V_HEADS * 4);
        let p_wy_a = arena.take(T_MAX * N_V_HEADS * 64 * 2);
        let p_state_81 = arena.take(STATE_EL * 4);
        let p_state_88 = arena.take(STATE_EL * 4);
        let p_orow_81 = arena.take(T_MAX * V_DIM * 2);
        let p_orow_88 = arena.take(T_MAX * V_DIM * 2);

        let conv_host = synth_bf16(T_MAX * CONV_CH, 0x15E1, 0.25);
        let wy_g_host = synth_f32(T_MAX * N_V_HEADS, 0x15E2, -0.5, -0.05);
        let wy_beta_host = synth_f32(T_MAX * N_V_HEADS, 0x15E3, 0.02, 0.25);
        let wy_a_host = synth_bf16(T_MAX * N_V_HEADS * 64, 0x15E4, 0.15);
        let state_init = synth_f32(STATE_EL, 0x15E5, -0.15, 0.15);

        if let Err(e) = htod_slice(rt, stream, p_conv, &conv_host)
            .and_then(|_| htod_slice(rt, stream, p_wy_g, &wy_g_host))
            .and_then(|_| htod_slice(rt, stream, p_wy_beta, &wy_beta_host))
            .and_then(|_| htod_slice(rt, stream, p_wy_a, &wy_a_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 15E upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7} | {:>34}",
            "T", "w81 (us)", "w88 (us)", "w81 x30", "w88 x30", "speedup", "parity"
        );

        let g81 = [2u32, N_V_HEADS as u32, 1];
        let g88 = [4u32, N_V_HEADS as u32, 1];
        for &t in &[256usize, 1024usize, 2048usize] {
            let ctrl = StepControlSlot {
                batch_tokens: t as u32,
                ..StepControlSlot::default()
            };
            let mut a81 = KernelArgs::new();
            a81.push(p_ctrl)
                .push(p_conv)
                .push(p_wy_g)
                .push(p_wy_beta)
                .push(p_wy_a)
                .push(p_state_81)
                .push(p_orow_81)
                .push(N_K_HEADS as u32)
                .push(N_V_HEADS as u32)
                .push(CONV_CH as u32)
                .push(q_scale);

            let mut a88 = KernelArgs::new();
            a88.push(p_ctrl)
                .push(p_conv)
                .push(p_wy_g)
                .push(p_wy_beta)
                .push(p_wy_a)
                .push(p_state_88)
                .push(p_orow_88)
                .push(N_K_HEADS as u32)
                .push(N_V_HEADS as u32)
                .push(CONV_CH as u32)
                .push(q_scale);

            if let Err(e) = htod_slice(rt, stream, p_ctrl, &[ctrl])
                .and_then(|_| htod_slice(rt, stream, p_state_81, &state_init))
                .and_then(|_| htod_slice(rt, stream, p_state_88, &state_init))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_wy81, g81, blk_256, 0, stream.handle(), &mut a81))
                .and_then(|_| launch_kernel(f_wy88, g88, blk_256, 0, stream.handle(), &mut a88))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15E T={t} parity launch: {e}"));
                return;
            }

            let orow_a = match dtoh_vec::<u16>(rt, stream, p_orow_81, t * V_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15E T={t} dtoh orow_81: {e}"));
                    return;
                }
            };
            let orow_b = match dtoh_vec::<u16>(rt, stream, p_orow_88, t * V_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15E T={t} dtoh orow_88: {e}"));
                    return;
                }
            };
            let st_a = match dtoh_vec::<f32>(rt, stream, p_state_81, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15E T={t} dtoh state_81: {e}"));
                    return;
                }
            };
            let st_b = match dtoh_vec::<f32>(rt, stream, p_state_88, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15E T={t} dtoh state_88: {e}"));
                    return;
                }
            };

            let orow_bytes = diff_bytes_u16(&orow_a, &orow_b);
            let st_bytes = diff_bytes_f32(&st_a, &st_b);
            let mut nf = 0usize;
            let mut max_abs_orow = 0.0f32;
            for (&ra, &rb) in orow_a.iter().zip(orow_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs_orow = max_abs_orow.max((fa - fb).abs());
                }
            }
            let mut max_abs_st = 0.0f32;
            for (&fa, &fb) in st_a.iter().zip(st_b.iter()) {
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs_st = max_abs_st.max((fa - fb).abs());
                }
            }

            let reps = 15usize;
            let mut t81 = [0.0f64; ROUNDS];
            let mut t88 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r81, r88) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_wy81, g81, blk_256, &mut a81, 4, reps);
                    let b = time_kernel_us(stream, f_wy88, g88, blk_256, &mut a88, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_wy88, g88, blk_256, &mut a88, 4, reps);
                    let a = time_kernel_us(stream, f_wy81, g81, blk_256, &mut a81, 4, reps);
                    (a, b)
                };
                match (r81, r88) {
                    (Ok(a), Ok(b)) => {
                        t81[r] = a;
                        t88[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15E T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us81 = median_f64(&mut t81);
            let us88 = median_f64(&mut t88);
            let sp = us81 / us88;
            println!(
                "  {:>4} | {:>9.2} | {:>9.2} | {:>5.2} ms | {:>5.2} ms | {:>6.2}x | orow={orow_bytes}B({max_abs_orow:.2e}) st={st_bytes}B({max_abs_st:.2e})",
                t,
                us81,
                us88,
                us81 * 30.0 / 1000.0,
                us88 * 30.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "15E w88_gdn_wy_scan_c64_v4 T={t}: orow_abs={max_abs_orow:.2e} ({orow_bytes}B), st_abs={max_abs_st:.2e} ({st_bytes}B), nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_abs_orow < 1e-4 && max_abs_st < 1e-4,
            );
        }
    }

    // ---- 15F: On-GPU LM-Head Top-64 (T = 1, 8, n_chunks = 7753) ----
    {
        println!(
            "\n--- 15F: On-GPU LM-Head Top-64 (ferrite_w88_lm_head_reduce_topk64, n_chunks = 7753) ---"
        );
        let f_topk = match kernels.kernel("ferrite_w88_lm_head_reduce_topk64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w88_lm_head_reduce_topk64: {e}"));
                return;
            }
        };

        const N_CHUNKS: usize = 7753;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * N_CHUNKS * 4 // partial_logits
                + T_MAX * N_CHUNKS * 4 // partial_ids
                + T_MAX * 64 * 4 // out_topk_logits
                + T_MAX * 64 * 4 // out_topk_ids
                + T_MAX * 4 // out_argmax_logits
                + T_MAX * 4 // out_argmax_ids
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 15F VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_part_l = arena.take(T_MAX * N_CHUNKS * 4);
        let p_part_id = arena.take(T_MAX * N_CHUNKS * 4);
        let p_topk_l = arena.take(T_MAX * 64 * 4);
        let p_topk_id = arena.take(T_MAX * 64 * 4);
        let p_arg_l = arena.take(T_MAX * 4);
        let p_arg_id = arena.take(T_MAX * 4);

        #[derive(Clone, Copy)]
        enum TopkCase {
            Wave0Lane0Cluster,
            TiesNanNegInf,
            LessThan64Valid,
            AllInvalid,
            NullArgmaxPtrs,
            T8MixedAndRandom,
        }

        let build_fixture = |t_total: usize, kind: TopkCase, seed: u64| -> (Vec<f32>, Vec<i32>) {
            let mut rng = Rng::new(seed);
            let mut logits = vec![0.0f32; t_total * N_CHUNKS];
            let mut ids = vec![0i32; t_total * N_CHUNKS];
            for row in 0..t_total {
                let off = row * N_CHUNKS;
                for c in 0..N_CHUNKS {
                    logits[off + c] = rng.next_f32_range(-12.0, 12.0);
                    ids[off + c] = (c as i32) * 32 + ((rng.next_u32() % 31) as i32);
                }

                let eff = match kind {
                    TopkCase::T8MixedAndRandom => match row {
                        0 => TopkCase::Wave0Lane0Cluster,
                        1 => TopkCase::TiesNanNegInf,
                        2 => TopkCase::LessThan64Valid,
                        3 => TopkCase::AllInvalid,
                        _ => TopkCase::NullArgmaxPtrs, // realistic random + minor NaN/neg1
                    },
                    other => other,
                };

                match eff {
                    TopkCase::Wave0Lane0Cluster => {
                        // Cluster all top-64 entries inside wave 0, including all 31 lane-0 slots (c % 256 == 0).
                        let mut placed = 0usize;
                        for k in 0..31 {
                            let c = k * 256; // wave 0, lane 0
                            logits[off + c] = 50.0 + (64 - placed) as f32 * 0.25;
                            ids[off + c] = 10_000 + placed as i32;
                            placed += 1;
                        }
                        for k in 0..33 {
                            let c = (k / 31) * 256 + 1 + (k % 31); // wave 0, lanes 1..31
                            logits[off + c] = 50.0 + (64 - placed) as f32 * 0.25;
                            ids[off + c] = 10_000 + placed as i32;
                            placed += 1;
                        }
                    }
                    TopkCase::TiesNanNegInf => {
                        // NaN with valid ids + -1 ids with huge logits
                        for &nc in &[17usize, 256, 4097, 7752] {
                            logits[off + nc] = f32::NAN;
                            ids[off + nc] = nc as i32;
                        }
                        for &ic in &[5usize, 300, 4000, 7001] {
                            logits[off + ic] = 999.0;
                            ids[off + ic] = -1;
                        }
                        // Cross-wave tie: higher chunk has lower id -> lower id must beat higher id.
                        logits[off + 100] = 25.5;
                        ids[off + 100] = 80_000;
                        logits[off + 5000] = 25.5;
                        ids[off + 5000] = 12_345;
                        // Signed zero tie: -0.0 == +0.0 -> lower id wins.
                        logits[off + 64] = -0.0;
                        ids[off + 64] = 900;
                        logits[off + 512] = 0.0;
                        ids[off + 512] = 450;
                        // -INFINITY valid entries (must beat id=-1 and tie-break by lower id)
                        logits[off + 333] = f32::NEG_INFINITY;
                        ids[off + 333] = 240_002;
                        logits[off + 444] = f32::NEG_INFINITY;
                        ids[off + 444] = 240_001;
                    }
                    TopkCase::LessThan64Valid => {
                        // Only 17 valid entries (including 3 valid -INFINITY entries); rest are NaN or id = -1.
                        for c in 0..N_CHUNKS {
                            if c % 2 == 0 {
                                logits[off + c] = f32::NAN;
                                ids[off + c] = c as i32;
                            } else {
                                logits[off + c] = 500.0;
                                ids[off + c] = -1;
                            }
                        }
                        for i in 0..17usize {
                            let c = i * 451 + 3;
                            logits[off + c] = if i < 3 {
                                f32::NEG_INFINITY
                            } else if i == 5 || i == 6 {
                                4.5 // tie!
                            } else {
                                -10.0 + (i as f32) * 1.25
                            };
                            ids[off + c] = (17 - i) as i32 * 100;
                        }
                    }
                    TopkCase::AllInvalid => {
                        for c in 0..N_CHUNKS {
                            if c % 2 == 0 {
                                logits[off + c] = f32::NAN;
                                ids[off + c] = (c * 32) as i32;
                            } else {
                                logits[off + c] = 50.0;
                                ids[off + c] = -1;
                            }
                        }
                    }
                    TopkCase::NullArgmaxPtrs | TopkCase::T8MixedAndRandom => {
                        // Realistic random logits with a few boundary NaN/neg1 slots.
                        logits[off + 7752] = f32::NAN;
                        ids[off + 7752] = 248_000;
                        logits[off + 4095] = 888.0;
                        ids[off + 4095] = -1;
                    }
                }
            }
            (logits, ids)
        };

        let cases_15f = [
            (1usize, TopkCase::Wave0Lane0Cluster, false, "T=1 wave0_lane0", 0x15F1u64),
            (1usize, TopkCase::TiesNanNegInf, false, "T=1 ties+nan+ninf", 0x15F2u64),
            (1usize, TopkCase::LessThan64Valid, false, "T=1 lt64_valid(17)", 0x15F3u64),
            (1usize, TopkCase::AllInvalid, false, "T=1 all_invalid", 0x15F4u64),
            (1usize, TopkCase::NullArgmaxPtrs, true, "T=1 null_argmax", 0x15F5u64),
            (8usize, TopkCase::T8MixedAndRandom, false, "T=8 mixed+random", 0x15F6u64),
        ];

        for &(t_total, kind, null_argmax, label, seed) in &cases_15f {
            let (part_l, part_id) = build_fixture(t_total, kind, seed);
            let (cpu_l, cpu_id) = cpu_lm_head_topk64(&part_l, &part_id, N_CHUNKS, t_total);

            if let Err(e) = htod_slice(rt, stream, p_part_l, &part_l)
                .and_then(|_| htod_slice(rt, stream, p_part_id, &part_id))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15F {label} upload: {e}"));
                return;
            }

            let g_topk = [t_total as u32, 1, 1];
            let mut a_topk = KernelArgs::new();
            a_topk
                .push(p_part_l)
                .push(p_part_id)
                .push(p_topk_l)
                .push(p_topk_id)
                .push(if null_argmax { 0u64 } else { p_arg_l })
                .push(if null_argmax { 0u64 } else { p_arg_id })
                .push(N_CHUNKS as u32)
                .push(t_total as u32);

            if let Err(e) = launch_kernel(f_topk, g_topk, blk_256, 0, stream.handle(), &mut a_topk)
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("15F {label} launch: {e}"));
                return;
            }

            let gpu_topk_l = match dtoh_vec::<f32>(rt, stream, p_topk_l, t_total * 64) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15F {label} dtoh topk_logits: {e}"));
                    return;
                }
            };
            let gpu_topk_id = match dtoh_vec::<i32>(rt, stream, p_topk_id, t_total * 64) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("15F {label} dtoh topk_ids: {e}"));
                    return;
                }
            };

            let id_diffs = gpu_topk_id
                .iter()
                .zip(cpu_id.iter())
                .filter(|(g, c)| g != c)
                .count();
            let logit_diffs = diff_bytes_f32(&gpu_topk_l, &cpu_l);

            let mut argmax_diffs = 0usize;
            if !null_argmax {
                let gpu_arg_l = match dtoh_vec::<f32>(rt, stream, p_arg_l, t_total) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15F {label} dtoh argmax_logits: {e}"));
                        return;
                    }
                };
                let gpu_arg_id = match dtoh_vec::<i32>(rt, stream, p_arg_id, t_total) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15F {label} dtoh argmax_ids: {e}"));
                        return;
                    }
                };
                for row in 0..t_total {
                    if gpu_arg_id[row] != gpu_topk_id[row * 64]
                        || gpu_arg_l[row].to_bits() != gpu_topk_l[row * 64].to_bits()
                    {
                        argmax_diffs += 1;
                    }
                }
            }

            let mut t_us = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                match time_kernel_us(stream, f_topk, g_topk, blk_256, &mut a_topk, 4, 50) {
                    Ok(us) => t_us[r] = us,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("15F {label} timing: {e}"));
                        return;
                    }
                }
            }
            let us = median_f64(&mut t_us);
            println!(
                "  {label:>20}: id_diffs={id_diffs}, logit_diffs={logit_diffs}B, argmax_diffs={argmax_diffs}, time={us:.2} us"
            );
            tally.check(
                &format!(
                    "15F w88_lm_head_reduce_topk64 {label}: id_diffs={id_diffs}, logit_diffs={logit_diffs}B, argmax_diffs={argmax_diffs}, {us:.2}us"
                ),
                id_diffs == 0 && logit_diffs == 0 && argmax_diffs == 0,
            );
        }
    }
}

// ===========================================================================
// Suite 16: Wave 89 DFlash2 Split-KV GQA-8 Attention + conv_proj out=512 WMMA
// ===========================================================================

fn run_suite16_w89(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 16: Wave 89 DFlash2 Split-KV GQA-8 Attention + conv_proj out=512 WMMA ==="
    );
    let blk_256 = [256u32, 1, 1];
    let blk_128 = [128u32, 1, 1];

    // ---- 16A: DFlash2 Split-KV GQA-8 Attention ----
    {
        println!(
            "\n--- 16A: DFlash2 Split-KV GQA-8 Attention (ferrite_w89_dflash_cross_self_attn_gqa8_splitkv + combine_fwht_i8 vs w87) ---"
        );
        let f_w87 = match kernels.kernel("ferrite_w87_dflash_cross_self_attn_gqa8_h128") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w87_dflash_cross_self_attn_gqa8_h128: {e}"));
                return;
            }
        };
        let f_splitkv = match kernels.kernel("ferrite_w89_dflash_cross_self_attn_gqa8_splitkv") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w89_dflash_cross_self_attn_gqa8_splitkv: {e}"));
                return;
            }
        };
        let f_combine = match kernels.kernel("ferrite_w89_dflash_splitkv_combine_fwht_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w89_dflash_splitkv_combine_fwht_i8: {e}"));
                return;
            }
        };

        const N_BLOCK: usize = 8;
        const N_Q: usize = 16;
        const N_KV: usize = 2;
        const HEAD_DIM: usize = 128;
        const MAX_CTX: usize = 2048;
        const N_SPLITS: usize = 4;
        const CAUSAL_BLK: u32 = 1;
        let scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();

        let cap = align_up(
            N_BLOCK * N_Q * HEAD_DIM * 2 // q
                + (MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2 // kc
                + (MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2 // vc
                + N_SPLITS * N_BLOCK * N_Q * HEAD_DIM * 4 // part_o
                + N_SPLITS * N_BLOCK * N_Q * 2 * 4 // part_ml
                + 2 * (N_BLOCK * N_Q * HEAD_DIM * 2) // out_bf16 x 2
                + 2 * (N_BLOCK * N_Q * HEAD_DIM) // out_i8 x 2
                + 2 * (N_BLOCK * N_Q * 4) // out_scales x 2
                + 16 // desc_w87 ([u64; 2])
                + 64 // n_ctx_p
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 16A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_kc = arena.take((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2);
        let p_vc = arena.take((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM * 2);
        let p_part_o = arena.take(N_SPLITS * N_BLOCK * N_Q * HEAD_DIM * 4);
        let p_part_ml = arena.take(N_SPLITS * N_BLOCK * N_Q * 2 * 4);
        let p_out_bf16_w87 = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_out_bf16_w89 = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
        let p_ai8_w87 = arena.take(N_BLOCK * N_Q * HEAD_DIM);
        let p_ai8_w89 = arena.take(N_BLOCK * N_Q * HEAD_DIM);
        let p_as_w87 = arena.take(N_BLOCK * N_Q * 4);
        let p_as_w89 = arena.take(N_BLOCK * N_Q * 4);
        let p_desc_w87 = arena.take(16);
        let p_n_ctx = arena.take(64);

        let q_host = synth_bf16(N_BLOCK * N_Q * HEAD_DIM, 0x16A1, 1.0);
        let kc_host = synth_bf16((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM, 0x16A2, 1.0);
        let vc_host = synth_bf16((MAX_CTX + N_BLOCK) * N_KV * HEAD_DIM, 0x16A3, 0.25);
        let desc_w87 = [p_ai8_w87, p_as_w87];

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_kc, &kc_host))
            .and_then(|_| htod_slice(rt, stream, p_vc, &vc_host))
            .and_then(|_| htod_slice(rt, stream, p_desc_w87, &desc_w87))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 16A upload: {e}"));
            return;
        }

        println!(
            "  {:>7} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>30}",
            "ctx_len", "mode", "w87(us)", "w89(us)", "w87 x5", "w89 x5", "speedup", "parity"
        );

        let g_w87 = [N_KV as u32, N_BLOCK as u32, 1];
        let g_split = [N_KV as u32, N_BLOCK as u32, N_SPLITS as u32];
        let g_comb = [N_KV as u32, N_BLOCK as u32, 1];

        for &ctx_len in &[0usize, 256usize, 1024usize, 2048usize] {
            if let Err(e) = htod_slice(rt, stream, p_n_ctx, &[ctx_len as u32])
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("16A ctx={ctx_len} upload n_ctx: {e}"));
                return;
            }

            let mut a_split = KernelArgs::new();
            a_split
                .push(p_q)
                .push(p_kc)
                .push(p_vc)
                .push(0u64)
                .push(0u64)
                .push(p_n_ctx)
                .push(p_part_o)
                .push(p_part_ml)
                .push(N_BLOCK as u32)
                .push(N_SPLITS as u32)
                .push(CAUSAL_BLK)
                .push(scale);

            // Mode 1: BF16 output
            {
                let mut a_w87 = KernelArgs::new();
                a_w87
                    .push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_out_bf16_w87)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(N_BLOCK as u32)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                let mut a_comb = KernelArgs::new();
                a_comb
                    .push(p_part_o)
                    .push(p_part_ml)
                    .push(0u64)
                    .push(0u64)
                    .push(p_out_bf16_w89)
                    .push(N_BLOCK as u32)
                    .push(N_SPLITS as u32);

                if let Err(e) = launch_kernel(f_w87, g_w87, blk_256, 0, stream.handle(), &mut a_w87)
                    .and_then(|_| {
                        launch_kernel(f_splitkv, g_split, blk_256, 0, stream.handle(), &mut a_split)
                    })
                    .and_then(|_| {
                        launch_kernel(f_combine, g_comb, blk_256, 0, stream.handle(), &mut a_comb)
                    })
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("16A ctx={ctx_len} bf16 launch: {e}"));
                    return;
                }

                let out_w87 =
                    match dtoh_vec::<u16>(rt, stream, p_out_bf16_w87, N_BLOCK * N_Q * HEAD_DIM) {
                        Ok(v) => v,
                        Err(e) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("16A ctx={ctx_len} dtoh out_bf16_w87: {e}"));
                            return;
                        }
                    };
                let out_w89 =
                    match dtoh_vec::<u16>(rt, stream, p_out_bf16_w89, N_BLOCK * N_Q * HEAD_DIM) {
                        Ok(v) => v,
                        Err(e) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("16A ctx={ctx_len} dtoh out_bf16_w89: {e}"));
                            return;
                        }
                    };

                let mut max_abs = 0.0f32;
                let mut nf = 0usize;
                for (&ra, &rb) in out_w87.iter().zip(out_w89.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((fa - fb).abs());
                    }
                }

                let reps = 25usize;
                let mut t_87 = [0.0f64; ROUNDS];
                let mut t_89 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r87, r89) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_w87, g_w87, blk_256, &mut a_w87, 4, reps);
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(
                                f_splitkv,
                                g_split,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_split,
                            )?;
                            launch_kernel(
                                f_combine,
                                g_comb,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_comb,
                            )
                        });
                        (a, b)
                    } else {
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(
                                f_splitkv,
                                g_split,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_split,
                            )?;
                            launch_kernel(
                                f_combine,
                                g_comb,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_comb,
                            )
                        });
                        let a = time_kernel_us(stream, f_w87, g_w87, blk_256, &mut a_w87, 4, reps);
                        (a, b)
                    };
                    match (r87, r89) {
                        (Ok(a), Ok(b)) => {
                            t_87[r] = a;
                            t_89[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("16A ctx={ctx_len} bf16 timing: {e}"));
                            return;
                        }
                    }
                }
                let us87 = median_f64(&mut t_87);
                let us89 = median_f64(&mut t_89);
                let sp = us87 / us89;
                println!(
                    "  {:>7} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, nf={nf}",
                    ctx_len,
                    "bf16",
                    us87,
                    us89,
                    us87 * 5.0,
                    us89 * 5.0,
                    sp
                );
                tally.check(
                    &format!(
                        "16A dflash_gqa8_splitkv ctx={ctx_len} bf16: max_abs={max_abs:.2e}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && max_abs < 1e-4,
                );
            }

            // Mode 2: Fused FWHT-128 + i8 quant
            {
                let n_block_fused = (N_BLOCK as u32) | 0x8000_0000u32;
                let mut a_w87 = KernelArgs::new();
                a_w87
                    .push(p_q)
                    .push(p_kc)
                    .push(p_vc)
                    .push(p_desc_w87)
                    .push(scale)
                    .push(p_n_ctx)
                    .push(n_block_fused)
                    .push(N_Q as u32)
                    .push(N_KV as u32);

                let mut a_comb = KernelArgs::new();
                a_comb
                    .push(p_part_o)
                    .push(p_part_ml)
                    .push(p_ai8_w89)
                    .push(p_as_w89)
                    .push(0u64)
                    .push(N_BLOCK as u32)
                    .push(N_SPLITS as u32);

                if let Err(e) = launch_kernel(f_w87, g_w87, blk_256, 0, stream.handle(), &mut a_w87)
                    .and_then(|_| {
                        launch_kernel(f_splitkv, g_split, blk_256, 0, stream.handle(), &mut a_split)
                    })
                    .and_then(|_| {
                        launch_kernel(f_combine, g_comb, blk_256, 0, stream.handle(), &mut a_comb)
                    })
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("16A ctx={ctx_len} fwht_i8 launch: {e}"));
                    return;
                }

                let i8_87 = match dtoh_vec::<i8>(rt, stream, p_ai8_w87, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("16A ctx={ctx_len} dtoh ai8_w87: {e}"));
                        return;
                    }
                };
                let i8_89 = match dtoh_vec::<i8>(rt, stream, p_ai8_w89, N_BLOCK * N_Q * HEAD_DIM) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("16A ctx={ctx_len} dtoh ai8_w89: {e}"));
                        return;
                    }
                };
                let sc_87 = match dtoh_vec::<f32>(rt, stream, p_as_w87, N_BLOCK * N_Q) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("16A ctx={ctx_len} dtoh as_w87: {e}"));
                        return;
                    }
                };
                let sc_89 = match dtoh_vec::<f32>(rt, stream, p_as_w89, N_BLOCK * N_Q) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("16A ctx={ctx_len} dtoh as_w89: {e}"));
                        return;
                    }
                };

                let mut max_i8_diff = 0i32;
                for (&a, &b) in i8_87.iter().zip(i8_89.iter()) {
                    max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
                }
                let mut nf = 0usize;
                let mut max_sc_rel = 0.0f32;
                for (&sa, &sb) in sc_87.iter().zip(sc_89.iter()) {
                    if !sa.is_finite() || !sb.is_finite() {
                        nf += 1;
                    } else {
                        max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                    }
                }

                let reps = 25usize;
                let mut t_87 = [0.0f64; ROUNDS];
                let mut t_89 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r87, r89) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_w87, g_w87, blk_256, &mut a_w87, 4, reps);
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(
                                f_splitkv,
                                g_split,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_split,
                            )?;
                            launch_kernel(
                                f_combine,
                                g_comb,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_comb,
                            )
                        });
                        (a, b)
                    } else {
                        let b = time_closure_us(stream, 4, reps, || {
                            launch_kernel(
                                f_splitkv,
                                g_split,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_split,
                            )?;
                            launch_kernel(
                                f_combine,
                                g_comb,
                                blk_256,
                                0,
                                stream.handle(),
                                &mut a_comb,
                            )
                        });
                        let a = time_kernel_us(stream, f_w87, g_w87, blk_256, &mut a_w87, 4, reps);
                        (a, b)
                    };
                    match (r87, r89) {
                        (Ok(a), Ok(b)) => {
                            t_87[r] = a;
                            t_89[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("16A ctx={ctx_len} fwht_i8 timing: {e}"));
                            return;
                        }
                    }
                }
                let us87 = median_f64(&mut t_87);
                let us89 = median_f64(&mut t_89);
                let sp = us87 / us89;
                println!(
                    "  {:>7} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}",
                    ctx_len,
                    "fwht_i8",
                    us87,
                    us89,
                    us87 * 5.0,
                    us89 * 5.0,
                    sp
                );
                tally.check(
                    &format!(
                        "16A dflash_gqa8_splitkv ctx={ctx_len} fwht_i8: i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && max_i8_diff <= 1 && max_sc_rel < 1e-3,
                );
            }
        }
    }

    // ---- 16B: DFlash2 conv_proj out_dim=512 WMMA vs scalar ----
    {
        println!(
            "\n--- 16B: DFlash2 conv_proj out_dim=512 WMMA (ferrite_dflash_bf16_gemm_t8 WMMA vs scalar, in=2048, out=512, T=8) ---"
        );
        let f_gemm = match kernels.kernel("ferrite_dflash_bf16_gemm_t8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dflash_bf16_gemm_t8: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const OUT_DIM: usize = 512;
        const T_ROWS: usize = 8;

        let cap = align_up(
            T_ROWS * K_DIM * 2 // x
                + OUT_DIM * K_DIM * 2 // w
                + 2 * (T_ROWS * OUT_DIM * 2) // out_scalar, out_wmma
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 16B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_ROWS * K_DIM * 2);
        let p_w = arena.take(OUT_DIM * K_DIM * 2);
        let p_out_sc = arena.take(T_ROWS * OUT_DIM * 2);
        let p_out_wm = arena.take(T_ROWS * OUT_DIM * 2);

        let x_host = synth_bf16(T_ROWS * K_DIM, 0x16B1, 0.5);
        let w_host = synth_bf16(OUT_DIM * K_DIM, 0x16B2, 0.25);

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 16B upload: {e}"));
            return;
        }

        let g_sc = [((OUT_DIM + 3) / 4) as u32, 1, 1];
        let g_wm = [(OUT_DIM / 16) as u32, 1, 1];

        let mut a_sc = KernelArgs::new();
        a_sc.push(p_x)
            .push(p_w)
            .push(p_out_sc)
            .push(K_DIM as u32)
            .push(OUT_DIM as u32)
            .push(T_ROWS as u32);

        let mut a_wm = KernelArgs::new();
        a_wm.push(p_x)
            .push(p_w)
            .push(p_out_wm)
            .push(K_DIM as u32)
            .push(OUT_DIM as u32)
            .push(T_ROWS as u32);

        if let Err(e) = launch_kernel(f_gemm, g_sc, blk_128, 0, stream.handle(), &mut a_sc)
            .and_then(|_| launch_kernel(f_gemm, g_wm, blk_256, 4096, stream.handle(), &mut a_wm))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("16B launch: {e}"));
            return;
        }

        let out_sc = match dtoh_vec::<u16>(rt, stream, p_out_sc, T_ROWS * OUT_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("16B dtoh out_sc: {e}"));
                return;
            }
        };
        let out_wm = match dtoh_vec::<u16>(rt, stream, p_out_wm, T_ROWS * OUT_DIM) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("16B dtoh out_wm: {e}"));
                return;
            }
        };

        let mut max_abs = 0.0f32;
        let mut nf = 0usize;
        for (&ra, &rb) in out_sc.iter().zip(out_wm.iter()) {
            let fa = bf16_to_f32(ra);
            let fb = bf16_to_f32(rb);
            if !fa.is_finite() || !fb.is_finite() {
                nf += 1;
            } else {
                max_abs = max_abs.max((fa - fb).abs());
            }
        }

        let reps = 50usize;
        let mut t_sc = [0.0f64; ROUNDS];
        let mut t_wm = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (rsc, rwm) = if r % 2 == 0 {
                let a = time_closure_us(stream, 4, reps, || {
                    launch_kernel(f_gemm, g_sc, blk_128, 0, stream.handle(), &mut a_sc)
                });
                let b = time_closure_us(stream, 4, reps, || {
                    launch_kernel(f_gemm, g_wm, blk_256, 4096, stream.handle(), &mut a_wm)
                });
                (a, b)
            } else {
                let b = time_closure_us(stream, 4, reps, || {
                    launch_kernel(f_gemm, g_wm, blk_256, 4096, stream.handle(), &mut a_wm)
                });
                let a = time_closure_us(stream, 4, reps, || {
                    launch_kernel(f_gemm, g_sc, blk_128, 0, stream.handle(), &mut a_sc)
                });
                (a, b)
            };
            match (rsc, rwm) {
                (Ok(a), Ok(b)) => {
                    t_sc[r] = a;
                    t_wm[r] = b;
                }
                (Err(e), _) | (_, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("16B timing: {e}"));
                    return;
                }
            }
        }
        let us_sc = median_f64(&mut t_sc);
        let us_wm = median_f64(&mut t_wm);
        let sp = us_sc / us_wm;
        println!(
            "  shape=({K_DIM}, {OUT_DIM}, T={T_ROWS}): scalar={us_sc:.2} us (x10 = {:.1} us) | wmma={us_wm:.2} us (x10 = {:.1} us) | speedup={sp:.2}x | max_abs={max_abs:.2e}, nf={nf}",
            us_sc * 10.0,
            us_wm * 10.0
        );
        tally.check(
            &format!(
                "16B conv_proj out=512 WMMA vs scalar: max_abs={max_abs:.2e}, nf={nf}, {sp:.2}x"
            ),
            nf == 0 && max_abs < 1e-2,
        );
    }
}

// ===========================================================================
// Suite 17: Wave 90 R9700 Decode / Spec-Verify Kernels (17A - 17E)
// ===========================================================================

fn run_suite17_w90(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 17: Wave 90 R9700 Kernels (64-CU Split Router, FP16-Snap GDN, 64-CU HC, INT8 WMMA T<=16 + QSA KV, DFlash2 Conv) ==="
    );
    let blk_256 = [256u32, 1, 1];
    let blk_1024 = [1024u32, 1, 1];

    // ---- 17A: 64-CU Split Router (`ferrite_w90_router_scores_e32_bf16` + `ferrite_w90_router_topk8_buildgrp_from_logits` vs `ferrite_router_topk8_fused_buildgrp`) ----
    {
        println!(
            "\n--- 17A: 64-CU Split Router (w90_router_scores_e32_bf16 + w90_router_topk8_buildgrp_from_logits vs ferrite_router_topk8_fused_buildgrp, T=4,8) ---"
        );
        let f_base = match kernels.kernel("ferrite_router_topk8_fused_buildgrp") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_router_topk8_fused_buildgrp: {e}"));
                return;
            }
        };
        let f_scores = match kernels.kernel("ferrite_w90_router_scores_e32_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_router_scores_e32_bf16: {e}"));
                return;
            }
        };
        let f_build = match kernels.kernel("ferrite_w90_router_topk8_buildgrp_from_logits") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_router_topk8_buildgrp_from_logits: {e}"));
                return;
            }
        };

        const HIDDEN: usize = 2048;
        const N_EXP: usize = 256;
        const TOP_K: usize = 8;
        const MAX_G: usize = 64;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * HIDDEN * 2 // hidden_bf16
                + N_EXP * HIDDEN * 2 // router_w
                + T_MAX * N_EXP * 4 // logits_out
                + 2 * (T_MAX * TOP_K * 4) // expert_ids
                + 2 * (T_MAX * TOP_K * 4) // expert_weights
                + 2 * (MAX_G * 4) // grp_exp_ids
                + 2 * (MAX_G * 4) // grp_counts
                + 2 * (MAX_G * 16 * 4) // grp_tok_ids
                + 2 * (MAX_G * 16 * 4) // grp_out_slots
                + 2 * (MAX_G * 16 * 4) // grp_weights
                + 64 // barrier
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 17A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_hid = arena.take(T_MAX * HIDDEN * 2);
        let p_w = arena.take(N_EXP * HIDDEN * 2);
        let p_logits = arena.take(T_MAX * N_EXP * 4);
        let p_ids_a = arena.take(T_MAX * TOP_K * 4);
        let p_ids_b = arena.take(T_MAX * TOP_K * 4);
        let p_ws_a = arena.take(T_MAX * TOP_K * 4);
        let p_ws_b = arena.take(T_MAX * TOP_K * 4);
        let p_gexp_a = arena.take(MAX_G * 4);
        let p_gexp_b = arena.take(MAX_G * 4);
        let p_gcnt_a = arena.take(MAX_G * 4);
        let p_gcnt_b = arena.take(MAX_G * 4);
        let p_gtok_a = arena.take(MAX_G * 16 * 4);
        let p_gtok_b = arena.take(MAX_G * 16 * 4);
        let p_gslot_a = arena.take(MAX_G * 16 * 4);
        let p_gslot_b = arena.take(MAX_G * 16 * 4);
        let p_gw_a = arena.take(MAX_G * 16 * 4);
        let p_gw_b = arena.take(MAX_G * 16 * 4);
        let p_bar = arena.take(64);

        let hid_host = synth_bf16(T_MAX * HIDDEN, 0x17A1, 1.0);
        let w_host = synth_bf16(N_EXP * HIDDEN, 0x17A2, 0.25);
        let zeros_g = vec![0u32; MAX_G];
        let zeros_g16 = vec![0u32; MAX_G * 16];
        let zeros_bar = [0u32; 16];

        if let Err(e) = htod_slice(rt, stream, p_hid, &hid_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_bar, &zeros_bar))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 17A upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>32}",
            "T", "base(us)", "w90(us)", "base x40", "w90 x40", "speedup", "parity"
        );

        for &t in &[4usize, 8usize] {
            if let Err(e) = htod_slice(rt, stream, p_gexp_a, &zeros_g)
                .and_then(|_| htod_slice(rt, stream, p_gexp_b, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gcnt_a, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gcnt_b, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gtok_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gtok_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gslot_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gslot_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gw_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gw_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_bar, &zeros_bar))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17A T={t} zero desc: {e}"));
                return;
            }

            let g_base = [t as u32, 1, 1];
            let g_scores = [(N_EXP / 32) as u32, t as u32, 1];
            let g_build = [1u32, 1, 1];

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_hid)
                .push(p_w)
                .push(p_ids_a)
                .push(p_ws_a)
                .push(p_gexp_a)
                .push(p_gcnt_a)
                .push(p_gtok_a)
                .push(p_gslot_a)
                .push(p_gw_a)
                .push(p_bar)
                .push(HIDDEN as u32)
                .push(t as u32)
                .push(MAX_G as u32);

            let mut a_scores = KernelArgs::new();
            a_scores
                .push(p_hid)
                .push(p_w)
                .push(p_logits)
                .push(HIDDEN as u32)
                .push(N_EXP as u32);

            let mut a_build = KernelArgs::new();
            a_build
                .push(p_logits)
                .push(p_ids_b)
                .push(p_ws_b)
                .push(p_gexp_b)
                .push(p_gcnt_b)
                .push(p_gtok_b)
                .push(p_gslot_b)
                .push(p_gw_b)
                .push(t as u32)
                .push(MAX_G as u32);

            if let Err(e) = launch_kernel(f_base, g_base, blk_1024, 0, stream.handle(), &mut a_base)
                .and_then(|_| {
                    launch_kernel(f_scores, g_scores, blk_256, 0, stream.handle(), &mut a_scores)
                })
                .and_then(|_| {
                    launch_kernel(f_build, g_build, blk_256, 0, stream.handle(), &mut a_build)
                })
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17A T={t} launch: {e}"));
                return;
            }

            let ids_a = match dtoh_vec::<i32>(rt, stream, p_ids_a, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh ids_a: {e}"));
                    return;
                }
            };
            let ids_b = match dtoh_vec::<i32>(rt, stream, p_ids_b, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh ids_b: {e}"));
                    return;
                }
            };
            let ws_a = match dtoh_vec::<f32>(rt, stream, p_ws_a, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh ws_a: {e}"));
                    return;
                }
            };
            let ws_b = match dtoh_vec::<f32>(rt, stream, p_ws_b, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh ws_b: {e}"));
                    return;
                }
            };
            let gexp_a = match dtoh_vec::<u32>(rt, stream, p_gexp_a, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gexp_a: {e}"));
                    return;
                }
            };
            let gexp_b = match dtoh_vec::<u32>(rt, stream, p_gexp_b, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gexp_b: {e}"));
                    return;
                }
            };
            let gcnt_a = match dtoh_vec::<u32>(rt, stream, p_gcnt_a, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gcnt_a: {e}"));
                    return;
                }
            };
            let gcnt_b = match dtoh_vec::<u32>(rt, stream, p_gcnt_b, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gcnt_b: {e}"));
                    return;
                }
            };
            let gtok_a = match dtoh_vec::<u32>(rt, stream, p_gtok_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gtok_a: {e}"));
                    return;
                }
            };
            let gtok_b = match dtoh_vec::<u32>(rt, stream, p_gtok_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gtok_b: {e}"));
                    return;
                }
            };
            let gslot_a = match dtoh_vec::<u32>(rt, stream, p_gslot_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gslot_a: {e}"));
                    return;
                }
            };
            let gslot_b = match dtoh_vec::<u32>(rt, stream, p_gslot_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gslot_b: {e}"));
                    return;
                }
            };
            let gw_a = match dtoh_vec::<f32>(rt, stream, p_gw_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gw_a: {e}"));
                    return;
                }
            };
            let gw_b = match dtoh_vec::<f32>(rt, stream, p_gw_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17A T={t} dtoh gw_b: {e}"));
                    return;
                }
            };

            let id_diffs = ids_a.iter().zip(ids_b.iter()).filter(|(a, b)| a != b).count();
            let gcnt_diffs = gcnt_a
                .iter()
                .zip(gcnt_b.iter())
                .filter(|(a, b)| a != b)
                .count();
            let mut gexp_diffs = 0usize;
            let mut gtok_diffs = 0usize;
            let mut gslot_diffs = 0usize;
            let mut nf = 0usize;
            let mut max_w_abs = 0.0f32;
            for (&a, &b) in ws_a.iter().zip(ws_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    max_w_abs = max_w_abs.max((a - b).abs());
                }
            }
            for g in 0..MAX_G {
                let ca = gcnt_a[g];
                let cb = gcnt_b[g];
                if ca > 0 || cb > 0 {
                    if gexp_a[g] != gexp_b[g] {
                        gexp_diffs += 1;
                    }
                    let n = (ca.max(cb) as usize).min(16);
                    for j in 0..n {
                        let idx = g * 16 + j;
                        if gtok_a[idx] != gtok_b[idx] {
                            gtok_diffs += 1;
                        }
                        if gslot_a[idx] != gslot_b[idx] {
                            gslot_diffs += 1;
                        }
                        let wa = gw_a[idx];
                        let wb = gw_b[idx];
                        if !wa.is_finite() || !wb.is_finite() {
                            nf += 1;
                        } else {
                            max_w_abs = max_w_abs.max((wa - wb).abs());
                        }
                    }
                }
            }
            let exact_diffs = id_diffs + gcnt_diffs + gexp_diffs + gtok_diffs + gslot_diffs;

            let reps = 40usize;
            let mut t_base = [0.0f64; ROUNDS];
            let mut t_w90 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_base, g_base, blk_1024, &mut a_base, 5, reps);
                    let b = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_scores, g_scores, blk_256, 0, stream.handle(), &mut a_scores)?;
                        launch_kernel(f_build, g_build, blk_256, 0, stream.handle(), &mut a_build)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_scores, g_scores, blk_256, 0, stream.handle(), &mut a_scores)?;
                        launch_kernel(f_build, g_build, blk_256, 0, stream.handle(), &mut a_build)
                    });
                    let a = time_kernel_us(stream, f_base, g_base, blk_1024, &mut a_base, 5, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_base[r] = a;
                        t_w90[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17A T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_base = median_f64(&mut t_base);
            let us_w90 = median_f64(&mut t_w90);
            let sp = us_base / us_w90;
            println!(
                "  {:>4} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | diffs={exact_diffs}, w_abs={max_w_abs:.2e}, nf={nf}",
                t,
                us_base,
                us_w90,
                us_base * 40.0,
                us_w90 * 40.0,
                sp
            );
            tally.check(
                &format!(
                    "17A split_router T={t}: id/grp_diffs={exact_diffs}, w_abs={max_w_abs:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && exact_diffs == 0 && max_w_abs < 1e-5,
            );
        }
    }

    // ---- 17B: FP16-Snap GDN Spec + Restore ----
    {
        println!(
            "\n--- 17B: FP16-Snap GDN Spec + Restore (w90_gdn_*_fp16snap vs w71_gdn_* + w58_spec_restore_state, T=4,8) ---"
        );
        let f_spec_w71 = match kernels.kernel("ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec: {e}"));
                return;
            }
        };
        let f_rest_w58 = match kernels.kernel("ferrite_w58_spec_restore_state") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w58_spec_restore_state: {e}"));
                return;
            }
        };
        let f_spec_w90 =
            match kernels.kernel("ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!(
                        "load ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap: {e}"
                    ));
                    return;
                }
            };
        let f_rest_w90 = match kernels.kernel("ferrite_w90_gdn_spec_restore_state_fp16snap") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_gdn_spec_restore_state_fp16snap: {e}"));
                return;
            }
        };

        const N_K_HEADS: usize = 16;
        const N_V_HEADS: usize = 32;
        const HEAD_DIM: usize = 128;
        const V_DIM: usize = N_V_HEADS * HEAD_DIM; // 4096
        const CONV_CH: usize = 8192;
        const X_ROW_STRIDE: usize = 12_288; // conv_ch (8192) + z (4096)
        const STATE_EL: usize = N_V_HEADS * HEAD_DIM * HEAD_DIM; // 524,288
        const N_GDN: usize = 1;
        const T_MAX: usize = 8;
        const Q_SCALE: f32 = 0.08838834764831845;
        const L2_EPS: f32 = 1e-6;
        const SP_THR: f32 = 20.0;
        const N_EPS: f32 = 1e-6;
        const ACT_SIGMOID: u32 = 1;

        let cap = align_up(
            64 // StepControlSlot
                + 64 // ctrl_n
                + T_MAX * X_ROW_STRIDE * 2 // x (with z at +CONV_CH)
                + CONV_CH * 4 * 2 // w_bf16
                + CONV_CH * 4 // bias
                + 2 * (3 * CONV_CH * 2) // hist_a, hist_b
                + 2 * ((T_MAX - 1) * N_GDN * 3 * CONV_CH * 2) // conv_snap_a, b
                + T_MAX * 2 * N_V_HEADS * 4 // ab
                + N_V_HEADS * 4 // a_log
                + N_V_HEADS * 4 // dt_bias
                + HEAD_DIM * 4 // norm_w
                + 4 * (STATE_EL * 4) // state_a, state_b, rest_a, rest_b
                + (T_MAX - 1) * N_GDN * STATE_EL * 4 // state_snaps f32 (w71)
                + (T_MAX - 1) * N_GDN * STATE_EL * 2 // state_snaps fp16 (w90)
                + 2 * (T_MAX * V_DIM) // out_i8_a, b
                + 2 * (T_MAX * N_V_HEADS * 4) // out_scales_a, b
                + 32_768,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 17B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_ctrl = arena.take(64);
        let p_ctrl_n = arena.take(64);
        let p_x = arena.take(T_MAX * X_ROW_STRIDE * 2);
        let p_z = p_x + (CONV_CH * 2) as u64;
        let p_w = arena.take(CONV_CH * 4 * 2);
        let p_bias = arena.take(CONV_CH * 4);
        let p_hist_a = arena.take(3 * CONV_CH * 2);
        let p_hist_b = arena.take(3 * CONV_CH * 2);
        let p_csnap_a = arena.take((T_MAX - 1) * N_GDN * 3 * CONV_CH * 2);
        let p_csnap_b = arena.take((T_MAX - 1) * N_GDN * 3 * CONV_CH * 2);
        let p_ab = arena.take(T_MAX * 2 * N_V_HEADS * 4);
        let p_a_log = arena.take(N_V_HEADS * 4);
        let p_dt_bias = arena.take(N_V_HEADS * 4);
        let p_norm_w = arena.take(HEAD_DIM * 4);
        let p_state_a = arena.take(STATE_EL * 4);
        let p_state_b = arena.take(STATE_EL * 4);
        let p_rest_a = arena.take(STATE_EL * 4);
        let p_rest_b = arena.take(STATE_EL * 4);
        let p_ssnap_a = arena.take((T_MAX - 1) * N_GDN * STATE_EL * 4);
        let p_ssnap_b = arena.take((T_MAX - 1) * N_GDN * STATE_EL * 2);
        let p_oi8_a = arena.take(T_MAX * V_DIM);
        let p_oi8_b = arena.take(T_MAX * V_DIM);
        let p_osc_a = arena.take(T_MAX * N_V_HEADS * 4);
        let p_osc_b = arena.take(T_MAX * N_V_HEADS * 4);

        let x_host = synth_bf16(T_MAX * X_ROW_STRIDE, 0x17B1, 0.75);
        let w_host = synth_bf16(CONV_CH * 4, 0x17B2, 0.5);
        let bias_host = synth_f32(CONV_CH, 0x17B3, -0.1, 0.1);
        let hist_init = synth_bf16(3 * CONV_CH, 0x17B4, 0.5);
        let ab_host = synth_f32(T_MAX * 2 * N_V_HEADS, 0x17B5, -2.0, 2.0);
        let a_log_host = synth_f32(N_V_HEADS, 0x17B6, -2.0, 0.2);
        let dt_bias_host = synth_f32(N_V_HEADS, 0x17B7, -1.0, 1.0);
        let norm_w_host = synth_f32(HEAD_DIM, 0x17B8, 0.5, 1.5);
        let state_init = synth_f32(STATE_EL, 0x17B9, -0.05, 0.05);
        let zeros_state = vec![0.0f32; STATE_EL];

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_bias, &bias_host))
            .and_then(|_| htod_slice(rt, stream, p_ab, &ab_host))
            .and_then(|_| htod_slice(rt, stream, p_a_log, &a_log_host))
            .and_then(|_| htod_slice(rt, stream, p_dt_bias, &dt_bias_host))
            .and_then(|_| htod_slice(rt, stream, p_norm_w, &norm_w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 17B static upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>9} | {:>9} | {:>9} | {:>7} | {:>44}",
            "T", "w71+58(us)", "w90(us)", "base x30", "w90 x30", "speedup", "parity"
        );

        let g_spec = [N_V_HEADS as u32, 1, 1];
        let g_rest = [N_GDN as u32, 8, 1];

        for &t in &[4usize, 8usize] {
            let n_commit = (t / 2) as u32;
            let ctrl = StepControlSlot {
                batch_tokens: t as u32,
                ..StepControlSlot::default()
            };
            let ctrl_n = [n_commit, 0, 0, 0];

            if let Err(e) = htod_slice(rt, stream, p_ctrl, &[ctrl])
                .and_then(|_| htod_slice(rt, stream, p_ctrl_n, &ctrl_n))
                .and_then(|_| htod_slice(rt, stream, p_hist_a, &hist_init))
                .and_then(|_| htod_slice(rt, stream, p_hist_b, &hist_init))
                .and_then(|_| htod_slice(rt, stream, p_state_a, &state_init))
                .and_then(|_| htod_slice(rt, stream, p_state_b, &state_init))
                .and_then(|_| htod_slice(rt, stream, p_rest_a, &zeros_state))
                .and_then(|_| htod_slice(rt, stream, p_rest_b, &zeros_state))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17B T={t} state upload: {e}"));
                return;
            }

            let mut a_spec_a = KernelArgs::new();
            a_spec_a
                .push(p_ctrl)
                .push(p_x)
                .push(p_w)
                .push(p_bias)
                .push(p_hist_a)
                .push(p_csnap_a)
                .push((N_GDN * 3 * CONV_CH) as u64)
                .push(X_ROW_STRIDE as u64)
                .push((t * X_ROW_STRIDE) as u64)
                .push(((t - 1) * N_GDN * 3 * CONV_CH) as u64)
                .push(CONV_CH as u32)
                .push(p_z)
                .push(p_ab)
                .push(p_a_log)
                .push(p_dt_bias)
                .push(p_state_a)
                .push(p_norm_w)
                .push(p_oi8_a)
                .push(p_osc_a)
                .push(N_K_HEADS as u32)
                .push(Q_SCALE)
                .push(L2_EPS)
                .push(SP_THR)
                .push(N_EPS)
                .push(ACT_SIGMOID)
                .push(p_ssnap_a)
                .push((N_GDN * STATE_EL) as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(t as u64);

            let mut a_spec_b = KernelArgs::new();
            a_spec_b
                .push(p_ctrl)
                .push(p_x)
                .push(p_w)
                .push(p_bias)
                .push(p_hist_b)
                .push(p_csnap_b)
                .push((N_GDN * 3 * CONV_CH) as u64)
                .push(X_ROW_STRIDE as u64)
                .push((t * X_ROW_STRIDE) as u64)
                .push(((t - 1) * N_GDN * 3 * CONV_CH) as u64)
                .push(CONV_CH as u32)
                .push(p_z)
                .push(p_ab)
                .push(p_a_log)
                .push(p_dt_bias)
                .push(p_state_b)
                .push(p_norm_w)
                .push(p_oi8_b)
                .push(p_osc_b)
                .push(N_K_HEADS as u32)
                .push(Q_SCALE)
                .push(L2_EPS)
                .push(SP_THR)
                .push(N_EPS)
                .push(ACT_SIGMOID)
                .push(p_ssnap_b)
                .push((N_GDN * STATE_EL) as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(t as u64);

            let mut a_rest_a = KernelArgs::new();
            a_rest_a
                .push(p_ssnap_a)
                .push(p_rest_a)
                .push(p_ctrl_n)
                .push(STATE_EL as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(1u64)
                .push(N_GDN as u32)
                .push(t as u32);

            let mut a_rest_b = KernelArgs::new();
            a_rest_b
                .push(p_ssnap_b)
                .push(p_rest_b)
                .push(p_ctrl_n)
                .push(STATE_EL as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(1u64)
                .push(N_GDN as u32)
                .push(t as u32);

            if let Err(e) =
                launch_kernel(f_spec_w71, g_spec, blk_256, 0, stream.handle(), &mut a_spec_a)
                    .and_then(|_| {
                        launch_kernel(
                            f_rest_w58,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_a,
                        )
                    })
                    .and_then(|_| {
                        launch_kernel(
                            f_spec_w90,
                            g_spec,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_spec_b,
                        )
                    })
                    .and_then(|_| {
                        launch_kernel(
                            f_rest_w90,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_b,
                        )
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17B T={t} launch: {e}"));
                return;
            }

            let i8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_a, t * V_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh oi8_a: {e}"));
                    return;
                }
            };
            let i8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_b, t * V_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh oi8_b: {e}"));
                    return;
                }
            };
            let sc_a = match dtoh_vec::<f32>(rt, stream, p_osc_a, t * N_V_HEADS) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh osc_a: {e}"));
                    return;
                }
            };
            let sc_b = match dtoh_vec::<f32>(rt, stream, p_osc_b, t * N_V_HEADS) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh osc_b: {e}"));
                    return;
                }
            };
            let st_a = match dtoh_vec::<f32>(rt, stream, p_state_a, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh state_a: {e}"));
                    return;
                }
            };
            let st_b = match dtoh_vec::<f32>(rt, stream, p_state_b, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh state_b: {e}"));
                    return;
                }
            };
            let rs_a = match dtoh_vec::<f32>(rt, stream, p_rest_a, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh rest_a: {e}"));
                    return;
                }
            };
            let rs_b = match dtoh_vec::<f32>(rt, stream, p_rest_b, STATE_EL) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17B T={t} dtoh rest_b: {e}"));
                    return;
                }
            };

            let mut max_i8_diff = 0i32;
            for (&a, &b) in i8_a.iter().zip(i8_b.iter()) {
                max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
            }
            let mut nf = 0usize;
            let mut max_sc_rel = 0.0f32;
            for (&sa, &sb) in sc_a.iter().zip(sc_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                }
            }
            let mut max_st_abs = 0.0f32;
            for (&sa, &sb) in st_a.iter().zip(st_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_st_abs = max_st_abs.max((sa - sb).abs());
                }
            }
            let mut max_rs_abs = 0.0f32;
            for (&sa, &sb) in rs_a.iter().zip(rs_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_rs_abs = max_rs_abs.max((sa - sb).abs());
                }
            }

            // Re-wire restore args for timing to update `p_state_{a,b}` in-place from snaps.
            let mut a_rest_t_a = KernelArgs::new();
            a_rest_t_a
                .push(p_ssnap_a)
                .push(p_state_a)
                .push(p_ctrl_n)
                .push(STATE_EL as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(1u64)
                .push(N_GDN as u32)
                .push(t as u32);
            let mut a_rest_t_b = KernelArgs::new();
            a_rest_t_b
                .push(p_ssnap_b)
                .push(p_state_b)
                .push(p_ctrl_n)
                .push(STATE_EL as u64)
                .push(((t - 1) * N_GDN * STATE_EL) as u64)
                .push(1u64)
                .push(N_GDN as u32)
                .push(t as u32);

            let reps = 25usize;
            let mut t_a = [0.0f64; ROUNDS];
            let mut t_b = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_spec_w71,
                            g_spec,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_spec_a,
                        )?;
                        launch_kernel(
                            f_rest_w58,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_t_a,
                        )
                    });
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_spec_w90,
                            g_spec,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_spec_b,
                        )?;
                        launch_kernel(
                            f_rest_w90,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_t_b,
                        )
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_spec_w90,
                            g_spec,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_spec_b,
                        )?;
                        launch_kernel(
                            f_rest_w90,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_t_b,
                        )
                    });
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_spec_w71,
                            g_spec,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_spec_a,
                        )?;
                        launch_kernel(
                            f_rest_w58,
                            g_rest,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_rest_t_a,
                        )
                    });
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_a[r] = a;
                        t_b[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17B T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_a = median_f64(&mut t_a);
            let us_b = median_f64(&mut t_b);
            let sp = us_a / us_b;
            println!(
                "  {:>4} | {:>10.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2}x | i8={max_i8_diff}, sc={max_sc_rel:.1e}, st={max_st_abs:.1e}, rs={max_rs_abs:.2e}, nf={nf}",
                t,
                us_a,
                us_b,
                us_a * 30.0 / 1000.0,
                us_b * 30.0 / 1000.0,
                sp
            );
            tally.check(
                &format!(
                    "17B gdn_fp16snap T={t}: i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, st_abs={max_st_abs:.2e}, rs_abs={max_rs_abs:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0
                    && max_i8_diff <= 1
                    && max_sc_rel < 1e-3
                    && max_st_abs < 1e-4
                    && max_rs_abs < 2e-2,
            );
        }
    }

    // ---- 17C: 64-CU HC Write+Norm+Read Fused ----
    {
        println!(
            "\n--- 17C: 64-CU HC Write+Norm+Read Fused (w90_*_64cu vs w71_*, n=2048, lr=256, hc=4, T=4,8) ---"
        );
        let f_bf16_w71 = match kernels.kernel("ferrite_w71_hc_write_bf16_norm_read_fused") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w71_hc_write_bf16_norm_read_fused: {e}"));
                return;
            }
        };
        let f_bf16_w90 = match kernels.kernel("ferrite_w90_hc_write_bf16_norm_read_fused_64cu") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_hc_write_bf16_norm_read_fused_64cu: {e}"));
                return;
            }
        };
        let f_f32_w71 = match kernels.kernel("ferrite_w71_hc_write_f32_norm_read_fused") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w71_hc_write_f32_norm_read_fused: {e}"));
                return;
            }
        };
        let f_f32_w90 = match kernels.kernel("ferrite_w90_hc_write_f32_norm_read_fused_64cu") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_hc_write_f32_norm_read_fused_64cu: {e}"));
                return;
            }
        };

        const N: usize = 2048;
        const HN: usize = 8192;
        const LR: usize = 256;
        const HC: usize = 4;
        const TOP_K: usize = 8;
        const T_MAX: usize = 20;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;
        const INV_HC: f32 = 0.25;
        const DO_FWHT: i32 = 1;

        let cap = align_up(
            2 * (T_MAX * HN * 2) // res_a, res_b
                + 2 * (T_MAX * N * 2) // out_x_a, out_x_b (also y_bf16)
                + T_MAX * TOP_K * N * 4 // moe_slot_f32
                + T_MAX * N * 4 // y_b_f32
                + 2 * (T_MAX * HC * 4) // inj_a, inj_b
                + HN * 2 // norm_w
                + 2 * (T_MAX * HN * 2) // norm_bf16_a, b
                + LR * HN // w_down
                + LR * (HN / 128) * 4 // ws_down
                + HC * HN * 2 // w_inj
                + 2 * (T_MAX * LR * 4) // z_a, z_b
                + HN * LR // w_up
                + HN * 4 * 4 // ws_up
                + 2 * (T_MAX * N) // out_i8_a, b
                + 2 * (T_MAX * (N / 128) * 4) // out_scales_a, b
                + 2 * 64 // barrier_a, barrier_b
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 17C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_res_a = arena.take(T_MAX * HN * 2);
        let p_res_b = arena.take(T_MAX * HN * 2);
        let p_x_a = arena.take(T_MAX * N * 2);
        let p_x_b = arena.take(T_MAX * N * 2);
        let p_moe = arena.take(T_MAX * TOP_K * N * 4);
        let p_yb = arena.take(T_MAX * N * 4);
        let p_inj_a = arena.take(T_MAX * HC * 4);
        let p_inj_b = arena.take(T_MAX * HC * 4);
        let p_nw = arena.take(HN * 2);
        let p_norm_a = arena.take(T_MAX * HN * 2);
        let p_norm_b = arena.take(T_MAX * HN * 2);
        let p_wd = arena.take(LR * HN);
        let p_wds = arena.take(LR * (HN / 128) * 4);
        let p_wi = arena.take(HC * HN * 2);
        let p_z_a = arena.take(T_MAX * LR * 4);
        let p_z_b = arena.take(T_MAX * LR * 4);
        let p_wu = arena.take(HN * LR);
        let p_wus = arena.take(HN * 4 * 4);
        let p_i8_a = arena.take(T_MAX * N);
        let p_i8_b = arena.take(T_MAX * N);
        let p_sc_a = arena.take(T_MAX * (N / 128) * 4);
        let p_sc_b = arena.take(T_MAX * (N / 128) * 4);
        let p_bar_a = arena.take(64);
        let p_bar_b = arena.take(64);

        let res0 = synth_bf16(T_MAX * HN, 0x17C1, 1.0);
        let y0 = synth_bf16(T_MAX * N, 0x17C2, 0.25);
        let moe0 = synth_f32(T_MAX * TOP_K * N, 0x17C3, -0.05, 0.05);
        let yb0 = synth_f32(T_MAX * N, 0x17C4, -0.1, 0.1);
        let inj0 = synth_f32(T_MAX * HC, 0x17C5, 0.4, 1.2);
        let nw_host = synth_bf16(HN, 0x17C6, 0.5);
        let wd_host = synth_e4m3(LR * HN, 0x17C7);
        let wds_host = synth_f32(LR * (HN / 128), 0x17C8, 0.005, 0.02);
        let wi_host = synth_bf16(HC * HN, 0x17C9, 0.25);
        let wu_host = synth_e4m3(HN * LR, 0x17CA);
        let wus_host = synth_f32(HN * 4, 0x17CB, 0.005, 0.02);
        let zeros_bar = [0u32; 16];

        if let Err(e) = htod_slice(rt, stream, p_moe, &moe0)
            .and_then(|_| htod_slice(rt, stream, p_yb, &yb0))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| htod_slice(rt, stream, p_wd, &wd_host))
            .and_then(|_| htod_slice(rt, stream, p_wds, &wds_host))
            .and_then(|_| htod_slice(rt, stream, p_wi, &wi_host))
            .and_then(|_| htod_slice(rt, stream, p_wu, &wu_host))
            .and_then(|_| htod_slice(rt, stream, p_wus, &wus_host))
            .and_then(|_| htod_slice(rt, stream, p_bar_a, &zeros_bar))
            .and_then(|_| htod_slice(rt, stream, p_bar_b, &zeros_bar))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 17C static upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>5} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>44}",
            "T", "mode", "w71 (us)", "w90 (us)", "w71 x79", "w90 x79", "speedup", "parity"
        );

        for &t in &[4usize, 8usize, 12usize, 16usize, 20usize] {
            let gy = (t as u32).div_ceil(16);
            let g_w71 = [32u32, gy, 1];
            let g_w90 = [64u32, if t <= 32 { 1 } else { gy }, 1];

            // Mode 1: BF16 write+norm+read
            {
                if let Err(e) = htod_slice(rt, stream, p_res_a, &res0[..t * HN])
                    .and_then(|_| htod_slice(rt, stream, p_res_b, &res0[..t * HN]))
                    .and_then(|_| htod_slice(rt, stream, p_x_a, &y0[..t * N]))
                    .and_then(|_| htod_slice(rt, stream, p_x_b, &y0[..t * N]))
                    .and_then(|_| htod_slice(rt, stream, p_inj_a, &inj0[..t * HC]))
                    .and_then(|_| htod_slice(rt, stream, p_inj_b, &inj0[..t * HC]))
                    .and_then(|_| htod_slice(rt, stream, p_bar_a, &zeros_bar))
                    .and_then(|_| htod_slice(rt, stream, p_bar_b, &zeros_bar))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17C bf16 T={t} upload: {e}"));
                    return;
                }

                let mut a71 = KernelArgs::new();
                a71.push(p_res_a)
                    .push(p_x_a)
                    .push(p_inj_a)
                    .push(p_nw)
                    .push(p_norm_a)
                    .push(p_wd)
                    .push(p_wds)
                    .push(p_wi)
                    .push(p_z_a)
                    .push(p_inj_a)
                    .push(p_wu)
                    .push(p_wus)
                    .push(p_x_a)
                    .push(p_i8_a)
                    .push(p_sc_a)
                    .push(p_bar_a)
                    .push(EPS)
                    .push(WADD)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(HC as u32)
                    .push(t as u32);

                let mut a90 = KernelArgs::new();
                a90.push(p_res_b)
                    .push(p_x_b)
                    .push(p_inj_b)
                    .push(p_nw)
                    .push(p_norm_b)
                    .push(p_wd)
                    .push(p_wds)
                    .push(p_wi)
                    .push(p_z_b)
                    .push(p_inj_b)
                    .push(p_wu)
                    .push(p_wus)
                    .push(p_x_b)
                    .push(p_i8_b)
                    .push(p_sc_b)
                    .push(p_bar_b)
                    .push(EPS)
                    .push(WADD)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(HC as u32)
                    .push(t as u32);

                if let Err(e) =
                    launch_kernel(f_bf16_w71, g_w71, blk_256, 0, stream.handle(), &mut a71)
                        .and_then(|_| {
                            launch_kernel(f_bf16_w90, g_w90, blk_256, 0, stream.handle(), &mut a90)
                        })
                        .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17C bf16 T={t} launch: {e}"));
                    return;
                }

                let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh res_a: {e}"));
                        return;
                    }
                };
                let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh res_b: {e}"));
                        return;
                    }
                };
                let x_a = match dtoh_vec::<u16>(rt, stream, p_x_a, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh x_a: {e}"));
                        return;
                    }
                };
                let x_b = match dtoh_vec::<u16>(rt, stream, p_x_b, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh x_b: {e}"));
                        return;
                    }
                };
                let i8_a = match dtoh_vec::<i8>(rt, stream, p_i8_a, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh i8_a: {e}"));
                        return;
                    }
                };
                let i8_b = match dtoh_vec::<i8>(rt, stream, p_i8_b, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh i8_b: {e}"));
                        return;
                    }
                };
                let sc_a = match dtoh_vec::<f32>(rt, stream, p_sc_a, t * (N / 128)) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh sc_a: {e}"));
                        return;
                    }
                };
                let sc_b = match dtoh_vec::<f32>(rt, stream, p_sc_b, t * (N / 128)) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C bf16 T={t} dtoh sc_b: {e}"));
                        return;
                    }
                };

                let mut nf = 0usize;
                let mut max_hc_abs = 0.0f32;
                for (&ra, &rb) in res_a.iter().zip(res_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_hc_abs = max_hc_abs.max((fa - fb).abs());
                    }
                }
                let mut max_x_abs = 0.0f32;
                for (&ra, &rb) in x_a.iter().zip(x_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_x_abs = max_x_abs.max((fa - fb).abs());
                    }
                }
                let mut max_i8_diff = 0i32;
                for (&a, &b) in i8_a.iter().zip(i8_b.iter()) {
                    max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
                }
                let mut max_sc_rel = 0.0f32;
                for (&sa, &sb) in sc_a.iter().zip(sc_b.iter()) {
                    if !sa.is_finite() || !sb.is_finite() {
                        nf += 1;
                    } else {
                        max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                    }
                }

                let reps = 40usize;
                let mut t_71 = [0.0f64; ROUNDS];
                let mut t_90 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r71, r90) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_bf16_w71, g_w71, blk_256, &mut a71, 4, reps);
                        let b = time_kernel_us(stream, f_bf16_w90, g_w90, blk_256, &mut a90, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_bf16_w90, g_w90, blk_256, &mut a90, 4, reps);
                        let a = time_kernel_us(stream, f_bf16_w71, g_w71, blk_256, &mut a71, 4, reps);
                        (a, b)
                    };
                    match (r71, r90) {
                        (Ok(a), Ok(b)) => {
                            t_71[r] = a;
                            t_90[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("17C bf16 T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us71 = median_f64(&mut t_71);
                let us90 = median_f64(&mut t_90);
                let sp = us71 / us90;
                println!(
                    "  {:>4} | {:>5} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2}x | x={max_x_abs:.2e}, i8={max_i8_diff}, sc={max_sc_rel:.1e}, hc={max_hc_abs:.1e}",
                    t,
                    "bf16",
                    us71,
                    us90,
                    us71 * 79.0 / 1000.0,
                    us90 * 79.0 / 1000.0,
                    sp
                );
                tally.check(
                    &format!(
                        "17C hc_bf16_64cu T={t}: x_abs={max_x_abs:.2e}, i8={max_i8_diff}, sc_rel={max_sc_rel:.2e}, hc_abs={max_hc_abs:.2e}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0
                        && max_x_abs < 2e-2
                        && max_i8_diff <= 1
                        && max_sc_rel < 1e-3
                        && max_hc_abs < 1e-3,
                );
            }

            // Mode 2: F32-slots write+norm+read
            {
                if let Err(e) = htod_slice(rt, stream, p_res_a, &res0[..t * HN])
                    .and_then(|_| htod_slice(rt, stream, p_res_b, &res0[..t * HN]))
                    .and_then(|_| htod_slice(rt, stream, p_inj_a, &inj0[..t * HC]))
                    .and_then(|_| htod_slice(rt, stream, p_inj_b, &inj0[..t * HC]))
                    .and_then(|_| htod_slice(rt, stream, p_bar_a, &zeros_bar))
                    .and_then(|_| htod_slice(rt, stream, p_bar_b, &zeros_bar))
                    .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17C f32 T={t} upload: {e}"));
                    return;
                }

                let mut a71 = KernelArgs::new();
                a71.push(p_res_a)
                    .push(p_moe)
                    .push(p_yb)
                    .push(p_inj_a)
                    .push(p_nw)
                    .push(p_norm_a)
                    .push(p_wd)
                    .push(p_wds)
                    .push(p_wi)
                    .push(p_z_a)
                    .push(p_inj_a)
                    .push(p_wu)
                    .push(p_wus)
                    .push(p_x_a)
                    .push(p_i8_a)
                    .push(p_sc_a)
                    .push(p_bar_a)
                    .push(EPS)
                    .push(WADD)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(HC as u32)
                    .push(TOP_K as u32)
                    .push(t as u32);

                let mut a90 = KernelArgs::new();
                a90.push(p_res_b)
                    .push(p_moe)
                    .push(p_yb)
                    .push(p_inj_b)
                    .push(p_nw)
                    .push(p_norm_b)
                    .push(p_wd)
                    .push(p_wds)
                    .push(p_wi)
                    .push(p_z_b)
                    .push(p_inj_b)
                    .push(p_wu)
                    .push(p_wus)
                    .push(p_x_b)
                    .push(p_i8_b)
                    .push(p_sc_b)
                    .push(p_bar_b)
                    .push(EPS)
                    .push(WADD)
                    .push(DO_FWHT)
                    .push(INV_HC)
                    .push(N as u32)
                    .push(HN as u32)
                    .push(LR as u32)
                    .push(HC as u32)
                    .push(TOP_K as u32)
                    .push(t as u32);

                if let Err(e) =
                    launch_kernel(f_f32_w71, g_w71, blk_256, 0, stream.handle(), &mut a71)
                        .and_then(|_| {
                            launch_kernel(f_f32_w90, g_w90, blk_256, 0, stream.handle(), &mut a90)
                        })
                        .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17C f32 T={t} launch: {e}"));
                    return;
                }

                let res_a = match dtoh_vec::<u16>(rt, stream, p_res_a, t * HN) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh res_a: {e}"));
                        return;
                    }
                };
                let res_b = match dtoh_vec::<u16>(rt, stream, p_res_b, t * HN) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh res_b: {e}"));
                        return;
                    }
                };
                let x_a = match dtoh_vec::<u16>(rt, stream, p_x_a, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh x_a: {e}"));
                        return;
                    }
                };
                let x_b = match dtoh_vec::<u16>(rt, stream, p_x_b, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh x_b: {e}"));
                        return;
                    }
                };
                let i8_a = match dtoh_vec::<i8>(rt, stream, p_i8_a, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh i8_a: {e}"));
                        return;
                    }
                };
                let i8_b = match dtoh_vec::<i8>(rt, stream, p_i8_b, t * N) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh i8_b: {e}"));
                        return;
                    }
                };
                let sc_a = match dtoh_vec::<f32>(rt, stream, p_sc_a, t * (N / 128)) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh sc_a: {e}"));
                        return;
                    }
                };
                let sc_b = match dtoh_vec::<f32>(rt, stream, p_sc_b, t * (N / 128)) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17C f32 T={t} dtoh sc_b: {e}"));
                        return;
                    }
                };

                let mut nf = 0usize;
                let mut max_hc_abs = 0.0f32;
                for (&ra, &rb) in res_a.iter().zip(res_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_hc_abs = max_hc_abs.max((fa - fb).abs());
                    }
                }
                let mut max_x_abs = 0.0f32;
                for (&ra, &rb) in x_a.iter().zip(x_b.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_x_abs = max_x_abs.max((fa - fb).abs());
                    }
                }
                let mut max_i8_diff = 0i32;
                for (&a, &b) in i8_a.iter().zip(i8_b.iter()) {
                    max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
                }
                let mut max_sc_rel = 0.0f32;
                for (&sa, &sb) in sc_a.iter().zip(sc_b.iter()) {
                    if !sa.is_finite() || !sb.is_finite() {
                        nf += 1;
                    } else {
                        max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                    }
                }

                let reps = 40usize;
                let mut t_71 = [0.0f64; ROUNDS];
                let mut t_90 = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (r71, r90) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_f32_w71, g_w71, blk_256, &mut a71, 4, reps);
                        let b = time_kernel_us(stream, f_f32_w90, g_w90, blk_256, &mut a90, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_f32_w90, g_w90, blk_256, &mut a90, 4, reps);
                        let a = time_kernel_us(stream, f_f32_w71, g_w71, blk_256, &mut a71, 4, reps);
                        (a, b)
                    };
                    match (r71, r90) {
                        (Ok(a), Ok(b)) => {
                            t_71[r] = a;
                            t_90[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("17C f32 T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us71 = median_f64(&mut t_71);
                let us90 = median_f64(&mut t_90);
                let sp = us71 / us90;
                println!(
                    "  {:>4} | {:>5} | {:>9.2} | {:>9.2} | {:>6.2} ms | {:>6.2} ms | {:>6.2}x | x={max_x_abs:.2e}, i8={max_i8_diff}, sc={max_sc_rel:.1e}, hc={max_hc_abs:.1e}",
                    t,
                    "f32",
                    us71,
                    us90,
                    us71 * 79.0 / 1000.0,
                    us90 * 79.0 / 1000.0,
                    sp
                );
                tally.check(
                    &format!(
                        "17C hc_f32_64cu T={t}: x_abs={max_x_abs:.2e}, i8={max_i8_diff}, sc_rel={max_sc_rel:.2e}, hc_abs={max_hc_abs:.2e}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0
                        && max_x_abs < 2e-2
                        && max_i8_diff <= 1
                        && max_sc_rel < 1e-3
                        && max_hc_abs < 1e-3,
                );
            }
        }
    }

    // ---- 17D: High-Occ INT8 WMMA T<=16 + Fused QSA K/V ----
    {
        println!(
            "\n--- 17D: High-Occ INT8 WMMA T<=16 + Fused QSA K/V (w90_dense_i8_proj_bf16_wmma_t16 + w90_qsa_kv_proj_i8_bf16_wmma_t16 vs scalar, T=4,8) ---"
        );
        let f_scalar = match kernels.kernel("ferrite_dense_i8_proj_bf16_batched_scalar") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_i8_proj_bf16_batched_scalar: {e}"));
                return;
            }
        };
        let f_wmma = match kernels.kernel("ferrite_w90_dense_i8_proj_bf16_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_dense_i8_proj_bf16_wmma_t16: {e}"));
                return;
            }
        };
        let f_kv = match kernels.kernel("ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16: {e}"));
                return;
            }
        };

        const K_MAX: usize = 4096;
        const OUT_MAX: usize = 2048;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * K_MAX // x_i8
                + T_MAX * (K_MAX / 128) * 4 // x_scales
                + 2 * (OUT_MAX * K_MAX) // w_a (up to 2048x4096), w_b (512x2048)
                + 2 * (OUT_MAX * (K_MAX / 128) * 2) // ws_a, ws_b (bf16)
                + 4 * (T_MAX * OUT_MAX * 2) // out_a1, out_a2, out_b1, out_b2
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 17D VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_MAX);
        let p_xs = arena.take(T_MAX * (K_MAX / 128) * 4);
        let p_w0 = arena.take(OUT_MAX * K_MAX);
        let p_ws0 = arena.take(OUT_MAX * (K_MAX / 128) * 2);
        let p_w1 = arena.take(512 * 2048);
        let p_ws1 = arena.take(512 * (2048 / 128) * 2);
        let p_out_a0 = arena.take(T_MAX * OUT_MAX * 2);
        let p_out_b0 = arena.take(T_MAX * OUT_MAX * 2);
        let p_out_a1 = arena.take(T_MAX * 512 * 2);
        let p_out_b1 = arena.take(T_MAX * 512 * 2);

        let x_host = synth_i8_sym(T_MAX * K_MAX, 0x17D1);
        let xs_host = synth_f32(T_MAX * (K_MAX / 128), 0x17D2, 0.005, 0.02);
        let w0_host = synth_i8_sym(OUT_MAX * K_MAX, 0x17D3);
        let ws0_host: Vec<u16> = synth_f32(OUT_MAX * (K_MAX / 128), 0x17D4, 0.002, 0.01)
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let w1_host = synth_i8_sym(512 * 2048, 0x17D5);
        let ws1_host: Vec<u16> = synth_f32(512 * (2048 / 128), 0x17D6, 0.002, 0.01)
            .into_iter()
            .map(f32_to_bf16)
            .collect();

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_w0, &w0_host))
            .and_then(|_| htod_slice(rt, stream, p_ws0, &ws0_host))
            .and_then(|_| htod_slice(rt, stream, p_w1, &w1_host))
            .and_then(|_| htod_slice(rt, stream, p_ws1, &ws1_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 17D upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>16} | {:>9} | {:>9} | {:>5} | {:>9} | {:>9} | {:>7} | {:>24}",
            "T", "op", "base(us)", "w90(us)", "calls", "base tot", "w90 tot", "speedup", "parity"
        );

        for &t in &[4usize, 8usize] {
            let mut tot_base_us = 0.0f64;
            let mut tot_w90_us = 0.0f64;

            for &(name, k_dim, out_dim, calls) in &[
                ("ssm_out 2048x4096", 4096usize, 2048usize, 30usize),
                ("attn_out 2048x2048", 2048usize, 2048usize, 10usize),
            ] {
                let g_sc = [(out_dim as u32).div_ceil(8), (t as u32).div_ceil(8), 1];
                let g_wm = [(out_dim as u32).div_ceil(16), (t as u32).div_ceil(16), 1];

                let mut a_sc = KernelArgs::new();
                a_sc.push(p_x)
                    .push(p_xs)
                    .push(p_w0)
                    .push(p_ws0)
                    .push(p_out_a0)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);

                let mut a_wm = KernelArgs::new();
                a_wm.push(p_x)
                    .push(p_xs)
                    .push(p_w0)
                    .push(p_ws0)
                    .push(p_out_b0)
                    .push(k_dim as u32)
                    .push(out_dim as u32)
                    .push(t as u32);

                if let Err(e) =
                    launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_sc)
                        .and_then(|_| {
                            launch_kernel(f_wmma, g_wm, blk_256, 0, stream.handle(), &mut a_wm)
                        })
                        .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17D {name} T={t} launch: {e}"));
                    return;
                }

                let oa = match dtoh_vec::<u16>(rt, stream, p_out_a0, t * out_dim) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D {name} T={t} dtoh a: {e}"));
                        return;
                    }
                };
                let ob = match dtoh_vec::<u16>(rt, stream, p_out_b0, t * out_dim) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D {name} T={t} dtoh b: {e}"));
                        return;
                    }
                };

                let mut nf = 0usize;
                let mut max_abs = 0.0f32;
                let mut max_rel = 0.0f32;
                let mut max_ulp = 0i32;
                for (&ra, &rb) in oa.iter().zip(ob.iter()) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        let diff = (fa - fb).abs();
                        max_abs = max_abs.max(diff);
                        max_rel = max_rel.max(diff / fa.abs().max(fb.abs()).max(1.0));
                        let ulp = if (ra ^ rb) & 0x8000 == 0 {
                            (ra as i32 - rb as i32).abs()
                        } else {
                            bf16_ulp_diff(ra, rb)
                        };
                        max_ulp = max_ulp.max(ulp);
                    }
                }

                let reps = 40usize;
                let mut t_sc = [0.0f64; ROUNDS];
                let mut t_wm = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (ra, rb) = if r % 2 == 0 {
                        let a = time_kernel_us(stream, f_scalar, g_sc, blk_256, &mut a_sc, 4, reps);
                        let b = time_kernel_us(stream, f_wmma, g_wm, blk_256, &mut a_wm, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_wmma, g_wm, blk_256, &mut a_wm, 4, reps);
                        let a = time_kernel_us(stream, f_scalar, g_sc, blk_256, &mut a_sc, 4, reps);
                        (a, b)
                    };
                    match (ra, rb) {
                        (Ok(a), Ok(b)) => {
                            t_sc[r] = a;
                            t_wm[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("17D {name} T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us_sc = median_f64(&mut t_sc);
                let us_wm = median_f64(&mut t_wm);
                let sp = us_sc / us_wm;
                tot_base_us += us_sc * calls as f64;
                tot_w90_us += us_wm * calls as f64;
                println!(
                    "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>5} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, max_ulp={max_ulp}, nf={nf}",
                    t,
                    name,
                    us_sc,
                    us_wm,
                    calls,
                    us_sc * calls as f64,
                    us_wm * calls as f64,
                    sp
                );
                tally.check(
                    &format!(
                        "17D {name} T={t}: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, max_ulp={max_ulp}, nf={nf}, {sp:.2}x"
                    ),
                    nf == 0 && (max_abs < 2e-2 || max_ulp <= 1),
                );
            }

            // Fused QSA K+V [512+512, 2048] x10 vs 2x scalar [512, 2048]
            {
                const IN_DIM: usize = 2048;
                const OUT_EACH: usize = 512;
                let g_sc = [(OUT_EACH as u32).div_ceil(8), (t as u32).div_ceil(8), 1];
                let g_kv = [
                    (OUT_EACH as u32).div_ceil(16),
                    2u32,
                    (t as u32).div_ceil(16),
                ];

                let mut a_k = KernelArgs::new();
                a_k.push(p_x)
                    .push(p_xs)
                    .push(p_w0)
                    .push(p_ws0)
                    .push(p_out_a0)
                    .push(IN_DIM as u32)
                    .push(OUT_EACH as u32)
                    .push(t as u32);

                let mut a_v = KernelArgs::new();
                a_v.push(p_x)
                    .push(p_xs)
                    .push(p_w1)
                    .push(p_ws1)
                    .push(p_out_a1)
                    .push(IN_DIM as u32)
                    .push(OUT_EACH as u32)
                    .push(t as u32);

                let mut a_kv = KernelArgs::new();
                a_kv.push(p_x)
                    .push(p_xs)
                    .push(p_w0)
                    .push(p_ws0)
                    .push(p_w1)
                    .push(p_ws1)
                    .push(p_out_b0)
                    .push(p_out_b1)
                    .push(IN_DIM as u32)
                    .push(OUT_EACH as u32)
                    .push(t as u32);

                if let Err(e) =
                    launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_k)
                        .and_then(|_| {
                            launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_v)
                        })
                        .and_then(|_| {
                            launch_kernel(f_kv, g_kv, blk_256, 0, stream.handle(), &mut a_kv)
                        })
                        .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17D qsa_kv T={t} launch: {e}"));
                    return;
                }

                let ka = match dtoh_vec::<u16>(rt, stream, p_out_a0, t * OUT_EACH) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D qsa_kv T={t} dtoh ka: {e}"));
                        return;
                    }
                };
                let kb = match dtoh_vec::<u16>(rt, stream, p_out_b0, t * OUT_EACH) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D qsa_kv T={t} dtoh kb: {e}"));
                        return;
                    }
                };
                let va = match dtoh_vec::<u16>(rt, stream, p_out_a1, t * OUT_EACH) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D qsa_kv T={t} dtoh va: {e}"));
                        return;
                    }
                };
                let vb = match dtoh_vec::<u16>(rt, stream, p_out_b1, t * OUT_EACH) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17D qsa_kv T={t} dtoh vb: {e}"));
                        return;
                    }
                };

                let mut nf = 0usize;
                let mut max_abs = 0.0f32;
                for (&ra, &rb) in ka.iter().zip(kb.iter()).chain(va.iter().zip(vb.iter())) {
                    let fa = bf16_to_f32(ra);
                    let fb = bf16_to_f32(rb);
                    if !fa.is_finite() || !fb.is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((fa - fb).abs());
                    }
                }

                let reps = 40usize;
                let mut t_sc = [0.0f64; ROUNDS];
                let mut t_kv = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (ra, rb) = if r % 2 == 0 {
                        let a = time_closure_us(stream, 4, reps, || {
                            launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_k)?;
                            launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_v)
                        });
                        let b = time_kernel_us(stream, f_kv, g_kv, blk_256, &mut a_kv, 4, reps);
                        (a, b)
                    } else {
                        let b = time_kernel_us(stream, f_kv, g_kv, blk_256, &mut a_kv, 4, reps);
                        let a = time_closure_us(stream, 4, reps, || {
                            launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_k)?;
                            launch_kernel(f_scalar, g_sc, blk_256, 0, stream.handle(), &mut a_v)
                        });
                        (a, b)
                    };
                    match (ra, rb) {
                        (Ok(a), Ok(b)) => {
                            t_sc[r] = a;
                            t_kv[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("17D qsa_kv T={t} timing: {e}"));
                            return;
                        }
                    }
                }
                let us_sc = median_f64(&mut t_sc);
                let us_kv = median_f64(&mut t_kv);
                let sp = us_sc / us_kv;
                tot_base_us += us_sc * 10.0;
                tot_w90_us += us_kv * 10.0;
                println!(
                    "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>5} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, nf={nf}",
                    t,
                    "qsa_kv 512+512",
                    us_sc,
                    us_kv,
                    10,
                    us_sc * 10.0,
                    us_kv * 10.0,
                    sp
                );
                println!(
                    "  {:>4} | {:>16} | {:>9} | {:>9} | {:>5} | {:>6.1} us | {:>6.1} us | {:>6.2}x | (30+10+10 trunk)",
                    t,
                    "TRUNK TOTAL",
                    "-",
                    "-",
                    50,
                    tot_base_us,
                    tot_w90_us,
                    tot_base_us / tot_w90_us
                );
                tally.check(
                    &format!(
                        "17D qsa_kv_proj T={t}: max_abs={max_abs:.2e}, nf={nf}, {sp:.2}x (trunk {:.2}x)",
                        tot_base_us / tot_w90_us
                    ),
                    nf == 0 && max_abs < 2e-2,
                );
            }
        }
    }

    // ---- 17E: Fused DFlash2 Conv Junctions ----
    {
        println!(
            "\n--- 17E: Fused DFlash2 Conv Junctions (w90_dflash_conv_proj_prep_quant_i8 & w90_dflash_conv_add_rmsnorm vs dflash_bf16_gemm_t8 + dflash_conv_bf16, T=8) ---"
        );
        let f_gemm = match kernels.kernel("ferrite_dflash_bf16_gemm_t8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dflash_bf16_gemm_t8: {e}"));
                return;
            }
        };
        let f_conv = match kernels.kernel("ferrite_dflash_conv_bf16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dflash_conv_bf16: {e}"));
                return;
            }
        };
        let f_prep90 = match kernels.kernel("ferrite_w90_dflash_conv_proj_prep_quant_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_dflash_conv_proj_prep_quant_i8: {e}"));
                return;
            }
        };
        let f_fin90 = match kernels.kernel("ferrite_w90_dflash_conv_add_rmsnorm") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w90_dflash_conv_add_rmsnorm: {e}"));
                return;
            }
        };

        const HIDDEN: usize = 2048;
        const COEF_PITCH: usize = 512;
        const NG: usize = 128;
        const BLOCK_SIZE: usize = 8;
        const T_ROWS: usize = 8;
        const EPS: f32 = 1e-6;
        const WADD: f32 = 1.0;

        let cap = align_up(
            T_ROWS * HIDDEN * 2 // x
                + COEF_PITCH * HIDDEN * 2 // w_proj
                + 2 * (2 * HIDDEN * 2) // base_prep, base_fin
                + T_ROWS * HIDDEN * 2 // res
                + HIDDEN * 2 // norm_w
                + 2 * (T_ROWS * COEF_PITCH * 2) // coef_a, coef_b
                + T_ROWS * HIDDEN * 2 // conv_tmp
                + 2 * (T_ROWS * HIDDEN) // qi8_a, qi8_b
                + 2 * (T_ROWS * (HIDDEN / 128) * 4) // qs_a, qs_b
                + 2 * (T_ROWS * HIDDEN * 2) // out_a, out_b
                + 2 * (T_ROWS * HIDDEN * 2) // norm_out_a, norm_out_b
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 17E VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_ROWS * HIDDEN * 2);
        let p_w = arena.take(COEF_PITCH * HIDDEN * 2);
        let p_base_prep = arena.take(2 * HIDDEN * 2);
        let p_base_fin = arena.take(2 * HIDDEN * 2);
        let p_res = arena.take(T_ROWS * HIDDEN * 2);
        let p_nw = arena.take(HIDDEN * 2);
        let p_coef_a = arena.take(T_ROWS * COEF_PITCH * 2);
        let p_coef_b = arena.take(T_ROWS * COEF_PITCH * 2);
        let p_conv_tmp = arena.take(T_ROWS * HIDDEN * 2);
        let p_qi8_a = arena.take(T_ROWS * HIDDEN);
        let p_qi8_b = arena.take(T_ROWS * HIDDEN);
        let p_qs_a = arena.take(T_ROWS * (HIDDEN / 128) * 4);
        let p_qs_b = arena.take(T_ROWS * (HIDDEN / 128) * 4);
        let p_out_a = arena.take(T_ROWS * HIDDEN * 2);
        let p_out_b = arena.take(T_ROWS * HIDDEN * 2);
        let p_nout_a = arena.take(T_ROWS * HIDDEN * 2);
        let p_nout_b = arena.take(T_ROWS * HIDDEN * 2);

        let x_host = synth_bf16(T_ROWS * HIDDEN, 0x17E1, 0.75);
        let w_host = synth_bf16(COEF_PITCH * HIDDEN, 0x17E2, 0.25);
        let base_prep_host = synth_bf16(2 * HIDDEN, 0x17E3, 0.5);
        let base_fin_host = synth_bf16(2 * HIDDEN, 0x17E4, 0.5);
        let res_host = synth_bf16(T_ROWS * HIDDEN, 0x17E5, 0.75);
        let nw_host = synth_bf16(HIDDEN, 0x17E6, 0.5);

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_base_prep, &base_prep_host))
            .and_then(|_| htod_slice(rt, stream, p_base_fin, &base_fin_host))
            .and_then(|_| htod_slice(rt, stream, p_res, &res_host))
            .and_then(|_| htod_slice(rt, stream, p_nw, &nw_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 17E upload: {e}"));
            return;
        }

        println!(
            "  {:>16} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>36}",
            "junction", "base(us)", "w90(us)", "base x10", "w90 x10", "speedup", "parity"
        );

        // 17E-1: proj + conv_prepare + quant_i8
        let (us_prep_base, us_prep_w90) = {
            let g_gemm = [(COEF_PITCH / 16) as u32, 1, 1];
            let g_conv = [T_ROWS as u32, 1, 1];
            let g_prep90 = [((HIDDEN / 128) + (COEF_PITCH - 2 * NG) / 16) as u32, 1, 1];

            let mut a_gemm = KernelArgs::new();
            a_gemm
                .push(p_x)
                .push(p_w)
                .push(p_coef_a)
                .push(HIDDEN as u32)
                .push(COEF_PITCH as u32)
                .push(T_ROWS as u32);

            let mut a_conv_p = KernelArgs::new();
            a_conv_p
                .push(p_x)
                .push(p_coef_a)
                .push(p_base_prep)
                .push(p_conv_tmp)
                .push(0u64)
                .push(p_qi8_a)
                .push(p_qs_a)
                .push(COEF_PITCH as u32)
                .push(0u32)
                .push(NG as u32)
                .push(BLOCK_SIZE as u32)
                .push(0u64)
                .push(0u64)
                .push(EPS)
                .push(WADD);

            let mut a_prep90 = KernelArgs::new();
            a_prep90
                .push(p_x)
                .push(p_w)
                .push(p_base_prep)
                .push(p_coef_b)
                .push(p_qi8_b)
                .push(p_qs_b)
                .push(HIDDEN as u32)
                .push(COEF_PITCH as u32)
                .push(NG as u32)
                .push(BLOCK_SIZE as u32)
                .push(T_ROWS as u32);

            if let Err(e) =
                launch_kernel(f_gemm, g_gemm, blk_256, 4096, stream.handle(), &mut a_gemm)
                    .and_then(|_| {
                        launch_kernel(f_conv, g_conv, blk_256, 0, stream.handle(), &mut a_conv_p)
                    })
                    .and_then(|_| {
                        launch_kernel(
                            f_prep90,
                            g_prep90,
                            blk_256,
                            0,
                            stream.handle(),
                            &mut a_prep90,
                        )
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17E prep launch: {e}"));
                return;
            }

            let coef_a = match dtoh_vec::<u16>(rt, stream, p_coef_a, T_ROWS * COEF_PITCH) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh coef_a: {e}"));
                    return;
                }
            };
            let coef_b = match dtoh_vec::<u16>(rt, stream, p_coef_b, T_ROWS * COEF_PITCH) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh coef_b: {e}"));
                    return;
                }
            };
            let i8_a = match dtoh_vec::<i8>(rt, stream, p_qi8_a, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh qi8_a: {e}"));
                    return;
                }
            };
            let i8_b = match dtoh_vec::<i8>(rt, stream, p_qi8_b, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh qi8_b: {e}"));
                    return;
                }
            };
            let sc_a = match dtoh_vec::<f32>(rt, stream, p_qs_a, T_ROWS * (HIDDEN / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh qs_a: {e}"));
                    return;
                }
            };
            let sc_b = match dtoh_vec::<f32>(rt, stream, p_qs_b, T_ROWS * (HIDDEN / 128)) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E prep dtoh qs_b: {e}"));
                    return;
                }
            };

            let mut nf = 0usize;
            let mut max_coef_abs = 0.0f32;
            for (&ra, &rb) in coef_a.iter().zip(coef_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_coef_abs = max_coef_abs.max((fa - fb).abs());
                }
            }
            let mut max_i8_diff = 0i32;
            for (&a, &b) in i8_a.iter().zip(i8_b.iter()) {
                max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
            }
            let mut max_sc_rel = 0.0f32;
            for (&sa, &sb) in sc_a.iter().zip(sc_b.iter()) {
                if !sa.is_finite() || !sb.is_finite() {
                    nf += 1;
                } else {
                    max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
                }
            }

            let reps = 50usize;
            let mut t_base = [0.0f64; ROUNDS];
            let mut t_w90 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_gemm,
                            g_gemm,
                            blk_256,
                            4096,
                            stream.handle(),
                            &mut a_gemm,
                        )?;
                        launch_kernel(f_conv, g_conv, blk_256, 0, stream.handle(), &mut a_conv_p)
                    });
                    let b = time_kernel_us(stream, f_prep90, g_prep90, blk_256, &mut a_prep90, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_prep90, g_prep90, blk_256, &mut a_prep90, 4, reps);
                    let a = time_closure_us(stream, 4, reps, || {
                        launch_kernel(
                            f_gemm,
                            g_gemm,
                            blk_256,
                            4096,
                            stream.handle(),
                            &mut a_gemm,
                        )?;
                        launch_kernel(f_conv, g_conv, blk_256, 0, stream.handle(), &mut a_conv_p)
                    });
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_base[r] = a;
                        t_w90[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17E prep timing: {e}"));
                        return;
                    }
                }
            }
            let us_prep_base = median_f64(&mut t_base);
            let us_prep_w90 = median_f64(&mut t_w90);
            let sp = us_prep_base / us_prep_w90;
            println!(
                "  {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | i8={max_i8_diff}, sc={max_sc_rel:.1e}, coef={max_coef_abs:.1e}",
                "proj+prep_quant",
                us_prep_base,
                us_prep_w90,
                us_prep_base * 10.0,
                us_prep_w90 * 10.0,
                sp
            );
            tally.check(
                &format!(
                    "17E conv_proj_prep_quant_i8: i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, coef_abs={max_coef_abs:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_i8_diff <= 1 && max_sc_rel < 1e-3 && max_coef_abs < 2e-2,
            );
            (us_prep_base, us_prep_w90)
        };

        // 17E-2: conv_finish + res_add + rmsnorm
        {
            let g_fin = [T_ROWS as u32, 1, 1];
            let mut a_conv_f = KernelArgs::new();
            a_conv_f
                .push(p_x)
                .push(p_coef_a)
                .push(p_base_fin)
                .push(p_out_a)
                .push(p_res)
                .push(0u64)
                .push(0u64)
                .push(COEF_PITCH as u32)
                .push((2 * NG) as u32)
                .push(NG as u32)
                .push(BLOCK_SIZE as u32)
                .push(p_nw)
                .push(p_nout_a)
                .push(EPS)
                .push(WADD);

            let mut a_fin90 = KernelArgs::new();
            a_fin90
                .push(p_x)
                .push(p_coef_a)
                .push(p_base_fin)
                .push(p_res)
                .push(p_nw)
                .push(p_out_b)
                .push(p_nout_b)
                .push(HIDDEN as u32)
                .push(COEF_PITCH as u32)
                .push((2 * NG) as u32)
                .push(NG as u32)
                .push(BLOCK_SIZE as u32)
                .push(EPS)
                .push(WADD);

            if let Err(e) =
                launch_kernel(f_conv, g_fin, blk_256, 0, stream.handle(), &mut a_conv_f)
                    .and_then(|_| {
                        launch_kernel(f_fin90, g_fin, blk_256, 0, stream.handle(), &mut a_fin90)
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("17E finish launch: {e}"));
                return;
            }

            let out_a = match dtoh_vec::<u16>(rt, stream, p_out_a, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E finish dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E finish dtoh out_b: {e}"));
                    return;
                }
            };
            let nout_a = match dtoh_vec::<u16>(rt, stream, p_nout_a, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E finish dtoh nout_a: {e}"));
                    return;
                }
            };
            let nout_b = match dtoh_vec::<u16>(rt, stream, p_nout_b, T_ROWS * HIDDEN) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("17E finish dtoh nout_b: {e}"));
                    return;
                }
            };

            let mut nf = 0usize;
            let mut max_out_abs = 0.0f32;
            for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_out_abs = max_out_abs.max((fa - fb).abs());
                }
            }
            let mut max_norm_abs = 0.0f32;
            for (&ra, &rb) in nout_a.iter().zip(nout_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_norm_abs = max_norm_abs.max((fa - fb).abs());
                }
            }

            let reps = 50usize;
            let mut t_base = [0.0f64; ROUNDS];
            let mut t_w90 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_conv, g_fin, blk_256, &mut a_conv_f, 4, reps);
                    let b = time_kernel_us(stream, f_fin90, g_fin, blk_256, &mut a_fin90, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_fin90, g_fin, blk_256, &mut a_fin90, 4, reps);
                    let a = time_kernel_us(stream, f_conv, g_fin, blk_256, &mut a_conv_f, 4, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_base[r] = a;
                        t_w90[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("17E finish timing: {e}"));
                        return;
                    }
                }
            }
            let us_fin_base = median_f64(&mut t_base);
            let us_fin_w90 = median_f64(&mut t_w90);
            let sp = us_fin_base / us_fin_w90;
            let comb_base = us_prep_base + us_fin_base;
            let comb_w90 = us_prep_w90 + us_fin_w90;
            println!(
                "  {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | out={max_out_abs:.2e}, norm={max_norm_abs:.2e}, nf={nf}",
                "conv_add_rmsnorm",
                us_fin_base,
                us_fin_w90,
                us_fin_base * 10.0,
                us_fin_w90 * 10.0,
                sp
            );
            println!(
                "  {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | (10x conv junctions)",
                "COMBINED (x10)",
                comb_base,
                comb_w90,
                comb_base * 10.0,
                comb_w90 * 10.0,
                comb_base / comb_w90
            );
            tally.check(
                &format!(
                    "17E conv_add_rmsnorm: out_abs={max_out_abs:.2e}, norm_abs={max_norm_abs:.2e}, nf={nf}, {sp:.2}x (combined {:.2}x)",
                    comb_base / comb_w90
                ),
                nf == 0 && max_out_abs < 2e-2 && max_norm_abs < 2e-2,
            );
        }
    }
}

// ===========================================================================
// Suite 18: Wave 91 R9700 Decode / Spec-Verify Kernels (18A - 18C)
// ===========================================================================

fn run_suite18_w91(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
) {
    println!(
        "\n=== Suite 18: Wave 91 R9700 Kernels (SharedExp High-Occ WMMA, GDN AB BF16 WMMA, 32-CTA Coop WMMA Router+Buildgrp) ==="
    );
    let blk_256 = [256u32, 1, 1];
    let blk_1024 = [1024u32, 1, 1];

    // ---- 18A: SharedExp High-Occ WMMA Pair ----
    {
        println!(
            "\n--- 18A: SharedExp High-Occ WMMA Pair (w91_shexp_gate_up_silu_wmma_t16 + w91_shexp_fwht_down_f32_wmma_t16 vs shexp_i8_gate_up_silu_had_fused + dense_i8_proj_f32_batched, T=4,8) ---"
        );
        let f_gu_base = match kernels.kernel("ferrite_shexp_i8_gate_up_silu_had_fused") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_shexp_i8_gate_up_silu_had_fused: {e}"));
                return;
            }
        };
        let f_dn_base = match kernels.kernel("ferrite_dense_i8_proj_f32_batched") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_i8_proj_f32_batched: {e}"));
                return;
            }
        };
        let f_gu_w91 = match kernels.kernel("ferrite_w91_shexp_gate_up_silu_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w91_shexp_gate_up_silu_wmma_t16: {e}"));
                return;
            }
        };
        let f_dn_w91 = match kernels.kernel("ferrite_w91_shexp_fwht_down_f32_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w91_shexp_fwht_down_f32_wmma_t16: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const INTER: usize = 512;
        const OUT_DIM: usize = 2048;
        const T_MAX: usize = 20;

        let cap = align_up(
            T_MAX * K_DIM // x_i8
                + T_MAX * (K_DIM / 128) * 4 // x_scales
                + 2 * INTER * K_DIM // w_gu_i8
                + 2 * INTER * (K_DIM / 128) * 2 // ws_gu_bf16
                + T_MAX * K_DIM * 2 // x_bf16
                + K_DIM * 2 // w_gate_bf16
                + OUT_DIM * INTER // w_dn_i8
                + OUT_DIM * (INTER / 128) * 2 // ws_dn_bf16
                + 2 * (T_MAX * 4) // shexp_gate_scalar a, b
                + T_MAX * INTER // mid_i8
                + T_MAX * (INTER / 128) * 4 // mid_scales
                + T_MAX * INTER * 4 // mid_f32
                + 2 * (T_MAX * OUT_DIM * 4) // out_f32 a, b
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 18A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x_i8 = arena.take(T_MAX * K_DIM);
        let p_x_sc = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_w_gu = arena.take(2 * INTER * K_DIM);
        let p_ws_gu = arena.take(2 * INTER * (K_DIM / 128) * 2);
        let p_x_bf16 = arena.take(T_MAX * K_DIM * 2);
        let p_w_gate = arena.take(K_DIM * 2);
        let p_w_dn = arena.take(OUT_DIM * INTER);
        let p_ws_dn = arena.take(OUT_DIM * (INTER / 128) * 2);
        let p_gsc_a = arena.take(T_MAX * 4);
        let p_gsc_b = arena.take(T_MAX * 4);
        let p_mid_i8 = arena.take(T_MAX * INTER);
        let p_mid_sc = arena.take(T_MAX * (INTER / 128) * 4);
        let p_mid_f32 = arena.take(T_MAX * INTER * 4);
        let p_out_a = arena.take(T_MAX * OUT_DIM * 4);
        let p_out_b = arena.take(T_MAX * OUT_DIM * 4);

        let x_i8_host = synth_i8_sym(T_MAX * K_DIM, 0x18A1);
        let x_sc_host = synth_f32(T_MAX * (K_DIM / 128), 0x18A2, 0.002, 0.01);
        let w_gu_host = synth_i8_sym(2 * INTER * K_DIM, 0x18A3);
        let ws_gu_host = synth_bf16(2 * INTER * (K_DIM / 128), 0x18A4, 0.01);
        let x_bf16_host = synth_bf16(T_MAX * K_DIM, 0x18A5, 0.25);
        let w_gate_host = synth_bf16(K_DIM, 0x18A6, 0.1);
        let w_dn_host = synth_i8_sym(OUT_DIM * INTER, 0x18A7);
        let ws_dn_host = synth_bf16(OUT_DIM * (INTER / 128), 0x18A8, 0.01);

        if let Err(e) = htod_slice(rt, stream, p_x_i8, &x_i8_host)
            .and_then(|_| htod_slice(rt, stream, p_x_sc, &x_sc_host))
            .and_then(|_| htod_slice(rt, stream, p_w_gu, &w_gu_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_gu, &ws_gu_host))
            .and_then(|_| htod_slice(rt, stream, p_x_bf16, &x_bf16_host))
            .and_then(|_| htod_slice(rt, stream, p_w_gate, &w_gate_host))
            .and_then(|_| htod_slice(rt, stream, p_w_dn, &w_dn_host))
            .and_then(|_| htod_slice(rt, stream, p_ws_dn, &ws_dn_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 18A upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>30}",
            "T", "op", "base(us)", "w91(us)", "base x40", "w91 x40", "speedup", "parity"
        );

        for &t in &[4usize, 8usize, 20usize] {
            let g_gu_base = [(INTER as u32).div_ceil(128), (t as u32).div_ceil(16), 1];
            let g_dn_base = [(OUT_DIM as u32).div_ceil(128), (t as u32).div_ceil(16), 1];
            let g_gu_w91 = [64u32, if t <= 32 { 1 } else { (t as u32).div_ceil(16) }, 1];
            let g_dn_w91 = [128u32, if t <= 32 { 1 } else { (t as u32).div_ceil(16) }, 1];

            let mut a_gu_base = KernelArgs::new();
            a_gu_base
                .push(p_x_i8)
                .push(p_x_sc)
                .push(p_w_gu)
                .push(p_ws_gu)
                .push(p_x_bf16)
                .push(p_w_gate)
                .push(p_gsc_a)
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(K_DIM as u32)
                .push(INTER as u32)
                .push(t as u32);

            let mut a_dn_base = KernelArgs::new();
            a_dn_base
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(p_w_dn)
                .push(p_ws_dn)
                .push(p_out_a)
                .push(INTER as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);

            let mut a_gu_w91 = KernelArgs::new();
            a_gu_w91
                .push(p_x_i8)
                .push(p_x_sc)
                .push(p_w_gu)
                .push(p_ws_gu)
                .push(p_x_bf16)
                .push(p_w_gate)
                .push(p_gsc_b)
                .push(p_mid_f32)
                .push(K_DIM as u32)
                .push(INTER as u32)
                .push(t as u32);

            let mut a_dn_w91 = KernelArgs::new();
            a_dn_w91
                .push(p_mid_f32)
                .push(p_w_dn)
                .push(p_ws_dn)
                .push(p_out_b)
                .push(INTER as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);

            if let Err(e) =
                launch_kernel(f_gu_base, g_gu_base, blk_256, 0, stream.handle(), &mut a_gu_base)
                    .and_then(|_| {
                        launch_kernel(f_dn_base, g_dn_base, blk_256, 0, stream.handle(), &mut a_dn_base)
                    })
                    .and_then(|_| {
                        launch_kernel(f_gu_w91, g_gu_w91, blk_256, 0, stream.handle(), &mut a_gu_w91)
                    })
                    .and_then(|_| {
                        launch_kernel(f_dn_w91, g_dn_w91, blk_256, 0, stream.handle(), &mut a_dn_w91)
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("18A T={t} launch: {e}"));
                return;
            }

            let out_a = match dtoh_vec::<f32>(rt, stream, p_out_a, t * OUT_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18A T={t} dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<f32>(rt, stream, p_out_b, t * OUT_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18A T={t} dtoh out_b: {e}"));
                    return;
                }
            };

            let mut nf = 0usize;
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (&fa, &fb) in out_a.iter().zip(out_b.iter()) {
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs = max_abs.max((fa - fb).abs());
                    max_ref = max_ref.max(fa.abs());
                }
            }
            let max_rel = max_abs / max_ref.max(1e-12);

            let reps = 40usize;
            let mut t_gu_base = [0.0f64; ROUNDS];
            let mut t_gu_w91 = [0.0f64; ROUNDS];
            let mut t_dn_base = [0.0f64; ROUNDS];
            let mut t_dn_w91 = [0.0f64; ROUNDS];
            let mut t_comb_base = [0.0f64; ROUNDS];
            let mut t_comb_w91 = [0.0f64; ROUNDS];

            for r in 0..ROUNDS {
                let (r_gu_a, r_gu_b, r_dn_a, r_dn_b, r_c_a, r_c_b) = if r % 2 == 0 {
                    let ga = time_kernel_us(stream, f_gu_base, g_gu_base, blk_256, &mut a_gu_base, 5, reps);
                    let gb = time_kernel_us(stream, f_gu_w91, g_gu_w91, blk_256, &mut a_gu_w91, 5, reps);
                    let da = time_kernel_us(stream, f_dn_base, g_dn_base, blk_256, &mut a_dn_base, 5, reps);
                    let db = time_kernel_us(stream, f_dn_w91, g_dn_w91, blk_256, &mut a_dn_w91, 5, reps);
                    let ca = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_gu_base, g_gu_base, blk_256, 0, stream.handle(), &mut a_gu_base)?;
                        launch_kernel(f_dn_base, g_dn_base, blk_256, 0, stream.handle(), &mut a_dn_base)
                    });
                    let cb = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_gu_w91, g_gu_w91, blk_256, 0, stream.handle(), &mut a_gu_w91)?;
                        launch_kernel(f_dn_w91, g_dn_w91, blk_256, 0, stream.handle(), &mut a_dn_w91)
                    });
                    (ga, gb, da, db, ca, cb)
                } else {
                    let gb = time_kernel_us(stream, f_gu_w91, g_gu_w91, blk_256, &mut a_gu_w91, 5, reps);
                    let ga = time_kernel_us(stream, f_gu_base, g_gu_base, blk_256, &mut a_gu_base, 5, reps);
                    let db = time_kernel_us(stream, f_dn_w91, g_dn_w91, blk_256, &mut a_dn_w91, 5, reps);
                    let da = time_kernel_us(stream, f_dn_base, g_dn_base, blk_256, &mut a_dn_base, 5, reps);
                    let cb = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_gu_w91, g_gu_w91, blk_256, 0, stream.handle(), &mut a_gu_w91)?;
                        launch_kernel(f_dn_w91, g_dn_w91, blk_256, 0, stream.handle(), &mut a_dn_w91)
                    });
                    let ca = time_closure_us(stream, 5, reps, || {
                        launch_kernel(f_gu_base, g_gu_base, blk_256, 0, stream.handle(), &mut a_gu_base)?;
                        launch_kernel(f_dn_base, g_dn_base, blk_256, 0, stream.handle(), &mut a_dn_base)
                    });
                    (ga, gb, da, db, ca, cb)
                };
                match (r_gu_a, r_gu_b, r_dn_a, r_dn_b, r_c_a, r_c_b) {
                    (Ok(ga), Ok(gb), Ok(da), Ok(db), Ok(ca), Ok(cb)) => {
                        t_gu_base[r] = ga;
                        t_gu_w91[r] = gb;
                        t_dn_base[r] = da;
                        t_dn_w91[r] = db;
                        t_comb_base[r] = ca;
                        t_comb_w91[r] = cb;
                    }
                    (Err(e), _, _, _, _, _)
                    | (_, Err(e), _, _, _, _)
                    | (_, _, Err(e), _, _, _)
                    | (_, _, _, Err(e), _, _)
                    | (_, _, _, _, Err(e), _)
                    | (_, _, _, _, _, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("18A T={t} timing: {e}"));
                        return;
                    }
                }
            }

            let us_gu_base = median_f64(&mut t_gu_base);
            let us_gu_w91 = median_f64(&mut t_gu_w91);
            let us_dn_base = median_f64(&mut t_dn_base);
            let us_dn_w91 = median_f64(&mut t_dn_w91);
            let us_comb_base = median_f64(&mut t_comb_base);
            let us_comb_w91 = median_f64(&mut t_comb_w91);

            let sp_gu = us_gu_base / us_gu_w91;
            let sp_dn = us_dn_base / us_dn_w91;
            let sp_comb = us_comb_base / us_comb_w91;

            println!(
                "  {:>4} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | -",
                t,
                "gu",
                us_gu_base,
                us_gu_w91,
                us_gu_base * 40.0,
                us_gu_w91 * 40.0,
                sp_gu
            );
            println!(
                "  {:>4} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | -",
                t,
                "down",
                us_dn_base,
                us_dn_w91,
                us_dn_base * 40.0,
                us_dn_w91 * 40.0,
                sp_dn
            );
            println!(
                "  {:>4} | {:>10} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, nf={nf}",
                t,
                "combined",
                us_comb_base,
                us_comb_w91,
                us_comb_base * 40.0,
                us_comb_w91 * 40.0,
                sp_comb
            );
            tally.check(
                &format!(
                    "18A shexp_wmma_pair T={t}: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, nf={nf}, gu={sp_gu:.2}x, down={sp_dn:.2}x, comb={sp_comb:.2}x"
                ),
                nf == 0 && max_rel < 2e-2,
            );
        }
    }

    // ---- 18B: GDN AB BF16 WMMA ----
    {
        println!(
            "\n--- 18B: GDN AB BF16 WMMA (w91_dense_bf16_proj_wmma_t16 vs ferrite_dense_bf16_proj, [64, 2048], T=4,8) ---"
        );
        let f_base = match kernels.kernel("ferrite_dense_bf16_proj") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_dense_bf16_proj: {e}"));
                return;
            }
        };
        let f_w91 = match kernels.kernel("ferrite_w91_dense_bf16_proj_wmma_t16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w91_dense_bf16_proj_wmma_t16: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const OUT_DIM: usize = 64;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * K_DIM * 2 + OUT_DIM * K_DIM * 2 + 2 * (T_MAX * OUT_DIM * 4) + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 18B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM * 2);
        let p_w = arena.take(OUT_DIM * K_DIM * 2);
        let p_out_a = arena.take(T_MAX * OUT_DIM * 4);
        let p_out_b = arena.take(T_MAX * OUT_DIM * 4);

        let x_host = synth_bf16(T_MAX * K_DIM, 0x18B1, 0.25);
        let w_host = synth_bf16(OUT_DIM * K_DIM, 0x18B2, 0.25);
        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 18B upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>30}",
            "T", "base(us)", "w91(us)", "base x30", "w91 x30", "speedup", "parity"
        );

        for &t in &[4usize, 8usize] {
            let g_base = [(OUT_DIM as u32).div_ceil(8), t as u32, 1];
            let g_w91 = [4u32, (t as u32).div_ceil(16), 1];

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_x)
                .push(p_w)
                .push(p_out_a)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32);

            let mut a_w91 = KernelArgs::new();
            a_w91
                .push(p_x)
                .push(p_w)
                .push(p_out_b)
                .push(K_DIM as u32)
                .push(OUT_DIM as u32)
                .push(t as u32);

            if let Err(e) =
                launch_kernel(f_base, g_base, blk_256, 0, stream.handle(), &mut a_base)
                    .and_then(|_| launch_kernel(f_w91, g_w91, blk_256, 0, stream.handle(), &mut a_w91))
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("18B T={t} launch: {e}"));
                return;
            }

            let oa = match dtoh_vec::<f32>(rt, stream, p_out_a, t * OUT_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18B T={t} dtoh out_a: {e}"));
                    return;
                }
            };
            let ob = match dtoh_vec::<f32>(rt, stream, p_out_b, t * OUT_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18B T={t} dtoh out_b: {e}"));
                    return;
                }
            };

            let mut nf = 0usize;
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (&fa, &fb) in oa.iter().zip(ob.iter()) {
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_abs = max_abs.max((fa - fb).abs());
                    max_ref = max_ref.max(fa.abs());
                }
            }
            let max_rel = max_abs / max_ref.max(1e-12);

            let reps = 40usize;
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_base, g_base, blk_256, &mut a_base, 5, reps);
                    let b = time_kernel_us(stream, f_w91, g_w91, blk_256, &mut a_w91, 5, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_w91, g_w91, blk_256, &mut a_w91, 5, reps);
                    let a = time_kernel_us(stream, f_base, g_base, blk_256, &mut a_base, 5, reps);
                    (a, b)
                };
                match (rb, rw) {
                    (Ok(a), Ok(b)) => {
                        tb[r] = a;
                        tw[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("18B T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_base = median_f64(&mut tb);
            let us_w91 = median_f64(&mut tw);
            let sp = us_base / us_w91;
            println!(
                "  {:>4} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, nf={nf}",
                t,
                us_base,
                us_w91,
                us_base * 30.0,
                us_w91 * 30.0,
                sp
            );
            tally.check(
                &format!(
                    "18B gdn_ab_bf16_wmma T={t}: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && max_rel < 1e-2,
            );
        }
    }

    // ---- 18C: 32-CTA Cooperative BF16 WMMA Router+Buildgrp ----
    {
        println!(
            "\n--- 18C: 32-CTA Cooperative BF16 WMMA Router+Buildgrp (w91_router_topk8_wmma_fused_buildgrp vs ferrite_router_topk8_fused_buildgrp, T=4,8) ---"
        );
        let f_base = match kernels.kernel("ferrite_router_topk8_fused_buildgrp") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_router_topk8_fused_buildgrp: {e}"));
                return;
            }
        };
        let f_w91 = match kernels.kernel("ferrite_w91_router_topk8_wmma_fused_buildgrp") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w91_router_topk8_wmma_fused_buildgrp: {e}"));
                return;
            }
        };

        const HIDDEN: usize = 2048;
        const N_EXP: usize = 256;
        const TOP_K: usize = 8;
        const MAX_G: usize = 64;
        const T_MAX: usize = 8;

        let cap = align_up(
            T_MAX * HIDDEN * 2 // hidden_bf16
                + N_EXP * HIDDEN * 2 // router_w
                + 2 * T_MAX * N_EXP * 4 // scratch_logits [2, T, 256]
                + 2 * (T_MAX * TOP_K * 4) // expert_ids
                + 2 * (T_MAX * TOP_K * 4) // expert_weights
                + 2 * (MAX_G * 4) // grp_exp_ids
                + 2 * (MAX_G * 4) // grp_counts
                + 2 * (MAX_G * 16 * 4) // grp_tok_ids
                + 2 * (MAX_G * 16 * 4) // grp_out_slots
                + 2 * (MAX_G * 16 * 4) // grp_weights
                + 128 // barriers a, b
                + 16_384,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 18C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_hid = arena.take(T_MAX * HIDDEN * 2);
        let p_w = arena.take(N_EXP * HIDDEN * 2);
        let p_scratch_logits = arena.take(2 * T_MAX * N_EXP * 4);
        let p_ids_a = arena.take(T_MAX * TOP_K * 4);
        let p_ids_b = arena.take(T_MAX * TOP_K * 4);
        let p_ws_a = arena.take(T_MAX * TOP_K * 4);
        let p_ws_b = arena.take(T_MAX * TOP_K * 4);
        let p_gexp_a = arena.take(MAX_G * 4);
        let p_gexp_b = arena.take(MAX_G * 4);
        let p_gcnt_a = arena.take(MAX_G * 4);
        let p_gcnt_b = arena.take(MAX_G * 4);
        let p_gtok_a = arena.take(MAX_G * 16 * 4);
        let p_gtok_b = arena.take(MAX_G * 16 * 4);
        let p_gslot_a = arena.take(MAX_G * 16 * 4);
        let p_gslot_b = arena.take(MAX_G * 16 * 4);
        let p_gw_a = arena.take(MAX_G * 16 * 4);
        let p_gw_b = arena.take(MAX_G * 16 * 4);
        let p_bar_a = arena.take(64);
        let p_bar_b = arena.take(64);

        let hid_host = synth_bf16(T_MAX * HIDDEN, 0x18C1, 1.0);
        let w_host = synth_bf16(N_EXP * HIDDEN, 0x18C2, 0.25);
        let zeros_g = vec![0u32; MAX_G];
        let zeros_g16 = vec![0u32; MAX_G * 16];
        let zeros_bar = [0u32; 16];

        if let Err(e) = htod_slice(rt, stream, p_hid, &hid_host)
            .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
            .and_then(|_| htod_slice(rt, stream, p_bar_a, &zeros_bar))
            .and_then(|_| htod_slice(rt, stream, p_bar_b, &zeros_bar))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 18C upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>36}",
            "T", "base(us)", "w91(us)", "base x40", "w91 x40", "speedup", "parity"
        );

        for &t in &[4usize, 8usize] {
            if let Err(e) = htod_slice(rt, stream, p_gexp_a, &zeros_g)
                .and_then(|_| htod_slice(rt, stream, p_gexp_b, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gcnt_a, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gcnt_b, &zeros_g))
                .and_then(|_| htod_slice(rt, stream, p_gtok_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gtok_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gslot_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gslot_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gw_a, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_gw_b, &zeros_g16))
                .and_then(|_| htod_slice(rt, stream, p_bar_a, &zeros_bar))
                .and_then(|_| htod_slice(rt, stream, p_bar_b, &zeros_bar))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("18C T={t} zero desc: {e}"));
                return;
            }

            let g_base = [t as u32, 1, 1];
            let g_w91 = [32u32, 1, 1];

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_hid)
                .push(p_w)
                .push(p_ids_a)
                .push(p_ws_a)
                .push(p_gexp_a)
                .push(p_gcnt_a)
                .push(p_gtok_a)
                .push(p_gslot_a)
                .push(p_gw_a)
                .push(p_bar_a)
                .push(HIDDEN as u32)
                .push(t as u32)
                .push(MAX_G as u32);

            let mut a_w91 = KernelArgs::new();
            a_w91
                .push(p_hid)
                .push(p_w)
                .push(p_scratch_logits)
                .push(p_ids_b)
                .push(p_ws_b)
                .push(p_gexp_b)
                .push(p_gcnt_b)
                .push(p_gtok_b)
                .push(p_gslot_b)
                .push(p_gw_b)
                .push(p_bar_b)
                .push(HIDDEN as u32)
                .push(t as u32)
                .push(MAX_G as u32);

            if let Err(e) =
                launch_kernel(f_base, g_base, blk_1024, 0, stream.handle(), &mut a_base)
                    .and_then(|_| {
                        launch_kernel(f_w91, g_w91, blk_256, 0, stream.handle(), &mut a_w91)
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("18C T={t} launch: {e}"));
                return;
            }

            let ids_a = match dtoh_vec::<i32>(rt, stream, p_ids_a, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh ids_a: {e}"));
                    return;
                }
            };
            let ids_b = match dtoh_vec::<i32>(rt, stream, p_ids_b, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh ids_b: {e}"));
                    return;
                }
            };
            let ws_a = match dtoh_vec::<f32>(rt, stream, p_ws_a, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh ws_a: {e}"));
                    return;
                }
            };
            let ws_b = match dtoh_vec::<f32>(rt, stream, p_ws_b, t * TOP_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh ws_b: {e}"));
                    return;
                }
            };
            let gexp_a = match dtoh_vec::<u32>(rt, stream, p_gexp_a, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gexp_a: {e}"));
                    return;
                }
            };
            let gexp_b = match dtoh_vec::<u32>(rt, stream, p_gexp_b, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gexp_b: {e}"));
                    return;
                }
            };
            let gcnt_a = match dtoh_vec::<u32>(rt, stream, p_gcnt_a, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gcnt_a: {e}"));
                    return;
                }
            };
            let gcnt_b = match dtoh_vec::<u32>(rt, stream, p_gcnt_b, MAX_G) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gcnt_b: {e}"));
                    return;
                }
            };
            let gtok_a = match dtoh_vec::<u32>(rt, stream, p_gtok_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gtok_a: {e}"));
                    return;
                }
            };
            let gtok_b = match dtoh_vec::<u32>(rt, stream, p_gtok_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gtok_b: {e}"));
                    return;
                }
            };
            let gslot_a = match dtoh_vec::<u32>(rt, stream, p_gslot_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gslot_a: {e}"));
                    return;
                }
            };
            let gslot_b = match dtoh_vec::<u32>(rt, stream, p_gslot_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gslot_b: {e}"));
                    return;
                }
            };
            let gw_a = match dtoh_vec::<f32>(rt, stream, p_gw_a, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gw_a: {e}"));
                    return;
                }
            };
            let gw_b = match dtoh_vec::<f32>(rt, stream, p_gw_b, MAX_G * 16) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("18C T={t} dtoh gw_b: {e}"));
                    return;
                }
            };

            let id_diffs = ids_a.iter().zip(ids_b.iter()).filter(|(a, b)| a != b).count();
            let gcnt_diffs = gcnt_a
                .iter()
                .zip(gcnt_b.iter())
                .filter(|(a, b)| a != b)
                .count();
            let mut gexp_diffs = 0usize;
            let mut gtok_diffs = 0usize;
            let mut gslot_diffs = 0usize;
            let mut nf = 0usize;
            let mut w_abs = 0.0f32;
            for (&a, &b) in ws_a.iter().zip(ws_b.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    nf += 1;
                } else {
                    w_abs = w_abs.max((a - b).abs());
                }
            }
            for g in 0..MAX_G {
                let ca = gcnt_a[g];
                let cb = gcnt_b[g];
                if ca > 0 || cb > 0 {
                    if gexp_a[g] != gexp_b[g] {
                        gexp_diffs += 1;
                    }
                    let n = (ca.max(cb) as usize).min(16);
                    for j in 0..n {
                        let idx = g * 16 + j;
                        if gtok_a[idx] != gtok_b[idx] {
                            gtok_diffs += 1;
                        }
                        if gslot_a[idx] != gslot_b[idx] {
                            gslot_diffs += 1;
                        }
                        let wa = gw_a[idx];
                        let wb = gw_b[idx];
                        if !wa.is_finite() || !wb.is_finite() {
                            nf += 1;
                        } else {
                            w_abs = w_abs.max((wa - wb).abs());
                        }
                    }
                }
            }
            let grp_diffs = gcnt_diffs + gexp_diffs + gtok_diffs + gslot_diffs;

            let reps = 40usize;
            let mut t_base = [0.0f64; ROUNDS];
            let mut t_w91 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (ra, rb) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_base, g_base, blk_1024, &mut a_base, 5, reps);
                    let b = time_kernel_us(stream, f_w91, g_w91, blk_256, &mut a_w91, 5, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_w91, g_w91, blk_256, &mut a_w91, 5, reps);
                    let a = time_kernel_us(stream, f_base, g_base, blk_1024, &mut a_base, 5, reps);
                    (a, b)
                };
                match (ra, rb) {
                    (Ok(a), Ok(b)) => {
                        t_base[r] = a;
                        t_w91[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("18C T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_base = median_f64(&mut t_base);
            let us_w91 = median_f64(&mut t_w91);
            let sp = us_base / us_w91;
            println!(
                "  {:>4} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | id={id_diffs}, grp={grp_diffs}, w_abs={w_abs:.2e}, nf={nf}",
                t,
                us_base,
                us_w91,
                us_base * 40.0,
                us_w91 * 40.0,
                sp
            );
            tally.check(
                &format!(
                    "18C router_32cta_wmma T={t}: id_diffs={id_diffs}, grp_diffs={grp_diffs}, w_abs={w_abs:.2e}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && id_diffs == 0 && grp_diffs == 0 && w_abs < 1e-3,
            );
        }
    }
}

// ===========================================================================
// Suite 19: Wave 92 Parity & Microbenchmark Suite (19A - 19D)
// ===========================================================================

fn suite_filter_allows(filter: &Option<Vec<String>>, tags: &[&str]) -> bool {
    match filter {
        None => true,
        Some(items) => items.iter().any(|item| {
            tags.iter().any(|tag| item == tag)
        }),
    }
}

fn run_suite19_w92(
    tally: &mut Tally,
    rt: &Arc<HipRuntime>,
    stream: &mut HipStreamGuard,
    kernels: &LoadedKernelTable,
    suite_filter: &Option<Vec<String>>,
) {
    println!(
        "\n=== Suite 19: Wave 92 Parity & Microbenchmark Suite (QSA Indexer 180K/640K, Union-Tiled QSA Prefill, Low-T MoE, DFlash2 Ring/cmax/direct_x) ==="
    );
    let blk_32 = [32u32, 1, 1];
    let blk_128 = [128u32, 1, 1];
    let blk_256 = [256u32, 1, 1];
    let blk_1024 = [1024u32, 1, 1];

    // ---- 19A: 180K (45,000 pages) & 640K (160,000 pages) QSA Indexer Parity & Speedup ----
    if suite_filter_allows(suite_filter, &["19", "19a"]) {
        println!(
            "\n--- 19A: 180K (45,000 pages) & 640K (160,000 pages) QSA Indexer Parity & Speedup ---"
        );
        let f_sc_base = match kernels.kernel("ferrite_qsa_score_pages_bf16_wmma") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_qsa_score_pages_bf16_wmma: {e}"));
                return;
            }
        };
        let f_sc_lds_q = match kernels.kernel("ferrite_w92_qsa_score_pages_bf16_wmma_lds_q") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_qsa_score_pages_bf16_wmma_lds_q: {e}"));
                return;
            }
        };
        let f_sc_m64 = match kernels.kernel("ferrite_w92_qsa_score_pages_bf16_wmma_m64") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_qsa_score_pages_bf16_wmma_m64: {e}"));
                return;
            }
        };
        let f_sel_w84 = match kernels.kernel("ferrite_w84_qsa_select_top512_1024") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w84_qsa_select_top512_1024: {e}"));
                return;
            }
        };
        let f_sel_chunk = match kernels.kernel("ferrite_w92_qsa_select_chunk_top512") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_qsa_select_chunk_top512: {e}"));
                return;
            }
        };
        let f_sel_merge = match kernels.kernel("ferrite_w92_qsa_select_merge_top512") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_qsa_select_merge_top512: {e}"));
                return;
            }
        };
        let f_sel_wide = match kernels.kernel("ferrite_w92_qsa_select_wide_sampled") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_qsa_select_wide_sampled: {e}"));
                return;
            }
        };

        const PAGES_180K: usize = 45_000;
        const PAGES_640K: usize = 160_000;
        const T_DECODE: usize = 8;
        const T_WIDE: usize = 256;
        const BUDGET: usize = 512;
        const MAX_SCORES_ELEMS: usize = T_WIDE * PAGES_180K; // 11,520,000 (> 8 * 160,000)
        const MAX_CHUNKS: usize = 20; // ceil(160_000 / 8192)

        let cap = align_up(
            T_WIDE * 4 * 128 * 2 // q_bf16
                + PAGES_640K * 128 * 2 // blk_k_bf16
                + T_WIDE * 4 // positions
                + 2 * MAX_SCORES_ELEMS * 4 // scores_a, scores_b
                + T_DECODE * MAX_CHUNKS * BUDGET * 4 // chunk_ids
                + T_DECODE * MAX_CHUNKS * BUDGET * 4 // chunk_scores
                + 2 * T_WIDE * BUDGET * 4 // sel_a, sel_b
                + 2 * T_WIDE * 4 // nsel_a, nsel_b
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 19A VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(T_WIDE * 4 * 128 * 2);
        let p_blk_k = arena.take(PAGES_640K * 128 * 2);
        let p_pos = arena.take(T_WIDE * 4);
        let p_scores_a = arena.take(MAX_SCORES_ELEMS * 4);
        let p_scores_b = arena.take(MAX_SCORES_ELEMS * 4);
        let p_chunk_ids = arena.take(T_DECODE * MAX_CHUNKS * BUDGET * 4);
        let p_chunk_scores = arena.take(T_DECODE * MAX_CHUNKS * BUDGET * 4);
        let p_sel_a = arena.take(T_WIDE * BUDGET * 4);
        let p_sel_b = arena.take(T_WIDE * BUDGET * 4);
        let p_nsel_a = arena.take(T_WIDE * 4);
        let p_nsel_b = arena.take(T_WIDE * 4);

        let q_host = synth_bf16(T_WIDE * 4 * 128, 0x19A1, 0.5);
        let k_host = synth_bf16(PAGES_640K * 128, 0x19A2, 0.5);
        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_blk_k, &k_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 19A upload q/blk_k: {e}"));
            return;
        }

        let zero_scores_vec = vec![0.0f32; MAX_SCORES_ELEMS];
        let sentinel_sel = vec![-999i32; T_WIDE * BUDGET];
        let sentinel_nsel = vec![0xDEAD_BEEFu32; T_WIDE];

        println!(
            "  {:>10} | {:>4} | {:>7} | {:>9} | {:>9} | {:>7} | {:>28}",
            "scorer", "T", "n_pages", "base(us)", "w92(us)", "speedup", "parity"
        );

        // 19A-1 & 19A-2: Scorers
        let score_cases: [(&str, usize, usize, bool); 3] = [
            ("lds_q_180k", T_DECODE, PAGES_180K, false),
            ("lds_q_640k", T_DECODE, PAGES_640K, false),
            ("m64_180k", T_WIDE, PAGES_180K, true),
        ];
        for &(label, t, n_pages, is_m64) in &score_cases {
            let pos_host: Vec<u32> = (0..t)
                .map(|tok| (n_pages as u32) * 4 - 8 + (tok as u32))
                .collect();
            let max_complete = pos_host
                .iter()
                .map(|&p| (p + 1) >> 2)
                .max()
                .unwrap_or(0);
            let tiles = max_complete.div_ceil(16);

            let qt_base = (t as u32).div_ceil(16);
            let tpw_base = (tiles * qt_base).div_ceil(4096).max(4);
            let gx_base = tiles.div_ceil(tpw_base * 4).max(1);
            let g_base = [gx_base, qt_base, 1];

            let (f_w92, g_w92, tpw_w92) = if is_m64 {
                let qt_m64 = (t as u32).div_ceil(64);
                let tpw_m64 = (tiles * qt_m64).div_ceil(1024).max(4);
                let gx_m64 = tiles.div_ceil(tpw_m64).max(1);
                (f_sc_m64, [gx_m64, qt_m64, 1], tpw_m64)
            } else {
                (f_sc_lds_q, g_base, tpw_base)
            };

            let mut a_base = KernelArgs::new();
            a_base
                .push(p_q)
                .push(p_blk_k)
                .push(p_pos)
                .push(p_scores_a)
                .push(n_pages as u32)
                .push(t as u32)
                .push(tpw_base);

            let mut a_w92 = KernelArgs::new();
            a_w92
                .push(p_q)
                .push(p_blk_k)
                .push(p_pos)
                .push(p_scores_b)
                .push(n_pages as u32)
                .push(t as u32)
                .push(tpw_w92);

            let sc_elems = t * n_pages;
            if let Err(e) = htod_slice(rt, stream, p_pos, &pos_host)
                .and_then(|_| htod_slice(rt, stream, p_scores_a, &zero_scores_vec[..sc_elems]))
                .and_then(|_| htod_slice(rt, stream, p_scores_b, &zero_scores_vec[..sc_elems]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| {
                    launch_kernel(f_sc_base, g_base, blk_128, 0, stream.handle(), &mut a_base)
                })
                .and_then(|_| {
                    launch_kernel(f_w92, g_w92, blk_128, 0, stream.handle(), &mut a_w92)
                })
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19A {label} launch: {e}"));
                return;
            }

            let sa = match dtoh_vec::<f32>(rt, stream, p_scores_a, sc_elems) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh scores_a: {e}"));
                    return;
                }
            };
            let sb = match dtoh_vec::<f32>(rt, stream, p_scores_b, sc_elems) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh scores_b: {e}"));
                    return;
                }
            };

            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut nf = 0usize;
            let mut oob_nz = 0usize;
            for tok in 0..t {
                let nc = (((pos_host[tok] + 1) >> 2) as usize).min(n_pages);
                let ra = &sa[tok * n_pages..(tok + 1) * n_pages];
                let rb = &sb[tok * n_pages..(tok + 1) * n_pages];
                for p in 0..nc {
                    if !ra[p].is_finite() || !rb[p].is_finite() {
                        nf += 1;
                    } else {
                        max_abs = max_abs.max((ra[p] - rb[p]).abs());
                        max_ref = max_ref.max(ra[p].abs());
                    }
                }
                for p in nc..n_pages {
                    if ra[p].to_bits() != 0 || rb[p].to_bits() != 0 {
                        oob_nz += 1;
                    }
                }
            }
            let max_rel = max_abs / max_ref.max(1e-12);

            let reps = if is_m64 { 15usize } else { 30usize };
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_sc_base, g_base, blk_128, &mut a_base, 4, reps);
                    let b = time_kernel_us(stream, f_w92, g_w92, blk_128, &mut a_w92, 4, reps);
                    (a, b)
                } else {
                    let b = time_kernel_us(stream, f_w92, g_w92, blk_128, &mut a_w92, 4, reps);
                    let a = time_kernel_us(stream, f_sc_base, g_base, blk_128, &mut a_base, 4, reps);
                    (a, b)
                };
                match (rb, rw) {
                    (Ok(a), Ok(b)) => {
                        tb[r] = a;
                        tw[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19A {label} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let w92_us = median_f64(&mut tw);
            let sp = base_us / w92_us;
            println!(
                "  {:>10} | {:>4} | {:>7} | {:>9.2} | {:>9.2} | {:>6.2}x | abs={max_abs:.2e} rel={max_rel:.2e} oob={oob_nz}",
                label, t, n_pages, base_us, w92_us, sp
            );
            tally.check(
                &format!(
                    "19A score_{label}: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, oob={oob_nz}, nf={nf}, {sp:.2}x"
                ),
                nf == 0 && oob_nz == 0 && max_abs < 1e-3 && max_rel < 1e-3,
            );
        }

        // 19A-3 & 19A-4: Selectors (chunk+merge at T=8 for 45K & 160K; wide_sampled at T=256 for 45K)
        println!(
            "\n  {:>16} | {:>4} | {:>7} | {:<14} | {:>9} | {:>9} | {:>7} | {:>14}",
            "selector", "T", "n_pages", "dist", "w84 (us)", "w92 (us)", "speedup", "diff (sel/n)"
        );

        let build_scores_with_ties =
            |t: usize, n_pages: usize, mode: usize, seed: u64| -> (Vec<u32>, Vec<f32>) {
                let mut pos_host = Vec::with_capacity(t);
                for tok in 0..t {
                    // Mix pos%4 != 3 (partial tail page) and pos%4 == 3 (complete pages)
                    // as well as non-vec4 n_complete lengths.
                    let pos = match tok % 4 {
                        0 => (n_pages as u32) * 4 - 8, // n_complete = n_pages - 2, tail = n_pages - 2
                        1 => (n_pages as u32) * 4 - 5, // n_complete = n_pages - 1, no tail
                        2 => (n_pages as u32) * 4 - 4, // n_complete = n_pages - 1, tail = n_pages - 1
                        _ => (n_pages as u32) * 4 - 1, // n_complete = n_pages, no tail
                    };
                    pos_host.push(pos);
                }
                let mut sc = vec![0.0f32; t * n_pages];
                let mut rng = Rng::new(seed);
                if mode == 2 {
                    // Adversarial all-equal tie case (forces exact radix tie-break + fallback).
                    sc.fill(1.25f32);
                } else {
                    for tok in 0..t {
                        let nc = ((pos_host[tok] + 1) >> 2) as usize;
                        let row = &mut sc[tok * n_pages..(tok + 1) * n_pages];
                        for (p, slot) in row[..nc].iter_mut().enumerate() {
                            if mode == 0 {
                                // Realistic positive scores with quantized tie clusters.
                                if p % 64 == 0 {
                                    *slot = ((rng.next_u32() % 32) as f32) * 0.25;
                                } else {
                                    *slot = rng.next_f32_range(0.0, 12.0);
                                }
                            } else {
                                // Sparse + clustered ties near threshold.
                                let r = rng.next_u32();
                                *slot = if r % 10 == 0 {
                                    4.0 + ((r >> 8) % 8) as f32 * 0.5
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                }
                (pos_host, sc)
            };

        let sel_cases: [(&str, usize, usize, bool, usize, &str); 6] = [
            ("chunk+merge_180k", T_DECODE, PAGES_180K, false, 0, "rand+ties"),
            ("chunk+merge_180k", T_DECODE, PAGES_180K, false, 1, "sparse+ties"),
            ("chunk+merge_640k", T_DECODE, PAGES_640K, false, 0, "rand+ties"),
            ("chunk+merge_640k", T_DECODE, PAGES_640K, false, 2, "all_equal_tie"),
            ("wide_samp_180k", T_WIDE, PAGES_180K, true, 0, "rand+ties"),
            ("wide_samp_180k", T_WIDE, PAGES_180K, true, 2, "all_equal_tie"),
        ];

        for &(label, t, n_pages, is_wide, dist_mode, dist_name) in &sel_cases {
            let (pos_host, scores_host) =
                build_scores_with_ties(t, n_pages, dist_mode, 0x19A5_0000 + dist_mode as u64);
            let n_chunks = (n_pages as u32).div_ceil(8192).max(8);

            let mut a_w84 = KernelArgs::new();
            a_w84
                .push(p_scores_a)
                .push(p_pos)
                .push(p_sel_a)
                .push(p_nsel_a)
                .push(n_pages as u32);

            let mut a_chunk = KernelArgs::new();
            a_chunk
                .push(p_scores_a)
                .push(n_pages as u32)
                .push(p_pos)
                .push(t as u32)
                .push(p_chunk_ids)
                .push(p_chunk_scores)
                .push(n_chunks)
                .push(BUDGET as u32);

            let mut a_merge = KernelArgs::new();
            a_merge
                .push(p_chunk_ids)
                .push(p_chunk_scores)
                .push(p_pos)
                .push(p_sel_b)
                .push(p_nsel_b)
                .push(n_chunks)
                .push(BUDGET as u32);

            let mut a_wide = KernelArgs::new();
            a_wide
                .push(p_scores_a)
                .push(p_pos)
                .push(p_sel_b)
                .push(p_nsel_b)
                .push(n_pages as u32);

            let g_t = [t as u32, 1, 1];
            let g_chunk = [n_chunks, t as u32, 1];

            let launch_w92 = |a_ch: &mut KernelArgs, a_mg: &mut KernelArgs, a_wd: &mut KernelArgs| {
                if is_wide {
                    launch_kernel(f_sel_wide, g_t, blk_1024, 0, stream.handle(), a_wd)
                } else {
                    launch_kernel(f_sel_chunk, g_chunk, blk_1024, 0, stream.handle(), a_ch)?;
                    launch_kernel(f_sel_merge, g_t, blk_256, 0, stream.handle(), a_mg)
                }
            };

            if let Err(e) = htod_slice(rt, stream, p_scores_a, &scores_host)
                .and_then(|_| htod_slice(rt, stream, p_pos, &pos_host))
                .and_then(|_| htod_slice(rt, stream, p_sel_a, &sentinel_sel[..t * BUDGET]))
                .and_then(|_| htod_slice(rt, stream, p_sel_b, &sentinel_sel[..t * BUDGET]))
                .and_then(|_| htod_slice(rt, stream, p_nsel_a, &sentinel_nsel[..t]))
                .and_then(|_| htod_slice(rt, stream, p_nsel_b, &sentinel_nsel[..t]))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_sel_w84, g_t, blk_1024, 0, stream.handle(), &mut a_w84))
                .and_then(|_| launch_w92(&mut a_chunk, &mut a_merge, &mut a_wide))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19A {label} {dist_name} launch: {e}"));
                return;
            }

            let sel_a = match dtoh_vec::<i32>(rt, stream, p_sel_a, t * BUDGET) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh sel_a: {e}"));
                    return;
                }
            };
            let sel_b = match dtoh_vec::<i32>(rt, stream, p_sel_b, t * BUDGET) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh sel_b: {e}"));
                    return;
                }
            };
            let nsel_a = match dtoh_vec::<u32>(rt, stream, p_nsel_a, t) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh nsel_a: {e}"));
                    return;
                }
            };
            let nsel_b = match dtoh_vec::<u32>(rt, stream, p_nsel_b, t) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19A {label} dtoh nsel_b: {e}"));
                    return;
                }
            };

            let nsel_diffs = nsel_a.iter().zip(nsel_b.iter()).filter(|(a, b)| a != b).count();
            let mut sel_diffs = 0usize;
            for tok in 0..t {
                let n = nsel_a[tok].min(nsel_b[tok]).min(BUDGET as u32) as usize;
                let ra = &sel_a[tok * BUDGET..(tok + 1) * BUDGET];
                let rb = &sel_b[tok * BUDGET..(tok + 1) * BUDGET];
                for i in 0..n {
                    if ra[i] != rb[i] {
                        sel_diffs += 1;
                    }
                }
            }

            let reps = if is_wide { 15usize } else { 30usize };
            let mut tb = [0.0f64; ROUNDS];
            let mut tw = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (rb, rw) = if r % 2 == 0 {
                    let a = time_kernel_us(stream, f_sel_w84, g_t, blk_1024, &mut a_w84, 4, reps);
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_w92(&mut a_chunk, &mut a_merge, &mut a_wide)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        launch_w92(&mut a_chunk, &mut a_merge, &mut a_wide)
                    });
                    let a = time_kernel_us(stream, f_sel_w84, g_t, blk_1024, &mut a_w84, 4, reps);
                    (a, b)
                };
                match (rb, rw) {
                    (Ok(a), Ok(b)) => {
                        tb[r] = a;
                        tw[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19A {label} {dist_name} timing: {e}"));
                        return;
                    }
                }
            }
            let base_us = median_f64(&mut tb);
            let w92_us = median_f64(&mut tw);
            let sp = base_us / w92_us;
            println!(
                "  {:>16} | {:>4} | {:>7} | {:<14} | {:>9.2} | {:>9.2} | {:>6.2}x | {sel_diffs} / {nsel_diffs}",
                label, t, n_pages, dist_name, base_us, w92_us, sp
            );
            tally.check(
                &format!(
                    "19A {label} T={t} {dist_name}: sel_diffs={sel_diffs}, nsel_diffs={nsel_diffs}, {sp:.2}x"
                ),
                sel_diffs == 0 && nsel_diffs == 0,
            );
        }
    }

    // ---- 19B: Union-Tiled Sparse QSA Prefill (G=16, GQA=8 int8) Parity & Speedup ----
    if suite_filter_allows(suite_filter, &["19", "19b"]) {
        println!(
            "\n--- 19B: Union-Tiled Sparse QSA Prefill (ferrite_w92_usel_build_g16 + attn_usel_gqa8_i8 + fallback_pair_i8 vs w81_attn_qsa_pair_i8, T=2048, 50K ctx) ---"
        );
        let f_pair81 = match kernels.kernel("ferrite_w81_attn_qsa_pair_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_attn_qsa_pair_i8: {e}"));
                return;
            }
        };
        let f_usel_build = match kernels.kernel("ferrite_w92_usel_build_g16") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_usel_build_g16: {e}"));
                return;
            }
        };
        let f_usel_attn = match kernels.kernel("ferrite_w92_attn_usel_gqa8_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_attn_usel_gqa8_i8: {e}"));
                return;
            }
        };
        let f_usel_fb = match kernels.kernel("ferrite_w92_attn_usel_fallback_pair_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_attn_usel_fallback_pair_i8: {e}"));
                return;
            }
        };

        const N_TOTAL_PAGES: usize = 12_500;
        const N_SEL: usize = 512;
        const N_Q_HEADS: usize = 16;
        const N_KV_HEADS: usize = 2;
        const PAGE_SLOTS: usize = 4;
        const HEAD_DIM: usize = 256;
        const QG_WIDTH: usize = 512;
        const T_PREFILL: usize = 2048;
        const G_USEL: usize = 16;
        const UPITCH: usize = 8224;
        const N_TILES: usize = T_PREFILL / G_USEL;
        const USEL_LIM: i32 = 3072;
        const FORCED_FB_TILE: usize = 3;
        const ATTN_SCALE: f32 = 0.0625;

        let kv_bytes = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS * HEAD_DIM;
        let kv_sc_el = N_TOTAL_PAGES * N_KV_HEADS * PAGE_SLOTS;
        let q_el = T_PREFILL * N_Q_HEADS * HEAD_DIM;
        let qg_el = T_PREFILL * N_Q_HEADS * QG_WIDTH;
        let sel_el = T_PREFILL * N_SEL;
        let oi8_el = T_PREFILL * N_Q_HEADS * HEAD_DIM;
        let osc_el = T_PREFILL * N_Q_HEADS * 2;
        let utab_el = N_TILES * UPITCH;

        let cap = align_up(
            2 * kv_bytes
                + 2 * kv_sc_el * 4
                + q_el * 2
                + qg_el * 2
                + sel_el * 4
                + T_PREFILL * 4 * 3 // num_sel, pos, prow
                + utab_el * 4 // utab
                + utab_el * 2 // usig
                + N_TILES * 4 * 2 // ucnt, fb
                + 2 * oi8_el
                + 2 * osc_el * 4
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 19B VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_q = arena.take(q_el * 2);
        let p_qg = arena.take(qg_el * 2);
        let p_k_pages = arena.take(kv_bytes);
        let p_k_scales = arena.take(kv_sc_el * 4);
        let p_v_pages = arena.take(kv_bytes);
        let p_v_scales = arena.take(kv_sc_el * 4);
        let p_sel_pages = arena.take(sel_el * 4);
        let p_num_sel = arena.take(T_PREFILL * 4);
        let p_pos = arena.take(T_PREFILL * 4);
        let p_prow = arena.take(T_PREFILL * 4);
        let p_utab = arena.take(utab_el * 4);
        let p_usig = arena.take(utab_el * 2);
        let p_ucnt = arena.take(N_TILES * 4);
        let p_fb = arena.take(N_TILES * 4);
        let p_oi8_81 = arena.take(oi8_el);
        let p_osc_81 = arena.take(osc_el * 4);
        let p_oi8_92 = arena.take(oi8_el);
        let p_osc_92 = arena.take(osc_el * 4);

        let q_host = synth_bf16(q_el, 0x19B1, 0.75);
        let qg_host = synth_bf16(qg_el, 0x19B2, 1.0);
        let k_pages_host = synth_i8_sym(kv_bytes, 0x19B3);
        let v_pages_host = synth_i8_sym(kv_bytes, 0x19B4);
        let k_scales_host = synth_f32(kv_sc_el, 0x19B5, 0.005, 0.02);
        let v_scales_host = synth_f32(kv_sc_el, 0x19B6, 0.005, 0.02);

        // Realistic correlated selected_pages: ~80% adjacent-token overlap across G=16 tiles,
        // plus 1 forced fallback tile (g = FORCED_FB_TILE) with low overlap so total > USEL_LIM triggers fb=1.
        let mut positions_host = Vec::with_capacity(T_PREFILL);
        let num_sel_host = vec![N_SEL as u32; T_PREFILL];
        let mut sel_pages_host = vec![0i32; sel_el];
        let mut rng = Rng::new(0x19B7);
        let mut seen_tag = vec![0u32; N_TOTAL_PAGES];
        for tok in 0..T_PREFILL {
            let pos_q = ((N_TOTAL_PAGES - 1) * PAGE_SLOTS - T_PREFILL + tok) as u32;
            positions_host.push(pos_q);
            let boundary_page = (pos_q / PAGE_SLOTS as u32) as usize;
            let tag = (tok + 1) as u32;
            let tile_idx = tok / G_USEL;
            let is_tile_start = (tok % G_USEL) == 0;
            let inherit_cnt = if is_tile_start || tok == 0 {
                0usize
            } else if tile_idx == FORCED_FB_TILE {
                128usize // ~25% overlap -> ~384 new/tok -> >5000 unique > USEL_LIM=3072 -> fb=1
            } else {
                410usize // ~80% overlap -> ~102 new/tok -> ~2040 unique <= USEL_LIM -> fb=0
            };

            let mut row_tmp = [0i32; N_SEL];
            let mut filled = 0usize;
            if inherit_cnt > 0 {
                let prev = &sel_pages_host[(tok - 1) * N_SEL..tok * N_SEL];
                for &p in prev {
                    if filled == inherit_cnt {
                        break;
                    }
                    let pu = p as usize;
                    if pu < boundary_page && seen_tag[pu] != tag {
                        seen_tag[pu] = tag;
                        row_tmp[filled] = p;
                        filled += 1;
                    }
                }
            }
            while filled < N_SEL - 1 {
                let cand = (rng.next_u64() as usize) % boundary_page;
                if seen_tag[cand] != tag {
                    seen_tag[cand] = tag;
                    row_tmp[filled] = cand as i32;
                    filled += 1;
                }
            }
            row_tmp[N_SEL - 1] = boundary_page as i32;
            row_tmp.sort_unstable();
            sel_pages_host[tok * N_SEL..(tok + 1) * N_SEL].copy_from_slice(&row_tmp);
        }

        if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
            .and_then(|_| htod_slice(rt, stream, p_qg, &qg_host))
            .and_then(|_| htod_slice(rt, stream, p_k_pages, &k_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_k_scales, &k_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_v_pages, &v_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_v_scales, &v_scales_host))
            .and_then(|_| htod_slice(rt, stream, p_sel_pages, &sel_pages_host))
            .and_then(|_| htod_slice(rt, stream, p_num_sel, &num_sel_host))
            .and_then(|_| htod_slice(rt, stream, p_pos, &positions_host))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 19B upload: {e}"));
            return;
        }

        let g_pair = [N_KV_HEADS as u32, (T_PREFILL as u32).div_ceil(2), 1];
        let g_usel_b = [N_TILES as u32, 1, 1];
        let g_usel_a = [N_KV_HEADS as u32, N_TILES as u32, 1];

        let mut a81 = KernelArgs::new();
        a81.push(p_q)
            .push(p_qg)
            .push(p_k_pages)
            .push(p_k_scales)
            .push(p_v_pages)
            .push(p_v_scales)
            .push(p_sel_pages)
            .push(p_num_sel)
            .push(p_pos)
            .push(p_oi8_81)
            .push(p_osc_81)
            .push(ATTN_SCALE)
            .push(T_PREFILL as u32);

        let mut a_ub = KernelArgs::new();
        a_ub.push(p_sel_pages)
            .push(p_num_sel)
            .push(p_pos)
            .push(p_utab)
            .push(p_usig)
            .push(p_ucnt)
            .push(p_fb)
            .push(p_prow)
            .push(T_PREFILL as u32)
            .push(UPITCH as u32)
            .push(USEL_LIM);

        let mut a_ua = KernelArgs::new();
        a_ua.push(p_q)
            .push(p_qg)
            .push(p_k_pages)
            .push(p_k_scales)
            .push(p_v_pages)
            .push(p_v_scales)
            .push(p_utab)
            .push(p_usig)
            .push(p_ucnt)
            .push(p_fb)
            .push(p_prow)
            .push(p_oi8_92)
            .push(p_osc_92)
            .push(ATTN_SCALE)
            .push(T_PREFILL as u32)
            .push(UPITCH as u32);

        let mut a_ufb = KernelArgs::new();
        a_ufb
            .push(p_q)
            .push(p_qg)
            .push(p_k_pages)
            .push(p_k_scales)
            .push(p_v_pages)
            .push(p_v_scales)
            .push(p_sel_pages)
            .push(p_num_sel)
            .push(p_pos)
            .push(p_fb)
            .push(p_oi8_92)
            .push(p_osc_92)
            .push(ATTN_SCALE)
            .push(T_PREFILL as u32);

        let run_usel_pipe = |ab: &mut KernelArgs, aa: &mut KernelArgs, afb: &mut KernelArgs| {
            launch_kernel(f_usel_build, g_usel_b, blk_256, 0, stream.handle(), ab)?;
            launch_kernel(f_usel_attn, g_usel_a, blk_256, 0, stream.handle(), aa)?;
            launch_kernel(f_usel_fb, g_pair, blk_32, 0, stream.handle(), afb)
        };

        if let Err(e) = launch_kernel(f_pair81, g_pair, blk_32, 0, stream.handle(), &mut a81)
            .and_then(|_| run_usel_pipe(&mut a_ub, &mut a_ua, &mut a_ufb))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("19B launch: {e}"));
            return;
        }

        let fb_host = match dtoh_vec::<i32>(rt, stream, p_fb, N_TILES) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19B dtoh fb: {e}"));
                return;
            }
        };
        let oi8_a = match dtoh_vec::<i8>(rt, stream, p_oi8_81, oi8_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19B dtoh oi8_81: {e}"));
                return;
            }
        };
        let oi8_b = match dtoh_vec::<i8>(rt, stream, p_oi8_92, oi8_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19B dtoh oi8_92: {e}"));
                return;
            }
        };
        let osc_a = match dtoh_vec::<f32>(rt, stream, p_osc_81, osc_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19B dtoh osc_81: {e}"));
                return;
            }
        };
        let osc_b = match dtoh_vec::<f32>(rt, stream, p_osc_92, osc_el) {
            Ok(v) => v,
            Err(e) => {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19B dtoh osc_92: {e}"));
                return;
            }
        };

        let fb_count = fb_host.iter().filter(|&&x| x != 0).count();
        let fb_triggered = fb_host[FORCED_FB_TILE] != 0 && fb_host[0] == 0;
        let i8_bytes = diff_bytes_i8(&oi8_a, &oi8_b);
        let mut max_i8_diff = 0i32;
        for (&a, &b) in oi8_a.iter().zip(oi8_b.iter()) {
            max_i8_diff = max_i8_diff.max((a as i32 - b as i32).abs());
        }
        let mut nf = 0usize;
        let mut max_sc_rel = 0.0f32;
        for (&sa, &sb) in osc_a.iter().zip(osc_b.iter()) {
            if !sa.is_finite() || !sb.is_finite() {
                nf += 1;
            } else {
                max_sc_rel = max_sc_rel.max((sa - sb).abs() / sa.abs().max(1e-12));
            }
        }

        let reps = 10usize;
        let mut t81 = [0.0f64; ROUNDS];
        let mut t92 = [0.0f64; ROUNDS];
        for r in 0..ROUNDS {
            let (ra, rb) = if r % 2 == 0 {
                let a = time_kernel_us(stream, f_pair81, g_pair, blk_32, &mut a81, 3, reps);
                let b = time_closure_us(stream, 3, reps, || {
                    run_usel_pipe(&mut a_ub, &mut a_ua, &mut a_ufb)
                });
                (a, b)
            } else {
                let b = time_closure_us(stream, 3, reps, || {
                    run_usel_pipe(&mut a_ub, &mut a_ua, &mut a_ufb)
                });
                let a = time_kernel_us(stream, f_pair81, g_pair, blk_32, &mut a81, 3, reps);
                (a, b)
            };
            match (ra, rb) {
                (Ok(a), Ok(b)) => {
                    t81[r] = a;
                    t92[r] = b;
                }
                (Err(e), _) | (_, Err(e)) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19B timing: {e}"));
                    return;
                }
            }
        }
        let us81 = median_f64(&mut t81);
        let us92 = median_f64(&mut t92);
        let ms81_x10 = us81 * 10.0 / 1000.0;
        let ms92_x10 = us92 * 10.0 / 1000.0;
        let sp = us81 / us92;
        println!(
            "  T={T_PREFILL} | w81_pair={us81:.1} us ({ms81_x10:.2} ms x10L) | w92_usel={us92:.1} us ({ms92_x10:.2} ms x10L) | speedup={sp:.2}x | fb={fb_count}/{N_TILES} | i8_diff={max_i8_diff} ({i8_bytes}B) | sc_rel={max_sc_rel:.2e}"
        );
        tally.check(
            &format!(
                "19B usel_prefill T={T_PREFILL}: fb={fb_count}/{N_TILES} (forced_ok={fb_triggered}), i8_diff={max_i8_diff}, sc_rel={max_sc_rel:.2e}, nf={nf}, {ms81_x10:.2}->{ms92_x10:.2} ms ({sp:.2}x)"
            ),
            fb_triggered && nf == 0 && max_i8_diff <= 1 && max_sc_rel < 1e-2,
        );
    }

    // ---- 19C: MoE ferrite_w92_pk_moe_u4_lowt & ferrite_w92_moe_dotrun_{gate_up,down} Parity & Speedup ----
    if suite_filter_allows(suite_filter, &["19", "19c"]) {
        println!(
            "\n--- 19C: MoE ferrite_w92_pk_moe_u4_lowt & ferrite_w92_moe_dotrun_{{gate_up,down}} Parity & Speedup (T=4, 8; m_cnt=1..4) ---"
        );
        let f_b16 = match kernels.kernel("ferrite_w81_moe_build_groups_m16_fast") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w81_moe_build_groups_m16_fast: {e}"));
                return;
            }
        };
        let f_gu_w65 = match kernels.kernel("ferrite_w65_moe_dotrun_gate_up") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w65_moe_dotrun_gate_up: {e}"));
                return;
            }
        };
        let f_dn_w65 = match kernels.kernel("ferrite_w65_moe_dotrun_down") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w65_moe_dotrun_down: {e}"));
                return;
            }
        };
        let f_fwq = match kernels.kernel("ferrite_moe_mid_fwht128_quant_i8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_moe_mid_fwht128_quant_i8: {e}"));
                return;
            }
        };
        let f_gu_w92 = match kernels.kernel("ferrite_w92_moe_dotrun_gate_up") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_moe_dotrun_gate_up: {e}"));
                return;
            }
        };
        let f_dn_w92 = match kernels.kernel("ferrite_w92_moe_dotrun_down") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_moe_dotrun_down: {e}"));
                return;
            }
        };
        let f_pk_t8 = match kernels.kernel("ferrite_pk_moe_u4_t8") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_pk_moe_u4_t8: {e}"));
                return;
            }
        };
        let f_pk_lowt = match kernels.kernel("ferrite_w92_pk_moe_u4_lowt") {
            Ok(f) => f,
            Err(e) => {
                tally.fail(&format!("load ferrite_w92_pk_moe_u4_lowt: {e}"));
                return;
            }
        };

        const K_DIM: usize = 2048;
        const INTER_DIM: usize = 512;
        const HIDDEN_DIM: usize = 2048;
        const GU_ROWS: usize = 2 * INTER_DIM;
        const TOP_K: usize = 8;
        const N_EXPERTS: usize = 256;
        const T_MAX: usize = 8;
        const MAX_SLOTS: usize = T_MAX * TOP_K;

        const GU_CODE_BYTES: usize = GU_ROWS * (K_DIM / 2);
        const GU_SCALE_BYTES: usize = GU_ROWS * 4;
        const GU_EXP_STRIDE: usize = GU_CODE_BYTES + GU_SCALE_BYTES;

        const DN_CODE_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 2);
        const DN_SCALE_BYTES: usize = HIDDEN_DIM * 4;
        const DN_EXP_STRIDE: usize = DN_CODE_BYTES + DN_SCALE_BYTES;

        let gu_blob_bytes = N_EXPERTS * GU_EXP_STRIDE;
        let dn_blob_bytes = N_EXPERTS * DN_EXP_STRIDE;
        let max_g_cap = exact_moe_max_groups_m16(T_MAX as u32) as usize;
        let pk_barrier_words = 1 + max_g_cap + (HIDDEN_DIM / 128);

        let cap = align_up(
            T_MAX * K_DIM // x_i8
                + T_MAX * (K_DIM / 128) * 4 // x_scales
                + gu_blob_bytes
                + dn_blob_bytes
                + MAX_SLOTS * 4 * 2 // router_ids, router_weights
                + max_g_cap * (4 + 4 + 16 * 4 * 3) // grp arrays
                + 2 * MAX_SLOTS * INTER_DIM * 4 // mid_f32 a, b
                + MAX_SLOTS * INTER_DIM // mid_i8
                + MAX_SLOTS * (INTER_DIM / 128) * 4 // mid_scales
                + 4 * MAX_SLOTS * HIDDEN_DIM * 4 // out_slot_f32 (w65, w92, pk_t8, pk_lowt)
                + 2 * T_MAX * HIDDEN_DIM * 4 // out_combined_f32 (pk_t8, pk_lowt)
                + pk_barrier_words * 4
                + 65_536,
            4096,
        );
        let mut buf = match VramBuffer::alloc(rt, cap) {
            Ok(b) => b,
            Err(e) => {
                tally.fail(&format!("Suite 19C VramBuffer::alloc: {e}"));
                return;
            }
        };
        let mut arena = BumpArena::new(&buf);
        let p_x = arena.take(T_MAX * K_DIM);
        let p_xs = arena.take(T_MAX * (K_DIM / 128) * 4);
        let p_gu_blob = arena.take(gu_blob_bytes);
        let p_gu_codes = p_gu_blob;
        let p_gu_scales = p_gu_blob + GU_CODE_BYTES as u64;
        let p_dn_blob = arena.take(dn_blob_bytes);
        let p_dn_codes = p_dn_blob;
        let p_dn_scales = p_dn_blob + DN_CODE_BYTES as u64;
        let p_rids = arena.take(MAX_SLOTS * 4);
        let p_rw = arena.take(MAX_SLOTS * 4);
        let p_gexp = arena.take(max_g_cap * 4);
        let p_gcnt = arena.take(max_g_cap * 4);
        let p_gtok = arena.take(max_g_cap * 16 * 4);
        let p_gout = arena.take(max_g_cap * 16 * 4);
        let p_gw = arena.take(max_g_cap * 16 * 4);
        let p_mid_f32_a = arena.take(MAX_SLOTS * INTER_DIM * 4);
        let p_mid_f32_b = arena.take(MAX_SLOTS * INTER_DIM * 4);
        let p_mid_i8 = arena.take(MAX_SLOTS * INTER_DIM);
        let p_mid_sc = arena.take(MAX_SLOTS * (INTER_DIM / 128) * 4);
        let p_slot_w65 = arena.take(MAX_SLOTS * HIDDEN_DIM * 4);
        let p_slot_w92 = arena.take(MAX_SLOTS * HIDDEN_DIM * 4);
        let p_slot_pkt8 = arena.take(MAX_SLOTS * HIDDEN_DIM * 4);
        let p_slot_pk92 = arena.take(MAX_SLOTS * HIDDEN_DIM * 4);
        let p_comb_pkt8 = arena.take(T_MAX * HIDDEN_DIM * 4);
        let p_comb_pk92 = arena.take(T_MAX * HIDDEN_DIM * 4);
        let p_pk_bar = arena.take(pk_barrier_words * 4);

        let x_host = synth_i8_sym(T_MAX * K_DIM, 0x19C1);
        let xs_host = synth_f32(T_MAX * (K_DIM / 128), 0x19C2, 0.004, 0.012);
        let fill_trellis_blob =
            |blob_bytes: usize, code_bytes: usize, n_rows: usize, exp_stride: usize, seed: u64| {
                let mut blob = vec![0u8; blob_bytes];
                let mut rng = Rng::new(seed);
                for e in 0..N_EXPERTS {
                    let exp_slice = &mut blob[e * exp_stride..(e + 1) * exp_stride];
                    let (code_slice, scale_bytes) = exp_slice.split_at_mut(code_bytes);
                    let mut i = 0usize;
                    while i + 8 <= code_slice.len() {
                        code_slice[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                        i += 8;
                    }
                    for r in 0..n_rows {
                        let sc = rng.next_f32_range(2.0e-3, 5.0e-3);
                        scale_bytes[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                    }
                }
                blob
            };
        let gu_blob_host =
            fill_trellis_blob(gu_blob_bytes, GU_CODE_BYTES, GU_ROWS, GU_EXP_STRIDE, 0x19C3);
        let dn_blob_host =
            fill_trellis_blob(dn_blob_bytes, DN_CODE_BYTES, HIDDEN_DIM, DN_EXP_STRIDE, 0x19C4);
        let zeros_bar = vec![0u32; pk_barrier_words];

        if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
            .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
            .and_then(|_| htod_slice(rt, stream, p_gu_blob, &gu_blob_host))
            .and_then(|_| htod_slice(rt, stream, p_dn_blob, &dn_blob_host))
            .and_then(|_| htod_slice(rt, stream, p_pk_bar, &zeros_bar))
            .and_then(|_| stream.synchronize())
        {
            buf.mark_faulted();
            stream.mark_faulted();
            tally.fail(&format!("Suite 19C upload: {e}"));
            return;
        }

        println!(
            "  {:>4} | {:>16} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>28}",
            "T", "path", "base(us)", "w92(us)", "base x40", "w92 x40", "speedup", "parity"
        );

        for &t in &[4usize, 8usize] {
            let n_slots = t * TOP_K;
            let max_g = exact_moe_max_groups_m16(t as u32) as usize;
            let mut rids = vec![0i32; n_slots];
            let mut rw = vec![0.0f32; n_slots];
            let mut rng = Rng::new(0x19C8_0000 + t as u64);
            for tok in 0..t {
                // Guarantee m_cnt=3 (expert 7 on tok 0..3) and m_cnt=4 (expert 13 on tok 0..4),
                // plus m_cnt=2 and m_cnt=1 groups without duplicate experts in a token.
                let mut used = [false; N_EXPERTS];
                rids[tok * TOP_K + 0] = if tok < 3 { 7 } else { 19 + tok as i32 };
                rids[tok * TOP_K + 1] = if tok < 4 { 13 } else { 31 + tok as i32 };
                rids[tok * TOP_K + 2] = if tok < 2 { 23 } else { 47 + tok as i32 };
                used[rids[tok * TOP_K + 0] as usize] = true;
                used[rids[tok * TOP_K + 1] as usize] = true;
                used[rids[tok * TOP_K + 2] as usize] = true;
                for k in 3..TOP_K {
                    let mut cand = (60 + tok * 8 + k) % N_EXPERTS;
                    while used[cand] {
                        cand = (cand + 1) % N_EXPERTS;
                    }
                    used[cand] = true;
                    rids[tok * TOP_K + k] = cand as i32;
                }
                let mut sum_w = 0.0f32;
                for k in 0..TOP_K {
                    let w = rng.next_f32_range(0.05, 0.25);
                    rw[tok * TOP_K + k] = w;
                    sum_w += w;
                }
                for k in 0..TOP_K {
                    rw[tok * TOP_K + k] /= sum_w;
                }
            }

            let mut a_b16 = KernelArgs::new();
            a_b16
                .push(p_rids)
                .push(p_rw)
                .push(p_gexp)
                .push(p_gcnt)
                .push(p_gtok)
                .push(p_gout)
                .push(p_gw)
                .push(t as u32)
                .push(max_g as u32);

            let make_gu = |p_out: u64| {
                let mut a = KernelArgs::new();
                a.push(p_x)
                    .push(p_xs)
                    .push(p_gu_codes)
                    .push(p_gu_scales)
                    .push(0u64)
                    .push(p_gexp)
                    .push(p_gcnt)
                    .push(p_gtok)
                    .push(p_gout)
                    .push(p_out)
                    .push(K_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(GU_EXP_STRIDE as u64);
                a
            };
            let make_dn = |p_out: u64| {
                let mut a = KernelArgs::new();
                a.push(p_mid_i8)
                    .push(p_mid_sc)
                    .push(p_dn_codes)
                    .push(p_dn_scales)
                    .push(0u64)
                    .push(p_gexp)
                    .push(p_gcnt)
                    .push(p_gout)
                    .push(p_gtok)
                    .push(p_gw)
                    .push(p_out)
                    .push(HIDDEN_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(DN_EXP_STRIDE as u64);
                a
            };
            let make_pk = |p_mid: u64, p_slot: u64, p_comb: u64| {
                let mut a = KernelArgs::new();
                a.push(p_x)
                    .push(p_xs)
                    .push(p_gu_codes)
                    .push(p_gu_scales)
                    .push(p_dn_codes)
                    .push(p_dn_scales)
                    .push(p_gexp)
                    .push(p_gcnt)
                    .push(p_gtok)
                    .push(p_gout)
                    .push(p_gw)
                    .push(p_mid)
                    .push(p_slot)
                    .push(p_comb)
                    .push(p_pk_bar)
                    .push(K_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(HIDDEN_DIM as u32)
                    .push(GU_EXP_STRIDE as u64)
                    .push(DN_EXP_STRIDE as u64)
                    .push(t as u32)
                    .push(TOP_K as u32)
                    .push(max_g as u32);
                a
            };

            let mut a_gu65 = make_gu(p_mid_f32_a);
            let mut a_gu92 = make_gu(p_mid_f32_b);
            let mut a_fwq = KernelArgs::new();
            a_fwq
                .push(p_mid_f32_a)
                .push(p_mid_i8)
                .push(p_mid_sc)
                .push(INTER_DIM as u32);
            let mut a_dn65 = make_dn(p_slot_w65);
            let mut a_dn92 = make_dn(p_slot_w92);
            let mut a_pkt8 = make_pk(p_mid_f32_b, p_slot_pkt8, p_comb_pkt8);
            let mut a_pk92 = make_pk(p_mid_f32_b, p_slot_pk92, p_comb_pk92);

            let g_gu = [(INTER_DIM / 32) as u32, max_g as u32, 1];
            let g_fwq = [n_slots as u32, 1, 1];
            let g_dn = [(HIDDEN_DIM / 64) as u32, max_g as u32, 1];
            let g_pk = [56u32, 1, 1];

            if let Err(e) = htod_slice(rt, stream, p_rids, &rids)
                .and_then(|_| htod_slice(rt, stream, p_rw, &rw))
                .and_then(|_| stream.synchronize())
                .and_then(|_| launch_kernel(f_b16, [1, 1, 1], blk_256, 0, stream.handle(), &mut a_b16))
                .and_then(|_| launch_kernel(f_gu_w65, g_gu, blk_128, 0, stream.handle(), &mut a_gu65))
                .and_then(|_| launch_kernel(f_fwq, g_fwq, blk_128, 0, stream.handle(), &mut a_fwq))
                .and_then(|_| launch_kernel(f_dn_w65, g_dn, blk_128, 0, stream.handle(), &mut a_dn65))
                .and_then(|_| launch_kernel(f_gu_w92, g_gu, blk_128, 0, stream.handle(), &mut a_gu92))
                .and_then(|_| launch_kernel(f_dn_w92, g_dn, blk_128, 0, stream.handle(), &mut a_dn92))
                .and_then(|_| launch_kernel(f_pk_t8, g_pk, blk_256, 0, stream.handle(), &mut a_pkt8))
                .and_then(|_| launch_kernel(f_pk_lowt, g_pk, blk_128, 0, stream.handle(), &mut a_pk92))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19C T={t} launch: {e}"));
                return;
            }

            let gcnt_host = match dtoh_vec::<u32>(rt, stream, p_gcnt, max_g) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh gcnt: {e}"));
                    return;
                }
            };
            let has_m3 = gcnt_host.iter().any(|&c| c == 3);
            let has_m4 = gcnt_host.iter().any(|&c| c == 4);

            let gu_a = match dtoh_vec::<f32>(rt, stream, p_mid_f32_a, n_slots * INTER_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh gu_a: {e}"));
                    return;
                }
            };
            let gu_b = match dtoh_vec::<f32>(rt, stream, p_mid_f32_b, n_slots * INTER_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh gu_b: {e}"));
                    return;
                }
            };
            let dn_w65 = match dtoh_vec::<f32>(rt, stream, p_slot_w65, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh dn_w65: {e}"));
                    return;
                }
            };
            let dn_w92 = match dtoh_vec::<f32>(rt, stream, p_slot_w92, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh dn_w92: {e}"));
                    return;
                }
            };
            let slot_pkt8 = match dtoh_vec::<f32>(rt, stream, p_slot_pkt8, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh slot_pkt8: {e}"));
                    return;
                }
            };
            let slot_pk92 = match dtoh_vec::<f32>(rt, stream, p_slot_pk92, n_slots * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh slot_pk92: {e}"));
                    return;
                }
            };
            let comb_pkt8 = match dtoh_vec::<f32>(rt, stream, p_comb_pkt8, t * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh comb_pkt8: {e}"));
                    return;
                }
            };
            let comb_pk92 = match dtoh_vec::<f32>(rt, stream, p_comb_pk92, t * HIDDEN_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19C T={t} dtoh comb_pk92: {e}"));
                    return;
                }
            };

            let fp32_diff = |a: &[f32], b: &[f32]| -> (f32, f32, usize) {
                let mut mabs = 0.0f32;
                let mut mref = 0.0f32;
                let mut nf = 0usize;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    if !x.is_finite() || !y.is_finite() {
                        nf += 1;
                    } else {
                        mabs = mabs.max((x - y).abs());
                        mref = mref.max(x.abs());
                    }
                }
                (mabs, mabs / mref.max(1e-12), nf)
            };

            let (gu_abs, gu_rel, gu_nf) = fp32_diff(&gu_a, &gu_b);
            let (dn_abs, dn_rel, dn_nf) = fp32_diff(&dn_w65, &dn_w92);
            let (pk_slot_abs, pk_slot_rel, pk_slot_nf) = fp32_diff(&dn_w65, &slot_pk92);
            let (pk_t8_abs, pk_t8_rel, pk_t8_nf) = fp32_diff(&slot_pkt8, &slot_pk92);
            let (comb_abs, comb_rel, comb_nf) = fp32_diff(&comb_pkt8, &comb_pk92);

            let reps = 25usize;
            let mut t_gu65 = [0.0f64; ROUNDS];
            let mut t_gu92 = [0.0f64; ROUNDS];
            let mut t_dn65 = [0.0f64; ROUNDS];
            let mut t_dn92 = [0.0f64; ROUNDS];
            let mut t_chain65 = [0.0f64; ROUNDS];
            let mut t_pkt8 = [0.0f64; ROUNDS];
            let mut t_pk92 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let r1 = time_kernel_us(stream, f_gu_w65, g_gu, blk_128, &mut a_gu65, 4, reps);
                let r2 = time_kernel_us(stream, f_gu_w92, g_gu, blk_128, &mut a_gu92, 4, reps);
                let r3 = time_kernel_us(stream, f_dn_w65, g_dn, blk_128, &mut a_dn65, 4, reps);
                let r4 = time_kernel_us(stream, f_dn_w92, g_dn, blk_128, &mut a_dn92, 4, reps);
                let r5 = time_closure_us(stream, 4, reps, || {
                    launch_kernel(f_gu_w65, g_gu, blk_128, 0, stream.handle(), &mut a_gu65)?;
                    launch_kernel(f_fwq, g_fwq, blk_128, 0, stream.handle(), &mut a_fwq)?;
                    launch_kernel(f_dn_w65, g_dn, blk_128, 0, stream.handle(), &mut a_dn65)
                });
                let r6 = time_kernel_us(stream, f_pk_t8, g_pk, blk_256, &mut a_pkt8, 4, reps);
                let r7 = time_kernel_us(stream, f_pk_lowt, g_pk, blk_128, &mut a_pk92, 4, reps);
                match (r1, r2, r3, r4, r5, r6, r7) {
                    (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(g)) => {
                        t_gu65[r] = a;
                        t_gu92[r] = b;
                        t_dn65[r] = c;
                        t_dn92[r] = d;
                        t_chain65[r] = e;
                        t_pkt8[r] = f;
                        t_pk92[r] = g;
                    }
                    (Err(e), _, _, _, _, _, _)
                    | (_, Err(e), _, _, _, _, _)
                    | (_, _, Err(e), _, _, _, _)
                    | (_, _, _, Err(e), _, _, _)
                    | (_, _, _, _, Err(e), _, _)
                    | (_, _, _, _, _, Err(e), _)
                    | (_, _, _, _, _, _, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19C T={t} timing: {e}"));
                        return;
                    }
                }
            }
            let us_gu65 = median_f64(&mut t_gu65);
            let us_gu92 = median_f64(&mut t_gu92);
            let us_dn65 = median_f64(&mut t_dn65);
            let us_dn92 = median_f64(&mut t_dn92);
            let us_ch65 = median_f64(&mut t_chain65);
            let us_pkt8 = median_f64(&mut t_pkt8);
            let us_pk92 = median_f64(&mut t_pk92);

            println!(
                "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | abs={gu_abs:.2e}, rel={gu_rel:.2e}, nf={gu_nf}",
                t, "dotrun_gu", us_gu65, us_gu92, us_gu65 * 40.0, us_gu92 * 40.0, us_gu65 / us_gu92
            );
            println!(
                "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | abs={dn_abs:.2e}, rel={dn_rel:.2e}, nf={dn_nf}",
                t, "dotrun_dn", us_dn65, us_dn92, us_dn65 * 40.0, us_dn92 * 40.0, us_dn65 / us_dn92
            );
            println!(
                "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | vs w65_chain: abs={pk_slot_abs:.2e}, rel={pk_slot_rel:.2e}",
                t, "pk_lowt_vs_w65", us_ch65, us_pk92, us_ch65 * 40.0, us_pk92 * 40.0, us_ch65 / us_pk92
            );
            println!(
                "  {:>4} | {:>16} | {:>9.2} | {:>9.2} | {:>6.1} us | {:>6.1} us | {:>6.2}x | slot_abs={pk_t8_abs:.2e}, comb_abs={comb_abs:.2e}",
                t, "pk_lowt_vs_pkt8", us_pkt8, us_pk92, us_pkt8 * 40.0, us_pk92 * 40.0, us_pkt8 / us_pk92
            );

            tally.check(
                &format!(
                    "19C moe_dotrun T={t} (m3={has_m3}, m4={has_m4}): gu=({gu_abs:.2e},{gu_rel:.2e}), dn=({dn_abs:.2e},{dn_rel:.2e}), gu={:.2}x, dn={:.2}x",
                    us_gu65 / us_gu92,
                    us_dn65 / us_dn92
                ),
                has_m3
                    && has_m4
                    && gu_nf == 0
                    && dn_nf == 0
                    && gu_rel < 5e-3
                    && dn_abs < 1e-2
                    && dn_rel < 5e-3,
            );
            tally.check(
                &format!(
                    "19C pk_moe_u4_lowt T={t}: vs_w65=({pk_slot_abs:.2e},{pk_slot_rel:.2e}), vs_pkt8_slot=({pk_t8_abs:.2e},{pk_t8_rel:.2e}), comb=({comb_abs:.2e},{comb_rel:.2e}), {:.2}x vs w65, {:.2}x vs pk_t8",
                    us_ch65 / us_pk92,
                    us_pkt8 / us_pk92
                ),
                has_m3
                    && has_m4
                    && pk_slot_nf == 0
                    && pk_t8_nf == 0
                    && comb_nf == 0
                    && pk_slot_rel < 1e-2
                    && pk_t8_rel < 1e-2
                    && comb_rel < 1e-2,
            );
        }
    }

    // ---- 19D: DFlash2 write_cmax Listed Head + Zero-LDS direct_x + Circular 2048-Slot Ring ----
    if suite_filter_allows(suite_filter, &["19", "19d"]) {
        println!(
            "\n--- 19D: DFlash2 write_cmax Listed Head + Zero-LDS direct_x + Circular 2048-Slot Ring ---"
        );

        // 19D-1: ferrite_dflash_draft_head_u2_topk_r4_listed (write_cmax=1 vs 0) + ferrite_dflash_topk_merge (listed_ids=1 vs 0)
        {
            let f_head = match kernels.kernel("ferrite_dflash_draft_head_u2_topk_r4_listed") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!("load ferrite_dflash_draft_head_u2_topk_r4_listed: {e}"));
                    return;
                }
            };
            let f_merge = match kernels.kernel("ferrite_dflash_topk_merge") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!("load ferrite_dflash_topk_merge: {e}"));
                    return;
                }
            };

            const HIDDEN: usize = 2048;
            const FULL_VOCAB: usize = 32_768;
            const N_LISTED: usize = 28_096;
            const N_ROWS: usize = 7;
            const PW: usize = 16;
            const OUT_K: usize = 16;
            const MERGE_G: usize = 8;
            const N_CHUNKS: usize = N_LISTED.div_ceil(16); // 1756

            let cap = align_up(
                N_ROWS * HIDDEN * 2 // x
                    + FULL_VOCAB * (HIDDEN / 4) // codes
                    + FULL_VOCAB * (HIDDEN / 128) * 2 // scales
                    + FULL_VOCAB * (HIDDEN / 128) // zeros
                    + N_LISTED * 4 // vocab_ids
                    + 2 * (N_ROWS * N_CHUNKS * PW * 4 + N_ROWS * N_CHUNKS * 4) // part_val a, b (+ cmax)
                    + N_ROWS * N_CHUNKS * PW * 4 // part_id
                    + 2 * (N_ROWS * MERGE_G * OUT_K * 4) // stage_val, stage_id
                    + 4 * (N_ROWS * OUT_K * 4) // cand_val a,b + cand_id a,b
                    + 32_768,
                4096,
            );
            let mut buf = match VramBuffer::alloc(rt, cap) {
                Ok(b) => b,
                Err(e) => {
                    tally.fail(&format!("19D-1 VramBuffer::alloc: {e}"));
                    return;
                }
            };
            let mut arena = BumpArena::new(&buf);
            let p_x = arena.take(N_ROWS * HIDDEN * 2);
            let p_codes = arena.take(FULL_VOCAB * (HIDDEN / 4));
            let p_scales = arena.take(FULL_VOCAB * (HIDDEN / 128) * 2);
            let p_zeros = arena.take(FULL_VOCAB * (HIDDEN / 128));
            let p_vids = arena.take(N_LISTED * 4);
            let p_pv_a = arena.take(N_ROWS * N_CHUNKS * PW * 4);
            let p_pv_b = arena.take(N_ROWS * N_CHUNKS * PW * 4 + N_ROWS * N_CHUNKS * 4);
            let p_pid_a = arena.take(N_ROWS * N_CHUNKS * PW * 4);
            let p_sv = arena.take(N_ROWS * MERGE_G * OUT_K * 4);
            let p_si = arena.take(N_ROWS * MERGE_G * OUT_K * 4);
            let p_cv_a = arena.take(N_ROWS * OUT_K * 4);
            let p_cv_b = arena.take(N_ROWS * OUT_K * 4);
            let p_ci_a = arena.take(N_ROWS * OUT_K * 4);
            let p_ci_b = arena.take(N_ROWS * OUT_K * 4);

            let x_host = synth_bf16(N_ROWS * HIDDEN, 0x19D1, 0.5);
            let mut rng = Rng::new(0x19D2);
            let mut codes_host = vec![0u8; FULL_VOCAB * (HIDDEN / 4)];
            let mut i = 0usize;
            while i + 8 <= codes_host.len() {
                codes_host[i..i + 8].copy_from_slice(&rng.next_u64().to_le_bytes());
                i += 8;
            }
            let mut scales_host = vec![0u16; FULL_VOCAB * (HIDDEN / 128)];
            for s in &mut scales_host {
                let f = rng.next_f32_range(0.01, 0.05);
                *s = half_f16_bits(f);
            }
            let mut zeros_host = vec![0u8; FULL_VOCAB * (HIDDEN / 128)];
            for z in &mut zeros_host {
                *z = (rng.next_u32() & 3) as u8;
            }
            // Populate vocab_ids with valid distinct IDs + an all-(-1) chunk + partial -1 tail padding.
            let mut vids_host = vec![-1i32; N_LISTED];
            let mut pool: Vec<i32> = (0..FULL_VOCAB as i32).collect();
            rng.shuffle(&mut pool);
            let mut p_idx = 0usize;
            for idx in 0..(N_LISTED - 12) {
                if (1600..1616).contains(&idx) || (idx % 97 == 5) {
                    vids_host[idx] = -1;
                } else {
                    vids_host[idx] = pool[p_idx];
                    p_idx += 1;
                }
            }

            if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
                .and_then(|_| htod_slice(rt, stream, p_codes, &codes_host))
                .and_then(|_| htod_slice(rt, stream, p_scales, &scales_host))
                .and_then(|_| htod_slice(rt, stream, p_zeros, &zeros_host))
                .and_then(|_| htod_slice(rt, stream, p_vids, &vids_host))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19D-1 upload: {e}"));
                return;
            }

            let g_head = [N_CHUNKS as u32, 1, 1];
            let g_m1 = [N_ROWS as u32, MERGE_G as u32, 1];
            let g_m2 = [N_ROWS as u32, 1, 1];
            let span = (N_CHUNKS as u32).div_ceil(MERGE_G as u32);

            let mut a_head_0 = KernelArgs::new();
            a_head_0
                .push(p_x)
                .push(p_codes)
                .push(p_scales)
                .push(p_zeros)
                .push(p_vids)
                .push(p_pv_a)
                .push(p_pid_a)
                .push(HIDDEN as u32)
                .push(N_LISTED as u32)
                .push(N_ROWS as u32);

            let mut a_m1_0 = KernelArgs::new();
            a_m1_0
                .push(p_pv_a)
                .push(p_pid_a)
                .push(p_sv)
                .push(p_si)
                .push(N_CHUNKS as u32)
                .push(0u32)
                .push(span)
                .push(OUT_K as u32)
                .push(PW as u32);

            let mut a_m2_0 = KernelArgs::new();
            a_m2_0
                .push(p_sv)
                .push(p_si)
                .push(p_cv_a)
                .push(p_ci_a)
                .push(MERGE_G as u32)
                .push(0u32)
                .push(MERGE_G as u32)
                .push(OUT_K as u32)
                .push(OUT_K as u32);

            let mut a_head_1 = KernelArgs::new();
            a_head_1
                .push(p_x)
                .push(p_codes)
                .push(p_scales)
                .push(p_zeros)
                .push(p_vids)
                .push(p_pv_b)
                .push(p_pid_a)
                .push(HIDDEN as u32)
                .push(N_LISTED as u32)
                .push((N_ROWS as u32) | 0x8000_0000u32);

            let mut a_m1_1 = KernelArgs::new();
            a_m1_1
                .push(p_pv_b)
                .push(p_vids)
                .push(p_sv)
                .push(p_si)
                .push(N_CHUNKS as u32)
                .push(0u32)
                .push(span)
                .push(OUT_K as u32)
                .push((PW as u32) | 0x8000_0000u32 | 0x4000_0000u32);

            let mut a_m2_1 = KernelArgs::new();
            a_m2_1
                .push(p_sv)
                .push(p_si)
                .push(p_cv_b)
                .push(p_ci_b)
                .push(MERGE_G as u32)
                .push(0u32)
                .push(MERGE_G as u32)
                .push(OUT_K as u32)
                .push(OUT_K as u32);

            let run_0 = |ah: &mut KernelArgs, m1: &mut KernelArgs, m2: &mut KernelArgs| {
                launch_kernel(f_head, g_head, blk_256, 0, stream.handle(), ah)?;
                launch_kernel(f_merge, g_m1, blk_256, 0, stream.handle(), m1)?;
                launch_kernel(f_merge, g_m2, blk_256, 0, stream.handle(), m2)
            };

            if let Err(e) = run_0(&mut a_head_0, &mut a_m1_0, &mut a_m2_0)
                .and_then(|_| run_0(&mut a_head_1, &mut a_m1_1, &mut a_m2_1))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19D-1 launch: {e}"));
                return;
            }

            let ci_a = match dtoh_vec::<i32>(rt, stream, p_ci_a, N_ROWS * OUT_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-1 dtoh ci_a: {e}"));
                    return;
                }
            };
            let ci_b = match dtoh_vec::<i32>(rt, stream, p_ci_b, N_ROWS * OUT_K) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-1 dtoh ci_b: {e}"));
                    return;
                }
            };

            let id_diffs = ci_a.iter().zip(ci_b.iter()).filter(|(a, b)| a != b).count();
            let valid_ids_ok = ci_b.iter().all(|&id| id >= 0 && (id as usize) < FULL_VOCAB);

            let reps = 40usize;
            let mut t0 = [0.0f64; ROUNDS];
            let mut t1 = [0.0f64; ROUNDS];
            for r in 0..ROUNDS {
                let (r0, r1) = if r % 2 == 0 {
                    let a = time_closure_us(stream, 4, reps, || {
                        run_0(&mut a_head_0, &mut a_m1_0, &mut a_m2_0)
                    });
                    let b = time_closure_us(stream, 4, reps, || {
                        run_0(&mut a_head_1, &mut a_m1_1, &mut a_m2_1)
                    });
                    (a, b)
                } else {
                    let b = time_closure_us(stream, 4, reps, || {
                        run_0(&mut a_head_1, &mut a_m1_1, &mut a_m2_1)
                    });
                    let a = time_closure_us(stream, 4, reps, || {
                        run_0(&mut a_head_0, &mut a_m1_0, &mut a_m2_0)
                    });
                    (a, b)
                };
                match (r0, r1) {
                    (Ok(a), Ok(b)) => {
                        t0[r] = a;
                        t1[r] = b;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19D-1 timing: {e}"));
                        return;
                    }
                }
            }
            let us_0 = median_f64(&mut t0);
            let us_1 = median_f64(&mut t1);
            let sp = us_0 / us_1;
            println!(
                "  19D-1 listed_cmax (n_listed={N_LISTED}): base={us_0:.2} us, write_cmax={us_1:.2} us, speedup={sp:.2}x, id_diffs={id_diffs}"
            );
            tally.check(
                &format!(
                    "19D-1 listed_head write_cmax+listed_ids: id_diffs={id_diffs}/112, valid={valid_ids_ok}, {sp:.2}x"
                ),
                id_diffs == 0 && valid_ids_ok,
            );
        }

        // 19D-2: ferrite_dflash_affine_i8_gemm_t8 (k=2048, out=2048 & 12288, tokn=8, lds=0 vs lds=16384)
        {
            let f_gemm = match kernels.kernel("ferrite_dflash_affine_i8_gemm_t8") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!("load ferrite_dflash_affine_i8_gemm_t8: {e}"));
                    return;
                }
            };

            const K_DIM: usize = 2048;
            const OUT_MAX: usize = 12_288;
            const TOKN: usize = 8;

            let cap = align_up(
                TOKN * K_DIM // x_i8
                    + TOKN * (K_DIM / 128) * 4 // x_scales
                    + OUT_MAX * K_DIM // w_i8
                    + OUT_MAX * (K_DIM / 128) * 2 // w_scales_bf16
                    + 2 * (TOKN * OUT_MAX * 2) // out_a, out_b
                    + 16_384,
                4096,
            );
            let mut buf = match VramBuffer::alloc(rt, cap) {
                Ok(b) => b,
                Err(e) => {
                    tally.fail(&format!("19D-2 VramBuffer::alloc: {e}"));
                    return;
                }
            };
            let mut arena = BumpArena::new(&buf);
            let p_x = arena.take(TOKN * K_DIM);
            let p_xs = arena.take(TOKN * (K_DIM / 128) * 4);
            let p_w = arena.take(OUT_MAX * K_DIM);
            let p_ws = arena.take(OUT_MAX * (K_DIM / 128) * 2);
            let p_oa = arena.take(TOKN * OUT_MAX * 2);
            let p_ob = arena.take(TOKN * OUT_MAX * 2);

            let x_host = synth_i8_sym(TOKN * K_DIM, 0x19D3);
            let xs_host = synth_f32(TOKN * (K_DIM / 128), 0x19D4, 0.002, 0.01);
            let w_host = synth_i8_sym(OUT_MAX * K_DIM, 0x19D5);
            let ws_host = synth_bf16(OUT_MAX * (K_DIM / 128), 0x19D6, 0.02);

            if let Err(e) = htod_slice(rt, stream, p_x, &x_host)
                .and_then(|_| htod_slice(rt, stream, p_xs, &xs_host))
                .and_then(|_| htod_slice(rt, stream, p_w, &w_host))
                .and_then(|_| htod_slice(rt, stream, p_ws, &ws_host))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19D-2 upload: {e}"));
                return;
            }

            for &out_dim in &[2048usize, 12_288usize] {
                let grid = [(out_dim / 16) as u32, 1, 1];
                let mut a_lds = KernelArgs::new();
                a_lds
                    .push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_oa)
                    .push(K_DIM as u32)
                    .push(out_dim as u32)
                    .push(TOKN as u32)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0u32)
                    .push(1u32);
                let mut a_zero = KernelArgs::new();
                a_zero
                    .push(p_x)
                    .push(p_xs)
                    .push(p_w)
                    .push(p_ws)
                    .push(p_ob)
                    .push(K_DIM as u32)
                    .push(out_dim as u32)
                    .push(TOKN as u32)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0u32)
                    .push(1u32);

                if let Err(e) =
                    launch_kernel(f_gemm, grid, blk_256, 16_384, stream.handle(), &mut a_lds)
                        .and_then(|_| {
                            launch_kernel(
                                f_gemm,
                                grid,
                                blk_256,
                                16_384,
                                stream.handle(),
                                &mut a_zero,
                            )
                        })
                        .and_then(|_| stream.synchronize())
                {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-2 out={out_dim} launch: {e}"));
                    return;
                }

                let oa = match dtoh_vec::<u16>(rt, stream, p_oa, TOKN * out_dim) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19D-2 out={out_dim} dtoh oa: {e}"));
                        return;
                    }
                };
                let ob = match dtoh_vec::<u16>(rt, stream, p_ob, TOKN * out_dim) {
                    Ok(v) => v,
                    Err(e) => {
                        buf.mark_faulted();
                        stream.mark_faulted();
                        tally.fail(&format!("19D-2 out={out_dim} dtoh ob: {e}"));
                        return;
                    }
                };

                let diff_b = diff_bytes_u16(&oa, &ob);
                let reps = 50usize;
                let mut t_lds = [0.0f64; ROUNDS];
                let mut t_zero = [0.0f64; ROUNDS];
                for r in 0..ROUNDS {
                    let (ra, rb) = if r % 2 == 0 {
                        let a = time_closure_us(stream, 5, reps, || {
                            launch_kernel(f_gemm, grid, blk_256, 16_384, stream.handle(), &mut a_lds)
                        });
                        let b = time_closure_us(stream, 5, reps, || {
                            launch_kernel(
                                f_gemm,
                                grid,
                                blk_256,
                                16_384,
                                stream.handle(),
                                &mut a_zero,
                            )
                        });
                        (a, b)
                    } else {
                        let b = time_closure_us(stream, 5, reps, || {
                            launch_kernel(
                                f_gemm,
                                grid,
                                blk_256,
                                16_384,
                                stream.handle(),
                                &mut a_zero,
                            )
                        });
                        let a = time_closure_us(stream, 5, reps, || {
                            launch_kernel(f_gemm, grid, blk_256, 16_384, stream.handle(), &mut a_lds)
                        });
                        (a, b)
                    };
                    match (ra, rb) {
                        (Ok(a), Ok(b)) => {
                            t_lds[r] = a;
                            t_zero[r] = b;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            buf.mark_faulted();
                            stream.mark_faulted();
                            tally.fail(&format!("19D-2 out={out_dim} timing: {e}"));
                            return;
                        }
                    }
                }
                let us_lds = median_f64(&mut t_lds);
                let us_zero = median_f64(&mut t_zero);
                let sp = us_lds / us_zero;
                println!(
                    "  19D-2 direct_x (k=2048, out={out_dim:>5}, tokn=8): lds16k={us_lds:.2} us, lds0={us_zero:.2} us, speedup={sp:.2}x, diff_B={diff_b}"
                );
                tally.check(
                    &format!(
                        "19D-2 affine_i8_gemm_t8 out={out_dim} lds=0 vs lds=16384: diff_B={diff_b} (0 ULP), {sp:.2}x"
                    ),
                    diff_b == 0,
                );
            }
        }

        // 19D-3: Circular 2048-slot ring (causal_blk=3, ring_start=1337, ctx_len=2048, tail at [2048..2056])
        {
            let f_splitkv = match kernels.kernel("ferrite_w89_dflash_cross_self_attn_gqa8_splitkv") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!("load ferrite_w89_dflash_cross_self_attn_gqa8_splitkv: {e}"));
                    return;
                }
            };
            let f_combine = match kernels.kernel("ferrite_w89_dflash_splitkv_combine_fwht_i8") {
                Ok(f) => f,
                Err(e) => {
                    tally.fail(&format!("load ferrite_w89_dflash_splitkv_combine_fwht_i8: {e}"));
                    return;
                }
            };

            const N_BLOCK: usize = 8;
            const N_Q: usize = 16;
            const N_KV: usize = 2;
            const HEAD_DIM: usize = 128;
            const CTX_LEN: usize = 2048;
            const RING_START: usize = 1337;
            const N_SPLITS: usize = 4;
            let scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();
            let row_elems = N_KV * HEAD_DIM;

            let cap = align_up(
                N_BLOCK * N_Q * HEAD_DIM * 2 // q
                    + 2 * (CTX_LEN + N_BLOCK) * row_elems * 2 // kc_lin, kc_ring
                    + 2 * (CTX_LEN + N_BLOCK) * row_elems * 2 // vc_lin, vc_ring
                    + 2 * N_SPLITS * N_BLOCK * N_Q * HEAD_DIM * 4 // part_o a, b
                    + 2 * N_SPLITS * N_BLOCK * N_Q * 2 * 4 // part_ml a, b
                    + 2 * N_BLOCK * N_Q * HEAD_DIM * 2 // out_bf16 a, b
                    + 128 // meta_lin, meta_ring
                    + 16_384,
                4096,
            );
            let mut buf = match VramBuffer::alloc(rt, cap) {
                Ok(b) => b,
                Err(e) => {
                    tally.fail(&format!("19D-3 VramBuffer::alloc: {e}"));
                    return;
                }
            };
            let mut arena = BumpArena::new(&buf);
            let p_q = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
            let p_kc_lin = arena.take((CTX_LEN + N_BLOCK) * row_elems * 2);
            let p_kc_ring = arena.take((CTX_LEN + N_BLOCK) * row_elems * 2);
            let p_vc_lin = arena.take((CTX_LEN + N_BLOCK) * row_elems * 2);
            let p_vc_ring = arena.take((CTX_LEN + N_BLOCK) * row_elems * 2);
            let p_po_a = arena.take(N_SPLITS * N_BLOCK * N_Q * HEAD_DIM * 4);
            let p_po_b = arena.take(N_SPLITS * N_BLOCK * N_Q * HEAD_DIM * 4);
            let p_ml_a = arena.take(N_SPLITS * N_BLOCK * N_Q * 2 * 4);
            let p_ml_b = arena.take(N_SPLITS * N_BLOCK * N_Q * 2 * 4);
            let p_out_a = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
            let p_out_b = arena.take(N_BLOCK * N_Q * HEAD_DIM * 2);
            let p_meta_lin = arena.take(64);
            let p_meta_ring = arena.take(64);

            let q_host = synth_bf16(N_BLOCK * N_Q * HEAD_DIM, 0x19D7, 1.0);
            let kc_lin_host = synth_bf16((CTX_LEN + N_BLOCK) * row_elems, 0x19D8, 1.0);
            let vc_lin_host = synth_bf16((CTX_LEN + N_BLOCK) * row_elems, 0x19D9, 0.25);

            let mut kc_ring_host = vec![0u16; (CTX_LEN + N_BLOCK) * row_elems];
            let mut vc_ring_host = vec![0u16; (CTX_LEN + N_BLOCK) * row_elems];
            for r in 0..CTX_LEN {
                let phys = (RING_START + r) & 2047;
                kc_ring_host[phys * row_elems..(phys + 1) * row_elems]
                    .copy_from_slice(&kc_lin_host[r * row_elems..(r + 1) * row_elems]);
                vc_ring_host[phys * row_elems..(phys + 1) * row_elems]
                    .copy_from_slice(&vc_lin_host[r * row_elems..(r + 1) * row_elems]);
            }
            for brow in 0..N_BLOCK {
                let src = (CTX_LEN + brow) * row_elems;
                let dst = (CTX_LEN + brow) * row_elems;
                kc_ring_host[dst..dst + row_elems]
                    .copy_from_slice(&kc_lin_host[src..src + row_elems]);
                vc_ring_host[dst..dst + row_elems]
                    .copy_from_slice(&vc_lin_host[src..src + row_elems]);
            }

            let meta_lin = [CTX_LEN as i32, 0i32, 0i32];
            let meta_ring = [CTX_LEN as i32, 0i32, RING_START as i32];

            if let Err(e) = htod_slice(rt, stream, p_q, &q_host)
                .and_then(|_| htod_slice(rt, stream, p_kc_lin, &kc_lin_host))
                .and_then(|_| htod_slice(rt, stream, p_kc_ring, &kc_ring_host))
                .and_then(|_| htod_slice(rt, stream, p_vc_lin, &vc_lin_host))
                .and_then(|_| htod_slice(rt, stream, p_vc_ring, &vc_ring_host))
                .and_then(|_| htod_slice(rt, stream, p_meta_lin, &meta_lin))
                .and_then(|_| htod_slice(rt, stream, p_meta_ring, &meta_ring))
                .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19D-3 upload: {e}"));
                return;
            }

            let g_split = [N_KV as u32, N_BLOCK as u32, N_SPLITS as u32];
            let g_comb = [N_KV as u32, N_BLOCK as u32, 1];

            let mut a_sp_lin = KernelArgs::new();
            a_sp_lin
                .push(p_q)
                .push(p_kc_lin)
                .push(p_vc_lin)
                .push(0u64)
                .push(0u64)
                .push(p_meta_lin)
                .push(p_po_a)
                .push(p_ml_a)
                .push(N_BLOCK as u32)
                .push(N_SPLITS as u32)
                .push(1u32)
                .push(scale);

            let mut a_cmb_lin = KernelArgs::new();
            a_cmb_lin
                .push(p_po_a)
                .push(p_ml_a)
                .push(0u64)
                .push(0u64)
                .push(p_out_a)
                .push(N_BLOCK as u32)
                .push(N_SPLITS as u32);

            let mut a_sp_ring = KernelArgs::new();
            a_sp_ring
                .push(p_q)
                .push(p_kc_ring)
                .push(p_vc_ring)
                .push(0u64)
                .push(0u64)
                .push(p_meta_ring)
                .push(p_po_b)
                .push(p_ml_b)
                .push(N_BLOCK as u32)
                .push(N_SPLITS as u32)
                .push(3u32)
                .push(scale);

            let mut a_cmb_ring = KernelArgs::new();
            a_cmb_ring
                .push(p_po_b)
                .push(p_ml_b)
                .push(0u64)
                .push(0u64)
                .push(p_out_b)
                .push(N_BLOCK as u32)
                .push(N_SPLITS as u32);

            if let Err(e) =
                launch_kernel(f_splitkv, g_split, blk_256, 0, stream.handle(), &mut a_sp_lin)
                    .and_then(|_| {
                        launch_kernel(f_combine, g_comb, blk_256, 0, stream.handle(), &mut a_cmb_lin)
                    })
                    .and_then(|_| {
                        launch_kernel(f_splitkv, g_split, blk_256, 0, stream.handle(), &mut a_sp_ring)
                    })
                    .and_then(|_| {
                        launch_kernel(f_combine, g_comb, blk_256, 0, stream.handle(), &mut a_cmb_ring)
                    })
                    .and_then(|_| stream.synchronize())
            {
                buf.mark_faulted();
                stream.mark_faulted();
                tally.fail(&format!("19D-3 launch: {e}"));
                return;
            }

            let po_a = match dtoh_vec::<f32>(rt, stream, p_po_a, N_SPLITS * N_BLOCK * N_Q * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-3 dtoh po_a: {e}"));
                    return;
                }
            };
            let po_b = match dtoh_vec::<f32>(rt, stream, p_po_b, N_SPLITS * N_BLOCK * N_Q * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-3 dtoh po_b: {e}"));
                    return;
                }
            };
            let out_a = match dtoh_vec::<u16>(rt, stream, p_out_a, N_BLOCK * N_Q * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-3 dtoh out_a: {e}"));
                    return;
                }
            };
            let out_b = match dtoh_vec::<u16>(rt, stream, p_out_b, N_BLOCK * N_Q * HEAD_DIM) {
                Ok(v) => v,
                Err(e) => {
                    buf.mark_faulted();
                    stream.mark_faulted();
                    tally.fail(&format!("19D-3 dtoh out_b: {e}"));
                    return;
                }
            };

            let po_diff_b = diff_bytes_f32(&po_a, &po_b);
            let out_diff_b = diff_bytes_u16(&out_a, &out_b);
            let mut max_po_abs = 0.0f32;
            let mut nf = 0usize;
            for (&fa, &fb) in po_a.iter().zip(po_b.iter()) {
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_po_abs = max_po_abs.max((fa - fb).abs());
                }
            }
            let mut max_out_abs = 0.0f32;
            for (&ra, &rb) in out_a.iter().zip(out_b.iter()) {
                let fa = bf16_to_f32(ra);
                let fb = bf16_to_f32(rb);
                if !fa.is_finite() || !fb.is_finite() {
                    nf += 1;
                } else {
                    max_out_abs = max_out_abs.max((fa - fb).abs());
                }
            }

            let us_lin = time_kernel_us(stream, f_splitkv, g_split, blk_256, &mut a_sp_lin, 4, 25)
                .unwrap_or(0.0);
            let us_ring = time_kernel_us(stream, f_splitkv, g_split, blk_256, &mut a_sp_ring, 4, 25)
                .unwrap_or(0.0);
            println!(
                "  19D-3 ring_2048 (ring_start={RING_START}, ctx=2048, tail=[2048..2056]): lin={us_lin:.2} us, ring={us_ring:.2} us, po_diff_B={po_diff_b}, out_diff_B={out_diff_b}, max_po_abs={max_po_abs:.2e}"
            );
            tally.check(
                &format!(
                    "19D-3 circular_ring_2048 (causal_blk=3 vs 1): po_diff_B={po_diff_b}, out_diff_B={out_diff_b}, max_abs={max_out_abs:.2e}, nf={nf}"
                ),
                nf == 0 && max_po_abs < 1e-5 && max_out_abs < 1e-5,
            );
        }
    }
}

#[inline]
fn half_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits & 0x7F_FFFF) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

// ===========================================================================
// main
// ===========================================================================

fn finish(t: &Tally) -> ExitCode {
    println!(
        "\nW81 PERF PARITY {}: {} passed, {} failed",
        if t.failed == 0 { "PASS" } else { "FAIL" },
        t.passed,
        t.failed
    );
    if t.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    println!("=== ferrite Wave 81 GPU Kernel Parity & Microbenchmark (gfx1201) ===");
    let mut tally = Tally::default();

    // Gate 1 (ADR 0004): explicit opt-in via FERRITE_REQUIRE_GPU=1.
    let require_gpu = env::var("FERRITE_REQUIRE_GPU").map(|v| v == "1").unwrap_or(false);
    if !require_gpu {
        tally.fail("FERRITE_REQUIRE_GPU=1 is required (ADR 0004 fail-closed gate)");
        return finish(&tally);
    }
    tally.check("ADR 0004 gate: FERRITE_REQUIRE_GPU=1", true);

    // Gate 2 (ADR 0004): exclusive /tmp/ferrite-gfx1201.lock flock.
    let _gpu_lock = match acquire_gpu_lock() {
        Ok(lock) => {
            let mode = match lock {
                GpuLock::Owned(_) => "acquired internally",
                GpuLock::External => "inherited/external",
            };
            tally.check(&format!("ADR 0004 gate: flock {LOCK_PATH} ({mode})"), true);
            lock
        }
        Err(msg) => {
            tally.fail(&msg);
            return finish(&tally);
        }
    };

    // Gate 3: HipRuntime::load + strict gfx1201 device selection.
    let rt = match HipRuntime::load() {
        Ok(rt) => Arc::new(rt),
        Err(e) => {
            tally.fail(&format!("HipRuntime::load: {e}"));
            return finish(&tally);
        }
    };
    let dev = match select_gfx1201_device(&rt) {
        Ok(d) => d,
        Err(e) => {
            tally.fail(&format!("select_gfx1201_device: {e}"));
            return finish(&tally);
        }
    };
    let arch = dev.props.gcn_arch_name();
    tally.check(
        &format!(
            "gfx1201 selected: {} ({}, {:.2} GiB VRAM)",
            dev.props.device_name(),
            arch,
            dev.props.total_global_mem as f64 / GIB
        ),
        is_gfx1201_arch(&arch),
    );
    if !is_gfx1201_arch(&arch) {
        return finish(&tally);
    }

    // Load compiled gfx1201 HSACO kernel table.
    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            tally.fail(&format!("LoadedKernelTable::load: {e}"));
            return finish(&tally);
        }
    };
    tally.check(
        &format!("LoadedKernelTable::load ({} kernels)", kernels.len()),
        !kernels.is_empty(),
    );

    let mut stream = match HipStreamGuard::create(&rt) {
        Ok(s) => s,
        Err(e) => {
            tally.fail(&format!("HipStreamGuard::create: {e}"));
            return finish(&tally);
        }
    };

    let suite_filter: Option<Vec<String>> = env::var("FERRITE_SUITE")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty() && !v.iter().any(|s| s == "all"));

    // Run selected suites sequentially (each allocates and frees its own VramBuffer).
    if suite_filter_allows(&suite_filter, &["1"]) {
        run_suite1_qsa_indexer(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["2"]) {
        run_suite2_gdn_prefill(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["3"]) {
        run_suite3_qsa_attn(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["4", "4a"]) {
        run_suite4_moe_build_groups(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["4b"]) {
        run_suite4b_moe_build_groups_m64(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["5"]) {
        run_suite5_phase2_dense_hc(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["6", "6a"]) {
        run_suite6_moe_gu_kw1(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["6b"]) {
        run_suite6b_moe_m64(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["7"]) {
        run_suite7_w83_dense_trunk(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["8"]) {
        run_suite8_w83_hc_router(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["9"]) {
        run_suite9_w83_qsa_idx_attn(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["10"]) {
        run_suite10_w83_moe_m128(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["11"]) {
        run_suite11_w84_qsa_select(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["12"]) {
        run_suite12_w85_hc(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["13"]) {
        run_suite13_w85_moe(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["14"]) {
        run_suite14_w87(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["15"]) {
        run_suite15_w88(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["16"]) {
        run_suite16_w89(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["17"]) {
        run_suite17_w90(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["18"]) {
        run_suite18_w91(&mut tally, &rt, &mut stream, &kernels);
    }
    if suite_filter_allows(&suite_filter, &["19", "19a", "19b", "19c", "19d"]) {
        run_suite19_w92(&mut tally, &rt, &mut stream, &kernels, &suite_filter);
    }

    // Verify zero leaked VRAM bytes across all suites.
    let live = rt.counters.live_bytes();
    tally.check(
        &format!("VRAM teardown clean (live_bytes={live})"),
        live == 0,
    );

    finish(&tally)
}
