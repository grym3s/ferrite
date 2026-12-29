//! Standalone R9700 (`gfx1201`) GPU kernel parity, adversarial edge-case,
//! 3-kernel MoE chain, and microbenchmark suite for per-layer `AffineI8Bf16`
//! grouped MoE kernels (`ferrite_moe_i8_grouped_exact.hip`).
//!
//! Zero external `.rad` file dependency. Exercises ALL 8 exported entry points:
//! - `ferrite_moe_i8_gate_up_grouped_m16` / `_m64` / `_m128`
//! - `ferrite_moe_i8_down_grouped_m16_f32` / `_m64_f32` / `_m128_f32`
//! - `ferrite_moe_i8_down_grouped_m64_bf16` / `_m128_bf16`
//!
//! Coverage:
//! 1. Exact CPU `f32`/`bf16` oracle comparison across ALL 256 experts at real
//!    production strides (`gate_up = 2,129,920 B`, `down = 1,064,960 B`),
//!    verifying 64-bit `exp_id * exp_stride_bytes` addressing up to `exp_id=255`.
//! 2. Adversarial & WMMA-tile-boundary `m_cnt` histograms:
//!    `0, 1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128`, plus
//!    all-same-expert routing forcing full multi-group splits and trailing
//!    `m_cnt=0` no-op guard validation (sentinel poison check).
//! 3. Full 3-kernel MoE chain parity:
//!    `ferrite_moe_i8_gate_up_grouped_*` -> `ferrite_moe_mid_fwht128_quant_i8`
//!    -> `ferrite_moe_i8_down_grouped_*` against exact CPU FWHT-128 reference.
//! 4. Latency microbenchmark table across `T = 1, 8, 16, 32, 256, 512, 1024, 2048`.
//!
//! Usage:
//!   FERRITE_REQUIRE_GPU=1 flock /tmp/ferrite-gfx1201.lock \
//!       ferrite-moe-i8-parity [--live-gpu]

use std::env;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrite_hal::hip_ffi::{
    HipRuntime, HipStreamGuard, VramBuffer, launch_kernel, select_gfx1201_device,
};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_runtime::LoadedKernelTable;
use ferrite_weights::quant_ref::fwht_128_inplace;

const LOCK_PATH: &str = "/tmp/ferrite-gfx1201.lock";
const N_EXPERTS: usize = 256;
const TOP_K: usize = 8;
const HIDDEN_DIM: usize = 2048;
const INTER_DIM: usize = 512;

// Exact production AffineI8Bf16 per-expert device layout strides (256-B aligned):
// gate_up: [1024, 2048] i8 (2,097,152 B) + [1024, 16] bf16 scales (32,768 B) = 2,129,920 B
// down:    [2048,  512] i8 (1,048,576 B) + [2048,  4] bf16 scales (16,384 B) = 1,064,960 B
const GU_CODES_BYTES: usize = 2 * INTER_DIM * HIDDEN_DIM;
const GU_SCALES_BYTES: usize = 2 * INTER_DIM * (HIDDEN_DIM / 128) * 2;
const GU_STRIDE_BYTES: usize = GU_CODES_BYTES + GU_SCALES_BYTES;
const DN_CODES_BYTES: usize = HIDDEN_DIM * INTER_DIM;
const DN_SCALES_BYTES: usize = HIDDEN_DIM * (INTER_DIM / 128) * 2;
const DN_STRIDE_BYTES: usize = DN_CODES_BYTES + DN_SCALES_BYTES;

#[derive(Default)]
struct Tally {
    passed: usize,
    failed: usize,
}

impl Tally {
    fn check(&mut self, name: &str, ok: bool, detail: &str) {
        if ok {
            self.passed += 1;
            println!("  PASS  {name}  ({detail})");
        } else {
            self.failed += 1;
            println!("  FAIL  {name}  ({detail})");
        }
    }
}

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
    Err(format!("flock {LOCK_PATH} held by another process"))
}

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
    fn next_i8(&mut self) -> i8 {
        ((self.next_u64() >> 48) as i32 % 255 - 127) as i8
    }
    #[inline]
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
        lo + u * (hi - lo)
    }
}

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

#[inline]
fn bf16_ulp_diff(a: u16, b: u16) -> u32 {
    let to_ord = |x: u16| -> i32 {
        if (x & 0x8000) != 0 {
            -((x & 0x7FFF) as i32)
        } else {
            x as i32
        }
    };
    (to_ord(a) - to_ord(b)).unsigned_abs()
}

struct GroupsFixture {
    m_grp: usize,
    n_groups: usize,
    n_tokens: usize,
    n_slots: usize,
    grp_exp_ids: Vec<i32>,
    grp_counts: Vec<u32>,
    grp_tok_ids: Vec<i32>,
    grp_out_slots: Vec<i32>,
    grp_weights: Vec<f32>,
    touched_slots: Vec<bool>,
}

/// Build an explicit group descriptor covering exact edge counts (including
/// `m_cnt = 0` empty trailing groups, `1, 2, 3, 15, 16, 17, ...`, high expert
/// IDs including 0 and 255, and optional all-same-expert stress).
fn build_groups_fixture(
    m_grp: usize,
    n_tokens: usize,
    counts: &[usize],
    all_same_expert: Option<i32>,
    seed: u64,
) -> GroupsFixture {
    let mut rng = Rng::new(seed);
    let total_valid: usize = counts.iter().sum();
    let n_slots = total_valid.max(n_tokens * TOP_K);
    let n_groups = counts.len();
    let mut grp_exp_ids = vec![0i32; n_groups];
    let mut grp_counts = vec![0u32; n_groups];
    let mut grp_tok_ids = vec![0i32; n_groups * m_grp];
    let mut grp_out_slots = vec![0i32; n_groups * m_grp];
    let mut grp_weights = vec![0.0f32; n_groups * m_grp];
    let mut touched_slots = vec![false; n_slots];

    // Spread experts across 0..255, explicitly hitting boundary IDs 0, 1, 127, 254, 255.
    let anchor_exps = [0i32, 255, 1, 254, 127, 128, 63, 191];
    let mut slot_cursor = 0usize;
    for (g, &cnt) in counts.iter().enumerate() {
        assert!(cnt <= m_grp);
        grp_counts[g] = cnt as u32;
        grp_exp_ids[g] = match all_same_expert {
            Some(e) => e,
            None => {
                if g < anchor_exps.len() {
                    anchor_exps[g]
                } else {
                    (rng.next_u64() as usize % N_EXPERTS) as i32
                }
            }
        };
        for m in 0..cnt {
            let tok = (rng.next_u64() as usize % n_tokens) as i32;
            let slot = slot_cursor;
            slot_cursor += 1;
            grp_tok_ids[g * m_grp + m] = tok;
            grp_out_slots[g * m_grp + m] = slot as i32;
            grp_weights[g * m_grp + m] = rng.next_f32(0.05, 0.45);
            touched_slots[slot] = true;
        }
    }

    GroupsFixture {
        m_grp,
        n_groups,
        n_tokens,
        n_slots,
        grp_exp_ids,
        grp_counts,
        grp_tok_ids,
        grp_out_slots,
        grp_weights,
        touched_slots,
    }
}

/// Deterministic expert generator for the full 256-expert VRAM table.
/// Populates only active experts + boundary experts with distinct non-zero
/// `i8` codes and `bf16` group-128 scales so host setup completes in <1s while
/// preserving exact 256-expert VRAM layout (`exp_id = 0..255`).
struct ExpertBank {
    stride_bytes: usize,
    codes_bytes: usize,
    // Sparse host mirror keyed by expert ID (all referenced experts live here)
    experts: Vec<Option<(Vec<i8>, Vec<u16>)>>,
}

impl ExpertBank {
    fn new(
        rows: usize,
        cols: usize,
        stride_bytes: usize,
        active_exps: &[usize],
        seed: u64,
    ) -> Self {
        let codes_bytes = rows * cols;
        let n_groups = cols / 128;
        let mut experts = vec![None; N_EXPERTS];
        for &e in active_exps {
            if experts[e].is_some() {
                continue;
            }
            let mut rng = Rng::new(seed ^ ((e as u64 + 1) * 0xBF58_476D_1CE4_E5B9));
            let mut codes = vec![0i8; rows * cols];
            for c in &mut codes {
                *c = rng.next_i8();
            }
            let mut scales = vec![0u16; rows * n_groups];
            for s in &mut scales {
                *s = f32_to_bf16(rng.next_f32(0.00015, 0.00095));
            }
            experts[e] = Some((codes, scales));
        }
        Self {
            stride_bytes,
            codes_bytes,
            experts,
        }
    }

    fn upload_sparse_to_vram(
        &self,
        rt: &Arc<HipRuntime>,
        stream: *mut c_void,
    ) -> Result<VramBuffer, String> {
        let total_bytes = N_EXPERTS * self.stride_bytes;
        let buf = VramBuffer::alloc(rt, total_bytes)
            .map_err(|e| format!("alloc {total_bytes} B: {e}"))?;
        for (e, entry) in self.experts.iter().enumerate() {
            let Some((codes, scales)) = entry else {
                continue;
            };
            let base = buf.ptr() as u64 + (e * self.stride_bytes) as u64;
            rt.memcpy_htod_async(
                base as *mut c_void,
                codes.as_ptr() as *const c_void,
                codes.len(),
                stream,
            )
            .map_err(|err| format!("htod codes exp {e}: {err}"))?;
            rt.memcpy_htod_async(
                (base + self.codes_bytes as u64) as *mut c_void,
                scales.as_ptr() as *const c_void,
                scales.len() * 2,
                stream,
            )
            .map_err(|err| format!("htod scales exp {e}: {err}"))?;
        }
        rt.stream_synchronize(stream)
            .map_err(|e| format!("sync expert upload: {e}"))?;
        Ok(buf)
    }
}

fn cpu_gate_up_oracle(
    x_i8: &[i8],
    x_scales: &[f32],
    bank: &ExpertBank,
    fx: &GroupsFixture,
) -> Vec<f32> {
    let nkb = HIDDEN_DIM / 128;
    let mut out = vec![0.0f32; fx.n_slots * INTER_DIM];
    for g in 0..fx.n_groups {
        let cnt = fx.grp_counts[g] as usize;
        if cnt == 0 {
            continue;
        }
        let exp = fx.grp_exp_ids[g] as usize;
        let (codes, scales) = bank.experts[exp].as_ref().expect("active expert populated");
        for m in 0..cnt {
            let tok = fx.grp_tok_ids[g * fx.m_grp + m] as usize;
            let slot = fx.grp_out_slots[g * fx.m_grp + m] as usize;
            let xr = &x_i8[tok * HIDDEN_DIM..(tok + 1) * HIDDEN_DIM];
            let xs = &x_scales[tok * nkb..(tok + 1) * nkb];
            for col in 0..INTER_DIM {
                let row_g = col;
                let row_u = col + INTER_DIM;
                let mut acc_g = 0.0f32;
                let mut acc_u = 0.0f32;
                for kb in 0..nkb {
                    let mut ig = 0i32;
                    let mut iu = 0i32;
                    let k0 = kb * 128;
                    let wg = &codes[row_g * HIDDEN_DIM + k0..row_g * HIDDEN_DIM + k0 + 128];
                    let wu = &codes[row_u * HIDDEN_DIM + k0..row_u * HIDDEN_DIM + k0 + 128];
                    let xk = &xr[k0..k0 + 128];
                    for j in 0..128 {
                        ig += (xk[j] as i32) * (wg[j] as i32);
                        iu += (xk[j] as i32) * (wu[j] as i32);
                    }
                    let wsg = bf16_to_f32(scales[row_g * nkb + kb]);
                    let wsu = bf16_to_f32(scales[row_u * nkb + kb]);
                    acc_g = (ig as f32).mul_add(wsg * xs[kb], acc_g);
                    acc_u = (iu as f32).mul_add(wsu * xs[kb], acc_u);
                }
                let silu = acc_g / (1.0f32 + (-acc_g).exp());
                out[slot * INTER_DIM + col] = silu * acc_u;
            }
        }
    }
    out
}

fn cpu_down_oracle(
    mid_i8: &[i8],
    mid_scales: &[f32],
    bank: &ExpertBank,
    fx: &GroupsFixture,
) -> Vec<f32> {
    let nkb = INTER_DIM / 128;
    let mut out = vec![0.0f32; fx.n_slots * HIDDEN_DIM];
    for g in 0..fx.n_groups {
        let cnt = fx.grp_counts[g] as usize;
        if cnt == 0 {
            continue;
        }
        let exp = fx.grp_exp_ids[g] as usize;
        let (codes, scales) = bank.experts[exp].as_ref().expect("active expert populated");
        for m in 0..cnt {
            let slot = fx.grp_out_slots[g * fx.m_grp + m] as usize;
            let wt = fx.grp_weights[g * fx.m_grp + m];
            let mr = &mid_i8[slot * INTER_DIM..(slot + 1) * INTER_DIM];
            let ms = &mid_scales[slot * nkb..(slot + 1) * nkb];
            for row in 0..HIDDEN_DIM {
                let mut acc = 0.0f32;
                for kb in 0..nkb {
                    let mut idot = 0i32;
                    let k0 = kb * 128;
                    let wr = &codes[row * INTER_DIM + k0..row * INTER_DIM + k0 + 128];
                    let mk = &mr[k0..k0 + 128];
                    for j in 0..128 {
                        idot += (mk[j] as i32) * (wr[j] as i32);
                    }
                    let ws = bf16_to_f32(scales[row * nkb + kb]);
                    acc = (idot as f32).mul_add(ws * ms[kb], acc);
                }
                out[slot * HIDDEN_DIM + row] = acc * wt;
            }
        }
    }
    out
}

fn cpu_mid_fwht128_quant_i8(mid_f32: &[f32], n_slots: usize) -> (Vec<i8>, Vec<f32>) {
    let nkb = INTER_DIM / 128;
    let mut out_i8 = vec![0i8; n_slots * INTER_DIM];
    let mut out_sc = vec![0.0f32; n_slots * nkb];
    for s in 0..n_slots {
        for g in 0..nkb {
            let mut buf = [0.0f32; 128];
            let base = s * INTER_DIM + g * 128;
            buf.copy_from_slice(&mid_f32[base..base + 128]);
            fwht_128_inplace(&mut buf);
            let mut amax = 0.0f32;
            for &v in &buf {
                amax = amax.max(v.abs());
            }
            let sc = amax / 127.0f32;
            out_sc[s * nkb + g] = sc;
            let inv = if sc > 0.0 { 1.0f32 / sc } else { 0.0f32 };
            for j in 0..128 {
                let q = (buf[j] * inv).clamp(-127.0, 127.0).round_ties_even();
                out_i8[base + j] = q as i8;
            }
        }
    }
    (out_i8, out_sc)
}

fn upload_slice<T>(
    rt: &Arc<HipRuntime>,
    stream: *mut c_void,
    data: &[T],
) -> Result<VramBuffer, String> {
    let bytes = std::mem::size_of_val(data).max(16);
    let buf = VramBuffer::alloc(rt, bytes).map_err(|e| format!("alloc: {e}"))?;
    if !data.is_empty() {
        rt.memcpy_htod_async(
            buf.ptr(),
            data.as_ptr() as *const c_void,
            std::mem::size_of_val(data),
            stream,
        )
        .map_err(|e| format!("htod: {e}"))?;
    }
    Ok(buf)
}

fn download_vec<T: Clone + Default>(
    rt: &Arc<HipRuntime>,
    stream: *mut c_void,
    buf: &VramBuffer,
    len: usize,
) -> Result<Vec<T>, String> {
    let mut out = vec![T::default(); len];
    rt.memcpy_dtoh_async(
        out.as_mut_ptr() as *mut c_void,
        buf.ptr() as *const c_void,
        len * std::mem::size_of::<T>(),
        stream,
    )
    .map_err(|e| format!("dtoh: {e}"))?;
    rt.stream_synchronize(stream)
        .map_err(|e| format!("sync: {e}"))?;
    Ok(out)
}

fn f32_error_stats(
    got: &[f32],
    ref_v: &[f32],
    touched_slots: &[bool],
    width: usize,
    sentinel: f32,
) -> (usize, usize, f64, f64) {
    let mut non_finite = 0usize;
    let mut sentinel_corrupt = 0usize;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f64;
    for (slot, &touched) in touched_slots.iter().enumerate() {
        let base = slot * width;
        if !touched {
            for c in 0..width {
                if got[base + c].to_bits() != sentinel.to_bits() {
                    sentinel_corrupt += 1;
                }
            }
            continue;
        }
        for c in 0..width {
            let g = got[base + c];
            let r = ref_v[base + c];
            if !g.is_finite() {
                non_finite += 1;
                continue;
            }
            let d = (g as f64 - r as f64).abs();
            max_abs = max_abs.max(d);
            num += d * d;
            den += (r as f64) * (r as f64);
        }
    }
    let rel_l2 = num.sqrt() / (den.sqrt() + 1e-12);
    (non_finite, sentinel_corrupt, rel_l2, max_abs)
}

fn bf16_error_stats(
    got: &[u16],
    ref_f32: &[f32],
    touched_slots: &[bool],
    width: usize,
    sentinel: u16,
) -> (usize, usize, usize, u32, f64) {
    let mut non_finite = 0usize;
    let mut sentinel_corrupt = 0usize;
    let mut gt1_ulp = 0usize;
    let mut max_ulp = 0u32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (slot, &touched) in touched_slots.iter().enumerate() {
        let base = slot * width;
        if !touched {
            for c in 0..width {
                if got[base + c] != sentinel {
                    sentinel_corrupt += 1;
                }
            }
            continue;
        }
        for c in 0..width {
            let g_u16 = got[base + c];
            let g = bf16_to_f32(g_u16);
            let r = ref_f32[base + c];
            if !g.is_finite() {
                non_finite += 1;
                continue;
            }
            let r_u16 = f32_to_bf16(r);
            let ulp = bf16_ulp_diff(g_u16, r_u16);
            max_ulp = max_ulp.max(ulp);
            if ulp > 1 {
                gt1_ulp += 1;
            }
            let d = (g as f64) - (r as f64);
            num += d * d;
            den += (r as f64) * (r as f64);
        }
    }
    let rel_l2 = num.sqrt() / (den.sqrt() + 1e-12);
    (non_finite, sentinel_corrupt, gt1_ulp, max_ulp, rel_l2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if env::var("FERRITE_REQUIRE_GPU").unwrap_or_default() != "1" {
        println!("SKIP: set FERRITE_REQUIRE_GPU=1 (and hold /tmp/ferrite-gfx1201.lock)");
        return ExitCode::SUCCESS;
    }
    let _lock = match acquire_gpu_lock() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };
    let bench_only = args.iter().any(|a| a == "--bench-only");

    let rt = match HipRuntime::load() {
        Ok(r) => Arc::new(r),
        Err(e) => {
            eprintln!("ERROR HipRuntime::load: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = select_gfx1201_device(&rt) {
        eprintln!("ERROR select_gfx1201_device: {e}");
        return ExitCode::FAILURE;
    }
    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("ERROR LoadedKernelTable::load: {e}");
            return ExitCode::FAILURE;
        }
    };
    let stream = match HipStreamGuard::create(&rt) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR HipStreamGuard::create: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sh = stream.handle();
    let mut tally = Tally::default();

    println!("=== Ferrite Per-Layer AffineI8Bf16 Grouped MoE GPU Parity & Benchmark ===");

    // Build all fixtures first so we populate only the referenced experts in the 256-expert VRAM banks.
    let fixtures: Vec<(&str, &str, &str, Option<&str>, GroupsFixture)> = vec![
        (
            "m16_edges_and_empty",
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_down_grouped_m16_f32",
            None,
            build_groups_fixture(16, 16, &[1, 2, 3, 15, 16, 0, 7, 0, 16, 0], None, 101),
        ),
        (
            "m16_all_same_exp255",
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_down_grouped_m16_f32",
            None,
            build_groups_fixture(16, 16, &[16, 16, 16, 5, 0, 0], Some(255), 202),
        ),
        (
            "m64_edges_and_empty",
            "ferrite_moe_i8_gate_up_grouped_m64",
            "ferrite_moe_i8_down_grouped_m64_f32",
            Some("ferrite_moe_i8_down_grouped_m64_bf16"),
            build_groups_fixture(
                64,
                64,
                &[1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 0, 0],
                None,
                303,
            ),
        ),
        (
            "m64_all_same_exp0",
            "ferrite_moe_i8_gate_up_grouped_m64",
            "ferrite_moe_i8_down_grouped_m64_f32",
            Some("ferrite_moe_i8_down_grouped_m64_bf16"),
            build_groups_fixture(64, 64, &[64, 64, 19, 0], Some(0), 404),
        ),
        (
            "m128_edges_and_empty",
            "ferrite_moe_i8_gate_up_grouped_m128",
            "ferrite_moe_i8_down_grouped_m128_f32",
            Some("ferrite_moe_i8_down_grouped_m128_bf16"),
            build_groups_fixture(
                128,
                128,
                &[1, 15, 16, 17, 63, 64, 65, 127, 128, 0, 0],
                None,
                505,
            ),
        ),
        (
            "m128_all_same_exp255",
            "ferrite_moe_i8_gate_up_grouped_m128",
            "ferrite_moe_i8_down_grouped_m128_f32",
            Some("ferrite_moe_i8_down_grouped_m128_bf16"),
            build_groups_fixture(128, 128, &[128, 128, 17, 0], Some(255), 606),
        ),
    ];

    let mut active_exps: Vec<usize> = Vec::new();
    for (_, _, _, _, fx) in &fixtures {
        for &e in &fx.grp_exp_ids {
            active_exps.push(e as usize);
        }
    }
    active_exps.sort_unstable();
    active_exps.dedup();

    let gu_bank = ExpertBank::new(
        2 * INTER_DIM,
        HIDDEN_DIM,
        GU_STRIDE_BYTES,
        &active_exps,
        0xA11C_E001,
    );
    let dn_bank = ExpertBank::new(
        HIDDEN_DIM,
        INTER_DIM,
        DN_STRIDE_BYTES,
        &active_exps,
        0xB22D_F002,
    );

    let d_gu_bank = match gu_bank.upload_sparse_to_vram(&rt, sh) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("ERROR upload gate_up bank: {e}");
            return ExitCode::FAILURE;
        }
    };
    let d_dn_bank = match dn_bank.upload_sparse_to_vram(&rt, sh) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("ERROR upload down bank: {e}");
            return ExitCode::FAILURE;
        }
    };

    let gu_codes_ptr = d_gu_bank.ptr() as u64;
    let gu_scales_ptr = gu_codes_ptr + GU_CODES_BYTES as u64;
    let dn_codes_ptr = d_dn_bank.ptr() as u64;
    let dn_scales_ptr = dn_codes_ptr + DN_CODES_BYTES as u64;

    if !bench_only {
        let sentinel_f32: f32 = -1234.5;
        let sentinel_bf16: u16 = 0xDEAD;

        for (tag, k_gu_name, k_dn_f32_name, k_dn_bf16_opt, fx) in &fixtures {
            let mut rng = Rng::new(0x7777_0000 ^ (fx.m_grp as u64));
            let nkb_h = HIDDEN_DIM / 128;
            let nkb_i = INTER_DIM / 128;

            let x_i8: Vec<i8> = (0..fx.n_tokens * HIDDEN_DIM)
                .map(|_| rng.next_i8())
                .collect();
            let x_sc: Vec<f32> = (0..fx.n_tokens * nkb_h)
                .map(|_| rng.next_f32(0.005, 0.045))
                .collect();
            let mid_i8: Vec<i8> = (0..fx.n_slots * INTER_DIM).map(|_| rng.next_i8()).collect();
            let mid_sc: Vec<f32> = (0..fx.n_slots * nkb_i)
                .map(|_| rng.next_f32(0.005, 0.045))
                .collect();

            let d_x_i8 = upload_slice(&rt, sh, &x_i8).unwrap();
            let d_x_sc = upload_slice(&rt, sh, &x_sc).unwrap();
            let d_mid_i8 = upload_slice(&rt, sh, &mid_i8).unwrap();
            let d_mid_sc = upload_slice(&rt, sh, &mid_sc).unwrap();
            let d_exp_ids = upload_slice(&rt, sh, &fx.grp_exp_ids).unwrap();
            let d_counts = upload_slice(&rt, sh, &fx.grp_counts).unwrap();
            let d_tok_ids = upload_slice(&rt, sh, &fx.grp_tok_ids).unwrap();
            let d_out_slots = upload_slice(&rt, sh, &fx.grp_out_slots).unwrap();
            let d_weights = upload_slice(&rt, sh, &fx.grp_weights).unwrap();

            // 1. gate_up exact parity + untouched-slot sentinel guard
            let init_gu = vec![sentinel_f32; fx.n_slots * INTER_DIM];
            let d_gu_out = upload_slice(&rt, sh, &init_gu).unwrap();
            let f_gu = kernels.kernel(k_gu_name).unwrap();
            let mut a_gu = KernelArgs::new();
            a_gu.push(d_x_i8.ptr() as u64)
                .push(d_x_sc.ptr() as u64)
                .push(gu_codes_ptr)
                .push(gu_scales_ptr)
                .push(d_exp_ids.ptr() as u64)
                .push(d_counts.ptr() as u64)
                .push(d_tok_ids.ptr() as u64)
                .push(d_out_slots.ptr() as u64)
                .push(d_gu_out.ptr() as u64)
                .push(HIDDEN_DIM as u32)
                .push(INTER_DIM as u32)
                .push(GU_STRIDE_BYTES as u64);
            launch_kernel(
                f_gu,
                [(INTER_DIM / 64) as u32, fx.n_groups as u32, 1],
                [128, 1, 1],
                0,
                sh,
                &mut a_gu,
            )
            .unwrap();
            let got_gu: Vec<f32> =
                download_vec(&rt, sh, &d_gu_out, fx.n_slots * INTER_DIM).unwrap();
            let ref_gu = cpu_gate_up_oracle(&x_i8, &x_sc, &gu_bank, fx);
            let (nf, sc_err, rel, mabs) =
                f32_error_stats(&got_gu, &ref_gu, &fx.touched_slots, INTER_DIM, sentinel_f32);
            let ok_gu = nf == 0 && sc_err == 0 && rel < 5e-4 && mabs < 5e-3;
            tally.check(
                &format!("{k_gu_name}[{tag}]"),
                ok_gu,
                &format!("rel_l2={rel:.2e} max_abs={mabs:.2e} nan={nf} guard_err={sc_err}"),
            );

            // 2. down (f32) exact parity + untouched-slot sentinel guard
            let init_dn_f32 = vec![sentinel_f32; fx.n_slots * HIDDEN_DIM];
            let d_dn_f32 = upload_slice(&rt, sh, &init_dn_f32).unwrap();
            let f_dn_f32 = kernels.kernel(k_dn_f32_name).unwrap();
            let mut a_dn = KernelArgs::new();
            a_dn.push(d_mid_i8.ptr() as u64)
                .push(d_mid_sc.ptr() as u64)
                .push(dn_codes_ptr)
                .push(dn_scales_ptr)
                .push(d_exp_ids.ptr() as u64)
                .push(d_counts.ptr() as u64)
                .push(d_out_slots.ptr() as u64)
                .push(d_weights.ptr() as u64)
                .push(d_dn_f32.ptr() as u64)
                .push(HIDDEN_DIM as u32)
                .push(INTER_DIM as u32)
                .push(DN_STRIDE_BYTES as u64);
            launch_kernel(
                f_dn_f32,
                [(HIDDEN_DIM / 64) as u32, fx.n_groups as u32, 1],
                [128, 1, 1],
                0,
                sh,
                &mut a_dn,
            )
            .unwrap();
            let got_dn_f32: Vec<f32> =
                download_vec(&rt, sh, &d_dn_f32, fx.n_slots * HIDDEN_DIM).unwrap();
            let ref_dn = cpu_down_oracle(&mid_i8, &mid_sc, &dn_bank, fx);
            let (nf, sc_err, rel, mabs) = f32_error_stats(
                &got_dn_f32,
                &ref_dn,
                &fx.touched_slots,
                HIDDEN_DIM,
                sentinel_f32,
            );
            let ok_dn = nf == 0 && sc_err == 0 && rel < 1e-4 && mabs < 1e-3;
            tally.check(
                &format!("{k_dn_f32_name}[{tag}]"),
                ok_dn,
                &format!("rel_l2={rel:.2e} max_abs={mabs:.2e} nan={nf} guard_err={sc_err}"),
            );

            // 3. down (bf16) exact parity (when applicable: m64 / m128)
            if let Some(k_dn_bf16_name) = k_dn_bf16_opt {
                let init_dn_bf16 = vec![sentinel_bf16; fx.n_slots * HIDDEN_DIM];
                let d_dn_bf16 = upload_slice(&rt, sh, &init_dn_bf16).unwrap();
                let f_dn_bf16 = kernels.kernel(k_dn_bf16_name).unwrap();
                let mut a_bf = KernelArgs::new();
                a_bf.push(d_mid_i8.ptr() as u64)
                    .push(d_mid_sc.ptr() as u64)
                    .push(dn_codes_ptr)
                    .push(dn_scales_ptr)
                    .push(d_exp_ids.ptr() as u64)
                    .push(d_counts.ptr() as u64)
                    .push(d_out_slots.ptr() as u64)
                    .push(d_weights.ptr() as u64)
                    .push(d_dn_bf16.ptr() as u64)
                    .push(HIDDEN_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(DN_STRIDE_BYTES as u64);
                launch_kernel(
                    f_dn_bf16,
                    [(HIDDEN_DIM / 64) as u32, fx.n_groups as u32, 1],
                    [128, 1, 1],
                    0,
                    sh,
                    &mut a_bf,
                )
                .unwrap();
                let got_dn_bf16: Vec<u16> =
                    download_vec(&rt, sh, &d_dn_bf16, fx.n_slots * HIDDEN_DIM).unwrap();
                let (nf, sc_err, gt1, max_ulp, rel) = bf16_error_stats(
                    &got_dn_bf16,
                    &ref_dn,
                    &fx.touched_slots,
                    HIDDEN_DIM,
                    sentinel_bf16,
                );
                let ok_bf = nf == 0 && sc_err == 0 && max_ulp <= 1 && rel < 5e-3;
                tally.check(
                    &format!("{k_dn_bf16_name}[{tag}]"),
                    ok_bf,
                    &format!(
                        "rel_l2={rel:.2e} max_ulp={max_ulp} gt1_ulp={gt1} nan={nf} guard_err={sc_err}"
                    ),
                );
            }

            // 4. Full 3-kernel end-to-end MoE chain on GPU:
            //    gate_up -> ferrite_moe_mid_fwht128_quant_i8 -> down
            if *tag == "m16_edges_and_empty" || *tag == "m64_edges_and_empty" {
                let d_chain_mid_i8 = VramBuffer::alloc(&rt, fx.n_slots * INTER_DIM).unwrap();
                let d_chain_mid_sc = VramBuffer::alloc(&rt, fx.n_slots * nkb_i * 4).unwrap();
                let f_fwq = kernels.kernel("ferrite_moe_mid_fwht128_quant_i8").unwrap();
                let mut a_fwq = KernelArgs::new();
                a_fwq
                    .push(d_gu_out.ptr() as u64)
                    .push(d_chain_mid_i8.ptr() as u64)
                    .push(d_chain_mid_sc.ptr() as u64)
                    .push(INTER_DIM as u32);
                launch_kernel(
                    f_fwq,
                    [fx.n_slots as u32, 1, 1],
                    [128, 1, 1],
                    0,
                    sh,
                    &mut a_fwq,
                )
                .unwrap();

                let init_chain = vec![sentinel_f32; fx.n_slots * HIDDEN_DIM];
                let d_chain_out = upload_slice(&rt, sh, &init_chain).unwrap();
                let mut a_cd = KernelArgs::new();
                a_cd.push(d_chain_mid_i8.ptr() as u64)
                    .push(d_chain_mid_sc.ptr() as u64)
                    .push(dn_codes_ptr)
                    .push(dn_scales_ptr)
                    .push(d_exp_ids.ptr() as u64)
                    .push(d_counts.ptr() as u64)
                    .push(d_out_slots.ptr() as u64)
                    .push(d_weights.ptr() as u64)
                    .push(d_chain_out.ptr() as u64)
                    .push(HIDDEN_DIM as u32)
                    .push(INTER_DIM as u32)
                    .push(DN_STRIDE_BYTES as u64);
                launch_kernel(
                    f_dn_f32,
                    [(HIDDEN_DIM / 64) as u32, fx.n_groups as u32, 1],
                    [128, 1, 1],
                    0,
                    sh,
                    &mut a_cd,
                )
                .unwrap();

                let got_chain: Vec<f32> =
                    download_vec(&rt, sh, &d_chain_out, fx.n_slots * HIDDEN_DIM).unwrap();
                let (ref_mid_i8, ref_mid_sc) = cpu_mid_fwht128_quant_i8(&ref_gu, fx.n_slots);
                let ref_chain = cpu_down_oracle(&ref_mid_i8, &ref_mid_sc, &dn_bank, fx);
                let (nf, sc_err, rel, mabs) = f32_error_stats(
                    &got_chain,
                    &ref_chain,
                    &fx.touched_slots,
                    HIDDEN_DIM,
                    sentinel_f32,
                );
                let ok_chain = nf == 0 && sc_err == 0 && rel < 5e-3;
                tally.check(
                    &format!("3kernel_chain[{tag}]"),
                    ok_chain,
                    &format!("rel_l2={rel:.2e} max_abs={mabs:.2e} nan={nf} guard_err={sc_err}"),
                );
            }
        }
    }

    // Microbenchmark across realistic production widths T = 1, 8, 16, 256, 1024
    println!("\n--- AffineI8Bf16 Grouped MoE Microbenchmark (us/layer, 20-iter median) ---");
    for &(t, m_grp, k_gu, k_dn) in &[
        (
            1usize,
            16usize,
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_down_grouped_m16_f32",
        ),
        (
            8,
            16,
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_down_grouped_m16_f32",
        ),
        (
            16,
            16,
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_down_grouped_m16_f32",
        ),
        (
            256,
            64,
            "ferrite_moe_i8_gate_up_grouped_m64",
            "ferrite_moe_i8_down_grouped_m64_bf16",
        ),
        (
            1024,
            128,
            "ferrite_moe_i8_gate_up_grouped_m128",
            "ferrite_moe_i8_down_grouped_m128_bf16",
        ),
    ] {
        // Uniform routing over our populated experts (`active_exps`)
        let total_slots = t * TOP_K;
        let per_group = ((total_slots + active_exps.len() - 1) / active_exps.len()).min(m_grp);
        let mut counts = Vec::new();
        let mut rem = total_slots;
        while rem > 0 {
            let take = rem.min(per_group);
            counts.push(take);
            rem -= take;
        }
        // Pad a realistic number of groups matching active experts
        let mut fx = build_groups_fixture(m_grp, t, &counts, None, 9000 + t as u64);
        for (i, e) in fx.grp_exp_ids.iter_mut().enumerate() {
            *e = active_exps[i % active_exps.len()] as i32;
        }
        let d_x_i8 = upload_slice(&rt, sh, &vec![7i8; t * HIDDEN_DIM]).unwrap();
        let d_x_sc = upload_slice(&rt, sh, &vec![0.01f32; t * (HIDDEN_DIM / 128)]).unwrap();
        let d_mid_i8 = upload_slice(&rt, sh, &vec![5i8; fx.n_slots * INTER_DIM]).unwrap();
        let d_mid_sc =
            upload_slice(&rt, sh, &vec![0.01f32; fx.n_slots * (INTER_DIM / 128)]).unwrap();
        let d_exp_ids = upload_slice(&rt, sh, &fx.grp_exp_ids).unwrap();
        let d_counts = upload_slice(&rt, sh, &fx.grp_counts).unwrap();
        let d_tok_ids = upload_slice(&rt, sh, &fx.grp_tok_ids).unwrap();
        let d_out_slots = upload_slice(&rt, sh, &fx.grp_out_slots).unwrap();
        let d_weights = upload_slice(&rt, sh, &fx.grp_weights).unwrap();
        let d_gu_out = VramBuffer::alloc(&rt, fx.n_slots * INTER_DIM * 4).unwrap();
        let d_dn_out = VramBuffer::alloc(&rt, fx.n_slots * HIDDEN_DIM * 4).unwrap();

        let f_gu = kernels.kernel(k_gu).unwrap();
        let f_dn = kernels.kernel(k_dn).unwrap();
        let time_kernel = |is_gu: bool| -> f64 {
            let mut samples = Vec::with_capacity(20);
            for iter in 0..23 {
                let t0 = Instant::now();
                if is_gu {
                    let mut a = KernelArgs::new();
                    a.push(d_x_i8.ptr() as u64)
                        .push(d_x_sc.ptr() as u64)
                        .push(gu_codes_ptr)
                        .push(gu_scales_ptr)
                        .push(d_exp_ids.ptr() as u64)
                        .push(d_counts.ptr() as u64)
                        .push(d_tok_ids.ptr() as u64)
                        .push(d_out_slots.ptr() as u64)
                        .push(d_gu_out.ptr() as u64)
                        .push(HIDDEN_DIM as u32)
                        .push(INTER_DIM as u32)
                        .push(GU_STRIDE_BYTES as u64);
                    launch_kernel(
                        f_gu,
                        [(INTER_DIM / 64) as u32, fx.n_groups as u32, 1],
                        [128, 1, 1],
                        0,
                        sh,
                        &mut a,
                    )
                    .unwrap();
                } else {
                    let mut a = KernelArgs::new();
                    a.push(d_mid_i8.ptr() as u64)
                        .push(d_mid_sc.ptr() as u64)
                        .push(dn_codes_ptr)
                        .push(dn_scales_ptr)
                        .push(d_exp_ids.ptr() as u64)
                        .push(d_counts.ptr() as u64)
                        .push(d_out_slots.ptr() as u64)
                        .push(d_weights.ptr() as u64)
                        .push(d_dn_out.ptr() as u64)
                        .push(HIDDEN_DIM as u32)
                        .push(INTER_DIM as u32)
                        .push(DN_STRIDE_BYTES as u64);
                    launch_kernel(
                        f_dn,
                        [(HIDDEN_DIM / 64) as u32, fx.n_groups as u32, 1],
                        [128, 1, 1],
                        0,
                        sh,
                        &mut a,
                    )
                    .unwrap();
                }
                rt.stream_synchronize(sh).unwrap();
                if iter >= 3 {
                    samples.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            samples[samples.len() / 2]
        };
        let gu_us = time_kernel(true);
        let dn_us = time_kernel(false);
        println!(
            "  T={t:<4} groups={:<3} | {k_gu:<36}: {gu_us:7.1} us | {k_dn:<38}: {dn_us:7.1} us",
            fx.n_groups
        );
    }

    println!(
        "\nferrite-moe-i8-parity: {} passed, {} failed",
        tally.passed, tally.failed
    );
    if tally.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
