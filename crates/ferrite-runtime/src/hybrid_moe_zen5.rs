//! Module #3: "Zero-PCIe-Wall" Activation-Shipped Hybrid MoE Engine
//! (`R9700 gfx1201 <-> Zen 5 AVX-512 VPERMB+VNNI + MOVDIR64B`).
//!
//! Keeps 200B-400B cold 4-bit LUT SwiGLU MoE experts stationary in Strix Halo
//! LPDDR5X (`12.00 MiB` per expert: `H=4096, I=2048`), shipping only the `4 KiB`
//! quantized activation from R9700 over PCIe (instead of `12,288 KiB` weights =
//! `614x` less PCIe traffic), computing the expert in-place on 8 CCD0-pinned
//! Zen 5 cores with native 512-bit `AVX-512 VPERMB + VNNI`, and writing the
//! `16 KiB` result back via `MOVDIR64B` while R9700 executes hot GDDR6 experts
//! concurrently.
//!
//! Opt-in via `FERRITE_HYBRID_MOE_ZEN5=1` (default `false` — `0 B` overhead when off).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// HSACO entry points in `ferrite_hybrid_moe_bridge.hip`.
pub const HYBRID_MOE_SHIP_ACT_KERNEL: &str = "ferrite_hybrid_moe_ship_act_v1";
pub const HYBRID_MOE_WAIT_FOLD_KERNEL: &str = "ferrite_hybrid_moe_wait_fold_v1";
pub const HYBRID_MOE_LUT4_GATE_UP_KERNEL: &str = "ferrite_hybrid_moe_lut4_gate_up_v1";
pub const HYBRID_MOE_LUT4_DOWN_KERNEL: &str = "ferrite_hybrid_moe_lut4_down_v1";

/// Frontier cold MoE expert geometry: `H=4096, I=2048` -> exact `12.00 MiB` 4-bit LUT SwiGLU.
pub const HYBRID_MOE_H: usize = 4096;
pub const HYBRID_MOE_I: usize = 2048;
pub const HYBRID_W_GATE_BYTES: usize = HYBRID_MOE_I * (HYBRID_MOE_H / 2); // 4 MiB
pub const HYBRID_W_UP_BYTES: usize = HYBRID_MOE_I * (HYBRID_MOE_H / 2); // 4 MiB
pub const HYBRID_W_DOWN_BYTES: usize = HYBRID_MOE_H * (HYBRID_MOE_I / 2); // 4 MiB
pub const HYBRID_EXPERT_BYTES: usize =
    HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES + HYBRID_W_DOWN_BYTES; // 12 MiB

/// Symmetric 16-entry 4-bit non-linear codebook (bit-exact match with `kFerriteHybridLut4`).
pub const HYBRID_LUT4: [i8; 16] = [
    -120, -92, -68, -48, -32, -20, -10, -3, 3, 10, 20, 32, 48, 68, 92, 120,
];

/// Read `FERRITE_HYBRID_MOE_ZEN5` opt-in flag (default `false`).
pub fn hybrid_moe_zen5_enabled_from_env() -> bool {
    std::env::var("FERRITE_HYBRID_MOE_ZEN5")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Cacheline-separated coherent PCIe mailbox shared between R9700 and Zen 5.
/// Matches `struct FerriteHybridMailbox` in `ferrite_hybrid_moe_bridge.hip` byte-for-byte.
#[repr(C, align(64))]
pub struct HybridMailbox {
    pub req_seq: AtomicU32,
    pub expert_idx: AtomicU32,
    pub mode: AtomicU32, // 0 = echo ping-pong, 1 = full 12 MiB cold MoE SwiGLU
    pub stop_flag: AtomicU32,
    pub _pad0: [u32; 12],

    pub done_seq: AtomicU32,
    pub cpu_us_x10: AtomicU32,
    pub _pad1: [u32; 14],

    pub x_in: [i8; HYBRID_MOE_H],    // 4 KiB quantized activation (GPU -> CPU)
    pub y_out: [f32; HYBRID_MOE_H],  // 16 KiB output activation (CPU -> GPU)
}

/// Scalar bit-exact 4-bit LUT dot product over `K_half` packed bytes (`2 * K_half` weights).
#[inline]
pub fn lut4_dot_scalar(wp: &[u8], x_even: &[i8], x_odd: &[i8]) -> i32 {
    debug_assert_eq!(wp.len(), x_even.len());
    debug_assert_eq!(wp.len(), x_odd.len());
    let mut acc: i32 = 0;
    for i in 0..wp.len() {
        let b = wp[i];
        let lo = HYBRID_LUT4[(b & 0x0F) as usize] as i32;
        let hi = HYBRID_LUT4[(b >> 4) as usize] as i32;
        acc += lo * (x_even[i] as i32) + hi * (x_odd[i] as i32);
    }
    acc
}

/// Native Zen 5 512-bit `AVX-512 VPERMB + VNNI` 4-bit LUT dot product (`128` weights/iter).
/// Shifts signed LUT by `+128` into `u8` so `_mm512_dpbusd_epi32` executes natively,
/// subtracting `128 * sum_x_all` once for bit-exact parity with GPU and scalar.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
unsafe fn lut4_dot_avx512_vnni(
    wp: &[u8],
    x_even: &[i8],
    x_odd: &[i8],
    sum_x_all: i32,
) -> i32 {
    use std::arch::x86_64::*;
    let mut lut_u8 = [0u8; 64];
    for i in 0..64 {
        lut_u8[i] = (HYBRID_LUT4[i & 15] as i32 + 128) as u8;
    }
    let mut lanes = [0i32; 16];
    let k_half = wp.len();
    let mut i = 0usize;
    unsafe {
        let v_lut = _mm512_loadu_si512(lut_u8.as_ptr().cast());
        let v_mask0f = _mm512_set1_epi8(0x0F);
        let mut acc = _mm512_setzero_si512();
        while i + 64 <= k_half {
            let packed = _mm512_loadu_si512(wp.as_ptr().add(i).cast());
            let lo_nib = _mm512_and_si512(packed, v_mask0f);
            let hi_nib = _mm512_and_si512(_mm512_srli_epi16(packed, 4), v_mask0f);
            let w_lo = _mm512_permutexvar_epi8(lo_nib, v_lut);
            let w_hi = _mm512_permutexvar_epi8(hi_nib, v_lut);
            let xe = _mm512_loadu_si512(x_even.as_ptr().add(i).cast());
            let xo = _mm512_loadu_si512(x_odd.as_ptr().add(i).cast());
            acc = _mm512_dpbusd_epi32(acc, w_lo, xe);
            acc = _mm512_dpbusd_epi32(acc, w_hi, xo);
            i += 64;
        }
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), acc);
    }
    let mut total: i32 = lanes.iter().sum();
    total -= 128 * sum_x_all;
    while i < k_half {
        let b = wp[i];
        total += (HYBRID_LUT4[(b & 0x0F) as usize] as i32) * (x_even[i] as i32)
            + (HYBRID_LUT4[(b >> 4) as usize] as i32) * (x_odd[i] as i32);
        i += 1;
    }
    total
}

/// Dispatch fast `AVX-512 VPERMB+VNNI` on Zen 5 / AVX-512 hosts, scalar fallback otherwise.
#[inline]
pub fn lut4_dot_fast(wp: &[u8], x_even: &[i8], x_odd: &[i8], sum_x_all: i32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { lut4_dot_avx512_vnni(wp, x_even, x_odd, sum_x_all) };
        }
    }
    let _ = sum_x_all;
    lut4_dot_scalar(wp, x_even, x_odd)
}

#[cfg(target_arch = "x86_64")]
fn has_movdir64b() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        // CPUID leaf 7, subleaf 0, ECX bit 28 = MOVDIR64B (AMD Zen 5 / x86-64 spec).
        let res = std::arch::x86_64::__cpuid_count(7, 0);
        (res.ecx & (1u32 << 28)) != 0
    })
}

/// Copy `n_bytes` (multiple of 64, 64-byte aligned) using Zen 5 `MOVDIR64B` atomic
/// 64-byte non-temporal direct stores when available, or plain copy otherwise.
///
/// # Safety
/// `dst` and `src` must be valid, non-overlapping, 64-byte aligned pointers covering `n_bytes`.
pub unsafe fn movdir64b_copy(dst: *mut u8, src: *const u8, n_bytes: usize) {
    debug_assert_eq!(n_bytes % 64, 0);
    #[cfg(target_arch = "x86_64")]
    {
        if has_movdir64b() && (dst as usize).is_multiple_of(64) && (src as usize).is_multiple_of(64) {
            unsafe {
                let mut off = 0usize;
                while off < n_bytes {
                    core::arch::asm!(
                        "movdir64b {dst}, zmmword ptr [{src}]",
                        dst = in(reg) dst.add(off),
                        src = in(reg) src.add(off),
                        options(nostack, preserves_flags)
                    );
                    off += 64;
                }
                std::arch::x86_64::_mm_sfence();
            }
            return;
        }
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n_bytes) };
}

/// Exact SwiGLU + int8 quantize matching `ferrite_hybrid_moe_lut4_gate_up_v1`.
#[inline]
pub fn swiglu_quant_i8(acc_g: i32, acc_u: i32) -> i8 {
    let g = (acc_g as f32) * 1.0e-5_f32;
    let u = (acc_u as f32) * 1.0e-5_f32;
    let silu = g / (1.0_f32 + (-g).exp());
    let h = silu * u * 64.0_f32;
    h.clamp(-127.0_f32, 127.0_f32).round_ties_even() as i8
}

/// Single-threaded exact CPU evaluation of one 12 MiB 4-bit LUT SwiGLU expert.
pub fn eval_cold_expert_single(expert_bytes: &[u8], x_i8: &[i8; HYBRID_MOE_H]) -> Vec<f32> {
    assert_eq!(expert_bytes.len(), HYBRID_EXPERT_BYTES);
    let mut x_even = [0i8; HYBRID_MOE_H / 2];
    let mut x_odd = [0i8; HYBRID_MOE_H / 2];
    let mut sum_x = 0i32;
    for i in 0..(HYBRID_MOE_H / 2) {
        let a = x_i8[i * 2];
        let b = x_i8[i * 2 + 1];
        x_even[i] = a;
        x_odd[i] = b;
        sum_x += (a as i32) + (b as i32);
    }
    let wg = &expert_bytes[..HYBRID_W_GATE_BYTES];
    let wu = &expert_bytes[HYBRID_W_GATE_BYTES..HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES];
    let wd = &expert_bytes[HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES..];

    let mut mid = [0i8; HYBRID_MOE_I];
    for (r, mslot) in mid.iter_mut().enumerate() {
        let off = r * (HYBRID_MOE_H / 2);
        let ag = lut4_dot_fast(&wg[off..off + HYBRID_MOE_H / 2], &x_even, &x_odd, sum_x);
        let au = lut4_dot_fast(&wu[off..off + HYBRID_MOE_H / 2], &x_even, &x_odd, sum_x);
        *mslot = swiglu_quant_i8(ag, au);
    }

    let mut m_even = [0i8; HYBRID_MOE_I / 2];
    let mut m_odd = [0i8; HYBRID_MOE_I / 2];
    let mut sum_m = 0i32;
    for i in 0..(HYBRID_MOE_I / 2) {
        let a = mid[i * 2];
        let b = mid[i * 2 + 1];
        m_even[i] = a;
        m_odd[i] = b;
        sum_m += (a as i32) + (b as i32);
    }

    let mut y = vec![0.0f32; HYBRID_MOE_H];
    for (r, yslot) in y.iter_mut().enumerate() {
        let off = r * (HYBRID_MOE_I / 2);
        let ad = lut4_dot_fast(&wd[off..off + HYBRID_MOE_I / 2], &m_even, &m_odd, sum_m);
        *yslot = (ad as f32) * 1.0e-5_f32;
    }
    y
}

#[repr(C, align(64))]
struct AlignedScratch {
    x_even: [i8; HYBRID_MOE_H / 2],
    x_odd: [i8; HYBRID_MOE_H / 2],
    mid_i8: [i8; HYBRID_MOE_I],
    m_even: [i8; HYBRID_MOE_I / 2],
    m_odd: [i8; HYBRID_MOE_I / 2],
    y_local: [f32; HYBRID_MOE_H],
}

struct SharedPoolState {
    pool_ptr: *const u8,
    n_experts: usize,
    mb_ptr: *mut HybridMailbox,
    scratch: *mut AlignedScratch,
    sum_x: AtomicU32,
    sum_m: AtomicU32,
    phase_gen: AtomicU32,
    phase_id: AtomicU32,
    cur_expert: AtomicU32,
    done_cnt: AtomicU32,
    stop: AtomicBool,
}

unsafe impl Send for SharedPoolState {}
unsafe impl Sync for SharedPoolState {}

#[cfg(target_os = "linux")]
fn pin_thread_to_core(core_id: usize) {
    let n_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let target_core = core_id % n_cpus;
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(target_core, &mut set);
        libc::pthread_setaffinity_np(
            libc::pthread_self(),
            std::mem::size_of::<libc::cpu_set_t>(),
            &set,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_thread_to_core(_core_id: usize) {}

/// 8-thread CCD0-pinned Zen 5 cold-expert worker pool + coherent doorbell server.
/// Processes cold 12 MiB experts in-place in LPDDR5X with zero syscalls per step.
pub struct Zen5HybridMoeServer {
    state: Arc<SharedPoolState>,
    _scratch_box: Box<AlignedScratch>,
    workers: Vec<JoinHandle<()>>,
    dispatcher: Option<JoinHandle<()>>,
}

impl Zen5HybridMoeServer {
    pub const N_THREADS: usize = 8;

    /// Spawn the 8 CCD0-pinned AVX-512 workers and the coherent doorbell polling dispatcher.
    ///
    /// # Safety
    /// `pool_base` must point to `n_experts * HYBRID_EXPERT_BYTES` bytes valid for the
    /// lifetime of the server, and `mailbox` must point to a coherent GPU-mapped `HybridMailbox`.
    pub unsafe fn start(
        pool_base: *const u8,
        n_experts: usize,
        mailbox: *mut HybridMailbox,
    ) -> Self {
        assert!(n_experts > 0, "Zen5HybridMoeServer requires n_experts > 0");
        assert!(!pool_base.is_null(), "Zen5HybridMoeServer requires non-null pool_base");
        assert!(!mailbox.is_null(), "Zen5HybridMoeServer requires non-null mailbox");
        let mut scratch_box = Box::new(AlignedScratch {
            x_even: [0; HYBRID_MOE_H / 2],
            x_odd: [0; HYBRID_MOE_H / 2],
            mid_i8: [0; HYBRID_MOE_I],
            m_even: [0; HYBRID_MOE_I / 2],
            m_odd: [0; HYBRID_MOE_I / 2],
            y_local: [0.0; HYBRID_MOE_H],
        });
        let scratch_ptr: *mut AlignedScratch = &mut *scratch_box;

        let state = Arc::new(SharedPoolState {
            pool_ptr: pool_base,
            n_experts,
            mb_ptr: mailbox,
            scratch: scratch_ptr,
            sum_x: AtomicU32::new(0),
            sum_m: AtomicU32::new(0),
            phase_gen: AtomicU32::new(0),
            phase_id: AtomicU32::new(0),
            cur_expert: AtomicU32::new(0),
            done_cnt: AtomicU32::new(0),
            stop: AtomicBool::new(false),
        });

        let mut workers = Vec::with_capacity(Self::N_THREADS);
        for tid in 0..Self::N_THREADS {
            let st = Arc::clone(&state);
            workers.push(thread::spawn(move || {
                pin_thread_to_core(tid);
                let mut my_gen = 0u32;
                while !st.stop.load(Ordering::Relaxed) {
                    let g = st.phase_gen.load(Ordering::Acquire);
                    if g == my_gen {
                        std::hint::spin_loop();
                        continue;
                    }
                    my_gen = g;
                    let ph = st.phase_id.load(Ordering::Relaxed);
                    let ex = (st.cur_expert.load(Ordering::Relaxed) as usize) % st.n_experts;
                    let eb = unsafe {
                        std::slice::from_raw_parts(
                            st.pool_ptr.add(ex * HYBRID_EXPERT_BYTES),
                            HYBRID_EXPERT_BYTES,
                        )
                    };
                    let sc = unsafe { &mut *st.scratch };
                    if ph == 1 {
                        let wg = &eb[..HYBRID_W_GATE_BYTES];
                        let wu = &eb[HYBRID_W_GATE_BYTES..HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES];
                        let sum_x = st.sum_x.load(Ordering::Relaxed) as i32;
                        let rows_per = HYBRID_MOE_I / Self::N_THREADS;
                        let r0 = rows_per * tid;
                        let r1 = r0 + rows_per;
                        for r in r0..r1 {
                            let off = r * (HYBRID_MOE_H / 2);
                            let ag = lut4_dot_fast(
                                &wg[off..off + HYBRID_MOE_H / 2],
                                &sc.x_even,
                                &sc.x_odd,
                                sum_x,
                            );
                            let au = lut4_dot_fast(
                                &wu[off..off + HYBRID_MOE_H / 2],
                                &sc.x_even,
                                &sc.x_odd,
                                sum_x,
                            );
                            sc.mid_i8[r] = swiglu_quant_i8(ag, au);
                        }
                    } else if ph == 2 {
                        let wd = &eb[HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES..];
                        let sum_m = st.sum_m.load(Ordering::Relaxed) as i32;
                        let rows_per = HYBRID_MOE_H / Self::N_THREADS;
                        let r0 = rows_per * tid;
                        let r1 = r0 + rows_per;
                        for r in r0..r1 {
                            let off = r * (HYBRID_MOE_I / 2);
                            let ad = lut4_dot_fast(
                                &wd[off..off + HYBRID_MOE_I / 2],
                                &sc.m_even,
                                &sc.m_odd,
                                sum_m,
                            );
                            sc.y_local[r] = (ad as f32) * 1.0e-5_f32;
                        }
                    }
                    st.done_cnt.fetch_add(1, Ordering::Release);
                }
            }));
        }

        let st_disp = Arc::clone(&state);
        let dispatcher = thread::spawn(move || {
            pin_thread_to_core(8); // CCD1 lightweight poller keeps all 8 CCD0 cores pure compute
            let mut last_seq = 0u32;
            while !st_disp.stop.load(Ordering::Relaxed) {
                let mb = unsafe { &mut *st_disp.mb_ptr };
                let seq = mb.req_seq.load(Ordering::Acquire);
                if seq == last_seq {
                    std::hint::spin_loop();
                    continue;
                }
                last_seq = seq;
                let t0 = Instant::now();
                let mode = mb.mode.load(Ordering::Relaxed);
                let ex = mb.expert_idx.load(Ordering::Relaxed);
                let sc = unsafe { &mut *st_disp.scratch };

                if mode == 0 {
                    for i in 0..HYBRID_MOE_H {
                        sc.y_local[i] = mb.x_in[i] as f32;
                    }
                    unsafe {
                        movdir64b_copy(
                            mb.y_out.as_mut_ptr().cast(),
                            sc.y_local.as_ptr().cast(),
                            HYBRID_MOE_H * 4,
                        );
                    }
                } else {
                    let mut sum_x = 0i32;
                    for i in 0..(HYBRID_MOE_H / 2) {
                        let a = mb.x_in[i * 2];
                        let b = mb.x_in[i * 2 + 1];
                        sc.x_even[i] = a;
                        sc.x_odd[i] = b;
                        sum_x += (a as i32) + (b as i32);
                    }
                    st_disp.sum_x.store(sum_x as u32, Ordering::Relaxed);
                    st_disp.cur_expert.store(ex, Ordering::Relaxed);

                    // Phase 1: gate + up + SiLU across 8 CCD0 threads
                    st_disp.done_cnt.store(0, Ordering::Relaxed);
                    st_disp.phase_id.store(1, Ordering::Relaxed);
                    st_disp.phase_gen.fetch_add(1, Ordering::Release);
                    while st_disp.done_cnt.load(Ordering::Acquire) < Self::N_THREADS as u32 {
                        if st_disp.stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if st_disp.stop.load(Ordering::Acquire) {
                        break;
                    }

                    let mut sum_m = 0i32;
                    for i in 0..(HYBRID_MOE_I / 2) {
                        let a = sc.mid_i8[i * 2];
                        let b = sc.mid_i8[i * 2 + 1];
                        sc.m_even[i] = a;
                        sc.m_odd[i] = b;
                        sum_m += (a as i32) + (b as i32);
                    }
                    st_disp.sum_m.store(sum_m as u32, Ordering::Relaxed);

                    // Phase 2: down projection across 8 CCD0 threads
                    st_disp.done_cnt.store(0, Ordering::Relaxed);
                    st_disp.phase_id.store(2, Ordering::Relaxed);
                    st_disp.phase_gen.fetch_add(1, Ordering::Release);
                    while st_disp.done_cnt.load(Ordering::Acquire) < Self::N_THREADS as u32 {
                        if st_disp.stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if st_disp.stop.load(Ordering::Acquire) {
                        break;
                    }

                    unsafe {
                        movdir64b_copy(
                            mb.y_out.as_mut_ptr().cast(),
                            sc.y_local.as_ptr().cast(),
                            HYBRID_MOE_H * 4,
                        );
                    }
                }

                let cpu_us_x10 = (t0.elapsed().as_secs_f64() * 1e7) as u32;
                mb.cpu_us_x10.store(cpu_us_x10, Ordering::Relaxed);
                mb.done_seq.store(seq, Ordering::Release);
            }
        });

        Self {
            state,
            _scratch_box: scratch_box,
            workers,
            dispatcher: Some(dispatcher),
        }
    }
}

impl Drop for Zen5HybridMoeServer {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Some(d) = self.dispatcher.take() {
            let _ = d.join();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_mailbox_matches_hip_abi_layout() {
        assert_eq!(std::mem::align_of::<HybridMailbox>(), 64);
        assert_eq!(std::mem::offset_of!(HybridMailbox, req_seq), 0);
        assert_eq!(std::mem::offset_of!(HybridMailbox, done_seq), 64);
        assert_eq!(std::mem::offset_of!(HybridMailbox, x_in), 128);
        assert_eq!(std::mem::offset_of!(HybridMailbox, y_out), 128 + HYBRID_MOE_H);
        assert_eq!(HYBRID_EXPERT_BYTES, 12 * 1024 * 1024);
    }

    #[test]
    fn avx512_vnni_lut4_dot_matches_scalar_bit_exact() {
        let k_half = HYBRID_MOE_H / 2;
        let mut wp = vec![0u8; k_half];
        let mut xe = vec![0i8; k_half];
        let mut xo = vec![0i8; k_half];
        let mut sum_x = 0i32;
        let mut rng = 0xDEAD_BEEF_CAFE_0003u64;
        for i in 0..k_half {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            wp[i] = (rng >> 32) as u8;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            xe[i] = (((rng >> 40) % 251) as i32 - 125) as i8;
            xo[i] = (((rng >> 48) % 251) as i32 - 125) as i8;
            sum_x += (xe[i] as i32) + (xo[i] as i32);
        }
        let ref_dot = lut4_dot_scalar(&wp, &xe, &xo);
        let fast_dot = lut4_dot_fast(&wp, &xe, &xo, sum_x);
        assert_eq!(fast_dot, ref_dot);
    }

    #[test]
    fn movdir64b_copy_preserves_every_byte() {
        #[repr(C, align(64))]
        struct Buf([u8; 256]);
        let src = Buf(core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11)));
        let mut dst = Buf([0u8; 256]);
        unsafe { movdir64b_copy(dst.0.as_mut_ptr(), src.0.as_ptr(), 256) };
        assert_eq!(dst.0, src.0);
    }

    #[test]
    fn zen5_server_mailbox_roundtrip_matches_single_and_shuts_down_cleanly() {
        let mut pool = vec![0u8; HYBRID_EXPERT_BYTES];
        let mut rng = 0x5151_2026_1225_0003u64;
        for b in &mut pool {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 32) as u8;
        }
        let mut mb = Box::new(HybridMailbox {
            req_seq: AtomicU32::new(0),
            expert_idx: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            stop_flag: AtomicU32::new(0),
            _pad0: [0; 12],
            done_seq: AtomicU32::new(0),
            cpu_us_x10: AtomicU32::new(0),
            _pad1: [0; 14],
            x_in: [0; HYBRID_MOE_H],
            y_out: [0.0; HYBRID_MOE_H],
        });
        for slot in &mut mb.x_in {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = (((rng >> 40) % 241) as i32 - 120) as i8;
        }
        let ref_y = eval_cold_expert_single(&pool, &mb.x_in);
        let mb_ptr: *mut HybridMailbox = &mut *mb;

        let server = unsafe { Zen5HybridMoeServer::start(pool.as_ptr(), 1, mb_ptr) };

        // Mode 0: echo roundtrip
        unsafe {
            (*mb_ptr).mode.store(0, Ordering::Relaxed);
            (*mb_ptr).req_seq.store(1, Ordering::Release);
            let t0 = Instant::now();
            while (*mb_ptr).done_seq.load(Ordering::Acquire) < 1 {
                assert!(t0.elapsed().as_secs() < 5, "echo roundtrip timeout");
                std::hint::spin_loop();
            }
            for i in 0..HYBRID_MOE_H {
                assert_eq!((*mb_ptr).y_out[i], (*mb_ptr).x_in[i] as f32);
            }

            // Mode 1: full 12 MiB SwiGLU roundtrip
            (*mb_ptr).expert_idx.store(0, Ordering::Relaxed);
            (*mb_ptr).mode.store(1, Ordering::Relaxed);
            (*mb_ptr).req_seq.store(2, Ordering::Release);
            let t1 = Instant::now();
            while (*mb_ptr).done_seq.load(Ordering::Acquire) < 2 {
                assert!(t1.elapsed().as_secs() < 5, "SwiGLU roundtrip timeout");
                std::hint::spin_loop();
            }
            for (i, &expected) in ref_y.iter().enumerate() {
                assert_eq!((*mb_ptr).y_out[i], expected, "mismatch at dim {i}");
            }
        }
        drop(server);

        // Rapid start + concurrent request + immediate drop must never deadlock.
        for iter in 0..3u32 {
            let mb_rapid = Box::new(HybridMailbox {
                req_seq: AtomicU32::new(0),
                expert_idx: AtomicU32::new(0),
                mode: AtomicU32::new(1),
                stop_flag: AtomicU32::new(0),
                _pad0: [0; 12],
                done_seq: AtomicU32::new(0),
                cpu_us_x10: AtomicU32::new(0),
                _pad1: [0; 14],
                x_in: [7; HYBRID_MOE_H],
                y_out: [0.0; HYBRID_MOE_H],
            });
            let p = Box::into_raw(mb_rapid);
            let srv = unsafe { Zen5HybridMoeServer::start(pool.as_ptr(), 1, p) };
            unsafe { (*p).req_seq.store(iter + 1, Ordering::Release) };
            drop(srv);
            unsafe { drop(Box::from_raw(p)) };
        }
    }

    #[test]
    fn zero_padded_2048_hidden_matches_scalar_reference() {
        let mut expert = vec![0u8; HYBRID_EXPERT_BYTES];
        let mut rng = 0x2048_2026_1225_0003u64;
        for b in &mut expert {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 32) as u8;
        }
        let mut x_2048 = [0i8; HYBRID_MOE_H];
        for v in &mut x_2048[..2048] {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((rng >> 40) % 241) as i32 - 120) as i8;
        }
        let y_fast = eval_cold_expert_single(&expert, &x_2048);
        // Verify scalar LUT dot over the first 2048 dims matches fast AVX-512 over full 4096 zero-padded x.
        let gate_row0 = &expert[..HYBRID_MOE_H / 2];
        let mut x_even = [0i8; HYBRID_MOE_H / 2];
        let mut x_odd = [0i8; HYBRID_MOE_H / 2];
        let mut sum_x_all = 0i32;
        for b in 0..(HYBRID_MOE_H / 2) {
            x_even[b] = x_2048[b * 2];
            x_odd[b] = x_2048[b * 2 + 1];
            sum_x_all += (x_even[b] as i32) + (x_odd[b] as i32);
        }
        assert_eq!(
            lut4_dot_fast(gate_row0, &x_even, &x_odd, sum_x_all),
            lut4_dot_scalar(&gate_row0[..1024], &x_even[..1024], &x_odd[..1024])
        );
        assert!(y_fast[..2048].iter().any(|&v| v != 0.0));
    }
}
