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

/// Compile-time 64-byte shifted LUT (`HYBRID_LUT4[i & 15] + 128`) for 512-bit `vpermb`+`vpdpbusd`.
#[cfg(target_arch = "x86_64")]
const HYBRID_LUT4_U8X64: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        out[i] = (HYBRID_LUT4[i & 15] as i32 + 128) as u8;
        i += 1;
    }
    out
};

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
    let mut lanes = [0i32; 16];
    let k_half = wp.len();
    let mut i = 0usize;
    unsafe {
        let v_lut = _mm512_loadu_si512(HYBRID_LUT4_U8X64.as_ptr().cast());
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

/// Fused 2-row `AVX-512 VPERMB+VNNI` LUT4 dot product (computes `w_gate[r]` & `w_up[r]`
/// simultaneously, halving `x_even`/`x_odd` L1 loads and streaming with L1/L2 prefetch).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
unsafe fn lut4_dot2_avx512_vnni(
    w0: &[u8],
    w1: &[u8],
    x_even: &[i8],
    x_odd: &[i8],
    sum_x_all: i32,
) -> (i32, i32) {
    use std::arch::x86_64::*;
    let k_half = w0.len();
    debug_assert_eq!(w1.len(), k_half);
    let mut l0 = [0i32; 16];
    let mut l1 = [0i32; 16];
    let mut i = 0usize;
    unsafe {
        let v_lut = _mm512_loadu_si512(HYBRID_LUT4_U8X64.as_ptr().cast());
        let v_mask0f = _mm512_set1_epi8(0x0F);
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let pe = x_even.as_ptr();
        let po = x_odd.as_ptr();
        while i + 64 <= k_half {
            if i + 256 < k_half {
                _mm_prefetch(p0.add(i + 256).cast(), _MM_HINT_T0);
                _mm_prefetch(p1.add(i + 256).cast(), _MM_HINT_T0);
            }
            let xe = _mm512_loadu_si512(pe.add(i).cast());
            let xo = _mm512_loadu_si512(po.add(i).cast());

            let pk0 = _mm512_loadu_si512(p0.add(i).cast());
            let lo0 = _mm512_permutexvar_epi8(_mm512_and_si512(pk0, v_mask0f), v_lut);
            let hi0 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk0, 4), v_mask0f), v_lut);
            a0 = _mm512_dpbusd_epi32(a0, lo0, xe);
            a0 = _mm512_dpbusd_epi32(a0, hi0, xo);

            let pk1 = _mm512_loadu_si512(p1.add(i).cast());
            let lo1 = _mm512_permutexvar_epi8(_mm512_and_si512(pk1, v_mask0f), v_lut);
            let hi1 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk1, 4), v_mask0f), v_lut);
            a1 = _mm512_dpbusd_epi32(a1, lo1, xe);
            a1 = _mm512_dpbusd_epi32(a1, hi1, xo);
            i += 64;
        }
        _mm512_storeu_si512(l0.as_mut_ptr().cast(), a0);
        _mm512_storeu_si512(l1.as_mut_ptr().cast(), a1);
    }
    let bias = 128 * sum_x_all;
    let mut t0: i32 = l0.iter().sum::<i32>() - bias;
    let mut t1: i32 = l1.iter().sum::<i32>() - bias;
    while i < k_half {
        let xe_i = x_even[i] as i32;
        let xo_i = x_odd[i] as i32;
        let b0 = w0[i];
        let b1 = w1[i];
        t0 += (HYBRID_LUT4[(b0 & 0x0F) as usize] as i32) * xe_i
            + (HYBRID_LUT4[(b0 >> 4) as usize] as i32) * xo_i;
        t1 += (HYBRID_LUT4[(b1 & 0x0F) as usize] as i32) * xe_i
            + (HYBRID_LUT4[(b1 >> 4) as usize] as i32) * xo_i;
        i += 1;
    }
    (t0, t1)
}

/// Fused 4-row `AVX-512 VPERMB+VNNI` LUT4 dot product (computes 4 `w_down` rows
/// simultaneously, cutting activation loads 4x and saturating Zen 5 dual-CCD LPDDR5X).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
unsafe fn lut4_dot4_avx512_vnni(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    x_even: &[i8],
    x_odd: &[i8],
    sum_x_all: i32,
) -> [i32; 4] {
    use std::arch::x86_64::*;
    let k_half = w0.len();
    let mut l0 = [0i32; 16];
    let mut l1 = [0i32; 16];
    let mut l2 = [0i32; 16];
    let mut l3 = [0i32; 16];
    let mut i = 0usize;
    unsafe {
        let v_lut = _mm512_loadu_si512(HYBRID_LUT4_U8X64.as_ptr().cast());
        let v_mask0f = _mm512_set1_epi8(0x0F);
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let pe = x_even.as_ptr();
        let po = x_odd.as_ptr();
        while i + 64 <= k_half {
            if i + 256 < k_half {
                _mm_prefetch(p0.add(i + 256).cast(), _MM_HINT_T0);
                _mm_prefetch(p1.add(i + 256).cast(), _MM_HINT_T0);
                _mm_prefetch(p2.add(i + 256).cast(), _MM_HINT_T0);
                _mm_prefetch(p3.add(i + 256).cast(), _MM_HINT_T0);
            }
            let xe = _mm512_loadu_si512(pe.add(i).cast());
            let xo = _mm512_loadu_si512(po.add(i).cast());

            let pk0 = _mm512_loadu_si512(p0.add(i).cast());
            a0 = _mm512_dpbusd_epi32(a0, _mm512_permutexvar_epi8(_mm512_and_si512(pk0, v_mask0f), v_lut), xe);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk0, 4), v_mask0f), v_lut), xo);

            let pk1 = _mm512_loadu_si512(p1.add(i).cast());
            a1 = _mm512_dpbusd_epi32(a1, _mm512_permutexvar_epi8(_mm512_and_si512(pk1, v_mask0f), v_lut), xe);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk1, 4), v_mask0f), v_lut), xo);

            let pk2 = _mm512_loadu_si512(p2.add(i).cast());
            a2 = _mm512_dpbusd_epi32(a2, _mm512_permutexvar_epi8(_mm512_and_si512(pk2, v_mask0f), v_lut), xe);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk2, 4), v_mask0f), v_lut), xo);

            let pk3 = _mm512_loadu_si512(p3.add(i).cast());
            a3 = _mm512_dpbusd_epi32(a3, _mm512_permutexvar_epi8(_mm512_and_si512(pk3, v_mask0f), v_lut), xe);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk3, 4), v_mask0f), v_lut), xo);
            i += 64;
        }
        _mm512_storeu_si512(l0.as_mut_ptr().cast(), a0);
        _mm512_storeu_si512(l1.as_mut_ptr().cast(), a1);
        _mm512_storeu_si512(l2.as_mut_ptr().cast(), a2);
        _mm512_storeu_si512(l3.as_mut_ptr().cast(), a3);
    }
    let bias = 128 * sum_x_all;
    let mut out = [
        l0.iter().sum::<i32>() - bias,
        l1.iter().sum::<i32>() - bias,
        l2.iter().sum::<i32>() - bias,
        l3.iter().sum::<i32>() - bias,
    ];
    while i < k_half {
        let xe_i = x_even[i] as i32;
        let xo_i = x_odd[i] as i32;
        for (slot, w) in out.iter_mut().zip([w0, w1, w2, w3]) {
            let b = w[i];
            *slot += (HYBRID_LUT4[(b & 0x0F) as usize] as i32) * xe_i
                + (HYBRID_LUT4[(b >> 4) as usize] as i32) * xo_i;
        }
        i += 1;
    }
    out
}

#[inline]
fn has_avx512_vnni_cached() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dispatch fast `AVX-512 VPERMB+VNNI` on Zen 5 / AVX-512 hosts, scalar fallback otherwise.
#[inline]
pub fn lut4_dot_fast(wp: &[u8], x_even: &[i8], x_odd: &[i8], sum_x_all: i32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_cached() {
        return unsafe { lut4_dot_avx512_vnni(wp, x_even, x_odd, sum_x_all) };
    }
    let _ = sum_x_all;
    lut4_dot_scalar(wp, x_even, x_odd)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_gate_up_range(
    wg: &[u8],
    wu: &[u8],
    x_even: &[i8],
    x_odd: &[i8],
    sum_x: i32,
    mid_dst: *mut i8,
    r0: usize,
    r1: usize,
    use_avx512: bool,
) {
    let stride = HYBRID_MOE_H / 2;
    for r in r0..r1 {
        let off = r * stride;
        let (ag, au) = {
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe {
                    lut4_dot2_avx512_vnni(
                        &wg[off..off + stride],
                        &wu[off..off + stride],
                        x_even,
                        x_odd,
                        sum_x,
                    )
                }
            } else {
                (
                    lut4_dot_scalar(&wg[off..off + stride], x_even, x_odd),
                    lut4_dot_scalar(&wu[off..off + stride], x_even, x_odd),
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (sum_x, use_avx512);
                (
                    lut4_dot_scalar(&wg[off..off + stride], x_even, x_odd),
                    lut4_dot_scalar(&wu[off..off + stride], x_even, x_odd),
                )
            }
        };
        unsafe { mid_dst.add(r).write(swiglu_quant_i8(ag, au)) };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_down_range(
    wd: &[u8],
    m_even: &[i8],
    m_odd: &[i8],
    sum_m: i32,
    y_dst: *mut f32,
    r0: usize,
    r1: usize,
    use_avx512: bool,
) {
    let stride = HYBRID_MOE_I / 2;
    let mut r = r0;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        while r + 4 <= r1 {
            let o0 = r * stride;
            let o1 = (r + 1) * stride;
            let o2 = (r + 2) * stride;
            let o3 = (r + 3) * stride;
            let d = unsafe {
                lut4_dot4_avx512_vnni(
                    &wd[o0..o0 + stride],
                    &wd[o1..o1 + stride],
                    &wd[o2..o2 + stride],
                    &wd[o3..o3 + stride],
                    m_even,
                    m_odd,
                    sum_m,
                )
            };
            unsafe {
                y_dst.add(r).write((d[0] as f32) * 1.0e-5_f32);
                y_dst.add(r + 1).write((d[1] as f32) * 1.0e-5_f32);
                y_dst.add(r + 2).write((d[2] as f32) * 1.0e-5_f32);
                y_dst.add(r + 3).write((d[3] as f32) * 1.0e-5_f32);
            }
            r += 4;
        }
    }
    let _ = (sum_m, use_avx512);
    while r < r1 {
        let off = r * stride;
        let ad = lut4_dot_fast(&wd[off..off + stride], m_even, m_odd, sum_m);
        unsafe { y_dst.add(r).write((ad as f32) * 1.0e-5_f32) };
        r += 1;
    }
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

/// 16-core dual-CCD (CCD0 + CCD1) Zen 5 cold-expert worker pool + coherent doorbell server.
/// Uses ALL 16 physical Zen 5 cores (both 32 MiB L3s + both GMI3 LPDDR5X links) with
/// Thread 0 serving as both doorbell poller and Slice-0 compute worker (0 wasted cores)
/// and raw disjoint pointer writes (zero `&mut` aliasing UB).
pub struct Zen5HybridMoeServer {
    state: Arc<SharedPoolState>,
    _scratch_box: Box<AlignedScratch>,
    workers: Vec<JoinHandle<()>>,
    dispatcher: Option<JoinHandle<()>>,
}

impl Zen5HybridMoeServer {
    /// Total active compute slices across both Zen 5 CCDs (16 physical cores on Strix Halo).
    pub const N_THREADS: usize = 16;

    /// Spawn 15 worker threads (physical cores `1..15`) plus the core-0 poller/worker-0
    /// thread so all 16 physical Zen 5 cores drive both GMI3 LPDDR5X channels simultaneously.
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

        let use_avx512 = has_avx512_vnni_cached();
        let n_workers = Self::N_THREADS - 1; // tid 1..15; dispatcher executes slice 0 on core 0!
        let mut workers = Vec::with_capacity(n_workers);
        for tid in 1..Self::N_THREADS {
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
                    if ph == 1 {
                        let wg = &eb[..HYBRID_W_GATE_BYTES];
                        let wu = &eb[HYBRID_W_GATE_BYTES..HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES];
                        let sum_x = st.sum_x.load(Ordering::Relaxed) as i32;
                        let rows_per = HYBRID_MOE_I / Self::N_THREADS;
                        let r0 = rows_per * tid;
                        let r1 = r0 + rows_per;
                        let (x_even, x_odd, mid_ptr) = unsafe {
                            let sp = st.scratch;
                            (
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).x_even).cast::<i8>(),
                                    HYBRID_MOE_H / 2,
                                ),
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).x_odd).cast::<i8>(),
                                    HYBRID_MOE_H / 2,
                                ),
                                std::ptr::addr_of_mut!((*sp).mid_i8).cast::<i8>(),
                            )
                        };
                        eval_gate_up_range(wg, wu, x_even, x_odd, sum_x, mid_ptr, r0, r1, use_avx512);
                    } else if ph == 2 {
                        let wd = &eb[HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES..];
                        let sum_m = st.sum_m.load(Ordering::Relaxed) as i32;
                        let rows_per = HYBRID_MOE_H / Self::N_THREADS;
                        let r0 = rows_per * tid;
                        let r1 = r0 + rows_per;
                        let (m_even, m_odd, y_ptr) = unsafe {
                            let sp = st.scratch;
                            (
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).m_even).cast::<i8>(),
                                    HYBRID_MOE_I / 2,
                                ),
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).m_odd).cast::<i8>(),
                                    HYBRID_MOE_I / 2,
                                ),
                                std::ptr::addr_of_mut!((*sp).y_local).cast::<f32>(),
                            )
                        };
                        eval_down_range(wd, m_even, m_odd, sum_m, y_ptr, r0, r1, use_avx512);
                    }
                    st.done_cnt.fetch_add(1, Ordering::Release);
                }
            }));
        }

        let st_disp = Arc::clone(&state);
        let dispatcher = thread::spawn(move || {
            pin_thread_to_core(0); // Core 0 polls doorbell AND executes slice 0 (all 16 cores compute!)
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
                let ex = (mb.expert_idx.load(Ordering::Relaxed) as usize) % st_disp.n_experts;
                let sp = st_disp.scratch;

                if mode == 0 {
                    unsafe {
                        let y_ptr = std::ptr::addr_of_mut!((*sp).y_local).cast::<f32>();
                        for (i, &xv) in mb.x_in.iter().enumerate() {
                            y_ptr.add(i).write(xv as f32);
                        }
                        movdir64b_copy(
                            mb.y_out.as_mut_ptr().cast(),
                            y_ptr.cast(),
                            HYBRID_MOE_H * 4,
                        );
                    }
                } else {
                    let mut sum_x = 0i32;
                    unsafe {
                        let xe_ptr = std::ptr::addr_of_mut!((*sp).x_even).cast::<i8>();
                        let xo_ptr = std::ptr::addr_of_mut!((*sp).x_odd).cast::<i8>();
                        for i in 0..(HYBRID_MOE_H / 2) {
                            let a = mb.x_in[i * 2];
                            let b = mb.x_in[i * 2 + 1];
                            xe_ptr.add(i).write(a);
                            xo_ptr.add(i).write(b);
                            sum_x += (a as i32) + (b as i32);
                        }
                    }
                    st_disp.sum_x.store(sum_x as u32, Ordering::Relaxed);
                    st_disp.cur_expert.store(ex as u32, Ordering::Relaxed);

                    let eb = unsafe {
                        std::slice::from_raw_parts(
                            st_disp.pool_ptr.add(ex * HYBRID_EXPERT_BYTES),
                            HYBRID_EXPERT_BYTES,
                        )
                    };

                    // Phase 1: wake 15 workers AND immediately compute slice 0 on core 0!
                    st_disp.done_cnt.store(0, Ordering::Relaxed);
                    st_disp.phase_id.store(1, Ordering::Relaxed);
                    st_disp.phase_gen.fetch_add(1, Ordering::Release);
                    {
                        let wg = &eb[..HYBRID_W_GATE_BYTES];
                        let wu = &eb[HYBRID_W_GATE_BYTES..HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES];
                        let rows_per = HYBRID_MOE_I / Self::N_THREADS;
                        let (x_even, x_odd, mid_ptr) = unsafe {
                            (
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).x_even).cast::<i8>(),
                                    HYBRID_MOE_H / 2,
                                ),
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).x_odd).cast::<i8>(),
                                    HYBRID_MOE_H / 2,
                                ),
                                std::ptr::addr_of_mut!((*sp).mid_i8).cast::<i8>(),
                            )
                        };
                        eval_gate_up_range(wg, wu, x_even, x_odd, sum_x, mid_ptr, 0, rows_per, use_avx512);
                    }
                    while st_disp.done_cnt.load(Ordering::Acquire) < n_workers as u32 {
                        if st_disp.stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if st_disp.stop.load(Ordering::Acquire) {
                        break;
                    }

                    let mut sum_m = 0i32;
                    unsafe {
                        let mid_ptr = std::ptr::addr_of!((*sp).mid_i8).cast::<i8>();
                        let me_ptr = std::ptr::addr_of_mut!((*sp).m_even).cast::<i8>();
                        let mo_ptr = std::ptr::addr_of_mut!((*sp).m_odd).cast::<i8>();
                        for i in 0..(HYBRID_MOE_I / 2) {
                            let a = mid_ptr.add(i * 2).read();
                            let b = mid_ptr.add(i * 2 + 1).read();
                            me_ptr.add(i).write(a);
                            mo_ptr.add(i).write(b);
                            sum_m += (a as i32) + (b as i32);
                        }
                    }
                    st_disp.sum_m.store(sum_m as u32, Ordering::Relaxed);

                    // Phase 2: wake 15 workers AND immediately compute slice 0 of w_down!
                    st_disp.done_cnt.store(0, Ordering::Relaxed);
                    st_disp.phase_id.store(2, Ordering::Relaxed);
                    st_disp.phase_gen.fetch_add(1, Ordering::Release);
                    {
                        let wd = &eb[HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES..];
                        let rows_per = HYBRID_MOE_H / Self::N_THREADS;
                        let (m_even, m_odd, y_ptr) = unsafe {
                            (
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).m_even).cast::<i8>(),
                                    HYBRID_MOE_I / 2,
                                ),
                                std::slice::from_raw_parts(
                                    std::ptr::addr_of!((*sp).m_odd).cast::<i8>(),
                                    HYBRID_MOE_I / 2,
                                ),
                                std::ptr::addr_of_mut!((*sp).y_local).cast::<f32>(),
                            )
                        };
                        eval_down_range(wd, m_even, m_odd, sum_m, y_ptr, 0, rows_per, use_avx512);
                    }
                    while st_disp.done_cnt.load(Ordering::Acquire) < n_workers as u32 {
                        if st_disp.stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if st_disp.stop.load(Ordering::Acquire) {
                        break;
                    }

                    unsafe {
                        let y_ptr = std::ptr::addr_of!((*sp).y_local).cast::<u8>();
                        movdir64b_copy(
                            mb.y_out.as_mut_ptr().cast(),
                            y_ptr,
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

    #[test]
    fn property_16core_fused_avx512_matches_scalar_across_random_shapes_and_extremes() {
        let mut rng = 0x5EED_F00D_16C0_2026u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 56) as u8
        };
        let use_avx = has_avx512_vnni_cached();
        // Property test: 64 randomized rows of gate+up & 4-row down (including extreme +/-127).
        for trial in 0..8usize {
            let mut wg = vec![0u8; 8 * (HYBRID_MOE_H / 2)];
            let mut wu = vec![0u8; 8 * (HYBRID_MOE_H / 2)];
            let mut wd = vec![0u8; 8 * (HYBRID_MOE_I / 2)];
            for b in wg.iter_mut().chain(wu.iter_mut()).chain(wd.iter_mut()) {
                *b = next_u8();
            }
            let mut xe = [0i8; HYBRID_MOE_H / 2];
            let mut xo = [0i8; HYBRID_MOE_H / 2];
            let mut sum_x = 0i32;
            for i in 0..(HYBRID_MOE_H / 2) {
                let (a, b) = if trial == 0 {
                    (127i8, -127i8)
                } else if trial == 1 {
                    (-127i8, -127i8)
                } else {
                    (((next_u8() % 255) as i16 - 127) as i8, ((next_u8() % 255) as i16 - 127) as i8)
                };
                xe[i] = a;
                xo[i] = b;
                sum_x += (a as i32) + (b as i32);
            }
            let mut mid = [0i8; 8];
            eval_gate_up_range(&wg, &wu, &xe, &xo, sum_x, mid.as_mut_ptr(), 0, 8, use_avx);
            for (r, &got) in mid.iter().enumerate() {
                let off = r * (HYBRID_MOE_H / 2);
                let ag = lut4_dot_scalar(&wg[off..off + HYBRID_MOE_H / 2], &xe, &xo);
                let au = lut4_dot_scalar(&wu[off..off + HYBRID_MOE_H / 2], &xe, &xo);
                assert_eq!(got, swiglu_quant_i8(ag, au), "trial={trial} gate_up row={r}");
            }

            let mut me = [0i8; HYBRID_MOE_I / 2];
            let mut mo = [0i8; HYBRID_MOE_I / 2];
            let mut sum_m = 0i32;
            for i in 0..(HYBRID_MOE_I / 2) {
                let a = ((next_u8() % 255) as i16 - 127) as i8;
                let b = ((next_u8() % 255) as i16 - 127) as i8;
                me[i] = a;
                mo[i] = b;
                sum_m += (a as i32) + (b as i32);
            }
            let mut y_got = [0.0f32; 8];
            eval_down_range(&wd, &me, &mo, sum_m, y_got.as_mut_ptr(), 0, 8, use_avx);
            for (r, &got) in y_got.iter().enumerate() {
                let off = r * (HYBRID_MOE_I / 2);
                let ad = lut4_dot_scalar(&wd[off..off + HYBRID_MOE_I / 2], &me, &mo);
                assert_eq!(got, (ad as f32) * 1.0e-5_f32, "trial={trial} down row={r}");
            }
        }
    }
}
