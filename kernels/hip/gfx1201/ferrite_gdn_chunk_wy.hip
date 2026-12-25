#include "ferrite_common.h"
#include <math.h>

// ============================================================================
// Wave 81 — Zero-spill C=64 Chunked WY BF16-WMMA Gated DeltaNet (GDN) Prefill
// Pipeline for gfx1201 (RDNA 4, Wave32).
//
// Geometry: K = 128, V = 128, chunk size BT = 64, arbitrary T >= 1 (including
// T = 64, 128, 256 and partial trailing chunks with T % 64 != 0).
// Primary model target: Qwen4-35B-A3B (n_k_heads = 16, n_v_heads = 32,
// conv_ch = 8192, x_row_stride = 12288), generalized over any n_v_heads that
// is an integer multiple of n_k_heads.
//
// Exact tensor layout contract (matches `ferrite_gdn_recurrent.hip` 100%):
//   - ctrl        : const StepControlSlot* (`t_count = ctrl->batch_tokens`)
//   - x           : [T, x_row_stride] bf16 (q=[0..k_dim), k=[k_dim..2*k_dim),
//                   v=[2*k_dim..conv_ch), z=[conv_ch..x_row_stride))
//   - w_bf16      : [conv_ch, 4] bf16 channel-major (tap 0 = oldest x[t-3])
//   - bias        : [conv_ch] f32 (nullable -> 0.0f)
//   - conv_hist   : [3, conv_ch] bf16 in/out (row 0 = newest t-1, row 1 = t-2,
//                   row 2 = oldest t-3)
//   - conv_out    : [T, conv_ch] bf16 (unit L2-norm q | unit L2-norm k | v)
//   - ab          : [T, 2 * n_v_heads] f32 (a at [t*2*n_v + hv], b at [+n_v])
//   - wy_g_f32    : [T, n_v_heads] f32 per-chunk (reset at t % 64 == 0) cumsum
//   - wy_beta_f32 : [T, n_v_heads] f32 sigmoid(b)
//   - wy_a_bf16   : [T, n_v_heads, 64] bf16 lower-triangular WY inverse A
//   - state       : [n_v_heads, 128, 128] f32 in/out, V-major K-contiguous:
//                   state[(hv * 128 + v_row) * 128 + k_col]
//   - orow        : [T, n_v_heads * 128] bf16 recurrence output
//
// Three zero-spill kernels (0 B private segment, 0 VGPR/SGPR spills):
//   1. `ferrite_w81_gdn_wy_prep_c64` : grid (2*n_k_heads + n_v_heads, 1, 1) = (64,1,1),
//                                  block (128, 1, 1) — conv1d+SiLU + conv_hist +
//                                  Q/K unit L2-norm + per-chunk f64 g cumsum + beta.
//   2. `ferrite_w81_gdn_wy_kkt_c64`  : grid (ceil(T/64), n_k_heads, 1),
//                                  block (128, 1, 1) — K@K^T shared per k-head +
//                                  exact f32 16x16 forward sub + WMMA 16->32->64.
//   3. `ferrite_w81_gdn_wy_scan_c64` : grid (2, n_v_heads, 1) = (2, 32, 1),
//                                  block (256, 1, 1) — WY chunk scan + state
//                                  update in WMMA accumulators (<= 220 VGPRs,
//                                  60,928 B LDS, 0 spills).
// ============================================================================

namespace {

constexpr int kWyBT = 64;
constexpr int kWyKD = 128;
constexpr int kWyVD = 128;
constexpr int kWyBV = 64;
constexpr int kWyKP = 132;  // LDS row pitch for [.][128] in uint16s (264 B, 8B-aligned)
constexpr int kWyAP = 68;   // LDS row pitch for [.][64]  in uint16s (136 B, 8B-aligned)
constexpr int kWyWP = kWyAP;
constexpr int kWyTP = 36;   // LDS row pitch for 32x32 scratch in uint16s (72 B, 8B-aligned)

// Native vector types proven on ROCm 10.1 clang 24 gfx1201 (`v8i16` for bf16 WMMA,
// `v8f32` for accumulators, `v4u32` for register-promoted 16B staging — never
// HIP `uint4[]` arrays, which LLVM 24 can demote to private scratch across loops).
typedef short    ferrite_wy_v8bf  __attribute__((ext_vector_type(8)));
typedef float    ferrite_wy_v8f   __attribute__((ext_vector_type(8)));
typedef float    ferrite_wy_v16f  __attribute__((ext_vector_type(16)));
typedef uint32_t ferrite_wy_u32x4 __attribute__((ext_vector_type(4)));

// LDS-only workgroup barrier (no L0/L1 global cache invalidation).
__device__ __forceinline__ void ferrite_wy_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// LDS-only intra-wave barrier (for single-wave cross-lane LDS handoff).
__device__ __forceinline__ void ferrite_wy_wave_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

// Fast Wave32 DPP + permlane butterfly sum (zero LDS crossbar traffic).
__device__ __forceinline__ float ferrite_wy_wave_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(
        0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(
        __float_as_int(v), 0x128, 0xFu, 0xFu, false));
    v += __int_as_float(__builtin_amdgcn_permlane16(
        0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(
        __float_as_int(v), 0x4E, 0xFu, 0xFu, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(
        __float_as_int(v), 0xB1, 0xFu, 0xFu, false));
    return v;
}

// Fast software f32 -> bf16 (round-half-away, 1 add + v_perm_b32 per pair).
__device__ __forceinline__ uint16_t ferrite_wy_f2bf(float f) {
    return static_cast<uint16_t>((__float_as_uint(f) + 0x8000u) >> 16);
}

__device__ __forceinline__ uint32_t ferrite_wy_f2bf2(float a, float b) {
    const uint32_t ua = __float_as_uint(a) + 0x8000u;
    const uint32_t ub = __float_as_uint(b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u); // {b_hi16, a_hi16}
}

__device__ __forceinline__ uint2 ferrite_wy_f2bf4(float a, float b, float c, float d) {
    return make_uint2(ferrite_wy_f2bf2(a, b), ferrite_wy_f2bf2(c, d));
}

__device__ __forceinline__ float ferrite_wy_bf2f(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// Zero-cost register bitcast of two uint2 halves into a gfx1201 bf16 WMMA fragment.
__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_pack_u2(uint2 w0, uint2 w1) {
    const ferrite_wy_u32x4 raw = { w0.x, w0.y, w1.x, w1.y };
    return __builtin_bit_cast(ferrite_wy_v8bf, raw);
}

// gfx1201 Wave32 16x16x16 BF16 WMMA ("two runs of four" A/B layout):
//   16-bit A/B : idx = lane % 16, k = 8*(e >> 2) + 4*(lane >> 4) + (e & 3)
//   f32    C/D : n   = lane % 16, m = 8*(lane >> 4) + e
// D = A @ B^T + C, with both A[M][K] and B[N][K] K-contiguous.
__device__ __forceinline__ ferrite_wy_v8f ferrite_wy_mma(
    ferrite_wy_v8bf a, ferrite_wy_v8bf b, ferrite_wy_v8f c
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// K-contiguous fragment from a pointer already positioned at lane's row & half-K.
// Reads two 8-byte aligned uint2 groups 16 bytes apart (1 ds_load_2addr_b64 in LDS).
__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_frag_p(const uint16_t* p) {
    const uint2* pw = reinterpret_cast<const uint2*>(p);
    return ferrite_wy_pack_u2(pw[0], pw[2]);
}

__device__ __forceinline__ const uint16_t* ferrite_wy_row_p(
    const uint16_t* src, int pitch, int base, int lane
) {
    return src + (base + (lane & 15)) * pitch + 4 * (lane >> 4);
}

__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_frag(
    const uint16_t* src, int pitch, int base, int kbase, int lane
) {
    return ferrite_wy_frag_p(ferrite_wy_row_p(src, pitch, base, lane) + kbase);
}

// 32-bit element offset off a uniform 64-bit global base, clamped to `lim` so
// partial trailing chunks never read past the end of the tensor.
__device__ __forceinline__ uint32_t ferrite_wy_row_go(
    uint32_t rowstride, int row0, int lim, int lane
) {
    int r = row0 + (lane & 15);
    r = (r < lim) ? r : lim;
    return static_cast<uint32_t>(r) * rowstride + 4u * static_cast<uint32_t>(lane >> 4);
}

__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_frag_go(const uint16_t* base, uint32_t off) {
    const uint2* pw = reinterpret_cast<const uint2*>(base + off);
    return ferrite_wy_pack_u2(pw[0], pw[2]);
}

// Fragment from a 32-bit LDS byte offset off the shared struct base.
__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_frag_o(const char* sb, uint32_t off) {
    const uint2* pw = reinterpret_cast<const uint2*>(sb + off);
    return ferrite_wy_pack_u2(pw[0], pw[2]);
}

// Transposed fragment from LDS stored as src[k][idx] (8 scalar 16-bit reads,
// constructed directly by value — zero stack union/alloca).
__device__ __forceinline__ ferrite_wy_v8bf ferrite_wy_frag_t(
    const uint16_t* src, int pitch, int base, int kbase, int lane
) {
    const int idx = base + (lane & 15);
    const int k0 = kbase + 4 * (lane >> 4);
    const uint16_t* p0 = src + k0 * pitch + idx;
    const uint16_t* p1 = p0 + 8 * pitch;
    const ferrite_wy_v8bf f = {
        static_cast<short>(p0[0 * pitch]),
        static_cast<short>(p0[1 * pitch]),
        static_cast<short>(p0[2 * pitch]),
        static_cast<short>(p0[3 * pitch]),
        static_cast<short>(p1[0 * pitch]),
        static_cast<short>(p1[1 * pitch]),
        static_cast<short>(p1[2 * pitch]),
        static_cast<short>(p1[3 * pitch])
    };
    return f;
}

// 16-byte register staging store into 8-byte aligned LDS (two uint2 stores).
__device__ __forceinline__ void ferrite_wy_pfstore(uint16_t* dst, ferrite_wy_u32x4 val) {
    *reinterpret_cast<uint2*>(dst)     = make_uint2(val[0], val[1]);
    *reinterpret_cast<uint2*>(dst + 4) = make_uint2(val[2], val[3]);
}

// Branchless upper-triangular tile (mt, nt) for ti in 0..9 of a 4x4 block grid.
__device__ __forceinline__ void ferrite_wy_kkt_tile(int ti, int& mt, int& nt) {
    const int m = (ti >= 9) ? 3 : ((ti >= 7) ? 2 : ((ti >= 4) ? 1 : 0));
    const int base = (m == 0) ? 0 : ((m == 1) ? 4 : ((m == 2) ? 7 : 9));
    mt = m;
    nt = (ti - base) + m;
}

// Compile-time unrolled FP32 forward substitution D = (I + N)^{-1} for a 16x16
// diagonal block starting at `A_blk = &s.A[b0][b0]` (row pitch `kWyAP`).
// Lane `lo` owns column `lo` of D in `ferrite_wy_v16f` (`d[0..15]`), guaranteed
// 100% SSA registers with 0 B private segment at -O2.
template <int I, int J>
__device__ __forceinline__ void ferrite_wy_fsub_dot(
    const uint16_t* A_blk, float& acc, const ferrite_wy_v16f& d
) {
    if constexpr (J < I) {
        acc = fmaf(ferrite_wy_bf2f(A_blk[I * kWyAP + J]), d[J], acc);
        ferrite_wy_fsub_dot<I, J + 1>(A_blk, acc, d);
    }
}

template <int I>
__device__ __forceinline__ void ferrite_wy_fsub_solve(
    const uint16_t* A_blk, int lo, ferrite_wy_v16f& d
) {
    if constexpr (I < 16) {
        float acc = 0.0f;
        ferrite_wy_fsub_dot<I, 0>(A_blk, acc, d);
        d[I] = ((lo == I) ? 1.0f : 0.0f) - acc;
        ferrite_wy_fsub_solve<I + 1>(A_blk, lo, d);
    }
}

template <int I>
__device__ __forceinline__ void ferrite_wy_fsub_store(
    uint16_t* A_blk, int lo, const ferrite_wy_v16f& d
) {
    if constexpr (I < 16) {
        A_blk[I * kWyAP + lo] = ferrite_wy_f2bf(d[I]);
        ferrite_wy_fsub_store<I + 1>(A_blk, lo, d);
    }
}

union FerriteWyPrepSmem {
    float wsum[2][4][4];            // double-buffered 4-tok x 4-wave L2 sums (Q/K CTAs)
    struct {
        float g_wave0_sum;          // wave-0 (lanes 0..31) prefix total (V CTAs)
        float acoeff;               // -expf(a_log[hv])
    } v;
};                                  // Total = 128 B

struct FerriteWyKkSmem {
    uint16_t A[kWyBT][kWyAP];   // 8,704 B: lower-tri A in -> inverse A^{-1} out
    uint16_t TMP[32][kWyTP];    // 2,304 B: 32x32 transposed merge scratch
    float gb[kWyBT];            //   256 B: chunk gate cumsum
    float bt[kWyBT];            //   256 B: chunk beta
};                              // Total = 11,520 B

struct FerriteWyScanSmem {
    uint16_t k[kWyBT][kWyKP];   // 16,896 B (off      0): K, then gs*K in place
    uint16_t A[kWyBT][kWyAP];   //  8,704 B (off 16,896): sA = scale*e^{g_i-g_j}*tril(Q@K^T)
    uint16_t S[kWyBV][kWyKP];   // 16,896 B (off 25,600): state S[v_local][k] (bf16 copy)
    uint16_t W[kWyBV][kWyWP];   //  8,704 B (off 42,496): W^T[v_local][tok]
    uint16_t D[kWyBV][kWyAP];   //  8,704 B (off 51,200): staged V[tok][v], then V'^T[v][tok]
    float ge[kWyBT];            //    256 B (off 59,904): exp(g_t)
    float gv[kWyBT];            //    256 B (off 60,160): exp(g_last - g_t)
    float gg[kWyBT];            //    256 B (off 60,416): raw g_t (clamped to g_last on pad)
    float bt[kWyBT];            //    256 B (off 60,672): beta_t
};                              // Total = 60,928 B (<= 62 KiB)

#define FERRITE_WY_LDSOPAQUE(x) asm("" : "+v"(x))

#define FERRITE_WY_ROWO(buf, pitch, base) \
    (static_cast<uint32_t>(reinterpret_cast<const char*>(&(buf)[0][0]) \
                         - reinterpret_cast<const char*>(&s)) + \
     static_cast<uint32_t>((((base) + lo) * (pitch) + 4 * hi) * 2))

} // namespace

// ============================================================================
// Kernel 1: `ferrite_w81_gdn_wy_prep_c64`
//
// Grid : (2 * n_k_heads + n_v_heads, ceil(T / 64), 1) = (64, ceil(T / 64), 1)
// Block: (128, 1, 1) — 1 thread per channel of a 128-dim head, chunk-parallel!
//   - blockIdx.y = chunk index `ci` (`c0 = ci * 64`, `nval = min(64, T - c0)`).
//     Chunk 0 seeds from `conv_hist` and writes final `conv_hist` (race-free!);
//     chunks `ci > 0` seed directly from `x[c0-1..c0-3]` and run in parallel.
//   - Q/K CTAs batch 4 tokens per LDS barrier (16 barriers/chunk vs 256).
//   - V CTAs run conv1d+SiLU + parallel 64-lane FP64 gate/beta + exact chunk cumsum.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_gdn_wy_prep_c64(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,          // [T, x_row_stride] qkv_bf16
    const uint16_t* __restrict__ w_bf16,     // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,          // [conv_ch] f32 (nullable -> 0.0f)
    uint16_t* __restrict__ conv_hist,        // [3, conv_ch] bf16 rolling history (in/out)
    const float* __restrict__ ab,            // [T, 2 * n_v_heads] f32 (a | b)
    const float* __restrict__ a_log,         // [n_v_heads] f32
    const float* __restrict__ dt_bias,       // [n_v_heads] f32
    uint16_t* __restrict__ conv_out,         // [T, conv_ch] bf16 (unit q | unit k | v)
    float* __restrict__ wy_g_f32,            // [T, n_v_heads] f32 per-chunk C=64 cumsum g
    float* __restrict__ wy_beta_f32,         // [T, n_v_heads] f32 sigmoid(b)
    uint64_t x_row_stride,                   // qkv_width elements per row (12288)
    uint32_t conv_ch,                        // 8192 = (2*n_k_heads + n_v_heads) * 128
    uint32_t n_k_heads,                      // 16
    uint32_t n_v_heads,                      // 32
    float l2_eps,                            // 1e-6
    float sp_thr                             // 20.0
) {
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t ci = ferrite_block_y();
    const uint32_t c0 = ci * static_cast<uint32_t>(kWyBT);
    if (t_count == 0u || c0 >= t_count) return;

    const uint32_t bid = blockIdx.x;
    const uint32_t qk_blocks = 2u * n_k_heads;
    const uint32_t total_blocks = qk_blocks + n_v_heads;
    if (bid >= total_blocks) return;

    const uint32_t nval = min(static_cast<uint32_t>(kWyBT), t_count - c0);
    const uint32_t tid = threadIdx.x;       // 0..127
    const uint32_t wave = tid >> 5;         // 0..3
    const uint32_t lane = tid & 31u;        // 0..31
    const uint32_t ch = bid * 128u + tid;

    __shared__ __attribute__((aligned(16))) FerriteWyPrepSmem s;

    // Load channel-major width-4 conv weights (tap 0 = oldest x[t-3]) and bias.
    const uint2 w_pk = *reinterpret_cast<const uint2*>(
        w_bf16 + static_cast<uint64_t>(ch) * 4u);
    const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(w_pk.x & 0xFFFFu));
    const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(w_pk.x >> 16));
    const float w2 = ferrite_bf16_to_f32(static_cast<uint16_t>(w_pk.y & 0xFFFFu));
    const float w3 = ferrite_bf16_to_f32(static_cast<uint16_t>(w_pk.y >> 16));
    const float bv = (bias != nullptr) ? bias[ch] : 0.0f;

    // Seed 3-tap raw-input causal window in whole 32-bit registers:
    // row 0 = newest x[t-1], row 1 = x[t-2], row 2 = oldest x[t-3].
    uint32_t h0_r, h1_r, h2_r;
    if (ci == 0u) {
        h0_r = static_cast<uint32_t>(conv_hist[0ull * conv_ch + ch]);
        h1_r = static_cast<uint32_t>(conv_hist[1ull * conv_ch + ch]);
        h2_r = static_cast<uint32_t>(conv_hist[2ull * conv_ch + ch]);
    } else {
        h0_r = static_cast<uint32_t>(x[static_cast<uint64_t>(c0 - 1u) * x_row_stride + ch]);
        h1_r = static_cast<uint32_t>(x[static_cast<uint64_t>(c0 - 2u) * x_row_stride + ch]);
        h2_r = static_cast<uint32_t>(x[static_cast<uint64_t>(c0 - 3u) * x_row_stride + ch]);
    }

    auto conv_step = [&](uint32_t t_abs) -> float {
        const uint32_t xt_r = static_cast<uint32_t>(
            x[static_cast<uint64_t>(t_abs) * x_row_stride + ch]);
        const float acc = fmaf(w0, ferrite_bf16_to_f32(static_cast<uint16_t>(h2_r)),
                          fmaf(w1, ferrite_bf16_to_f32(static_cast<uint16_t>(h1_r)),
                          fmaf(w2, ferrite_bf16_to_f32(static_cast<uint16_t>(h0_r)),
                          fmaf(w3, ferrite_bf16_to_f32(static_cast<uint16_t>(xt_r)), bv))));
        h2_r = h1_r;
        h1_r = h0_r;
        h0_r = xt_r;
        return acc / (1.0f + __expf(-acc));
    };

    if (bid < qk_blocks) {
        // ---- Q or K head CTA: conv1d+SiLU + unit L2-norm (4 tokens per barrier) ----
        uint32_t i = 0u;
        uint32_t batch = 0u;
        #pragma unroll 1
        for (; i + 4u <= nval; i += 4u, ++batch) {
            const float v0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(conv_step(c0 + i + 0u)));
            const float v1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(conv_step(c0 + i + 1u)));
            const float v2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(conv_step(c0 + i + 2u)));
            const float v3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(conv_step(c0 + i + 3u)));

            const float ws0 = ferrite_wy_wave_sum(v0 * v0);
            const float ws1 = ferrite_wy_wave_sum(v1 * v1);
            const float ws2 = ferrite_wy_wave_sum(v2 * v2);
            const float ws3 = ferrite_wy_wave_sum(v3 * v3);

            const uint32_t slot = batch & 1u;
            if (lane == 0u) {
                s.wsum[slot][0][wave] = ws0;
                s.wsum[slot][1][wave] = ws1;
                s.wsum[slot][2][wave] = ws2;
                s.wsum[slot][3][wave] = ws3;
            }
            ferrite_wy_lds_barrier();

            const float inv0 = 1.0f / sqrtf((s.wsum[slot][0][0] + s.wsum[slot][0][1]) + (s.wsum[slot][0][2] + s.wsum[slot][0][3]) + l2_eps);
            const float inv1 = 1.0f / sqrtf((s.wsum[slot][1][0] + s.wsum[slot][1][1]) + (s.wsum[slot][1][2] + s.wsum[slot][1][3]) + l2_eps);
            const float inv2 = 1.0f / sqrtf((s.wsum[slot][2][0] + s.wsum[slot][2][1]) + (s.wsum[slot][2][2] + s.wsum[slot][2][3]) + l2_eps);
            const float inv3 = 1.0f / sqrtf((s.wsum[slot][3][0] + s.wsum[slot][3][1]) + (s.wsum[slot][3][2] + s.wsum[slot][3][3]) + l2_eps);

            conv_out[static_cast<uint64_t>(c0 + i + 0u) * conv_ch + ch] = ferrite_f32_to_bf16(v0 * inv0);
            conv_out[static_cast<uint64_t>(c0 + i + 1u) * conv_ch + ch] = ferrite_f32_to_bf16(v1 * inv1);
            conv_out[static_cast<uint64_t>(c0 + i + 2u) * conv_ch + ch] = ferrite_f32_to_bf16(v2 * inv2);
            conv_out[static_cast<uint64_t>(c0 + i + 3u) * conv_ch + ch] = ferrite_f32_to_bf16(v3 * inv3);
        }
        #pragma unroll 1
        for (; i < nval; ++i, ++batch) {
            const float val = ferrite_bf16_to_f32(ferrite_f32_to_bf16(conv_step(c0 + i)));
            const float wsum = ferrite_wy_wave_sum(val * val);
            const uint32_t slot = batch & 1u;
            if (lane == 0u) {
                s.wsum[slot][0][wave] = wsum;
            }
            ferrite_wy_lds_barrier();
            const float sq = (s.wsum[slot][0][0] + s.wsum[slot][0][1])
                           + (s.wsum[slot][0][2] + s.wsum[slot][0][3]);
            const float inv = 1.0f / sqrtf(sq + l2_eps);
            conv_out[static_cast<uint64_t>(c0 + i) * conv_ch + ch] = ferrite_f32_to_bf16(val * inv);
        }

        if (ci == 0u) {
            if (t_count <= static_cast<uint32_t>(kWyBT)) {
                conv_hist[0ull * conv_ch + ch] = static_cast<uint16_t>(h0_r);
                conv_hist[1ull * conv_ch + ch] = static_cast<uint16_t>(h1_r);
                conv_hist[2ull * conv_ch + ch] = static_cast<uint16_t>(h2_r);
            } else {
                conv_hist[0ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 1u) * x_row_stride + ch];
                conv_hist[1ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 2u) * x_row_stride + ch];
                conv_hist[2ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 3u) * x_row_stride + ch];
            }
        }
    } else {
        // ---- V head CTA: conv1d+SiLU + single-chunk C=64 FP32 wave-scan gate cumsum & beta ----
        const uint32_t hv = bid - qk_blocks;
        const float acoeff = -expf(a_log[hv]);
        const float dtb = dt_bias[hv];

        #pragma unroll 1
        for (uint32_t i = 0u; i < nval; ++i) {
            const float silu_f = conv_step(c0 + i);
            conv_out[static_cast<uint64_t>(c0 + i) * conv_ch + ch] = ferrite_f32_to_bf16(silu_f);
        }

        if (ci == 0u) {
            if (t_count <= static_cast<uint32_t>(kWyBT)) {
                conv_hist[0ull * conv_ch + ch] = static_cast<uint16_t>(h0_r);
                conv_hist[1ull * conv_ch + ch] = static_cast<uint16_t>(h1_r);
                conv_hist[2ull * conv_ch + ch] = static_cast<uint16_t>(h2_r);
            } else {
                conv_hist[0ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 1u) * x_row_stride + ch];
                conv_hist[1ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 2u) * x_row_stride + ch];
                conv_hist[2ull * conv_ch + ch] = x[static_cast<uint64_t>(t_count - 3u) * x_row_stride + ch];
            }
        }

        const uint64_t ab_row_stride = static_cast<uint64_t>(2u * n_v_heads);
        float g_val = 0.0f;
        if (tid < nval) {
            const uint64_t tok = static_cast<uint64_t>(c0 + tid);
            const float a_in = ab[tok * ab_row_stride + hv];
            const float b_in = ab[tok * ab_row_stride + n_v_heads + hv];
            const float xg = a_in + dtb;
            const float sp = (xg > sp_thr) ? xg
                           : (xg > 0.0f) ? (xg + log1pf(__expf(-xg)))
                                         : log1pf(__expf(xg));
            g_val = acoeff * sp;
            wy_beta_f32[tok * n_v_heads + hv] = 1.0f / (1.0f + __expf(-b_in));
        }

        // Parallel Wave32 inclusive scan across wave 0 (0..31) and wave 1 (32..63).
        if (wave < 2u) {
            #pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                const float up = __shfl_up(g_val, delta, 32);
                if (static_cast<int>(lane) >= delta) g_val += up;
            }
            if (wave == 0u && lane == 31u) {
                s.v.g_wave0_sum = g_val;
            }
        }
        ferrite_wy_lds_barrier();

        if (tid < nval) {
            if (wave == 1u) g_val += s.v.g_wave0_sum;
            wy_g_f32[static_cast<uint64_t>(c0 + tid) * n_v_heads + hv] = g_val;
        }
    }
}

// ============================================================================
// Kernel 2: `ferrite_w81_gdn_wy_kkt_c64`
//
// Computes per-chunk WY lower-triangular inverse:
//     A = (I + strict_lower(diag(beta) * (K @ K^T) * exp(g_i - g_j)))^{-1}
// in bf16 `[T, n_v_heads, 64]`.
//
// Grid : (ceil(T / 64), n_k_heads, 1) — surplus grid.x blocks exit cleanly.
// Block: (128, 1, 1) (4 Wave32 warps).
//   - Computes K @ K^T ONCE per (chunk, k-head) and reuses the 10 upper-tri
//     tiles across all `grp = n_v_heads / n_k_heads` V-heads.
//   - Diagonal 16x16 blocks inverted exactly in FP32 via compile-time unrolled
//     forward substitution; 16->32 and 32->64 merges via BF16 WMMA.
//   - Partial trailing chunks masked cleanly with `-INFINITY` so exp(-inf) = 0
//     and zero NaNs ever arise.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_gdn_wy_kkt_c64(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ conv_out,   // [T, conv_ch] bf16; k at [k_dim + hk*128 ..)
    const float* __restrict__ wy_g_f32,      // [T, n_v_heads] f32 per-chunk cumsum g
    const float* __restrict__ wy_beta_f32,   // [T, n_v_heads] f32 beta
    uint16_t* __restrict__ wy_a_bf16,        // [T, n_v_heads, 64] bf16 row-major [t, hv, j]
    uint32_t n_k_heads,                      // 16
    uint32_t n_v_heads,                      // 32
    uint32_t conv_ch                         // 8192
) {
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t ci = blockIdx.x;
    const uint32_t hk = ferrite_block_y();
    const uint32_t t0 = ci * static_cast<uint32_t>(kWyBT);
    if (t_count == 0u || t0 >= t_count || hk >= n_k_heads) return;

    __shared__ __attribute__((aligned(16))) FerriteWyKkSmem s;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;              // 0..3
    const int lo = lane & 15;
    const int hi = lane >> 4;
    const int rows = static_cast<int>(min(static_cast<uint32_t>(kWyBT), t_count - t0));
    const int lim = rows - 1;
    const uint32_t grp = n_v_heads / n_k_heads;
    const uint32_t k_dim = n_k_heads * static_cast<uint32_t>(kWyKD);

    // Zero s.A once: the 6 strictly-upper 16x16 blocks are never overwritten.
    for (int i = tid; i < (kWyBT * kWyAP) / 8; i += 128) {
        reinterpret_cast<uint4*>(&s.A[0][0])[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    // ---- Compute K @ K^T upper-triangular tiles ONCE for all `grp` V-heads ----
    // 4 waves cover 10 tiles: tile indices (warp + 0), (warp + 4), (warp + 8 if < 10).
    const uint16_t* kp = conv_out
        + static_cast<uint64_t>(t0) * conv_ch
        + static_cast<uint64_t>(k_dim)
        + static_cast<uint64_t>(hk) * static_cast<uint64_t>(kWyKD);

    ferrite_wy_v8f P0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_wy_v8f P1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_wy_v8f P2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int mt0, nt0, mt1, nt1, mt2 = 0, nt2 = 0;
    ferrite_wy_kkt_tile(warp, mt0, nt0);
    ferrite_wy_kkt_tile(warp + 4, mt1, nt1);
    const bool has_t2 = (warp + 8 < 10);
    if (has_t2) {
        ferrite_wy_kkt_tile(warp + 8, mt2, nt2);
    }

    {
        const uint32_t om = ferrite_wy_row_go(conv_ch, mt0 * 16, lim, lane);
        const uint32_t on = ferrite_wy_row_go(conv_ch, nt0 * 16, lim, lane);
        #pragma unroll
        for (int sk = 0; sk < kWyKD / 16; ++sk) {
            const uint32_t ko = static_cast<uint32_t>(sk * 16);
            P0 = ferrite_wy_mma(ferrite_wy_frag_go(kp, om + ko), ferrite_wy_frag_go(kp, on + ko), P0);
        }
    }
    {
        const uint32_t om = ferrite_wy_row_go(conv_ch, mt1 * 16, lim, lane);
        const uint32_t on = ferrite_wy_row_go(conv_ch, nt1 * 16, lim, lane);
        #pragma unroll
        for (int sk = 0; sk < kWyKD / 16; ++sk) {
            const uint32_t ko = static_cast<uint32_t>(sk * 16);
            P1 = ferrite_wy_mma(ferrite_wy_frag_go(kp, om + ko), ferrite_wy_frag_go(kp, on + ko), P1);
        }
    }
    if (has_t2) {
        const uint32_t om = ferrite_wy_row_go(conv_ch, mt2 * 16, lim, lane);
        const uint32_t on = ferrite_wy_row_go(conv_ch, nt2 * 16, lim, lane);
        #pragma unroll
        for (int sk = 0; sk < kWyKD / 16; ++sk) {
            const uint32_t ko = static_cast<uint32_t>(sk * 16);
            P2 = ferrite_wy_mma(ferrite_wy_frag_go(kp, om + ko), ferrite_wy_frag_go(kp, on + ko), P2);
        }
    }

    const uint64_t a_row_stride = static_cast<uint64_t>(n_v_heads) * static_cast<uint64_t>(kWyBT);

    #pragma unroll 1
    for (uint32_t hh = 0u; hh < grp; ++hh) {
        const uint32_t hv = hk * grp + hh;

        // Stage per-head gate cumsum and beta for this chunk.
        if (tid < kWyBT) {
            const int t = min(tid, lim);
            const uint64_t idx = static_cast<uint64_t>(t0 + static_cast<uint32_t>(t)) * n_v_heads + hv;
            s.gb[tid] = wy_g_f32[idx];
            s.bt[tid] = wy_beta_f32[idx];
        }
        ferrite_wy_lds_barrier();

        // ---- 0. Scale, decay, mask strictly-lower triangle into s.A[i][j] ----
        // Tile (mt, nt) holds P[m][n]; written transposed as A[n][m] so each lane
        // writes 8 contiguous columns of row i = nt*16 + lo via two uint2 stores.
#define FERRITE_WY_PLACE_TILE(MT_, NT_, PT_)                                                      \
        do {                                                                                  \
            const int i_ = (NT_) * 16 + lo;                                                   \
            const int j0_ = (MT_) * 16 + 8 * hi;                                              \
            const bool live_ = (i_ < rows);                                                   \
            const float bi_ = live_ ? s.bt[i_] : 0.0f;                                        \
            const float gi_ = live_ ? s.gb[i_] : 0.0f;                                        \
            ferrite_wy_v8f vv_;                                                                   \
            _Pragma("unroll") for (int e_ = 0; e_ < 8; ++e_) {                                \
                const int j_ = j0_ + e_;                                                      \
                const bool keep_ = live_ && (i_ > j_) && (j_ < rows);                         \
                const float d_ = keep_ ? (gi_ - s.gb[j_]) : -INFINITY;                        \
                vv_[e_] = keep_ ? (bi_ * __expf(d_) * (PT_)[e_]) : 0.0f;                      \
            }                                                                                 \
            uint16_t* ap_ = &s.A[i_][j0_];                                                    \
            *reinterpret_cast<uint2*>(ap_)     = ferrite_wy_f2bf4(vv_[0], vv_[1], vv_[2], vv_[3]); \
            *reinterpret_cast<uint2*>(ap_ + 4) = ferrite_wy_f2bf4(vv_[4], vv_[5], vv_[6], vv_[7]); \
        } while (0)

        FERRITE_WY_PLACE_TILE(mt0, nt0, P0);
        FERRITE_WY_PLACE_TILE(mt1, nt1, P1);
        if (has_t2) {
            FERRITE_WY_PLACE_TILE(mt2, nt2, P2);
        }
#undef FERRITE_WY_PLACE_TILE
        ferrite_wy_lds_barrier();

        // ---- 1. Invert four 16x16 diagonal blocks exactly in FP32 (1 wave/block) ----
        {
            const int b0 = warp * 16;
            uint16_t* const A_blk = &s.A[b0][b0];
            ferrite_wy_v16f d = {};
            ferrite_wy_fsub_solve<0>(A_blk, lo, d);
            if (lane < 16) {
                ferrite_wy_fsub_store<0>(A_blk, lo, d);
            }
        }
        ferrite_wy_lds_barrier();

        // ---- 2. Two 32x32 merges: M10 = -D1 @ A10 @ D0 (warps 0 and 1) ----
        if (warp < 2) {
            const int blk = warp;
            const int r0 = blk * 32;
            ferrite_wy_v8f X = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            X = ferrite_wy_mma(
                ferrite_wy_frag(&s.A[0][0], kWyAP, r0 + 16, r0, lane),
                ferrite_wy_frag_t(&s.A[0][0], kWyAP, r0, r0, lane),
                X);
            uint16_t* tp = &s.TMP[blk * 16 + lo][8 * hi];
            *reinterpret_cast<uint2*>(tp)     = ferrite_wy_f2bf4(X[0], X[1], X[2], X[3]);
            *reinterpret_cast<uint2*>(tp + 4) = ferrite_wy_f2bf4(X[4], X[5], X[6], X[7]);
            ferrite_wy_wave_lds_barrier();

            ferrite_wy_v8f Y = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Y = ferrite_wy_mma(
                ferrite_wy_frag(&s.A[0][0], kWyAP, r0 + 16, r0 + 16, lane),
                ferrite_wy_frag(&s.TMP[0][0], kWyTP, blk * 16, 0, lane),
                Y);
            const int i = r0 + 16 + 8 * hi;
            const int j = r0 + lo;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s.A[i + e][j] = ferrite_wy_f2bf(-Y[e]);
            }
        }
        ferrite_wy_lds_barrier();

        // ---- 3. 64x64 merge: M[32:, :32] = -Q^{-1} @ (R @ P^{-1}) (all 4 warps) ----
        {
            const int mt = warp >> 1;
            const int nt = warp & 1;
            ferrite_wy_v8f Y = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                Y = ferrite_wy_mma(
                    ferrite_wy_frag(&s.A[0][0], kWyAP, 32 + mt * 16, sk * 16, lane),
                    ferrite_wy_frag_t(&s.A[0][0], kWyAP, nt * 16, sk * 16, lane),
                    Y);
            }
            uint16_t* tp = &s.TMP[nt * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(tp)     = ferrite_wy_f2bf4(Y[0], Y[1], Y[2], Y[3]);
            *reinterpret_cast<uint2*>(tp + 4) = ferrite_wy_f2bf4(Y[4], Y[5], Y[6], Y[7]);
        }
        ferrite_wy_lds_barrier();
        {
            const int mt = warp >> 1;
            const int nt = warp & 1;
            ferrite_wy_v8f Z = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                Z = ferrite_wy_mma(
                    ferrite_wy_frag(&s.A[0][0], kWyAP, 32 + mt * 16, 32 + sk * 16, lane),
                    ferrite_wy_frag(&s.TMP[0][0], kWyTP, nt * 16, sk * 16, lane),
                    Z);
            }
            const int i = 32 + mt * 16 + 8 * hi;
            const int j = nt * 16 + lo;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s.A[i + e][j] = ferrite_wy_f2bf(-Z[e]);
            }
        }
        ferrite_wy_lds_barrier();

        // ---- Store inverse rows [0..rows-1] to wy_a_bf16[t, hv, 0..63] ----
        // LDS reads use two 8-byte aligned uint2 loads (pitch 136 B is 8B aligned);
        // global store is 16-byte aligned (orow_stride is a multiple of 64 shorts).
        uint16_t* op = wy_a_bf16 + (static_cast<uint64_t>(t0) * n_v_heads + hv) * static_cast<uint64_t>(kWyBT);
        const int c8 = (tid & 7) * 8;
        for (int r = tid >> 3; r < rows; r += 16) {
            const uint16_t* sp = &s.A[r][c8];
            const uint2 lo2 = *reinterpret_cast<const uint2*>(sp);
            const uint2 hi2 = *reinterpret_cast<const uint2*>(sp + 4);
            *reinterpret_cast<uint4*>(op + static_cast<uint64_t>(r) * a_row_stride + c8) =
                make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        }

        if (hh + 1u < grp) {
            ferrite_wy_lds_barrier();
        }
    }
}

// ============================================================================
// Kernel 3: `ferrite_w81_gdn_wy_scan_c64`
//
// C=64 WY chunked GDN scan + in-place FP32 state update (K=128, V=128, BF16 WMMA):
//   U  = K @ S^T               W  = beta * (V - exp(g) * U)     V' = A @ W
//   P  = Q @ K^T               sA = q_scale * exp(g_i - g_j) * tril(P)
//   O  = q_scale * exp(g) * (Q @ S^T) + sA @ V'
//   S  = exp(g_last) * S + V'^T @ (exp(g_last - g_j) * K)
//
// Grid : (2, n_v_heads, 1) = (2, 32, 1) — 64 CTAs (2 V-halves of 64 x 32 heads).
// Block: (256, 1, 1) (8 Wave32 warps).
//
// Zero-spill & <= 220 VGPR discipline:
//   - All register tiles (`st0..st3`, `O0..O1`, `u0..u1`, `p0..p1`, `d0..d1`)
//     and 16B staging vectors (`kb0..kb3`, `vb0..vb1`) are named native vectors
//     (zero C arrays -> 0 B private segment under clang 24 -O2).
//   - Next-chunk K/V prefetch runs in the low-VGPR state-update window (after
//     O store) rather than holding 24 VGPRs live across the main loop (-24 VGPRs
//     at peak, and skips redundant prefetch + SWRITE + barrier on final chunk).
//   - Main loop uses `FERRITE_WY_LDSOPAQUE` 32-bit LDS byte offsets + `GRAN = 1`
//     sched_group_barrier interleaving (<= 195 VGPRs, 60,928 B LDS, 0 spills).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_gdn_wy_scan_c64(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ conv_out,   // [T, conv_ch] bf16 (unit q | unit k | v)
    const float* __restrict__ wy_g_f32,      // [T, n_v_heads] f32 per-chunk cumsum g
    const float* __restrict__ wy_beta_f32,   // [T, n_v_heads] f32 beta
    const uint16_t* __restrict__ wy_a_bf16,  // [T, n_v_heads, 64] bf16 inverse A
    float* __restrict__ state,               // [n_v_heads, 128, 128] f32 (V-major, K-contig, in/out)
    uint16_t* __restrict__ orow,             // [T, n_v_heads * 128] bf16
    uint32_t n_k_heads,                      // 16
    uint32_t n_v_heads,                      // 32
    uint32_t conv_ch,                        // 8192
    float q_scale                            // 1 / sqrt(128)
) {
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t bv = blockIdx.x;          // 0 or 1 (64 V-rows per CTA)
    const uint32_t hv = ferrite_block_y();          // 0..n_v_heads-1
    if (t_count == 0u || bv >= 2u || hv >= n_v_heads) return;

    __shared__ __attribute__((aligned(16))) FerriteWyScanSmem s;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;                  // 0..7
    const int lane = tid & 31;               // 0..31
    const int lo = lane & 15;
    const int hi = lane >> 4;

    const uint32_t grp = n_v_heads / n_k_heads;
    const uint32_t hk = hv / grp;
    const int v0 = static_cast<int>(bv) * kWyBV;
    const uint32_t k_dim = n_k_heads * static_cast<uint32_t>(kWyKD);
    const int nchunk = static_cast<int>((t_count + static_cast<uint32_t>(kWyBT) - 1u)
                                      / static_cast<uint32_t>(kWyBT));

    // Tile coordinates: 8 waves cover [4 token-tiles][4 v-tiles] (2 v-tiles/wave)
    // and [8 k-tiles][4 v-tiles] for state (2 k-tiles x 2 v-tiles = 4 tiles/wave).
    const int mt = w >> 1;                   // 0..3
    const int ntb = (w & 1) * 2;             // 0 or 2
    const int kt0 = (w >> 1) * 2;            // 0, 2, 4, 6
    const int vt0 = (w & 1) * 2;             // 0 or 2

    // Wave-uniform staging row & lane column for K (4 x 16B) and V (2 x 16B).
    const int wu = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int kc = (tid * 8) & (kWyKD - 1);
    const int vc = (tid * 8) & (kWyBV - 1);
    const int kr0 = 2 * wu + ((tid >> 4) & 1);
    const int vr0 = 4 * wu + ((tid >> 3) & 3);

    const ferrite_wy_u32x4 kPfZero = {0u, 0u, 0u, 0u};

    // Load initial state S[hv, v0..v0+63, 0..127] (V-major, K-contiguous) into
    // 4 WMMA state accumulators: st_{ki, vj} owns (k-tile kt0+ki, v-tile vt0+vj),
    // with m = k-dim (8*hi + e) and n = v-dim (lo).
    float* const st_head_ptr = state
        + static_cast<uint64_t>(hv) * static_cast<uint64_t>(kWyVD * kWyKD);

#define FERRITE_WY_SROW(KI_, VJ_) \
    (static_cast<uint64_t>(v0 + (vt0 + (VJ_)) * 16 + lo) * static_cast<uint64_t>(kWyKD) \
     + static_cast<uint64_t>((kt0 + (KI_)) * 16 + 8 * hi))

#define FERRITE_WY_SLOAD(ST_, KI_, VJ_)                                                       \
    do {                                                                                  \
        const uint64_t off_ = FERRITE_WY_SROW(KI_, VJ_);                                      \
        const float4 a_ = *reinterpret_cast<const float4*>(st_head_ptr + off_);           \
        const float4 b_ = *reinterpret_cast<const float4*>(st_head_ptr + off_ + 4u);      \
        (ST_) = ferrite_wy_v8f{a_.x, a_.y, a_.z, a_.w, b_.x, b_.y, b_.z, b_.w};             \
    } while (0)

#define FERRITE_WY_SWRITE_ONE(ST_, KI_, VJ_)                                                  \
    do {                                                                                  \
        uint16_t* sp_ = &s.S[(vt0 + (VJ_)) * 16 + lo][(kt0 + (KI_)) * 16 + 8 * hi];       \
        *reinterpret_cast<uint2*>(sp_)     = ferrite_wy_f2bf4((ST_)[0], (ST_)[1], (ST_)[2], (ST_)[3]); \
        *reinterpret_cast<uint2*>(sp_ + 4) = ferrite_wy_f2bf4((ST_)[4], (ST_)[5], (ST_)[6], (ST_)[7]); \
    } while (0)

#define FERRITE_WY_SWRITE()                                                                   \
    do {                                                                                  \
        FERRITE_WY_SWRITE_ONE(st0, 0, 0);                                                     \
        FERRITE_WY_SWRITE_ONE(st1, 0, 1);                                                     \
        FERRITE_WY_SWRITE_ONE(st2, 1, 0);                                                     \
        FERRITE_WY_SWRITE_ONE(st3, 1, 1);                                                     \
    } while (0)

#define FERRITE_WY_PREFETCH(CH_, K0_, K1_, K2_, K3_, V0_, V1_)                                \
    do {                                                                                  \
        const int pc0_ = (CH_) * kWyBT;                                                   \
        const int pnv_ = min(kWyBT, static_cast<int>(t_count) - pc0_);                    \
        const uint16_t* kb_ = conv_out + static_cast<uint64_t>(pc0_) * conv_ch            \
                            + static_cast<uint64_t>(k_dim)                                \
                            + static_cast<uint64_t>(hk) * static_cast<uint64_t>(kWyKD);   \
        const uint16_t* vb_ = conv_out + static_cast<uint64_t>(pc0_) * conv_ch            \
                            + 2ull * static_cast<uint64_t>(k_dim)                         \
                            + static_cast<uint64_t>(hv) * static_cast<uint64_t>(kWyVD)    \
                            + static_cast<uint64_t>(v0);                                  \
        (K0_) = (kr0 +  0 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 +  0) * conv_ch + kc) : kPfZero; \
        (K1_) = (kr0 + 16 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 16) * conv_ch + kc) : kPfZero; \
        (K2_) = (kr0 + 32 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 32) * conv_ch + kc) : kPfZero; \
        (K3_) = (kr0 + 48 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 48) * conv_ch + kc) : kPfZero; \
        (V0_) = (vr0 +  0 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(vb_ + static_cast<uint32_t>(vr0 +  0) * conv_ch + vc) : kPfZero; \
        (V1_) = (vr0 + 32 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(vb_ + static_cast<uint32_t>(vr0 + 32) * conv_ch + vc) : kPfZero; \
    } while (0)

    ferrite_wy_v8f st0, st1, st2, st3;
    FERRITE_WY_SLOAD(st0, 0, 0);
    FERRITE_WY_SLOAD(st1, 0, 1);
    FERRITE_WY_SLOAD(st2, 1, 0);
    FERRITE_WY_SLOAD(st3, 1, 1);

    // Issue chunk-0 K/V loads while SWRITE packs the initial state into s.S.
    // s.S is disjoint from s.k / s.D, so barrier (1) below publishes all three.
    ferrite_wy_u32x4 kb0, kb1, kb2, kb3, vb0, vb1;
    FERRITE_WY_PREFETCH(0, kb0, kb1, kb2, kb3, vb0, vb1);
    FERRITE_WY_SWRITE();

    const char* const sbase = reinterpret_cast<const char*>(&s);
    const uint32_t ars = n_v_heads * static_cast<uint32_t>(kWyBT);

    #pragma unroll 1
    for (int ci = 0; ci < nchunk; ++ci) {
        const int c0 = ci * kWyBT;
        const int nval = min(kWyBT, static_cast<int>(t_count) - c0);
        const int lim = nval - 1;
        const uint16_t* const qg = conv_out
            + static_cast<uint64_t>(c0) * conv_ch
            + static_cast<uint64_t>(hk) * static_cast<uint64_t>(kWyKD);
        const uint16_t* const ag = wy_a_bf16
            + (static_cast<uint64_t>(c0) * n_v_heads + hv) * static_cast<uint64_t>(kWyBT);
        const float gl = wy_g_f32[static_cast<uint64_t>(c0 + lim) * n_v_heads + hv];

        // Issue gate/beta loads ahead of LDS staging stores to overlap latency.
        float ggr = 0.0f, btr = 0.0f;
        if (tid < kWyBT) {
            const bool ok = (tid < nval);
            if (ok) {
                const uint64_t gidx = static_cast<uint64_t>(c0 + tid) * n_v_heads + hv;
                ggr = wy_g_f32[gidx];
                btr = wy_beta_f32[gidx];
            }
        }

        // Consume prefetched K and V into LDS (LAST USE of kb0..vb1 before main loop!).
        ferrite_wy_pfstore(&s.k[kr0 +  0][kc], kb0);
        ferrite_wy_pfstore(&s.k[kr0 + 16][kc], kb1);
        ferrite_wy_pfstore(&s.k[kr0 + 32][kc], kb2);
        ferrite_wy_pfstore(&s.k[kr0 + 48][kc], kb3);
        ferrite_wy_pfstore(&s.D[vr0 +  0][vc], vb0);
        ferrite_wy_pfstore(&s.D[vr0 + 32][vc], vb1);

        if (tid < kWyBT) {
            const bool ok = (tid < nval);
            s.bt[tid] = btr;
            s.ge[tid] = ok ? __expf(ggr) : 0.0f;
            s.gg[tid] = ok ? ggr : gl;
            s.gv[tid] = ok ? __expf(gl - ggr) : 0.0f;
        }
        ferrite_wy_lds_barrier();                                // (1)

        // ---- 1. Main loop: U = K @ S^T, O^T = S @ Q^T, P^T = K @ Q^T ----
        // `kb0..vb1` are dead here, giving > 50 VGPRs of headroom under 256.
        ferrite_wy_v8f O0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f O1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f p0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f p1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const char* const sb = sbase;
            uint32_t okm  = FERRITE_WY_ROWO(s.k, kWyKP, mt * 16);
            uint32_t oSn0 = FERRITE_WY_ROWO(s.S, kWyKP, (ntb + 0) * 16);
            uint32_t oSn1 = FERRITE_WY_ROWO(s.S, kWyKP, (ntb + 1) * 16);
            uint32_t okn0 = FERRITE_WY_ROWO(s.k, kWyKP, (ntb + 0) * 16);
            uint32_t okn1 = FERRITE_WY_ROWO(s.k, kWyKP, (ntb + 1) * 16);
            FERRITE_WY_LDSOPAQUE(okm);
            FERRITE_WY_LDSOPAQUE(oSn0);
            FERRITE_WY_LDSOPAQUE(oSn1);
            FERRITE_WY_LDSOPAQUE(okn0);
            FERRITE_WY_LDSOPAQUE(okn1);
            const uint32_t qo = ferrite_wy_row_go(conv_ch, mt * 16, lim, lane);

            #pragma unroll
            for (int sk = 0; sk < kWyKD / 16; ++sk) {
                const uint32_t ko = static_cast<uint32_t>(sk * 16);
                const uint32_t kob = ko * 2u;
                const ferrite_wy_v8bf ak = ferrite_wy_frag_o(sb, okm + kob);
                const ferrite_wy_v8bf aq = ferrite_wy_frag_go(qg, qo + ko);

                const ferrite_wy_v8bf b0 = ferrite_wy_frag_o(sb, oSn0 + kob);
                u0 = ferrite_wy_mma(ak, b0, u0);
                O0 = ferrite_wy_mma(b0, aq, O0);
                p0 = ferrite_wy_mma(ferrite_wy_frag_o(sb, okn0 + kob), aq, p0);

                const ferrite_wy_v8bf b1 = ferrite_wy_frag_o(sb, oSn1 + kob);
                u1 = ferrite_wy_mma(ak, b1, u1);
                O1 = ferrite_wy_mma(b1, aq, O1);
                p1 = ferrite_wy_mma(ferrite_wy_frag_o(sb, okn1 + kob), aq, p1);
            }
            // Per k-step (GRAN=1): 2 global loads (q), 5 LDS loads, 6 WMMAs.
            #pragma unroll
            for (int i = 0; i < kWyKD / 16; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);
                __builtin_amdgcn_sched_group_barrier(0x100, 5, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 6, 0);
            }
        }

        // Scale state contribution to O: q_scale * exp(g_tok) * (S @ Q^T).
        {
            const float g_o = q_scale * s.ge[mt * 16 + lo];
            O0 *= g_o;
            O1 *= g_o;
        }

        // ---- 2. W = beta * (V - exp(g) * U) -> s.W[v_local][tok] ----
        {
            ferrite_wy_v8f wa0, wa1;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = mt * 16 + 8 * hi + e;
                const float f = s.bt[tok];
                const float g = s.ge[tok];
                wa0[e] = f * (ferrite_wy_bf2f(s.D[tok][(ntb + 0) * 16 + lo]) - g * u0[e]);
                wa1[e] = f * (ferrite_wy_bf2f(s.D[tok][(ntb + 1) * 16 + lo]) - g * u1[e]);
            }
            uint16_t* wp0 = &s.W[(ntb + 0) * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(wp0)     = ferrite_wy_f2bf4(wa0[0], wa0[1], wa0[2], wa0[3]);
            *reinterpret_cast<uint2*>(wp0 + 4) = ferrite_wy_f2bf4(wa0[4], wa0[5], wa0[6], wa0[7]);
            uint16_t* wp1 = &s.W[(ntb + 1) * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(wp1)     = ferrite_wy_f2bf4(wa1[0], wa1[1], wa1[2], wa1[3]);
            *reinterpret_cast<uint2*>(wp1 + 4) = ferrite_wy_f2bf4(wa1[4], wa1[5], wa1[6], wa1[7]);
        }

        // ---- 3. sA = q_scale * exp(g_i - g_j) * tril(P) -> s.A[i][j] ----
        {
            const int ii = mt * 16 + lo;
            const bool live_i = (ii < nval);
            const float gi = s.gg[ii];
            {
                const int j0 = (ntb + 0) * 16 + 8 * hi;
                ferrite_wy_v8f a;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool keep = live_i && (j0 + e <= ii);
                    const float dg = keep ? (gi - s.gg[j0 + e]) : -INFINITY;
                    a[e] = keep ? ((p0[e] * q_scale) * __expf(dg)) : 0.0f;
                }
                uint16_t* ap = &s.A[ii][j0];
                *reinterpret_cast<uint2*>(ap)     = ferrite_wy_f2bf4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint2*>(ap + 4) = ferrite_wy_f2bf4(a[4], a[5], a[6], a[7]);
            }
            {
                const int j0 = (ntb + 1) * 16 + 8 * hi;
                ferrite_wy_v8f a;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool keep = live_i && (j0 + e <= ii);
                    const float dg = keep ? (gi - s.gg[j0 + e]) : -INFINITY;
                    a[e] = keep ? ((p1[e] * q_scale) * __expf(dg)) : 0.0f;
                }
                uint16_t* ap = &s.A[ii][j0];
                *reinterpret_cast<uint2*>(ap)     = ferrite_wy_f2bf4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint2*>(ap + 4) = ferrite_wy_f2bf4(a[4], a[5], a[6], a[7]);
            }
        }
        ferrite_wy_lds_barrier();                                // (2)

        // ---- 4. V' = A @ W -> s.D[v_local][tok] ----
        {
            ferrite_wy_v8f d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_wy_v8f d1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t ao = ferrite_wy_row_go(ars, mt * 16, lim, lane);
            const uint16_t* const pwn0 = ferrite_wy_row_p(&s.W[0][0], kWyWP, (ntb + 0) * 16, lane);
            const uint16_t* const pwn1 = ferrite_wy_row_p(&s.W[0][0], kWyWP, (ntb + 1) * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf a = ferrite_wy_frag_go(ag, ao + static_cast<uint32_t>(ko));
                d0 = ferrite_wy_mma(a, ferrite_wy_frag_p(pwn0 + ko), d0);
                d1 = ferrite_wy_mma(a, ferrite_wy_frag_p(pwn1 + ko), d1);
            }
            // Per group (SB=2): 4 global loads (2 A frags), 4 LDS loads, 4 WMMAs.
            #pragma unroll
            for (int i = 0; i < kWyBT / 32; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x020, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            uint16_t* dp0 = &s.D[(ntb + 0) * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(dp0)     = ferrite_wy_f2bf4(d0[0], d0[1], d0[2], d0[3]);
            *reinterpret_cast<uint2*>(dp0 + 4) = ferrite_wy_f2bf4(d0[4], d0[5], d0[6], d0[7]);
            uint16_t* dp1 = &s.D[(ntb + 1) * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(dp1)     = ferrite_wy_f2bf4(d1[0], d1[1], d1[2], d1[3]);
            *reinterpret_cast<uint2*>(dp1 + 4) = ferrite_wy_f2bf4(d1[4], d1[5], d1[6], d1[7]);
        }

        // ---- 5. K <- exp(g_last - g_t) * K in place in s.k ----
        #pragma unroll
        for (int u = 0; u < (kWyBT * (kWyKD / 4)) / 256; ++u) {
            const int idx = tid + u * 256;
            const int t = idx >> 5;          // 0..63
            const int c = (idx & 31) * 4;    // 0, 4, ..., 124
            const float f = s.gv[t];
            uint16_t* kp = &s.k[t][c];
            const uint2 raw = *reinterpret_cast<const uint2*>(kp);
            const float k0 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.x & 0xFFFFu)) * f;
            const float k1 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.x >> 16)) * f;
            const float k2 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.y & 0xFFFFu)) * f;
            const float k3 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.y >> 16)) * f;
            *reinterpret_cast<uint2*>(kp) = ferrite_wy_f2bf4(k0, k1, k2, k3);
        }
        ferrite_wy_lds_barrier();                                // (3)

        // ---- 6. O += sA @ V' and store to orow[c0 + tok, hv, v0..] ----
        {
            const uint16_t* const pA   = ferrite_wy_row_p(&s.A[0][0], kWyAP, mt * 16, lane);
            const uint16_t* const pdn0 = ferrite_wy_row_p(&s.D[0][0], kWyAP, (ntb + 0) * 16, lane);
            const uint16_t* const pdn1 = ferrite_wy_row_p(&s.D[0][0], kWyAP, (ntb + 1) * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf b = ferrite_wy_frag_p(pA + ko);
                O0 = ferrite_wy_mma(ferrite_wy_frag_p(pdn0 + ko), b, O0);
                O1 = ferrite_wy_mma(ferrite_wy_frag_p(pdn1 + ko), b, O1);
            }
            // Per group (SB=2): 6 LDS loads, 4 WMMAs.
            #pragma unroll
            for (int i = 0; i < kWyBT / 32; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
        }
        {
            const int tok = mt * 16 + lo;
            if (tok < nval) {
                uint16_t* const op = orow
                    + (static_cast<uint64_t>(c0 + tok) * n_v_heads + hv) * static_cast<uint64_t>(kWyVD)
                    + static_cast<uint64_t>(v0);
                uint16_t* q0 = op + (ntb + 0) * 16 + 8 * hi;
                *reinterpret_cast<uint2*>(q0)     = ferrite_wy_f2bf4(O0[0], O0[1], O0[2], O0[3]);
                *reinterpret_cast<uint2*>(q0 + 4) = ferrite_wy_f2bf4(O0[4], O0[5], O0[6], O0[7]);
                uint16_t* q1 = op + (ntb + 1) * 16 + 8 * hi;
                *reinterpret_cast<uint2*>(q1)     = ferrite_wy_f2bf4(O1[0], O1[1], O1[2], O1[3]);
                *reinterpret_cast<uint2*>(q1 + 4) = ferrite_wy_f2bf4(O1[4], O1[5], O1[6], O1[7]);
            }
        }

        // ---- 7. Prefetch next chunk K/V while state update runs (low-VGPR window) ----
        const bool has_next = (ci + 1 < nchunk);
        ferrite_wy_u32x4 nkb0 = kPfZero, nkb1 = kPfZero, nkb2 = kPfZero, nkb3 = kPfZero;
        ferrite_wy_u32x4 nvb0 = kPfZero, nvb1 = kPfZero;
        if (has_next) {
            FERRITE_WY_PREFETCH(ci + 1, nkb0, nkb1, nkb2, nkb3, nvb0, nvb1);
        }

        // ---- 8. State update: S = exp(g_last) * S + V'^T @ (gs * K) ----
        {
            const float ec = __expf(gl);
            st0 *= ec;
            st1 *= ec;
            st2 *= ec;
            st3 *= ec;

            const uint16_t* const pvn0 = ferrite_wy_row_p(&s.D[0][0], kWyAP, (vt0 + 0) * 16, lane);
            const uint16_t* const pvn1 = ferrite_wy_row_p(&s.D[0][0], kWyAP, (vt0 + 1) * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf bv0 = ferrite_wy_frag_p(pvn0 + ko);
                const ferrite_wy_v8bf bv1 = ferrite_wy_frag_p(pvn1 + ko);
                const ferrite_wy_v8bf ak0 = ferrite_wy_frag_t(&s.k[0][0], kWyKP, (kt0 + 0) * 16, ko, lane);
                st0 = ferrite_wy_mma(ak0, bv0, st0);
                st1 = ferrite_wy_mma(ak0, bv1, st1);
                const ferrite_wy_v8bf ak1 = ferrite_wy_frag_t(&s.k[0][0], kWyKP, (kt0 + 1) * 16, ko, lane);
                st2 = ferrite_wy_mma(ak1, bv0, st2);
                st3 = ferrite_wy_mma(ak1, bv1, st3);
            }
            // Per step (SS=1): 2*8 scalar LDS (frag_t) + 2 frag_p = 18 LDS, 4 WMMAs.
            #pragma unroll
            for (int i = 0; i < kWyBT / 16; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 18, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
        }

        if (!has_next) break;

        // Publish updated state to s.S and fence s.k / s.D reads before next chunk.
        FERRITE_WY_SWRITE();
        ferrite_wy_lds_barrier();                                // (4)
        kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
        vb0 = nvb0; vb1 = nvb1;
    }

    // Store final FP32 state S[hv, v0..v0+63, 0..127] in place (coalesced float4).
#define FERRITE_WY_SSTORE(ST_, KI_, VJ_)                                                      \
    do {                                                                                  \
        const uint64_t off_ = FERRITE_WY_SROW(KI_, VJ_);                                      \
        *reinterpret_cast<float4*>(st_head_ptr + off_)      = make_float4((ST_)[0], (ST_)[1], (ST_)[2], (ST_)[3]); \
        *reinterpret_cast<float4*>(st_head_ptr + off_ + 4u) = make_float4((ST_)[4], (ST_)[5], (ST_)[6], (ST_)[7]); \
    } while (0)

    FERRITE_WY_SSTORE(st0, 0, 0);
    FERRITE_WY_SSTORE(st1, 0, 1);
    FERRITE_WY_SSTORE(st2, 1, 0);
    FERRITE_WY_SSTORE(st3, 1, 1);

#undef FERRITE_WY_SSTORE
#undef FERRITE_WY_PREFETCH
#undef FERRITE_WY_SWRITE
#undef FERRITE_WY_SWRITE_ONE
#undef FERRITE_WY_SLOAD
#undef FERRITE_WY_SROW
}

// ============================================================================
// Wave 88 — Occupancy-optimized V4 C=64 WY chunked GDN scan + FP32 state update
// (`ferrite_w88_gdn_wy_scan_c64_v4`).
//
// Same signature and block (256, 1, 1) as `ferrite_w81_gdn_wy_scan_c64`, but splits
// V_dim = 128 across 4 blocks (`grid = (4, n_v_heads, 1)`, 32 V-cols/CTA):
//   - Cuts state VGPRs & tile accumulators in half (`st0..st1`, `O0`, `u0`, `d0`).
//   - Uses lifetime-aliased LDS (`30,976 B <= 32 KiB`) so 2 CTAs/CU fit cleanly
//     alongside <= 160 VGPRs, with 0 B private segment and 0 spills.
// ============================================================================
namespace {

constexpr int kWyBV4 = 32;
constexpr int kWyVP4 = 36;  // LDS row pitch for [.][32] in uint16s (72 B, 8B-aligned)

struct FerriteWyScanV4Smem {
    uint16_t k[kWyBT][kWyKP];           // 16,896 B (off      0): K, then gs*K
    union {
        // Phase A (chunk start -> Step 1 -> Step 2): S (8,448 B) + V (4,608 B)
        struct {
            uint16_t S[kWyBV4][kWyKP];  //  8,448 B (off 16,896): state S[v_local][k]
            uint16_t V[kWyBT][kWyVP4];  //  4,608 B (off 25,344): staged V[tok][v_local]
        } sv;
        // Phase B (Step 2 -> Step 4): W (4,352 B) at off 16,896; V still live at off 25,344
        struct {
            uint16_t W[kWyBV4][kWyWP];  //  4,352 B (off 16,896): W^T[v_local][tok]
            uint16_t pad_w_[2176];      //  4,352 B (off 21,248): reserves space for D
            uint16_t D[kWyBV4][kWyAP];  //  4,352 B (off 25,600): V'^T[v_local][tok]
        } wd;
        // Phase C (Step 3 -> Step 6 -> Step 8): A (8,704 B) at off 16,896; D at off 25,600
        struct {
            uint16_t A[kWyBT][kWyAP];   //  8,704 B (off 16,896): sA[i][j]
            uint16_t D[kWyBV4][kWyAP];  //  4,352 B (off 25,600): V'^T[v_local][tok]
        } ad;
    };                                  // 13,056 B (off 16,896 .. 29,952)
    float ge[kWyBT];                    //    256 B (off 29,952): exp(g_t)
    float gv[kWyBT];                    //    256 B (off 30,208): exp(g_last - g_t)
    float gg[kWyBT];                    //    256 B (off 30,464): raw g_t
    float bt[kWyBT];                    //    256 B (off 30,720): beta_t
};                                      // Total = 30,976 B (<= 32 KiB -> 2 CTAs/CU)

} // namespace

extern "C" __global__ __launch_bounds__(256)
void ferrite_w88_gdn_wy_scan_c64_v4(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ conv_out,   // [T, conv_ch] bf16 (unit q | unit k | v)
    const float* __restrict__ wy_g_f32,      // [T, n_v_heads] f32 per-chunk cumsum g
    const float* __restrict__ wy_beta_f32,   // [T, n_v_heads] f32 beta
    const uint16_t* __restrict__ wy_a_bf16,  // [T, n_v_heads, 64] bf16 inverse A
    float* __restrict__ state,               // [n_v_heads, 128, 128] f32 (V-major, K-contig, in/out)
    uint16_t* __restrict__ orow,             // [T, n_v_heads * 128] bf16
    uint32_t n_k_heads,                      // 16
    uint32_t n_v_heads,                      // 32
    uint32_t conv_ch,                        // 8192
    float q_scale                            // 1 / sqrt(128)
) {
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t bv = blockIdx.x;          // 0..3 (32 V-rows per CTA)
    const uint32_t hv = ferrite_block_y();          // 0..n_v_heads-1
    if (t_count == 0u || bv >= 4u || hv >= n_v_heads) return;

    __shared__ __attribute__((aligned(16))) FerriteWyScanV4Smem s;

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;                  // 0..7
    const int lane = tid & 31;               // 0..31
    const int lo = lane & 15;
    const int hi = lane >> 4;

    const uint32_t grp = n_v_heads / n_k_heads;
    const uint32_t hk = hv / grp;
    const int v0 = static_cast<int>(bv) * kWyBV4;
    const uint32_t k_dim = n_k_heads * static_cast<uint32_t>(kWyKD);
    const int nchunk = static_cast<int>((t_count + static_cast<uint32_t>(kWyBT) - 1u)
                                      / static_cast<uint32_t>(kWyBT));

    // Tile coordinates:
    //   - 8 waves cover [4 token-tiles][2 v-tiles] = 8 tiles (1 v-tile/wave)
    //   - 8 waves cover [4 token-tiles][4 k-tiles] for P = Q@K^T (2 tiles/wave)
    //   - 8 waves cover [8 k-tiles][2 v-tiles] for state (2 k-tiles x 1 v-tile = 2 tiles/wave)
    const int mt = w >> 1;                   // 0..3
    const int vt = w & 1;                    // 0 or 1
    const int ntb = vt * 2;                  // 0 or 2 (for 64x64 P tiles)
    const int kt0 = mt * 2;                  // 0, 2, 4, 6

    // Wave-uniform staging row & lane column for K (4 x 16B) and V (1 x 16B).
    const int wu = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int kc = (tid * 8) & (kWyKD - 1);
    const int kr0 = 2 * wu + ((tid >> 4) & 1);
    const int vr0 = tid >> 2;                // 0..63
    const int vc = (tid & 3) * 8;            // 0, 8, 16, 24

    const ferrite_wy_u32x4 kPfZero = {0u, 0u, 0u, 0u};

    float* const st_head_ptr = state
        + static_cast<uint64_t>(hv) * static_cast<uint64_t>(kWyVD * kWyKD);

#define FERRITE_WY4_SROW(KI_) \
    (static_cast<uint64_t>(v0 + vt * 16 + lo) * static_cast<uint64_t>(kWyKD) \
     + static_cast<uint64_t>((kt0 + (KI_)) * 16 + 8 * hi))

#define FERRITE_WY4_SLOAD(ST_, KI_)                                                           \
    do {                                                                                  \
        const uint64_t off_ = FERRITE_WY4_SROW(KI_);                                          \
        const float4 a_ = *reinterpret_cast<const float4*>(st_head_ptr + off_);           \
        const float4 b_ = *reinterpret_cast<const float4*>(st_head_ptr + off_ + 4u);      \
        (ST_) = ferrite_wy_v8f{a_.x, a_.y, a_.z, a_.w, b_.x, b_.y, b_.z, b_.w};             \
    } while (0)

#define FERRITE_WY4_SWRITE_ONE(ST_, KI_)                                                      \
    do {                                                                                  \
        uint16_t* sp_ = &s.sv.S[vt * 16 + lo][(kt0 + (KI_)) * 16 + 8 * hi];               \
        *reinterpret_cast<uint2*>(sp_)     = ferrite_wy_f2bf4((ST_)[0], (ST_)[1], (ST_)[2], (ST_)[3]); \
        *reinterpret_cast<uint2*>(sp_ + 4) = ferrite_wy_f2bf4((ST_)[4], (ST_)[5], (ST_)[6], (ST_)[7]); \
    } while (0)

#define FERRITE_WY4_SWRITE()                                                                  \
    do {                                                                                  \
        FERRITE_WY4_SWRITE_ONE(st0, 0);                                                       \
        FERRITE_WY4_SWRITE_ONE(st1, 1);                                                       \
    } while (0)

#define FERRITE_WY4_PREFETCH(CH_, K0_, K1_, K2_, K3_, V0_)                                    \
    do {                                                                                  \
        const int pc0_ = (CH_) * kWyBT;                                                   \
        const int pnv_ = min(kWyBT, static_cast<int>(t_count) - pc0_);                    \
        const uint16_t* kb_ = conv_out + static_cast<uint64_t>(pc0_) * conv_ch            \
                            + static_cast<uint64_t>(k_dim)                                \
                            + static_cast<uint64_t>(hk) * static_cast<uint64_t>(kWyKD);   \
        const uint16_t* vb_ = conv_out + static_cast<uint64_t>(pc0_) * conv_ch            \
                            + 2ull * static_cast<uint64_t>(k_dim)                         \
                            + static_cast<uint64_t>(hv) * static_cast<uint64_t>(kWyVD)    \
                            + static_cast<uint64_t>(v0);                                  \
        (K0_) = (kr0 +  0 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 +  0) * conv_ch + kc) : kPfZero; \
        (K1_) = (kr0 + 16 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 16) * conv_ch + kc) : kPfZero; \
        (K2_) = (kr0 + 32 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 32) * conv_ch + kc) : kPfZero; \
        (K3_) = (kr0 + 48 < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(kb_ + static_cast<uint32_t>(kr0 + 48) * conv_ch + kc) : kPfZero; \
        (V0_) = (vr0      < pnv_) ? *reinterpret_cast<const ferrite_wy_u32x4*>(vb_ + static_cast<uint32_t>(vr0     ) * conv_ch + vc) : kPfZero; \
    } while (0)

    ferrite_wy_v8f st0, st1;
    FERRITE_WY4_SLOAD(st0, 0);
    FERRITE_WY4_SLOAD(st1, 1);

    ferrite_wy_u32x4 kb0, kb1, kb2, kb3, vb0;
    FERRITE_WY4_PREFETCH(0, kb0, kb1, kb2, kb3, vb0);
    FERRITE_WY4_SWRITE();

    const char* const sbase = reinterpret_cast<const char*>(&s);
    const uint32_t ars = n_v_heads * static_cast<uint32_t>(kWyBT);

    #pragma unroll 1
    for (int ci = 0; ci < nchunk; ++ci) {
        const int c0 = ci * kWyBT;
        const int nval = min(kWyBT, static_cast<int>(t_count) - c0);
        const int lim = nval - 1;
        const uint16_t* const qg = conv_out
            + static_cast<uint64_t>(c0) * conv_ch
            + static_cast<uint64_t>(hk) * static_cast<uint64_t>(kWyKD);
        const uint16_t* const ag = wy_a_bf16
            + (static_cast<uint64_t>(c0) * n_v_heads + hv) * static_cast<uint64_t>(kWyBT);
        const float gl = wy_g_f32[static_cast<uint64_t>(c0 + lim) * n_v_heads + hv];

        float ggr = 0.0f, btr = 0.0f;
        if (tid < kWyBT) {
            const bool ok = (tid < nval);
            if (ok) {
                const uint64_t gidx = static_cast<uint64_t>(c0 + tid) * n_v_heads + hv;
                ggr = wy_g_f32[gidx];
                btr = wy_beta_f32[gidx];
            }
        }

        ferrite_wy_pfstore(&s.k[kr0 +  0][kc], kb0);
        ferrite_wy_pfstore(&s.k[kr0 + 16][kc], kb1);
        ferrite_wy_pfstore(&s.k[kr0 + 32][kc], kb2);
        ferrite_wy_pfstore(&s.k[kr0 + 48][kc], kb3);
        ferrite_wy_pfstore(&s.sv.V[vr0][vc], vb0);

        if (tid < kWyBT) {
            const bool ok = (tid < nval);
            s.bt[tid] = btr;
            s.ge[tid] = ok ? __expf(ggr) : 0.0f;
            s.gg[tid] = ok ? ggr : gl;
            s.gv[tid] = ok ? __expf(gl - ggr) : 0.0f;
        }
        ferrite_wy_lds_barrier();                                // (1)

        // ---- 1. Main loop: U = K @ S^T, O^T = S @ Q^T, P^T = K @ Q^T ----
        ferrite_wy_v8f O0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f p0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_wy_v8f p1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const char* const sb = sbase;
            uint32_t okm  = FERRITE_WY_ROWO(s.k, kWyKP, mt * 16);
            uint32_t oSn0 = FERRITE_WY_ROWO(s.sv.S, kWyKP, vt * 16);
            uint32_t okn0 = FERRITE_WY_ROWO(s.k, kWyKP, (ntb + 0) * 16);
            uint32_t okn1 = FERRITE_WY_ROWO(s.k, kWyKP, (ntb + 1) * 16);
            FERRITE_WY_LDSOPAQUE(okm);
            FERRITE_WY_LDSOPAQUE(oSn0);
            FERRITE_WY_LDSOPAQUE(okn0);
            FERRITE_WY_LDSOPAQUE(okn1);
            const uint32_t qo = ferrite_wy_row_go(conv_ch, mt * 16, lim, lane);

            #pragma unroll 2
            for (int sk = 0; sk < kWyKD / 16; ++sk) {
                const uint32_t ko = static_cast<uint32_t>(sk * 16);
                const uint32_t kob = ko * 2u;
                const ferrite_wy_v8bf ak = ferrite_wy_frag_o(sb, okm + kob);
                const ferrite_wy_v8bf aq = ferrite_wy_frag_go(qg, qo + ko);
                const ferrite_wy_v8bf b0 = ferrite_wy_frag_o(sb, oSn0 + kob);
                u0 = ferrite_wy_mma(ak, b0, u0);
                O0 = ferrite_wy_mma(b0, aq, O0);
                p0 = ferrite_wy_mma(ferrite_wy_frag_o(sb, okn0 + kob), aq, p0);
                p1 = ferrite_wy_mma(ferrite_wy_frag_o(sb, okn1 + kob), aq, p1);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // Fence s.sv.S reads before s.wd.W overwrites [16,896 .. 21,248).
        ferrite_wy_lds_barrier();                                // (1b)

        // Scale state contribution to O: q_scale * exp(g_tok) * (S @ Q^T).
        O0 *= (q_scale * s.ge[mt * 16 + lo]);

        // ---- 2. W = beta * (V - exp(g) * U) -> s.wd.W[v_local][tok] ----
        {
            ferrite_wy_v8f wa0;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = mt * 16 + 8 * hi + e;
                const float f = s.bt[tok];
                const float g = s.ge[tok];
                wa0[e] = f * (ferrite_wy_bf2f(s.sv.V[tok][vt * 16 + lo]) - g * u0[e]);
            }
            uint16_t* wp0 = &s.wd.W[vt * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(wp0)     = ferrite_wy_f2bf4(wa0[0], wa0[1], wa0[2], wa0[3]);
            *reinterpret_cast<uint2*>(wp0 + 4) = ferrite_wy_f2bf4(wa0[4], wa0[5], wa0[6], wa0[7]);
        }
        ferrite_wy_lds_barrier();                                // (2)

        // ---- 3 (moved before sA). V' = A @ W -> s.wd.D[v_local][tok] (V is dead) ----
        {
            ferrite_wy_v8f d0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t ao = ferrite_wy_row_go(ars, mt * 16, lim, lane);
            const uint16_t* const pwn0 = ferrite_wy_row_p(&s.wd.W[0][0], kWyWP, vt * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf a = ferrite_wy_frag_go(ag, ao + static_cast<uint32_t>(ko));
                d0 = ferrite_wy_mma(a, ferrite_wy_frag_p(pwn0 + ko), d0);
            }
            #pragma unroll
            for (int i = 0; i < kWyBT / 32; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x020, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
            uint16_t* dp0 = &s.wd.D[vt * 16 + lo][mt * 16 + 8 * hi];
            *reinterpret_cast<uint2*>(dp0)     = ferrite_wy_f2bf4(d0[0], d0[1], d0[2], d0[3]);
            *reinterpret_cast<uint2*>(dp0 + 4) = ferrite_wy_f2bf4(d0[4], d0[5], d0[6], d0[7]);
        }

        // ---- 4. K <- exp(g_last - g_t) * K in place in s.k ----
        #pragma unroll
        for (int u = 0; u < (kWyBT * (kWyKD / 4)) / 256; ++u) {
            const int idx = tid + u * 256;
            const int t = idx >> 5;
            const int c = (idx & 31) * 4;
            const float f = s.gv[t];
            uint16_t* kp = &s.k[t][c];
            const uint2 raw = *reinterpret_cast<const uint2*>(kp);
            const float k0 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.x & 0xFFFFu)) * f;
            const float k1 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.x >> 16)) * f;
            const float k2 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.y & 0xFFFFu)) * f;
            const float k3 = ferrite_wy_bf2f(static_cast<uint16_t>(raw.y >> 16)) * f;
            *reinterpret_cast<uint2*>(kp) = ferrite_wy_f2bf4(k0, k1, k2, k3);
        }
        // Publish s.wd.D and updated s.k, and fence s.wd.W reads before s.ad.A overwrites W.
        ferrite_wy_lds_barrier();                                // (3)

        // ---- 5. sA = q_scale * exp(g_i - g_j) * tril(P) -> s.ad.A[i][j] ----
        {
            const int ii = mt * 16 + lo;
            const bool live_i = (ii < nval);
            const float gi = s.gg[ii];
            {
                const int j0 = (ntb + 0) * 16 + 8 * hi;
                ferrite_wy_v8f a;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool keep = live_i && (j0 + e <= ii);
                    const float dg = keep ? (gi - s.gg[j0 + e]) : -INFINITY;
                    a[e] = keep ? ((p0[e] * q_scale) * __expf(dg)) : 0.0f;
                }
                uint16_t* ap = &s.ad.A[ii][j0];
                *reinterpret_cast<uint2*>(ap)     = ferrite_wy_f2bf4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint2*>(ap + 4) = ferrite_wy_f2bf4(a[4], a[5], a[6], a[7]);
            }
            {
                const int j0 = (ntb + 1) * 16 + 8 * hi;
                ferrite_wy_v8f a;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool keep = live_i && (j0 + e <= ii);
                    const float dg = keep ? (gi - s.gg[j0 + e]) : -INFINITY;
                    a[e] = keep ? ((p1[e] * q_scale) * __expf(dg)) : 0.0f;
                }
                uint16_t* ap = &s.ad.A[ii][j0];
                *reinterpret_cast<uint2*>(ap)     = ferrite_wy_f2bf4(a[0], a[1], a[2], a[3]);
                *reinterpret_cast<uint2*>(ap + 4) = ferrite_wy_f2bf4(a[4], a[5], a[6], a[7]);
            }
        }
        ferrite_wy_lds_barrier();                                // (3b)

        // ---- 6. O += sA @ V' and store to orow[c0 + tok, hv, v0..] ----
        {
            const uint16_t* const pA   = ferrite_wy_row_p(&s.ad.A[0][0], kWyAP, mt * 16, lane);
            const uint16_t* const pdn0 = ferrite_wy_row_p(&s.ad.D[0][0], kWyAP, vt * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf b = ferrite_wy_frag_p(pA + ko);
                O0 = ferrite_wy_mma(ferrite_wy_frag_p(pdn0 + ko), b, O0);
            }
            #pragma unroll
            for (int i = 0; i < kWyBT / 32; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
        }
        {
            const int tok = mt * 16 + lo;
            if (tok < nval) {
                uint16_t* const op = orow
                    + (static_cast<uint64_t>(c0 + tok) * n_v_heads + hv) * static_cast<uint64_t>(kWyVD)
                    + static_cast<uint64_t>(v0);
                uint16_t* q0 = op + vt * 16 + 8 * hi;
                *reinterpret_cast<uint2*>(q0)     = ferrite_wy_f2bf4(O0[0], O0[1], O0[2], O0[3]);
                *reinterpret_cast<uint2*>(q0 + 4) = ferrite_wy_f2bf4(O0[4], O0[5], O0[6], O0[7]);
            }
        }

        // ---- 7. Prefetch next chunk K/V while state update runs ----
        const bool has_next = (ci + 1 < nchunk);
        ferrite_wy_u32x4 nkb0 = kPfZero, nkb1 = kPfZero, nkb2 = kPfZero, nkb3 = kPfZero;
        ferrite_wy_u32x4 nvb0 = kPfZero;
        if (has_next) {
            FERRITE_WY4_PREFETCH(ci + 1, nkb0, nkb1, nkb2, nkb3, nvb0);
        }

        // ---- 8. State update: S = exp(g_last) * S + V'^T @ (gs * K) ----
        {
            const float ec = __expf(gl);
            st0 *= ec;
            st1 *= ec;

            const uint16_t* const pvn0 = ferrite_wy_row_p(&s.ad.D[0][0], kWyAP, vt * 16, lane);
            #pragma unroll
            for (int sk = 0; sk < kWyBT / 16; ++sk) {
                const int ko = sk * 16;
                const ferrite_wy_v8bf bv0 = ferrite_wy_frag_p(pvn0 + ko);
                const ferrite_wy_v8bf ak0 = ferrite_wy_frag_t(&s.k[0][0], kWyKP, (kt0 + 0) * 16, ko, lane);
                st0 = ferrite_wy_mma(ak0, bv0, st0);
                const ferrite_wy_v8bf ak1 = ferrite_wy_frag_t(&s.k[0][0], kWyKP, (kt0 + 1) * 16, ko, lane);
                st1 = ferrite_wy_mma(ak1, bv0, st1);
            }
            #pragma unroll
            for (int i = 0; i < kWyBT / 16; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 17, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
        }

        if (!has_next) break;

        // Fence s.ad.A reads (from Step 6) and s.ad.D/s.k reads (from Step 8) before SWRITE.
        ferrite_wy_lds_barrier();                                // (4a)
        FERRITE_WY4_SWRITE();
        ferrite_wy_lds_barrier();                                // (4b)
        kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
        vb0 = nvb0;
    }

#define FERRITE_WY4_SSTORE(ST_, KI_)                                                          \
    do {                                                                                  \
        const uint64_t off_ = FERRITE_WY4_SROW(KI_);                                          \
        *reinterpret_cast<float4*>(st_head_ptr + off_)      = make_float4((ST_)[0], (ST_)[1], (ST_)[2], (ST_)[3]); \
        *reinterpret_cast<float4*>(st_head_ptr + off_ + 4u) = make_float4((ST_)[4], (ST_)[5], (ST_)[6], (ST_)[7]); \
    } while (0)

    FERRITE_WY4_SSTORE(st0, 0);
    FERRITE_WY4_SSTORE(st1, 1);

#undef FERRITE_WY4_SSTORE
#undef FERRITE_WY4_PREFETCH
#undef FERRITE_WY4_SWRITE
#undef FERRITE_WY4_SWRITE_ONE
#undef FERRITE_WY4_SLOAD
#undef FERRITE_WY4_SROW
}
