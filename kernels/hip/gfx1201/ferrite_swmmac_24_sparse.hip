#include "ferrite_common.h"

// Module #4A: Native RDNA 4 (gfx1201) 2:4 Structured-Sparse SWMMAC GEMM Kernels
// for Hyper-Tree 16..128-Token Verification and Wide Prefill Projections.
//
// Two zero-spill, zero-LDS, 100%-coalesced fragment-order kernels drop-in compatible
// with `ferrite_wmma_fp8_gemm_64cu`'s `[n_dim, T_pad]` feature-major f32 output and
// per-128-K group activation scaling:
//
// 1. `ferrite_swmmac_24_fp8_gemm_64cu`:
//    - Uses `__builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32` (630 TFLOPS peak class,
//      2x the K-depth and 2x the compute rate of dense 16x16x16 FP8 WMMA).
//    - Weight VRAM: `w_comp [n_tiles, k/32, 256 B]` + `w_idx [n_tiles, k/32, 64 B]`
//      = 320 B per 16x32 tile (1.60x smaller than dense FP8, 3.20x smaller than BF16).
//    - Only 4 SWMMAC steps per 128-K scale group (vs 8 dense WMMA steps) and 0 LDS barriers.
//
// 2. `ferrite_swmmac_24_iu4_gemm_64cu`:
//    - Uses `__builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32` (1,220 TOPS peak class,
//      4x the K-depth and 4x the compute rate of dense 16x16x16 FP8 WMMA).
//    - Weight VRAM: `w_comp [n_tiles, k/64, 256 B]` + `w_idx [n_tiles, k/64, 128 B]`
//      = 384 B per 16x64 tile (2.67x smaller than dense FP8, 5.33x smaller than BF16).
//    - Only 2 SWMMAC steps per 128-K scale group and 0 LDS barriers.
//
// Verified gfx1201 SWMMAC lane map (r = lane & 15, half = lane >> 4):
//   - A (compressed weights, 2 VGPRs / 8 B per lane): row `r`, K-half `half`.
//   - B (dense activations, 4 VGPRs / 16 B per lane): token `r`, K-half `half`.
//   - idx (2:4 metadata): row `r`, K-half `half` (16-bit duplicated to u32 for FP8;
//     full 32-bit for INT4 covering 16 x 2-bit indices across K-half = 32).
//   - C/D (8 VGPRs per lane): slot `j` (0..7) = D[feature = ft*16 + half*8 + j, token = tt*16 + r].
//
// Grid layout:
//   - Block = 128 threads (4 Wave32 warps).
//   - Each wave computes 2 feature tiles (32 output rows) x 16 tokens for 2x X register reuse.
//   - Each workgroup owns 8 feature tiles (128 output rows) x 16 tokens ->
//     grid = (ceil(n_dim / 128), ceil(n_tokens / 16), 1).
//
// Zero-spill compliance (ADR 0003): no stack arrays, strictly named ext_vector_type
// registers, 0 B LDS, 0 B private segment.

typedef int   ferrite_sw_a2v  __attribute__((ext_vector_type(2)));
typedef int   ferrite_sw_b4v  __attribute__((ext_vector_type(4)));
typedef float ferrite_sw_f8v  __attribute__((ext_vector_type(8)));
typedef int   ferrite_sw_i8v  __attribute__((ext_vector_type(8)));

// ---- 1. 2:4 Structured-Sparse FP8 SWMMAC Projection (K=32/step, 128-K group scale) --------
//
// Fragment-order planes:
//   w_comp   [n_tiles, k_steps_32, 32, 8 B]  (256 B per tile-step; lane l loads 8 B at offset l*8)
//   w_idx    [n_tiles, k_steps_32, 32] u16   (64 B per tile-step; lane l loads u16 at offset l)
//   x_fp8    [T, k_dim] u8                   (dense OCP E4M3 activations, row-major)
//   x_scales [T, k_dim / 128] f32            (per-128-K activation group scales)
//   w_scales [n_tiles] f32                   (per-16-row feature-tile weight scales)
//   out      [n_dim, T_pad] f32              (feature-major, identical to ferrite_wmma_fp8_gemm_64cu)
extern "C" __global__ __launch_bounds__(128)
void ferrite_swmmac_24_fp8_gemm_64cu(
    const uint8_t*  __restrict__ w_comp,
    const uint16_t* __restrict__ w_idx,
    const uint8_t*  __restrict__ x_fp8,
    const float*    __restrict__ x_scales,
    const float*    __restrict__ w_scales,
    float*          __restrict__ out,
    uint32_t n_tokens,
    uint32_t k_dim,
    uint32_t n_dim
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;   // 0..3
    const uint32_t r    = lane & 15u;         // token within 16-token tile
    const uint32_t half = lane >> 4;          // 0 or 1

    const uint32_t n_tiles    = n_dim >> 4;
    const uint32_t k_steps_32 = k_dim >> 5;
    const uint32_t k_groups   = k_dim >> 7;   // k_dim / 128
    const uint32_t t_tiles    = (n_tokens + 15u) >> 4;
    const uint32_t tpad       = t_tiles * 16u;

    const uint32_t ft0 = (blockIdx.x * 4u + wave) * 2u;
    const uint32_t ft1 = ft0 + 1u;
    const uint32_t tt  = blockIdx.y;
    if (n_tokens == 0u || k_dim == 0u || n_dim == 0u || (k_dim & 127u) != 0u || (n_dim & 15u) != 0u || ft0 >= n_tiles || tt >= t_tiles) return;

    const bool has_ft1 = (ft1 < n_tiles);
    const uint32_t tok = min(tt * 16u + r, n_tokens - 1u);

    const float ws0 = w_scales[ft0];
    const float ws1 = has_ft1 ? w_scales[ft1] : 0.0f;

    const uint8_t*  wp0 = w_comp + static_cast<uint64_t>(ft0) * k_steps_32 * 256u + lane * 8u;
    const uint8_t*  wp1 = has_ft1
        ? (w_comp + static_cast<uint64_t>(ft1) * k_steps_32 * 256u + lane * 8u)
        : wp0;
    const uint16_t* ip0 = w_idx + static_cast<uint64_t>(ft0) * k_steps_32 * 32u + lane;
    const uint16_t* ip1 = has_ft1
        ? (w_idx + static_cast<uint64_t>(ft1) * k_steps_32 * 32u + lane)
        : ip0;

    const uint8_t* xp = x_fp8 + static_cast<uint64_t>(tok) * k_dim + half * 16u;
    const float* xsp  = x_scales + static_cast<uint64_t>(tok) * k_groups;

    ferrite_sw_f8v out0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_sw_f8v out1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 128-K group loop: 4 SWMMAC K=32 steps per group, then 1 fused scale fold.
    for (uint32_t kg = 0; kg < k_groups; ++kg) {
        const uint32_t ks_base = kg << 2;
        ferrite_sw_f8v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_sw_f8v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t ks = ks_base + s;
            const uint4 xv = *reinterpret_cast<const uint4*>(xp + (static_cast<uint64_t>(ks) << 5));
            ferrite_sw_b4v bf;
            bf[0] = static_cast<int>(xv.x);
            bf[1] = static_cast<int>(xv.y);
            bf[2] = static_cast<int>(xv.z);
            bf[3] = static_cast<int>(xv.w);

            const uint2 wv0 = *reinterpret_cast<const uint2*>(wp0 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af0;
            af0[0] = static_cast<int>(wv0.x);
            af0[1] = static_cast<int>(wv0.y);
            uint32_t m0 = static_cast<uint32_t>(ip0[static_cast<uint64_t>(ks) * 32u]);
            m0 |= (m0 << 16);

            const uint2 wv1 = *reinterpret_cast<const uint2*>(wp1 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af1;
            af1[0] = static_cast<int>(wv1.x);
            af1[1] = static_cast<int>(wv1.y);
            uint32_t m1 = static_cast<uint32_t>(ip1[static_cast<uint64_t>(ks) * 32u]);
            m1 |= (m1 << 16);

            raw0 = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(af0, bf, raw0, m0);
            raw1 = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(af1, bf, raw1, m1);
        }

        const float xsc = xsp[kg];
        const float s0  = ws0 * xsc;
        const float s1  = ws1 * xsc;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            out0[j] = fmaf(raw0[j], s0, out0[j]);
            out1[j] = fmaf(raw1[j], s1, out1[j]);
        }
    }

    // Epilogue: feature-major [n_dim, T_pad], exact match with ferrite_wmma_fp8_gemm_64cu.
    const uint32_t out_col = tt * 16u + r;
    float* ob0 = out + (static_cast<uint64_t>(ft0) * 16u + half * 8u) * tpad + out_col;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        ob0[static_cast<uint64_t>(j) * tpad] = out0[j];
    }
    if (has_ft1) {
        float* ob1 = out + (static_cast<uint64_t>(ft1) * 16u + half * 8u) * tpad + out_col;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            ob1[static_cast<uint64_t>(j) * tpad] = out1[j];
        }
    }
}

// ---- 2. 2:4 Structured-Sparse INT4 SWMMAC Projection (K=64/step, 128-K group scale) -------
//
// Fragment-order planes:
//   w_comp   [n_tiles, k_steps_64, 32, 8 B]  (256 B per tile-step; 16 signed int4s per lane)
//   w_idx    [n_tiles, k_steps_64, 32] u32   (128 B per tile-step; 16 x 2-bit indices per lane)
//   x_i4     [T, k_dim / 2] u8               (dense packed signed int4 activations, 2 values/byte)
//   x_scales [T, k_dim / 128] f32            (per-128-K activation group scales)
//   w_scales [n_tiles] f32                   (per-16-row feature-tile weight scales)
//   out      [n_dim, T_pad] f32              (feature-major, identical to ferrite_wmma_fp8_gemm_64cu)
extern "C" __global__ __launch_bounds__(128)
void ferrite_swmmac_24_iu4_gemm_64cu(
    const uint8_t*  __restrict__ w_comp,
    const uint32_t* __restrict__ w_idx,
    const uint8_t*  __restrict__ x_i4,
    const float*    __restrict__ x_scales,
    const float*    __restrict__ w_scales,
    float*          __restrict__ out,
    uint32_t n_tokens,
    uint32_t k_dim,
    uint32_t n_dim
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t r    = lane & 15u;
    const uint32_t half = lane >> 4;

    const uint32_t n_tiles    = n_dim >> 4;
    const uint32_t k_steps_64 = k_dim >> 6;
    const uint32_t k_groups   = k_dim >> 7;   // k_dim / 128
    const uint32_t x_stride   = k_dim >> 1;   // K/2 bytes per token
    const uint32_t t_tiles    = (n_tokens + 15u) >> 4;
    const uint32_t tpad       = t_tiles * 16u;

    const uint32_t ft0 = (blockIdx.x * 4u + wave) * 2u;
    const uint32_t ft1 = ft0 + 1u;
    const uint32_t tt  = blockIdx.y;
    if (n_tokens == 0u || k_dim == 0u || n_dim == 0u || (k_dim & 127u) != 0u || (n_dim & 15u) != 0u || ft0 >= n_tiles || tt >= t_tiles) return;

    const bool has_ft1 = (ft1 < n_tiles);
    const uint32_t tok = min(tt * 16u + r, n_tokens - 1u);

    const float ws0 = w_scales[ft0];
    const float ws1 = has_ft1 ? w_scales[ft1] : 0.0f;

    const uint8_t*  wp0 = w_comp + static_cast<uint64_t>(ft0) * k_steps_64 * 256u + lane * 8u;
    const uint8_t*  wp1 = has_ft1
        ? (w_comp + static_cast<uint64_t>(ft1) * k_steps_64 * 256u + lane * 8u)
        : wp0;
    const uint32_t* ip0 = w_idx + static_cast<uint64_t>(ft0) * k_steps_64 * 32u + lane;
    const uint32_t* ip1 = has_ft1
        ? (w_idx + static_cast<uint64_t>(ft1) * k_steps_64 * 32u + lane)
        : ip0;

    const uint8_t* xp = x_i4 + static_cast<uint64_t>(tok) * x_stride + half * 16u;
    const float* xsp  = x_scales + static_cast<uint64_t>(tok) * k_groups;

    ferrite_sw_f8v out0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_sw_f8v out1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 128-K group loop: ONLY 2 SWMMAC K=64 steps per group, then 1 fused scale fold!
    for (uint32_t kg = 0; kg < k_groups; ++kg) {
        const uint32_t ks_base = kg << 1;
        ferrite_sw_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_sw_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (uint32_t s = 0; s < 2u; ++s) {
            const uint32_t ks = ks_base + s;
            const uint4 xv = *reinterpret_cast<const uint4*>(xp + (static_cast<uint64_t>(ks) << 5));
            ferrite_sw_b4v bf;
            bf[0] = static_cast<int>(xv.x);
            bf[1] = static_cast<int>(xv.y);
            bf[2] = static_cast<int>(xv.z);
            bf[3] = static_cast<int>(xv.w);

            const uint2 wv0 = *reinterpret_cast<const uint2*>(wp0 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af0;
            af0[0] = static_cast<int>(wv0.x);
            af0[1] = static_cast<int>(wv0.y);
            const uint32_t m0 = ip0[static_cast<uint64_t>(ks) * 32u];

            const uint2 wv1 = *reinterpret_cast<const uint2*>(wp1 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af1;
            af1[0] = static_cast<int>(wv1.x);
            af1[1] = static_cast<int>(wv1.y);
            const uint32_t m1 = ip1[static_cast<uint64_t>(ks) * 32u];

            raw0 = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(true, af0, true, bf, raw0, m0, false);
            raw1 = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(true, af1, true, bf, raw1, m1, false);
        }

        const float xsc = xsp[kg];
        const float s0  = ws0 * xsc;
        const float s1  = ws1 * xsc;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            out0[j] = fmaf(static_cast<float>(raw0[j]), s0, out0[j]);
            out1[j] = fmaf(static_cast<float>(raw1[j]), s1, out1[j]);
        }
    }

    const uint32_t out_col = tt * 16u + r;
    float* ob0 = out + (static_cast<uint64_t>(ft0) * 16u + half * 8u) * tpad + out_col;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        ob0[static_cast<uint64_t>(j) * tpad] = out0[j];
    }
    if (has_ft1) {
        float* ob1 = out + (static_cast<uint64_t>(ft1) * 16u + half * 8u) * tpad + out_col;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            ob1[static_cast<uint64_t>(j) * tpad] = out1[j];
        }
    }
}

__device__ __forceinline__ uint4 pack_f8v_to_bf16x8(ferrite_sw_f8v v) {
    uint4 p;
    p.x = static_cast<uint32_t>(ferrite_f32_to_bf16(v[0]))
        | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[1])) << 16);
    p.y = static_cast<uint32_t>(ferrite_f32_to_bf16(v[2]))
        | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[3])) << 16);
    p.z = static_cast<uint32_t>(ferrite_f32_to_bf16(v[4]))
        | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[5])) << 16);
    p.w = static_cast<uint32_t>(ferrite_f32_to_bf16(v[6]))
        | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[7])) << 16);
    return p;
}

__device__ __forceinline__ int ferrite_pack_i8x4_to_e4m3x4(uint32_t w) {
    const float v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
    const float v1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
    const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
    const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0u, false) & 0xFFFFu;
    const uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, 0u, false) & 0xFFFFu;
    return static_cast<int>(lo | (hi << 16));
}

// ---- 3. Row-Major BF16 `[T, n_dim]` Drop-In Exact-Trunk 2:4 Sparse FP8 SWMMAC -------------
// Writes directly into `exact.qkv_bf16` (`[T, n_dim]` BF16, 1 coalesced 16-B store per tile)
// with strict `out_col < n_tokens` guard for `ExactGdnInProj` (`ssm_inz`) & `ExactQsaQgProj` (`attn_qg`).
extern "C" __global__ __launch_bounds__(128)
void ferrite_swmmac_24_fp8_gemm_bf16_64cu(
    const uint8_t*  __restrict__ w_comp,
    const uint16_t* __restrict__ w_idx,
    const int8_t*   __restrict__ x_i8,
    const float*    __restrict__ x_scales,
    const float*    __restrict__ w_scales,
    uint16_t*       __restrict__ out_bf16,
    uint32_t n_tokens,
    uint32_t k_dim,
    uint32_t n_dim
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t r    = lane & 15u;
    const uint32_t half = lane >> 4;

    const uint32_t n_tiles    = n_dim >> 4;
    const uint32_t k_steps_32 = k_dim >> 5;
    const uint32_t k_groups   = k_dim >> 7;
    const uint32_t t_tiles    = (n_tokens + 15u) >> 4;

    const uint32_t ft0 = (blockIdx.x * 4u + wave) * 2u;
    const uint32_t ft1 = ft0 + 1u;
    const uint32_t tt  = blockIdx.y;
    if (n_tokens == 0u || k_dim == 0u || n_dim == 0u || (k_dim & 127u) != 0u || (n_dim & 15u) != 0u || ft0 >= n_tiles || tt >= t_tiles) return;

    const bool has_ft1 = (ft1 < n_tiles);
    const uint32_t out_col = tt * 16u + r;
    const uint32_t tok = min(out_col, n_tokens - 1u);

    const float ws0 = w_scales[ft0];
    const float ws1 = has_ft1 ? w_scales[ft1] : 0.0f;

    const uint8_t*  wp0 = w_comp + static_cast<uint64_t>(ft0) * k_steps_32 * 256u + lane * 8u;
    const uint8_t*  wp1 = has_ft1
        ? (w_comp + static_cast<uint64_t>(ft1) * k_steps_32 * 256u + lane * 8u)
        : wp0;
    const uint16_t* ip0 = w_idx + static_cast<uint64_t>(ft0) * k_steps_32 * 32u + lane;
    const uint16_t* ip1 = has_ft1
        ? (w_idx + static_cast<uint64_t>(ft1) * k_steps_32 * 32u + lane)
        : ip0;

    const int8_t* xp = x_i8 + static_cast<uint64_t>(tok) * k_dim + half * 16u;
    const float* xsp  = x_scales + static_cast<uint64_t>(tok) * k_groups;

    ferrite_sw_f8v out0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_sw_f8v out1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kg = 0; kg < k_groups; ++kg) {
        const uint32_t ks_base = kg << 2;
        ferrite_sw_f8v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_sw_f8v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t ks = ks_base + s;
            const uint4 xv = *reinterpret_cast<const uint4*>(xp + (static_cast<uint64_t>(ks) << 5));
            ferrite_sw_b4v bf;
            bf[0] = ferrite_pack_i8x4_to_e4m3x4(xv.x);
            bf[1] = ferrite_pack_i8x4_to_e4m3x4(xv.y);
            bf[2] = ferrite_pack_i8x4_to_e4m3x4(xv.z);
            bf[3] = ferrite_pack_i8x4_to_e4m3x4(xv.w);

            const uint2 wv0 = *reinterpret_cast<const uint2*>(wp0 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af0;
            af0[0] = static_cast<int>(wv0.x);
            af0[1] = static_cast<int>(wv0.y);
            uint32_t m0 = static_cast<uint32_t>(ip0[static_cast<uint64_t>(ks) * 32u]);
            m0 |= (m0 << 16);

            const uint2 wv1 = *reinterpret_cast<const uint2*>(wp1 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af1;
            af1[0] = static_cast<int>(wv1.x);
            af1[1] = static_cast<int>(wv1.y);
            uint32_t m1 = static_cast<uint32_t>(ip1[static_cast<uint64_t>(ks) * 32u]);
            m1 |= (m1 << 16);

            raw0 = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(af0, bf, raw0, m0);
            raw1 = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(af1, bf, raw1, m1);
        }

        const float xsc = xsp[kg];
        const float s0  = ws0 * xsc;
        const float s1  = ws1 * xsc;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            out0[j] = fmaf(raw0[j], s0, out0[j]);
            out1[j] = fmaf(raw1[j], s1, out1[j]);
        }
    }

    if (out_col < n_tokens) {
        uint16_t* row_ptr = out_bf16 + static_cast<uint64_t>(out_col) * n_dim;
        *reinterpret_cast<uint4*>(row_ptr + ft0 * 16u + half * 8u) = pack_f8v_to_bf16x8(out0);
        if (has_ft1) {
            *reinterpret_cast<uint4*>(row_ptr + ft1 * 16u + half * 8u) = pack_f8v_to_bf16x8(out1);
        }
    }
}

// ---- 4. Row-Major BF16 `[T, n_dim]` Drop-In Exact-Trunk 2:4 Sparse INT4 SWMMAC ------------
__device__ __forceinline__ uint32_t ferrite_quant_i8_to_i4_nibble(int8_t v) {
    const float scaled = static_cast<float>(v) * (7.0f / 127.0f);
    const int q = max(-7, min(7, static_cast<int>(rintf(scaled))));
    return static_cast<uint32_t>(q) & 0xFu;
}

__device__ __forceinline__ int ferrite_pack_i8x8_to_i4x8(uint32_t w0, uint32_t w1) {
    uint32_t p = ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>(w0 & 0xFFu));
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w0 >> 8) & 0xFFu)) << 4;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w0 >> 16) & 0xFFu)) << 8;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w0 >> 24) & 0xFFu)) << 12;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>(w1 & 0xFFu)) << 16;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w1 >> 8) & 0xFFu)) << 20;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w1 >> 16) & 0xFFu)) << 24;
    p |= ferrite_quant_i8_to_i4_nibble(static_cast<int8_t>((w1 >> 24) & 0xFFu)) << 28;
    return static_cast<int>(p);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_swmmac_24_iu4_gemm_bf16_64cu(
    const uint8_t*  __restrict__ w_comp,
    const uint32_t* __restrict__ w_idx,
    const int8_t*   __restrict__ x_i8,
    const float*    __restrict__ x_scales,
    const float*    __restrict__ w_scales,
    uint16_t*       __restrict__ out_bf16,
    uint32_t n_tokens,
    uint32_t k_dim,
    uint32_t n_dim
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t r    = lane & 15u;
    const uint32_t half = lane >> 4;

    const uint32_t n_tiles    = n_dim >> 4;
    const uint32_t k_steps_64 = k_dim >> 6;
    const uint32_t k_groups   = k_dim >> 7;
    const uint32_t t_tiles    = (n_tokens + 15u) >> 4;

    const uint32_t ft0 = (blockIdx.x * 4u + wave) * 2u;
    const uint32_t ft1 = ft0 + 1u;
    const uint32_t tt  = blockIdx.y;
    if (n_tokens == 0u || k_dim == 0u || n_dim == 0u || (k_dim & 127u) != 0u || (n_dim & 15u) != 0u || ft0 >= n_tiles || tt >= t_tiles) return;

    const bool has_ft1 = (ft1 < n_tiles);
    const uint32_t out_col = tt * 16u + r;
    const uint32_t tok = min(out_col, n_tokens - 1u);

    const float ws0 = w_scales[ft0];
    const float ws1 = has_ft1 ? w_scales[ft1] : 0.0f;

    const uint8_t*  wp0 = w_comp + static_cast<uint64_t>(ft0) * k_steps_64 * 256u + lane * 8u;
    const uint8_t*  wp1 = has_ft1
        ? (w_comp + static_cast<uint64_t>(ft1) * k_steps_64 * 256u + lane * 8u)
        : wp0;
    const uint32_t* ip0 = w_idx + static_cast<uint64_t>(ft0) * k_steps_64 * 32u + lane;
    const uint32_t* ip1 = has_ft1
        ? (w_idx + static_cast<uint64_t>(ft1) * k_steps_64 * 32u + lane)
        : ip0;

    const int8_t* xp = x_i8 + static_cast<uint64_t>(tok) * k_dim + half * 32u;
    const float* xsp  = x_scales + static_cast<uint64_t>(tok) * k_groups;

    ferrite_sw_f8v out0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_sw_f8v out1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kg = 0; kg < k_groups; ++kg) {
        const uint32_t ks_base = kg << 1;
        ferrite_sw_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_sw_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (uint32_t s = 0; s < 2u; ++s) {
            const uint32_t ks = ks_base + s;
            const int8_t* xk = xp + (static_cast<uint64_t>(ks) << 6);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xk);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xk + 16u);
            ferrite_sw_b4v bf;
            bf[0] = ferrite_pack_i8x8_to_i4x8(xv0.x, xv0.y);
            bf[1] = ferrite_pack_i8x8_to_i4x8(xv0.z, xv0.w);
            bf[2] = ferrite_pack_i8x8_to_i4x8(xv1.x, xv1.y);
            bf[3] = ferrite_pack_i8x8_to_i4x8(xv1.z, xv1.w);

            const uint2 wv0 = *reinterpret_cast<const uint2*>(wp0 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af0;
            af0[0] = static_cast<int>(wv0.x);
            af0[1] = static_cast<int>(wv0.y);
            const uint32_t m0 = ip0[static_cast<uint64_t>(ks) * 32u];

            const uint2 wv1 = *reinterpret_cast<const uint2*>(wp1 + static_cast<uint64_t>(ks) * 256u);
            ferrite_sw_a2v af1;
            af1[0] = static_cast<int>(wv1.x);
            af1[1] = static_cast<int>(wv1.y);
            const uint32_t m1 = ip1[static_cast<uint64_t>(ks) * 32u];

            raw0 = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(true, af0, true, bf, raw0, m0, false);
            raw1 = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(true, af1, true, bf, raw1, m1, false);
        }

        const float xsc = xsp[kg] * (127.0f / 7.0f);
        const float s0  = ws0 * xsc;
        const float s1  = ws1 * xsc;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            out0[j] = fmaf(static_cast<float>(raw0[j]), s0, out0[j]);
            out1[j] = fmaf(static_cast<float>(raw1[j]), s1, out1[j]);
        }
    }

    if (out_col < n_tokens) {
        uint16_t* row_ptr = out_bf16 + static_cast<uint64_t>(out_col) * n_dim;
        *reinterpret_cast<uint4*>(row_ptr + ft0 * 16u + half * 8u) = pack_f8v_to_bf16x8(out0);
        if (has_ft1) {
            *reinterpret_cast<uint4*>(row_ptr + ft1 * 16u + half * 8u) = pack_f8v_to_bf16x8(out1);
        }
    }
}
