#include "ferrite_common.h"

// Zero-spill fused Hyper-Connection read + RMSNorm + FWHT-128 + symmetric int8 quantize for
// Qwen4-35B-A3B (`hc = 4`, `hidden = 2048`). Replaces the baseline separate
// `hc_read` -> `rmsnorm` -> `had_quant` chain (three launches, two HBM round trips).
//
// Geometry: grid (T,), block 512 = 16 Wave32 warps. Warp `w` owns one 128-element block of the
// 2048 hidden dims, so each lane holds exactly 4 elements and `ferrite_fwht128_wave32` runs
// register-only inside the owning warp. The RMS sum-of-squares crosses the 16 warps through one
// 64-byte LDS plane (16 f32 partials); every index into it is a compile-time constant, so nothing
// ever lands in the private segment (0 B!).

// Fused 4-branch Hyper-Connection read: x = sum_b hc_alpha[b] * res[b], then RMSNorm, then
// register-only FWHT-128 and symmetric per-128-K int8 quantization straight into the o_proj /
// MoE input layout (i8 codes + one f32 scale per 128 elements).
extern "C" __global__ __launch_bounds__(512)
void ferrite_hc_read_rmsnorm_had_i8(
    const uint16_t* __restrict__ res_bf16,   // [T, 4, 2048] the 4 residual branches
    const float* __restrict__ hc_alpha,      // [4] read gains (uniform per launch)
    float eps,
    int8_t* __restrict__ out_i8,             // [T, 2048] FWHT-128 rotated int8 activations
    float* __restrict__ out_scales           // [T, 16] one f32 scale per 128-K block
) {
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kBlocks = kHidden / 128u;   // 16 warps, one per 128-elem block

    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;                // 0..15: the 128-elem block this warp owns
    const uint32_t lane = tid & 31u;

    const float a0 = ferrite_readfirstlane_f32(hc_alpha[0]);
    const float a1 = ferrite_readfirstlane_f32(hc_alpha[1]);
    const float a2 = ferrite_readfirstlane_f32(hc_alpha[2]);
    const float a3 = ferrite_readfirstlane_f32(hc_alpha[3]);

    const uint64_t row_base = static_cast<uint64_t>(tok) * (4u * kHidden);
    const uint32_t e = warp * 128u + lane * 4u;    // this lane's first of 4 elements

    // 4-branch weighted read into 4 scalar VGPRs (no stack array!).
    float x0 = a0 * ferrite_bf16_to_f32(res_bf16[row_base + 0u * kHidden + e + 0u])
             + a1 * ferrite_bf16_to_f32(res_bf16[row_base + 1u * kHidden + e + 0u])
             + a2 * ferrite_bf16_to_f32(res_bf16[row_base + 2u * kHidden + e + 0u])
             + a3 * ferrite_bf16_to_f32(res_bf16[row_base + 3u * kHidden + e + 0u]);
    float x1 = a0 * ferrite_bf16_to_f32(res_bf16[row_base + 0u * kHidden + e + 1u])
             + a1 * ferrite_bf16_to_f32(res_bf16[row_base + 1u * kHidden + e + 1u])
             + a2 * ferrite_bf16_to_f32(res_bf16[row_base + 2u * kHidden + e + 1u])
             + a3 * ferrite_bf16_to_f32(res_bf16[row_base + 3u * kHidden + e + 1u]);
    float x2 = a0 * ferrite_bf16_to_f32(res_bf16[row_base + 0u * kHidden + e + 2u])
             + a1 * ferrite_bf16_to_f32(res_bf16[row_base + 1u * kHidden + e + 2u])
             + a2 * ferrite_bf16_to_f32(res_bf16[row_base + 2u * kHidden + e + 2u])
             + a3 * ferrite_bf16_to_f32(res_bf16[row_base + 3u * kHidden + e + 2u]);
    float x3 = a0 * ferrite_bf16_to_f32(res_bf16[row_base + 0u * kHidden + e + 3u])
             + a1 * ferrite_bf16_to_f32(res_bf16[row_base + 1u * kHidden + e + 3u])
             + a2 * ferrite_bf16_to_f32(res_bf16[row_base + 2u * kHidden + e + 3u])
             + a3 * ferrite_bf16_to_f32(res_bf16[row_base + 3u * kHidden + e + 3u]);

    // RMSNorm: wave reduce, one 64 B LDS plane of 16 warp partials, constant-index fold.
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss = wave32_reduce_sum(ss);
    __shared__ float s_ss[kBlocks];               // 16 f32 = 64 B
    if (lane == 0u) s_ss[warp] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < kBlocks; ++k) total += s_ss[k];
    const float inv_rms = rsqrtf(total / static_cast<float>(kHidden) + eps);

    x0 *= inv_rms; x1 *= inv_rms; x2 *= inv_rms; x3 *= inv_rms;

    // Register-only 128-point Sylvester FWHT inside the owning warp (0 LDS, 0 barriers).
    ferrite_fwht128_wave32(x0, x1, x2, x3);

    // Symmetric per-128-K int8 quantization.
    const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float scale = amax_safe / 127.0f;
    const float inv_s = 127.0f / amax_safe;

    const uint64_t dst_off = static_cast<uint64_t>(tok) * kHidden + e;
    out_i8[dst_off + 0u] = static_cast<int8_t>(__float2int_rn(x0 * inv_s));
    out_i8[dst_off + 1u] = static_cast<int8_t>(__float2int_rn(x1 * inv_s));
    out_i8[dst_off + 2u] = static_cast<int8_t>(__float2int_rn(x2 * inv_s));
    out_i8[dst_off + 3u] = static_cast<int8_t>(__float2int_rn(x3 * inv_s));
    if (lane == 0u) {
        out_scales[static_cast<uint64_t>(tok) * kBlocks + warp] = scale;
    }
}

// Zero-spill 4-branch Hyper-Connection write-back: res[b] += hc_beta[b] * y for all 4 branches,
// in place (reference `hc_write`: the unnormed residual stream, one bf16 rounding per element).
// Grid (16, T): one Wave32 warp per (128-elem block, token); no reduction, no LDS, 0 B spill.
extern "C" __global__ __launch_bounds__(32)
void ferrite_hc_write_residual(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] residual branches, updated in place
    const uint16_t* __restrict__ y_bf16,  // [T, 2048] the block output
    const float* __restrict__ hc_beta,    // [4] write gains (uniform per launch)
    uint32_t hidden_dim
) {
    const uint32_t blk = blockIdx.x;        // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const float b0 = ferrite_readfirstlane_f32(hc_beta[0]);
    const float b1 = ferrite_readfirstlane_f32(hc_beta[1]);
    const float b2 = ferrite_readfirstlane_f32(hc_beta[2]);
    const float b3 = ferrite_readfirstlane_f32(hc_beta[3]);

    const uint32_t e = blk * 128u + lane * 4u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
    const float y0 = ferrite_bf16_to_f32(y_bf16[y_off + 0u]);
    const float y1 = ferrite_bf16_to_f32(y_bf16[y_off + 1u]);
    const float y2 = ferrite_bf16_to_f32(y_bf16[y_off + 2u]);
    const float y3 = ferrite_bf16_to_f32(y_bf16[y_off + 3u]);

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        const float gb = (b == 0u) ? b0 : (b == 1u) ? b1 : (b == 2u) ? b2 : b3;
        const uint64_t off = br_base + b * hidden_dim + e;
        res_bf16[off + 0u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 0u]) + gb * y0);
        res_bf16[off + 1u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 1u]) + gb * y1);
        res_bf16[off + 2u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 2u]) + gb * y2);
        res_bf16[off + 3u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 3u]) + gb * y3);
    }
}

// Zero-spill 4-branch Hyper-Connection write-back from two f32 FFN accumulators
// (routed MoE down + shared-expert down): res[b] += hc_beta[b] * (y_a + y_b)
// for all 4 branches, in place, with one BF16 rounding per element. `y_b_f32`
// may be nullptr (single-f32 source). Grid (hidden_dim / 128, T, 1), block 32.
// Closes seam S4: the FFN f32 accumulators feed the residual with zero
// intermediate HBM round-trip and zero host bounce.
extern "C" __global__ __launch_bounds__(32)
void ferrite_hc_write_residual_f32(
    uint16_t* __restrict__ res_bf16,      // [T, 4, hidden_dim] residual branches, updated in place
    const float* __restrict__ y_a_f32,    // [T, hidden_dim] primary f32 output (e.g., MoE down accum)
    const float* __restrict__ y_b_f32,    // [T, hidden_dim] optional secondary f32 output (nullable)
    const float* __restrict__ hc_beta,    // [4] write gains (uniform per launch)
    uint32_t hidden_dim
) {
    const uint32_t blk = blockIdx.x;        // 0..hidden_dim/128-1
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const float b0 = ferrite_readfirstlane_f32(hc_beta[0]);
    const float b1 = ferrite_readfirstlane_f32(hc_beta[1]);
    const float b2 = ferrite_readfirstlane_f32(hc_beta[2]);
    const float b3 = ferrite_readfirstlane_f32(hc_beta[3]);

    const uint32_t e = blk * 128u + lane * 4u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
    const float ya0 = y_a_f32[y_off + 0u];
    const float ya1 = y_a_f32[y_off + 1u];
    const float ya2 = y_a_f32[y_off + 2u];
    const float ya3 = y_a_f32[y_off + 3u];

    // Nullable secondary source: a uniform branch adds 0.0f when nullptr.
    float yb0 = 0.0f, yb1 = 0.0f, yb2 = 0.0f, yb3 = 0.0f;
    if (y_b_f32 != nullptr) {
        yb0 = y_b_f32[y_off + 0u];
        yb1 = y_b_f32[y_off + 1u];
        yb2 = y_b_f32[y_off + 2u];
        yb3 = y_b_f32[y_off + 3u];
    }

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        const float gb = (b == 0u) ? b0 : (b == 1u) ? b1 : (b == 2u) ? b2 : b3;
        const uint64_t off = br_base + b * hidden_dim + e;
        res_bf16[off + 0u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 0u]) + gb * (ya0 + yb0));
        res_bf16[off + 1u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 1u]) + gb * (ya1 + yb1));
        res_bf16[off + 2u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 2u]) + gb * (ya2 + yb2));
        res_bf16[off + 3u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 3u]) + gb * (ya3 + yb3));
    }
}
// ===========================================================================
// Wave 22A — EXACT Qwen4-35B-A3B Hyper-Connections (hc = 4, hidden = 2048,
// HN = 8192, lowrank = 256) matching libref/ref_hc.cpp's ref_hc_read /
// ref_hc_write, plus the exact unrotated LM-head consumer.
//
// Observed live .rad metadata (qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad):
//   hc_count = 4, hc_lowrank = 256, rms_norm_eps ~ 1e-6
//   blk.0.attn_hc_norm.weight   plain bf16 [8192]  (mean -0.060, min -6.5,
//                               max 13 -> centered near 0 -> wadd = 1.0f;
//                               arch qwen4exp_fp8.cpp: g.wadd = gguf ? 0 : 1,
//                               and the container carries no gguf_source key)
//   blk.0.attn_hc_down.weight   affine fp8_e4m3 [256, 8192] codes + f32
//                               scales block [1, 128] -> [256, 64]
//   blk.0.attn_hc_up.weight     affine fp8_e4m3 [8192, 256] codes + f32
//                               scales block [1, 64] -> [8192, 4]
//   blk.0.attn_hc_inject.weight plain bf16 [4, 8192]
//   output_hc_{norm,down,up}    same shapes/encodings as blk.0
//   output.weight               affine i8 [248320, 2048] codes + bf16 scales
//                               [248320, 16], transform EMPTY -> unrotated
//                               AffineI8Bf16 (fwht128 lives on the expert /
//                               ple / dflash / attn projection entries only)
//
// ref_hc.cpp exactness rules pinned here:
//   * one rsqrt per stream over its n = 2048 elements, then the FULL-WIDTH
//     gain (w[j] + wadd) over HN = 8192;
//   * N is narrowed to bf16 (upstream's norm returns `.type_as(x)`);
//   * d = silu(W_down @ N / hc) narrowed to bf16 (down is a joined fp8 plane,
//     so the gate rounds to h's dtype);
//   * the sigmoid mix gate narrowed to bf16 (up is joined too);
//   * x = mean over the hc streams, stored bf16;
//   * quantizer codes are taken from the STORED (bf16) x, not the f32
//     accumulator;
//   * inj = 2 * sigmoid(W_inj @ N / hc), four scalars in (0, 2).
//
// Geometry: 0 B private segment, 0 VGPR/SGPR spills, <= 64 VGPRs each.
//   ferrite_hc_grouped_rmsnorm_f32    grid (4, T),   block 256, 32 B LDS
//   ferrite_hc_down_inj_fp8           grid (33, T),  block 256, 16 KiB LDS (Wave 28A: one row per wave)
//   ferrite_hc_up_mix_quant_i8        grid (16, T),  block 512, 5.5 KiB LDS (Wave 28A: one 128-ch block per workgroup)
//   ferrite_hc_write_residual_tok     grid (16, T),  block 32, no LDS
//   ferrite_hc_write_residual_f32_tok grid (16, T),  block 32, no LDS
// ===========================================================================

__device__ __forceinline__ float ferrite_sigmoid_f32(float v) {
    return 1.0f / (1.0f + __expf(-v));
}
__device__ __forceinline__ float ferrite_silu_f32(float v) { return v * ferrite_sigmoid_f32(v); }
// E4M3FN byte -> f32, exact for all 256 codes (hardware cvt; the twin of
// ferrite_weights::decode_e4m3_to_f32: max 448, 0x7F = NaN).
__device__ __forceinline__ float ferrite_e4m3_to_f32(uint32_t b) {
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
}
// ref_hc.cpp narrows d (the silu gate) and the sigmoid mix gate to h's dtype
// (bf16, because both mixing matrices are joined fp8 planes): round through
// bf16 and back to f32.
__device__ __forceinline__ float ferrite_bf16_round(float v) {
    return ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
}

// ---------------------------------------------------------------------------
// (a) Exact grouped RMSNorm of the wide residual stream (ref_hc.cpp's hc_read
// prologue). Grid (4, T), block 256: blockIdx.x is the stream, blockIdx.y the
// token. N[t, c, i] = bf16(h * rsqrt(mean(h_c^2) + eps) * (w[c*n + i] + wadd)).
// One rsqrt per stream over its n elements; the gain is the full-width [8192]
// vector indexed at j = c*n + i. 32 B LDS (8 warp partials), constant-index
// fold -> 0 B private segment.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_grouped_rmsnorm_f32(
    const uint16_t* __restrict__ h_bf16,   // [T, 4, 2048] the residual stream
    const uint16_t* __restrict__ norm_w,   // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,       // [T, 8192] N, bf16-rounded
    float eps,
    float wadd,
    uint32_t n,                            // 2048: hidden per stream
    uint32_t hn                            // 8192: hc * n
) {
    const uint32_t c = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint64_t row = static_cast<uint64_t>(tok) * hn + c * n;

    // Sum of squares for this stream (ref uses a double accumulator; the f32
    // wave reduce is within BF16 tolerance for 2048 O(1) terms).
    float acc = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = ferrite_bf16_to_f32(h_bf16[row + i]);
        acc = fmaf(v, v, acc);
    }
    acc = wave32_reduce_sum(acc);
    __shared__ float s_part[8];            // 32 B
    if (lane == 0u) s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) tot += s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    // N = bf16(h * sc * (w + wadd)) — ref rounds N to h's dtype (bf16).
    const uint64_t orow = static_cast<uint64_t>(tok) * hn;
    for (uint32_t i = tid; i < n; i += 256u) {
        const uint32_t j = c * n + i;
        const float v = ferrite_bf16_to_f32(h_bf16[row + i]);
        const float g = ferrite_bf16_to_f32(norm_w[j]) + wadd;
        out_norm[orow + j] = ferrite_f32_to_bf16(v * sc * g);
    }
}

// ---------------------------------------------------------------------------
// (b) Exact read gates: z = silu(W_down @ N / hc) and
// inj = 2 * sigmoid(W_inj @ N / hc). W_down rows are E4M3 codes with one f32
// scale per 128-K group (the live .rad's AffineFp8F32 planes); W_inj is a
// plain bf16 [4, 8192] and nullable (the final mixer has none). N is staged
// in 16 KiB LDS once per token.
//
// Wave 28A geometry: grid (33, T), block 256 = 8 waves. Wave slot
// s = blockIdx.x * 8 + wave owns ONE row (s < lr: down row s; lr <= s <
// lr + hc: inject row s - lr), so all 260 rows spread over 33 workgroups
// instead of 8 sequential rows per wave in a single workgroup. The per-row
// fold order is unchanged (bit-exact vs the old loop).
//
// Down dot: each lane reads 16 consecutive codes per 512-code step (one 16 B
// load), so a lane's 16 codes sit inside ONE 128-element scale group; the
// group's f32 scale multiplies the lane's step partial (the hc8_dot_down
// pattern). Both gates narrow to bf16 before the store, exactly like
// ref_hc.cpp's round_dt.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_down_inj_fp8(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc                             // 4
) {
    const uint32_t grp = blockIdx.x;          // 0..32: eight wave slots each
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = grp * 8u + wave;    // 0..263: one row per wave

    __shared__ __align__(16) uint16_t sN[8192];    // 16 KiB
    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    for (uint32_t b = tid * 8u; b < hn; b += 2048u) {
        *reinterpret_cast<uint4*>(sN + b) =
            *reinterpret_cast<const uint4*>(norm_bf16 + nrow + b);
    }
    __syncthreads();

    if (slot < lr) {
        // ---- down row: d = silu(W_down @ N / hc), bf16-narrowed.
        const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
        const float* __restrict__ scales = ws_down + static_cast<uint64_t>(slot) * (hn / 128u);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0u; step * 512u < hn; ++step) {
            const uint32_t e = step * 512u + lane * 16u;
            const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
            const float sc = scales[e / 128u];
            float wf[16], nf[16];
            wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
            wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
            wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
            wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
            wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
            wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
            wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
            wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
            wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
            wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
            wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
            wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
            wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
            wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
            wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
            wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
            const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
            const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
            const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
            // Element 2t is the LOW half, 2t+1 the HIGH half (the first cut
            // permuted nf against wf and every down dot mismatched).
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
            }
            float p = 0.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
            acc = fmaf(p, sc, acc);
        }
        acc = wave32_reduce_sum(acc);
        if (lane == 0u) out_z[static_cast<uint64_t>(tok) * lr + slot] = ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
    } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
        // ---- inject row c = slot - lr: inj = 2 * sigmoid(W_inj @ N / hc),
        // bf16 weights.
        const uint32_t c = slot - lr;
        const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0u; step * 256u < hn; ++step) {
            const uint32_t e = step * 256u + lane * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
            const uint4 nv = *reinterpret_cast<const uint4*>(sN + e);
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
            float p = 0.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                         ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                         ferrite_bf16_to_f32(nn[t] >> 16), p);
            }
            acc += p;
        }
        acc = wave32_reduce_sum(acc);
        if (lane == 0u) out_inj[static_cast<uint64_t>(tok) * hc + c] = 2.0f * ferrite_sigmoid_f32(acc * inv_hc);
    }
}

// ---------------------------------------------------------------------------
// (b2) Wave 32B — batched weight-sharing down + inject gates: ONE w_down row
//      (E4M3) and ONE w_inj row (bf16) read per tile of up to T_TILE = 8
//      tokens instead of once per token (the single twin re-read the FP8
//      weights via tok = blockIdx.y; the Wave 31A T=16 profile charged
//      ffn_hc + hc_up_mix + hc_down_inj 4.733 ms = 13.8% of the step).
//
//      Geometry: grid (33, ceil(T / 8), 1), block 256 = 8 waves. Wave slot
//      s = blockIdx.x * 8 + wave owns ONE row exactly like the single twin
//      (s < lr: down row s; lr <= s < lr + hc: inject row s - lr); the tile
//      tokens are t0 = blockIdx.y * 8 .. min(8, t_total - t0). The row's 64
//      f32 scales are tile-invariant and stage ONCE per workgroup; each
//      token's N rides the same 16 KiB LDS plane in turn; every per-step
//      fold order is unchanged, so each token's gate is bit-exact (0.000e0)
//      against ferrite_hc_down_inj_fp8.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_down_inj_fp8_batched(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t grp = blockIdx.x;          // 0..32: eight wave slots each
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = grp * 8u + wave;    // 0..263: one row per wave
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    __shared__ __align__(16) uint16_t sN[8192];    // 16 KiB
    __shared__ float sSc[512];                     // 2 KiB: per-WAVE row scales

    // The down rows' 64 f32 scales are tile-invariant: stage them ONCE per
    // workgroup — but the 8 waves own 8 DIFFERENT down rows, so each wave
    // stages its OWN 64-f32 slice at wave * nsc. (A single shared sSc[64]
    // crossed the rows: waves 0-1 wrote halves of one row and every down
    // dot read the wrong scales; the inject rows read none.)
    const uint32_t nsc = hn / 128u;
    if (slot < lr) {
        for (uint32_t k = lane; k < nsc; k += 32u) {
            sSc[wave * nsc + k] = ws_down[static_cast<uint64_t>(slot) * nsc + k];
        }
    }

    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const uint64_t nrow = tok * hn;
        for (uint32_t b = tid * 8u; b < hn; b += 2048u) {
            *reinterpret_cast<uint4*>(sN + b) =
                *reinterpret_cast<const uint4*>(norm_bf16 + nrow + b);
        }
        __syncthreads();

        if (slot < lr) {
            // ---- down row: d = silu(W_down @ N / hc), bf16-narrowed.
            //      Identical fold to the single twin (the only change: the
            //      row's scales ride the tile-invariant LDS plane).
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 512u < hn; ++step) {
                const uint32_t e = step * 512u + lane * 16u;
                const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                const float sc = sSc[wave * nsc + e / 128u];
                float wf[16], nf[16];
                wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
                const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                // Element 2t is the LOW half, 2t+1 the HIGH half (the first cut
                // permuted nf against wf and every down dot mismatched).
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                    nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                }
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                acc = fmaf(p, sc, acc);
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) out_z[tok * lr + slot] = ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
        } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
            // ---- inject row c = slot - lr: inj = 2 * sigmoid(W_inj @ N / hc),
            //      bf16 weights. Identical fold to the single twin.
            const uint32_t c = slot - lr;
            const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 256u < hn; ++step) {
                const uint32_t e = step * 256u + lane * 8u;
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
                const uint4 nv = *reinterpret_cast<const uint4*>(sN + e);
                const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                             ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                    p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                             ferrite_bf16_to_f32(nn[t] >> 16), p);
                }
                acc += p;
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) out_inj[tok * hc + c] = 2.0f * ferrite_sigmoid_f32(acc * inv_hc);
        }
        __syncthreads();   // sN re-stages for the next token
    }
}

// ---------------------------------------------------------------------------
// (c) Exact gated mix + quantize: g = sigmoid(W_up @ z), x[i] = 0.25 *
// sum_s g[s, i] * N[s, i], written bf16, then symmetric i8 quantization of
// the STORED x per 128-channel block (FWHT-128 rotated when do_fwht != 0,
// unrotated when do_fwht == 0 — the live output.weight is unrotated
// AffineI8Bf16).
//
// Wave 28A geometry: grid (16, T), block 512 = 16 Wave32 warps. ONE
// workgroup owns ONE 128-channel block (blk = blockIdx.x), so all 16 blocks
// of the 2048 hidden dims spread over 16 workgroups instead of one. Inside
// a block, wave w owns channels [w*8, w*8+8) and lane l owns the
// (channel, stream) pair ch = w*8 + (l>>2), s = l&3: every lane computes
// ONE 256-code W_up dot with the unchanged 4-group x 16-chunk fold (the
// ferrite_up_row_dot16 helper, bit-exact per pair). The four stream partials
// fold sequentially through a 2 KiB LDS plane (sP[tid], the s=0 lane reads
// s = 0..3 in order), then x is stored bf16 and the STORED values quantize:
// the 128 xf values collect in a 512 B LDS plane (sX) and wave 0 runs the
// register-only ferrite_fwht128_wave32 + the per-128-block amax/scale exactly
// like the old owning warp did (same lane*4+i layout, bit-exact). z is
// staged in 1 KiB LDS.
// ---------------------------------------------------------------------------

// One 16-code chunk of one W_up row against the staged z: decode, dot, and
// return the UNSCALED partial (the caller folds the group's f32 scale).
// `__noinline__` + 8-code decode halves: inlining let the scheduler
// interleave the four row dots past the 64-VGPR budget (75 VGPRs); the
// out-of-line call keeps one chunk live (measured 43 VGPRs, 0 spills).
__device__ __noinline__ float ferrite_up_row_dot16(
    const uint8_t* __restrict__ w_up, uint64_t row, uint32_t lr,
    uint32_t k, const float* __restrict__ sZ) {
    const uint4 cv = *reinterpret_cast<const uint4*>(w_up + row * lr + k);
    const uint32_t cw[4] = { cv.x, cv.y, cv.z, cv.w };
    float part = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        float wf[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t byte = (cw[h * 2u + (t >> 2)] >> ((t & 3u) * 8u)) & 0xFFu;
            wf[t] = ferrite_e4m3_to_f32(byte);
        }
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            part = fmaf(wf[t], sZ[k + h * 8u + t], part);
        }
    }
    return part;
}

extern "C" __global__ __launch_bounds__(512)
void ferrite_hc_up_mix_quant_i8(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr                             // 256
) {
    const uint32_t blk = blockIdx.x;        // 0..15: the 128-channel block
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;         // 0..15: eight channels each
    const uint32_t lane = tid & 31u;

    __shared__ float sZ[256];               // 1 KiB
    __shared__ float sG[512];               // 2 KiB bf16-rounded gates
    __shared__ float sNv[512];              // 2 KiB N values
    __shared__ float sX[128];               // 512 B stored-xf plane
    if (tid < 256u) sZ[tid] = z[static_cast<uint64_t>(tok) * lr + tid];
    __syncthreads();

    // This lane's (channel, stream) pair. W_up row = s*n + ch; the dot
    // keeps the old fold order (4 scale groups of 64, 4 x 16-code chunks).
    const uint32_t ch = blk * 128u + warp * 8u + (lane >> 2);
    const uint32_t strm = lane & 3u;
    const uint64_t row = static_cast<uint64_t>(strm) * n + ch;
    float gv = 0.0f;
    #pragma unroll 1
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t k0 = g * 64u;
        const float sc = ws_up[row * 4u + g];
        #pragma unroll 1
        for (uint32_t ss = 0u; ss < 4u; ++ss) {
            gv = fmaf(ferrite_up_row_dot16(w_up, row, lr, k0 + ss * 16u, sZ), sc, gv);
        }
    }

    // Narrow the sigmoid gate to bf16 (ref's round_dt on the joined up),
    // then stage the pair's gate and N for the sequential stream fold.
    const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(gv));
    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    const float nval = ferrite_bf16_to_f32(
        norm_bf16[nrow + static_cast<uint64_t>(strm) * n + ch]);
    sG[tid] = gate;
    sNv[tid] = nval;
    __syncthreads();

    float x = 0.0f;
    uint16_t xb = 0u;
    if ((lane & 3u) == 0u) {
        // Sequential s = 0..3 fma fold (the old per-lane order, bit-exact):
        // acc = fma(g3,n3, fma(g2,n2, fma(g1,n1, g0*n0))), then * inv_hc.
        const uint32_t base = tid & ~3u;    // this channel's four partials
        x = fmaf(sG[base + 3u], sNv[base + 3u],
            fmaf(sG[base + 2u], sNv[base + 2u],
            fmaf(sG[base + 1u], sNv[base + 1u],
                 sG[base + 0u] * sNv[base + 0u])));
        x *= inv_hc;
        xb = ferrite_f32_to_bf16(x);
        out_x[static_cast<uint64_t>(tok) * n + ch] = xb;
        sX[warp * 8u + (lane >> 2)] = ferrite_bf16_to_f32(xb);
    }
    __syncthreads();

    // Wave 0 quantizes the block's 128 STORED channels: optional FWHT-128
    // (register-only, the old owning-warp layout lane*4 + i), symmetric
    // per-128-block amax + scale, one scale per block.
    if (warp == 0u) {
        float xf0 = sX[lane * 4u + 0u];
        float xf1 = sX[lane * 4u + 1u];
        float xf2 = sX[lane * 4u + 2u];
        float xf3 = sX[lane * 4u + 3u];
        if (do_fwht != 0) {
            ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                   fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const uint64_t ioff = static_cast<uint64_t>(tok) * n + blk * 128u + lane * 4u;
        out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
        out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
        out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
        out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(tok) * 16u + blk] = scale;
        }
    }
}

template <uint32_t PP>
__device__ __forceinline__ void ferrite_w43a_up_mix_hp_body(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    constexpr uint32_t kBlock = 512u / PP; // threads per workgroup
    constexpr uint32_t kTT = 8u / PP;      // T_TILE
    const uint32_t blk = blockIdx.x;       // 0..15: the 128-channel block
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t t0 = ferrite_block_y() * kTT;
    const uint32_t t_cnt = min(kTT, t_total - t0);

    __shared__ float sZ[256];   // 1 KiB per-token z plane
    __shared__ float sG[512];   // 2 KiB bf16-rounded gates
    __shared__ float sNv[512];  // 2 KiB N values
    __shared__ float sX[128];   // 512 B stored-xf plane

    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        for (uint32_t b = tid; b < 256u; b += kBlock) {
            sZ[b] = z[tok * lr + b];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t pp = 0u; pp < PP; ++pp) {
            const uint32_t pairtid = tid + pp * kBlock; // ch * 4 + stream layout
            const uint32_t ch = blk * 128u + (pairtid >> 2);
            const uint32_t strm = pairtid & 3u;
            const uint64_t row = static_cast<uint64_t>(strm) * n + ch;
            float gv = 0.0f;
            #pragma unroll 1
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t k0 = g * 64u;
                const float sc = ws_up[row * 4u + g];
                #pragma unroll 1
                for (uint32_t ss = 0u; ss < 4u; ++ss) {
                    gv = fmaf(ferrite_up_row_dot16(w_up, row, lr, k0 + ss * 16u, sZ), sc, gv);
                }
            }
            // Narrow the sigmoid gate to bf16 (ref's round_dt on the joined
            // up), then stage the pair's gate and N for the stream fold.
            const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(gv));
            const uint64_t nrow = tok * hn;
            const float nval = ferrite_bf16_to_f32(
                norm_bf16[nrow + static_cast<uint64_t>(strm) * n + ch]);
            sG[pairtid] = gate;
            sNv[pairtid] = nval;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t pp = 0u; pp < PP; ++pp) {
            const uint32_t pairtid = tid + pp * kBlock;
            if ((pairtid & 3u) == 0u) {
                // Sequential s = 0..3 fma fold (the single twin's per-lane
                // order, bit-exact).
                const uint32_t base = pairtid & ~3u;
                float x = fmaf(sG[base + 3u], sNv[base + 3u],
                    fmaf(sG[base + 2u], sNv[base + 2u],
                    fmaf(sG[base + 1u], sNv[base + 1u],
                         sG[base + 0u] * sNv[base + 0u])));
                x *= inv_hc;
                const uint32_t ch = blk * 128u + (pairtid >> 2);
                const uint16_t xb = ferrite_f32_to_bf16(x);
                out_x[tok * n + ch] = xb;
                sX[pairtid >> 2] = ferrite_bf16_to_f32(xb);
            }
        }
        __syncthreads();

        // Wave 0 quantizes the block's 128 STORED channels (identical
        // layout + fold to the single twin).
        if (tid < 32u) {
            float xf0 = sX[lane * 4u + 0u];
            float xf1 = sX[lane * 4u + 1u];
            float xf2 = sX[lane * 4u + 2u];
            float xf3 = sX[lane * 4u + 3u];
            if (do_fwht != 0) {
                ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                       fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const uint64_t ioff = tok * n + blk * 128u + lane * 4u;
            out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
            out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
            out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
            out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
            if (lane == 0u) {
                out_scales[tok * 16u + blk] = scale;
            }
        }
        __syncthreads(); // sZ / sG / sNv / sX re-stage next token
    }
}

// ---------------------------------------------------------------------------
// (c2) Wave 32B — batched weight-sharing gated mix + quantize: the W_up row
//      codes are read ONCE per tile of T_TILE tokens instead of once per
//      token (the single twin re-read the FP8 weights via tok =
//      blockIdx.y; the Wave 31A T=16 profile charged ffn_hc + hc_up_mix +
//      hc_down_inj 4.733 ms = 13.8% of the step).
//
//      Wave 43A re-geometry (w43a_probe leg 2, live R9700, best of 3x20,
//      us/launch at T = 8/16/32): single 21.2/43.2/81.0; the Wave 32B
//      512-thread T_TILE = 8 form 45.8/46.1/70.9; the high-parallelism
//      T_TILE = 4 / 256-thread form (THE ROUTED BODY) 35.5/40.9/64.2;
//      T_TILE = 2 / 128-thread 34.0/117.8/63.4. The smaller block doubles
//      the workgroup count (grid (16, ceil(T/4)) = 32/64/128 blocks on 64
//      CUs) and wins T = 16/32; routing keeps the single at T <= 16 and
//      this kernel at T > 16 (the c=4 verify width).
//
//      Geometry: grid (16, ceil(T / 4), 1), block 256 = 8 waves; PP = 2
//      (channel, stream) pairs per thread through the shared
//      `ferrite_w43a_up_mix_hp_body<PP>` template. ONE workgroup owns ONE
//      128-channel block (blk = blockIdx.x) for the tile
//      t0 = blockIdx.y * 4 .. min(4, t_total - t0). Each token keeps the
//      single twin's exact fold (the __noinline__ ferrite_up_row_dot16 chain,
//      the sequential s = 0..3 stream fold, the bf16 gate rounding, the
//      STORED-x quantization with the same lane*4 + i FWHT layout), so
//      every token's output is bit-exact (0.000e0) against
//      ferrite_hc_up_mix_quant_i8.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_up_mix_quant_i8_batched(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    ferrite_w43a_up_mix_hp_body<2>(
        norm_bf16, z, w_up, ws_up, out_x, out_i8, out_scales,
        do_fwht, inv_hc, n, hn, lr, t_total);
}

// ---------------------------------------------------------------------------
// (c3) Wave 40A — fused down + up HC read: ONE kernel covers the whole
//      `ferrite_hc_down_inj_fp8` + `ferrite_hc_up_mix_quant_i8` pair for ONE token
//      (the T = 32 spec verify width). Geometry: grid (T, 49), block 512 =
//      16 Wave32 warps. `blockIdx.y` 0..32 owns the 264 down/inject wave
//      slots (slot = y * 8 + wave, waves 0..7 — the down_inj_fp8 row
//      layout verbatim; waves 8..15 idle in the down phase); `blockIdx.y`
//      33..48 owns the 16 128-channel up-mix blocks (blk = y - 33, the
//      up_mix_quant_i8 layout verbatim).
//
//      ONE N staging per workgroup: the token's 8192-element N row rides
//      the same 16 KiB LDS plane (`sN`) for the down dots, the inject dots
//      and the up-mix N reads. The up groups recompute the 256 low-rank z
//      rows IN their own waves (16 rows per wave, the down fold verbatim)
//      so the fused launch needs NO cross-workgroup z handoff — z lands in
//      the workgroup's 1 KiB `sZ` plane and the per-token global `hc_z_f32`
//      row is written by the y == 33 block (every block writes the SAME
//      values; one designated writer keeps the store count at one row).
//      Every fold order is the single twin's verbatim (the E4M3 down dot,
//      the bf16 inject dot, the __noinline__ ferrite_up_row_dot16 gate chain,
//      the sequential s = 0..3 stream fold, the bf16 gate rounding and the
//      STORED-x quantization), so every output is bit-exact (0.000e0)
//      against the down_inj_fp8 + up_mix_quant_i8 pair.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512)
void ferrite_hc_down_up_fused_fp8_i8(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t n                              // 2048
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t grp = ferrite_block_y();          // 0..32 down groups; 33..48 up blocks
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;           // 0..15
    const uint32_t lane = tid & 31u;

    __shared__ __align__(16) uint16_t sN[8192];    // 16 KiB: the token's N row
    __shared__ float sZ[256];               // 1 KiB: the low-rank z plane
    __shared__ float sG[512];               // 2 KiB bf16-rounded gates
    __shared__ float sNv[512];              // 2 KiB N values
    __shared__ float sX[128];               // 512 B stored-xf plane

    // ONE N staging for the whole workgroup (down dots, inject dots and
    // the up-mix N reads all consume this plane).
    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    for (uint32_t b = tid * 8u; b < hn; b += 4096u) {
        *reinterpret_cast<uint4*>(sN + b) =
            *reinterpret_cast<const uint4*>(norm_bf16 + nrow + b);
    }
    __syncthreads();

    if (grp < 33u) {
        // ---- down / inject rows: the ferrite_hc_down_inj_fp8 body verbatim
        // (waves 0..7 own one row each; waves 8..15 idle). ----
        const uint32_t slot = grp * 8u + wave;    // 0..263: one row per wave
        if (wave < 8u) {
            if (slot < lr) {
                const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
                const float* __restrict__ scales = ws_down + static_cast<uint64_t>(slot) * (hn / 128u);
                float acc = 0.0f;
                #pragma unroll 1
                for (uint32_t step = 0u; step * 512u < hn; ++step) {
                    const uint32_t e = step * 512u + lane * 16u;
                    const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                    const float sc = scales[e / 128u];
                    float wf[16], nf[16];
                    wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                    wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                    wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                    wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                    wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                    wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                    wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                    wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                    wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                    wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                    wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                    wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                    wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                    wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                    wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                    wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                    const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
                    const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
                    const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                        nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                    }
                    float p = 0.0f;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                    acc = fmaf(p, sc, acc);
                }
                acc = wave32_reduce_sum(acc);
                if (lane == 0u) out_z[static_cast<uint64_t>(tok) * lr + slot] =
                    ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
            } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
                const uint32_t c = slot - lr;
                const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
                float acc = 0.0f;
                #pragma unroll 1
                for (uint32_t step = 0u; step * 256u < hn; ++step) {
                    const uint32_t e = step * 256u + lane * 8u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
                    const uint4 nv = *reinterpret_cast<const uint4*>(sN + e);
                    const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                    const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
                    float p = 0.0f;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                                 ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                        p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                                 ferrite_bf16_to_f32(nn[t] >> 16), p);
                    }
                    acc += p;
                }
                acc = wave32_reduce_sum(acc);
                if (lane == 0u) out_inj[static_cast<uint64_t>(tok) * hc + c] =
                    2.0f * ferrite_sigmoid_f32(acc * inv_hc);
            }
        }
    } else {
        // ---- up-mix block: the ferrite_hc_up_mix_quant_i8 body verbatim.
        // First recompute this block's 256 z rows in its own 16 waves
        // (16 rows per wave, the down fold verbatim), then run the gate /
        // mix / quantize chain. ----
        const uint32_t blk = grp - 33u;          // 0..15: the 128-channel block
        for (uint32_t r = wave; r < lr; r += 16u) {
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(r) * hn;
            const float* __restrict__ scales = ws_down + static_cast<uint64_t>(r) * (hn / 128u);
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 512u < hn; ++step) {
                const uint32_t e = step * 512u + lane * 16u;
                const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                const float sc = scales[e / 128u];
                float wf[16], nf[16];
                wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
                const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                    nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                }
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                acc = fmaf(p, sc, acc);
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) sZ[r] = ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
        }
        // The designated global writer (one row per token; every block
        // computed the SAME values). AFTER the barrier: sZ[r] is written
        // by another wave's lane 0 for r % 16 != 0.
        __syncthreads();
        if (blk == 0u && tid < lr) {
            out_z[static_cast<uint64_t>(tok) * lr + tid] = sZ[tid];
        }

        const uint32_t ch = blk * 128u + wave * 8u + (lane >> 2);
        const uint32_t strm = lane & 3u;
        const uint64_t row = static_cast<uint64_t>(strm) * n + ch;
        float gv = 0.0f;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t k0 = g * 64u;
            const float sc = ws_up[row * 4u + g];
            #pragma unroll 1
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                gv = fmaf(ferrite_up_row_dot16(w_up, row, lr, k0 + ss * 16u, sZ), sc, gv);
            }
        }
        const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(gv));
        const float nval = ferrite_bf16_to_f32(sN[static_cast<uint64_t>(strm) * n + ch]);
        sG[tid] = gate;
        sNv[tid] = nval;
        __syncthreads();

        float x = 0.0f;
        uint16_t xb = 0u;
        if ((lane & 3u) == 0u) {
            const uint32_t base = tid & ~3u;
            x = fmaf(sG[base + 3u], sNv[base + 3u],
                fmaf(sG[base + 2u], sNv[base + 2u],
                fmaf(sG[base + 1u], sNv[base + 1u],
                     sG[base + 0u] * sNv[base + 0u])));
            x *= inv_hc;
            xb = ferrite_f32_to_bf16(x);
            out_x[static_cast<uint64_t>(tok) * n + ch] = xb;
            sX[wave * 8u + (lane >> 2)] = ferrite_bf16_to_f32(xb);
        }
        __syncthreads();

        if (wave == 0u) {
            float xf0 = sX[lane * 4u + 0u];
            float xf1 = sX[lane * 4u + 1u];
            float xf2 = sX[lane * 4u + 2u];
            float xf3 = sX[lane * 4u + 3u];
            if (do_fwht != 0) {
                ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                       fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const uint64_t ioff = static_cast<uint64_t>(tok) * n + blk * 128u + lane * 4u;
            out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
            out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
            out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
            out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
            if (lane == 0u) {
                out_scales[static_cast<uint64_t>(tok) * 16u + blk] = scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (d) Per-token HC write-back: res[tok, b, e] += inj[tok, b] * y[tok, e].
// The exact ref_hc_write with a PER-TOKEN inject plane (the placeholder
// ferrite_hc_write_residual above takes one uniform hc_beta[4] for all tokens).
// Grid (16, T), block 32: one Wave32 warp per (128-elem block, token); no
// reduction, no LDS, 0 B spill.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void ferrite_hc_write_residual_tok(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] residual, in place
    const uint16_t* __restrict__ y_bf16,  // [T, 2048] the block output
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    uint32_t hidden_dim
) {
    const uint32_t blk = blockIdx.x;        // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const float g0 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 0u]);
    const float g1 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 1u]);
    const float g2 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 2u]);
    const float g3 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 3u]);

    const uint32_t e = blk * 128u + lane * 4u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
    const float y0 = ferrite_bf16_to_f32(y_bf16[y_off + 0u]);
    const float y1 = ferrite_bf16_to_f32(y_bf16[y_off + 1u]);
    const float y2 = ferrite_bf16_to_f32(y_bf16[y_off + 2u]);
    const float y3 = ferrite_bf16_to_f32(y_bf16[y_off + 3u]);

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        const float gb = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : g3;
        const uint64_t off = br_base + b * hidden_dim + e;
        res_bf16[off + 0u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 0u]) + gb * y0);
        res_bf16[off + 1u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 1u]) + gb * y1);
        res_bf16[off + 2u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 2u]) + gb * y2);
        res_bf16[off + 3u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 3u]) + gb * y3);
    }
}

// ---------------------------------------------------------------------------
// (e) Per-token HC write-back from two f32 accumulators with per-token
// inject: res[tok, b, e] += inj[tok, b] * (ya[tok, e] + yb[tok, e]).
// `y_b_f32` may be nullptr (single-f32 source). Grid (hidden/128, T), block
// 32. The per-token twin of ferrite_hc_write_residual_f32 (seam S4).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void ferrite_hc_write_residual_f32_tok(
    uint16_t* __restrict__ res_bf16,      // [T, 4, hidden] residual, in place
    const float* __restrict__ y_a_f32,    // [T, hidden] primary f32 output
    const float* __restrict__ y_b_f32,    // [T, hidden] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    uint32_t hidden_dim
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const float g0 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 0u]);
    const float g1 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 1u]);
    const float g2 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 2u]);
    const float g3 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 3u]);

    const uint32_t e = blk * 128u + lane * 4u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
    const float ya0 = y_a_f32[y_off + 0u];
    const float ya1 = y_a_f32[y_off + 1u];
    const float ya2 = y_a_f32[y_off + 2u];
    const float ya3 = y_a_f32[y_off + 3u];
    float yb0 = 0.0f, yb1 = 0.0f, yb2 = 0.0f, yb3 = 0.0f;
    if (y_b_f32 != nullptr) {
        yb0 = y_b_f32[y_off + 0u];
        yb1 = y_b_f32[y_off + 1u];
        yb2 = y_b_f32[y_off + 2u];
        yb3 = y_b_f32[y_off + 3u];
    }

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        const float gb = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : g3;
        const uint64_t off = br_base + b * hidden_dim + e;
        res_bf16[off + 0u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 0u]) + gb * (ya0 + yb0));
        res_bf16[off + 1u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 1u]) + gb * (ya1 + yb1));
        res_bf16[off + 2u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 2u]) + gb * (ya2 + yb2));
        res_bf16[off + 3u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 3u]) + gb * (ya3 + yb3));
    }
}

// ---------------------------------------------------------------------------
// (f) Wave 43A — HIGH-PARALLELISM probe twins (probe-only; NOT manifest
//     entries; w43a_probe resolves them through load_from_paths on this
//     bundle, and the winner re-bodies the manifest kernel in place).
//
//     Why the Wave 32B batched companions lost (Wave 40A leg 2/2b): NOT
//     weight sharing — grid.x. At T=8 the old batched grids were
//     (33, 1) / (16, 1) / (4, 1) on a 64-CU GPU: 48% / 75% / 94% of the
//     CUs idle, latency-bound. The singles saturate the CUs only by
//     re-reading the whole FP8 weight matrix per token (8x at T=8).
//     These twins keep ONE weight read per tile AND spread the 264 wave
//     slots / 16 channel blocks over 2-4x more workgroups.
//
//     Target 1 — down + inject gates, RPB rows per workgroup:
//       slot = blockIdx.x * RPB + wave owns ONE row exactly like the
//       single twin (the per-row fold, the global scale reads and the
//       bf16 narrowing are verbatim -> 0.000e0 bit-exact). The block
//       stages the tile's N rows into the single twin's 16 KiB sN plane
//       ONCE per token; grid (264 / RPB, ceil(T / 8)).
//         RPB = 2 -> block 64,  grid (132, ceil(T/8))  (2+ blocks/CU)
//         RPB = 4 -> block 128, grid (66,  ceil(T/8))
// ---------------------------------------------------------------------------
template <uint32_t RPB>
__device__ __forceinline__ void ferrite_w43a_down_inj_hp_body(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = blockIdx.x * RPB + wave; // 0..263: one row per wave
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    __shared__ __align__(16) uint16_t sN[8192]; // 16 KiB (the single twin's plane)

    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const uint64_t nrow = tok * hn;
        for (uint32_t b = tid * 8u; b < hn; b += RPB * 256u) {
            *reinterpret_cast<uint4*>(sN + b) =
                *reinterpret_cast<const uint4*>(norm_bf16 + nrow + b);
        }
        __syncthreads();

        if (slot < lr) {
            // ---- down row: the single twin's fold verbatim (global scales).
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
            const float* __restrict__ scales = ws_down + static_cast<uint64_t>(slot) * (hn / 128u);
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 512u < hn; ++step) {
                const uint32_t e = step * 512u + lane * 16u;
                const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                const float sc = scales[e / 128u];
                float wf[16], nf[16];
                wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
                const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                    nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                }
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                acc = fmaf(p, sc, acc);
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) out_z[tok * lr + slot] = ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
        } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
            // ---- inject row c = slot - lr: the single twin's fold verbatim.
            const uint32_t c = slot - lr;
            const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 256u < hn; ++step) {
                const uint32_t e = step * 256u + lane * 8u;
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
                const uint4 nv = *reinterpret_cast<const uint4*>(sN + e);
                const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                             ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                    p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                             ferrite_bf16_to_f32(nn[t] >> 16), p);
                }
                acc += p;
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) out_inj[tok * hc + c] = 2.0f * ferrite_sigmoid_f32(acc * inv_hc);
        }
        __syncthreads(); // sN re-stages for the next token
    }
}

extern "C" __global__ __launch_bounds__(64)
void ferrite_w43a_down_inj_hp2(
    const uint16_t* __restrict__ norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ out_z,
    float* __restrict__ out_inj,
    float inv_hc,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t_total
) {
    ferrite_w43a_down_inj_hp_body<2>(
        norm_bf16, w_down, ws_down, w_inj, out_z, out_inj, inv_hc, hn, lr, hc, t_total);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w43a_down_inj_hp4(
    const uint16_t* __restrict__ norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ out_z,
    float* __restrict__ out_inj,
    float inv_hc,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t_total
) {
    ferrite_w43a_down_inj_hp_body<4>(
        norm_bf16, w_down, ws_down, w_inj, out_z, out_inj, inv_hc, hn, lr, hc, t_total);
}

// ---------------------------------------------------------------------------
//     Target 2 — gated mix + quantize, T_TILE tokens per workgroup with a
//     SMALLER block: PP (channel, stream) pairs per thread, block = 512 / PP
//     threads, T_TILE = 8 / PP. grid (16, ceil(T / T_TILE)).
//       PP = 2 -> block 256, T_TILE = 4, grid (16, ceil(T/4))
//       PP = 4 -> block 128, T_TILE = 2, grid (16, ceil(T/2))
//     Every per-pair fold is the single twin's verbatim (the __noinline__
//     ferrite_up_row_dot16 chain, the sequential s = 0..3 stream fold, the bf16
//     gate rounding, the STORED-x quantization with the same lane*4 + i
//     FWHT layout) -> 0.000e0 bit-exact. LDS 5.5 KiB per workgroup.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w43a_up_mix_tt4(
    const uint16_t* __restrict__ norm_bf16,
    const float* __restrict__ z,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t t_total
) {
    ferrite_w43a_up_mix_hp_body<2>(
        norm_bf16, z, w_up, ws_up, out_x, out_i8, out_scales,
        do_fwht, inv_hc, n, hn, lr, t_total);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w43a_up_mix_tt2(
    const uint16_t* __restrict__ norm_bf16,
    const float* __restrict__ z,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t t_total
) {
    ferrite_w43a_up_mix_hp_body<4>(
        norm_bf16, z, w_up, ws_up, out_x, out_i8, out_scales,
        do_fwht, inv_hc, n, hn, lr, t_total);
}

// ===========================================================================
// Wave 46B — probe-only twins (NOT manifest entries; the w46b_probe adjacent
// in-binary A/B on the REAL blk.0 hc planes decides each lever; a winner
// re-bodies the manifest kernel in place, same name + ABI).
//
//     Target 1 — ferrite_hc_down_inj_fp8 SPLIT-K: the single's per-wave serial
//     chain is 16 (down) / 32 (inject) dependent fold steps (Wave 43A: the
//     token-loop family is per-wave LATENCY-bound). This twin gives ONE row
//     TWO waves (grid (66, T), block 256): each half runs the single's fold
//     verbatim over its 4096-code half of K (8 / 16 steps), one
//     wave32_reduce_sum per half, and a 32 B LDS plane combines. The only
//     fold change is the final cross-half association (f32 <= 1e-4 parity;
//     the bf16 narrowing may flip a rounding on a rare cell).
//
//     Target 2 — ferrite_hc_up_mix_quant_i8 PAIR2: block 1024 = 32 waves; TWO
//     lanes own each (channel, stream) pair (128 codes = 8 __noinline__
//     chunks per lane, half the single's serial chain). The pair combines
//     via __shfl_xor(1); the stream fold, the bf16 gate rounding and the
//     STORED-x quantization stay the single's verbatim. Same <= 1e-4
//     association caveat on the gate's f32 sum.
// ===========================================================================

// Grid (66, T), block 256: slot = (blockIdx.x * 8 + wave) >> 1 (one row per
// wave PAIR), half = wave & 1. ABI identical to ferrite_hc_down_inj_fp8.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w46b_down_inj_splitk2(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc                             // 4
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = (blockIdx.x * 8u + wave) >> 1u; // 0..263
    const uint32_t half = wave & 1u;
    const uint32_t tok = ferrite_block_y();

    __shared__ __align__(16) uint16_t sN[8192];    // 16 KiB (the single's plane)
    __shared__ float sRed[8];                      // 4 rows x 2 halves

    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    for (uint32_t b = tid * 8u; b < hn; b += 2048u) {
        *reinterpret_cast<uint4*>(sN + b) =
            *reinterpret_cast<const uint4*>(norm_bf16 + nrow + b);
    }
    __syncthreads();

    const uint32_t row_in_wg = wave >> 1u;
    float acc = 0.0f;
    if (slot < lr) {
        // ---- down row: the single's fold over the row's half of K. ----
        const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
        const float* __restrict__ scales = ws_down + static_cast<uint64_t>(slot) * (hn / 128u);
        #pragma unroll 1
        for (uint32_t step = 0u; step * 512u < hn / 2u; ++step) {
            const uint32_t e = (half * (hn / 1024u) + step) * 512u + lane * 16u;
            const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
            const float sc = scales[e / 128u];
            float wf[16], nf[16];
            wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
            wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
            wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
            wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
            wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
            wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
            wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
            wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
            wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
            wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
            wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
            wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
            wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
            wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
            wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
            wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
            const uint4 nv0 = *reinterpret_cast<const uint4*>(sN + e);
            const uint4 nv1 = *reinterpret_cast<const uint4*>(sN + e + 8u);
            const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
            }
            float p = 0.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
            acc = fmaf(p, sc, acc);
        }
    } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
        // ---- inject row c = slot - lr: the single's fold over half of K. ----
        const uint32_t c = slot - lr;
        const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
        #pragma unroll 1
        for (uint32_t step = 0u; step * 256u < hn / 2u; ++step) {
            const uint32_t e = (half * (hn / 512u) + step) * 256u + lane * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
            const uint4 nv = *reinterpret_cast<const uint4*>(sN + e);
            const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
            const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
            float p = 0.0f;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                         ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                         ferrite_bf16_to_f32(nn[t] >> 16), p);
            }
            acc += p;
        }
    } else {
        acc = 0.0f;
    }

    // Combine the two half-wave reductions through the 32 B LDS plane.
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) sRed[row_in_wg * 2u + half] = acc;
    __syncthreads();
    if (lane == 0u && half == 0u) {
        const float total = sRed[row_in_wg * 2u] + sRed[row_in_wg * 2u + 1u];
        if (slot < lr) {
            out_z[static_cast<uint64_t>(tok) * lr + slot] =
                ferrite_bf16_round(ferrite_silu_f32(total * inv_hc));
        } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
            out_inj[static_cast<uint64_t>(tok) * hc + (slot - lr)] =
                2.0f * ferrite_sigmoid_f32(total * inv_hc);
        }
    }
}

// Grid (16, T), block 1024 = 32 waves: pair = tid >> 1 (0..511), ch =
// blk * 128 + (pair >> 2), strm = pair & 3; the pair's two lanes split the
// 256-code row dot (128 codes = 8 chunks each). ABI identical to
// ferrite_hc_up_mix_quant_i8.
extern "C" __global__ __launch_bounds__(1024)
void ferrite_w46b_up_mix_pair2(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr                             // 256
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;

    __shared__ float sZ[256];               // 1 KiB
    __shared__ float sG[512];               // 2 KiB bf16-rounded gates
    __shared__ float sNv[512];              // 2 KiB N values
    __shared__ float sX[128];               // 512 B stored-xf plane
    if (tid < 256u) sZ[tid] = z[static_cast<uint64_t>(tok) * lr + tid];
    __syncthreads();

    const uint32_t pair = tid >> 1u;
    const uint32_t half = tid & 1u;
    const uint32_t ch = blk * 128u + (pair >> 2u);
    const uint32_t strm = pair & 3u;
    const uint64_t row = static_cast<uint64_t>(strm) * n + ch;
    float gv = 0.0f;
    // This lane's two 64-K scale groups (half 0: groups 0-1, half 1: 2-3);
    // the __noinline__ chunk fold is the single's verbatim.
    #pragma unroll 1
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t k0 = (half * 2u + g) * 64u;
        const float sc = ws_up[row * 4u + half * 2u + g];
        #pragma unroll 1
        for (uint32_t ss = 0u; ss < 4u; ++ss) {
            gv = fmaf(ferrite_up_row_dot16(w_up, row, lr, k0 + ss * 16u, sZ), sc, gv);
        }
    }
    // Pair combine: both lanes receive the full gate.
    gv += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFu, gv, 1u);

    const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(gv));
    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    const float nval = ferrite_bf16_to_f32(
        norm_bf16[nrow + static_cast<uint64_t>(strm) * n + ch]);
    if (half == 0u) {
        sG[pair] = gate;
        sNv[pair] = nval;
    }
    __syncthreads();

    // The single twin's sequential s = 0..3 fold, one lane per channel.
    float x = 0.0f;
    uint16_t xb = 0u;
    if (half == 0u && (pair & 3u) == 0u) {
        const uint32_t base = pair;           // pair's 4 stream partials
        x = fmaf(sG[base + 3u], sNv[base + 3u],
            fmaf(sG[base + 2u], sNv[base + 2u],
            fmaf(sG[base + 1u], sNv[base + 1u],
                 sG[base + 0u] * sNv[base + 0u])));
        x *= inv_hc;
        xb = ferrite_f32_to_bf16(x);
        out_x[static_cast<uint64_t>(tok) * n + ch] = xb;
        sX[pair >> 2u] = ferrite_bf16_to_f32(xb);
    }
    __syncthreads();

    // Wave 0 quantizes the block's 128 STORED channels (the single's body).
    if (tid < 32u) {
        const uint32_t lane = tid;
        float xf0 = sX[lane * 4u + 0u];
        float xf1 = sX[lane * 4u + 1u];
        float xf2 = sX[lane * 4u + 2u];
        float xf3 = sX[lane * 4u + 3u];
        if (do_fwht != 0) {
            ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                   fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const uint64_t ioff = static_cast<uint64_t>(tok) * n + blk * 128u + lane * 4u;
        out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
        out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
        out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
        out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(tok) * 16u + blk] = scale;
        }
    }
}

// ---------------------------------------------------------------------------
// (c4) Wave 50A — PROBE-ONLY fused down + up HC read with NO sN staging
// (w50a_probe leg D2a). The manifest ferrite_hc_down_up_fused_fp8_i8 carries
// 22 KiB of LDS (sN 16 KiB + sZ 1 KiB + sG 2 KiB + sNv 2 KiB + sX 512 B)
// -> 1 WG/CU at grid (T, 49). This twin drops the 16 KiB sN plane ENTIRELY:
// every N read (the 16 down dot steps, the 4 inject dot steps and the
// up-mix nval) goes to the global norm_bf16 row, which is 16 KiB per token
// and L2-resident (all 49 workgroups of a token read the SAME row). LDS
// = sZ 1 KiB + sG 2 KiB + sNv 2 KiB + sX 512 B = 5,632 B -> several WGs/CU.
//
// Every fold order is the manifest fused kernel's verbatim (the E4M3 down
// dot, the bf16 inject dot, the in-block z recompute, the __noinline__
// ferrite_up_row_dot16 gate chain, the sequential s = 0..3 stream fold, the
// bf16 gate rounding and the STORED-x quantization), and the N VALUES are
// identical (the same bf16 source bytes, LDS or L2) — so every output is
// BIT-EXACT (0.000e0) against ferrite_hc_down_up_fused_fp8_i8. Probe-only:
// loaded by w50a_probe through LoadedKernelTable::load_from_paths.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512)
void ferrite_hc_down_up_fused_l2_fp8_i8(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t n                              // 2048
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t grp = ferrite_block_y();          // 0..32 down groups; 33..48 up blocks
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;           // 0..15
    const uint32_t lane = tid & 31u;

    __shared__ float sZ[256];               // 1 KiB: the low-rank z plane
    __shared__ float sG[512];               // 2 KiB bf16-rounded gates
    __shared__ float sNv[512];              // 2 KiB N values
    __shared__ float sX[128];               // 512 B stored-xf plane

    // NO sN staging: the token's N row rides L2 (16 KiB, shared by all 49
    // workgroups of the token).
    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;
    const uint16_t* __restrict__ n_glob = norm_bf16 + nrow;

    if (grp < 33u) {
        // ---- down / inject rows: the ferrite_hc_down_up_fused_fp8_i8 body
        // verbatim, with the sN reads replaced by the global N row. ----
        const uint32_t slot = grp * 8u + wave;    // 0..263: one row per wave
        if (wave < 8u) {
            if (slot < lr) {
                const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(slot) * hn;
                const float* __restrict__ scales = ws_down + static_cast<uint64_t>(slot) * (hn / 128u);
                float acc = 0.0f;
                #pragma unroll 1
                for (uint32_t step = 0u; step * 512u < hn; ++step) {
                    const uint32_t e = step * 512u + lane * 16u;
                    const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                    const float sc = scales[e / 128u];
                    const uint4 nv0 = *reinterpret_cast<const uint4*>(n_glob + e);
                    const uint4 nv1 = *reinterpret_cast<const uint4*>(n_glob + e + 8u);
                    float wf[16], nf[16];
                    wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                    wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                    wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                    wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                    wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                    wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                    wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                    wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                    wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                    wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                    wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                    wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                    wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                    wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                    wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                    wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                    const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                        nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                    }
                    float p = 0.0f;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                    acc = fmaf(p, sc, acc);
                }
                acc = wave32_reduce_sum(acc);
                if (lane == 0u) out_z[static_cast<uint64_t>(tok) * lr + slot] =
                    ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
            } else if (slot < lr + hc && w_inj != nullptr && out_inj != nullptr) {
                const uint32_t c = slot - lr;
                const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(c) * hn;
                float acc = 0.0f;
                #pragma unroll 1
                for (uint32_t step = 0u; step * 256u < hn; ++step) {
                    const uint32_t e = step * 256u + lane * 8u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(wr + e);
                    const uint4 nv = *reinterpret_cast<const uint4*>(n_glob + e);
                    const uint32_t ww[4] = { wv.x, wv.y, wv.z, wv.w };
                    const uint32_t nn[4] = { nv.x, nv.y, nv.z, nv.w };
                    float p = 0.0f;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        p = fmaf(ferrite_bf16_to_f32(ww[t] & 0xFFFFu),
                                 ferrite_bf16_to_f32(nn[t] & 0xFFFFu), p);
                        p = fmaf(ferrite_bf16_to_f32(ww[t] >> 16),
                                 ferrite_bf16_to_f32(nn[t] >> 16), p);
                    }
                    acc += p;
                }
                acc = wave32_reduce_sum(acc);
                if (lane == 0u) out_inj[static_cast<uint64_t>(tok) * hc + c] =
                    2.0f * ferrite_sigmoid_f32(acc * inv_hc);
            }
        }
    } else {
        // ---- up-mix block: the manifest fused kernel's body verbatim
        // (in-block z recompute + gate chain + STORED-x quantization). ----
        const uint32_t blk = grp - 33u;          // 0..15: the 128-channel block
        for (uint32_t r = wave; r < lr; r += 16u) {
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(r) * hn;
            const float* __restrict__ scales = ws_down + static_cast<uint64_t>(r) * (hn / 128u);
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0u; step * 512u < hn; ++step) {
                const uint32_t e = step * 512u + lane * 16u;
                const uint4 cv = *reinterpret_cast<const uint4*>(codes + e);
                const float sc = scales[e / 128u];
                const uint4 nv0 = *reinterpret_cast<const uint4*>(n_glob + e);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(n_glob + e + 8u);
                float wf[16], nf[16];
                wf[0] = ferrite_e4m3_to_f32(cv.x & 0xFFu);
                wf[1] = ferrite_e4m3_to_f32((cv.x >> 8) & 0xFFu);
                wf[2] = ferrite_e4m3_to_f32((cv.x >> 16) & 0xFFu);
                wf[3] = ferrite_e4m3_to_f32((cv.x >> 24) & 0xFFu);
                wf[4] = ferrite_e4m3_to_f32(cv.y & 0xFFu);
                wf[5] = ferrite_e4m3_to_f32((cv.y >> 8) & 0xFFu);
                wf[6] = ferrite_e4m3_to_f32((cv.y >> 16) & 0xFFu);
                wf[7] = ferrite_e4m3_to_f32((cv.y >> 24) & 0xFFu);
                wf[8] = ferrite_e4m3_to_f32(cv.z & 0xFFu);
                wf[9] = ferrite_e4m3_to_f32((cv.z >> 8) & 0xFFu);
                wf[10] = ferrite_e4m3_to_f32((cv.z >> 16) & 0xFFu);
                wf[11] = ferrite_e4m3_to_f32((cv.z >> 24) & 0xFFu);
                wf[12] = ferrite_e4m3_to_f32(cv.w & 0xFFu);
                wf[13] = ferrite_e4m3_to_f32((cv.w >> 8) & 0xFFu);
                wf[14] = ferrite_e4m3_to_f32((cv.w >> 16) & 0xFFu);
                wf[15] = ferrite_e4m3_to_f32((cv.w >> 24) & 0xFFu);
                const uint32_t all[8] = { nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w };
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    nf[2u * t] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] & 0xFFFFu));
                    nf[2u * t + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(all[t] >> 16));
                }
                float p = 0.0f;
                #pragma unroll
                for (uint32_t t = 0u; t < 16u; ++t) p = fmaf(wf[t], nf[t], p);
                acc = fmaf(p, sc, acc);
            }
            acc = wave32_reduce_sum(acc);
            if (lane == 0u) sZ[r] = ferrite_bf16_round(ferrite_silu_f32(acc * inv_hc));
        }
        __syncthreads();
        if (blk == 0u && tid < lr) {
            out_z[static_cast<uint64_t>(tok) * lr + tid] = sZ[tid];
        }

        const uint32_t ch = blk * 128u + wave * 8u + (lane >> 2);
        const uint32_t strm = lane & 3u;
        const uint64_t row = static_cast<uint64_t>(strm) * n + ch;
        float gv = 0.0f;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t k0 = g * 64u;
            const float sc = ws_up[row * 4u + g];
            #pragma unroll 1
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                gv = fmaf(ferrite_up_row_dot16(w_up, row, lr, k0 + ss * 16u, sZ), sc, gv);
            }
        }
        const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(gv));
        const float nval = ferrite_bf16_to_f32(n_glob[static_cast<uint64_t>(strm) * n + ch]);
        sG[tid] = gate;
        sNv[tid] = nval;
        __syncthreads();

        float x = 0.0f;
        uint16_t xb = 0u;
        if ((lane & 3u) == 0u) {
            const uint32_t base = tid & ~3u;
            x = fmaf(sG[base + 3u], sNv[base + 3u],
                fmaf(sG[base + 2u], sNv[base + 2u],
                fmaf(sG[base + 1u], sNv[base + 1u],
                     sG[base + 0u] * sNv[base + 0u])));
            x *= inv_hc;
            xb = ferrite_f32_to_bf16(x);
            out_x[static_cast<uint64_t>(tok) * n + ch] = xb;
            sX[wave * 8u + (lane >> 2)] = ferrite_bf16_to_f32(xb);
        }
        __syncthreads();

        if (wave == 0u) {
            float xf0 = sX[lane * 4u + 0u];
            float xf1 = sX[lane * 4u + 1u];
            float xf2 = sX[lane * 4u + 2u];
            float xf3 = sX[lane * 4u + 3u];
            if (do_fwht != 0) {
                ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                       fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const uint64_t ioff = static_cast<uint64_t>(tok) * n + blk * 128u + lane * 4u;
            out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
            out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
            out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
            out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
            if (lane == 0u) {
                out_scales[static_cast<uint64_t>(tok) * 16u + blk] = scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (c5) Wave 51A — the batched BF16 WMMA HC gate twins (T >= 8).
//
// GOLDMINE #1: `ferrite_hc_down_inj_fp8` + `ferrite_hc_up_mix_quant_i8` launch
// grid.y = T (single-token kernels): every token re-reads the 2 MiB E4M3
// w_down [256, 8192] and the 2 MiB E4M3 w_up [8192, 256] (T separate
// passes; the live T=16 profile charged hc_up_mix 3.534 ms + hc_down_inj
// 1.984 ms + ffn_hc 2.373 ms = 41% of the step). The twins below tile
// M = 16 tokens per launch so each weight matrix is read ONCE per 16
// tokens, at the native gfx1201 16x16x16 BF16 WMMA rate
// (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` — verified to
// compile to `v_wmma_f32_16x16x16_bf16` on this toolchain). BF16 takes
// `norm_bf16` with ZERO activation re-quantization; the E4M3 weight
// codes unpack to BF16 in registers and the per-128-K `ws_down` /
// per-64-K `ws_up` f32 scales fold once per K group (the Wave 38C
// affine-i8 contract: exact per-group fold, f32 reassociation only —
// the <= 1e-4 FP32 tolerance set, NOT bit-exact).
//
// Lane map (the repo's gfx12 WMMA convention, ferrite_wmma_fp8_gemm.hip):
// lane l, c = l % 16, h = l / 16. A operand row-major A[m][k]: lane l
// holds A[c][h*8 + j], j = 0..7 (the weight row gather). B operand
// row-major B[k][n]: lane l holds B[h*8 + j][c] (the staged activation
// column). Accumulator slot j IS D[h*8 + j][c]: a lane owns ONE column
// (token c) and EIGHT CONSECUTIVE rows (h*8 + j) — the per-row scale
// and the epilogue index rows as h*8 + j.
//
// Geometry:
//   ferrite_hc_down_inj_fp8_wmma    grid (17, ceil(T / 16)), block 256
//       (ONE 16-row N tile per workgroup: tiles 0..15 own the 256
//       w_down rows, tile 16 owns the 4 w_inj inject rows; the tile's
//       K walk splits across the 8 waves — wave w owns 8 of the 64
//       scale groups — through the 8 KiB sPart partial plane, folded
//       in fixed wave order; N reads ride L2).
//   ferrite_hc_up_mix_quant_i8_wmma grid (16, ceil(T / 16)), block 256
//       (8 waves x 4 streams x 4 channels = the 128-channel block;
//       z staged bf16 in 8.25 KiB LDS at the 264-element pitch).
// ---------------------------------------------------------------------------

typedef float ferrite_w51_f32v __attribute__((ext_vector_type(8)));   // f32 accumulator: 8 VGPRs
typedef short ferrite_w51_bf16v __attribute__((ext_vector_type(8)));  // bf16x8 WMMA fragment: 4 VGPRs

// One 16x16x16 BF16 WMMA step at the gfx12 rate (the _gfx12-suffixed
// builtin; the unsuffixed RDNA3 form has different operand widths).
__device__ __forceinline__ ferrite_w51_f32v ferrite_w51_bf16_step(ferrite_w51_bf16v a, ferrite_w51_bf16v b, ferrite_w51_f32v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// One E4M3 byte -> one BF16 half (the fragment feed for the weight rows).
__device__ __forceinline__ short ferrite_e4m3_to_bf16(uint32_t b) {
    return static_cast<short>(ferrite_f32_to_bf16(ferrite_e4m3_to_f32(b)));
}

// Wave 63C fast hardware helpers (shared by standalone WMMA, fused w56, and w71+ kernels):
// - 8x E4M3 -> bf16x8 WMMA fragment via hardware cvt_f32_fp8 + perm (bit-exact vs ferrite_e4m3_to_bf16)
// - Wave32 DPP/permlane butterfly shuffles for FWHT-128 and max reduction
__device__ __forceinline__ ferrite_w51_bf16v ferrite_w63c_e4m3x8_to_bf16(uint2 cv) {
    uint32_t f0 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.x, 0));
    uint32_t f1 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.x, 1));
    uint32_t f2 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.x, 2));
    uint32_t f3 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.x, 3));
    uint32_t f4 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.y, 0));
    uint32_t f5 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.y, 1));
    uint32_t f6 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.y, 2));
    uint32_t f7 = __float_as_uint(__builtin_amdgcn_cvt_f32_fp8(cv.y, 3));
    uint4 pk;
    pk.x = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    pk.y = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
    pk.z = __builtin_amdgcn_perm(f5, f4, 0x07060302u);
    pk.w = __builtin_amdgcn_perm(f7, f6, 0x07060302u);
    return *reinterpret_cast<const ferrite_w51_bf16v*>(&pk);
}

__device__ __forceinline__ float ferrite_w63c_shfl_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_shfl_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_shfl_xor4(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ferrite_w63c_shfl_xor8(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_shfl_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ferrite_w63c_wave32_reduce_max(float v) {
    v = fmaxf(v, ferrite_w63c_shfl_xor16(v));
    v = fmaxf(v, ferrite_w63c_shfl_xor8(v));
    v = fmaxf(v, ferrite_w63c_shfl_xor4(v));
    v = fmaxf(v, ferrite_w63c_shfl_xor2(v));
    v = fmaxf(v, ferrite_w63c_shfl_xor1(v));
    return v;
}

__device__ __forceinline__ void ferrite_w63c_fwht128_wave32(float &v0, float &v1, float &v2, float &v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    {
        const float s = (lane & 1) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_shfl_xor1(v0), p1 = ferrite_w63c_shfl_xor1(v1);
        float p2 = ferrite_w63c_shfl_xor1(v2), p3 = ferrite_w63c_shfl_xor1(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_shfl_xor2(v0), p1 = ferrite_w63c_shfl_xor2(v1);
        float p2 = ferrite_w63c_shfl_xor2(v2), p3 = ferrite_w63c_shfl_xor2(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_shfl_xor4(v0), p1 = ferrite_w63c_shfl_xor4(v1);
        float p2 = ferrite_w63c_shfl_xor4(v2), p3 = ferrite_w63c_shfl_xor4(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_shfl_xor8(v0), p1 = ferrite_w63c_shfl_xor8(v1);
        float p2 = ferrite_w63c_shfl_xor8(v2), p3 = ferrite_w63c_shfl_xor8(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_shfl_xor16(v0), p1 = ferrite_w63c_shfl_xor16(v1);
        float p2 = ferrite_w63c_shfl_xor16(v2), p3 = ferrite_w63c_shfl_xor16(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

// ---------------------------------------------------------------------------
// (c5a) Batched down + inject gates: z = silu(W_down @ N / hc) and
// inj = 2 * sigmoid(W_inj @ N / hc) for a 16-token tile. Each w_down row
// is read ONCE per tile (1 pass at T = 8/16, 2 at T = 32) instead of
// once per token. Per 128-K group the raw f32 D tile folds through the
// row's f32 scale (acc = fmaf(raw, sc, acc)), the same per-group contract
// the scalar twin carries; the epilogue applies bf16_round(silu(acc *
// inv_hc)) to out_z and 2 * sigmoid(acc * inv_hc) to out_inj.
//
// Wave 51A re-geometry (w51a_probe leg 1): the ONE-wave-per-tile form
// (block 32) measured 78.6/79.7/80.2 us at T = 8/16/32 — FLAT across T:
// one warp per workgroup walks all 512 K-steps serially and the memory
// latency never hides. The 8-wave K-split gives each wave 64 serial
// steps (8 scale groups), stages the partial D tiles through the 8 KiB
// sPart plane and folds them in FIXED wave order (deterministic, no
// atomics), so the per-tile parallelism is 8 warps and the serial walk
// is one-eighth.
//
// Wave 81 upgrade: fast hardware `ferrite_w63c_e4m3x8_to_bf16` (bit-exact vs
// scalar `ferrite_e4m3_to_bf16`).
// ---------------------------------------------------------------------------
// Wave 81: LDS-only workgroup barrier (zero L0/L1 global cache invalidation).
__device__ __forceinline__ void ferrite_w81_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_down_inj_fp8_wmma(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t nt = blockIdx.x;           // 0..16: one 16-row N tile
    const uint32_t n0 = nt * 16u;             // 0..256
    const uint32_t t0 = ferrite_block_y() * 16u;
    if (t0 >= t_total) return;
    if (n0 >= lr && (w_inj == nullptr || out_inj == nullptr)) return;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;           // 0..7: K-split eighths
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;            // D column = this lane's token
    const uint32_t h = lane >> 4;             // K half: 8 of the 16 K per step
    const uint32_t tok = t0 + min(c, t_cnt - 1u);
    const uint32_t nsc = hn / 128u;           // 64 scale groups

    // [wave][token slot c][row h*8+j] f32 partial D plane (8 KiB).
    __shared__ float sPart[8 * 256];

    const uint64_t nrow = static_cast<uint64_t>(tok) * hn;

    if (n0 < lr) {
        // ---- down rows: wave w owns scale groups [w*8, w*8+8).
        // The per-row fold strides by ROW (nsc floats), so stage this
        // tile's 16x64 scale block once into LDS transposed [g][row]:
        // the global read is the contiguous [n0*nsc, n0*nsc + 1024) block
        // (coalesced), and each lane's 8 per-row scales become contiguous
        // LDS reads instead of eight 256-byte-strided global ones (the
        // strided form cost 2.3x at T = 8).
        __shared__ float sScale[64u * 16u];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * 256u;      // 0..1023
            const uint32_t r = i >> 6;              // row-in-tile 0..15
            const uint32_t g = i & 63u;             // group 0..63
            sScale[g * 16u + r] =
                ws_down[static_cast<uint64_t>(n0 + r) * nsc + g];
        }
        ferrite_w81_lds_barrier();
        const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(n0 + c) * hn;
        const uint32_t g_lo = wave * (nsc / 8u);
        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t g = g_lo; g < g_lo + nsc / 8u; ++g) {
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 8
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            // Per-row fold: D slot j IS row h*8 + j of THIS lane's tile, so
            // each row multiplies its own raw tile by ITS group-g scale —
            // read from the staged [g][row] plane (8 contiguous floats).
            const float* srow = sScale + g * 16u + h * 8u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], srow[j], acc[j]);
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc[j];
        }
    } else {
        // ---- inject rows (tile 16): w_inj rows 0..hc-1 are plain bf16.
        //      The 512 WMMA steps split across the 8 waves (wave w owns
        //      steps [w*64, w*64+64)); only rows 0..hc-1 ever fold.
        const uint16_t* __restrict__ wr =
            w_inj + static_cast<uint64_t>(min(c, hc - 1u)) * hn;
        const uint32_t ks_lo = wave * (hn / 16u / 8u);
        ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
            const uint32_t k0 = ks * 16u + h * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
            const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
            const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
            raw = ferrite_w51_bf16_step(af, bf, raw);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw[j];
        }
    }
    ferrite_w81_lds_barrier();

    // Fixed-order fold: thread tid owns (token slot = tid >> 4, row =
    // tid & 15) — consecutive threads write consecutive out_z rows
    // (coalesced). Sum the 8 wave partials in wave order, then the
    // scalar twin's epilogue.
    const uint32_t row = tid & 15u;
    const uint32_t tc = tid >> 4;
    if (tc < t_cnt) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s += sPart[(w * 16u + tc) * 16u + row];
        }
        if (n0 < lr) {
            out_z[static_cast<uint64_t>(t0 + tc) * lr + n0 + row] =
                ferrite_bf16_round(ferrite_silu_f32(s * inv_hc));
        } else if (row < hc) {
            out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                2.0f * ferrite_sigmoid_f32(s * inv_hc);
        }
    }
}

// ---------------------------------------------------------------------------
// (c5a-t32) Wave 81 wide-prefill T_TILE = 32 twin of `ferrite_hc_down_inj_fp8_wmma`.
// Same exact 11-arg ABI, grid = (17, ceil(T / 32), 1), block = 256.
//
// Each workgroup handles TWO 16-token tiles (`t0 = blockIdx.y * 32`), reading
// and decoding every E4M3 `w_down` row (and every BF16 `w_inj` row on tile 16)
// ONCE for up to 32 tokens (2x lower weight DRAM + decode ALU). Both 16-token
// halves stage sequentially through the 8 KiB `sPart` plane (12 KiB total LDS,
// 0 B private segment, 0 spills, bit-exact vs `ferrite_hc_down_inj_fp8_wmma`).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_hc_down_inj_fp8_wmma_t32(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t nt = blockIdx.x;           // 0..16: one 16-row N tile
    const uint32_t n0 = nt * 16u;             // 0..256
    const uint32_t t0 = ferrite_block_y() * 32u;
    if (t0 >= t_total) return;
    if (n0 >= lr && (w_inj == nullptr || out_inj == nullptr)) return;
    const uint32_t t_cnt0 = min(16u, t_total - t0);
    const uint32_t t_cnt1 = (t_total > t0 + 16u) ? min(16u, t_total - (t0 + 16u)) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;           // 0..7: K-split eighths
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;            // D column = this lane's token within 16-tok half
    const uint32_t h = lane >> 4;             // K half: 8 of the 16 K per step
    const uint32_t tok0 = t0 + min(c, t_cnt0 - 1u);
    const uint32_t tok1 = (t_cnt1 > 0u) ? (t0 + 16u + min(c, t_cnt1 - 1u)) : tok0;
    const uint32_t nsc = hn / 128u;           // 64 scale groups

    // Compact 12 KiB LDS: 8 KiB sPart (staged half-0 then half-1) + 4 KiB sScale.
    __shared__ float sPart[8 * 256];
    __shared__ float sScale[64u * 16u];

    const uint64_t nrow0 = static_cast<uint64_t>(tok0) * hn;
    const uint64_t nrow1 = static_cast<uint64_t>(tok1) * hn;

    ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n0 < lr) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * 256u;      // 0..1023
            const uint32_t r = i >> 6;              // row-in-tile 0..15
            const uint32_t g = i & 63u;             // group 0..63
            sScale[g * 16u + r] =
                ws_down[static_cast<uint64_t>(n0 + r) * nsc + g];
        }
        ferrite_w81_lds_barrier();
        const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(n0 + c) * hn;
        const uint32_t g_lo = wave * (nsc / 8u);
        #pragma unroll 1
        for (uint32_t g = g_lo; g < g_lo + nsc / 8u; ++g) {
            ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0 + k0);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
                raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1 + k0);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
            }
            const float* srow = sScale + g * 16u + h * 8u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sc = srow[j];
                acc0[j] = fmaf(raw0[j], sc, acc0[j]);
                acc1[j] = fmaf(raw1[j], sc, acc1[j]);
            }
        }
    } else {
        const uint16_t* __restrict__ wr =
            w_inj + static_cast<uint64_t>(min(c, hc - 1u)) * hn;
        const uint32_t ks_lo = wave * (hn / 16u / 8u);
        #pragma unroll 4
        for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
            const uint32_t k0 = ks * 16u + h * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
            const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
            const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0 + k0);
            const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
            acc0 = ferrite_w51_bf16_step(af, bf0, acc0);
            const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1 + k0);
            const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
            acc1 = ferrite_w51_bf16_step(af, bf1, acc1);
        }
    }

    const uint32_t row = tid & 15u;
    const uint32_t tc = tid >> 4;

    // Stage + fixed-order fold for half 0 (tokens [t0, t0 + t_cnt0)).
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc0[j];
    }
    ferrite_w81_lds_barrier();

    if (tc < t_cnt0) {
        float s0 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s0 += sPart[(w * 16u + tc) * 16u + row];
        }
        if (n0 < lr) {
            out_z[static_cast<uint64_t>(t0 + tc) * lr + n0 + row] =
                ferrite_bf16_round(ferrite_silu_f32(s0 * inv_hc));
        } else if (row < hc) {
            out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                2.0f * ferrite_sigmoid_f32(s0 * inv_hc);
        }
    }

    // Stage + fixed-order fold for half 1 (tokens [t0 + 16, t0 + 16 + t_cnt1)).
    // `t_cnt1 > 0u` is block-uniform, so barriers inside have zero divergence.
    if (t_cnt1 > 0u) {
        ferrite_w81_lds_barrier();
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc1[j];
        }
        ferrite_w81_lds_barrier();

        if (tc < t_cnt1) {
            float s1 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s1 += sPart[(w * 16u + tc) * 16u + row];
            }
            if (n0 < lr) {
                out_z[static_cast<uint64_t>(t0 + 16u + tc) * lr + n0 + row] =
                    ferrite_bf16_round(ferrite_silu_f32(s1 * inv_hc));
            } else if (row < hc) {
                out_inj[static_cast<uint64_t>(t0 + 16u + tc) * hc + row] =
                    2.0f * ferrite_sigmoid_f32(s1 * inv_hc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (c5a-lds) Wave 81 coalesced-LDS BF16 WMMA twin of `ferrite_hc_down_inj_fp8_wmma`.
// Same exact 11-arg ABI, grid = (5, ceil(t_total / 16), 1), block = (128, 1, 1).
//
// Eliminates uncoalesced global gathers on both `norm_bf16` (16 KiB stride)
// and `w_down` (8 KiB stride) by staging each 128-K scale group into 13 KiB
// bank-conflict-free LDS:
//   - `blockIdx.x` in 0..3: 64 `w_down` rows (`n0 = blockIdx.x * 64`). Each
//     of the 4 waves owns its own 16 output rows (`n0 + wave * 16 .. +15`),
//     so ZERO K-split, ZERO `sPart` LDS, and ZERO cross-wave reduction.
//   - `blockIdx.x == 4` (`n0 >= lr`): `w_inj` (`hc = 4` BF16 rows, early-out
//     if `w_inj == nullptr || out_inj == nullptr`). All 4 waves collaborate to
//     stage `sN` + `sInjW` per 128-K group, split the 8 K-steps 2/wave
//     (`ks = wave*2 .. +1`), and reduce once at the end through a tiny `sPart`
//     unioned with `sW`.
//
// Total LDS: 4,352 B (`sN[16*136]`) + 8,704 B (`sW[64*136]` union
// `sInjW[4*136] + sPart[4*4*24]`) + 256 B (`sSc[64]`) = 13,312 B (~13 KiB ->
// 4 blocks/CU on gfx1201, 0 bank conflicts, 0 B private segment, 0 spills).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_hc_down_inj_fp8_wmma_lds(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192]
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t n0 = blockIdx.x * 64u;   // 0, 64, 128, 192 (< lr), or 256 (w_inj)
    const uint32_t t0 = ferrite_block_y() * 16u;
    if (t0 >= t_total) return;
    if (n0 >= lr && (w_inj == nullptr || out_inj == nullptr || hc == 0u)) return;

    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;       // 0..127
    const uint32_t wave = tid >> 5;         // 0..3
    const uint32_t lane = tid & 31u;        // 0..31
    const uint32_t c = lane & 15u;          // D column = token slot 0..15
    const uint32_t h = lane >> 4;           // K half: 8 of 16 K per step; D rows h*8+0..7
    const uint32_t nsc = hn / 128u;         // 64 scale groups

    // 13,312 B total LDS: 4,352 (sN) + 8,704 (sW union inj) + 256 (sSc).
    __shared__ __align__(16) uint16_t sN[16 * 136];
    __shared__ __align__(16) union {
        __align__(16) uint8_t sW[64 * 136];           // 8,704 B (+8 B pad, 8B-aligned rows)
        struct {
            __align__(16) uint16_t sInjW[4 * 136];    // 1,088 B (+8 half pad, 16B-aligned)
            __align__(16) float sPart[4 * 4 * 24];    // 1,536 B (0-conflict stride 24)
        } inj;                                        // 2,624 B <= 8,704 B
    } u;
    __shared__ __align__(16) float sSc[64];

    // Precomputed coalesced `norm_bf16` staging pointers (2 uint4 loads/thread = 4 KiB).
    const uint32_t nr = tid >> 4;                     // 0..7
    const uint32_t ncol8 = (tid & 15u) * 8u;          // 0, 8, ..., 120
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 8u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        norm_bf16 + static_cast<uint64_t>(tok_lo) * hn + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        norm_bf16 + static_cast<uint64_t>(tok_hi) * hn + ncol8;
    uint4* const dst_n_lo = reinterpret_cast<uint4*>(sN + nr * 136u + ncol8);

    ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n0 < lr) {
        // ---- down rows: 64 rows split 16/wave (ZERO K-split, ZERO reduction).
        // Staging `w_down`: 128 threads x 4 coalesced uint4 loads = 8 KiB.
        const uint32_t wr0 = tid >> 3;                // 0..15
        const uint32_t wcol16 = (tid & 7u) * 16u;     // 0, 16, ..., 112
        const uint8_t* __restrict__ w_ptr0 =
            w_down + static_cast<uint64_t>(n0 + wr0) * hn + wcol16;
        const uint64_t w_stride16 = static_cast<uint64_t>(16u) * hn;
        // Row stride is 136 B (8-byte aligned, NOT 16-byte aligned), so store
        // each loaded uint4 as two aligned uint2s (0 bank conflicts).
        uint2* const dst_w0 = reinterpret_cast<uint2*>(u.sW + wr0 * 136u + wcol16);
        const float* __restrict__ ws_ptr =
            ws_down + static_cast<uint64_t>(n0 + (tid & 63u)) * nsc;

        const uint8_t* const sW_lane = u.sW + (wave * 16u + c) * 136u + h * 8u;
        const uint16_t* const sN_lane = sN + c * 136u + h * 8u;
        const float* const sSc_lane = sSc + wave * 16u + h * 8u;

        #pragma unroll 1
        for (uint32_t g = 0u; g < nsc; ++g) {
            const uint32_t g_off = g * 128u;
            const uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + g_off);
            const uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + g_off);
            const uint8_t* __restrict__ wg = w_ptr0 + g_off;
            const uint4 wv0 = *reinterpret_cast<const uint4*>(wg);
            const uint4 wv1 = *reinterpret_cast<const uint4*>(wg + w_stride16);
            const uint4 wv2 = *reinterpret_cast<const uint4*>(wg + 2u * w_stride16);
            const uint4 wv3 = *reinterpret_cast<const uint4*>(wg + 3u * w_stride16);
            float sc_val = 0.0f;
            if (tid < 64u) {
                sc_val = ws_ptr[g];
            }

            dst_n_lo[0] = nv0;
            dst_n_lo[136] = nv1;
            dst_w0[  0] = make_uint2(wv0.x, wv0.y);
            dst_w0[  1] = make_uint2(wv0.z, wv0.w);
            dst_w0[272] = make_uint2(wv1.x, wv1.y);
            dst_w0[273] = make_uint2(wv1.z, wv1.w);
            dst_w0[544] = make_uint2(wv2.x, wv2.y);
            dst_w0[545] = make_uint2(wv2.z, wv2.w);
            dst_w0[816] = make_uint2(wv3.x, wv3.y);
            dst_w0[817] = make_uint2(wv3.z, wv3.w);
            if (tid < 64u) {
                sSc[tid] = sc_val;
            }
            ferrite_w81_lds_barrier();

            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint2 cv = *reinterpret_cast<const uint2*>(sW_lane + ks * 16u);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv = *reinterpret_cast<const uint4*>(sN_lane + ks * 16u);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], sSc_lane[j], acc[j]);
            }
            if (g + 1u < nsc) {
                ferrite_w81_lds_barrier();
            }
        }

        if (c < t_cnt) {
            const uint64_t z_off = static_cast<uint64_t>(t0 + c) * lr
                                 + n0 + wave * 16u + h * 8u;
            const float4 z0 = {
                ferrite_bf16_round(ferrite_silu_f32(acc[0] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[1] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[2] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[3] * inv_hc))
            };
            const float4 z1 = {
                ferrite_bf16_round(ferrite_silu_f32(acc[4] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[5] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[6] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc[7] * inv_hc))
            };
            *reinterpret_cast<float4*>(out_z + z_off) = z0;
            *reinterpret_cast<float4*>(out_z + z_off + 4u) = z1;
        }
    } else {
        // ---- inject rows (blockIdx.x == 4): w_inj [hc=4, hn] bf16.
        // All 4 waves stage sN + sInjW coalesced per 128-K group, split the 8
        // K-steps 2/wave (ks = wave*2, wave*2 + 1), and reduce once at the end.
        const uint32_t ir = (tid & 63u) >> 4;         // 0..3 for tid < 64
        const uint32_t icol8 = (tid & 15u) * 8u;      // 0, 8, ..., 120
        const uint32_t hc_clamped = min(hc, 4u);
        const uint32_t w_row = min(ir, hc_clamped - 1u);
        const uint16_t* __restrict__ inj_ptr =
            w_inj + static_cast<uint64_t>(w_row) * hn + icol8;
        uint4* const dst_inj = reinterpret_cast<uint4*>(u.inj.sInjW + ir * 136u + icol8);

        const uint32_t inj_c = min(c, hc_clamped - 1u);
        const uint16_t* const sInj_lane =
            u.inj.sInjW + inj_c * 136u + wave * 32u + h * 8u;
        const uint16_t* const sN_inj_lane =
            sN + c * 136u + wave * 32u + h * 8u;

        #pragma unroll 1
        for (uint32_t g = 0u; g < nsc; ++g) {
            const uint32_t g_off = g * 128u;
            const uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + g_off);
            const uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + g_off);
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (tid < 64u) {
                wv = *reinterpret_cast<const uint4*>(inj_ptr + g_off);
            }

            dst_n_lo[0] = nv0;
            dst_n_lo[136] = nv1;
            if (tid < 64u) {
                *dst_inj = wv;
            }
            ferrite_w81_lds_barrier();

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint4 wv_k = *reinterpret_cast<const uint4*>(sInj_lane + ks * 16u);
                const uint4 nv_k = *reinterpret_cast<const uint4*>(sN_inj_lane + ks * 16u);
                const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_k);
                acc = ferrite_w51_bf16_step(af, bf, acc);
            }
            if (g + 1u < nsc) {
                ferrite_w81_lds_barrier();
            }
        }

        // Only rows 0..3 (h == 0, j = 0..3) are needed; u.inj.sPart does not
        // overlap u.inj.sInjW, so no barrier is needed before storing partials.
        if (h == 0u) {
            u.inj.sPart[(wave * 4u + 0u) * 24u + c] = acc[0];
            u.inj.sPart[(wave * 4u + 1u) * 24u + c] = acc[1];
            u.inj.sPart[(wave * 4u + 2u) * 24u + c] = acc[2];
            u.inj.sPart[(wave * 4u + 3u) * 24u + c] = acc[3];
        }
        ferrite_w81_lds_barrier();

        if (tid < t_cnt * 4u) {
            const uint32_t tc = tid >> 2;
            const uint32_t row = tid & 3u;
            if (row < hc) {
                const float s = u.inj.sPart[(0u * 4u + row) * 24u + tc]
                              + u.inj.sPart[(1u * 4u + row) * 24u + tc]
                              + u.inj.sPart[(2u * 4u + row) * 24u + tc]
                              + u.inj.sPart[(3u * 4u + row) * 24u + tc];
                out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                    2.0f * ferrite_sigmoid_f32(s * inv_hc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (c5a-t64) Wave 83 wide-prefill T_TILE = 64 twin of `ferrite_w81_hc_down_inj_fp8_wmma_lds`.
// Same exact 11-arg ABI, grid = (5, ceil(t_total / 64), 1), block = (256, 1, 1).
//
// Slices K (hn = 8192) by kTKT = 64 across 64 tokens per CTA (4x fewer w_down
// reads than T=16), software-pipelining next-slice global loads across WMMAs
// using LDS-only barriers (`ferrite_w81_lds_barrier`). Preserves the exact 128-K
// ws_down group fold (two 64-K slices per group) -> bit-exact vs
// `ferrite_w81_hc_down_inj_fp8_wmma_lds`.
//
// Total LDS: 9,216 B (`sN[64 * 72]`) + 4,608 B (`sW[64 * 72]` union
// `sInjW[4 * 72] + sPart[2 * 4 * 4 * 24]`) + 256 B (`sSc[64]`) = 14,080 B.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_hc_down_inj_fp8_wmma_t64(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192]
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ out_z,              // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    float inv_hc,
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t n0 = blockIdx.x * 64u;   // 0, 64, 128, 192 (< lr), or 256 (w_inj)
    const uint32_t t0 = ferrite_block_y() * 64u;
    if (t0 >= t_total) return;
    if (n0 >= lr && (w_inj == nullptr || out_inj == nullptr || hc == 0u)) return;

    const uint32_t t_cnt = min(64u, t_total - t0);
    const uint32_t tid = threadIdx.x;       // 0..255
    const uint32_t wave = tid >> 5;         // 0..7
    const uint32_t lane = tid & 31u;        // 0..31
    const uint32_t c = lane & 15u;          // D column = token slot 0..15 within tile
    const uint32_t h = lane >> 4;           // K half: 8 of 16 K per step; D rows h*8+0..7
    const uint32_t nsc = hn / 128u;         // 64 scale groups
    const uint32_t n_slices = nsc * 2u;     // 128 slices of kTKT = 64

    // 14,080 B total LDS: 9,216 (sN) + 4,608 (sW union inj) + 256 (sSc).
    __shared__ __align__(16) uint16_t sN[64 * 72];
    __shared__ __align__(16) union {
        __align__(16) uint8_t sW[64 * 72];              // 4,608 B (8-B aligned rows)
        struct {
            __align__(16) uint16_t sInjW[4 * 72];       //   576 B (16-B aligned rows)
            __align__(16) float sPart[2 * 4 * 4 * 24];  // 3,072 B (0-conflict stride 24)
        } inj;                                          // 3,648 B <= 4,608 B
    } u;
    __shared__ __align__(16) float sSc[64];

    // Coalesced `norm_bf16` staging pointers (2 uint4 loads/thread = 8 KiB per 64-K slice).
    const uint32_t nr = tid >> 3;                       // 0..31
    const uint32_t ncol8 = (tid & 7u) * 8u;             // 0, 8, ..., 56
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 32u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        norm_bf16 + static_cast<uint64_t>(tok_lo) * hn + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        norm_bf16 + static_cast<uint64_t>(tok_hi) * hn + ncol8;
    uint4* const dst_n_lo = reinterpret_cast<uint4*>(sN + nr * 72u + ncol8);
    uint4* const dst_n_hi = reinterpret_cast<uint4*>(sN + (nr + 32u) * 72u + ncol8);

    if (n0 < lr) {
        // ---- down rows: 4 row-waves (16 rows each) x 2 token-waves (32 tokens each).
        const uint32_t wr0 = tid >> 2;                  // 0..63
        const uint32_t wcol16 = (tid & 3u) * 16u;       // 0, 16, 32, 48
        const uint32_t w_row = min(n0 + wr0, lr - 1u);
        const uint8_t* __restrict__ w_ptr0 =
            w_down + static_cast<uint64_t>(w_row) * hn + wcol16;
        uint2* const dst_w0 = reinterpret_cast<uint2*>(u.sW + wr0 * 72u + wcol16);
        const uint32_t ws_row = min(n0 + (tid & 63u), lr - 1u);
        const float* __restrict__ ws_ptr =
            ws_down + static_cast<uint64_t>(ws_row) * nsc;

        const uint32_t wm = wave & 3u;                  // 0..3: 16 rows/wave
        const uint32_t wn = wave >> 2u;                 // 0..1: 32 tokens/wave
        const uint8_t* const sW_lane = u.sW + (wm * 16u + c) * 72u + h * 8u;
        const uint16_t* const sN_lane0 = sN + (wn * 32u + c) * 72u + h * 8u;
        const uint16_t* const sN_lane1 = sN + (wn * 32u + 16u + c) * 72u + h * 8u;
        const float* const sSc_lane = sSc + wm * 16u + h * 8u;

        ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
        uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
        uint4 wv = *reinterpret_cast<const uint4*>(w_ptr0);
        float sc_val = (tid < 64u) ? ws_ptr[0] : 0.0f;

        #pragma unroll 1
        for (uint32_t s = 0u; s < n_slices; ++s) {
            *dst_n_lo = nv0;
            *dst_n_hi = nv1;
            dst_w0[0] = make_uint2(wv.x, wv.y);
            dst_w0[1] = make_uint2(wv.z, wv.w);
            if ((s & 1u) == 0u && tid < 64u) {
                sSc[tid] = sc_val;
            }
            ferrite_w81_lds_barrier();

            const uint32_t sn = s + 1u;
            if (sn < n_slices) {
                const uint32_t s_off = sn * 64u;
                nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + s_off);
                nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + s_off);
                wv = *reinterpret_cast<const uint4*>(w_ptr0 + s_off);
                if ((sn & 1u) == 0u && tid < 64u) {
                    sc_val = ws_ptr[sn >> 1];
                }
            }

            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint2 cv = *reinterpret_cast<const uint2*>(sW_lane + ks * 16u);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv_a = *reinterpret_cast<const uint4*>(sN_lane0 + ks * 16u);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_a);
                raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
                const uint4 nv_b = *reinterpret_cast<const uint4*>(sN_lane1 + ks * 16u);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_b);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
            }

            if ((s & 1u) == 1u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float sc = sSc_lane[j];
                    acc0[j] = fmaf(raw0[j], sc, acc0[j]);
                    acc1[j] = fmaf(raw1[j], sc, acc1[j]);
                }
                raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }

            if (sn < n_slices) {
                ferrite_w81_lds_barrier();
            }
        }

        const uint32_t out_row = n0 + wm * 16u + h * 8u;
        if (out_row < lr) {
            const uint32_t tc0 = wn * 32u + c;
            if (tc0 < t_cnt) {
                const uint64_t z_off0 = static_cast<uint64_t>(t0 + tc0) * lr + out_row;
                const float4 z0 = {
                    ferrite_bf16_round(ferrite_silu_f32(acc0[0] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[1] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[2] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[3] * inv_hc))
                };
                const float4 z1 = {
                    ferrite_bf16_round(ferrite_silu_f32(acc0[4] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[5] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[6] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc0[7] * inv_hc))
                };
                *reinterpret_cast<float4*>(out_z + z_off0) = z0;
                *reinterpret_cast<float4*>(out_z + z_off0 + 4u) = z1;
            }
            const uint32_t tc1 = wn * 32u + 16u + c;
            if (tc1 < t_cnt) {
                const uint64_t z_off1 = static_cast<uint64_t>(t0 + tc1) * lr + out_row;
                const float4 z0 = {
                    ferrite_bf16_round(ferrite_silu_f32(acc1[0] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[1] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[2] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[3] * inv_hc))
                };
                const float4 z1 = {
                    ferrite_bf16_round(ferrite_silu_f32(acc1[4] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[5] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[6] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc1[7] * inv_hc))
                };
                *reinterpret_cast<float4*>(out_z + z_off1) = z0;
                *reinterpret_cast<float4*>(out_z + z_off1 + 4u) = z1;
            }
        }
    } else {
        // ---- inject rows (blockIdx.x == 4): w_inj [hc=4, hn] bf16.
        const uint32_t ir = tid >> 3;                   // 0..3 for tid < 32
        const uint32_t icol8 = (tid & 7u) * 8u;         // 0, 8, ..., 56
        const uint32_t hc_clamped = min(hc, 4u);
        const uint32_t w_row = min(ir, hc_clamped - 1u);
        const uint16_t* __restrict__ inj_ptr =
            w_inj + static_cast<uint64_t>(w_row) * hn + icol8;
        uint4* const dst_inj = reinterpret_cast<uint4*>(u.inj.sInjW + ir * 72u + icol8);

        const uint32_t nt = wave & 3u;                  // 0..3: token-tile
        const uint32_t kh = wave >> 2u;                 // 0..1: K half within 64-slice
        const uint32_t inj_c = min(c, hc_clamped - 1u);
        const uint16_t* const sInj_lane =
            u.inj.sInjW + inj_c * 72u + kh * 32u + h * 8u;
        const uint16_t* const sN_inj_lane =
            sN + (nt * 16u + c) * 72u + kh * 32u + h * 8u;

        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
        uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
        uint4 wv = (tid < 32u) ? *reinterpret_cast<const uint4*>(inj_ptr)
                               : make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 1
        for (uint32_t s = 0u; s < n_slices; ++s) {
            *dst_n_lo = nv0;
            *dst_n_hi = nv1;
            if (tid < 32u) {
                *dst_inj = wv;
            }
            ferrite_w81_lds_barrier();

            const uint32_t sn = s + 1u;
            if (sn < n_slices) {
                const uint32_t s_off = sn * 64u;
                nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + s_off);
                nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + s_off);
                if (tid < 32u) {
                    wv = *reinterpret_cast<const uint4*>(inj_ptr + s_off);
                }
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint4 wv_k = *reinterpret_cast<const uint4*>(sInj_lane + ks * 16u);
                const uint4 nv_k = *reinterpret_cast<const uint4*>(sN_inj_lane + ks * 16u);
                const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_k);
                acc = ferrite_w51_bf16_step(af, bf, acc);
            }

            if (sn < n_slices) {
                ferrite_w81_lds_barrier();
            }
        }

        if (h == 0u) {
            u.inj.sPart[((kh * 4u + nt) * 4u + 0u) * 24u + c] = acc[0];
            u.inj.sPart[((kh * 4u + nt) * 4u + 1u) * 24u + c] = acc[1];
            u.inj.sPart[((kh * 4u + nt) * 4u + 2u) * 24u + c] = acc[2];
            u.inj.sPart[((kh * 4u + nt) * 4u + 3u) * 24u + c] = acc[3];
        }
        ferrite_w81_lds_barrier();

        if (tid < t_cnt * 4u) {
            const uint32_t tc = tid >> 2;
            const uint32_t row = tid & 3u;
            const uint32_t nt_out = tc >> 4;
            const uint32_t c_out = tc & 15u;
            if (row < hc) {
                const float s = u.inj.sPart[((0u * 4u + nt_out) * 4u + row) * 24u + c_out]
                              + u.inj.sPart[((1u * 4u + nt_out) * 4u + row) * 24u + c_out];
                out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                    2.0f * ferrite_sigmoid_f32(s * inv_hc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// (c5b) Batched gated mix + quantize: g = sigmoid(W_up @ z) per (stream,
// channel), x[i] = 0.25 * sum_s g[s,i] * N[s,i] (bf16-stored), then the
// symmetric i8 quantization of the STORED x per 128-channel block. The
// w_up [8192, 256] E4M3 matrix is read ONCE per 16-token tile (K = 256 =
// 16 WMMA K-steps; 4 per-64-K scale groups) instead of once per token.
//
// Ownership: grid (16, ceil(T/16)), block 256 = 8 waves. ONE workgroup
// owns ONE 128-channel block (blk = blockIdx.x); wave w owns channels
// ch = blk*128 + w*16 .. +15 across ALL FOUR streams as FOUR 16-row
// N-tiles (tile t = stream t, 16 channels; tile row r = ch_local). The
// sequential s = 0..3 stream fold of the scalar twin stays INSIDE one
// wave (the four tiles of a channel), bit-order preserved; the bf16 gate
// rounding, the STORED-x quantization and the lane*4 + i FWHT layout are
// the single twin's verbatim epilogue.
//
// Wave 81 upgrade (backported from Wave 63C/71A):
//   - Union `sZ[16 * 264]` and bf16 `sX[16 * 128]` (8.25 KiB total LDS)
//   - Fast `ferrite_w63c_e4m3x8_to_bf16` + unrolled `g` (2x) and `ks` (4x)
//   - Vectorized `float4` z stage, `uint4` norm_bf16 loads, `uint4` out_x stores
//   - 8-wave parallel DPP FWHT-128 + packed `uint32_t` i8 store epilogue
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_up_mix_quant_i8_wmma(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    const uint32_t blk = blockIdx.x;        // 0..15: the 128-channel block
    const uint32_t t0 = ferrite_block_y() * 16u;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;         // 0..7: 16 channels each
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;          // D column = this lane's token
    const uint32_t h = lane >> 4;           // K half

    __shared__ __align__(16) union {
        __align__(16) uint16_t sZ[16 * 264];  // 8448 B (8.25 KiB) bf16 z tile
        __align__(16) uint16_t sX[16 * 128];  // 4096 B (4 KiB) stored-x bf16 planes
    } lds;

    // Stage the tile's z rows (clamped past the tail; exact bf16 values).
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 256u;            // 0..1023
        const uint32_t srow = i >> 6;                 // 0..15 (token slot)
        const uint32_t sc = (i & 63u) * 4u;           // 0..252 (4-element group)
        const uint32_t stok = min(srow, t_cnt - 1u);
        const float4 zv = *reinterpret_cast<const float4*>(z + (static_cast<uint64_t>(t0) + stok) * lr + sc);
        uint2 pk;
        pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(lds.sZ + srow * 264u + sc) = pk;
    }
    ferrite_w81_lds_barrier();

    // This wave's 16 channels: ch = ch_base + (h*8 + j) for D slot j.
    const uint32_t ch_base = blk * 128u + wave * 16u;
    const uint32_t tok = t0 + c;

    // Running per-(lane, slot) mix accumulators: sequential s = 0..3 stream fold.
    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        // A operand: lane l holds A[c][h*8+j] -> A row = ch_base + c of
        // stream `strm` (E4M3 codes, 8 per fragment).
        const uint64_t row0 = static_cast<uint64_t>(strm) * n + ch_base + c;
        const uint8_t* __restrict__ codes = w_up + row0 * lr;
        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv = *reinterpret_cast<const uint4*>(lds.sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            // Per-row fold: D slot j = row h*8+j -> w_up row
            // strm*n + ch_base + h*8 + j; each row's group-g scale sits one
            // ROW (4 floats) further along, so the walk strides by 4, not 1.
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], ss[j * 4u], acc[j]);
            }
        }
        // g = bf16_round(sigmoid(acc)) per D slot, then the running stream fold.
        if (c < t_cnt) {
            const uint64_t nrow = static_cast<uint64_t>(tok) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow);
            const uint32_t words[4] = { nv.x, nv.y, nv.z, nv.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] >> 16));
                x[2u * j + 0u] = fmaf(g0, n0f, x[2u * j + 0u]);
                x[2u * j + 1u] = fmaf(g1, n1f, x[2u * j + 1u]);
            }
        }
    }
    ferrite_w81_lds_barrier();

    // Store the mixed x per (token, channel): vectorized bf16 out_x + lds.sX.
    if (c < t_cnt) {
        const uint64_t xoff = static_cast<uint64_t>(tok) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    ferrite_w81_lds_barrier();

    // 8-wave parallel DPP FWHT-128 + packed uint32_t i8 store epilogue.
    #pragma unroll 1
    for (uint32_t tt = wave; tt < t_cnt; tt += 8u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
        }
    }
}

// ---------------------------------------------------------------------------
// (c5b-t32) Wave 81 wide-prefill T_TILE = 32 twin of `ferrite_hc_up_mix_quant_i8_wmma`.
// Same exact 13-arg ABI, grid = (16, ceil(T / 32), 1), block = 256.
//
// Each workgroup handles up to 32 tokens (`t0 = blockIdx.y * 32`), reading and
// decoding `w_up` (and `ws_up`) ONCE across both 16-token halves (2x less weight
// DRAM + decode ALU). Unioned LDS holds `sZ[32 * 264]` (16.5 KiB) overlapping
// `sX[32 * 128]` (8 KiB) -> 16.5 KiB total LDS (<= 24 KiB), 0 B private segment,
// 0 spills, bit-exact vs `ferrite_hc_up_mix_quant_i8_wmma`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_hc_up_mix_quant_i8_wmma_t32(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    const uint32_t blk = blockIdx.x;        // 0..15: the 128-channel block
    const uint32_t t0 = ferrite_block_y() * 32u;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(32u, t_total - t0);
    const uint32_t t_cnt0 = min(16u, t_cnt);
    const uint32_t t_cnt1 = (t_cnt > 16u) ? (t_cnt - 16u) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;         // 0..7: 16 channels each
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;          // D column = this lane's token within 16-tok half
    const uint32_t h = lane >> 4;           // K half

    __shared__ __align__(16) union {
        __align__(16) uint16_t sZ[32 * 264];  // 16896 B (16.5 KiB) bf16 z tile (2 x 16 tokens)
        __align__(16) uint16_t sX[32 * 128];  //  8192 B (8 KiB) stored-x bf16 planes (32 tokens)
    } lds;

    // Stage up to 32 z rows (clamped past the tail; exact bf16 values).
    #pragma unroll 4
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t i = tid + k * 256u;            // 0..2047
        const uint32_t srow = i >> 6;                 // 0..31 (token slot)
        const uint32_t sc = (i & 63u) * 4u;           // 0..252 (4-element group)
        const uint32_t stok = min(srow, t_cnt - 1u);
        const float4 zv = *reinterpret_cast<const float4*>(z + (static_cast<uint64_t>(t0) + stok) * lr + sc);
        uint2 pk;
        pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(lds.sZ + srow * 264u + sc) = pk;
    }
    ferrite_w81_lds_barrier();

    const uint32_t ch_base = blk * 128u + wave * 16u;

    // Running per-(lane, slot) mix accumulators for half 0 and half 1.
    float x0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float x1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        const uint64_t row0 = static_cast<uint64_t>(strm) * n + ch_base + c;
        const uint8_t* __restrict__ codes = w_up + row0 * lr;
        ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(lds.sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
                raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(lds.sZ + (16u + c) * 264u + k0);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
            }
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sc = ss[j * 4u];
                acc0[j] = fmaf(raw0[j], sc, acc0[j]);
                acc1[j] = fmaf(raw1[j], sc, acc1[j]);
            }
        }
        if (c < t_cnt0) {
            const uint64_t nrow0 = static_cast<uint64_t>(t0 + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0);
            const uint32_t words0[4] = { nv0.x, nv0.y, nv0.z, nv0.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words0[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words0[j] >> 16));
                x0[2u * j + 0u] = fmaf(g0, n0f, x0[2u * j + 0u]);
                x0[2u * j + 1u] = fmaf(g1, n1f, x0[2u * j + 1u]);
            }
        }
        if (c < t_cnt1) {
            const uint64_t nrow1 = static_cast<uint64_t>(t0 + 16u + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1);
            const uint32_t words1[4] = { nv1.x, nv1.y, nv1.z, nv1.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words1[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words1[j] >> 16));
                x1[2u * j + 0u] = fmaf(g0, n0f, x1[2u * j + 0u]);
                x1[2u * j + 1u] = fmaf(g1, n1f, x1[2u * j + 1u]);
            }
        }
    }
    ferrite_w81_lds_barrier();

    // Store mixed x for both 16-token halves: vectorized bf16 out_x + lds.sX.
    if (c < t_cnt0) {
        const uint64_t xoff0 = static_cast<uint64_t>(t0 + c) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff0) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    if (c < t_cnt1) {
        const uint64_t xoff1 = static_cast<uint64_t>(t0 + 16u + c) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff1) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + ((16u + c) * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    ferrite_w81_lds_barrier();

    // 8-wave parallel DPP FWHT-128 + packed uint32_t i8 store epilogue (up to 4 tokens/wave).
    #pragma unroll 1
    for (uint32_t tt = wave; tt < t_cnt; tt += 8u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
        }
    }
}

// ---------------------------------------------------------------------------
// (c5b-t64) Wave 83 wide-prefill T_TILE = 64 twin of `ferrite_w81_hc_up_mix_quant_i8_wmma_t32`.
// Same exact 13-arg ABI, grid = (16, ceil(t_total / 64), 1), block = 256.
//
// Slices K = 256 into 4 passes of kTKT = 64 (`g = 0..3`), reading `w_up` and
// `ws_up` ONCE across all 64 tokens (2x lower weight DRAM than T=32).
// Unioned LDS holds `sZ[64 * 72]` (9,216 B, 16-B aligned rows) overlapping
// `sX[32 * 128]` (8,192 B, processed in two 32-token sub-batches) -> 9,216 B
// total LDS, 0 B private segment, 0 spills, bit-exact vs `t32`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_hc_up_mix_quant_i8_wmma_t64(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (kernel a's output)
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    const uint32_t blk = blockIdx.x;        // 0..15: the 128-channel block
    const uint32_t t0 = ferrite_block_y() * 64u;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(64u, t_total - t0);
    const uint32_t t_cnt0 = min(16u, t_cnt);
    const uint32_t t_cnt1 = (t_cnt > 16u) ? min(16u, t_cnt - 16u) : 0u;
    const uint32_t t_cnt2 = (t_cnt > 32u) ? min(16u, t_cnt - 32u) : 0u;
    const uint32_t t_cnt3 = (t_cnt > 48u) ? (t_cnt - 48u) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;         // 0..7: 16 channels each
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;          // D column = token within 16-tok quarter
    const uint32_t h = lane >> 4;           // K half

    __shared__ __align__(16) union {
        __align__(16) uint16_t sZ[64 * 72];  // 9,216 B (9 KiB) bf16 z 64-K slice (64 tokens)
        __align__(16) uint16_t sX[32 * 128]; // 8,192 B (8 KiB) stored-x bf16 planes (32-tok sub-batch)
    } lds;

    const uint32_t ch_base = blk * 128u + wave * 16u;

    // Running per-(lane, slot) mix accumulators for the 4 x 16-token quarters.
    float x0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float x1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float x2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float x3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        const uint64_t row0 = static_cast<uint64_t>(strm) * n + ch_base + c;
        const uint8_t* __restrict__ codes = w_up + row0 * lr;
        ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            #pragma unroll 1
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * 256u;     // 0..1023
                const uint32_t srow = i >> 4;          // 0..63 (token slot)
                const uint32_t sc = (i & 15u) * 4u;    // 0..60 (4-element group)
                const uint32_t stok = min(srow, t_cnt - 1u);
                const float4 zv = *reinterpret_cast<const float4*>(
                    z + (static_cast<uint64_t>(t0) + stok) * lr + g * 64u + sc);
                uint2 pk;
                pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
                pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
                *reinterpret_cast<uint2*>(lds.sZ + srow * 72u + sc) = pk;
            }
            ferrite_w81_lds_barrier();

            ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k_local = ks * 16u + h * 8u;
                const uint32_t k0 = g * 64u + k_local;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(lds.sZ + c * 72u + k_local);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
                raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
                const uint4 nv1 = *reinterpret_cast<const uint4*>(lds.sZ + (16u + c) * 72u + k_local);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
                const uint4 nv2 = *reinterpret_cast<const uint4*>(lds.sZ + (32u + c) * 72u + k_local);
                const ferrite_w51_bf16v bf2 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv2);
                raw2 = ferrite_w51_bf16_step(af, bf2, raw2);
                const uint4 nv3 = *reinterpret_cast<const uint4*>(lds.sZ + (48u + c) * 72u + k_local);
                const ferrite_w51_bf16v bf3 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv3);
                raw3 = ferrite_w51_bf16_step(af, bf3, raw3);
            }
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sc = ss[j * 4u];
                acc0[j] = fmaf(raw0[j], sc, acc0[j]);
                acc1[j] = fmaf(raw1[j], sc, acc1[j]);
                acc2[j] = fmaf(raw2[j], sc, acc2[j]);
                acc3[j] = fmaf(raw3[j], sc, acc3[j]);
            }
            ferrite_w81_lds_barrier();
        }

        if (c < t_cnt0) {
            const uint64_t nrow0 = static_cast<uint64_t>(t0 + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0);
            const uint32_t words0[4] = { nv0.x, nv0.y, nv0.z, nv0.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words0[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words0[j] >> 16));
                x0[2u * j + 0u] = fmaf(g0, n0f, x0[2u * j + 0u]);
                x0[2u * j + 1u] = fmaf(g1, n1f, x0[2u * j + 1u]);
            }
        }
        if (c < t_cnt1) {
            const uint64_t nrow1 = static_cast<uint64_t>(t0 + 16u + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1);
            const uint32_t words1[4] = { nv1.x, nv1.y, nv1.z, nv1.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words1[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words1[j] >> 16));
                x1[2u * j + 0u] = fmaf(g0, n0f, x1[2u * j + 0u]);
                x1[2u * j + 1u] = fmaf(g1, n1f, x1[2u * j + 1u]);
            }
        }
        if (c < t_cnt2) {
            const uint64_t nrow2 = static_cast<uint64_t>(t0 + 32u + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv2 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow2);
            const uint32_t words2[4] = { nv2.x, nv2.y, nv2.z, nv2.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc2[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc2[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words2[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words2[j] >> 16));
                x2[2u * j + 0u] = fmaf(g0, n0f, x2[2u * j + 0u]);
                x2[2u * j + 1u] = fmaf(g1, n1f, x2[2u * j + 1u]);
            }
        }
        if (c < t_cnt3) {
            const uint64_t nrow3 = static_cast<uint64_t>(t0 + 48u + c) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv3 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow3);
            const uint32_t words3[4] = { nv3.x, nv3.y, nv3.z, nv3.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc3[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc3[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words3[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words3[j] >> 16));
                x3[2u * j + 0u] = fmaf(g0, n0f, x3[2u * j + 0u]);
                x3[2u * j + 1u] = fmaf(g1, n1f, x3[2u * j + 1u]);
            }
        }
    }

    // Sub-batch 0 (tokens [t0, t0 + t_cnt_01)): store out_x + lds.sX, then FWHT + i8 quant.
    if (c < t_cnt0) {
        const uint64_t xoff0 = static_cast<uint64_t>(t0 + c) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x0[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x0[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff0) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    if (c < t_cnt1) {
        const uint64_t xoff1 = static_cast<uint64_t>(t0 + 16u + c) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x1[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff1) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + ((16u + c) * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    ferrite_w81_lds_barrier();

    const uint32_t t_cnt_01 = min(32u, t_cnt);
    #pragma unroll 1
    for (uint32_t tt = wave; tt < t_cnt_01; tt += 8u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
        }
    }

    // Sub-batch 1 (tokens [t0 + 32, t0 + 32 + t_cnt_23)): reuse 8 KiB lds.sX.
    const uint32_t t_cnt_23 = (t_cnt > 32u) ? (t_cnt - 32u) : 0u;
    if (t_cnt_23 > 0u) {
        ferrite_w81_lds_barrier();
        if (c < t_cnt2) {
            const uint64_t xoff2 = static_cast<uint64_t>(t0 + 32u + c) * n + ch_base + h * 8u;
            uint4 xb_vec;
            xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x2[0] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x2[1] * inv_hc)) << 16);
            xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x2[2] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x2[3] * inv_hc)) << 16);
            xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x2[4] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x2[5] * inv_hc)) << 16);
            xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x2[6] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x2[7] * inv_hc)) << 16);
            *reinterpret_cast<uint4*>(out_x + xoff2) = xb_vec;
            *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
        }
        if (c < t_cnt3) {
            const uint64_t xoff3 = static_cast<uint64_t>(t0 + 48u + c) * n + ch_base + h * 8u;
            uint4 xb_vec;
            xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x3[0] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x3[1] * inv_hc)) << 16);
            xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x3[2] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x3[3] * inv_hc)) << 16);
            xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x3[4] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x3[5] * inv_hc)) << 16);
            xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x3[6] * inv_hc))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(x3[7] * inv_hc)) << 16);
            *reinterpret_cast<uint4*>(out_x + xoff3) = xb_vec;
            *reinterpret_cast<uint4*>(lds.sX + ((16u + c) * 128u) + wave * 16u + h * 8u) = xb_vec;
        }
        ferrite_w81_lds_barrier();

        #pragma unroll 1
        for (uint32_t tt = wave; tt < t_cnt_23; tt += 8u) {
            const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
            float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
            float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
            float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
            float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
            if (do_fwht != 0) {
                ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                                fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const int32_t q0 = __float2int_rn(xf0 * inv_s);
            const int32_t q1 = __float2int_rn(xf1 * inv_s);
            const int32_t q2 = __float2int_rn(xf2 * inv_s);
            const int32_t q3 = __float2int_rn(xf3 * inv_s);
            const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                                  | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                                  | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                                  | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            const uint64_t ioff = (static_cast<uint64_t>(t0) + 32u + tt) * n + blk * 128u + lane * 4u;
            *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
            if (lane == 0u) {
                out_scales[(static_cast<uint64_t>(t0) + 32u + tt) * 16u + blk] = scale;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w56_hc_read_fused(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N (grouped_rmsnorm's output)
    const uint8_t* __restrict__ w_down,     // [256, 8192] E4M3 codes
    const float* __restrict__ ws_down,      // [256, 64] f32 per-128-K scales
    const uint16_t* __restrict__ w_inj,     // [4, 8192] bf16, nullable
    float* __restrict__ z,                  // [T, 256] bf16-rounded silu, as f32
    float* __restrict__ out_inj,            // [T, 4] nullable
    const uint8_t* __restrict__ w_up,       // [8192, 256] E4M3 codes
    const float* __restrict__ ws_up,        // [8192, 4] f32 per-64-K scales
    uint16_t* __restrict__ out_x,           // [T, 2048] the block input, bf16
    int8_t* __restrict__ out_i8,            // [T, 2048] quantized x
    float* __restrict__ out_scales,         // [T, 16] one f32 per 128-K block
    unsigned int* __restrict__ barrier,     // [2 * ceil(T/16)] (arrive, gate)
    int do_fwht,
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t hc,                            // 4
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;            // D column = this lane's token
    const uint32_t h = lane >> 4;             // K half
    const uint32_t nsc = hn / 128u;           // 64 scale groups

    // Wave 63C: union A-half and B-half LDS (28,928 B -> 12,288 B) and store
    // sX as bf16 overlapping sZ after the strm loop completes.
    __shared__ __align__(16) union {
        struct {
            float sPart[8 * 256];             // [wave][token slot c][row h*8+j]
            float sScale[64u * 16u];
        } a;
        __align__(16) uint16_t sZ[16 * 264];  // 8.25 KiB bf16 z tile
        __align__(16) uint16_t sX[16 * 128];  // 4 KiB stored-x bf16 planes
    } lds;

    if (blockIdx.x < 17u) {
        // ================= A half: down_inj_wmma ============================
        const uint32_t nt = blockIdx.x;       // 0..16: one 16-row N tile
        const uint32_t n0 = nt * 16u;
        const uint64_t nrow = static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * hn;

        if (n0 < lr) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * 256u;
                const uint32_t r = i >> 6;
                const uint32_t g = i & 63u;
                lds.a.sScale[g * 16u + r] =
                    ws_down[static_cast<uint64_t>(n0 + r) * nsc + g];
            }
            __syncthreads();
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(n0 + c) * hn;
            const uint32_t g_lo = wave * (nsc / 8u);
            ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (uint32_t g = g_lo; g < g_lo + nsc / 8u; ++g) {
                ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
                    const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                    const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                    const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                    const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                    raw = ferrite_w51_bf16_step(af, bf, raw);
                }
                const float* srow = lds.a.sScale + g * 16u + h * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = fmaf(raw[j], srow[j], acc[j]);
                }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc[j];
            }
        } else {
            if (w_inj != nullptr) {
                const uint16_t* __restrict__ wr =
                    w_inj + static_cast<uint64_t>(min(c, hc - 1u)) * hn;
                const uint32_t ks_lo = wave * (hn / 16u / 8u);
                ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 1
                for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
                    const uint32_t k0 = ks * 16u + h * 8u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
                    const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                    const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
                    const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                    raw = ferrite_w51_bf16_step(af, bf, raw);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw[j];
                }
            }
        }
        __syncthreads();

        const uint32_t row = tid & 15u;
        const uint32_t tc = tid >> 4;
        if (tc < t_cnt) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s += lds.a.sPart[(w * 16u + tc) * 16u + row];
            }
            if (n0 < lr) {
                z[static_cast<uint64_t>(t0 + tc) * lr + n0 + row] =
                    ferrite_bf16_round(ferrite_silu_f32(s * inv_hc));
            } else if (row < hc && w_inj != nullptr && out_inj != nullptr) {
                out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                    2.0f * ferrite_sigmoid_f32(s * inv_hc);
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            atomicAdd(&barrier[ferrite_block_y() * 2u], 1u);
        }
        return;
    }

    // ================= B half: up_mix_quant_i8_wmma =======================
    const uint32_t blk = blockIdx.x - 17u;    // 0..15: the 128-channel block
    if (tid == 0u) {
        while (atomicAdd(&barrier[ferrite_block_y() * 2u], 0u) < 17u) {
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence();
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 256u;
        const uint32_t srow = i >> 6;
        const uint32_t sc = (i & 63u) * 4u;
        const uint32_t stok = min(srow, t_cnt - 1u);
        const float4 zv = *reinterpret_cast<const float4*>(z + (static_cast<uint64_t>(t0) + stok) * lr + sc);
        uint2 pk;
        pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(lds.sZ + srow * 264u + sc) = pk;
    }
    __syncthreads();

    const uint32_t ch_base = blk * 128u + wave * 16u;
    const uint32_t tok = t0 + c;
    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        const uint64_t row0 = static_cast<uint64_t>(strm) * n + ch_base + c;
        const uint8_t* __restrict__ codes = w_up + row0 * lr;
        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv = *reinterpret_cast<const uint4*>(lds.sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], ss[j * 4u], acc[j]);
            }
        }
        if (c < t_cnt) {
            const uint64_t nrow = static_cast<uint64_t>(tok) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow);
            const uint32_t words[4] = { nv.x, nv.y, nv.z, nv.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] >> 16));
                x[2u * j + 0u] = fmaf(g0, n0f, x[2u * j + 0u]);
                x[2u * j + 1u] = fmaf(g1, n1f, x[2u * j + 1u]);
            }
        }
    }
    __syncthreads();

    if (c < t_cnt) {
        const uint64_t xoff = static_cast<uint64_t>(tok) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t tt = wave; tt < t_cnt; tt += 8u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        const unsigned d = atomicAdd(&barrier[ferrite_block_y() * 2u + 1u], 1u);
        if (d + 1u == 16u) {
            __hip_atomic_store(&barrier[ferrite_block_y() * 2u], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&barrier[ferrite_block_y() * 2u + 1u], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ===========================================================================
// Wave 63C — Probe-only baseline (`ferrite_w63c_hc_fused_pre`, verbatim pre-w63c
// `ferrite_w56_hc_read_fused`) + optimization candidates (`_c1`, `_c2`).
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w63c_hc_fused_pre(
    const uint16_t* __restrict__ norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* __restrict__ out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nsc = hn / 128u;

    if (blockIdx.x < 17u) {
        const uint32_t nt = blockIdx.x;
        const uint32_t n0 = nt * 16u;
        __shared__ float sPart[8 * 256];
        const uint64_t nrow = static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * hn;

        if (n0 < lr) {
            __shared__ float sScale[64u * 16u];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * 256u;
                const uint32_t r = i >> 6;
                const uint32_t g = i & 63u;
                sScale[g * 16u + r] =
                    ws_down[static_cast<uint64_t>(n0 + r) * nsc + g];
            }
            __syncthreads();
            const uint8_t* __restrict__ codes = w_down + static_cast<uint64_t>(n0 + c) * hn;
            const uint32_t g_lo = wave * (nsc / 8u);
            ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (uint32_t g = g_lo; g < g_lo + nsc / 8u; ++g) {
                ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
                    const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                    ferrite_w51_bf16v af;
                    af[0] = ferrite_e4m3_to_bf16(cv.x & 0xFFu);
                    af[1] = ferrite_e4m3_to_bf16((cv.x >> 8) & 0xFFu);
                    af[2] = ferrite_e4m3_to_bf16((cv.x >> 16) & 0xFFu);
                    af[3] = ferrite_e4m3_to_bf16((cv.x >> 24) & 0xFFu);
                    af[4] = ferrite_e4m3_to_bf16(cv.y & 0xFFu);
                    af[5] = ferrite_e4m3_to_bf16((cv.y >> 8) & 0xFFu);
                    af[6] = ferrite_e4m3_to_bf16((cv.y >> 16) & 0xFFu);
                    af[7] = ferrite_e4m3_to_bf16((cv.y >> 24) & 0xFFu);
                    const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                    const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                    raw = ferrite_w51_bf16_step(af, bf, raw);
                }
                const float* srow = sScale + g * 16u + h * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] = fmaf(raw[j], srow[j], acc[j]);
                }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc[j];
            }
        } else {
            if (w_inj != nullptr) {
                const uint16_t* __restrict__ wr =
                    w_inj + static_cast<uint64_t>(min(c, hc - 1u)) * hn;
                const uint32_t ks_lo = wave * (hn / 16u / 8u);
                ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 1
                for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
                    const uint32_t k0 = ks * 16u + h * 8u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
                    const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                    const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
                    const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                    raw = ferrite_w51_bf16_step(af, bf, raw);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw[j];
                }
            }
        }
        __syncthreads();

        const uint32_t row = tid & 15u;
        const uint32_t tc = tid >> 4;
        if (tc < t_cnt) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s += sPart[(w * 16u + tc) * 16u + row];
            }
            if (n0 < lr) {
                z[static_cast<uint64_t>(t0 + tc) * lr + n0 + row] =
                    ferrite_bf16_round(ferrite_silu_f32(s * inv_hc));
            } else if (row < hc && w_inj != nullptr && out_inj != nullptr) {
                out_inj[static_cast<uint64_t>(t0 + tc) * hc + row] =
                    2.0f * ferrite_sigmoid_f32(s * inv_hc);
            }
        }
        __threadfence();
        if (tid == 0u) {
            atomicAdd(&barrier[ferrite_block_y() * 2u], 1u);
        }
        return;
    }

    const uint32_t blk = blockIdx.x - 17u;
    if (tid == 0u) {
        while (atomicAdd(&barrier[ferrite_block_y() * 2u], 0u) < 17u) { }
        __threadfence();
    }
    __syncthreads();

    __shared__ __align__(16) uint16_t sZ[16 * 264];
    __shared__ float sX[16 * 128];

    for (uint32_t i = tid; i < 16u * 128u; i += 256u) {
        const uint32_t srow = i >> 7;
        const uint32_t sc = (i & 127u) * 2u;
        const uint32_t stok = min(srow, t_cnt - 1u);
        const float2 zv = *reinterpret_cast<const float2*>(z + (static_cast<uint64_t>(t0) + stok) * lr + sc);
        uint16_t* dst = sZ + srow * 264u + sc;
        dst[0] = ferrite_f32_to_bf16(zv.x);
        dst[1] = ferrite_f32_to_bf16(zv.y);
    }
    __syncthreads();

    const uint32_t ch_base = blk * 128u + wave * 16u;
    const uint32_t tok = t0 + c;
    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        const uint64_t row0 = static_cast<uint64_t>(strm) * n + ch_base + c;
        const uint8_t* __restrict__ codes = w_up + row0 * lr;
        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = *reinterpret_cast<const uint2*>(codes + k0);
                ferrite_w51_bf16v af;
                af[0] = ferrite_e4m3_to_bf16(cv.x & 0xFFu);
                af[1] = ferrite_e4m3_to_bf16((cv.x >> 8) & 0xFFu);
                af[2] = ferrite_e4m3_to_bf16((cv.x >> 16) & 0xFFu);
                af[3] = ferrite_e4m3_to_bf16((cv.x >> 24) & 0xFFu);
                af[4] = ferrite_e4m3_to_bf16(cv.y & 0xFFu);
                af[5] = ferrite_e4m3_to_bf16((cv.y >> 8) & 0xFFu);
                af[6] = ferrite_e4m3_to_bf16((cv.y >> 16) & 0xFFu);
                af[7] = ferrite_e4m3_to_bf16((cv.y >> 24) & 0xFFu);
                const uint4 nv = *reinterpret_cast<const uint4*>(sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], ss[j * 4u], acc[j]);
            }
        }
        if (c < t_cnt) {
            const uint64_t nrow = static_cast<uint64_t>(tok) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float gate = ferrite_bf16_round(ferrite_sigmoid_f32(acc[j]));
                const float nval = ferrite_bf16_to_f32(norm_bf16[nrow + j]);
                x[j] = fmaf(gate, nval, x[j]);
            }
        }
    }
    __syncthreads();

    if (c < t_cnt) {
        const uint64_t xoff = static_cast<uint64_t>(tok) * n + ch_base + h * 8u;
        float* sx = sX + (c * 128u) + wave * 16u + h * 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float xv = x[j] * inv_hc;
            const uint16_t xb = ferrite_f32_to_bf16(xv);
            out_x[xoff + j] = xb;
            sx[j] = ferrite_bf16_to_f32(xb);
        }
    }
    __syncthreads();

    if (wave == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 16u; ++tt) {
            if (tt < t_cnt) {
                float xf0 = sX[tt * 128u + lane * 4u + 0u];
                float xf1 = sX[tt * 128u + lane * 4u + 1u];
                float xf2 = sX[tt * 128u + lane * 4u + 2u];
                float xf3 = sX[tt * 128u + lane * 4u + 3u];
                if (do_fwht != 0) {
                    ferrite_fwht128_wave32(xf0, xf1, xf2, xf3);
                }
                const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                           fmaxf(fabsf(xf2), fabsf(xf3))));
                const float amax_safe = fmaxf(amax, 1e-12f);
                const float scale = amax_safe / 127.0f;
                const float inv_s = 127.0f / amax_safe;
                const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
                out_i8[ioff + 0u] = static_cast<int8_t>(__float2int_rn(xf0 * inv_s));
                out_i8[ioff + 1u] = static_cast<int8_t>(__float2int_rn(xf1 * inv_s));
                out_i8[ioff + 2u] = static_cast<int8_t>(__float2int_rn(xf2 * inv_s));
                out_i8[ioff + 3u] = static_cast<int8_t>(__float2int_rn(xf3 * inv_s));
                if (lane == 0u) {
                    out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
                }
            }
        }
    }

    __threadfence();
    if (tid == 0u) {
        const unsigned d = atomicAdd(&barrier[ferrite_block_y() * 2u + 1u], 1u);
        if (d + 1u == 16u) {
            __hip_atomic_store(&barrier[ferrite_block_y() * 2u], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&barrier[ferrite_block_y() * 2u + 1u], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ===========================================================================
// Wave 71A / 74A — 3-Phase Fused HC Write + Grouped RMSNorm + HC Read
// (down_inj + up_mix_quant_i8) in ONE launch (eliminates 79 AQL barriers/step).
//
// Execution across grid (gx >= 32, ceil(T/16), 1), block 256:
//   Phase 0 (all gx blocks, tasks 0 .. t_cnt*4-1):
//     Write residual (BF16 y or F32 moe_slots+y_b) + grouped RMSNorm ->
//     writes res_bf16 in-place and norm_bf16. Active blocks (bx < min(gx, n_tasks))
//     arrive on bar[0] (0..p0_arrivers); bx >= 32 return immediately.
//   Phase A (bx = 0..31, 32-block x 8-wave K-split down_inj_fp8_wmma):
//     Waits for bar[0] >= p0_arrivers + __threadfence(), computes 4 scale groups
//     per wave across 32 blocks (sp=0: bx=0..15 writes s0 to out_x[0..],
//     sp=1: bx=16..31 writes s1 to out_x[t_cnt*lr..]) and arrives on bar[0].
//     sp=0 blocks bx=0..3 also run w_inj (1 row each) in parallel after
//     arrival and return.
//   Phase B (bx = 16..31):
//     Waits for bar[0] >= p0_arrivers + 32 + __threadfence(), fuses s0+s1 -> z
//     and sZ, runs up_mix_quant_i8_wmma (g unroll 2) -> out_x, out_i8,
//     out_scales. Last arriver on bar[1] (16 blocks) resets bar[0] = bar[1] = 0
//     for hipGraph replay safety.
// ===========================================================================
__device__ __forceinline__ __amdgpu_buffer_rsrc_t ferrite_hc_make_wave_rsrc(
    const void* base, uint32_t size_bytes
) {
    const uint64_t addr_raw = reinterpret_cast<uint64_t>(base);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr_raw)));
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr_raw >> 32)));
    const uint32_t sz = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(size_bytes));
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>((hi << 32) | lo), 0, sz, 0x31004000u);
}

__device__ __forceinline__ uint2 ferrite_hc_load_rt_nt_u2(
    __amdgpu_buffer_rsrc_t rsrc, uint32_t voff
) {
    // RDNA4 (gfx1201) TH_LOAD_RT_NT (aux = 5): temporal in L0/L1/L2 (100% cache-line
    // reuse across ks = 0..7), non-temporal in the 64 MiB MALL so 336 MiB/step of HC
    // FP8 weights never evict hot QSA KV pages, GDN states, or DFlash2 weights.
    const auto v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, 0, 5);
    return make_uint2(static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]));
}

union FerriteW71HcLds {
    struct {
        float sPart[8 * 256];             // 8192 B
        float sScale[64u * 16u];          // 4096 B -> 12288 B
    } a;
    __align__(16) uint16_t sZ[16 * 264];  // 8448 B
    __align__(16) uint16_t sX[16 * 128];  // 4096 B
    struct {
        __align__(16) uint16_t s_u[2048]; // 4096 B
        float s_part[8];                  // 32 B -> 4128 B
    } p0;
};

__device__ __forceinline__ float ferrite_w71_dpp_reduce_sum(float v) {
    v += ferrite_w63c_shfl_xor16(v);
    v += ferrite_w63c_shfl_xor8(v);
    v += ferrite_w63c_shfl_xor4(v);
    v += ferrite_w63c_shfl_xor2(v);
    v += ferrite_w63c_shfl_xor1(v);
    return v;
}

__device__ __forceinline__ void ferrite_w71_p0_write_norm_epilogue(
    FerriteW71HcLds& lds,
    uint16_t* __restrict__ res_bf16,
    uint64_t row,
    uint4 rv,
    uint4 gv,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float gb,
    uint32_t i0,
    uint16_t* norm_bf16,
    uint64_t orow,
    uint32_t b,
    uint32_t n,
    float eps,
    float wadd,
    uint32_t tid,
    uint32_t warp,
    uint32_t lane
) {
    const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)) + gb * y0);
    const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16)) + gb * y1);
    const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)) + gb * y2);
    const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16)) + gb * y3);
    const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)) + gb * y4);
    const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z >> 16)) + gb * y5);
    const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)) + gb * y6);
    const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w >> 16)) + gb * y7);

    const uint4 ow = {
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
        static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
        static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
        static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
    };
    *reinterpret_cast<uint4*>(res_bf16 + row + i0) = ow;
    *reinterpret_cast<uint4*>(lds.p0.s_u + i0) = ow;
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = ferrite_bf16_to_f32(lds.p0.s_u[tid + 256u * k]);
        acc = fmaf(v, v, acc);
    }
    acc = ferrite_w71_dpp_reduce_sum(acc);
    if (lane == 0u) lds.p0.s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += lds.p0.s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w >> 16)) + wadd;

    const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u0) * sc * g0);
    const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u1) * sc * g1);
    const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u2) * sc * g2);
    const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u3) * sc * g3);
    const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u4) * sc * g4);
    const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u5) * sc * g5);
    const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u6) * sc * g6);
    const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u7) * sc * g7);

    *reinterpret_cast<uint4*>(norm_bf16 + orow + b * n + i0) = uint4{
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
    };
    __syncthreads();
}

template <bool PREFETCH = false>
__device__ __forceinline__ void ferrite_w71_hc_read_body(
    FerriteW71HcLds& lds,
    const uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ bar,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t0,
    uint32_t t_cnt,
    uint32_t bx,
    uint32_t p0_arrivers,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    const void* pf0_ptr = nullptr,
    uint32_t pf0_bytes = 0u,
    const void* pf1_ptr = nullptr,
    uint32_t pf1_bytes = 0u
) {
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nsc = hn / 128u;

    if (tid == 0u) {
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers) {
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence();
    }
    __syncthreads();

    const uint32_t nt = bx & 15u;
    const uint32_t sp = bx >> 4;
    const uint32_t n0 = nt * 16u;
    const uint64_t nrow = static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * hn;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 256u;
        const uint32_t r = i >> 6;
        const uint32_t g = i & 63u;
        lds.a.sScale[g * 16u + r] =
            ws_down[static_cast<uint64_t>(n0 + r) * nsc + g];
    }
    __syncthreads();

    const __amdgpu_buffer_rsrc_t wd_rsrc = ferrite_hc_make_wave_rsrc(
        w_down + static_cast<uint64_t>(n0) * hn, 16u * hn);
    const uint32_t wd_row_off = c * hn;
    const uint32_t g_lo = (sp * 8u + wave) * 4u;
    ferrite_w51_f32v acc_a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (uint32_t g = g_lo; g < g_lo + 4u; ++g) {
        ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 8
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
            const uint2 cv = ferrite_hc_load_rt_nt_u2(wd_rsrc, wd_row_off + k0);
            const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
            const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
            raw = ferrite_w51_bf16_step(af, bf, raw);
        }
        const float* srow = lds.a.sScale + g * 16u + h * 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_a[j] = fmaf(raw[j], srow[j], acc_a[j]);
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc_a[j];
    }
    __syncthreads();

    const uint32_t row = tid & 15u;
    const uint32_t tc = tid >> 4;
    float* tmp_sp0 = reinterpret_cast<float*>(out_x + static_cast<uint64_t>(t0) * n);
    float* tmp_sp1 = tmp_sp0 + static_cast<uint64_t>(t_cnt) * lr;
    if (tc < t_cnt) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s += lds.a.sPart[(w * 16u + tc) * 16u + row];
        }
        if (sp == 0u) {
            tmp_sp0[static_cast<uint64_t>(tc) * lr + n0 + row] = s;
        } else {
            tmp_sp1[static_cast<uint64_t>(tc) * lr + n0 + row] = s;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    if (sp == 0u) {
        if (bx < 4u && w_inj != nullptr) {
            const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(bx) * hn;
            const uint32_t ks_lo = wave * (hn / 16u / 8u);
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
                const uint32_t k0 = ks * 16u + h * 8u;
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
                const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow + k0);
                const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw[j];
            }
            __syncthreads();
            if (tc < t_cnt && row == bx && out_inj != nullptr) {
                float si = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    si += lds.a.sPart[(w * 16u + tc) * 16u + bx];
                }
                out_inj[static_cast<uint64_t>(t0 + tc) * hc + bx] =
                    2.0f * ferrite_sigmoid_f32(si * inv_hc);
            }
        }
        if constexpr (PREFETCH) {
            ferrite_s_prefetch_stripe(pf0_ptr, pf0_bytes, bx, 16u, wave);
        }
        return;
    }

    const uint32_t blk = bx - 16u;
    if (tid == 0u) {
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers + 32u) {
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence();
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 256u;
        const uint32_t srow = i >> 6;
        const uint32_t sc = (i & 63u) * 4u;
        const uint32_t stok = min(srow, t_cnt - 1u);
        const float4 s0v = *reinterpret_cast<const float4*>(tmp_sp0 + static_cast<uint64_t>(stok) * lr + sc);
        const float4 s1v = *reinterpret_cast<const float4*>(tmp_sp1 + static_cast<uint64_t>(stok) * lr + sc);
        const float4 zv = {
            ferrite_bf16_round(ferrite_silu_f32((s0v.x + s1v.x) * inv_hc)),
            ferrite_bf16_round(ferrite_silu_f32((s0v.y + s1v.y) * inv_hc)),
            ferrite_bf16_round(ferrite_silu_f32((s0v.z + s1v.z) * inv_hc)),
            ferrite_bf16_round(ferrite_silu_f32((s0v.w + s1v.w) * inv_hc))
        };
        if (srow < t_cnt && (sc >> 4) == blk) {
            *reinterpret_cast<float4*>(z + (static_cast<uint64_t>(t0) + srow) * lr + sc) = zv;
        }
        uint2 pk;
        pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(lds.sZ + srow * 264u + sc) = pk;
    }
    __syncthreads();

    const uint32_t ch_base = blk * 128u + wave * 16u;
    const uint32_t tok = t0 + c;
    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t strm = 0u; strm < 4u; ++strm) {
        const uint64_t base_row = static_cast<uint64_t>(strm) * n + ch_base;
        const __amdgpu_buffer_rsrc_t wu_rsrc = ferrite_hc_make_wave_rsrc(
            w_up + base_row * lr, 16u * lr);
        const uint32_t wu_row_off = c * lr;
        ferrite_w51_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = ferrite_hc_load_rt_nt_u2(wu_rsrc, wu_row_off + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv = *reinterpret_cast<const uint4*>(lds.sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv);
                raw = ferrite_w51_bf16_step(af, bf, raw);
            }
            const float* ss = ws_up
                + (static_cast<uint64_t>(strm) * n + ch_base + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(raw[j], ss[j * 4u], acc[j]);
            }
        }
        if (c < t_cnt) {
            const uint64_t nrow_b = static_cast<uint64_t>(tok) * hn
                + static_cast<uint64_t>(strm) * n + ch_base + h * 8u;
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow_b);
            const uint32_t words[4] = { nv.x, nv.y, nv.z, nv.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] >> 16));
                x[2u * j + 0u] = fmaf(g0, n0f, x[2u * j + 0u]);
                x[2u * j + 1u] = fmaf(g1, n1f, x[2u * j + 1u]);
            }
        }
    }
    __syncthreads();

    if (c < t_cnt) {
        const uint64_t xoff = static_cast<uint64_t>(tok) * n + ch_base + h * 8u;
        uint4 xb_vec;
        xb_vec.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x[0] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[1] * inv_hc)) << 16);
        xb_vec.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x[2] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[3] * inv_hc)) << 16);
        xb_vec.z = static_cast<uint32_t>(ferrite_f32_to_bf16(x[4] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[5] * inv_hc)) << 16);
        xb_vec.w = static_cast<uint32_t>(ferrite_f32_to_bf16(x[6] * inv_hc))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(x[7] * inv_hc)) << 16);
        *reinterpret_cast<uint4*>(out_x + xoff) = xb_vec;
        *reinterpret_cast<uint4*>(lds.sX + (c * 128u) + wave * 16u + h * 8u) = xb_vec;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t tt = wave; tt < t_cnt; tt += 8u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(lds.sX + tt * 128u + lane * 4u);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t ioff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + ioff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * 16u + blk] = scale;
        }
    }

    if constexpr (PREFETCH) {
        ferrite_s_prefetch_stripe(pf1_ptr, pf1_bytes, blk, 16u, wave);
    }

    __syncthreads();
    if (tid == 0u) {
        const unsigned d = __hip_atomic_fetch_add(&bar[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (d + 1u == 16u) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&bar[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <bool PREFETCH>
__device__ __forceinline__ void ferrite_w75_hc_write_bf16_norm_read_body(
    uint16_t* __restrict__ res_bf16,
    const uint16_t* y_bf16,
    const float* inj_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    const void* pf0_ptr,
    uint32_t pf0_bytes,
    const void* pf1_ptr,
    uint32_t pf1_bytes,
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    unsigned int* const bar = barrier + ferrite_block_y() * 2u;

    __shared__ __align__(16) FerriteW71HcLds lds;

    const uint32_t n_tasks = t_cnt * 4u;
    const uint32_t i0 = tid * 8u;
    #pragma unroll 1
    for (uint32_t task = bx; task < n_tasks; task += gx) {
        const uint32_t tok = t0 + (task >> 2);
        const uint32_t b = task & 3u;
        const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);
        const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

        const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
        const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
        const uint4 yv = *reinterpret_cast<const uint4*>(y_bf16 + y_off);

        const float y0 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x & 0xFFFFu));
        const float y1 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x >> 16));
        const float y2 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y & 0xFFFFu));
        const float y3 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y >> 16));
        const float y4 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z & 0xFFFFu));
        const float y5 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z >> 16));
        const float y6 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w & 0xFFFFu));
        const float y7 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w >> 16));

        ferrite_w71_p0_write_norm_epilogue(
            lds, res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
            norm_bf16, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, wave, lane);
    }
    const uint32_t p0_arrivers = min(gx, n_tasks);
    if (bx < p0_arrivers && tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (bx >= 32u) return;

    ferrite_w71_hc_read_body<PREFETCH>(
        lds, norm_bf16, w_down, ws_down, w_inj, z, out_inj,
        w_up, ws_up, out_x, out_i8, out_scales, bar,
        do_fwht, inv_hc, n, hn, lr, hc, t0, t_cnt, bx, p0_arrivers, tid, wave, lane,
        pf0_ptr, pf0_bytes, pf1_ptr, pf1_bytes);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w71_hc_write_bf16_norm_read_fused(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place
    const uint16_t* y_bf16,               // [T, 2048] block output (may alias out_x)
    const float* inj_f32,                 // [T, 4] write gains (may alias out_inj)
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 grouped norm gain
    uint16_t* norm_bf16,                  // [T, 8192] norm output -> HC read input
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,                       // may alias inj_f32
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,                      // may alias y_bf16
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t_total
) {
    ferrite_w75_hc_write_bf16_norm_read_body<false>(
        res_bf16, y_bf16, inj_f32, norm_w, norm_bf16, w_down, ws_down, w_inj,
        z, out_inj, w_up, ws_up, out_x, out_i8, out_scales, barrier,
        eps, wadd, do_fwht, inv_hc, n, hn, lr, hc, nullptr, 0u, nullptr, 0u, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w75_hc_write_bf16_norm_read_fused_pf(
    uint16_t* __restrict__ res_bf16,
    const uint16_t* y_bf16,
    const float* inj_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    const void* pf0_ptr,
    uint32_t pf0_bytes,
    const void* pf1_ptr,
    uint32_t pf1_bytes,
    uint32_t t_total
) {
    ferrite_w75_hc_write_bf16_norm_read_body<true>(
        res_bf16, y_bf16, inj_f32, norm_w, norm_bf16, w_down, ws_down, w_inj,
        z, out_inj, w_up, ws_up, out_x, out_i8, out_scales, barrier,
        eps, wadd, do_fwht, inv_hc, n, hn, lr, hc, pf0_ptr, pf0_bytes, pf1_ptr, pf1_bytes, t_total);
}

template <bool PREFETCH>
__device__ __forceinline__ void ferrite_w75_hc_write_f32_norm_read_body(
    uint16_t* __restrict__ res_bf16,
    const float* __restrict__ moe_slot_f32,
    const float* __restrict__ y_b_f32,
    const float* inj_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t top_k,
    const void* pf0_ptr,
    uint32_t pf0_bytes,
    const void* pf1_ptr,
    uint32_t pf1_bytes,
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    unsigned int* const bar = barrier + ferrite_block_y() * 2u;

    __shared__ __align__(16) FerriteW71HcLds lds;

    const uint32_t n_tasks = t_cnt * 4u;
    const uint32_t i0 = tid * 8u;
    #pragma unroll 1
    for (uint32_t task = bx; task < n_tasks; task += gx) {
        const uint32_t tok = t0 + (task >> 2);
        const uint32_t b = task & 3u;
        const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);
        const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

        const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
        const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
        if (top_k == 8u) {
            const uint64_t base_off = static_cast<uint64_t>(tok) * 8u * n + i0;
            #pragma unroll 8
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint64_t off = base_off + static_cast<uint64_t>(k) * n;
                const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
                const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
                y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
                y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
            }
        } else {
            #pragma unroll 1
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint64_t off = (static_cast<uint64_t>(tok) * top_k + k) * n + i0;
                const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
                const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
                y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
                y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
            }
        }
        if (y_b_f32 != nullptr) {
            const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
            const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
            y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
            y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
        }

        ferrite_w71_p0_write_norm_epilogue(
            lds, res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
            norm_bf16, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, wave, lane);
    }
    const uint32_t p0_arrivers = min(gx, n_tasks);
    if (bx < p0_arrivers && tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (bx >= 32u) return;

    ferrite_w71_hc_read_body<PREFETCH>(
        lds, norm_bf16, w_down, ws_down, w_inj, z, out_inj,
        w_up, ws_up, out_x, out_i8, out_scales, bar,
        do_fwht, inv_hc, n, hn, lr, hc, t0, t_cnt, bx, p0_arrivers, tid, wave, lane,
        pf0_ptr, pf0_bytes, pf1_ptr, pf1_bytes);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w71_hc_write_f32_norm_read_fused(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place
    const float* __restrict__ moe_slot_f32, // [T * top_k, 2048] per-slot MoE down
    const float* __restrict__ y_b_f32,    // [T, 2048] shexp_down (nullable)
    const float* inj_f32,                 // [T, 4] write gains (may alias out_inj)
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 grouped norm gain
    uint16_t* norm_bf16,                  // [T, 8192] norm output -> HC read input
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,   // nullable (FinalNorm)
    float* __restrict__ z,
    float* out_inj,                       // nullable (FinalNorm), may alias inj_f32
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t top_k,
    uint32_t t_total
) {
    ferrite_w75_hc_write_f32_norm_read_body<false>(
        res_bf16, moe_slot_f32, y_b_f32, inj_f32, norm_w, norm_bf16,
        w_down, ws_down, w_inj, z, out_inj, w_up, ws_up, out_x, out_i8, out_scales,
        barrier, eps, wadd, do_fwht, inv_hc, n, hn, lr, hc, top_k,
        nullptr, 0u, nullptr, 0u, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w75_hc_write_f32_norm_read_fused_pf(
    uint16_t* __restrict__ res_bf16,
    const float* __restrict__ moe_slot_f32,
    const float* __restrict__ y_b_f32,
    const float* inj_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t top_k,
    const void* pf0_ptr,
    uint32_t pf0_bytes,
    const void* pf1_ptr,
    uint32_t pf1_bytes,
    uint32_t t_total
) {
    ferrite_w75_hc_write_f32_norm_read_body<true>(
        res_bf16, moe_slot_f32, y_b_f32, inj_f32, norm_w, norm_bf16,
        w_down, ws_down, w_inj, z, out_inj, w_up, ws_up, out_x, out_i8, out_scales,
        barrier, eps, wadd, do_fwht, inv_hc, n, hn, lr, hc, top_k,
        pf0_ptr, pf0_bytes, pf1_ptr, pf1_bytes, t_total);
}

// ===========================================================================
// Wave 84 — Two-stage PF2/PF3 HC prefill pipeline:
//   1. `ferrite_w84_hc_pf2_prep_fp8`     — pre-decodes w_down (into WMMA fragment
//                                      order) and w_up (row-major bf16) ONCE
//   2. `ferrite_w84_hc_down_inj_pf2`     — balanced 64-CU (grid.x = lr/64 = 4)
//                                      double-buffered down + in-CTA w_inj
//   3. `ferrite_w84_hc_up_mix_pf3`       — coalesced `global_load_tr_b128` of
//                                      norm_bf16 + fast rcpf sigmoid + out_x
//   4. `ferrite_w84_hc_quant_rows_i8`    — streaming FWHT-128 + symmetric i8 quant
// ===========================================================================

typedef short ferrite_w84_v8s __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 ferrite_w84_load_tr_b128(const uint16_t* p) {
    ferrite_w84_v8s v = __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) ferrite_w84_v8s*)const_cast<void*>(
            static_cast<const void*>(p)));
    return *reinterpret_cast<const uint4*>(&v);
}

__device__ __forceinline__ uint4 ferrite_w84_e4m3x8_scaled_to_bf16(uint2 cv, float sc) {
    const float f0 = __builtin_amdgcn_cvt_f32_fp8(cv.x, 0) * sc;
    const float f1 = __builtin_amdgcn_cvt_f32_fp8(cv.x, 1) * sc;
    const float f2 = __builtin_amdgcn_cvt_f32_fp8(cv.x, 2) * sc;
    const float f3 = __builtin_amdgcn_cvt_f32_fp8(cv.x, 3) * sc;
    const float f4 = __builtin_amdgcn_cvt_f32_fp8(cv.y, 0) * sc;
    const float f5 = __builtin_amdgcn_cvt_f32_fp8(cv.y, 1) * sc;
    const float f6 = __builtin_amdgcn_cvt_f32_fp8(cv.y, 2) * sc;
    const float f7 = __builtin_amdgcn_cvt_f32_fp8(cv.y, 3) * sc;
    uint4 pk;
    pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(f0))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f1)) << 16);
    pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(f2))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f3)) << 16);
    pk.z = static_cast<uint32_t>(ferrite_f32_to_bf16(f4))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f5)) << 16);
    pk.w = static_cast<uint32_t>(ferrite_f32_to_bf16(f6))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f7)) << 16);
    return pk;
}

// 1. Pre-decode w_down [lr, hn] FP8 + ws_down [lr, hn/128] -> w_down_plane_bf16
//    ([lr/16, hn/16, 32] uint4 in WMMA fragment order, lr * hn * 2 bytes) AND
//    w_up [hn, lr] FP8 + ws_up [hn, 4] -> w_up_bf16 ([hn, lr] uint16_t, hn * lr * 2 bytes).
//    Grid: (256, 1, 1), block: 256. 100% coalesced global reads and writes.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w84_hc_pf2_prep_fp8(
    const uint8_t* __restrict__ w_down,     // [lr, hn] E4M3 codes
    const float* __restrict__ ws_down,      // [lr, hn / 128] f32 per-128-K scales
    const uint8_t* __restrict__ w_up,       // [hn, lr] E4M3 codes
    const float* __restrict__ ws_up,        // [hn, 4] f32 per-(lr/4)-K scales
    uint4* __restrict__ w_down_plane_bf16,  // [lr / 16, hn / 16, 32] fragment-order bf16
    uint16_t* __restrict__ w_up_bf16,       // [hn, lr] row-major bf16
    uint32_t hn,                            // 8192
    uint32_t lr                             // 256
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Part A: w_down -> w_down_plane_bf16 via 16x128 tiles in LDS (4,224 B).
    const uint32_t n_nt = lr >> 4;
    const uint32_t n_g128 = hn >> 7;
    const uint32_t n_down_tiles = n_nt * n_g128;
    const uint32_t k_steps = hn >> 4;

    __shared__ __align__(16) uint4 sP[8u * 33u]; // 4,224 B

    #pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < n_down_tiles; tile += gridDim.x) {
        const uint32_t nt = tile / n_g128;
        const uint32_t g128 = tile - nt * n_g128;
        const uint32_t r = tid >> 4;             // 0..15
        const uint32_t c8 = (tid & 15u) * 8u;    // 0, 8, ..., 120
        const uint32_t row = nt * 16u + r;
        const uint32_t k = g128 * 128u + c8;

        const uint2 cv = *reinterpret_cast<const uint2*>(
            w_down + static_cast<uint64_t>(row) * hn + k);
        const float sc = ws_down[static_cast<uint64_t>(row) * n_g128 + g128];
        const uint4 pk = ferrite_w84_e4m3x8_scaled_to_bf16(cv, sc);

        const uint32_t gs = c8 >> 4;             // 0..7 K-step within 128-K group
        const uint32_t h = (c8 >> 3) & 1u;       // 0..1 K-half within 16-K step
        const uint32_t l = (h << 4) | r;         // 0..31 WMMA lane
        sP[gs * 33u + l] = pk;
        ferrite_w81_lds_barrier();

        const uint32_t gs_out = tid >> 5;        // 0..7
        const uint32_t l_out = tid & 31u;        // 0..31
        const uint64_t dst_idx =
            (static_cast<uint64_t>(nt) * k_steps + static_cast<uint64_t>(g128) * 8u + gs_out) * 32u
            + l_out;
        w_down_plane_bf16[dst_idx] = sP[gs_out * 33u + l_out];
        ferrite_w81_lds_barrier();
    }

    // Part B: w_up -> w_up_bf16 (1 wave per row, coalesced 256-B reads / 512-B writes).
    const uint32_t up_grp = lr >> 2;
    const uint32_t n_c8 = lr >> 3;
    #pragma unroll 1
    for (uint32_t row = blockIdx.x * 8u + wave; row < hn; row += gridDim.x * 8u) {
        const uint8_t* __restrict__ w_ptr = w_up + static_cast<uint64_t>(row) * lr;
        const float* __restrict__ s_ptr = ws_up + static_cast<uint64_t>(row) * 4u;
        uint16_t* __restrict__ dst_ptr = w_up_bf16 + static_cast<uint64_t>(row) * lr;
        #pragma unroll 1
        for (uint32_t c8_idx = lane; c8_idx < n_c8; c8_idx += 32u) {
            const uint32_t k = c8_idx * 8u;
            const uint2 cv = *reinterpret_cast<const uint2*>(w_ptr + k);
            const float sc = s_ptr[k / up_grp];
            *reinterpret_cast<uint4*>(dst_ptr + k) = ferrite_w84_e4m3x8_scaled_to_bf16(cv, sc);
        }
    }
}

// 2. Balanced 64-CU PF2 down + inject:
//    Grid: (lr / 64, ceil(t_total / 64), 1) = (4, ceil(t_total / 64), 1), block: 256.
//    Each CTA owns 64 tokens x 64 lr-cols (4 waves x 2 m-tiles, 1 n-tile/wave).
//    Double-buffered sN[2][64 * 72] (18,432 B) + sInjW[2][4 * 72] (1,152 B) = 19,584 B LDS.
//    blockIdx.x == 0 computes out_inj[t, 0..hc-1] in waves 0..3 using sN already in LDS
//    (zero 5th CTA imbalance, zero extra norm_bf16 DRAM read).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w84_hc_down_inj_pf2(
    const uint16_t* __restrict__ norm_bf16,      // [T, 8192]
    const uint4* __restrict__ w_down_plane_bf16, // [lr/16, hn/16, 32] pre-decoded bf16
    const uint16_t* __restrict__ w_inj,          // [4, 8192] bf16, nullable
    float* __restrict__ out_z,                   // [T, lr] bf16-rounded silu, as f32
    float* __restrict__ out_inj,                 // [T, hc] nullable
    float inv_hc,
    uint32_t hn,                                 // 8192
    uint32_t lr,                                 // 256
    uint32_t hc,                                 // 4
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 64u;
    if (t0 >= t_total) return;

    const uint32_t bx = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t n0 = bx * 64u;
    if (n0 >= lr) return;

    const uint32_t t_cnt = min(64u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t k_steps = hn >> 4;
    const uint32_t n_slices = hn >> 6; // kTKT = 64

    const bool do_inj = (bx == 0u) && (w_inj != nullptr) && (out_inj != nullptr) && (hc > 0u);

    __shared__ __align__(16) uint16_t sN[2u * 64u * 72u];    // 18,432 B
    __shared__ __align__(16) uint16_t sInjW[2u * 4u * 72u];  //  1,152 B

    // Coalesced norm_bf16 staging pointers (2 uint4 loads/thread = 8 KiB per 64-K slice).
    const uint32_t nr = tid >> 3;                  // 0..31
    const uint32_t ncol8 = (tid & 7u) * 8u;        // 0, 8, ..., 56
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 32u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        norm_bf16 + static_cast<uint64_t>(tok_lo) * hn + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        norm_bf16 + static_cast<uint64_t>(tok_hi) * hn + ncol8;
    const uint32_t dst_n_off_lo = nr * 72u + ncol8;
    const uint32_t dst_n_off_hi = (nr + 32u) * 72u + ncol8;

    // w_inj staging pointers for tid < 32 (4 rows x 64 bf16 = 512 B per slice).
    const uint32_t hc_clamped = min(hc, 4u);
    const uint32_t ir = tid >> 3;                  // 0..3 for tid < 32
    const uint32_t icol8 = (tid & 7u) * 8u;        // 0..56
    const uint16_t* __restrict__ inj_ptr =
        (do_inj && tid < 32u) ? (w_inj + static_cast<uint64_t>(min(ir, hc_clamped - 1u)) * hn + icol8)
                              : nullptr;
    const uint32_t dst_inj_off = ir * 72u + icol8;

    // Wave ownership: wt in 0..1 (32 tokens = 2 m-tiles), wn in 0..3 (16 lr-cols = 1 n-tile).
    const uint32_t wt = wave >> 2;
    const uint32_t wn = wave & 3u;
    const uint32_t nt = bx * 4u + wn;
    const bool live_nt = (nt < (lr >> 4));
    const uint4* __restrict__ bp = live_nt
        ? (w_down_plane_bf16 + static_cast<uint64_t>(nt) * k_steps * 32u + lane)
        : nullptr;

    // Preload slice 0 into LDS[0] + w_down fragments rb[0..3].
    uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
    uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
    uint4 inj_wv = (do_inj && tid < 32u)
        ? *reinterpret_cast<const uint4*>(inj_ptr)
        : make_uint4(0u, 0u, 0u, 0u);

    uint4 rb[4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        rb[ks] = live_nt ? bp[ks * 32u] : make_uint4(0u, 0u, 0u, 0u);
    }

    *reinterpret_cast<uint4*>(sN + dst_n_off_lo) = nv0;
    *reinterpret_cast<uint4*>(sN + dst_n_off_hi) = nv1;
    if (do_inj && tid < 32u) {
        *reinterpret_cast<uint4*>(sInjW + dst_inj_off) = inj_wv;
    }
    ferrite_w81_lds_barrier();

    ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w51_f32v acc_inj = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t inj_c = min(c, hc_clamped - 1u);

    #pragma unroll 1
    for (uint32_t s = 0u; s < n_slices; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t sn = (s + 1u < n_slices) ? (s + 1u) : s;
        const uint32_t sn_off = sn * 64u;

        nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + sn_off);
        nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + sn_off);
        if (do_inj && tid < 32u) {
            inj_wv = *reinterpret_cast<const uint4*>(inj_ptr + sn_off);
        }

        const uint16_t* const sN_base0 = sN + cur * (64u * 72u) + (wt * 32u + c) * 72u + h * 8u;
        const uint16_t* const sN_base1 = sN + cur * (64u * 72u) + (wt * 32u + 16u + c) * 72u + h * 8u;
        const uint16_t* const sInj_base = sInjW + cur * (4u * 72u) + inj_c * 72u + h * 8u;
        const uint16_t* const sN_inj_base = sN + cur * (64u * 72u) + (wave * 16u + c) * 72u + h * 8u;

        #pragma unroll 4
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            if (live_nt) {
                const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[ks]);
                const uint4 nv_a = *reinterpret_cast<const uint4*>(sN_base0 + ks * 16u);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_a);
                acc0 = ferrite_w51_bf16_step(af, bf0, acc0);

                const uint4 nv_b = *reinterpret_cast<const uint4*>(sN_base1 + ks * 16u);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_b);
                acc1 = ferrite_w51_bf16_step(af, bf1, acc1);

                rb[ks] = bp[(sn * 4u + ks) * 32u];
            }
            if (do_inj && wave < 4u) {
                const uint4 wv_k = *reinterpret_cast<const uint4*>(sInj_base + ks * 16u);
                const uint4 nv_k = *reinterpret_cast<const uint4*>(sN_inj_base + ks * 16u);
                const ferrite_w51_bf16v af_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                const ferrite_w51_bf16v bf_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_k);
                acc_inj = ferrite_w51_bf16_step(af_inj, bf_inj, acc_inj);
            }
        }

        if (s + 1u < n_slices) {
            *reinterpret_cast<uint4*>(sN + nxt * (64u * 72u) + dst_n_off_lo) = nv0;
            *reinterpret_cast<uint4*>(sN + nxt * (64u * 72u) + dst_n_off_hi) = nv1;
            if (do_inj && tid < 32u) {
                *reinterpret_cast<uint4*>(sInjW + nxt * (4u * 72u) + dst_inj_off) = inj_wv;
            }
            ferrite_w81_lds_barrier();
        }
    }

    const uint32_t out_row = nt * 16u + h * 8u;
    if (live_nt && out_row < lr) {
        const uint32_t tc0 = wt * 32u + c;
        if (tc0 < t_cnt) {
            const uint64_t z_off0 = static_cast<uint64_t>(t0 + tc0) * lr + out_row;
            *reinterpret_cast<float4*>(out_z + z_off0) = float4{
                ferrite_bf16_round(ferrite_silu_f32(acc0[0] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[1] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[2] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[3] * inv_hc))
            };
            *reinterpret_cast<float4*>(out_z + z_off0 + 4u) = float4{
                ferrite_bf16_round(ferrite_silu_f32(acc0[4] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[5] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[6] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc0[7] * inv_hc))
            };
        }
        const uint32_t tc1 = wt * 32u + 16u + c;
        if (tc1 < t_cnt) {
            const uint64_t z_off1 = static_cast<uint64_t>(t0 + tc1) * lr + out_row;
            *reinterpret_cast<float4*>(out_z + z_off1) = float4{
                ferrite_bf16_round(ferrite_silu_f32(acc1[0] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[1] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[2] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[3] * inv_hc))
            };
            *reinterpret_cast<float4*>(out_z + z_off1 + 4u) = float4{
                ferrite_bf16_round(ferrite_silu_f32(acc1[4] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[5] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[6] * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(acc1[7] * inv_hc))
            };
        }
    }

    if (do_inj && wave < 4u && h == 0u) {
        const uint32_t tc_inj = wave * 16u + c;
        if (tc_inj < t_cnt) {
            const uint64_t inj_off = static_cast<uint64_t>(t0 + tc_inj) * hc;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < hc) {
                    out_inj[inj_off + r] = 2.0f * ferrite_sigmoid_f32(acc_inj[r] * inv_hc);
                }
            }
        }
    }
}

// 3. PF3 up-mix with coalesced `global_load_tr_b128` of norm_bf16
//    and fast `v_rcp_f32` sigmoid with exact tie-distance ballot fallback.
//    Grid: (n / 16, ceil(t_total / 128), 1), block: 256.
//    LDS: sA[128 * 40] (10,240 B) + sB[64 * 40] (5,120 B) = 15,360 B (4 CTAs/CU).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w84_hc_up_mix_pf3(
    const uint16_t* __restrict__ norm_bf16, // [T, 8192] N
    const float* __restrict__ z,            // [T, 256] bf16-rounded d, as f32
    const uint16_t* __restrict__ w_up_bf16, // [8192, 256] pre-decoded bf16
    uint16_t* __restrict__ out_x,           // [T, 2048] mixed x, bf16
    float inv_hc,
    uint32_t n,                             // 2048
    uint32_t hn,                            // 8192
    uint32_t lr,                            // 256
    uint32_t t_total
) {
    constexpr uint32_t kRT = 128u;
    constexpr uint32_t kMW = 1u;
    constexpr uint32_t kCH = 16u;
    constexpr uint32_t kHC = 4u;
    constexpr uint32_t kNT = kHC * kCH; // 64
    constexpr uint32_t kKT = 32u;
    constexpr uint32_t kAP = 40u;       // 80 B/row = 16-B aligned

    const uint32_t t0 = ferrite_block_y() * kRT;
    const uint32_t i0 = blockIdx.x * kCH;
    if (t0 >= t_total || i0 >= n) return;
    const uint32_t t_cnt = min(kRT, t_total - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4;
    const uint32_t cg = (lane >> 3) & 1u;
    const uint32_t vj = lane & 7u;
    const uint32_t nn = lane & 15u;
    const uint32_t c = nn;
    const uint32_t h = half;

    __shared__ __align__(16) uint16_t sA[kRT * kAP]; // 10,240 B
    __shared__ __align__(16) uint16_t sB[kNT * kAP]; //  5,120 B

    // Issue transposed global loads of norm_bf16 before the K-loop (zero 8x overfetch).
    uint4 pn[kHC];
    {
        uint32_t r = t0 + wave * 16u + 8u * half + vj;
        if (r >= t_total) r = t_total - 1u;
        const uint64_t r_base = static_cast<uint64_t>(r) * hn + i0 + 8u * cg;
        #pragma unroll
        for (uint32_t strm = 0u; strm < kHC; ++strm) {
            pn[strm] = ferrite_w84_load_tr_b128(
                norm_bf16 + r_base + static_cast<uint64_t>(strm) * n);
        }
    }

    const uint32_t tr = tid >> 2;          // 0..63
    const uint32_t k8a = (tid & 3u) * 8u;  // 0, 8, 16, 24

    uint4 pa[2];
    uint4 pb;
    auto fetch = [&](uint32_t k0) {
        const uint32_t k = k0 + k8a;
        const bool in = (k + 8u <= lr);
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t stok = min(tr + i * 64u, t_cnt - 1u);
            if (in) {
                const float* __restrict__ zp =
                    z + static_cast<uint64_t>(t0 + stok) * lr + k;
                const float4 zv0 = *reinterpret_cast<const float4*>(zp);
                const float4 zv1 = *reinterpret_cast<const float4*>(zp + 4u);
                pa[i].x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv0.x))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv0.y)) << 16);
                pa[i].y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv0.z))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv0.w)) << 16);
                pa[i].z = static_cast<uint32_t>(ferrite_f32_to_bf16(zv1.x))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv1.y)) << 16);
                pa[i].w = static_cast<uint32_t>(ferrite_f32_to_bf16(zv1.z))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv1.w)) << 16);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint64_t j = static_cast<uint64_t>(tr >> 4) * n + i0 + (tr & 15u);
        pb = in ? *reinterpret_cast<const uint4*>(w_up_bf16 + j * lr + k)
                : make_uint4(0u, 0u, 0u, 0u);
    };

    ferrite_w51_f32v acc[kHC];
    #pragma unroll
    for (uint32_t strm = 0u; strm < kHC; ++strm) {
        acc[strm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    fetch(0u);
    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < lr; k0 += kKT) {
        if (k0 > 0u) ferrite_w81_lds_barrier();
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            *reinterpret_cast<uint4*>(sA + (tr + i * 64u) * kAP + k8a) = pa[i];
        }
        *reinterpret_cast<uint4*>(sB + tr * kAP + k8a) = pb;
        ferrite_w81_lds_barrier();
        if (k0 + kKT < lr) {
            fetch(k0 + kKT);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint4 av = *reinterpret_cast<const uint4*>(
                sA + (wave * 16u + c) * kAP + ks * 16u + h * 8u);
            const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&av);
            #pragma unroll
            for (uint32_t strm = 0u; strm < kHC; ++strm) {
                const uint4 bv = *reinterpret_cast<const uint4*>(
                    sB + (strm * 16u + c) * kAP + ks * 16u + h * 8u);
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&bv);
                acc[strm] = ferrite_w51_bf16_step(af, bf, acc[strm]);
            }
        }
    }

    auto emit_epilogue_elem = [&](
        uint32_t rl,
        float a0, float a1, float a2, float a3,
        uint16_t n0, uint16_t n1, uint16_t n2, uint16_t n3
    ) {
        const float d0 = 1.0f + __expf(-a0);
        const float d1 = 1.0f + __expf(-a1);
        const float d2 = 1.0f + __expf(-a2);
        const float d3 = 1.0f + __expf(-a3);
        float q0 = __builtin_amdgcn_rcpf(d0);
        float q1 = __builtin_amdgcn_rcpf(d1);
        float q2 = __builtin_amdgcn_rcpf(d2);
        float q3 = __builtin_amdgcn_rcpf(d3);
        const uint32_t t0_d = (__float_as_uint(q0) - 0x7fffu) & 0xffffu;
        const uint32_t t1_d = (__float_as_uint(q1) - 0x7fffu) & 0xffffu;
        const uint32_t t2_d = (__float_as_uint(q2) - 0x7fffu) & 0xffffu;
        const uint32_t t3_d = (__float_as_uint(q3) - 0x7fffu) & 0xffffu;
        const uint32_t tie = min(min(t0_d, t1_d), min(t2_d, t3_d));
        const float dsum = d0 + d1 + d2 + d3;
        if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < 0x1p120f))) {
            q0 = 1.0f / d0;
            q1 = 1.0f / d1;
            q2 = 1.0f / d2;
            q3 = 1.0f / d3;
        }
        float sum = 0.0f;
        sum = fmaf(ferrite_bf16_round(q0), ferrite_bf16_to_f32(n0), sum);
        sum = fmaf(ferrite_bf16_round(q1), ferrite_bf16_to_f32(n1), sum);
        sum = fmaf(ferrite_bf16_round(q2), ferrite_bf16_to_f32(n2), sum);
        sum = fmaf(ferrite_bf16_round(q3), ferrite_bf16_to_f32(n3), sum);
        const uint32_t r = t0 + rl;
        if (r < t_total) {
            out_x[static_cast<uint64_t>(r) * n + i0 + nn] = ferrite_f32_to_bf16(sum * inv_hc);
        }
    };

    const uint32_t rl0 = wave * 16u + 8u * half;
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t w0 = (q == 0u) ? pn[0].x : (q == 1u) ? pn[0].y : (q == 2u) ? pn[0].z : pn[0].w;
        const uint32_t w1 = (q == 0u) ? pn[1].x : (q == 1u) ? pn[1].y : (q == 2u) ? pn[1].z : pn[1].w;
        const uint32_t w2 = (q == 0u) ? pn[2].x : (q == 1u) ? pn[2].y : (q == 2u) ? pn[2].z : pn[2].w;
        const uint32_t w3 = (q == 0u) ? pn[3].x : (q == 1u) ? pn[3].y : (q == 2u) ? pn[3].z : pn[3].w;
        emit_epilogue_elem(
            rl0 + 2u * q,
            acc[0][2u * q], acc[1][2u * q], acc[2][2u * q], acc[3][2u * q],
            static_cast<uint16_t>(w0 & 0xFFFFu),
            static_cast<uint16_t>(w1 & 0xFFFFu),
            static_cast<uint16_t>(w2 & 0xFFFFu),
            static_cast<uint16_t>(w3 & 0xFFFFu));
        emit_epilogue_elem(
            rl0 + 2u * q + 1u,
            acc[0][2u * q + 1u], acc[1][2u * q + 1u], acc[2][2u * q + 1u], acc[3][2u * q + 1u],
            static_cast<uint16_t>(w0 >> 16),
            static_cast<uint16_t>(w1 >> 16),
            static_cast<uint16_t>(w2 >> 16),
            static_cast<uint16_t>(w3 >> 16));
    }
}

// 4. Streaming FWHT-128 + symmetric per-128-K i8 quantize over out_x [T, n].
//    Grid: (t_total, 1, 1), block: 256 (8 waves, 1 wave per 128-channel block).
//    0 B LDS, 0 barriers, bit-exact vs ferrite_w81_hc_up_mix_quant_i8_wmma_t32 epilogue.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w84_hc_quant_rows_i8(
    const uint16_t* __restrict__ x,     // [T, n] bf16 (out_x from up_mix_pf3)
    int8_t* __restrict__ out_i8,        // [T, n] quantized x
    float* __restrict__ out_scales,     // [T, n / 128] f32 scales
    int do_fwht,
    uint32_t n,                         // 2048
    uint32_t t_total
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= t_total) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ngrp = n >> 7;
    const uint64_t row_base = static_cast<uint64_t>(tok) * n;

    #pragma unroll 1
    for (uint32_t blk = wave; blk < ngrp; blk += 8u) {
        const uint32_t col = blk * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<const uint2*>(x + row_base + col);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(
            fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)), fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(out_i8 + row_base + col) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(tok) * ngrp + blk] = scale;
        }
    }
}

// ===========================================================================
// Wave 85 — Balanced PF2 down + K-split reduce + PF4 fused up_mix/FWHT/i8:
//   1. `ferrite_w85_hc_pf2_prep_fp8`        — pre-decodes w_down (fragment order)
//                                         and w_up ([n/16, 4, lr/16, 32] uint4
//                                         fragment order via ufrag=2 wave-tiled
//                                         LDS staging) ONCE
//   2. `ferrite_w85_hc_down_inj_pf2_bal`    — balanced 64-token CTA owning ALL 256
//                                         lr cols + w_inj (1x norm_bf16 read!),
//                                         kTAP=68 (0 bank conflicts), K-split
//                                         grid.y = ks
//   3. `ferrite_w85_hc_down_reduce`         — reduces [ks, T, lr+4] FP32 partials
//                                         -> out_z + out_inj
//   4. `ferrite_w85_hc_up_mix_pf4_quant_i8` — fused up_mix + FWHT-128 + i8 quant,
//                                         ZERO sB LDS, ZERO out_x HBM re-read
// ===========================================================================

__device__ __forceinline__ void ferrite_w85_lds_store_u4_as_u2(uint16_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

__device__ __forceinline__ uint4 ferrite_w85_lds_load_u4_as_u2(const uint16_t* src) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 lo = p[0];
    const uint2 hi = p[1];
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// 1. Pre-decode w_down [lr, hn] FP8 + ws_down [lr, hn/128] -> w_down_plane_bf16
//    ([lr/16, hn/16, 32] uint4, exact w84 fragment order) AND
//    w_up [hn, lr] FP8 + ws_up [hn, 4] -> w_up_udec_bf16
//    ([n/16, 4, lr/16, 32] uint4 fragment order via ufrag=2 wave-tiled staging).
//    Grid: (256, 1, 1), block: 256.
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w85_hc_pf2_prep_fp8(
    const uint8_t* __restrict__ w_down,      // [lr, hn] E4M3 codes (256 x 8192)
    const float* __restrict__ ws_down,       // [lr, hn / 128] f32 per-128-K scales
    const uint8_t* __restrict__ w_up,        // [hn, lr] E4M3 codes (8192 x 256)
    const float* __restrict__ ws_up,         // [hn, 4] f32 per-(lr/4)-K scales
    uint4* __restrict__ w_down_plane_bf16,   // [lr / 16, hn / 16, 32] fragment-order bf16 (4 MiB)
    uint4* __restrict__ w_up_udec_bf16,      // [n / 16, 4, lr / 16, 32] fragment-order bf16 (4 MiB)
    uint32_t hn,                             // 8192
    uint32_t lr                              // 256
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ __align__(16) union {
        uint4 sP[8u * 33u];                  // 4,224 B for w_down 16x128 tile
        uint16_t s_dec[8u][16u][36u];        // 9,216 B for w_up 16x32 wave-private tiles (0 bank conflicts)
    } u_lds;

    // Part A: w_down -> w_down_plane_bf16 (exact w84 4 MiB fragment order).
    const uint32_t n_nt = lr >> 4;
    const uint32_t n_g128 = hn >> 7;
    const uint32_t n_down_tiles = n_nt * n_g128;
    const uint32_t k_steps = hn >> 4;

    #pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < n_down_tiles; tile += gridDim.x) {
        const uint32_t nt = tile / n_g128;
        const uint32_t g128 = tile - nt * n_g128;
        const uint32_t r = tid >> 4;             // 0..15
        const uint32_t c8 = (tid & 15u) * 8u;    // 0, 8, ..., 120
        const uint32_t row = nt * 16u + r;
        const uint32_t k = g128 * 128u + c8;

        const uint2 cv = *reinterpret_cast<const uint2*>(
            w_down + static_cast<uint64_t>(row) * hn + k);
        const float sc = ws_down[static_cast<uint64_t>(row) * n_g128 + g128];
        const uint4 pk = ferrite_w84_e4m3x8_scaled_to_bf16(cv, sc);

        const uint32_t gs = c8 >> 4;             // 0..7 K-step within 128-K group
        const uint32_t h = (c8 >> 3) & 1u;       // 0..1 K-half within 16-K step
        const uint32_t l = (h << 4) | r;         // 0..31 WMMA lane
        u_lds.sP[gs * 33u + l] = pk;
        ferrite_w81_lds_barrier();

        const uint32_t gs_out = tid >> 5;        // 0..7
        const uint32_t l_out = tid & 31u;        // 0..31
        const uint64_t dst_idx =
            (static_cast<uint64_t>(nt) * k_steps + static_cast<uint64_t>(g128) * 8u + gs_out) * 32u
            + l_out;
        w_down_plane_bf16[dst_idx] = u_lds.sP[gs_out * 33u + l_out];
        ferrite_w81_lds_barrier();
    }

    // Part B: w_up -> w_up_udec_bf16 ([n/16, 4, lr/16, 32] uint4 fragment order).
    // Wave-tiled ufrag=2 coal_prep: each wave loads a contiguous [16 x 32] E4M3 tile
    // (2 lanes/row x 16 bytes = uint4), decodes to wave-private s_dec[wave][16][36],
    // and emits 2 coalesced 512-B fragment-order stores.
    const uint32_t n = hn >> 2;
    const uint32_t up_grp = lr >> 2;
    const uint32_t ksu = lr >> 4;
    const uint32_t ks2_cnt = lr >> 5;
    const uint32_t n_chb = n >> 4;
    const uint32_t nu_tiles = n_chb * 4u * ks2_cnt;
    const uint32_t wstep = gridDim.x * 8u;
    const uint32_t row_l = lane >> 1;            // 0..15
    const uint32_t half_l = lane & 1u;           // 0..1
    const uint32_t fl_r = lane & 15u;            // 0..15
    const uint32_t fl_h = lane >> 4;             // 0..1

    #pragma unroll 1
    for (uint32_t w_tile = blockIdx.x * 8u + wave; w_tile < nu_tiles; w_tile += wstep) {
        const uint32_t tmp = w_tile / ks2_cnt;
        const uint32_t ks2 = w_tile - tmp * ks2_cnt;
        const uint32_t chb = tmp >> 2;
        const uint32_t strm = tmp & 3u;
        const uint64_t j = static_cast<uint64_t>(strm) * n + chb * 16u + row_l;
        const uint32_t k0 = ks2 * 32u + half_l * 16u;

        const uint4 q0 = *reinterpret_cast<const uint4*>(
            w_up + j * lr + k0);
        const float sc = ws_up[j * 4u + (k0 / up_grp)];
        const uint4 pk0 = ferrite_w84_e4m3x8_scaled_to_bf16(make_uint2(q0.x, q0.y), sc);
        const uint4 pk1 = ferrite_w84_e4m3x8_scaled_to_bf16(make_uint2(q0.z, q0.w), sc);

        uint16_t* const dst = u_lds.s_dec[wave][row_l] + half_l * 16u;
        ferrite_w85_lds_store_u4_as_u2(dst + 0u, pk0);
        ferrite_w85_lds_store_u4_as_u2(dst + 8u, pk1);
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t qs = 0u; qs < 2u; ++qs) {
            const uint16_t* const sp = u_lds.s_dec[wave][fl_r] + qs * 16u + fl_h * 8u;
            const uint4 frag_val = ferrite_w85_lds_load_u4_as_u2(sp);
            const uint64_t dst_idx =
                ((static_cast<uint64_t>(chb) * 4u + strm) * ksu + ks2 * 2u + qs) * 32u + lane;
            w_up_udec_bf16[dst_idx] = frag_val;
        }
        __builtin_amdgcn_wave_barrier();
    }
}

// 2a. Balanced PF2 down + inject with optional K-split:
//     Grid: (ceil(t_total / 64), ks, 1), block: (256, 1, 1).
//     Each CTA owns 64 tokens x ALL 256 lr-cols (8 waves x 4 m-tiles x 2 n-tiles)
//     plus w_inj in waves 0..3 using sN already staged in LDS (1x norm_bf16 read!).
//     Double-buffered sN[2][64 * 68] (17,408 B) + sInjW[2][4 * 68] (1,088 B) = 18,496 B LDS
//     with kTAP = 68 shorts (0 bank conflicts).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w85_hc_down_inj_pf2_bal(
    const uint16_t* __restrict__ norm_bf16,      // [T, 8192]
    const uint4* __restrict__ w_down_plane_bf16, // [lr/16, hn/16, 32] pre-decoded bf16
    const uint16_t* __restrict__ w_inj,          // [4, 8192] bf16, nullable
    float* __restrict__ out_part_f32,            // [ks, T, lr + 4] when ks > 1 (or unused when ks == 1)
    float* __restrict__ out_z,                   // [T, lr] direct output when ks == 1
    float* __restrict__ out_inj,                 // [T, hc] nullable, direct output when ks == 1
    float inv_hc,
    uint32_t hn,                                 // 8192
    uint32_t lr,                                 // 256
    uint32_t hc,                                 // 4
    uint32_t t_total,
    uint32_t ks                                  // K-split factor (1, 2, 4, or 8; hn % (ks*64) == 0)
) {
    constexpr uint32_t kRT = 64u;
    constexpr uint32_t kTAP = 68u;               // kTKT (64) + 4 shorts = 136 B (0 bank conflicts)
    constexpr uint32_t kMT = 4u;
    constexpr uint32_t kNW = 2u;
    constexpr uint32_t kKST = 4u;                // 64 / 16 = 4 K-steps per slice

    const uint32_t t0 = blockIdx.x * kRT;
    const uint32_t k_blk = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (t0 >= t_total || k_blk >= ks) return;

    const uint32_t t_cnt = min(kRT, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;

    const uint32_t kc = hn / ks;
    const uint32_t ka = k_blk * kc;
    const uint32_t n_slices = kc >> 6;           // kc / 64
    const uint32_t k_steps_total = hn >> 4;
    const uint32_t k_step_start = ka >> 4;
    const uint32_t n_nt = lr >> 4;

    const bool do_inj = (w_inj != nullptr) && (hc > 0u) && (ks > 1u || out_inj != nullptr);

    __shared__ __align__(16) uint16_t sN[2u * kRT * kTAP];     // 17,408 B
    __shared__ __align__(16) uint16_t sInjW[2u * 4u * kTAP];   //  1,088 B

    // Coalesced norm_bf16 staging pointers (2 uint4 loads/thread = 8 KiB per 64-K slice).
    const uint32_t nr = tid >> 3;                // 0..31
    const uint32_t ncol8 = (tid & 7u) * 8u;      // 0, 8, ..., 56
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 32u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        norm_bf16 + static_cast<uint64_t>(tok_lo) * hn + ka + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        norm_bf16 + static_cast<uint64_t>(tok_hi) * hn + ka + ncol8;
    const uint32_t dst_n_off_lo = nr * kTAP + ncol8;
    const uint32_t dst_n_off_hi = (nr + 32u) * kTAP + ncol8;

    // w_inj staging pointers for tid < 32 (4 rows x 64 bf16 = 512 B per slice).
    const uint32_t hc_clamped = min(hc, 4u);
    const uint32_t ir = tid >> 3;                // 0..3 for tid < 32
    const uint32_t icol8 = (tid & 7u) * 8u;      // 0..56
    const uint16_t* __restrict__ inj_ptr =
        (do_inj && tid < 32u)
            ? (w_inj + static_cast<uint64_t>(min(ir, hc_clamped - 1u)) * hn + ka + icol8)
            : nullptr;
    const uint32_t dst_inj_off = ir * kTAP + icol8;

    // Wave ownership: wave w owns n-tiles nt[0] = w, nt[1] = w + 8 across all 4 m-tiles.
    const uint32_t nt[kNW] = { wave, wave + 8u };
    const bool live[kNW] = { nt[0] < n_nt, nt[1] < n_nt };
    const uint4* __restrict__ bp[kNW];
    #pragma unroll
    for (uint32_t i = 0u; i < kNW; ++i) {
        bp[i] = live[i]
            ? (w_down_plane_bf16
               + (static_cast<uint64_t>(nt[i]) * k_steps_total + k_step_start) * 32u + lane)
            : nullptr;
    }

    // Preload slice 0 into LDS[0] + w_down fragments rb[0..3][0..1].
    uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
    uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
    uint4 inj_wv = (do_inj && tid < 32u)
        ? *reinterpret_cast<const uint4*>(inj_ptr)
        : make_uint4(0u, 0u, 0u, 0u);

    uint4 rb[kKST][kNW];
    #pragma unroll
    for (uint32_t ks_i = 0u; ks_i < kKST; ++ks_i) {
        #pragma unroll
        for (uint32_t i = 0u; i < kNW; ++i) {
            rb[ks_i][i] = live[i] ? bp[i][ks_i * 32u] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    ferrite_w85_lds_store_u4_as_u2(sN + dst_n_off_lo, nv0);
    ferrite_w85_lds_store_u4_as_u2(sN + dst_n_off_hi, nv1);
    if (do_inj && tid < 32u) {
        ferrite_w85_lds_store_u4_as_u2(sInjW + dst_inj_off, inj_wv);
    }
    ferrite_w81_lds_barrier();

    ferrite_w51_f32v acc[kMT][kNW];
    #pragma unroll
    for (uint32_t m = 0u; m < kMT; ++m) {
        #pragma unroll
        for (uint32_t i = 0u; i < kNW; ++i) {
            acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    ferrite_w51_f32v acc_inj = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t inj_c = min(c, hc_clamped - 1u);
    const bool wave_do_inj = do_inj && (wave < 4u);

    #pragma unroll 1
    for (uint32_t s = 0u; s < n_slices; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t sn = (s + 1u < n_slices) ? (s + 1u) : s;
        const uint32_t sn_off = sn * 64u;

        nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + sn_off);
        nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + sn_off);
        if (do_inj && tid < 32u) {
            inj_wv = *reinterpret_cast<const uint4*>(inj_ptr + sn_off);
        }

        const uint16_t* const sN_cur = sN + cur * (kRT * kTAP);
        const uint16_t* const sInj_base = sInjW + cur * (4u * kTAP) + inj_c * kTAP + h * 8u;

        #pragma unroll
        for (uint32_t ks_i = 0u; ks_i < kKST; ++ks_i) {
            ferrite_w51_bf16v nf[kMT];
            #pragma unroll
            for (uint32_t m = 0u; m < kMT; ++m) {
                const uint4 nv_m = ferrite_w85_lds_load_u4_as_u2(
                    sN_cur + (m * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                nf[m] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kNW; ++i) {
                if (live[i]) {
                    const ferrite_w51_bf16v wf = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[ks_i][i]);
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMT; ++m) {
                        acc[m][i] = ferrite_w51_bf16_step(wf, nf[m], acc[m][i]);
                    }
                    rb[ks_i][i] = bp[i][(sn * kKST + ks_i) * 32u];
                }
            }
            if (wave_do_inj) {
                const uint4 wv_k = ferrite_w85_lds_load_u4_as_u2(sInj_base + ks_i * 16u);
                const ferrite_w51_bf16v wf_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                acc_inj = ferrite_w51_bf16_step(wf_inj, nf[wave], acc_inj);
            }
        }

        if (s + 1u < n_slices) {
            ferrite_w85_lds_store_u4_as_u2(sN + nxt * (kRT * kTAP) + dst_n_off_lo, nv0);
            ferrite_w85_lds_store_u4_as_u2(sN + nxt * (kRT * kTAP) + dst_n_off_hi, nv1);
            if (do_inj && tid < 32u) {
                ferrite_w85_lds_store_u4_as_u2(sInjW + nxt * (4u * kTAP) + dst_inj_off, inj_wv);
            }
            ferrite_w81_lds_barrier();
        }
    }

    const uint64_t part_stride = static_cast<uint64_t>(k_blk) * t_total * (lr + 4u);
    #pragma unroll
    for (uint32_t i = 0u; i < kNW; ++i) {
        const uint32_t out_col = nt[i] * 16u + h * 8u;
        if (!live[i] || out_col >= lr) continue;
        #pragma unroll
        for (uint32_t m = 0u; m < kMT; ++m) {
            const uint32_t tc = m * 16u + c;
            if (tc >= t_cnt) continue;
            const uint64_t t_idx = t0 + tc;
            if (ks > 1u) {
                const uint64_t p_off = part_stride + t_idx * (lr + 4u) + out_col;
                *reinterpret_cast<float4*>(out_part_f32 + p_off) = float4{
                    acc[m][i][0], acc[m][i][1], acc[m][i][2], acc[m][i][3]
                };
                *reinterpret_cast<float4*>(out_part_f32 + p_off + 4u) = float4{
                    acc[m][i][4], acc[m][i][5], acc[m][i][6], acc[m][i][7]
                };
            } else {
                const uint64_t z_off = t_idx * lr + out_col;
                *reinterpret_cast<float4*>(out_z + z_off) = float4{
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][0] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][1] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][2] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][3] * inv_hc))
                };
                *reinterpret_cast<float4*>(out_z + z_off + 4u) = float4{
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][4] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][5] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][6] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][7] * inv_hc))
                };
            }
        }
    }

    if (wave_do_inj && h == 0u) {
        const uint32_t tc_inj = wave * 16u + c;
        if (tc_inj < t_cnt) {
            const uint64_t t_idx = t0 + tc_inj;
            if (ks > 1u) {
                const uint64_t p_inj = part_stride + t_idx * (lr + 4u) + lr;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < hc) {
                        out_part_f32[p_inj + r] = acc_inj[r];
                    }
                }
            } else {
                const uint64_t inj_off = t_idx * hc;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < hc) {
                        out_inj[inj_off + r] = 2.0f * ferrite_sigmoid_f32(acc_inj[r] * inv_hc);
                    }
                }
            }
        }
    }
}

// 2b. K-split reduce for ferrite_w85_hc_down_inj_pf2_bal when ks > 1.
//     Grid: (t_total, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w85_hc_down_reduce(
    const float* __restrict__ part_f32, // [ks, T, lr + 4]
    float* __restrict__ out_z,          // [T, lr]
    float* __restrict__ out_inj,        // [T, hc] nullable
    float inv_hc,
    uint32_t lr,                        // 256
    uint32_t hc,                        // 4
    uint32_t t_total,
    uint32_t ks
) {
    const uint32_t t = blockIdx.x;
    if (t >= t_total) return;

    const uint32_t tid = threadIdx.x;
    const uint64_t k_stride = static_cast<uint64_t>(t_total) * (lr + 4u);
    const uint64_t row_off = static_cast<uint64_t>(t) * (lr + 4u);

    #pragma unroll 1
    for (uint32_t col = tid; col < lr; col += 256u) {
        float sum = 0.0f;
        #pragma unroll 1
        for (uint32_t k = 0u; k < ks; ++k) {
            sum += part_f32[static_cast<uint64_t>(k) * k_stride + row_off + col];
        }
        out_z[static_cast<uint64_t>(t) * lr + col] =
            ferrite_bf16_round(ferrite_silu_f32(sum * inv_hc));
    }

    if (out_inj != nullptr && tid < hc) {
        float sum_inj = 0.0f;
        #pragma unroll 1
        for (uint32_t k = 0u; k < ks; ++k) {
            sum_inj += part_f32[static_cast<uint64_t>(k) * k_stride + row_off + lr + tid];
        }
        out_inj[static_cast<uint64_t>(t) * hc + tid] =
            2.0f * ferrite_sigmoid_f32(sum_inj * inv_hc);
    }
}

// 3. Fused PF4 up-mix + FWHT-128 + symmetric i8 quant:
//    Grid: (n / 128, ceil(t_total / 32), 1), block: (256, 1, 1).
//    Each CTA owns 32 tokens x 128 channels (1 complete FWHT-128 scale group),
//    8 waves x 16 channels/wave (2 m-tiles x 4 streams = 8 accumulators).
//    Streams w_up_udec_bf16 directly into WMMA B-fragments (ZERO sB LDS).
//    Double-buffers z in sZ[2][32 * 36] (4,608 B), reuses union as sX[32 * 132] (8,448 B)
//    for coalesced out_x writes + in-LDS FWHT-128 + i8 quant (ZERO out_x HBM re-read).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w85_hc_up_mix_pf4_quant_i8(
    const uint16_t* __restrict__ norm_bf16,      // [T, 8192]
    const float* __restrict__ z,                 // [T, 256]
    const uint4* __restrict__ w_up_udec_bf16,    // [n/16, 4, lr/16, 32] fragment-order bf16
    uint16_t* __restrict__ out_x,                // [T, 2048] bf16
    int8_t* __restrict__ out_i8,                 // [T, 2048] i8
    float* __restrict__ out_scales,              // [T, 16] f32
    float inv_hc,
    int do_fwht,
    uint32_t n,                                  // 2048
    uint32_t hn,                                 // 8192
    uint32_t lr,                                 // 256
    uint32_t t_total
) {
    constexpr uint32_t kHC = 4u;
    constexpr uint32_t kRT = 32u;
    constexpr uint32_t kMW = 2u;
    constexpr uint32_t kKT = 32u;
    constexpr uint32_t kAP = 36u;                // 72 B/row = 8-B aligned, 0 bank conflicts
    constexpr uint32_t kXStride = 132u;          // 264 B/row = 8-B aligned, 0 bank conflicts

    const uint32_t g = blockIdx.x;
    const uint32_t i0 = g * 128u;
    const uint32_t t0 = ferrite_block_y() * kRT;
    if (t0 >= t_total || i0 >= n) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t ic0 = i0 + wave * 16u;

    const uint32_t half = lane >> 4;             // 0..1
    const uint32_t cg = (lane >> 3) & 1u;        // 0..1
    const uint32_t vj = lane & 7u;               // 0..7
    const uint32_t nn = lane & 15u;              // 0..15
    const uint32_t c = nn;
    const uint32_t h = half;

    __shared__ __align__(16) union {
        uint16_t sZ[2u][kRT * kAP];              // 4,608 B
        uint16_t sX[kRT * kXStride];             // 8,448 B
    } u_s;

    // Preload norm_bf16 via coalesced global_load_tr_b128 before K loop (2 m-tiles x 4 streams).
    uint4 pn[kMW * kHC];
    #pragma unroll
    for (uint32_t mi = 0u; mi < kMW; ++mi) {
        uint32_t r = t0 + mi * 16u + 8u * half + vj;
        if (r >= t_total) r = t_total - 1u;
        const uint64_t r_base = static_cast<uint64_t>(r) * hn + ic0 + 8u * cg;
        #pragma unroll
        for (uint32_t strm = 0u; strm < kHC; ++strm) {
            pn[mi * kHC + strm] = ferrite_w84_load_tr_b128(
                norm_bf16 + r_base + static_cast<uint64_t>(strm) * n);
        }
    }

    // Stream w_up_udec_bf16 directly into WMMA B-fragments (ZERO sB LDS).
    const uint32_t ksu = lr >> 4;
    const uint32_t chb = ic0 >> 4;
    const uint4* __restrict__ up_w[kHC];
    #pragma unroll
    for (uint32_t strm = 0u; strm < kHC; ++strm) {
        up_w[strm] = w_up_udec_bf16
            + ((static_cast<uint64_t>(chb) * kHC + strm) * ksu) * 32u + lane;
    }

    uint4 rb[2u][kHC];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        #pragma unroll
        for (uint32_t strm = 0u; strm < kHC; ++strm) {
            rb[ks][strm] = (ks * 16u < lr) ? up_w[strm][ks * 32u] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // Double-buffered z staging: 32 rows x 32 floats = 256 float4s (1 float4/thread).
    const uint32_t tr = tid >> 3;                // 0..31
    const uint32_t k4a = (tid & 7u) * 4u;        // 0, 4, ..., 28
    const uint32_t r_z = min(t0 + tr, t_total - 1u);
    const float* __restrict__ z_ptr = z + static_cast<uint64_t>(r_z) * lr + k4a;

    float4 zv = (k4a + 4u <= lr) ? *reinterpret_cast<const float4*>(z_ptr)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    ferrite_w51_f32v acc[kMW * kHC];
    #pragma unroll
    for (uint32_t i = 0u; i < kMW * kHC; ++i) {
        acc[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t nsl = (lr + kKT - 1u) / kKT;
    #pragma unroll 1
    for (uint32_t t = 0u; t < nsl; ++t) {
        const uint32_t cur_b = t & 1u;
        const uint32_t tn = (t + 1u < nsl) ? (t + 1u) : t;

        uint2 zp;
        zp.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        zp.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(u_s.sZ[cur_b] + tr * kAP + k4a) = zp;
        ferrite_w81_lds_barrier();

        if (t + 1u < nsl) {
            const uint32_t kn = tn * kKT;
            zv = (kn + k4a + 4u <= lr) ? *reinterpret_cast<const float4*>(z_ptr + kn)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint4 av0 = ferrite_w85_lds_load_u4_as_u2(
                u_s.sZ[cur_b] + (0u + c) * kAP + ks * 16u + h * 8u);
            const uint4 av1 = ferrite_w85_lds_load_u4_as_u2(
                u_s.sZ[cur_b] + (16u + c) * kAP + ks * 16u + h * 8u);
            const ferrite_w51_bf16v af0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&av0);
            const ferrite_w51_bf16v af1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&av1);
            #pragma unroll
            for (uint32_t strm = 0u; strm < kHC; ++strm) {
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[ks][strm]);
                acc[0u * kHC + strm] = ferrite_w51_bf16_step(af0, bf, acc[0u * kHC + strm]);
                acc[1u * kHC + strm] = ferrite_w51_bf16_step(af1, bf, acc[1u * kHC + strm]);
                if (t + 1u < nsl) {
                    rb[ks][strm] = up_w[strm][(tn * 2u + ks) * 32u];
                }
            }
        }
    }

    ferrite_w81_lds_barrier(); // All waves finished reading u_s.sZ before reusing LDS as u_s.sX.

    auto emit_epilogue_to_lds = [&](
        uint32_t rl,
        float a0, float a1, float a2, float a3,
        uint16_t n0, uint16_t n1, uint16_t n2, uint16_t n3
    ) {
        const float d0 = 1.0f + __expf(-a0);
        const float d1 = 1.0f + __expf(-a1);
        const float d2 = 1.0f + __expf(-a2);
        const float d3 = 1.0f + __expf(-a3);
        float q0 = __builtin_amdgcn_rcpf(d0);
        float q1 = __builtin_amdgcn_rcpf(d1);
        float q2 = __builtin_amdgcn_rcpf(d2);
        float q3 = __builtin_amdgcn_rcpf(d3);
        const uint32_t t0_d = (__float_as_uint(q0) - 0x7fffu) & 0xffffu;
        const uint32_t t1_d = (__float_as_uint(q1) - 0x7fffu) & 0xffffu;
        const uint32_t t2_d = (__float_as_uint(q2) - 0x7fffu) & 0xffffu;
        const uint32_t t3_d = (__float_as_uint(q3) - 0x7fffu) & 0xffffu;
        const uint32_t tie = min(min(t0_d, t1_d), min(t2_d, t3_d));
        const float dsum = d0 + d1 + d2 + d3;
        if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < 0x1p120f))) {
            q0 = 1.0f / d0;
            q1 = 1.0f / d1;
            q2 = 1.0f / d2;
            q3 = 1.0f / d3;
        }
        float sum = 0.0f;
        sum = fmaf(ferrite_bf16_round(q0), ferrite_bf16_to_f32(n0), sum);
        sum = fmaf(ferrite_bf16_round(q1), ferrite_bf16_to_f32(n1), sum);
        sum = fmaf(ferrite_bf16_round(q2), ferrite_bf16_to_f32(n2), sum);
        sum = fmaf(ferrite_bf16_round(q3), ferrite_bf16_to_f32(n3), sum);
        u_s.sX[rl * kXStride + wave * 16u + nn] = ferrite_f32_to_bf16(sum * inv_hc);
    };

    #pragma unroll
    for (uint32_t mi = 0u; mi < kMW; ++mi) {
        const uint32_t rl0 = mi * 16u + 8u * half;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t w0 = (q == 0u) ? pn[mi * kHC + 0u].x
                              : (q == 1u) ? pn[mi * kHC + 0u].y
                              : (q == 2u) ? pn[mi * kHC + 0u].z : pn[mi * kHC + 0u].w;
            const uint32_t w1 = (q == 0u) ? pn[mi * kHC + 1u].x
                              : (q == 1u) ? pn[mi * kHC + 1u].y
                              : (q == 2u) ? pn[mi * kHC + 1u].z : pn[mi * kHC + 1u].w;
            const uint32_t w2 = (q == 0u) ? pn[mi * kHC + 2u].x
                              : (q == 1u) ? pn[mi * kHC + 2u].y
                              : (q == 2u) ? pn[mi * kHC + 2u].z : pn[mi * kHC + 2u].w;
            const uint32_t w3 = (q == 0u) ? pn[mi * kHC + 3u].x
                              : (q == 1u) ? pn[mi * kHC + 3u].y
                              : (q == 2u) ? pn[mi * kHC + 3u].z : pn[mi * kHC + 3u].w;
            emit_epilogue_to_lds(
                rl0 + 2u * q,
                acc[mi * kHC + 0u][2u * q], acc[mi * kHC + 1u][2u * q],
                acc[mi * kHC + 2u][2u * q], acc[mi * kHC + 3u][2u * q],
                static_cast<uint16_t>(w0 & 0xFFFFu),
                static_cast<uint16_t>(w1 & 0xFFFFu),
                static_cast<uint16_t>(w2 & 0xFFFFu),
                static_cast<uint16_t>(w3 & 0xFFFFu));
            emit_epilogue_to_lds(
                rl0 + 2u * q + 1u,
                acc[mi * kHC + 0u][2u * q + 1u], acc[mi * kHC + 1u][2u * q + 1u],
                acc[mi * kHC + 2u][2u * q + 1u], acc[mi * kHC + 3u][2u * q + 1u],
                static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 >> 16),
                static_cast<uint16_t>(w2 >> 16),
                static_cast<uint16_t>(w3 >> 16));
        }
    }
    ferrite_w81_lds_barrier();

    // Coalesced uint2 out_x store + fused FWHT-128 & i8 quant directly from LDS (4 rows/wave).
    const uint32_t ngrp = n >> 7;
    #pragma unroll
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        const uint32_t rl = wave + rk * 8u;
        const uint32_t r = t0 + rl;
        if (r >= t_total) continue;

        const uint2 xv = *reinterpret_cast<const uint2*>(u_s.sX + rl * kXStride + lane * 4u);
        if (out_x != nullptr) {
            *reinterpret_cast<uint2*>(out_x + static_cast<uint64_t>(r) * n + i0 + lane * 4u) = xv;
        }
        if (out_i8 != nullptr && out_scales != nullptr) {
            float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
            float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
            float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
            float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
            if (do_fwht != 0) {
                ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = ferrite_w63c_wave32_reduce_max(
                fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)), fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const int32_t q0 = __float2int_rn(xf0 * inv_s);
            const int32_t q1 = __float2int_rn(xf1 * inv_s);
            const int32_t q2 = __float2int_rn(xf2 * inv_s);
            const int32_t q3 = __float2int_rn(xf3 * inv_s);
            const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                                  | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                                  | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                                  | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            *reinterpret_cast<uint32_t*>(
                out_i8 + static_cast<uint64_t>(r) * n + i0 + lane * 4u) = packed;
            if (lane == 0u) {
                out_scales[static_cast<uint64_t>(r) * ngrp + g] = scale;
            }
        }
    }
}

// ===========================================================================
// Wave 87 — Scale-only RMSNorm + `nonorm` (scale-consuming) HC kernels:
//   1. `ferrite_w87_hc_grouped_rmsnorm_scale_only`   — computes [T, 4] f32 RMSNorm
//                                                  scales directly from cached
//                                                  res_bf16 (no 8192-wide write)
//   2. `ferrite_w87_hc_down_inj_pf2_bal_nonorm`      — reads cached res_bf16 +
//                                                  [T, 4] scales + norm_w, norms
//                                                  on-the-fly during sN staging
//   3. `ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm`   — reads cached res_bf16 +
//                                                  [T, 4] scales + norm_w, norms
//                                                  on-the-fly in epilogue
// ===========================================================================

// 1. Scale-only grouped RMSNorm over the 4 residual streams.
//    Grid: (n_tokens, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w87_hc_grouped_rmsnorm_scale_only(
    const uint16_t* __restrict__ h_bf16,       // [T, 4, hidden_n]
    float* __restrict__ out_scales_f32,        // [T, 4]
    float eps,
    uint32_t n,                                // 2048
    uint32_t hn                                // 8192
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ __align__(16) float s_part[2u][8u]; // 64 B ping-pong LDS

    const uint64_t row_base = static_cast<uint64_t>(tok) * hn;
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint16_t* __restrict__ src = h_bf16 + row_base + static_cast<uint64_t>(b) * n;
        float acc = 0.0f;
        for (uint32_t i = tid * 8u; i < n; i += 2048u) {
            if (i + 8u <= n) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(src + i);
                const float f0 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.x & 0xFFFFu));
                const float f1 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.x >> 16));
                const float f2 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.y & 0xFFFFu));
                const float f3 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.y >> 16));
                const float f4 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.z & 0xFFFFu));
                const float f5 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.z >> 16));
                const float f6 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.w & 0xFFFFu));
                const float f7 = ferrite_bf16_to_f32(static_cast<uint16_t>(v4.w >> 16));
                acc = fmaf(f0, f0, acc);
                acc = fmaf(f1, f1, acc);
                acc = fmaf(f2, f2, acc);
                acc = fmaf(f3, f3, acc);
                acc = fmaf(f4, f4, acc);
                acc = fmaf(f5, f5, acc);
                acc = fmaf(f6, f6, acc);
                acc = fmaf(f7, f7, acc);
            } else {
                for (uint32_t j = i; j < n; ++j) {
                    const float f = ferrite_bf16_to_f32(src[j]);
                    acc = fmaf(f, f, acc);
                }
            }
        }
        acc = ferrite_w71_dpp_reduce_sum(acc);
        const uint32_t ping = b & 1u;
        if (lane == 0u) s_part[ping][warp] = acc;
        ferrite_w81_lds_barrier();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                tot += s_part[ping][k];
            }
            const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);
            if (b == 0u) sc0 = sc;
            else if (b == 1u) sc1 = sc;
            else if (b == 2u) sc2 = sc;
            else sc3 = sc;
        }
    }

    if (tid == 0u) {
        *reinterpret_cast<float4*>(out_scales_f32 + static_cast<uint64_t>(tok) * 4u) =
            make_float4(sc0, sc1, sc2, sc3);
    }
}

__device__ __forceinline__ uint32_t ferrite_w87_scale_norm_u2(
    uint32_t rv_pair,
    float sc,
    float g0,
    float g1
) {
    const uint16_t b0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_pair & 0xFFFFu)) * sc * g0);
    const uint16_t b1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_pair >> 16)) * sc * g1);
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
}

__device__ __forceinline__ void ferrite_w87_stage_norm_pair(
    uint16_t* dst_lo,
    uint16_t* dst_hi,
    uint4 rv_lo,
    uint4 rv_hi,
    uint4 nw,
    float sc_lo,
    float sc_hi,
    float wadd
) {
    uint4 pk_lo, pk_hi;
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x >> 16)) + wadd;
        pk_lo.x = ferrite_w87_scale_norm_u2(rv_lo.x, sc_lo, g0, g1);
        pk_hi.x = ferrite_w87_scale_norm_u2(rv_hi.x, sc_hi, g0, g1);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y >> 16)) + wadd;
        pk_lo.y = ferrite_w87_scale_norm_u2(rv_lo.y, sc_lo, g0, g1);
        pk_hi.y = ferrite_w87_scale_norm_u2(rv_hi.y, sc_hi, g0, g1);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z >> 16)) + wadd;
        pk_lo.z = ferrite_w87_scale_norm_u2(rv_lo.z, sc_lo, g0, g1);
        pk_hi.z = ferrite_w87_scale_norm_u2(rv_hi.z, sc_hi, g0, g1);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w >> 16)) + wadd;
        pk_lo.w = ferrite_w87_scale_norm_u2(rv_lo.w, sc_lo, g0, g1);
        pk_hi.w = ferrite_w87_scale_norm_u2(rv_hi.w, sc_hi, g0, g1);
    }
    ferrite_w85_lds_store_u4_as_u2(dst_lo, pk_lo);
    ferrite_w85_lds_store_u4_as_u2(dst_hi, pk_hi);
}

// 2. Scale-consuming balanced PF2 down + inject with optional K-split:
//    Grid: (ceil(t_total / 64), ks, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w87_hc_down_inj_pf2_bal_nonorm(
    const uint16_t* __restrict__ res_bf16,        // [T, 4, 2048] (reads cached res_bf16!)
    const float* __restrict__ norm_scales_f32,    // [T, 4]
    const uint16_t* __restrict__ norm_w,          // [8192] bf16
    const uint4* __restrict__ w_down_plane_bf16,  // [lr/16, hn/16, 32]
    const uint16_t* __restrict__ w_inj,           // [4, 8192] bf16, nullable
    float* __restrict__ out_part_f32,             // [ks, T, lr + 4] when ks > 1
    float* __restrict__ out_z,                    // [T, lr] when ks == 1
    float* __restrict__ out_inj,                  // [T, hc] nullable, when ks == 1
    float wadd,                                   // 1.0f
    float inv_hc,
    uint32_t hn,                                  // 8192
    uint32_t lr,                                  // 256
    uint32_t hc,                                  // 4
    uint32_t t_total,
    uint32_t ks
) {
    constexpr uint32_t kRT = 64u;
    constexpr uint32_t kTAP = 68u;               // kTKT (64) + 4 shorts = 136 B (0 bank conflicts)
    constexpr uint32_t kMT = 4u;
    constexpr uint32_t kNW = 2u;
    constexpr uint32_t kKST = 4u;                // 64 / 16 = 4 K-steps per slice

    const uint32_t t0 = blockIdx.x * kRT;
    const uint32_t k_blk = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (t0 >= t_total || k_blk >= ks) return;

    const uint32_t t_cnt = min(kRT, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;

    const uint32_t kc = hn / ks;
    const uint32_t ka = __builtin_amdgcn_readfirstlane(k_blk * kc);
    const uint32_t n_stream = __builtin_amdgcn_readfirstlane(hn / hc);
    const uint32_t n_slices = kc >> 6;           // kc / 64
    const uint32_t k_steps_total = hn >> 4;
    const uint32_t k_step_start = ka >> 4;
    const uint32_t n_nt = lr >> 4;

    const bool do_inj = (w_inj != nullptr) && (hc > 0u) && (ks > 1u || out_inj != nullptr);

    __shared__ __align__(16) uint16_t sN[2u * kRT * kTAP];     // 17,408 B
    __shared__ __align__(16) uint16_t sInjW[2u * 4u * kTAP];   //  1,088 B
    __shared__ __align__(16) float sSc[kRT][4u];               //  1,024 B (total 19,520 B)

    if (tid < kRT) {
        const uint32_t rt = min(t0 + tid, t_total - 1u);
        *reinterpret_cast<float4*>(&sSc[tid][0]) =
            *reinterpret_cast<const float4*>(norm_scales_f32 + static_cast<uint64_t>(rt) * 4u);
    }

    // Coalesced res_bf16 & norm_w staging pointers (2 uint4 loads/thread + 1 shared norm_w load).
    const uint32_t nr = tid >> 3;                // 0..31
    const uint32_t ncol8 = (tid & 7u) * 8u;      // 0, 8, ..., 56
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 32u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        res_bf16 + static_cast<uint64_t>(tok_lo) * hn + ka + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        res_bf16 + static_cast<uint64_t>(tok_hi) * hn + ka + ncol8;
    const uint32_t dst_n_off_lo = nr * kTAP + ncol8;

    // w_inj staging pointers for tid < 32 (4 rows x 64 bf16 = 512 B per slice).
    // Note: for tid < 32, ir == nr and icol8 == ncol8, so dst_inj_off == dst_n_off_lo.
    const uint32_t hc_clamped = min(hc, 4u);
    const uint16_t* __restrict__ inj_ptr =
        (do_inj && tid < 32u)
            ? (w_inj + static_cast<uint64_t>(min(nr, hc_clamped - 1u)) * hn + ka + ncol8)
            : nullptr;

    // Wave ownership: wave w owns n-tiles nt[0] = w, nt[1] = w + 8 across all 4 m-tiles.
    const uint32_t nt[kNW] = { wave, wave + 8u };
    const bool live[kNW] = { nt[0] < n_nt, nt[1] < n_nt };
    const uint4* __restrict__ bp0 = live[0]
        ? (w_down_plane_bf16
           + (static_cast<uint64_t>(nt[0]) * k_steps_total + k_step_start) * 32u + lane)
        : nullptr;
    const uint32_t bp1_stride_u4 = __builtin_amdgcn_readfirstlane(8u * k_steps_total * 32u);

    // Preload slice 0 + w_down fragments rb[0..3][0..1].
    uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
    uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
    uint4 inj_wv = (do_inj && tid < 32u)
        ? *reinterpret_cast<const uint4*>(inj_ptr)
        : make_uint4(0u, 0u, 0u, 0u);

    uint4 rb[kKST][kNW];
    #pragma unroll
    for (uint32_t ks_i = 0u; ks_i < kKST; ++ks_i) {
        rb[ks_i][0] = live[0] ? bp0[ks_i * 32u] : make_uint4(0u, 0u, 0u, 0u);
        rb[ks_i][1] = live[1] ? bp0[ks_i * 32u + bp1_stride_u4] : make_uint4(0u, 0u, 0u, 0u);
    }

    // Ensure sSc[0..63][0..3] written by tid < 64 is visible to all 8 waves before staging slice 0.
    ferrite_w81_lds_barrier();

    {
        const uint4 nw0 = *reinterpret_cast<const uint4*>(norm_w + ka + ncol8);
        const uint32_t b0 = __builtin_amdgcn_readfirstlane(ka / n_stream);
        ferrite_w87_stage_norm_pair(
            sN + dst_n_off_lo, sN + dst_n_off_lo + 32u * kTAP,
            nv0, nv1, nw0, sSc[nr][b0], sSc[nr + 32u][b0], wadd);
    }
    if (do_inj && tid < 32u) {
        ferrite_w85_lds_store_u4_as_u2(sInjW + dst_n_off_lo, inj_wv);
    }
    ferrite_w81_lds_barrier();

    ferrite_w51_f32v acc[kMT][kNW];
    #pragma unroll
    for (uint32_t m = 0u; m < kMT; ++m) {
        #pragma unroll
        for (uint32_t i = 0u; i < kNW; ++i) {
            acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    ferrite_w51_f32v acc_inj = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t inj_c = min(c, hc_clamped - 1u);
    const bool wave_do_inj = do_inj && (wave < 4u);

    #pragma unroll 1
    for (uint32_t s = 0u; s < n_slices; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t sn = (s + 1u < n_slices) ? (s + 1u) : s;
        const uint32_t sn_off = sn * 64u;

        nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + sn_off);
        nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + sn_off);
        if (do_inj && tid < 32u) {
            inj_wv = *reinterpret_cast<const uint4*>(inj_ptr + sn_off);
        }

        const uint16_t* const sN_cur = sN + cur * (kRT * kTAP);
        const uint16_t* const sInj_base = sInjW + cur * (4u * kTAP) + inj_c * kTAP + h * 8u;

        #pragma unroll
        for (uint32_t ks_i = 0u; ks_i < kKST; ++ks_i) {
            ferrite_w51_bf16v nf[kMT];
            #pragma unroll
            for (uint32_t m = 0u; m < kMT; ++m) {
                const uint4 nv_m = ferrite_w85_lds_load_u4_as_u2(
                    sN_cur + (m * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                nf[m] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kNW; ++i) {
                if (live[i]) {
                    const ferrite_w51_bf16v wf = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[ks_i][i]);
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMT; ++m) {
                        acc[m][i] = ferrite_w51_bf16_step(wf, nf[m], acc[m][i]);
                    }
                    rb[ks_i][i] = (i == 0u)
                        ? bp0[(sn * kKST + ks_i) * 32u]
                        : bp0[(sn * kKST + ks_i) * 32u + bp1_stride_u4];
                }
            }
            if (wave_do_inj) {
                const uint4 wv_k = ferrite_w85_lds_load_u4_as_u2(sInj_base + ks_i * 16u);
                const ferrite_w51_bf16v wf_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                const ferrite_w51_bf16v nf_inj =
                    (wave == 0u) ? nf[0] :
                    (wave == 1u) ? nf[1] :
                    (wave == 2u) ? nf[2] : nf[3];
                acc_inj = ferrite_w51_bf16_step(wf_inj, nf_inj, acc_inj);
            }
        }

        if (s + 1u < n_slices) {
            const uint32_t k_off_sn = __builtin_amdgcn_readfirstlane(ka + sn_off);
            const uint4 nw_sn = *reinterpret_cast<const uint4*>(norm_w + k_off_sn + ncol8);
            const uint32_t bn = __builtin_amdgcn_readfirstlane(k_off_sn / n_stream);
            ferrite_w87_stage_norm_pair(
                sN + nxt * (kRT * kTAP) + dst_n_off_lo,
                sN + nxt * (kRT * kTAP) + dst_n_off_lo + 32u * kTAP,
                nv0, nv1, nw_sn, sSc[nr][bn], sSc[nr + 32u][bn], wadd);
            if (do_inj && wave == 0u) {
                ferrite_w85_lds_store_u4_as_u2(sInjW + nxt * (4u * kTAP) + dst_n_off_lo, inj_wv);
            }
            ferrite_w81_lds_barrier();
        }
    }

    const uint64_t part_stride = static_cast<uint64_t>(k_blk) * t_total * (lr + 4u);
    #pragma unroll
    for (uint32_t i = 0u; i < kNW; ++i) {
        const uint32_t out_col = nt[i] * 16u + h * 8u;
        if (!live[i] || out_col >= lr) continue;
        #pragma unroll
        for (uint32_t m = 0u; m < kMT; ++m) {
            const uint32_t tc = m * 16u + c;
            if (tc >= t_cnt) continue;
            const uint64_t t_idx = t0 + tc;
            if (ks > 1u) {
                const uint64_t p_off = part_stride + t_idx * (lr + 4u) + out_col;
                *reinterpret_cast<float4*>(out_part_f32 + p_off) = float4{
                    acc[m][i][0], acc[m][i][1], acc[m][i][2], acc[m][i][3]
                };
                *reinterpret_cast<float4*>(out_part_f32 + p_off + 4u) = float4{
                    acc[m][i][4], acc[m][i][5], acc[m][i][6], acc[m][i][7]
                };
            } else {
                const uint64_t z_off = t_idx * lr + out_col;
                *reinterpret_cast<float4*>(out_z + z_off) = float4{
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][0] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][1] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][2] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][3] * inv_hc))
                };
                *reinterpret_cast<float4*>(out_z + z_off + 4u) = float4{
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][4] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][5] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][6] * inv_hc)),
                    ferrite_bf16_round(ferrite_silu_f32(acc[m][i][7] * inv_hc))
                };
            }
        }
    }

    if (wave_do_inj && h == 0u) {
        const uint32_t tc_inj = wave * 16u + c;
        if (tc_inj < t_cnt) {
            const uint64_t t_idx = t0 + tc_inj;
            if (ks > 1u) {
                const uint64_t p_inj = part_stride + t_idx * (lr + 4u) + lr;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < hc) {
                        out_part_f32[p_inj + r] = acc_inj[r];
                    }
                }
            } else {
                const uint64_t inj_off = t_idx * hc;
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < hc) {
                        out_inj[inj_off + r] = 2.0f * ferrite_sigmoid_f32(acc_inj[r] * inv_hc);
                    }
                }
            }
        }
    }
}

// 3. Scale-consuming fused PF4 up-mix + FWHT-128 + symmetric i8 quant:
//    Grid: (n / 128, ceil(t_total / 32), 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm(
    const uint16_t* __restrict__ res_bf16,        // [T, 4, 2048]
    const float* __restrict__ norm_scales_f32,    // [T, 4]
    const uint16_t* __restrict__ norm_w,          // [8192] bf16
    const float* __restrict__ z,                  // [T, 256]
    const uint4* __restrict__ w_up_udec_bf16,     // [n/16, 4, lr/16, 32]
    uint16_t* __restrict__ out_x,                 // [T, 2048] bf16
    int8_t* __restrict__ out_i8,                  // [T, 2048] i8
    float* __restrict__ out_scales,               // [T, 16] f32
    float wadd,                                   // 1.0f
    float inv_hc,
    int do_fwht,
    uint32_t n,                                   // 2048
    uint32_t hn,                                  // 8192
    uint32_t lr,                                  // 256
    uint32_t t_total
) {
    constexpr uint32_t kHC = 4u;
    constexpr uint32_t kRT = 32u;
    constexpr uint32_t kMW = 2u;
    constexpr uint32_t kKT = 32u;
    constexpr uint32_t kAP = 36u;                // 72 B/row = 8-B aligned, 0 bank conflicts
    constexpr uint32_t kXStride = 132u;          // 264 B/row = 8-B aligned, 0 bank conflicts

    const uint32_t g = blockIdx.x;
    const uint32_t i0 = g * 128u;
    const uint32_t t0 = ferrite_block_y() * kRT;
    if (t0 >= t_total || i0 >= n) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t ic0 = i0 + wave * 16u;

    const uint32_t half = lane >> 4;             // 0..1
    const uint32_t cg = (lane >> 3) & 1u;        // 0..1
    const uint32_t vj = lane & 7u;               // 0..7
    const uint32_t nn = lane & 15u;              // 0..15
    const uint32_t c = nn;
    const uint32_t h = half;

    __shared__ __align__(16) union {
        uint16_t sZ[2u][kRT * kAP];              // 4,608 B
        uint16_t sX[kRT * kXStride];             // 8,448 B
    } u_s;
    __shared__ __align__(16) float sS[kRT * kHC]; // 512 B (total 8,960 B)

    if (tid < kRT) {
        const uint32_t rt = min(t0 + tid, t_total - 1u);
        *reinterpret_cast<float4*>(sS + tid * 4u) =
            *reinterpret_cast<const float4*>(norm_scales_f32 + static_cast<uint64_t>(rt) * 4u);
    }

    // Preload res_bf16 via coalesced global_load_tr_b128 before K loop (2 m-tiles x 4 streams).
    uint4 pn[kMW * kHC];
    #pragma unroll
    for (uint32_t mi = 0u; mi < kMW; ++mi) {
        uint32_t r = t0 + mi * 16u + 8u * half + vj;
        if (r >= t_total) r = t_total - 1u;
        const uint64_t r_base = static_cast<uint64_t>(r) * hn + ic0 + 8u * cg;
        #pragma unroll
        for (uint32_t strm = 0u; strm < kHC; ++strm) {
            pn[mi * kHC + strm] = ferrite_w84_load_tr_b128(
                res_bf16 + r_base + static_cast<uint64_t>(strm) * n);
        }
    }

    // Preload the 4 scalar norm weights for this lane's output column (ic0 + nn).
    const uint32_t col = ic0 + nn;
    float wv[kHC];
    #pragma unroll
    for (uint32_t strm = 0u; strm < kHC; ++strm) {
        wv[strm] = ferrite_bf16_to_f32(norm_w[static_cast<uint64_t>(strm) * n + col]) + wadd;
    }

    // Stream w_up_udec_bf16 directly into WMMA B-fragments (ZERO sB LDS).
    const uint32_t ksu = lr >> 4;
    const uint32_t chb = ic0 >> 4;
    const uint4* __restrict__ up_w[kHC];
    #pragma unroll
    for (uint32_t strm = 0u; strm < kHC; ++strm) {
        up_w[strm] = w_up_udec_bf16
            + ((static_cast<uint64_t>(chb) * kHC + strm) * ksu) * 32u + lane;
    }

    uint4 rb[2u][kHC];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        #pragma unroll
        for (uint32_t strm = 0u; strm < kHC; ++strm) {
            rb[ks][strm] = (ks * 16u < lr) ? up_w[strm][ks * 32u] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // Double-buffered z staging: 32 rows x 32 floats = 256 float4s (1 float4/thread).
    const uint32_t tr = tid >> 3;                // 0..31
    const uint32_t k4a = (tid & 7u) * 4u;        // 0, 4, ..., 28
    const uint32_t r_z = min(t0 + tr, t_total - 1u);
    const float* __restrict__ z_ptr = z + static_cast<uint64_t>(r_z) * lr + k4a;

    float4 zv = (k4a + 4u <= lr) ? *reinterpret_cast<const float4*>(z_ptr)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    ferrite_w51_f32v acc[kMW * kHC];
    #pragma unroll
    for (uint32_t i = 0u; i < kMW * kHC; ++i) {
        acc[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t nsl = (lr + kKT - 1u) / kKT;
    #pragma unroll 1
    for (uint32_t t = 0u; t < nsl; ++t) {
        const uint32_t cur_b = t & 1u;
        const uint32_t tn = (t + 1u < nsl) ? (t + 1u) : t;

        uint2 zp;
        zp.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
        zp.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
        *reinterpret_cast<uint2*>(u_s.sZ[cur_b] + tr * kAP + k4a) = zp;
        ferrite_w81_lds_barrier();

        if (t + 1u < nsl) {
            const uint32_t kn = tn * kKT;
            zv = (kn + k4a + 4u <= lr) ? *reinterpret_cast<const float4*>(z_ptr + kn)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint4 av0 = ferrite_w85_lds_load_u4_as_u2(
                u_s.sZ[cur_b] + (0u + c) * kAP + ks * 16u + h * 8u);
            const uint4 av1 = ferrite_w85_lds_load_u4_as_u2(
                u_s.sZ[cur_b] + (16u + c) * kAP + ks * 16u + h * 8u);
            const ferrite_w51_bf16v af0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&av0);
            const ferrite_w51_bf16v af1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&av1);
            #pragma unroll
            for (uint32_t strm = 0u; strm < kHC; ++strm) {
                const ferrite_w51_bf16v bf = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[ks][strm]);
                acc[0u * kHC + strm] = ferrite_w51_bf16_step(af0, bf, acc[0u * kHC + strm]);
                acc[1u * kHC + strm] = ferrite_w51_bf16_step(af1, bf, acc[1u * kHC + strm]);
                if (t + 1u < nsl) {
                    rb[ks][strm] = up_w[strm][(tn * 2u + ks) * 32u];
                }
            }
        }
    }

    ferrite_w81_lds_barrier(); // All waves finished reading u_s.sZ before reusing LDS as u_s.sX.

    auto emit_epilogue_to_lds = [&](
        uint32_t rl,
        float a0, float a1, float a2, float a3,
        uint16_t n0, uint16_t n1, uint16_t n2, uint16_t n3
    ) {
        const float d0 = 1.0f + __expf(-a0);
        const float d1 = 1.0f + __expf(-a1);
        const float d2 = 1.0f + __expf(-a2);
        const float d3 = 1.0f + __expf(-a3);
        float q0 = __builtin_amdgcn_rcpf(d0);
        float q1 = __builtin_amdgcn_rcpf(d1);
        float q2 = __builtin_amdgcn_rcpf(d2);
        float q3 = __builtin_amdgcn_rcpf(d3);
        const uint32_t t0_d = (__float_as_uint(q0) - 0x7fffu) & 0xffffu;
        const uint32_t t1_d = (__float_as_uint(q1) - 0x7fffu) & 0xffffu;
        const uint32_t t2_d = (__float_as_uint(q2) - 0x7fffu) & 0xffffu;
        const uint32_t t3_d = (__float_as_uint(q3) - 0x7fffu) & 0xffffu;
        const uint32_t tie = min(min(t0_d, t1_d), min(t2_d, t3_d));
        const float dsum = d0 + d1 + d2 + d3;
        if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < 0x1p120f))) {
            q0 = 1.0f / d0;
            q1 = 1.0f / d1;
            q2 = 1.0f / d2;
            q3 = 1.0f / d3;
        }
        const float4 sc4 = *reinterpret_cast<const float4*>(sS + rl * 4u);
        const float nv0 = ferrite_bf16_round(ferrite_bf16_to_f32(n0) * sc4.x * wv[0]);
        const float nv1 = ferrite_bf16_round(ferrite_bf16_to_f32(n1) * sc4.y * wv[1]);
        const float nv2 = ferrite_bf16_round(ferrite_bf16_to_f32(n2) * sc4.z * wv[2]);
        const float nv3 = ferrite_bf16_round(ferrite_bf16_to_f32(n3) * sc4.w * wv[3]);
        float sum = 0.0f;
        sum = fmaf(ferrite_bf16_round(q0), nv0, sum);
        sum = fmaf(ferrite_bf16_round(q1), nv1, sum);
        sum = fmaf(ferrite_bf16_round(q2), nv2, sum);
        sum = fmaf(ferrite_bf16_round(q3), nv3, sum);
        u_s.sX[rl * kXStride + wave * 16u + nn] = ferrite_f32_to_bf16(sum * inv_hc);
    };

    #pragma unroll
    for (uint32_t mi = 0u; mi < kMW; ++mi) {
        const uint32_t rl0 = mi * 16u + 8u * half;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t w0 = (q == 0u) ? pn[mi * kHC + 0u].x
                              : (q == 1u) ? pn[mi * kHC + 0u].y
                              : (q == 2u) ? pn[mi * kHC + 0u].z : pn[mi * kHC + 0u].w;
            const uint32_t w1 = (q == 0u) ? pn[mi * kHC + 1u].x
                              : (q == 1u) ? pn[mi * kHC + 1u].y
                              : (q == 2u) ? pn[mi * kHC + 1u].z : pn[mi * kHC + 1u].w;
            const uint32_t w2 = (q == 0u) ? pn[mi * kHC + 2u].x
                              : (q == 1u) ? pn[mi * kHC + 2u].y
                              : (q == 2u) ? pn[mi * kHC + 2u].z : pn[mi * kHC + 2u].w;
            const uint32_t w3 = (q == 0u) ? pn[mi * kHC + 3u].x
                              : (q == 1u) ? pn[mi * kHC + 3u].y
                              : (q == 2u) ? pn[mi * kHC + 3u].z : pn[mi * kHC + 3u].w;
            emit_epilogue_to_lds(
                rl0 + 2u * q,
                acc[mi * kHC + 0u][2u * q], acc[mi * kHC + 1u][2u * q],
                acc[mi * kHC + 2u][2u * q], acc[mi * kHC + 3u][2u * q],
                static_cast<uint16_t>(w0 & 0xFFFFu),
                static_cast<uint16_t>(w1 & 0xFFFFu),
                static_cast<uint16_t>(w2 & 0xFFFFu),
                static_cast<uint16_t>(w3 & 0xFFFFu));
            emit_epilogue_to_lds(
                rl0 + 2u * q + 1u,
                acc[mi * kHC + 0u][2u * q + 1u], acc[mi * kHC + 1u][2u * q + 1u],
                acc[mi * kHC + 2u][2u * q + 1u], acc[mi * kHC + 3u][2u * q + 1u],
                static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 >> 16),
                static_cast<uint16_t>(w2 >> 16),
                static_cast<uint16_t>(w3 >> 16));
        }
    }
    ferrite_w81_lds_barrier();

    // Coalesced uint2 out_x store + fused FWHT-128 & i8 quant directly from LDS (4 rows/wave).
    const uint32_t ngrp = n >> 7;
    #pragma unroll
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        const uint32_t rl = wave + rk * 8u;
        const uint32_t r = t0 + rl;
        if (r >= t_total) continue;

        const uint2 xv = *reinterpret_cast<const uint2*>(u_s.sX + rl * kXStride + lane * 4u);
        if (out_x != nullptr) {
            *reinterpret_cast<uint2*>(out_x + static_cast<uint64_t>(r) * n + i0 + lane * 4u) = xv;
        }
        if (out_i8 != nullptr && out_scales != nullptr) {
            float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
            float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
            float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
            float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
            if (do_fwht != 0) {
                ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
            }
            const float amax = ferrite_w63c_wave32_reduce_max(
                fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)), fmaxf(fabsf(xf2), fabsf(xf3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float scale = amax_safe / 127.0f;
            const float inv_s = 127.0f / amax_safe;
            const int32_t q0 = __float2int_rn(xf0 * inv_s);
            const int32_t q1 = __float2int_rn(xf1 * inv_s);
            const int32_t q2 = __float2int_rn(xf2 * inv_s);
            const int32_t q3 = __float2int_rn(xf3 * inv_s);
            const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                                  | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                                  | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                                  | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            *reinterpret_cast<uint32_t*>(
                out_i8 + static_cast<uint64_t>(r) * n + i0 + lane * 4u) = packed;
            if (lane == 0u) {
                out_scales[static_cast<uint64_t>(r) * ngrp + g] = scale;
            }
        }
    }
}

// ===========================================================================
// Wave 88 — Folded-Norm HC Prefill Kernels:
//   1. `ferrite_w88_hc_pf2_prep_fp8_norm`        — pre-decodes w_down (fragment order)
//                                              folded with (norm_w + wadd), w_up
//                                              (unchanged vs w85), and w_inj folded
//                                              with (norm_w + wadd).
//   2. `ferrite_w88_hc_down_inj_pf2_bal_folded`  — streams raw res_bf16 directly into
//                                              LDS sN (ZERO norm_w loads, ZERO sSc
//                                              in K-loop, ZERO norm ALU in K-loop)
//                                              and multiplies WMMA accumulators ONCE
//                                              by norm_scales_f32[t, s] at epilogue
//                                              (requires k_splits % hc == 0 so each
//                                              split lies inside one stream s).
// ===========================================================================

__device__ __forceinline__ uint4 ferrite_w88_e4m3x8_scaled_norm_to_bf16(
    uint2 cv,
    float sc,
    uint4 nw,
    float wadd
) {
    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w >> 16)) + wadd;
    const float f0 = (__builtin_amdgcn_cvt_f32_fp8(cv.x, 0) * sc) * g0;
    const float f1 = (__builtin_amdgcn_cvt_f32_fp8(cv.x, 1) * sc) * g1;
    const float f2 = (__builtin_amdgcn_cvt_f32_fp8(cv.x, 2) * sc) * g2;
    const float f3 = (__builtin_amdgcn_cvt_f32_fp8(cv.x, 3) * sc) * g3;
    const float f4 = (__builtin_amdgcn_cvt_f32_fp8(cv.y, 0) * sc) * g4;
    const float f5 = (__builtin_amdgcn_cvt_f32_fp8(cv.y, 1) * sc) * g5;
    const float f6 = (__builtin_amdgcn_cvt_f32_fp8(cv.y, 2) * sc) * g6;
    const float f7 = (__builtin_amdgcn_cvt_f32_fp8(cv.y, 3) * sc) * g7;
    uint4 pk;
    pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(f0))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f1)) << 16);
    pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(f2))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f3)) << 16);
    pk.z = static_cast<uint32_t>(ferrite_f32_to_bf16(f4))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f5)) << 16);
    pk.w = static_cast<uint32_t>(ferrite_f32_to_bf16(f6))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(f7)) << 16);
    return pk;
}

__device__ __forceinline__ uint4 ferrite_w88_bf16x8_mul_norm(uint4 wv, uint4 nw, float wadd) {
    uint4 pk;
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.x >> 16)) + wadd;
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
        pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(w0 * g0))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(w1 * g1)) << 16);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.y >> 16)) + wadd;
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
        pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(w0 * g0))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(w1 * g1)) << 16);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.z >> 16)) + wadd;
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16));
        pk.z = static_cast<uint32_t>(ferrite_f32_to_bf16(w0 * g0))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(w1 * g1)) << 16);
    }
    {
        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(nw.w >> 16)) + wadd;
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16));
        pk.w = static_cast<uint32_t>(ferrite_f32_to_bf16(w0 * g0))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(w1 * g1)) << 16);
    }
    return pk;
}

// 1. Pre-decode w_down [rank, d_all] FP8 + ws_down [rank, d_all/128] * (norm_w + wadd)
//    -> w_down_bf16_out ([rank/16, d_all/16, 32] uint4 fragment order, 4 MiB),
//    w_up [d_all, rank] FP8 + ws_up [d_all, 4]
//    -> w_up_bf16_out ([n/16, 4, rank/16, 32] uint4 fragment order, 4 MiB, unchanged vs w85),
//    and optional w_inj_in [4, d_all] bf16 * (norm_w + wadd)
//    -> w_inj_bf16_out ([4, d_all] row-major bf16, 64 KiB).
//    Grid: (256, 1, 1), block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w88_hc_pf2_prep_fp8_norm(
    const uint8_t* __restrict__ w_down_fp8,    // [rank, d_all] E4M3 codes (256 x 8192)
    const float* __restrict__ ws_down,         // [rank, d_all / 128] f32 per-128-K scales
    const uint8_t* __restrict__ w_up_fp8,      // [d_all, rank] E4M3 codes (8192 x 256)
    const float* __restrict__ ws_up,           // [d_all, 4] f32 per-(rank/4)-K scales
    const uint16_t* __restrict__ norm_w,       // [d_all] bf16
    float wadd,                                // 1.0f
    const uint16_t* __restrict__ w_inj_in,     // [4, d_all] bf16, nullable (null for output_hc tail)
    uint4* __restrict__ w_down_bf16_out,       // [rank / 16, d_all / 16, 32] fragment-order bf16 (4 MiB)
    uint4* __restrict__ w_up_bf16_out,         // [n / 16, 4, rank / 16, 32] fragment-order bf16 (4 MiB)
    uint16_t* __restrict__ w_inj_bf16_out,     // [4, d_all] row-major bf16 (64 KiB), nullable
    uint32_t d_all,                            // 8192
    uint32_t rank                              // 256
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ __align__(16) union {
        uint4 sP[8u * 33u];                  // 4,224 B for w_down 16x128 tile
        uint16_t s_dec[8u][16u][36u];        // 9,216 B for w_up 16x32 wave-private tiles
    } u_lds;

    // Part A: w_down * (norm_w + wadd) -> w_down_bf16_out (fragment order).
    const uint32_t n_nt = rank >> 4;
    const uint32_t n_g128 = d_all >> 7;
    const uint32_t n_down_tiles = n_nt * n_g128;
    const uint32_t k_steps = d_all >> 4;

    #pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < n_down_tiles; tile += gridDim.x) {
        const uint32_t nt = tile / n_g128;
        const uint32_t g128 = tile - nt * n_g128;
        const uint32_t r = tid >> 4;             // 0..15
        const uint32_t c8 = (tid & 15u) * 8u;    // 0, 8, ..., 120
        const uint32_t row = nt * 16u + r;
        const uint32_t k = g128 * 128u + c8;

        const uint2 cv = *reinterpret_cast<const uint2*>(
            w_down_fp8 + static_cast<uint64_t>(row) * d_all + k);
        const float sc = ws_down[static_cast<uint64_t>(row) * n_g128 + g128];
        const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + k);
        const uint4 pk = ferrite_w88_e4m3x8_scaled_norm_to_bf16(cv, sc, nw, wadd);

        const uint32_t gs = c8 >> 4;             // 0..7 K-step within 128-K group
        const uint32_t h = (c8 >> 3) & 1u;       // 0..1 K-half within 16-K step
        const uint32_t l = (h << 4) | r;         // 0..31 WMMA lane
        u_lds.sP[gs * 33u + l] = pk;
        ferrite_w81_lds_barrier();

        const uint32_t gs_out = tid >> 5;        // 0..7
        const uint32_t l_out = tid & 31u;        // 0..31
        const uint64_t dst_idx =
            (static_cast<uint64_t>(nt) * k_steps + static_cast<uint64_t>(g128) * 8u + gs_out) * 32u
            + l_out;
        w_down_bf16_out[dst_idx] = u_lds.sP[gs_out * 33u + l_out];
        ferrite_w81_lds_barrier();
    }

    // Part B: w_up -> w_up_bf16_out ([n/16, 4, rank/16, 32] uint4 fragment order, unchanged vs w85).
    const uint32_t n = d_all >> 2;
    const uint32_t up_grp = rank >> 2;
    const uint32_t ksu = rank >> 4;
    const uint32_t ks2_cnt = rank >> 5;
    const uint32_t n_chb = n >> 4;
    const uint32_t nu_tiles = n_chb * 4u * ks2_cnt;
    const uint32_t wstep = gridDim.x * 8u;
    const uint32_t row_l = lane >> 1;            // 0..15
    const uint32_t half_l = lane & 1u;           // 0..1
    const uint32_t fl_r = lane & 15u;            // 0..15
    const uint32_t fl_h = lane >> 4;             // 0..1

    #pragma unroll 1
    for (uint32_t w_tile = blockIdx.x * 8u + wave; w_tile < nu_tiles; w_tile += wstep) {
        const uint32_t tmp = w_tile / ks2_cnt;
        const uint32_t ks2 = w_tile - tmp * ks2_cnt;
        const uint32_t chb = tmp >> 2;
        const uint32_t strm = tmp & 3u;
        const uint64_t j = static_cast<uint64_t>(strm) * n + chb * 16u + row_l;
        const uint32_t k0 = ks2 * 32u + half_l * 16u;

        const uint4 q0 = *reinterpret_cast<const uint4*>(
            w_up_fp8 + j * rank + k0);
        const float sc = ws_up[j * 4u + (k0 / up_grp)];
        const uint4 pk0 = ferrite_w84_e4m3x8_scaled_to_bf16(make_uint2(q0.x, q0.y), sc);
        const uint4 pk1 = ferrite_w84_e4m3x8_scaled_to_bf16(make_uint2(q0.z, q0.w), sc);

        uint16_t* const dst = u_lds.s_dec[wave][row_l] + half_l * 16u;
        ferrite_w85_lds_store_u4_as_u2(dst + 0u, pk0);
        ferrite_w85_lds_store_u4_as_u2(dst + 8u, pk1);
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (uint32_t qs = 0u; qs < 2u; ++qs) {
            const uint16_t* const sp = u_lds.s_dec[wave][fl_r] + qs * 16u + fl_h * 8u;
            const uint4 frag_val = ferrite_w85_lds_load_u4_as_u2(sp);
            const uint64_t dst_idx =
                ((static_cast<uint64_t>(chb) * 4u + strm) * ksu + ks2 * 2u + qs) * 32u + lane;
            w_up_bf16_out[dst_idx] = frag_val;
        }
        __builtin_amdgcn_wave_barrier();
    }

    // Part C: w_inj_in * (norm_w + wadd) -> w_inj_bf16_out ([4, d_all] row-major bf16, 64 KiB).
    if (w_inj_in != nullptr && w_inj_bf16_out != nullptr) {
        const uint32_t n_c8_inj = d_all >> 3;
        const uint32_t total_u4 = 4u * n_c8_inj;
        const uint32_t step = gridDim.x * 256u;
        #pragma unroll 1
        for (uint32_t idx = blockIdx.x * 256u + tid; idx < total_u4; idx += step) {
            const uint32_t row = idx / n_c8_inj;
            const uint32_t k = (idx - row * n_c8_inj) * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(
                w_inj_in + static_cast<uint64_t>(row) * d_all + k);
            const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + k);
            *reinterpret_cast<uint4*>(
                w_inj_bf16_out + static_cast<uint64_t>(row) * d_all + k) =
                ferrite_w88_bf16x8_mul_norm(wv, nw, wadd);
        }
    }
}

// 2. Folded-norm balanced PF2 down + inject with K-split (k_splits % hc == 0):
//    Grid: (ceil(t_tokens / 64), k_splits, 1), block: (256, 1, 1).
//    Streams raw res_bf16 directly into LDS sN (kTAP = 68) with ZERO norm_w reads
//    and ZERO K-loop norm ALU; scales FP32 WMMA accumulators ONCE at epilogue by
//    norm_scales_f32[t * hc + stream_s] before writing part_f32 [k_splits, T, rank + 4].
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w88_hc_down_inj_pf2_bal_folded(
    const uint16_t* __restrict__ res_bf16,        // [T, d_all]
    const float* __restrict__ norm_scales_f32,    // [T, 4]
    const uint4* __restrict__ w_down_bf16,        // [rank/16, d_all/16, 32] folded with (norm_w + wadd)
    const uint16_t* __restrict__ w_inj_bf16,      // [4, d_all] folded with (norm_w + wadd), nullable
    float* __restrict__ part_f32,                 // [k_splits, T, rank + 4]
    uint32_t d_all,                               // 8192
    uint32_t rank,                                // 256
    uint32_t hc,                                  // 4
    uint32_t t_tokens,
    uint32_t k_splits                             // must be 4 (or multiple of hc)
) {
    constexpr uint32_t kRT = 64u;
    constexpr uint32_t kTAP = 68u;
    constexpr uint32_t kMT = 4u;
    constexpr uint32_t kNW = 2u;
    constexpr uint32_t kKST = 4u;

    const uint32_t t0 = __builtin_amdgcn_readfirstlane(blockIdx.x * kRT);
    const uint32_t k_blk = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (t0 >= t_tokens || k_blk >= k_splits || k_splits == 0u || hc == 0u) return;

    const uint32_t t_cnt = __builtin_amdgcn_readfirstlane(min(kRT, t_tokens - t0));
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;

    const uint32_t d_stream = __builtin_amdgcn_readfirstlane(d_all / hc);
    const uint32_t kc = __builtin_amdgcn_readfirstlane(d_all / k_splits);
    const uint32_t ka = __builtin_amdgcn_readfirstlane(k_blk * kc);
    const uint32_t stream_s = __builtin_amdgcn_readfirstlane(ka / d_stream);
    const uint32_t n_slices = __builtin_amdgcn_readfirstlane(kc >> 6);
    const uint32_t k_steps_total = __builtin_amdgcn_readfirstlane(d_all >> 4);
    const uint32_t k_step_start = __builtin_amdgcn_readfirstlane(ka >> 4);
    const uint32_t n_nt = __builtin_amdgcn_readfirstlane(rank >> 4);

    const bool do_inj = (w_inj_bf16 != nullptr);

    __shared__ __align__(16) uint16_t sN[2u * kRT * kTAP];     // 17,408 B
    __shared__ __align__(16) uint16_t sInjW[2u * 4u * kTAP];   //  1,088 B
    __shared__ __align__(16) float sSc[kRT];                   //    256 B (total 18,752 B)

    if (tid < t_cnt) {
        sSc[tid] = norm_scales_f32[static_cast<uint64_t>(t0 + tid) * hc + stream_s];
    }

    // Coalesced res_bf16 staging pointers (2 uint4 loads/thread = 8 KiB per 64-K slice).
    const uint32_t nr = tid >> 3;                // 0..31
    const uint32_t ncol8 = (tid & 7u) * 8u;      // 0, 8, ..., 56
    const uint32_t tok_lo = t0 + min(nr, t_cnt - 1u);
    const uint32_t tok_hi = t0 + min(nr + 32u, t_cnt - 1u);
    const uint16_t* __restrict__ n_ptr_lo =
        res_bf16 + static_cast<uint64_t>(tok_lo) * d_all + ka + ncol8;
    const uint16_t* __restrict__ n_ptr_hi =
        res_bf16 + static_cast<uint64_t>(tok_hi) * d_all + ka + ncol8;
    const uint32_t dst_n_off_lo = nr * kTAP + ncol8;

    // w_inj staging pointers for tid < 32 (4 rows x 64 bf16 = 512 B per slice).
    const uint32_t hc_clamped = __builtin_amdgcn_readfirstlane(min(hc, 4u));
    const uint16_t* __restrict__ inj_ptr =
        (do_inj && tid < 32u)
            ? (w_inj_bf16 + static_cast<uint64_t>(min(nr, hc_clamped - 1u)) * d_all + ka + ncol8)
            : nullptr;

    // Wave ownership: wave w owns n-tiles nt[0] = w, nt[1] = w + 8 across all 4 m-tiles.
    const uint32_t nt[kNW] = { wave, wave + 8u };
    const bool live[kNW] = { nt[0] < n_nt, nt[1] < n_nt };
    const uint4* __restrict__ bp0 = live[0]
        ? (w_down_bf16 + (static_cast<uint64_t>(nt[0]) * k_steps_total + k_step_start) * 32u + lane)
        : nullptr;
    const uint32_t bp1_stride_u4 = __builtin_amdgcn_readfirstlane(8u * k_steps_total * 32u);

    // Preload slice 0 into LDS[0] + first w_down K-step fragment rb[0][0..1].
    {
        const uint4 nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo);
        const uint4 nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi);
        ferrite_w85_lds_store_u4_as_u2(sN + dst_n_off_lo, nv0);
        ferrite_w85_lds_store_u4_as_u2(sN + dst_n_off_lo + 32u * kTAP, nv1);
        if (do_inj && tid < 32u) {
            const uint4 inj_wv = *reinterpret_cast<const uint4*>(inj_ptr);
            ferrite_w85_lds_store_u4_as_u2(sInjW + dst_n_off_lo, inj_wv);
        }
    }

    uint4 rb[2u][kNW];
    rb[0][0] = live[0] ? bp0[0u] : make_uint4(0u, 0u, 0u, 0u);
    rb[0][1] = live[1] ? bp0[bp1_stride_u4] : make_uint4(0u, 0u, 0u, 0u);

    ferrite_w81_lds_barrier();

    ferrite_w51_f32v acc[kMT][kNW];
    #pragma unroll
    for (uint32_t m = 0u; m < kMT; ++m) {
        #pragma unroll
        for (uint32_t i = 0u; i < kNW; ++i) {
            acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    ferrite_w51_f32v acc_inj = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t inj_c = min(c, hc_clamped - 1u);
    const bool wave_do_inj = do_inj && (wave < 4u);

    #pragma unroll 1
    for (uint32_t s = 0u; s < n_slices; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (s + 1u < n_slices);
        const uint32_t sn = __builtin_amdgcn_readfirstlane(has_next ? (s + 1u) : s);
        const uint32_t sn_off = __builtin_amdgcn_readfirstlane(sn * 64u);

        const uint16_t* const sN_cur = sN + cur * (kRT * kTAP);
        const uint16_t* const sInj_base = sInjW + cur * (4u * kTAP) + inj_c * kTAP + h * 8u;

        #pragma unroll
        for (uint32_t ks_i = 0u; ks_i < kKST; ++ks_i) {
            const uint32_t cur_k = ks_i & 1u;
            const uint32_t nxt_k = cur_k ^ 1u;

            if (ks_i + 1u < kKST) {
                const uint32_t k_next = __builtin_amdgcn_readfirstlane((s * kKST + ks_i + 1u) * 32u);
                rb[nxt_k][0] = live[0] ? bp0[k_next] : make_uint4(0u, 0u, 0u, 0u);
                rb[nxt_k][1] = live[1] ? bp0[k_next + bp1_stride_u4] : make_uint4(0u, 0u, 0u, 0u);
            }

            const ferrite_w51_bf16v wf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[cur_k][0]);
            const ferrite_w51_bf16v wf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&rb[cur_k][1]);

            if (ks_i < 3u) {
                ferrite_w51_bf16v nf[2u];
                {
                    const uint4 nv_m0 = ferrite_w85_lds_load_u4_as_u2(
                        sN_cur + (0u * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                    nf[0] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m0);
                    const uint4 nv_m1 = ferrite_w85_lds_load_u4_as_u2(
                        sN_cur + (1u * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                    nf[1] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m1);
                }

                ferrite_w51_bf16v wf_inj{};
                if (wave_do_inj) {
                    const uint4 wv_k = ferrite_w85_lds_load_u4_as_u2(sInj_base + ks_i * 16u);
                    wf_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                }

                // m = 0
                if (live[0]) acc[0][0] = ferrite_w51_bf16_step(wf0, nf[0], acc[0][0]);
                if (live[1]) acc[0][1] = ferrite_w51_bf16_step(wf1, nf[0], acc[0][1]);
                if (wave_do_inj && wave == 0u) acc_inj = ferrite_w51_bf16_step(wf_inj, nf[0], acc_inj);
                {
                    const uint4 nv_m2 = ferrite_w85_lds_load_u4_as_u2(
                        sN_cur + (2u * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                    nf[0] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m2);
                }

                // m = 1
                if (live[0]) acc[1][0] = ferrite_w51_bf16_step(wf0, nf[1], acc[1][0]);
                if (live[1]) acc[1][1] = ferrite_w51_bf16_step(wf1, nf[1], acc[1][1]);
                if (wave_do_inj && wave == 1u) acc_inj = ferrite_w51_bf16_step(wf_inj, nf[1], acc_inj);
                {
                    const uint4 nv_m3 = ferrite_w85_lds_load_u4_as_u2(
                        sN_cur + (3u * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                    nf[1] = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m3);
                }

                // m = 2
                if (live[0]) acc[2][0] = ferrite_w51_bf16_step(wf0, nf[0], acc[2][0]);
                if (live[1]) acc[2][1] = ferrite_w51_bf16_step(wf1, nf[0], acc[2][1]);
                if (wave_do_inj && wave == 2u) acc_inj = ferrite_w51_bf16_step(wf_inj, nf[0], acc_inj);

                // m = 3
                if (live[0]) acc[3][0] = ferrite_w51_bf16_step(wf0, nf[1], acc[3][0]);
                if (live[1]) acc[3][1] = ferrite_w51_bf16_step(wf1, nf[1], acc[3][1]);
                if (wave_do_inj && wave == 3u) acc_inj = ferrite_w51_bf16_step(wf_inj, nf[1], acc_inj);
            } else {
                uint4 next_nv0, next_nv1;
                if (has_next) {
                    next_nv0 = *reinterpret_cast<const uint4*>(n_ptr_lo + sn_off);
                    next_nv1 = *reinterpret_cast<const uint4*>(n_ptr_hi + sn_off);
                }

                ferrite_w51_bf16v wf_inj{};
                if (wave_do_inj) {
                    const uint4 wv_k = ferrite_w85_lds_load_u4_as_u2(sInj_base + ks_i * 16u);
                    wf_inj = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv_k);
                }

                #pragma unroll
                for (uint32_t m = 0u; m < kMT; ++m) {
                    const uint4 nv_m = ferrite_w85_lds_load_u4_as_u2(
                        sN_cur + (m * 16u + c) * kTAP + ks_i * 16u + h * 8u);
                    const ferrite_w51_bf16v nf_m = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv_m);
                    if (live[0]) acc[m][0] = ferrite_w51_bf16_step(wf0, nf_m, acc[m][0]);
                    if (live[1]) acc[m][1] = ferrite_w51_bf16_step(wf1, nf_m, acc[m][1]);
                    if (wave_do_inj && wave == m) acc_inj = ferrite_w51_bf16_step(wf_inj, nf_m, acc_inj);
                }

                if (has_next) {
                    const uint32_t k_next = __builtin_amdgcn_readfirstlane((sn * kKST) * 32u);
                    rb[nxt_k][0] = live[0] ? bp0[k_next] : make_uint4(0u, 0u, 0u, 0u);
                    rb[nxt_k][1] = live[1] ? bp0[k_next + bp1_stride_u4] : make_uint4(0u, 0u, 0u, 0u);
                    ferrite_w85_lds_store_u4_as_u2(sN + nxt * (kRT * kTAP) + dst_n_off_lo, next_nv0);
                    ferrite_w85_lds_store_u4_as_u2(sN + nxt * (kRT * kTAP) + dst_n_off_lo + 32u * kTAP, next_nv1);
                    if (do_inj && tid < 32u) {
                        const uint4 next_inj_wv = *reinterpret_cast<const uint4*>(inj_ptr + sn_off);
                        ferrite_w85_lds_store_u4_as_u2(sInjW + nxt * (4u * kTAP) + dst_n_off_lo, next_inj_wv);
                    }
                    ferrite_w81_lds_barrier();
                }
            }
        }
    }

    const uint64_t part_stride = static_cast<uint64_t>(k_blk) * t_tokens * (rank + 4u);
    #pragma unroll
    for (uint32_t i = 0u; i < kNW; ++i) {
        const uint32_t out_col = nt[i] * 16u + h * 8u;
        if (!live[i] || out_col >= rank) continue;
        #pragma unroll
        for (uint32_t m = 0u; m < kMT; ++m) {
            const uint32_t tc = m * 16u + c;
            if (tc >= t_cnt) continue;
            const float sc = sSc[tc];
            const uint64_t t_idx = t0 + tc;
            const uint64_t p_off = part_stride + t_idx * (rank + 4u) + out_col;
            *reinterpret_cast<float4*>(part_f32 + p_off) = float4{
                acc[m][i][0] * sc, acc[m][i][1] * sc, acc[m][i][2] * sc, acc[m][i][3] * sc
            };
            *reinterpret_cast<float4*>(part_f32 + p_off + 4u) = float4{
                acc[m][i][4] * sc, acc[m][i][5] * sc, acc[m][i][6] * sc, acc[m][i][7] * sc
            };
        }
    }

    if (wave_do_inj && h == 0u) {
        const uint32_t tc_inj = wave * 16u + c;
        if (tc_inj < t_cnt) {
            const float sc_inj = sSc[tc_inj];
            const uint64_t t_idx = t0 + tc_inj;
            const uint64_t p_inj = part_stride + t_idx * (rank + 4u) + rank;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < hc) {
                    part_f32[p_inj + r] = acc_inj[r] * sc_inj;
                }
            }
        }
    }
}

// ===========================================================================
// Wave 90A — Full 64-CU Fused HC Write + Grouped RMSNorm + HC Read
// (down_inj + up_mix + fwht_quant_i8) in ONE launch.
//
// Eliminates the 50% CU idle cap (`if (bx >= 32u) return;`) and 75% Phase-B
// idle cap (16 CTAs) of `ferrite_w71_hc_write_*_norm_read_fused`:
//   - Phase 0 (all active CTAs, tasks 0..t_cnt*4-1):
//     Write residual (BF16 y or F32 moe_slots+y_b) + grouped RMSNorm directly
//     from register-resident `u0..u7` (drops `s_u[2048]` LDS round-trip and
//     1 `__syncthreads()`). Arrives on `bar[0]` (`p0_arrivers`).
//   - Phase A (64 CTAs = 16 N-tiles x 4 K-splits, or 32 CTAs x 2 K-splits):
//     Waits on `bar[0] >= p0_arrivers` + `__threadfence()`. Each CTA handles
//     16 rows x 2048 K (2 scale groups per wave, 1024 B `sScale`), writes
//     partial sums to `tmp_sp[0..3]` in `out_x` (`4 * t_cnt * lr` floats <=
//     `t_cnt * n` bf16), arrives on `bar[0]`. `bx < hc` also runs `w_inj`
//     right after `bar[0]` arrival using L2-hot `norm_bf16`.
//   - Phase B1 (`up_mix`, 64 CTAs x 32 channels = 2048 channels):
//     Waits on `bar[0] >= p0_arrivers + n_a` + `__threadfence()`. Fuses
//     `tmp_sp[0..3]` -> `z` + `lds.b.sZ`, signals `bar[0]` immediately after
//     reading `tmp_sp` (split-phase barrier so `out_x` scratch reuse is
//     provably race-free with zero spin wait). All 8 waves run `4 streams x
//     2 N-tiles` concurrently (`4 KB` `w_up` per wave), reduce streams in
//     bank-conflict-free `sContrib[4][16][33]`, check split-phase `bar[0]`
//     before writing coalesced `out_x`, and signal `bar[0]`.
//   - Phase B2 (`fwht_quant_i8`, 64 CTAs strided across `t_cnt * 16` blocks):
//     Waits on `bar[0] >= p0_arrivers + n_a + 2*n_b` + `__threadfence()`.
//     All 64 CUs run `ferrite_w63c_fwht128_wave32` + symmetric i8 quant from
//     L2-hot `out_x`. Last arriver on `bar[1]` resets `bar[0] = bar[1] = 0`
//     for hipGraph replay safety.
// ===========================================================================

union FerriteW90HcLds {
    struct {
        float s_part[8];                          // 32 B
    } p0;
    struct {
        float sPart[8 * 256];                     // 8192 B
        float sScale[32u * 16u];                  // 2048 B -> 10240 B
    } a;
    struct {
        __align__(16) uint16_t sZ[32 * 264];      // 16896 B (supports dual-M-tile T<=32)
        float sContrib[4][16][33];                // 8448 B -> 25344 B (2 WG/CU on RDNA4)
    } b;
};

__device__ __forceinline__ void ferrite_w90_p0_write_norm_epilogue(
    FerriteW90HcLds& lds,
    uint16_t* __restrict__ res_bf16,
    uint64_t row,
    uint4 rv,
    uint4 gv,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float gb,
    uint32_t i0,
    uint16_t* norm_bf16,
    uint64_t orow,
    uint32_t b,
    uint32_t n,
    float eps,
    float wadd,
    uint32_t tid,
    uint32_t warp,
    uint32_t lane,
    bool need_tail_sync
) {
    const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)) + gb * y0);
    const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16)) + gb * y1);
    const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)) + gb * y2);
    const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16)) + gb * y3);
    const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)) + gb * y4);
    const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z >> 16)) + gb * y5);
    const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)) + gb * y6);
    const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w >> 16)) + gb * y7);

    *reinterpret_cast<uint4*>(res_bf16 + row + i0) = uint4{
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
        static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
        static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
        static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
    };

    float acc = ferrite_bf16_to_f32(u0) * ferrite_bf16_to_f32(u0);
    acc = fmaf(ferrite_bf16_to_f32(u1), ferrite_bf16_to_f32(u1), acc);
    acc = fmaf(ferrite_bf16_to_f32(u2), ferrite_bf16_to_f32(u2), acc);
    acc = fmaf(ferrite_bf16_to_f32(u3), ferrite_bf16_to_f32(u3), acc);
    acc = fmaf(ferrite_bf16_to_f32(u4), ferrite_bf16_to_f32(u4), acc);
    acc = fmaf(ferrite_bf16_to_f32(u5), ferrite_bf16_to_f32(u5), acc);
    acc = fmaf(ferrite_bf16_to_f32(u6), ferrite_bf16_to_f32(u6), acc);
    acc = fmaf(ferrite_bf16_to_f32(u7), ferrite_bf16_to_f32(u7), acc);

    acc = ferrite_w71_dpp_reduce_sum(acc);
    if (lane == 0u) lds.p0.s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += lds.p0.s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w >> 16)) + wadd;

    const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u0) * sc * g0);
    const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u1) * sc * g1);
    const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u2) * sc * g2);
    const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u3) * sc * g3);
    const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u4) * sc * g4);
    const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u5) * sc * g5);
    const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u6) * sc * g6);
    const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u7) * sc * g7);

    *reinterpret_cast<uint4*>(norm_bf16 + orow + b * n + i0) = uint4{
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
    };
    if (need_tail_sync) {
        __syncthreads();
    }
}

__device__ __forceinline__ void ferrite_w90_hc_read_body_64cu(
    FerriteW90HcLds& lds,
    const uint16_t* norm_bf16,
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ bar,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t0,
    uint32_t t_cnt,
    uint32_t bx,
    uint32_t active_ctas,
    uint32_t p0_arrivers,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane
) {
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nsc = hn / 128u;
    const uint32_t n_sp = (active_ctas == 64u) ? 4u : 2u;
    const uint32_t n_a = 16u * n_sp;   // 64 or 32
    const uint32_t n_b = active_ctas;  // 64 or 32

    // Wait for Phase 0 (all norm_bf16 rows written).
    if (tid == 0u) {
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers) {
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence();
    }
    __syncthreads();

    // Phase A: down_inj across all 64 CTAs (16 N-tiles x 4 K-splits).
    // Supports single-weight-pass dual-M-tile for 17 <= t_cnt <= 32 (t_cnt0=16, t_cnt1=t_cnt-16).
    const uint32_t t_cnt0 = min(16u, t_cnt);
    const uint32_t t_cnt1 = (t_cnt > 16u) ? (t_cnt - 16u) : 0u;
    const bool dual = (t_cnt1 != 0u);

    const uint32_t nt = bx & 15u;
    const uint32_t sp = bx >> 4;
    const uint32_t n0 = nt * 16u;
    const uint64_t nrow0 = static_cast<uint64_t>(t0 + min(c, t_cnt0 - 1u)) * hn;
    const uint64_t nrow1 = static_cast<uint64_t>(t0 + 16u + (dual ? min(c, t_cnt1 - 1u) : 0u)) * hn;

    const uint32_t g_per_sp = nsc / n_sp;
    const uint32_t g_base = sp * g_per_sp;
    {
        const uint32_t r = tid >> 4;
        const uint32_t g_off = tid & 15u;
        const uint32_t n_iters = (n_sp == 4u) ? 1u : 2u;
        #pragma unroll
        for (uint32_t k = 0u; k < n_iters; ++k) {
            const uint32_t g_loc = g_off + k * 16u;
            lds.a.sScale[g_loc * 16u + r] =
                ws_down[static_cast<uint64_t>(n0 + r) * nsc + g_base + g_loc];
        }
    }
    __syncthreads();

    const __amdgpu_buffer_rsrc_t wd_rsrc = ferrite_hc_make_wave_rsrc(
        w_down + static_cast<uint64_t>(n0) * hn, 16u * hn);
    const uint32_t wd_row_off = c * hn;
    const uint32_t g_cnt = g_per_sp >> 3; // 2 when 64 CTAs, 4 when 32 CTAs
    const uint32_t g_lo_loc = wave * g_cnt;
    ferrite_w51_f32v acc_a0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w51_f32v acc_a1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
        const uint32_t g_loc = g_lo_loc + gi;
        const uint32_t g = g_base + g_loc;
        ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 8
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k0 = g * 128u + ks * 16u + h * 8u;
            const uint2 cv = ferrite_hc_load_rt_nt_u2(wd_rsrc, wd_row_off + k0);
            const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
            const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0 + k0);
            const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
            raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
            if (dual) {
                const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1 + k0);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
            }
        }
        const float* srow = lds.a.sScale + g_loc * 16u + h * 8u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_a0[j] = fmaf(raw0[j], srow[j], acc_a0[j]);
            if (dual) acc_a1[j] = fmaf(raw1[j], srow[j], acc_a1[j]);
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc_a0[j];
    }
    __syncthreads();

    const uint32_t row = tid & 15u;
    const uint32_t tc = tid >> 4;
    float* const tmp_sp_base = reinterpret_cast<float*>(out_x + static_cast<uint64_t>(t0) * n);
    float* const tmp_sp = tmp_sp_base + static_cast<uint64_t>(sp) * t_cnt * lr;
    if (tc < t_cnt0) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s += lds.a.sPart[(w * 16u + tc) * 16u + row];
        }
        tmp_sp[static_cast<uint64_t>(tc) * lr + n0 + row] = s;
    }
    if (dual) {
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = acc_a1[j];
        }
        __syncthreads();
        if (tc < t_cnt1) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s += lds.a.sPart[(w * 16u + tc) * 16u + row];
            }
            tmp_sp[static_cast<uint64_t>(16u + tc) * lr + n0 + row] = s;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // Run w_inj on bx < hc right after releasing bar[0] so the other 60 CTAs
    // start Phase B1 immediately while norm_bf16 is still hot in L2.
    if (bx < hc && w_inj != nullptr && out_inj != nullptr) {
        const uint16_t* __restrict__ wr = w_inj + static_cast<uint64_t>(bx) * hn;
        const uint32_t ks_lo = wave * (hn / 16u / 8u);
        ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t ks = ks_lo; ks < ks_lo + hn / 16u / 8u; ++ks) {
            const uint32_t k0 = ks * 16u + h * 8u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
            const ferrite_w51_bf16v af = *reinterpret_cast<const ferrite_w51_bf16v*>(&wv);
            const uint4 nv0 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow0 + k0);
            const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
            raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
            if (dual) {
                const uint4 nv1 = *reinterpret_cast<const uint4*>(norm_bf16 + nrow1 + k0);
                const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw0[j];
        }
        __syncthreads();
        if (tc < t_cnt0 && row == bx) {
            float si = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                si += lds.a.sPart[(w * 16u + tc) * 16u + bx];
            }
            out_inj[static_cast<uint64_t>(t0 + tc) * hc + bx] =
                2.0f * ferrite_sigmoid_f32(si * inv_hc);
        }
        if (dual) {
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                lds.a.sPart[(wave * 16u + c) * 16u + h * 8u + j] = raw1[j];
            }
            __syncthreads();
            if (tc < t_cnt1 && row == bx) {
                float si = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    si += lds.a.sPart[(w * 16u + tc) * 16u + bx];
                }
                out_inj[static_cast<uint64_t>(t0 + 16u + tc) * hc + bx] =
                    2.0f * ferrite_sigmoid_f32(si * inv_hc);
            }
        }
    }

    // Phase B1: Wait for all Phase A K-splits to finish tmp_sp writes.
    if (tid == 0u) {
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers + n_a) {
            __builtin_amdgcn_s_sleep(2);
        }
        __threadfence();
    }
    __syncthreads();

    // Fuse tmp_sp[0..n_sp-1] -> global z and lds.b.sZ (up to 32 rows when dual).
    const uint64_t sp_stride = static_cast<uint64_t>(t_cnt) * lr;
    const uint32_t n_z_iters = dual ? 8u : 4u;
    #pragma unroll 1
    for (uint32_t k = 0u; k < n_z_iters; ++k) {
        const uint32_t i = tid + k * 256u;
        const uint32_t srow = i >> 6;
        const uint32_t sc = (i & 63u) * 4u;
        if (srow < t_cnt) {
            const uint64_t sp_off = static_cast<uint64_t>(srow) * lr + sc;
            const float4 s0v = *reinterpret_cast<const float4*>(tmp_sp_base + sp_off);
            const float4 s1v = *reinterpret_cast<const float4*>(tmp_sp_base + sp_stride + sp_off);
            float4 sum_v = { s0v.x + s1v.x, s0v.y + s1v.y, s0v.z + s1v.z, s0v.w + s1v.w };
            if (n_sp == 4u) {
                const float4 s2v = *reinterpret_cast<const float4*>(tmp_sp_base + 2ull * sp_stride + sp_off);
                const float4 s3v = *reinterpret_cast<const float4*>(tmp_sp_base + 3ull * sp_stride + sp_off);
                sum_v.x += s2v.x + s3v.x;
                sum_v.y += s2v.y + s3v.y;
                sum_v.z += s2v.z + s3v.z;
                sum_v.w += s2v.w + s3v.w;
            }
            const float4 zv = {
                ferrite_bf16_round(ferrite_silu_f32(sum_v.x * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(sum_v.y * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(sum_v.z * inv_hc)),
                ferrite_bf16_round(ferrite_silu_f32(sum_v.w * inv_hc))
            };
            const bool write_z = (active_ctas == 64u) ? ((sc >> 2) == bx) : ((sc >> 3) == bx);
            if (write_z) {
                *reinterpret_cast<float4*>(z + (static_cast<uint64_t>(t0) + srow) * lr + sc) = zv;
            }
            uint2 pk;
            pk.x = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.x)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.y)) << 16);
            pk.y = static_cast<uint32_t>(ferrite_f32_to_bf16(zv.z)) | (static_cast<uint32_t>(ferrite_f32_to_bf16(zv.w)) << 16);
            *reinterpret_cast<uint2*>(lds.b.sZ + srow * 264u + sc) = pk;
        } else {
            *reinterpret_cast<uint2*>(lds.b.sZ + srow * 264u + sc) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();
    // Split-phase barrier: signal that this CTA has finished reading tmp_sp from out_x.
    if (tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // up_mix: 64 channel-tiles of 32 channels each (8 waves = 4 streams x 2 N-tiles).
    const uint32_t strm = wave >> 1;
    const uint32_t n_sub = wave & 1u;
    const uint32_t tok0 = t0 + c;
    const uint32_t tok1 = t0 + 16u + c;
    const uint32_t tok_slot = tid >> 4;
    const uint32_t ch_pair = tid & 15u;

    #pragma unroll 1
    for (uint32_t tile = bx; tile < 64u; tile += active_ctas) {
        const uint32_t ch_base = tile * 32u;
        const uint32_t ch0 = ch_base + n_sub * 16u;
        const __amdgpu_buffer_rsrc_t wu_rsrc = ferrite_hc_make_wave_rsrc(
            w_up + (static_cast<uint64_t>(strm) * n + ch0) * lr, 16u * lr);
        const uint32_t wu_row_off = c * lr;

        ferrite_w51_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w51_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (uint32_t g = 0u; g < 4u; ++g) {
            ferrite_w51_f32v raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_w51_f32v raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k0 = g * 64u + ks * 16u + h * 8u;
                const uint2 cv = ferrite_hc_load_rt_nt_u2(wu_rsrc, wu_row_off + k0);
                const ferrite_w51_bf16v af = ferrite_w63c_e4m3x8_to_bf16(cv);
                const uint4 nv0 = *reinterpret_cast<const uint4*>(lds.b.sZ + c * 264u + k0);
                const ferrite_w51_bf16v bf0 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv0);
                raw0 = ferrite_w51_bf16_step(af, bf0, raw0);
                if (dual) {
                    const uint4 nv1 = *reinterpret_cast<const uint4*>(lds.b.sZ + (16u + c) * 264u + k0);
                    const ferrite_w51_bf16v bf1 = *reinterpret_cast<const ferrite_w51_bf16v*>(&nv1);
                    raw1 = ferrite_w51_bf16_step(af, bf1, raw1);
                }
            }
            const float* ss = ws_up + (static_cast<uint64_t>(strm) * n + ch0 + h * 8u) * 4u + g;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float sc_j = ss[j * 4u];
                acc0[j] = fmaf(raw0[j], sc_j, acc0[j]);
                if (dual) acc1[j] = fmaf(raw1[j], sc_j, acc1[j]);
            }
        }

        if (c < t_cnt0) {
            const uint64_t nrow_b = static_cast<uint64_t>(tok0) * hn
                + static_cast<uint64_t>(strm) * n + ch0 + h * 8u;
            const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow_b);
            const uint32_t words[4] = { nv.x, nv.y, nv.z, nv.w };
            const uint32_t ch_loc = n_sub * 16u + h * 8u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 0u]));
                const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc0[2u * j + 1u]));
                const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
                const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] >> 16));
                lds.b.sContrib[strm][c][ch_loc + 2u * j + 0u] = g0 * n0f;
                lds.b.sContrib[strm][c][ch_loc + 2u * j + 1u] = g1 * n1f;
            }
        }

        // Complete split-phase check before overwriting out_x on first tile.
        if (tile == bx && tid == 0u) {
            while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers + n_a + n_b) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();

        if (tok_slot < t_cnt0) {
            const float x0 = ((lds.b.sContrib[0][tok_slot][ch_pair * 2u + 0u]
                             + lds.b.sContrib[1][tok_slot][ch_pair * 2u + 0u])
                             + lds.b.sContrib[2][tok_slot][ch_pair * 2u + 0u])
                             + lds.b.sContrib[3][tok_slot][ch_pair * 2u + 0u];
            const float x1 = ((lds.b.sContrib[0][tok_slot][ch_pair * 2u + 1u]
                             + lds.b.sContrib[1][tok_slot][ch_pair * 2u + 1u])
                             + lds.b.sContrib[2][tok_slot][ch_pair * 2u + 1u])
                             + lds.b.sContrib[3][tok_slot][ch_pair * 2u + 1u];
            const uint32_t pk = static_cast<uint32_t>(ferrite_f32_to_bf16(x0 * inv_hc))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1 * inv_hc)) << 16);
            *reinterpret_cast<uint32_t*>(
                out_x + static_cast<uint64_t>(t0 + tok_slot) * n + ch_base + ch_pair * 2u) = pk;
        }
        if (dual) {
            __syncthreads();
            if (c < t_cnt1) {
                const uint64_t nrow_b = static_cast<uint64_t>(tok1) * hn
                    + static_cast<uint64_t>(strm) * n + ch0 + h * 8u;
                const uint4 nv = *reinterpret_cast<const uint4*>(norm_bf16 + nrow_b);
                const uint32_t words[4] = { nv.x, nv.y, nv.z, nv.w };
                const uint32_t ch_loc = n_sub * 16u + h * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float g0 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 0u]));
                    const float g1 = ferrite_bf16_round(ferrite_sigmoid_f32(acc1[2u * j + 1u]));
                    const float n0f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
                    const float n1f = ferrite_bf16_to_f32(static_cast<uint16_t>(words[j] >> 16));
                    lds.b.sContrib[strm][c][ch_loc + 2u * j + 0u] = g0 * n0f;
                    lds.b.sContrib[strm][c][ch_loc + 2u * j + 1u] = g1 * n1f;
                }
            }
            __syncthreads();
            if (tok_slot < t_cnt1) {
                const float x0 = ((lds.b.sContrib[0][tok_slot][ch_pair * 2u + 0u]
                                 + lds.b.sContrib[1][tok_slot][ch_pair * 2u + 0u])
                                 + lds.b.sContrib[2][tok_slot][ch_pair * 2u + 0u])
                                 + lds.b.sContrib[3][tok_slot][ch_pair * 2u + 0u];
                const float x1 = ((lds.b.sContrib[0][tok_slot][ch_pair * 2u + 1u]
                                 + lds.b.sContrib[1][tok_slot][ch_pair * 2u + 1u])
                                 + lds.b.sContrib[2][tok_slot][ch_pair * 2u + 1u])
                                 + lds.b.sContrib[3][tok_slot][ch_pair * 2u + 1u];
                const uint32_t pk = static_cast<uint32_t>(ferrite_f32_to_bf16(x0 * inv_hc))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1 * inv_hc)) << 16);
                *reinterpret_cast<uint32_t*>(
                    out_x + static_cast<uint64_t>(t0 + 16u + tok_slot) * n + ch_base + ch_pair * 2u) = pk;
            }
        }
        if (tile + active_ctas < 64u) {
            __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&bar[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < p0_arrivers + n_a + 2u * n_b) {
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence();
    }
    __syncthreads();

    // Phase B2: FWHT-128 + symmetric per-128 int8 quantize across all 64 CTAs.
    const uint32_t n_blocks = n >> 7; // 16 blocks for n=2048
    const uint32_t total_fwht = t_cnt * n_blocks;
    #pragma unroll 1
    for (uint32_t task = bx + wave * n_b; task < total_fwht; task += n_b * 8u) {
        const uint32_t tt = task / n_blocks;
        const uint32_t blk = task - tt * n_blocks;
        const uint64_t xoff = (static_cast<uint64_t>(t0) + tt) * n + blk * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<const uint2*>(out_x + xoff);
        float xf0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float xf1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float xf2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float xf3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        if (do_fwht != 0) {
            ferrite_w63c_fwht128_wave32(xf0, xf1, xf2, xf3);
        }
        const float amax = ferrite_w63c_wave32_reduce_max(fmaxf(fmaxf(fabsf(xf0), fabsf(xf1)),
                                                            fmaxf(fabsf(xf2), fabsf(xf3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float scale = amax_safe / 127.0f;
        const float inv_s = 127.0f / amax_safe;
        const int32_t q0 = __float2int_rn(xf0 * inv_s);
        const int32_t q1 = __float2int_rn(xf1 * inv_s);
        const int32_t q2 = __float2int_rn(xf2 * inv_s);
        const int32_t q3 = __float2int_rn(xf3 * inv_s);
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(out_i8 + xoff) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * n_blocks + blk] = scale;
        }
    }

    __syncthreads();
    if (tid == 0u) {
        const unsigned d = __hip_atomic_fetch_add(&bar[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (d + 1u == active_ctas) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&bar[1], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_hc_write_bf16_norm_read_fused_64cu(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place
    const uint16_t* y_bf16,               // [T, 2048] block output (may alias out_x)
    const float* inj_f32,                 // [T, 4] write gains (may alias out_inj)
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 grouped norm gain
    uint16_t* norm_bf16,                  // [T, 8192] norm output -> HC read input
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,
    float* __restrict__ z,
    float* out_inj,                       // may alias inj_f32
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* out_x,                      // may alias y_bf16
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t t_total
) {
    const uint32_t tile_t = (gridDim.y == 1u && t_total <= 32u) ? 32u : 16u;
    const uint32_t t0 = ferrite_block_y() * tile_t;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(tile_t, t_total - t0);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    unsigned int* const bar = barrier + ferrite_block_y() * 2u;

    __shared__ __align__(16) FerriteW90HcLds lds;

    const uint32_t n_tasks = t_cnt * 4u;
    const uint32_t i0 = tid * 8u;
    #pragma unroll 1
    for (uint32_t task = bx; task < n_tasks; task += gx) {
        const uint32_t tok = t0 + (task >> 2);
        const uint32_t b = task & 3u;
        const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);
        const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

        const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
        const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
        const uint4 yv = *reinterpret_cast<const uint4*>(y_bf16 + y_off);

        const float y0 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x & 0xFFFFu));
        const float y1 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x >> 16));
        const float y2 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y & 0xFFFFu));
        const float y3 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y >> 16));
        const float y4 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z & 0xFFFFu));
        const float y5 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z >> 16));
        const float y6 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w & 0xFFFFu));
        const float y7 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w >> 16));

        ferrite_w90_p0_write_norm_epilogue(
            lds, res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
            norm_bf16, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, wave, lane,
            (task + gx) < n_tasks);
    }
    const uint32_t p0_arrivers = min(gx, n_tasks);
    if (bx < p0_arrivers && tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    const uint32_t active_ctas = (gx >= 64u) ? 64u : 32u;
    if (bx >= active_ctas) return;

    ferrite_w90_hc_read_body_64cu(
        lds, norm_bf16, w_down, ws_down, w_inj, z, out_inj,
        w_up, ws_up, out_x, out_i8, out_scales, bar,
        do_fwht, inv_hc, n, hn, lr, hc, t0, t_cnt, bx, active_ctas, p0_arrivers, tid, wave, lane);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_hc_write_f32_norm_read_fused_64cu(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place
    const float* __restrict__ moe_slot_f32, // [T * top_k, 2048] per-slot MoE down
    const float* __restrict__ y_b_f32,    // [T, 2048] shexp_down (nullable)
    const float* inj_f32,                 // [T, 4] write gains (may alias out_inj)
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 grouped norm gain
    uint16_t* norm_bf16,                  // [T, 8192] norm output -> HC read input
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ ws_down,
    const uint16_t* __restrict__ w_inj,   // nullable (FinalNorm)
    float* __restrict__ z,
    float* out_inj,                       // nullable (FinalNorm), may alias inj_f32
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ ws_up,
    uint16_t* __restrict__ out_x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    unsigned int* __restrict__ barrier,
    float eps,
    float wadd,
    int do_fwht,
    float inv_hc,
    uint32_t n,
    uint32_t hn,
    uint32_t lr,
    uint32_t hc,
    uint32_t top_k,
    uint32_t t_total
) {
    const uint32_t tile_t = (gridDim.y == 1u && t_total <= 32u) ? 32u : 16u;
    const uint32_t t0 = ferrite_block_y() * tile_t;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(tile_t, t_total - t0);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    unsigned int* const bar = barrier + ferrite_block_y() * 2u;

    __shared__ __align__(16) FerriteW90HcLds lds;

    const uint32_t n_tasks = t_cnt * 4u;
    const uint32_t i0 = tid * 8u;
    #pragma unroll 1
    for (uint32_t task = bx; task < n_tasks; task += gx) {
        const uint32_t tok = t0 + (task >> 2);
        const uint32_t b = task & 3u;
        const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);
        const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

        const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
        const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
        if (top_k == 8u) {
            const uint64_t base_off = static_cast<uint64_t>(tok) * 8u * n + i0;
            #pragma unroll 8
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint64_t off = base_off + static_cast<uint64_t>(k) * n;
                const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
                const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
                y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
                y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
            }
        } else {
            #pragma unroll 1
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint64_t off = (static_cast<uint64_t>(tok) * top_k + k) * n + i0;
                const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
                const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
                y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
                y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
            }
        }
        if (y_b_f32 != nullptr) {
            const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
            const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
            y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
            y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
        }

        ferrite_w90_p0_write_norm_epilogue(
            lds, res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
            norm_bf16, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, wave, lane,
            (task + gx) < n_tasks);
    }
    const uint32_t p0_arrivers = min(gx, n_tasks);
    if (bx < p0_arrivers && tid == 0u) {
        __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    const uint32_t active_ctas = (gx >= 64u) ? 64u : 32u;
    if (bx >= active_ctas) return;

    ferrite_w90_hc_read_body_64cu(
        lds, norm_bf16, w_down, ws_down, w_inj, z, out_inj,
        w_up, ws_up, out_x, out_i8, out_scales, bar,
        do_fwht, inv_hc, n, hn, lr, hc, t0, t_cnt, bx, active_ctas, p0_arrivers, tid, wave, lane);
}
