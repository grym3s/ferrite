#include "ferrite_common.h"

// Zero-spill fused Q/K RMSNorm (head_dim = 256) + partial NeoX RoPE (n_rot = 64) + paged KV
// quantize & store for Qwen4-35B-A3B on gfx1201 (16 Q heads, 2 KV heads, GQA = 8, page = 4 slots).
//
// Geometry: grid (T, n_q_heads + n_kv_heads), block 256 = 8 Wave32 warps; every warp owns one
// head task (blockIdx.y = head index: 0..n_q-1 queries, then n_kv K/V heads). A warp holds the
// full 256-dim head as 8 scalar VGPRs per lane (low-128 / high-128 split, exactly like the QSA
// decode kernel), so RMSNorm, RoPE and quantization all run register-only: zero stack arrays,
// zero LDS, 0 B private segment.
//
// NeoX partial RoPE rotates only the first n_rot = 64 dims as pairs (d, d + 32); dims >= 64 pass
// through. cos/sin arrive as f32 planes [n_positions, 32] so no integer powf runs on-card.
//
// Wave 78A — HYBRID RoPE: positions below kQsaRopeRows read the host-built table
// (bit-exact, unchanged); positions AT OR ABOVE it compute cosf/sinf(pos *
// 1/powf(theta, 2i/64)) ON THE FLY, so the context bound is the QSA page pool
// (655,360 tokens = 163,840 pages), not the 4096-row table. The on-the-fly
// formula mirrors the host table builder (layer_bindings.rs `rope_freq`)
// verbatim. The compact-trunk `ferrite_qk_norm_rope` helper below stays
// table-only (the compact tape never stages positions past the bound).
//
// Wave 79C — the on-the-fly branch now uses the FAST form:
// freq(i) = exp2f(i * (-log2(theta)/32)) with the log2 hoisted to the call
// site, and sincosf instead of separate cosf/sinf (8 powf + 8 trig calls
// become 1 log2f + 4 exp2f + 4 sincosf per lane, and 9 fewer VGPRs). The
// exp2f frequency stays within 1e-6 relative of the powf form (CPU gate
// `rope_exp2_freq_matches_powf_within_1e6`).

constexpr uint32_t kQsaRopeRows = 4096;

// Wave 79C — FAST on-the-fly frequency: theta^(-2i/64) == exp2f(i * step) with
// step = -log2(theta)/32 hoisted to the call site (one log2f per head-task,
// four exp2f per lane instead of eight powf). powf costs ~30-50 cycles on
// RDNA4; exp2f is one VOP instruction. The exp2f form differs from the powf
// form by <= 1 ulp relative (CPU gate
// `rope_exp2_freq_matches_powf_within_1e6` asserts <= 1e-6), and every
// on-the-fly value passes the bf16 store seam (8-bit mantissa), so the delta
// is invisible downstream.
__device__ __forceinline__ float qsa_rope_freq_step(uint32_t i, float step) {
    return exp2f(static_cast<float>(i) * step);
}

namespace {

// RMSNorm over 256 dims (8 per lane) with a bf16 weight row, then partial NeoX RoPE on dims
// 0..63. Same lane/warp pairing as the exact helper below; TABLE-ONLY (the
// compact-trunk kernels never stage positions past kQsaRopeRows). `lane < 8`
// owns the low half of the rotated band and pulls its partner (d + 32) with
// __shfl from lane + 8; `8 <= lane < 16` owns the high half and pulls from
// lane - 8. Lanes >= 16 (dims >= 64) are untouched by RoPE.
__device__ __forceinline__ void ferrite_qk_norm_rope(
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7,
    const uint16_t* __restrict__ w_bf16,   // [256] RMSNorm weight
    const float* __restrict__ cos_row,     // [32] cos(pos * freq)
    const float* __restrict__ sin_row,     // [32] sin(pos * freq)
    float eps
) {
    // Sum of squares over the lane's 8 dims, then one wave reduce = full 256-dim RMS.
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
             + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    ss = wave32_reduce_sum(ss);
    const float inv_rms = rsqrtf(ss / 256.0f + eps);

    const uint32_t lane = threadIdx.x & 31u;
    x0 *= inv_rms * ferrite_bf16_to_f32(w_bf16[lane * 4u + 0u]);
    x1 *= inv_rms * ferrite_bf16_to_f32(w_bf16[lane * 4u + 1u]);
    x2 *= inv_rms * ferrite_bf16_to_f32(w_bf16[lane * 4u + 2u]);
    x3 *= inv_rms * ferrite_bf16_to_f32(w_bf16[lane * 4u + 3u]);
    x4 *= inv_rms * ferrite_bf16_to_f32(w_bf16[128u + lane * 4u + 0u]);
    x5 *= inv_rms * ferrite_bf16_to_f32(w_bf16[128u + lane * 4u + 1u]);
    x6 *= inv_rms * ferrite_bf16_to_f32(w_bf16[128u + lane * 4u + 2u]);
    x7 *= inv_rms * ferrite_bf16_to_f32(w_bf16[128u + lane * 4u + 3u]);

    if (lane < 16u) {
        const uint32_t src = (lane < 8u) ? lane + 8u : lane - 8u;
        const float p0 = __shfl(x0, static_cast<int>(src), 32);
        const float p1 = __shfl(x1, static_cast<int>(src), 32);
        const float p2 = __shfl(x2, static_cast<int>(src), 32);
        const float p3 = __shfl(x3, static_cast<int>(src), 32);
        const uint32_t f = (lane & 7u) * 4u;   // freq index 0..31 for both band halves
        const float c0 = cos_row[f + 0u], c1 = cos_row[f + 1u], c2 = cos_row[f + 2u], c3 = cos_row[f + 3u];
        const float s0 = sin_row[f + 0u], s1 = sin_row[f + 1u], s2 = sin_row[f + 2u], s3 = sin_row[f + 3u];
        if (lane < 8u) {
            // Low band dim d: x' = c*x - s*x[d+32]
            const float n0 = fmaf(-s0, p0, c0 * x0);
            const float n1 = fmaf(-s1, p1, c1 * x1);
            const float n2 = fmaf(-s2, p2, c2 * x2);
            const float n3 = fmaf(-s3, p3, c3 * x3);
            x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        } else {
            // High band dim d+32: x' = c*x[d+32] + s*x[d]
            const float n0 = fmaf(s0, p0, c0 * x0);
            const float n1 = fmaf(s1, p1, c1 * x1);
            const float n2 = fmaf(s2, p2, c2 * x2);
            const float n3 = fmaf(s3, p3, c3 * x3);
            x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        }
    }
}

// Symmetric per-128 int8 quantize of one 256-dim row into a paged KV slot; returns the row scale.
__device__ __forceinline__ float ferrite_kv_i8_quant_store(
    int8_t* __restrict__ dst,              // one 256-B paged row
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7,
    uint32_t lane
) {
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
              fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7)))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    dst[lane * 4u + 0u] = static_cast<int8_t>(__float2int_rn(x0 * inv_s));
    dst[lane * 4u + 1u] = static_cast<int8_t>(__float2int_rn(x1 * inv_s));
    dst[lane * 4u + 2u] = static_cast<int8_t>(__float2int_rn(x2 * inv_s));
    dst[lane * 4u + 3u] = static_cast<int8_t>(__float2int_rn(x3 * inv_s));
    dst[128u + lane * 4u + 0u] = static_cast<int8_t>(__float2int_rn(x4 * inv_s));
    dst[128u + lane * 4u + 1u] = static_cast<int8_t>(__float2int_rn(x5 * inv_s));
    dst[128u + lane * 4u + 2u] = static_cast<int8_t>(__float2int_rn(x6 * inv_s));
    dst[128u + lane * 4u + 3u] = static_cast<int8_t>(__float2int_rn(x7 * inv_s));
    return amax_safe / 127.0f;
}

} // namespace

// Fused Q path: RMSNorm + partial NeoX RoPE, stored as bf16 for the QSA attention kernels.
// Grid (T, n_q_heads + n_kv_heads): Q-head tasks write q_out_bf16; K/V-head tasks quantize and
// page-store K and V (i8, one f32 scale per 256-dim row).
extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_i8(
    const uint16_t* __restrict__ q_bf16,     // [T, n_q_heads, 256]
    const uint16_t* __restrict__ k_bf16,     // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ v_bf16,     // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ q_w_bf16,   // [256] Q RMSNorm weight
    const uint16_t* __restrict__ k_w_bf16,   // [256] K RMSNorm weight
    const float* __restrict__ cos_plane,     // [n_positions, 32]
    const float* __restrict__ sin_plane,     // [n_positions, 32]
    const uint32_t* __restrict__ positions,  // [T]
    uint16_t* __restrict__ q_out_bf16,       // [T, n_q_heads, 256] normed + rotated queries
    int8_t* __restrict__ k_pages_i8,         // [n_pages, n_kv_heads, 4, 256]
    float* __restrict__ k_scales,            // [n_pages, n_kv_heads, 4]
    int8_t* __restrict__ v_pages_i8,         // [n_pages, n_kv_heads, 4, 256]
    float* __restrict__ v_scales,            // [n_pages, n_kv_heads, 4]
    uint32_t* __restrict__ slot_to_page,     // [T] paged slot -> page id
    float eps,
    uint32_t n_q_heads,
    uint32_t n_kv_heads
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t task = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[tok]);
    const uint32_t slot = tok & 3u;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);

    if (task < n_q_heads) {
        const uint64_t base = (static_cast<uint64_t>(tok) * n_q_heads + task) * 256u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(q_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(q_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(q_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(q_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(q_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(q_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(q_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(q_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope(x0, x1, x2, x3, x4, x5, x6, x7, q_w_bf16,
                         cos_plane + pos * 32u, sin_plane + pos * 32u, eps);

        q_out_bf16[base + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[base + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[base + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[base + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[base + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[base + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[base + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[base + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = (static_cast<uint64_t>(tok) * n_kv_heads + kvh) * 256u + lane * 4u;

    // K: RMSNorm + partial RoPE, then symmetric i8 quantize into the paged row.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope(x0, x1, x2, x3, x4, x5, x6, x7, k_w_bf16,
                         cos_plane + pos * 32u, sin_plane + pos * 32u, eps);

        const float scale = ferrite_kv_i8_quant_store(k_pages_i8 + kv_base * 256u,
                                                  x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) k_scales[kv_base] = scale;
    }

    // V: no norm, no rope (the model rotates K only) -- quantize + page-store directly.
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        const float scale = ferrite_kv_i8_quant_store(v_pages_i8 + kv_base * 256u,
                                                  x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) v_scales[kv_base] = scale;
    }
}

// Same fused Q path, then the K/V store rotates each 128-half with the register-only FWHT-128
// and packs symmetric 4-bit codes (2 per byte, [-8, 7]). The rotated i4r KV pool holds ~2x the
// tokens of the i8 pool at equal bytes (+88% capacity once the per-row scale plane is counted).
extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_i4r(
    const uint16_t* __restrict__ q_bf16,     // [T, n_q_heads, 256]
    const uint16_t* __restrict__ k_bf16,     // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ v_bf16,     // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ q_w_bf16,   // [256] Q RMSNorm weight
    const uint16_t* __restrict__ k_w_bf16,   // [256] K RMSNorm weight
    const float* __restrict__ cos_plane,     // [n_positions, 32]
    const float* __restrict__ sin_plane,     // [n_positions, 32]
    const uint32_t* __restrict__ positions,  // [T]
    uint16_t* __restrict__ q_out_bf16,       // [T, n_q_heads, 256]
    uint8_t* __restrict__ k_pages_i4r,       // [n_pages, n_kv_heads, 4, 128] packed u4 codes
    float* __restrict__ k_scales,            // [n_pages, n_kv_heads, 4, 2] one f32 per 128 half
    uint8_t* __restrict__ v_pages_i4r,       // [n_pages, n_kv_heads, 4, 128]
    float* __restrict__ v_scales,            // [n_pages, n_kv_heads, 4, 2]
    uint32_t* __restrict__ slot_to_page,     // [T]
    float eps,
    uint32_t n_q_heads,
    uint32_t n_kv_heads
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t task = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[tok]);
    const uint32_t slot = tok & 3u;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);

    if (task < n_q_heads) {
        const uint64_t base = (static_cast<uint64_t>(tok) * n_q_heads + task) * 256u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(q_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(q_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(q_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(q_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(q_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(q_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(q_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(q_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope(x0, x1, x2, x3, x4, x5, x6, x7, q_w_bf16,
                         cos_plane + pos * 32u, sin_plane + pos * 32u, eps);

        q_out_bf16[base + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[base + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[base + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[base + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[base + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[base + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[base + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[base + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = (static_cast<uint64_t>(tok) * n_kv_heads + kvh) * 256u + lane * 4u;

    // K: norm + rope, then FWHT-128 each 128-half and pack symmetric 4-bit codes.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope(x0, x1, x2, x3, x4, x5, x6, x7, k_w_bf16,
                         cos_plane + pos * 32u, sin_plane + pos * 32u, eps);

        ferrite_fwht128_wave32(x0, x1, x2, x3);
        ferrite_fwht128_wave32(x4, x5, x6, x7);
        const float amax_lo = wave32_reduce_max(
            fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
        const float amax_hi = wave32_reduce_max(
            fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
        const float inv_lo = 7.0f / fmaxf(amax_lo, 1e-12f);
        const float inv_hi = 7.0f / fmaxf(amax_hi, 1e-12f);
        const int32_t c0 = __float2int_rn(x0 * inv_lo), c1 = __float2int_rn(x1 * inv_lo);
        const int32_t c2 = __float2int_rn(x2 * inv_lo), c3 = __float2int_rn(x3 * inv_lo);
        const int32_t c4 = __float2int_rn(x4 * inv_hi), c5 = __float2int_rn(x5 * inv_hi);
        const int32_t c6 = __float2int_rn(x6 * inv_hi), c7 = __float2int_rn(x7 * inv_hi);
        uint8_t* dst = k_pages_i4r + kv_base * 128u;
        dst[lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c0) & 0xFu) | ((static_cast<uint32_t>(c1) & 0xFu) << 4));
        dst[lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c2) & 0xFu) | ((static_cast<uint32_t>(c3) & 0xFu) << 4));
        dst[64u + lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c4) & 0xFu) | ((static_cast<uint32_t>(c5) & 0xFu) << 4));
        dst[64u + lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c6) & 0xFu) | ((static_cast<uint32_t>(c7) & 0xFu) << 4));
        if (lane == 0u) {
            const uint64_t sc = kv_base * 2u;
            k_scales[sc + 0u] = fmaxf(amax_lo, 1e-12f) / 7.0f;
            k_scales[sc + 1u] = fmaxf(amax_hi, 1e-12f) / 7.0f;
        }
    }

    // V: FWHT-128 + 4-bit pack (no norm, no rope).
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        ferrite_fwht128_wave32(x0, x1, x2, x3);
        ferrite_fwht128_wave32(x4, x5, x6, x7);
        const float amax_lo = wave32_reduce_max(
            fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
        const float amax_hi = wave32_reduce_max(
            fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
        const float inv_lo = 7.0f / fmaxf(amax_lo, 1e-12f);
        const float inv_hi = 7.0f / fmaxf(amax_hi, 1e-12f);
        const int32_t c0 = __float2int_rn(x0 * inv_lo), c1 = __float2int_rn(x1 * inv_lo);
        const int32_t c2 = __float2int_rn(x2 * inv_lo), c3 = __float2int_rn(x3 * inv_lo);
        const int32_t c4 = __float2int_rn(x4 * inv_hi), c5 = __float2int_rn(x5 * inv_hi);
        const int32_t c6 = __float2int_rn(x6 * inv_hi), c7 = __float2int_rn(x7 * inv_hi);
        uint8_t* dst = v_pages_i4r + kv_base * 128u;
        dst[lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c0) & 0xFu) | ((static_cast<uint32_t>(c1) & 0xFu) << 4));
        dst[lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c2) & 0xFu) | ((static_cast<uint32_t>(c3) & 0xFu) << 4));
        dst[64u + lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c4) & 0xFu) | ((static_cast<uint32_t>(c5) & 0xFu) << 4));
        dst[64u + lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c6) & 0xFu) | ((static_cast<uint32_t>(c7) & 0xFu) << 4));
        if (lane == 0u) {
            const uint64_t sc = kv_base * 2u;
            v_scales[sc + 0u] = fmaxf(amax_lo, 1e-12f) / 7.0f;
            v_scales[sc + 1u] = fmaxf(amax_hi, 1e-12f) / 7.0f;
        }
    }
}

// ============================================================================
// Wave 23A — EXACT fused QK-norm + partial NeoX RoPE + paged i8 KV store.
//
// Ground truth: libref/ref_elementwise.cpp `rms_rows` (ss ascending,
// s = 1/sqrt(ss/n + eps), y = x * s * (w + wadd), bf16 store), then
// `rope_head` NeoX pairs (i, i + rot/2), inv = theta^(-2i/rot), dims >= rot
// pass through, then ref_attn.cpp `kv_store` i8 rows. Container facts:
// attn_q_norm/attn_k_norm are bf16 [256] decoded to f32 planes by the
// harness; wadd = 1.0 (the .rad carries no gguf_source, so the plugin's
// norms are all `x_hat * (1 + w)`); eps = rms_norm_eps = 1e-6; n_rot = 64.
//
// Exact-math deltas vs `ferrite_qknorm_rope_kv_store_i8` above:
//   1. wadd: the gain is (wadd + w), a kernel parameter (1.0f here).
//   2. f32 weight planes (harness decodes the container's bf16 norms).
//   3. The query arrives INTERLEAVED from the attn_qg projection
//      [T, n_q_heads, 512] (rad_block_attn_gated_q.h: "q is the first half
//      of each head's pair, the gate the second"); this kernel extracts the
//      q half and leaves the gate for ferrite_attn_qsa_exact_i8.
//   4. The normed row is rounded through bf16 BEFORE rotation, matching the
//      unfused reference pair (rmsnorm stores bf16, rope reads it back).
//
// Geometry: grid (T, n_q_heads + n_kv_heads), block 256 = 8 Wave32; every
// warp owns one head task, the full 256-dim head split low-128/high-128
// across 8 scalar VGPRs per lane. Register-only: 0 B private segment.
// ============================================================================

namespace {

// RMSNorm over 256 dims (8 per lane) with f32 gain (wadd + w) and an exact
// bf16 round-trip, then partial NeoX RoPE on dims 0..63. Same lane/warp
// pairing as the non-exact helper above; `lane < 8` owns the low half of the
// rotated band, `8 <= lane < 16` the high half.
// Wave 78A: HYBRID rope — `pos < kQsaRopeRows` reads the host table row
// (bit-exact); `pos >= kQsaRopeRows` computes cosf/sinf on the fly from
// `rope_theta` (the formula mirrors the host table builder verbatim).
__device__ __forceinline__ void ferrite_qk_norm_rope_exact(
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7,
    const float* __restrict__ w_f32,  // [256] f32 gain (container bf16 decoded)
    float wadd,                       // 1.0f: gain = wadd + w
    const float* __restrict__ cos_plane, // [kQsaRopeRows, 32] cos(pos * theta^(-2i/64))
    const float* __restrict__ sin_plane, // [kQsaRopeRows, 32] sin(pos * theta^(-2i/64))
    float rope_theta,                 // Wave 78A: on-the-fly branch theta (cfg.rope_theta)
    uint32_t pos,                     // Wave 78A: this row's position
    float eps
) {
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
             + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    ss = wave32_reduce_sum(ss);
    const float inv_rms = 1.0f / sqrtf(ss / 256.0f + eps);

    const uint32_t lane = threadIdx.x & 31u;
    x0 = x0 * inv_rms * (wadd + w_f32[lane * 4u + 0u]);
    x1 = x1 * inv_rms * (wadd + w_f32[lane * 4u + 1u]);
    x2 = x2 * inv_rms * (wadd + w_f32[lane * 4u + 2u]);
    x3 = x3 * inv_rms * (wadd + w_f32[lane * 4u + 3u]);
    x4 = x4 * inv_rms * (wadd + w_f32[128u + lane * 4u + 0u]);
    x5 = x5 * inv_rms * (wadd + w_f32[128u + lane * 4u + 1u]);
    x6 = x6 * inv_rms * (wadd + w_f32[128u + lane * 4u + 2u]);
    x7 = x7 * inv_rms * (wadd + w_f32[128u + lane * 4u + 3u]);

    // The unfused reference stores the normed row as bf16 before rope reads
    // it back; reproduce that rounding seam exactly.
    x0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x0));
    x1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x1));
    x2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x2));
    x3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x3));
    x4 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x4));
    x5 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x5));
    x6 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x6));
    x7 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x7));

    if (lane < 16u) {
        const uint32_t src = (lane < 8u) ? lane + 8u : lane - 8u;
        const float p0 = __shfl(x0, static_cast<int>(src), 32);
        const float p1 = __shfl(x1, static_cast<int>(src), 32);
        const float p2 = __shfl(x2, static_cast<int>(src), 32);
        const float p3 = __shfl(x3, static_cast<int>(src), 32);
        const uint32_t f = (lane & 7u) * 4u;
        // Wave 78A hybrid: table row below the bound, on-the-fly above it.
        // Wave 79C: the on-the-fly branch uses the exp2f frequency form +
        // sincosf (one range reduction per angle instead of two).
        float c0, c1, c2, c3, s0, s1, s2, s3;
        if (pos < kQsaRopeRows) {
            const float* cr = cos_plane + pos * 32u + f;
            const float* sr = sin_plane + pos * 32u + f;
            c0 = cr[0]; c1 = cr[1]; c2 = cr[2]; c3 = cr[3];
            s0 = sr[0]; s1 = sr[1]; s2 = sr[2]; s3 = sr[3];
        } else {
            const float pf = static_cast<float>(pos);
            const float step = -log2f(rope_theta) * (1.0f / 32.0f);
            sincosf(pf * qsa_rope_freq_step(f + 0u, step), &s0, &c0);
            sincosf(pf * qsa_rope_freq_step(f + 1u, step), &s1, &c1);
            sincosf(pf * qsa_rope_freq_step(f + 2u, step), &s2, &c2);
            sincosf(pf * qsa_rope_freq_step(f + 3u, step), &s3, &c3);
        }
        if (lane < 8u) {
            // Low band dim d: x' = c*x - s*x[d+32]
            const float n0 = fmaf(-s0, p0, c0 * x0);
            const float n1 = fmaf(-s1, p1, c1 * x1);
            const float n2 = fmaf(-s2, p2, c2 * x2);
            const float n3 = fmaf(-s3, p3, c3 * x3);
            x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        } else {
            // High band dim d+32: x' = c*x[d+32] + s*x[d]
            const float n0 = fmaf(s0, p0, c0 * x0);
            const float n1 = fmaf(s1, p1, c1 * x1);
            const float n2 = fmaf(s2, p2, c2 * x2);
            const float n3 = fmaf(s3, p3, c3 * x3);
            x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_exact_i8(
    const uint16_t* __restrict__ qg_bf16,     // [T, n_q_heads, 512] interleaved q|gate
    const uint16_t* __restrict__ k_bf16,      // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ v_bf16,      // [T, n_kv_heads, 256]
    const float* __restrict__ q_w_f32,        // [256] Q gain (bf16 decoded)
    const float* __restrict__ k_w_f32,        // [256] K gain (bf16 decoded)
    const float* __restrict__ cos_plane,      // [n_positions, 32]
    const float* __restrict__ sin_plane,      // [n_positions, 32]
    const uint32_t* __restrict__ positions,   // [T]
    uint16_t* __restrict__ q_out_bf16,        // [T, n_q_heads, 256] normed + rotated
    int8_t* __restrict__ k_pages_i8,          // [n_pages, n_kv_heads, 4, 256]
    float* __restrict__ k_scales,             // [n_pages, n_kv_heads, 4]
    int8_t* __restrict__ v_pages_i8,          // [n_pages, n_kv_heads, 4, 256]
    float* __restrict__ v_scales,             // [n_pages, n_kv_heads, 4]
    const uint32_t* __restrict__ slot_to_page,// [T] token -> page id
    float wadd,                               // 1.0f (non-GGUF container)
    float eps,                                // 1e-6
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    float rope_theta                          // Wave 78A: on-the-fly RoPE theta (pos >= 4096)
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t task = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[tok]);
    // The page slot follows the POSITION, not the launch row: a T=1 decode
    // launch has tok = 0 but pos = 5 -> page 1, slot 1 (pos % 4).
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t slot = pos & 3u;

    if (task < n_q_heads) {
        // Interleaved q|gate: q is the FIRST half of each head's 512 columns.
        const uint64_t base = (static_cast<uint64_t>(tok) * n_q_heads + task) * 512u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(qg_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(qg_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(qg_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(qg_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, q_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const uint64_t ob = (static_cast<uint64_t>(tok) * n_q_heads + task) * 256u + lane * 4u;
        q_out_bf16[ob + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[ob + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[ob + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[ob + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[ob + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[ob + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[ob + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[ob + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = (static_cast<uint64_t>(tok) * n_kv_heads + kvh) * 256u + lane * 4u;

    // K: norm + rope, then symmetric i8 quantize into the paged row.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, k_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const float scale = ferrite_kv_i8_quant_store(k_pages_i8 + kv_base * 256u,
                                                  x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) k_scales[kv_base] = scale;
    }

    // V: no norm, no rope (the model rotates K only) -- quantize + page-store.
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        const float scale = ferrite_kv_i8_quant_store(v_pages_i8 + kv_base * 256u,
                                                  x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) v_scales[kv_base] = scale;
    }
}

// ============================================================================
// Wave 30B — grid.z multiseq companion for LOCKSTEP BATCHED DECODE.
//
// The Wave 29A dispatch replicated the exact QK-norm launch once per
// sequence (grid (1, n_q + n_kv), the packer offsetting every per-seq
// plane). This companion folds the C launches into ONE parallel launch:
// `seq = blockIdx.z`, grid (1, n_q + n_kv, n_seqs), block 256 = 8 Wave32
// warps; every warp owns one head task exactly like the single twin. The
// per-seq arithmetic is ferrite_qknorm_rope_kv_store_exact_i8's chain
// VERBATIM (bit-exact 0.000e0); the per-seq plane bases are UNOFFSET and
// indexed by `seq * <stride>`:
//   qg   [n_seqs, n_q * 512]   interleaved q|gate rows
//   k/v  [n_seqs, n_kv * 256]  projection rows
//   q_out [n_seqs, n_q * 256]  normed + rotated queries
//   positions / slot_to_page   [n_seqs] u32 (stride 1 element)
//   k/v pages + scales          per-(layer, seq) KV pool slots; the host
//                               passes the LAYER base (qsa_idx * carved_ns
//                               * pool/scale layer bytes) and the kernel
//                               adds seq * pool_row BYTES / seq * scale_row
//                               f32 ELEMENTS.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_exact_i8_multiseq(
    const uint16_t* __restrict__ qg_bf16,      // base; seq row pitch qg_row
    const uint16_t* __restrict__ k_bf16,       // base; seq row pitch kv_row
    const uint16_t* __restrict__ v_bf16,       // base; seq row pitch kv_row
    const float* __restrict__ q_w_f32,         // [256] Q gain (bf16 decoded)
    const float* __restrict__ k_w_f32,         // [256] K gain (bf16 decoded)
    const float* __restrict__ cos_plane,       // [n_positions, 32]
    const float* __restrict__ sin_plane,       // [n_positions, 32]
    const uint32_t* __restrict__ positions,    // base; seq index seq * pos_row
    uint16_t* __restrict__ q_out_bf16,         // base; seq row pitch qn_row
    int8_t* __restrict__ k_pages_i8,           // LAYER base; seq slot += seq * pool_row
    float* __restrict__ k_scales,              // LAYER base; seq slot += seq * scale_row
    int8_t* __restrict__ v_pages_i8,           // LAYER base; seq slot += seq * pool_row
    float* __restrict__ v_scales,              // LAYER base; seq slot += seq * scale_row
    const uint32_t* __restrict__ slot_to_page, // base; seq index seq * s2p_row
    float wadd,
    float eps,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint64_t qg_row,                           // elements per seq row (n_q * 512)
    uint64_t kv_row,                           // elements per seq row (n_kv * 256)
    uint64_t qn_row,                           // elements per seq row (n_q * 256)
    uint64_t pos_row,                          // u32 elements per seq (1)
    uint64_t s2p_row,                          // u32 elements per seq (1)
    uint64_t pool_row,                         // BYTES per (layer, seq) KV page pool
    uint64_t scale_row,                        // f32 ELEMENTS per (layer, seq) scale pool
    uint64_t tok_row,                          // Wave 40A: row-plane rows per seq
    float rope_theta                           // Wave 78A: on-the-fly RoPE theta (pos >= 4096)
) {
    const uint32_t task = ferrite_block_y();
    const uint32_t seq = blockIdx.z;
    // Wave 40A: the token dimension. Lockstep batched decode keeps
    // grid.x = 1 and tok_row = 1 (row == seq, the Wave 30B body
    // verbatim); the multi-seq SPEC verify runs grid.x = DF_BLOCK with
    // tok_row = DF_BLOCK (row == seq * DF_BLOCK + tok, the per-seq
    // contiguous block layout).
    const uint32_t tok = blockIdx.x;
    const uint32_t row = seq * tok_row + tok;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[row * pos_row]);
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[row * s2p_row]);
    // The page slot follows the POSITION, not the launch row (as the twin).
    const uint32_t slot = pos & 3u;

    if (task < n_q_heads) {
        // Interleaved q|gate: q is the FIRST half of each head's 512 columns.
        const uint64_t base = static_cast<uint64_t>(row) * qg_row
            + static_cast<uint64_t>(task) * 512u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(qg_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(qg_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(qg_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(qg_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, q_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const uint64_t ob = static_cast<uint64_t>(row) * qn_row
            + static_cast<uint64_t>(task) * 256u + lane * 4u;
        q_out_bf16[ob + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[ob + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[ob + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[ob + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[ob + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[ob + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[ob + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[ob + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = static_cast<uint64_t>(row) * kv_row
        + static_cast<uint64_t>(kvh) * 256u + lane * 4u;
    const uint64_t page_off = seq * pool_row;
    const uint64_t scale_off = seq * scale_row;

    // K: norm + rope, then symmetric i8 quantize into the paged row.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, k_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const float scale = ferrite_kv_i8_quant_store(
            k_pages_i8 + page_off + kv_base * 256u, x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) k_scales[scale_off + kv_base] = scale;
    }

    // V: no norm, no rope (the model rotates K only) -- quantize + page-store.
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        const float scale = ferrite_kv_i8_quant_store(
            v_pages_i8 + page_off + kv_base * 256u, x0, x1, x2, x3, x4, x5, x6, x7, lane);
        if (lane == 0u) v_scales[scale_off + kv_base] = scale;
    }
}

// ============================================================================
// Tier 3A completion — EXACT fused QK-norm + partial NeoX RoPE + paged i4r
// (rotated 4-bit) KV store, single (19 args) and grid.z multiseq (27 args).
//
// Identical argument contract to ferrite_qknorm_rope_kv_store_exact_i8 /
// ..._exact_i8_multiseq (the page pointers carry u8 codes, the scale planes
// carry two f32 per slot), so the exact packer dispatches both dtypes from
// the same branch. The Q path and the K norm+RoPE chain are the exact i8
// twins VERBATIM; only the quantize+store step changes to the legacy
// ferrite_qknorm_rope_kv_store_i4r recipe (FWHT-128 per 128-half, per-half
// amax midrise codes at amax/14, nibble-packed 128-B code rows, two f32
// scales per slot) — bit-identical to the legacy i4r store so the Tier 3A
// i4r attention read kernels decode exactly these pages.
// ============================================================================
namespace {

// FWHT-128 + per-half amax midrise 4-bit pack of one 256-dim row into a
// 128-B paged code row; writes the two half scales when lane == 0.
__device__ __forceinline__ void ferrite_kv_i4r_quant_store(
    uint8_t* __restrict__ dst,             // one 128-B packed code row
    float* __restrict__ scales,            // [2] f32 (low half, high half)
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7,
    uint32_t lane
) {
    ferrite_fwht128_wave32(x0, x1, x2, x3);
    ferrite_fwht128_wave32(x4, x5, x6, x7);
    const float amax_lo = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    const float amax_hi = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
    const float inv_lo = 7.0f / fmaxf(amax_lo, 1e-12f);
    const float inv_hi = 7.0f / fmaxf(amax_hi, 1e-12f);
    const int32_t c0 = __float2int_rn(x0 * inv_lo), c1 = __float2int_rn(x1 * inv_lo);
    const int32_t c2 = __float2int_rn(x2 * inv_lo), c3 = __float2int_rn(x3 * inv_lo);
    const int32_t c4 = __float2int_rn(x4 * inv_hi), c5 = __float2int_rn(x5 * inv_hi);
    const int32_t c6 = __float2int_rn(x6 * inv_hi), c7 = __float2int_rn(x7 * inv_hi);
    dst[lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c0) & 0xFu) | ((static_cast<uint32_t>(c1) & 0xFu) << 4));
    dst[lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c2) & 0xFu) | ((static_cast<uint32_t>(c3) & 0xFu) << 4));
    dst[64u + lane * 2u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(c4) & 0xFu) | ((static_cast<uint32_t>(c5) & 0xFu) << 4));
    dst[64u + lane * 2u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(c6) & 0xFu) | ((static_cast<uint32_t>(c7) & 0xFu) << 4));
    if (lane == 0u) {
        scales[0u] = fmaxf(amax_lo, 1e-12f) / 7.0f;
        scales[1u] = fmaxf(amax_hi, 1e-12f) / 7.0f;
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_exact_i4r(
    const uint16_t* __restrict__ qg_bf16,     // [T, n_q_heads, 512] interleaved q|gate
    const uint16_t* __restrict__ k_bf16,      // [T, n_kv_heads, 256]
    const uint16_t* __restrict__ v_bf16,      // [T, n_kv_heads, 256]
    const float* __restrict__ q_w_f32,        // [256] Q gain (bf16 decoded)
    const float* __restrict__ k_w_f32,        // [256] K gain (bf16 decoded)
    const float* __restrict__ cos_plane,      // [n_positions, 32]
    const float* __restrict__ sin_plane,      // [n_positions, 32]
    const uint32_t* __restrict__ positions,   // [T]
    uint16_t* __restrict__ q_out_bf16,        // [T, n_q_heads, 256] normed + rotated
    uint8_t* __restrict__ k_pages_i4r,        // [n_pages, n_kv_heads, 4, 128] packed u4 codes
    float* __restrict__ k_scales,             // [n_pages, n_kv_heads, 4, 2] one f32 per 128 half
    uint8_t* __restrict__ v_pages_i4r,        // [n_pages, n_kv_heads, 4, 128]
    float* __restrict__ v_scales,             // [n_pages, n_kv_heads, 4, 2]
    const uint32_t* __restrict__ slot_to_page,// [T] token -> page id
    float wadd,
    float eps,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    float rope_theta
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t task = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[tok]);
    // The page slot follows the POSITION, not the launch row (as the i8 twin).
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t slot = pos & 3u;

    if (task < n_q_heads) {
        // Interleaved q|gate: q is the FIRST half of each head's 512 columns.
        const uint64_t base = (static_cast<uint64_t>(tok) * n_q_heads + task) * 512u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(qg_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(qg_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(qg_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(qg_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, q_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const uint64_t ob = (static_cast<uint64_t>(tok) * n_q_heads + task) * 256u + lane * 4u;
        q_out_bf16[ob + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[ob + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[ob + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[ob + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[ob + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[ob + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[ob + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[ob + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = (static_cast<uint64_t>(tok) * n_kv_heads + kvh) * 256u + lane * 4u;

    // K: norm + rope (exact i8 twin verbatim), then FWHT-128 + 4-bit pack.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, k_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        ferrite_kv_i4r_quant_store(k_pages_i4r + kv_base * 128u, k_scales + kv_base * 2u,
                                   x0, x1, x2, x3, x4, x5, x6, x7, lane);
    }

    // V: no norm, no rope (the model rotates K only) -- FWHT-128 + 4-bit pack.
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        ferrite_kv_i4r_quant_store(v_pages_i4r + kv_base * 128u, v_scales + kv_base * 2u,
                                   x0, x1, x2, x3, x4, x5, x6, x7, lane);
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_qknorm_rope_kv_store_exact_i4r_multiseq(
    const uint16_t* __restrict__ qg_bf16,      // base; seq row pitch qg_row
    const uint16_t* __restrict__ k_bf16,       // base; seq row pitch kv_row
    const uint16_t* __restrict__ v_bf16,       // base; seq row pitch kv_row
    const float* __restrict__ q_w_f32,         // [256] Q gain (bf16 decoded)
    const float* __restrict__ k_w_f32,         // [256] K gain (bf16 decoded)
    const float* __restrict__ cos_plane,       // [n_positions, 32]
    const float* __restrict__ sin_plane,       // [n_positions, 32]
    const uint32_t* __restrict__ positions,    // base; seq index seq * pos_row
    uint16_t* __restrict__ q_out_bf16,         // base; seq row pitch qn_row
    uint8_t* __restrict__ k_pages_i4r,         // LAYER base; seq slot += seq * pool_row BYTES
    float* __restrict__ k_scales,              // LAYER base; seq slot += seq * scale_row f32
    uint8_t* __restrict__ v_pages_i4r,         // LAYER base; seq slot += seq * pool_row BYTES
    float* __restrict__ v_scales,              // LAYER base; seq slot += seq * scale_row f32
    const uint32_t* __restrict__ slot_to_page, // base; seq index seq * s2p_row
    float wadd,
    float eps,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint64_t qg_row,
    uint64_t kv_row,
    uint64_t qn_row,
    uint64_t pos_row,
    uint64_t s2p_row,
    uint64_t pool_row,                         // BYTES per (layer, seq) i4r page pool
    uint64_t scale_row,                        // f32 ELEMENTS per (layer, seq) scale pool
    uint64_t tok_row,
    float rope_theta
) {
    const uint32_t task = ferrite_block_y();
    const uint32_t seq = blockIdx.z;
    const uint32_t tok = blockIdx.x;
    const uint32_t row = seq * tok_row + tok;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[row * pos_row]);
    const uint32_t page = __builtin_amdgcn_readfirstlane(slot_to_page[row * s2p_row]);
    // The page slot follows the POSITION, not the launch row (as the twin).
    const uint32_t slot = pos & 3u;

    if (task < n_q_heads) {
        // Interleaved q|gate: q is the FIRST half of each head's 512 columns.
        const uint64_t base = static_cast<uint64_t>(row) * qg_row
            + static_cast<uint64_t>(task) * 512u + lane * 4u;
        float x0 = ferrite_bf16_to_f32(qg_bf16[base + 0u]);
        float x1 = ferrite_bf16_to_f32(qg_bf16[base + 1u]);
        float x2 = ferrite_bf16_to_f32(qg_bf16[base + 2u]);
        float x3 = ferrite_bf16_to_f32(qg_bf16[base + 3u]);
        float x4 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(qg_bf16[base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, q_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        const uint64_t ob = static_cast<uint64_t>(row) * qn_row
            + static_cast<uint64_t>(task) * 256u + lane * 4u;
        q_out_bf16[ob + 0u] = ferrite_f32_to_bf16(x0);
        q_out_bf16[ob + 1u] = ferrite_f32_to_bf16(x1);
        q_out_bf16[ob + 2u] = ferrite_f32_to_bf16(x2);
        q_out_bf16[ob + 3u] = ferrite_f32_to_bf16(x3);
        q_out_bf16[ob + 128u + 0u] = ferrite_f32_to_bf16(x4);
        q_out_bf16[ob + 128u + 1u] = ferrite_f32_to_bf16(x5);
        q_out_bf16[ob + 128u + 2u] = ferrite_f32_to_bf16(x6);
        q_out_bf16[ob + 128u + 3u] = ferrite_f32_to_bf16(x7);
        return;
    }

    const uint32_t kvh = task - n_q_heads;
    const uint64_t kv_base = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + slot;
    const uint64_t src_base = static_cast<uint64_t>(row) * kv_row
        + static_cast<uint64_t>(kvh) * 256u + lane * 4u;
    const uint64_t page_off = seq * pool_row;
    const uint64_t scale_off = seq * scale_row;

    // K: norm + rope (exact i8 multiseq twin verbatim), then 4-bit pack.
    {
        float x0 = ferrite_bf16_to_f32(k_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(k_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(k_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(k_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(k_bf16[src_base + 128u + 3u]);

        ferrite_qk_norm_rope_exact(x0, x1, x2, x3, x4, x5, x6, x7, k_w_f32, wadd,
                               cos_plane, sin_plane, rope_theta, pos, eps);

        ferrite_kv_i4r_quant_store(k_pages_i4r + page_off + kv_base * 128u,
                                   k_scales + scale_off + kv_base * 2u,
                                   x0, x1, x2, x3, x4, x5, x6, x7, lane);
    }

    // V: no norm, no rope (the model rotates K only) -- FWHT-128 + 4-bit pack.
    {
        float x0 = ferrite_bf16_to_f32(v_bf16[src_base + 0u]);
        float x1 = ferrite_bf16_to_f32(v_bf16[src_base + 1u]);
        float x2 = ferrite_bf16_to_f32(v_bf16[src_base + 2u]);
        float x3 = ferrite_bf16_to_f32(v_bf16[src_base + 3u]);
        float x4 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 0u]);
        float x5 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 1u]);
        float x6 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 2u]);
        float x7 = ferrite_bf16_to_f32(v_bf16[src_base + 128u + 3u]);

        ferrite_kv_i4r_quant_store(v_pages_i4r + page_off + kv_base * 128u,
                                   v_scales + scale_off + kv_base * 2u,
                                   x0, x1, x2, x3, x4, x5, x6, x7, lane);
    }
}
