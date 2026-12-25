#include "ferrite_common.h"

// Zero-spill QSA paged decode attention for Qwen4-35B-A3B (`head_dim=256, GQA=8, bs=4, i8 KV`)
// with fused sigmoid output gate (`qg` second half!) + FWHT-128 + int8 quantize epilogue.
// Replaces the 256-VGPR / 176 B-spilling, unchained `attn_decode` (`-20` CP barriers/step).
//
// Wave 11 Slice B: dynamic multi-wave split-KV FlashDecoding. The block may
// carry 1..4 Wave32s (`blockDim.x` = 32..128, `n_waves = blockDim.x >> 5`);
// each wave owns the page subset `pi = wave, wave + n_waves, ...` so a
// blockDim=128 launch puts 16 Q heads x 4 waves = 64 Wave32s on the 64 CUs.
// Per-slot KV reads are vectorized: 4 contiguous int8 lanes load as ONE
// uint32 per half-head (2 loads instead of 8 scalar byte loads per slot).
// Multi-wave partials (m, l, o) merge through LDS with the exact
// log-sum-exp FlashDecoding combine; wave 0 applies the sigmoid gate,
// FWHT-128 and int8 quantize. blockDim=32 callers (ferrite_parity Test 8) keep
// the single-wave path: no LDS, no barriers, identical math.
//
// Each Wave32 warp computes 1 query head (32 lanes x 8 dims/lane = 256 head_dim -> 0 B spill!).
extern "C" __global__ __launch_bounds__(128)
void ferrite_attn_qsa_decode_h256_gqa8_bs4_i8(
    const uint16_t* __restrict__ q_bf16,      // [T, 16, 256] query
    const uint16_t* __restrict__ qg_bf16,     // [T, 16, 256] output gate (second half of q_proj!)
    const int8_t* __restrict__ k_pages_i8,    // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,       // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,    // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,       // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, max_sel_pages]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    int8_t* __restrict__ out_i8,              // [T, 16, 256] rotated int8 for o_proj
    float* __restrict__ out_scales,           // [T, 16, 2] per-128-K scales
    float attn_scale
) {
    const uint32_t q_head = blockIdx.x;       // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_waves = blockDim.x >> 5; // 1..4 Wave32s per block
    const uint32_t kv_head = q_head >> 3;     // GQA = 8 (16Q / 2KV)

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    // Split 256 dims into low-128 (d0..d3) and high-128 (d4..d7) so FWHT-128 runs directly in registers!
    // Every wave loads the same q0..q7 (read-only L1 broadcast) and scales by attn_scale.
    const float q0 = ferrite_bf16_to_f32(q_bf16[q_base + 0u]) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(q_bf16[q_base + 1u]) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(q_bf16[q_base + 2u]) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(q_bf16[q_base + 3u]) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 0u]) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 1u]) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 2u]) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 3u]) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;

    // Split-KV: wave w owns pages {w, w + n_waves, ...}. Each wave keeps its own
    // online-softmax partial (m_run, l_run, o0..o7) — merged in LDS below.
    for (uint32_t pi = wave; pi < n_pages; pi += n_waves) {
        const uint32_t page = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi]));
        #pragma unroll 1
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint64_t kv_sc_idx = (static_cast<uint64_t>(page) * 2u + kv_head) * 4u + s;
            const uint64_t kv_base = kv_sc_idx * 256u + lane * 4u;
            const float ksc = k_scales[kv_sc_idx];
            const float vsc = v_scales[kv_sc_idx];

            // Vectorized KV: 4 contiguous int8 bytes = ONE uint32 load per half-head.
            const uint32_t kw_lo = reinterpret_cast<const uint32_t*>(k_pages_i8)[kv_base >> 2];
            const uint32_t kw_hi = reinterpret_cast<const uint32_t*>(k_pages_i8)[(kv_base >> 2) + 32u];
            const uint32_t vw_lo = reinterpret_cast<const uint32_t*>(v_pages_i8)[kv_base >> 2];
            const uint32_t vw_hi = reinterpret_cast<const uint32_t*>(v_pages_i8)[(kv_base >> 2) + 32u];

            float dot = 0.0f;
            dot = fmaf(q0, static_cast<float>(static_cast<int8_t>((kw_lo >> 0u) & 0xFFu)), dot);
            dot = fmaf(q1, static_cast<float>(static_cast<int8_t>((kw_lo >> 8u) & 0xFFu)), dot);
            dot = fmaf(q2, static_cast<float>(static_cast<int8_t>((kw_lo >> 16u) & 0xFFu)), dot);
            dot = fmaf(q3, static_cast<float>(static_cast<int8_t>((kw_lo >> 24u) & 0xFFu)), dot);
            dot = fmaf(q4, static_cast<float>(static_cast<int8_t>((kw_hi >> 0u) & 0xFFu)), dot);
            dot = fmaf(q5, static_cast<float>(static_cast<int8_t>((kw_hi >> 8u) & 0xFFu)), dot);
            dot = fmaf(q6, static_cast<float>(static_cast<int8_t>((kw_hi >> 16u) & 0xFFu)), dot);
            dot = fmaf(q7, static_cast<float>(static_cast<int8_t>((kw_hi >> 24u) & 0xFFu)), dot);
            const float score = wave32_reduce_sum(dot) * ksc;

            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float pv = p * vsc;

            o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 0u) & 0xFFu)), o0 * alpha);
            o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 8u) & 0xFFu)), o1 * alpha);
            o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 16u) & 0xFFu)), o2 * alpha);
            o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 24u) & 0xFFu)), o3 * alpha);
            o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 0u) & 0xFFu)), o4 * alpha);
            o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 8u) & 0xFFu)), o5 * alpha);
            o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 16u) & 0xFFu)), o6 * alpha);
            o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 24u) & 0xFFu)), o7 * alpha);
            m_run = m_new;
        }
    }

    // Exact FlashDecoding log-sum-exp merge across waves (ONLY when n_waves > 1).
    // ~4.1 KiB static LDS: s_m/s_l partial stats + per-wave unnormalized outputs.
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    float m_all = m_run;
    float l_all = l_run;
    if (n_waves > 1u) {
        if (lane == 0u) {
            s_m[wave] = m_run;
            s_l[wave] = l_run;
        }
        // lane*4+j = low-128 dims, 128+lane*4+j = high-128 dims (same split as q_base).
        s_o[wave][lane * 4u + 0u] = o0;
        s_o[wave][lane * 4u + 1u] = o1;
        s_o[wave][lane * 4u + 2u] = o2;
        s_o[wave][lane * 4u + 3u] = o3;
        s_o[wave][128u + lane * 4u + 0u] = o4;
        s_o[wave][128u + lane * 4u + 1u] = o5;
        s_o[wave][128u + lane * 4u + 2u] = o6;
        s_o[wave][128u + lane * 4u + 3u] = o7;
        __syncthreads();

        if (wave == 0u) {
            // m_all = max_w(s_m[w]); l_all/o_all = sum_w partial * exp(s_m[w] - m_all).
            m_all = -1e30f;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                m_all = fmaxf(m_all, s_m[w]);
            }
            l_all = 0.0f;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    l_all += s_l[w] * __expf(s_m[w] - m_all);
                }
            }
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    const float alpha_w = __expf(s_m[w] - m_all);
                    a0 += s_o[w][lane * 4u + 0u] * alpha_w;
                    a1 += s_o[w][lane * 4u + 1u] * alpha_w;
                    a2 += s_o[w][lane * 4u + 2u] * alpha_w;
                    a3 += s_o[w][lane * 4u + 3u] * alpha_w;
                    a4 += s_o[w][128u + lane * 4u + 0u] * alpha_w;
                    a5 += s_o[w][128u + lane * 4u + 1u] * alpha_w;
                    a6 += s_o[w][128u + lane * 4u + 2u] * alpha_w;
                    a7 += s_o[w][128u + lane * 4u + 3u] * alpha_w;
                }
            }
            o0 = a0; o1 = a1; o2 = a2; o3 = a3;
            o4 = a4; o5 = a5; o6 = a6; o7 = a7;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_all, 1e-12f);
    // Wave-0 output gate: sigmoid from `qg_bf16` (second half of q_proj!), then
    // fused FWHT-128 + int8 quantize for both 128-element halves into o_proj input.
    // Only wave 0 writes the output (single-wave launches are all wave 0).
    if (wave == 0u) {
        o0 = (o0 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 0u])));
        o1 = (o1 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 1u])));
        o2 = (o2 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 2u])));
        o3 = (o3 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 3u])));
        o4 = (o4 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 128u + 0u])));
        o5 = (o5 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 128u + 1u])));
        o6 = (o6 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 128u + 2u])));
        o7 = (o7 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[q_base + 128u + 3u])));

        ferrite_fwht128_wave32(o0, o1, o2, o3);
        const float amax_lo = wave32_reduce_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
        const float inv_lo = 127.0f / fmaxf(amax_lo, 1e-12f);
        out_i8[q_base + 0u] = static_cast<int8_t>(__float2int_rn(o0 * inv_lo));
        out_i8[q_base + 1u] = static_cast<int8_t>(__float2int_rn(o1 * inv_lo));
        out_i8[q_base + 2u] = static_cast<int8_t>(__float2int_rn(o2 * inv_lo));
        out_i8[q_base + 3u] = static_cast<int8_t>(__float2int_rn(o3 * inv_lo));

        ferrite_fwht128_wave32(o4, o5, o6, o7);
        const float amax_hi = wave32_reduce_max(fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
        const float inv_hi = 127.0f / fmaxf(amax_hi, 1e-12f);
        out_i8[q_base + 128u + 0u] = static_cast<int8_t>(__float2int_rn(o4 * inv_hi));
        out_i8[q_base + 128u + 1u] = static_cast<int8_t>(__float2int_rn(o5 * inv_hi));
        out_i8[q_base + 128u + 2u] = static_cast<int8_t>(__float2int_rn(o6 * inv_hi));
        out_i8[q_base + 128u + 3u] = static_cast<int8_t>(__float2int_rn(o7 * inv_hi));

        if (lane == 0u) {
            const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
            out_scales[sc_base + 0u] = fmaxf(amax_lo, 1e-12f) / 127.0f;
            out_scales[sc_base + 1u] = fmaxf(amax_hi, 1e-12f) / 127.0f;
        }
    }
}
// ============================================================================
// Wave 23A — EXACT causal paged QSA attention for Qwen4-35B-A3B
// (`head_dim=256, GQA=8, bs=4, i8 KV`), verified against libref's
// `attn_paged` causal visibility (key j visible iff j <= the query's own
// position) on the real blk.3 tensors. Supports BOTH T=1 decode and T>1
// causal prefill: every token attends only to keys 0..=positions[tok], the
// causal mask cutting partial pages at the query's own position.
//
// Exact-math deltas vs `ferrite_attn_qsa_decode_h256_gqa8_bs4_i8` above:
//   1. The per-token causal mask (j = page*4 + slot <= positions[tok]); the
//      non-exact decode kernel trusts `num_sel_pages` to carry it.
//   2. The output gate is read from the INTERLEAVED attn_qg projection
//      [T, n_q_heads, 512] — the SECOND half of each head's pair
//      (rad_block_attn_gated_q.h), not a separate gate plane.
//   3. Single Wave32 per (head, token), no split-KV merge: one online
//      softmax chain per output row, the reference's fixed key order.
//
// Math (reference attn_paged + gate + fwht quant chain): score = (q *
// attn_scale) . k_codes * k_scale per visible key; online softmax max/sum
// over keys in (page, slot) order; o = sum / l; o *= sigmoid(gate);
// FWHT-128 per 128 half; symmetric i8 with scale = amax/127 (fmax 1e-12).
//
// Geometry: grid (n_q_heads, T), block 32 (Wave32). 32 lanes x 8 dims =
// 256 head_dim in scalar VGPRs: 0 B private segment, 0 spills.
// ============================================================================
__device__ __forceinline__ float qsa_dpp_xor1_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float qsa_dpp_xor2_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float qsa_dpp_xor4_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float qsa_dpp_xor8_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float qsa_dpp_xor16_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float qsa_dpp_reduce_sum(float v) {
    v += qsa_dpp_xor16_f(v);
    v += qsa_dpp_xor8_f(v);
    v += qsa_dpp_xor4_f(v);
    v += qsa_dpp_xor2_f(v);
    v += qsa_dpp_xor1_f(v);
    return v;
}

__device__ __forceinline__ float qsa_dpp_reduce_max(float v) {
    v = fmaxf(v, qsa_dpp_xor16_f(v));
    v = fmaxf(v, qsa_dpp_xor8_f(v));
    v = fmaxf(v, qsa_dpp_xor4_f(v));
    v = fmaxf(v, qsa_dpp_xor2_f(v));
    v = fmaxf(v, qsa_dpp_xor1_f(v));
    return v;
}

__device__ __forceinline__ void qsa_fwht128_dpp(float &v0, float &v1, float &v2, float &v3, uint32_t lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    {
        const float s = (lane & 1u) ? -1.0f : 1.0f;
        float p0 = qsa_dpp_xor1_f(v0), p1 = qsa_dpp_xor1_f(v1);
        float p2 = qsa_dpp_xor1_f(v2), p3 = qsa_dpp_xor1_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2u) ? -1.0f : 1.0f;
        float p0 = qsa_dpp_xor2_f(v0), p1 = qsa_dpp_xor2_f(v1);
        float p2 = qsa_dpp_xor2_f(v2), p3 = qsa_dpp_xor2_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4u) ? -1.0f : 1.0f;
        float p0 = qsa_dpp_xor4_f(v0), p1 = qsa_dpp_xor4_f(v1);
        float p2 = qsa_dpp_xor4_f(v2), p3 = qsa_dpp_xor4_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8u) ? -1.0f : 1.0f;
        float p0 = qsa_dpp_xor8_f(v0), p1 = qsa_dpp_xor8_f(v1);
        float p2 = qsa_dpp_xor8_f(v2), p3 = qsa_dpp_xor8_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16u) ? -1.0f : 1.0f;
        float p0 = qsa_dpp_xor16_f(v0), p1 = qsa_dpp_xor16_f(v1);
        float p2 = qsa_dpp_xor16_f(v2), p3 = qsa_dpp_xor16_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

__device__ __forceinline__ float qsa_dot8(
    float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7,
    uint32_t kw_lo, uint32_t kw_hi
) {
    float dot = 0.0f;
    dot = fmaf(q0, static_cast<float>(static_cast<int8_t>((kw_lo >> 0u) & 0xFFu)), dot);
    dot = fmaf(q1, static_cast<float>(static_cast<int8_t>((kw_lo >> 8u) & 0xFFu)), dot);
    dot = fmaf(q2, static_cast<float>(static_cast<int8_t>((kw_lo >> 16u) & 0xFFu)), dot);
    dot = fmaf(q3, static_cast<float>(static_cast<int8_t>((kw_lo >> 24u) & 0xFFu)), dot);
    dot = fmaf(q4, static_cast<float>(static_cast<int8_t>((kw_hi >> 0u) & 0xFFu)), dot);
    dot = fmaf(q5, static_cast<float>(static_cast<int8_t>((kw_hi >> 8u) & 0xFFu)), dot);
    dot = fmaf(q6, static_cast<float>(static_cast<int8_t>((kw_hi >> 16u) & 0xFFu)), dot);
    dot = fmaf(q7, static_cast<float>(static_cast<int8_t>((kw_hi >> 24u) & 0xFFu)), dot);
    return dot;
}

__device__ __forceinline__ void qsa_update_slot(
    float score, float vsc, uint32_t vw_lo, uint32_t vw_hi,
    float &m_run, float &l_run,
    float &o0, float &o1, float &o2, float &o3,
    float &o4, float &o5, float &o6, float &o7
) {
    const float m_new = fmaxf(m_run, score);
    const float alpha = __expf(m_run - m_new);
    const float p = __expf(score - m_new);
    l_run = l_run * alpha + p;
    const float pv = p * vsc;

    o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 0u) & 0xFFu)), o0 * alpha);
    o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 8u) & 0xFFu)), o1 * alpha);
    o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 16u) & 0xFFu)), o2 * alpha);
    o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 24u) & 0xFFu)), o3 * alpha);
    o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 0u) & 0xFFu)), o4 * alpha);
    o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 8u) & 0xFFu)), o5 * alpha);
    o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 16u) & 0xFFu)), o6 * alpha);
    o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 24u) & 0xFFu)), o7 * alpha);
    m_run = m_new;
}

// Wave 79C — register-resident page buffer + load/compute helpers shared by
// the serial exact kernels and the split-KV probe. All member indices are
// constant, so the buffers stay in VGPRs (0 B private segment); struct copies
// are register moves.
namespace {
struct QsaPageBuf {
    uint32_t page;
    float4 ksc, vsc;
    uint32_t kw[8];   // per slot s: kw[2s] = lo word, kw[2s+1] = hi word
    uint32_t vw[8];
};

// Load page `pi` (4 K + V slot rows + both scale float4s) into `b`; zero-fill
// when pi >= n_pages (the caller never computes a zero-filled buffer: the
// loop bound stops before it).
__device__ __forceinline__ void qsa_load_page(
    QsaPageBuf& b, uint32_t pi, uint32_t n_pages, const int32_t* pages,
    uint32_t kv_head, const uint32_t* k32, const uint32_t* v32,
    const float* ks, const float* vs, uint32_t lane)
{
    if (pi < n_pages) {
        b.page = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi]));
        const uint64_t scp = (static_cast<uint64_t>(b.page) * 2u + kv_head) * 4u;
        b.ksc = *reinterpret_cast<const float4*>(ks + scp);
        b.vsc = *reinterpret_cast<const float4*>(vs + scp);
        const uint64_t wb = scp * 64u + lane;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            b.kw[s * 2u + 0u] = k32[wb + s * 64u];
            b.kw[s * 2u + 1u] = k32[wb + s * 64u + 32u];
            b.vw[s * 2u + 0u] = v32[wb + s * 64u];
            b.vw[s * 2u + 1u] = v32[wb + s * 64u + 32u];
        }
    } else {
        b.page = 0u;
        b.ksc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b.vsc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) { b.kw[j] = 0u; b.vw[j] = 0u; }
    }
}

// Online-softmax pass over one loaded page: 4 slot dots + DPP reduces +
// causal-masked qsa_update_slot calls, in the historical (page, slot) order
// (bit-exact vs the Wave 68C body).
__device__ __forceinline__ void qsa_compute_page(
    const QsaPageBuf& b, uint32_t pos_q,
    float q0, float q1, float q2, float q3, float q4, float q5, float q6, float q7,
    float& m_run, float& l_run,
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7)
{
    const float d0 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, b.kw[0u], b.kw[1u]);
    const float d1 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, b.kw[2u], b.kw[3u]);
    const float d2 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, b.kw[4u], b.kw[5u]);
    const float d3 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, b.kw[6u], b.kw[7u]);

    const float s0 = qsa_dpp_reduce_sum(d0) * b.ksc.x;
    const float s1 = qsa_dpp_reduce_sum(d1) * b.ksc.y;
    const float s2 = qsa_dpp_reduce_sum(d2) * b.ksc.z;
    const float s3 = qsa_dpp_reduce_sum(d3) * b.ksc.w;

    const uint32_t j0 = b.page * 4u;
    if (j0 + 0u <= pos_q) qsa_update_slot(s0, b.vsc.x, b.vw[0u], b.vw[1u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 1u <= pos_q) qsa_update_slot(s1, b.vsc.y, b.vw[2u], b.vw[3u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 2u <= pos_q) qsa_update_slot(s2, b.vsc.z, b.vw[4u], b.vw[5u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 3u <= pos_q) qsa_update_slot(s3, b.vsc.w, b.vw[6u], b.vw[7u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
}

// ---------------------------------------------------------------------------
// Tier 3A — i4r (rotated 4-bit) page decode. The store kernel
// (`ferrite_qknorm_rope_kv.hip::ferrite_qknorm_rope_kv_store_i4r`) rotates
// each 128-half with the register-only FWHT-128 and packs symmetric 4-bit
// codes (2 per byte, [-8, 7]) with one f32 scale per 128-half. The Sylvester
// FWHT is symmetric with H * H = 128 * I, so the read path rotates Q ONCE
// (folding attn_scale / 128 into q) and dots in the code domain exactly like
// the i8 path; the V accumulator lands in the rotated domain and is
// un-rotated once (FWHT + 1/128) before the shared i8 epilogue.
//
// Page layout per token slot per KV head per tensor (K or V):
//   codes:  128 B at row ((page * 2 + kvh) * 4 + slot); byte b holds rotated
//           dims 2b (low nibble) and 2b + 1 (high nibble), two's complement.
//   scales: 2 f32 at ((page * 2 + kvh) * 4 + slot) * 2: [lo half, hi half],
//           each amax / 7 of the rotated 128-half.
// ---------------------------------------------------------------------------
struct QsaPageBuf4r {
    uint32_t page;
    float2 ksc[4];  // per slot: (lo-half scale, hi-half scale)
    float2 vsc[4];
    uint32_t kw[8]; // per slot s: kw[2s] = lo-half codes, kw[2s+1] = hi-half
    uint32_t vw[8];
};

// Sign-extended 4-bit code `nib` (0..7) of `u` as an int8 byte value.
__device__ __forceinline__ uint32_t qsa4_sext(uint32_t u, uint32_t nib) {
    return static_cast<uint32_t>(static_cast<int32_t>(u << (28u - 4u * nib)) >> 28) & 0xFFu;
}

// Unpack the 8 nibbles one lane owns (rotated dims lane*4..lane*4+3 and
// 128+lane*4..128+lane*4+3) from `u` (bytes 2*lane, 2*lane+1, 64+2*lane,
// 64+2*lane+1 of the 128 B code row) into two words of four int8 codes.
__device__ __forceinline__ void qsa4_unpack8(
    uint32_t u, uint32_t& lo_codes, uint32_t& hi_codes)
{
    lo_codes = qsa4_sext(u, 0u) | (qsa4_sext(u, 1u) << 8u)
             | (qsa4_sext(u, 2u) << 16u) | (qsa4_sext(u, 3u) << 24u);
    hi_codes = qsa4_sext(u, 4u) | (qsa4_sext(u, 5u) << 8u)
             | (qsa4_sext(u, 6u) << 16u) | (qsa4_sext(u, 7u) << 24u);
}

// Load page `pi` (4 K + V i4r slot rows + both 2-f32-per-slot scale planes)
// into `b`; zero-fill when pi >= n_pages (same contract as qsa_load_page).
__device__ __forceinline__ void qsa4_load_page(
    QsaPageBuf4r& b, uint32_t pi, uint32_t n_pages, const int32_t* pages,
    uint32_t kv_head, const uint8_t* krows, const uint8_t* vrows,
    const float* ks, const float* vs, uint32_t lane)
{
    if (pi < n_pages) {
        b.page = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi]));
        const uint32_t scp = (b.page * 2u + kv_head) * 4u;
        const uint32_t uoff = 2u * lane;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t rb = (scp + s) * 128u + uoff;
            const uint32_t ku = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(krows + rb))
                            | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(krows + rb + 64u)) << 16u);
            const uint32_t vu = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(vrows + rb))
                            | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(vrows + rb + 64u)) << 16u);
            qsa4_unpack8(ku, b.kw[s * 2u + 0u], b.kw[s * 2u + 1u]);
            qsa4_unpack8(vu, b.vw[s * 2u + 0u], b.vw[s * 2u + 1u]);
            b.ksc[s] = *reinterpret_cast<const float2*>(ks + (scp + s) * 2u);
            b.vsc[s] = *reinterpret_cast<const float2*>(vs + (scp + s) * 2u);
        }
    } else {
        b.page = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            b.ksc[s] = make_float2(0.0f, 0.0f);
            b.vsc[s] = make_float2(0.0f, 0.0f);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) { b.kw[j] = 0u; b.vw[j] = 0u; }
    }
}

// Online-softmax update for one i4r slot: V scales differ per half, so the
// rotated-domain accumulator takes pv_lo / pv_hi on the lo / hi code words.
__device__ __forceinline__ void qsa4_update_slot(
    float score, float vsc_lo, float vsc_hi,
    uint32_t vw_lo, uint32_t vw_hi,
    float &m_run, float &l_run,
    float &o0, float &o1, float &o2, float &o3,
    float &o4, float &o5, float &o6, float &o7
) {
    const float m_new = fmaxf(m_run, score);
    const float alpha = __expf(m_run - m_new);
    const float p = __expf(score - m_new);
    l_run = l_run * alpha + p;
    const float pl = p * vsc_lo;
    const float ph = p * vsc_hi;

    o0 = fmaf(pl, static_cast<float>(static_cast<int8_t>((vw_lo >> 0u) & 0xFFu)), o0 * alpha);
    o1 = fmaf(pl, static_cast<float>(static_cast<int8_t>((vw_lo >> 8u) & 0xFFu)), o1 * alpha);
    o2 = fmaf(pl, static_cast<float>(static_cast<int8_t>((vw_lo >> 16u) & 0xFFu)), o2 * alpha);
    o3 = fmaf(pl, static_cast<float>(static_cast<int8_t>((vw_lo >> 24u) & 0xFFu)), o3 * alpha);
    o4 = fmaf(ph, static_cast<float>(static_cast<int8_t>((vw_hi >> 0u) & 0xFFu)), o4 * alpha);
    o5 = fmaf(ph, static_cast<float>(static_cast<int8_t>((vw_hi >> 8u) & 0xFFu)), o5 * alpha);
    o6 = fmaf(ph, static_cast<float>(static_cast<int8_t>((vw_hi >> 16u) & 0xFFu)), o6 * alpha);
    o7 = fmaf(ph, static_cast<float>(static_cast<int8_t>((vw_hi >> 24u) & 0xFFu)), o7 * alpha);
    m_run = m_new;
}

// Online-softmax pass over one loaded i4r page: per-half dots + DPP reduces
// (K scale applied per half after each reduce), causal-masked updates in the
// same (page, slot) order as the i8 path.
__device__ __forceinline__ void qsa4_compute_page(
    const QsaPageBuf4r& b, uint32_t pos_q,
    float q0, float q1, float q2, float q3, float q4, float q5, float q6, float q7,
    float& m_run, float& l_run,
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7)
{
    const float s0 = qsa_dpp_reduce_sum(qsa_dot8(q0, q1, q2, q3, 0, 0, 0, 0, b.kw[0u], 0u)) * b.ksc[0u].x
                   + qsa_dpp_reduce_sum(qsa_dot8(0, 0, 0, 0, q4, q5, q6, q7, 0u, b.kw[1u])) * b.ksc[0u].y;
    const float s1 = qsa_dpp_reduce_sum(qsa_dot8(q0, q1, q2, q3, 0, 0, 0, 0, b.kw[2u], 0u)) * b.ksc[1u].x
                   + qsa_dpp_reduce_sum(qsa_dot8(0, 0, 0, 0, q4, q5, q6, q7, 0u, b.kw[3u])) * b.ksc[1u].y;
    const float s2 = qsa_dpp_reduce_sum(qsa_dot8(q0, q1, q2, q3, 0, 0, 0, 0, b.kw[4u], 0u)) * b.ksc[2u].x
                   + qsa_dpp_reduce_sum(qsa_dot8(0, 0, 0, 0, q4, q5, q6, q7, 0u, b.kw[5u])) * b.ksc[2u].y;
    const float s3 = qsa_dpp_reduce_sum(qsa_dot8(q0, q1, q2, q3, 0, 0, 0, 0, b.kw[6u], 0u)) * b.ksc[3u].x
                   + qsa_dpp_reduce_sum(qsa_dot8(0, 0, 0, 0, q4, q5, q6, q7, 0u, b.kw[7u])) * b.ksc[3u].y;

    const uint32_t j0 = b.page * 4u;
    if (j0 + 0u <= pos_q) qsa4_update_slot(s0, b.vsc[0u].x, b.vsc[0u].y, b.vw[0u], b.vw[1u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 1u <= pos_q) qsa4_update_slot(s1, b.vsc[1u].x, b.vsc[1u].y, b.vw[2u], b.vw[3u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 2u <= pos_q) qsa4_update_slot(s2, b.vsc[2u].x, b.vsc[2u].y, b.vw[4u], b.vw[5u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
    if (j0 + 3u <= pos_q) qsa4_update_slot(s3, b.vsc[3u].x, b.vsc[3u].y, b.vw[6u], b.vw[7u], m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
}

// Un-rotate the accumulated rotated-domain output into the true domain:
// o_true_unnormalized = H(acc_rot) / 128 per 128-half (H * H = 128 * I).
__device__ __forceinline__ void qsa4_unrotate(
    uint32_t lane,
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7)
{
    qsa_fwht128_dpp(o0, o1, o2, o3, lane);
    qsa_fwht128_dpp(o4, o5, o6, o7, lane);
    o0 *= 0.0078125f; o1 *= 0.0078125f; o2 *= 0.0078125f; o3 *= 0.0078125f;
    o4 *= 0.0078125f; o5 *= 0.0078125f; o6 *= 0.0078125f; o7 *= 0.0078125f;
}
} // namespace

__device__ __forceinline__ void qsa_epilogue_dpp_store(
    const uint16_t* __restrict__ qg_bf16,
    uint64_t g_base,
    uint64_t oi8_base,
    uint64_t sc_base,
    uint32_t lane,
    float l_run,
    float o0, float o1, float o2, float o3,
    float o4, float o5, float o6, float o7,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales
) {
    const float inv_l = 1.0f / fmaxf(l_run, 1e-12f);
    const uint2 gl = *reinterpret_cast<const uint2*>(qg_bf16 + g_base);
    const uint2 gh = *reinterpret_cast<const uint2*>(qg_bf16 + g_base + 128u);

    o0 = (o0 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gl.x & 0xFFFFu))));
    o1 = (o1 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gl.x >> 16u))));
    o2 = (o2 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gl.y & 0xFFFFu))));
    o3 = (o3 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gl.y >> 16u))));
    o4 = (o4 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gh.x & 0xFFFFu))));
    o5 = (o5 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gh.x >> 16u))));
    o6 = (o6 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gh.y & 0xFFFFu))));
    o7 = (o7 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(gh.y >> 16u))));

    qsa_fwht128_dpp(o0, o1, o2, o3, lane);
    const float amax_lo = qsa_dpp_reduce_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    const float amax_lo_s = fmaxf(amax_lo, 1e-12f);
    const float inv_lo = 127.0f / amax_lo_s;
    const uint32_t pk_lo =
        (static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o0 * inv_lo))) & 0xFFu) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o1 * inv_lo))) & 0xFFu) << 8u) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o2 * inv_lo))) & 0xFFu) << 16u) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o3 * inv_lo))) & 0xFFu) << 24u);
    *reinterpret_cast<uint32_t*>(out_i8 + oi8_base) = pk_lo;

    qsa_fwht128_dpp(o4, o5, o6, o7, lane);
    const float amax_hi = qsa_dpp_reduce_max(fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
    const float amax_hi_s = fmaxf(amax_hi, 1e-12f);
    const float inv_hi = 127.0f / amax_hi_s;
    const uint32_t pk_hi =
        (static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o4 * inv_hi))) & 0xFFu) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o5 * inv_hi))) & 0xFFu) << 8u) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o6 * inv_hi))) & 0xFFu) << 16u) |
        ((static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(o7 * inv_hi))) & 0xFFu) << 24u);
    *reinterpret_cast<uint32_t*>(out_i8 + oi8_base + 128u) = pk_hi;

    if (lane == 0u) {
        *reinterpret_cast<float2*>(out_scales + sc_base) =
            make_float2(amax_lo_s / 127.0f, amax_hi_s / 127.0f);
    }
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_attn_qsa_exact_i8(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512] (kernel stride 512/token)
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale                           // 1/sqrt(256) = 0.0625
) {
    const uint32_t q_head = blockIdx.x;        // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;      // GQA = 8 (16 Q heads / 2 KV heads)
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8);

    if (n_pages > 0u) {
        // Wave 79C depth-2 prefetch: the per-page compute chain is ~400
        // cycles but a cold paged KV read at n_sel = 512 costs ~1300 cycles,
        // so the Wave 68C depth-1 pipeline leaves every page load ~900
        // cycles short of landing. The pi+2 load is issued BEFORE the pi
        // compute, keeping two page loads in flight; each load gets two
        // pages of compute to land. Bit-exact: the (page, slot) compute and
        // update order is unchanged, only the load issue schedule moves.
        QsaPageBuf cur, nxt, nxt2;
        qsa_load_page(cur, 0u, n_pages, pages, kv_head, k32, v32, k_scales, v_scales, lane);
        qsa_load_page(nxt, 1u, n_pages, pages, kv_head, k32, v32, k_scales, v_scales, lane);
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            qsa_load_page(nxt2, pi + 2u, n_pages, pages, kv_head, k32, v32, k_scales, v_scales, lane);
            qsa_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                             m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
            nxt = nxt2;
        }
    }

    const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_run, o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// ============================================================================
// Wave 30B — grid.z multiseq companion for LOCKSTEP BATCHED DECODE.
//
// The Wave 29A dispatch replicated the exact QSA attention launch once per
// sequence (grid (16, 1), the packer offsetting every per-seq plane). This
// companion folds the C launches into ONE parallel launch: `seq =
// blockIdx.z`, grid (n_q_heads, 1, n_seqs), block 32 (Wave32). The
// per-seq arithmetic is ferrite_attn_qsa_exact_i8's chain VERBATIM (bit-exact
// 0.000e0); the per-seq plane bases are UNOFFSET and indexed by
// `seq * <stride>`:
//   q_normed [n_seqs, n_q * 256], qg [n_seqs, n_q * 512]
//   selected_pages [n_seqs, 512] i32, num_sel_pages / positions [n_seqs] u32
//   k/v pages + scales: per-(layer, seq) KV pool slots; the host passes the
//     LAYER base (qsa_idx * carved_ns * layer bytes) and the kernel adds
//     seq * pool_row BYTES / seq * scale_row f32 ELEMENTS.
//   out_i8 = norm_i8 [n_seqs, norm_width] (row pitch norm_row BYTES),
//   out_scales = norm_scales [n_seqs, norm_width/128] (row pitch scales_row
//     f32 ELEMENTS).
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_attn_qsa_exact_i8_multiseq(
    const uint16_t* __restrict__ q_bf16,       // normed + rotated queries; row pitch qn_row
    const uint16_t* __restrict__ qg_bf16,      // interleaved q|gate; row pitch qg_row
    const int8_t* __restrict__ k_pages_i8,     // LAYER base; seq slot += seq * pool_row
    const float* __restrict__ k_scales,        // LAYER base; seq slot += seq * scale_row
    const int8_t* __restrict__ v_pages_i8,     // LAYER base; seq slot += seq * pool_row
    const float* __restrict__ v_scales,        // LAYER base; seq slot += seq * scale_row
    const int32_t* __restrict__ selected_pages,// base; seq row pitch sel_row
    const uint32_t* __restrict__ num_sel_pages,// base; seq index seq * perseq_row
    const uint32_t* __restrict__ positions,    // base; seq index seq * perseq_row
    int8_t* __restrict__ out_i8,               // norm_i8 base; row pitch norm_row
    float* __restrict__ out_scales,            // norm_scales base; row pitch scales_row
    float attn_scale,
    uint64_t qn_row,                           // elements per seq row (n_q * 256)
    uint64_t qg_row,                           // elements per seq row (n_q * 512)
    uint64_t sel_row,                          // i32 elements per seq (512)
    uint64_t perseq_row,                       // u32 elements per seq (1)
    uint64_t pool_row,                         // BYTES per (layer, seq) KV page pool
    uint64_t scale_row,                        // f32 ELEMENTS per (layer, seq) scale pool
    uint64_t norm_row,                         // BYTES per seq row of out_i8
    uint64_t scales_row,                       // f32 ELEMENTS per seq row of out_scales
    uint64_t tok_row                           // Wave 40A: row-plane rows per seq
) {
    const uint32_t q_head = blockIdx.x;        // 0..15
    const uint32_t seq = blockIdx.z;           // lockstep sequence
    const uint32_t tok = ferrite_block_y();
    const uint32_t row = seq * tok_row + tok;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;      // GQA = 8 (16 Q heads / 2 KV heads)
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[row * perseq_row]);

    const uint64_t q_base = static_cast<uint64_t>(row) * qn_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const uint64_t oi8_base = static_cast<uint64_t>(row) * norm_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[row * perseq_row]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(row) * sel_row;
    const uint64_t page_off = seq * pool_row;
    const uint64_t scale_off = seq * scale_row;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8 + page_off);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8 + page_off);
    const float* ks_base = k_scales + scale_off;
    const float* vs_base = v_scales + scale_off;

    if (n_pages > 0u) {
        // Wave 79C depth-2 prefetch (see ferrite_attn_qsa_exact_i8): bit-exact,
        // only the load issue schedule moves.
        QsaPageBuf cur, nxt, nxt2;
        qsa_load_page(cur, 0u, n_pages, pages, kv_head, k32, v32, ks_base, vs_base, lane);
        qsa_load_page(nxt, 1u, n_pages, pages, kv_head, k32, v32, ks_base, vs_base, lane);
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            qsa_load_page(nxt2, pi + 2u, n_pages, pages, kv_head, k32, v32, ks_base, vs_base, lane);
            qsa_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                             m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
            nxt = nxt2;
        }
    }

    const uint64_t g_base = static_cast<uint64_t>(row) * qg_row
        + static_cast<uint64_t>(q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = static_cast<uint64_t>(row) * scales_row
        + static_cast<uint64_t>(q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, oi8_base, sc_base, lane, l_run, o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// ============================================================================
// Wave 68C — Probe-only _pre baselines and DPP/vectorized/pipelined candidates
// ============================================================================

extern "C" __global__ __launch_bounds__(32)
void ferrite_w68c_attn_qsa_exact_i8_pre(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ qg_bf16,
    const int8_t* __restrict__ k_pages_i8,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages_i8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_pages,
    const uint32_t* __restrict__ num_sel_pages,
    const uint32_t* __restrict__ positions,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    float attn_scale
) {
    const uint32_t q_head = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const float q0 = ferrite_bf16_to_f32(q_bf16[q_base + 0u]) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(q_bf16[q_base + 1u]) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(q_bf16[q_base + 2u]) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(q_bf16[q_base + 3u]) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 0u]) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 1u]) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 2u]) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 3u]) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;

    for (uint32_t pi = 0u; pi < n_pages; ++pi) {
        const uint32_t page = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi]));
        #pragma unroll 1
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t j = page * 4u + s;
            if (j > pos_q) continue;

            const uint64_t kv_sc_idx = (static_cast<uint64_t>(page) * 2u + kv_head) * 4u + s;
            const uint64_t kv_base = kv_sc_idx * 256u + lane * 4u;
            const float ksc = k_scales[kv_sc_idx];
            const float vsc = v_scales[kv_sc_idx];

            const uint32_t kw_lo = reinterpret_cast<const uint32_t*>(k_pages_i8)[kv_base >> 2];
            const uint32_t kw_hi = reinterpret_cast<const uint32_t*>(k_pages_i8)[(kv_base >> 2) + 32u];
            const uint32_t vw_lo = reinterpret_cast<const uint32_t*>(v_pages_i8)[kv_base >> 2];
            const uint32_t vw_hi = reinterpret_cast<const uint32_t*>(v_pages_i8)[(kv_base >> 2) + 32u];

            float dot = 0.0f;
            dot = fmaf(q0, static_cast<float>(static_cast<int8_t>((kw_lo >> 0u) & 0xFFu)), dot);
            dot = fmaf(q1, static_cast<float>(static_cast<int8_t>((kw_lo >> 8u) & 0xFFu)), dot);
            dot = fmaf(q2, static_cast<float>(static_cast<int8_t>((kw_lo >> 16u) & 0xFFu)), dot);
            dot = fmaf(q3, static_cast<float>(static_cast<int8_t>((kw_lo >> 24u) & 0xFFu)), dot);
            dot = fmaf(q4, static_cast<float>(static_cast<int8_t>((kw_hi >> 0u) & 0xFFu)), dot);
            dot = fmaf(q5, static_cast<float>(static_cast<int8_t>((kw_hi >> 8u) & 0xFFu)), dot);
            dot = fmaf(q6, static_cast<float>(static_cast<int8_t>((kw_hi >> 16u) & 0xFFu)), dot);
            dot = fmaf(q7, static_cast<float>(static_cast<int8_t>((kw_hi >> 24u) & 0xFFu)), dot);
            const float score = wave32_reduce_sum(dot) * ksc;

            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float pv = p * vsc;

            o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 0u) & 0xFFu)), o0 * alpha);
            o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 8u) & 0xFFu)), o1 * alpha);
            o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 16u) & 0xFFu)), o2 * alpha);
            o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 24u) & 0xFFu)), o3 * alpha);
            o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 0u) & 0xFFu)), o4 * alpha);
            o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 8u) & 0xFFu)), o5 * alpha);
            o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 16u) & 0xFFu)), o6 * alpha);
            o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 24u) & 0xFFu)), o7 * alpha);
            m_run = m_new;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_run, 1e-12f);
    const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
    o0 = (o0 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 0u])));
    o1 = (o1 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 1u])));
    o2 = (o2 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 2u])));
    o3 = (o3 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 3u])));
    o4 = (o4 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 0u])));
    o5 = (o5 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 1u])));
    o6 = (o6 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 2u])));
    o7 = (o7 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 3u])));

    ferrite_fwht128_wave32(o0, o1, o2, o3);
    const float amax_lo = wave32_reduce_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    const float inv_lo = 127.0f / fmaxf(amax_lo, 1e-12f);
    out_i8[q_base + 0u] = static_cast<int8_t>(__float2int_rn(o0 * inv_lo));
    out_i8[q_base + 1u] = static_cast<int8_t>(__float2int_rn(o1 * inv_lo));
    out_i8[q_base + 2u] = static_cast<int8_t>(__float2int_rn(o2 * inv_lo));
    out_i8[q_base + 3u] = static_cast<int8_t>(__float2int_rn(o3 * inv_lo));

    ferrite_fwht128_wave32(o4, o5, o6, o7);
    const float amax_hi = wave32_reduce_max(fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
    const float inv_hi = 127.0f / fmaxf(amax_hi, 1e-12f);
    out_i8[q_base + 128u + 0u] = static_cast<int8_t>(__float2int_rn(o4 * inv_hi));
    out_i8[q_base + 128u + 1u] = static_cast<int8_t>(__float2int_rn(o5 * inv_hi));
    out_i8[q_base + 128u + 2u] = static_cast<int8_t>(__float2int_rn(o6 * inv_hi));
    out_i8[q_base + 128u + 3u] = static_cast<int8_t>(__float2int_rn(o7 * inv_hi));

    if (lane == 0u) {
        const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
        out_scales[sc_base + 0u] = fmaxf(amax_lo, 1e-12f) / 127.0f;
        out_scales[sc_base + 1u] = fmaxf(amax_hi, 1e-12f) / 127.0f;
    }
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_w68c_attn_qsa_exact_i8_multiseq_pre(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ qg_bf16,
    const int8_t* __restrict__ k_pages_i8,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages_i8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_pages,
    const uint32_t* __restrict__ num_sel_pages,
    const uint32_t* __restrict__ positions,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    float attn_scale,
    uint64_t qn_row,
    uint64_t qg_row,
    uint64_t sel_row,
    uint64_t perseq_row,
    uint64_t pool_row,
    uint64_t scale_row,
    uint64_t norm_row,
    uint64_t scales_row,
    uint64_t tok_row
) {
    const uint32_t q_head = blockIdx.x;
    const uint32_t seq = blockIdx.z;
    const uint32_t tok = ferrite_block_y();
    const uint32_t row = seq * tok_row + tok;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[row * perseq_row]);

    const uint64_t q_base = static_cast<uint64_t>(row) * qn_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const uint64_t oi8_base = static_cast<uint64_t>(row) * norm_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const float q0 = ferrite_bf16_to_f32(q_bf16[q_base + 0u]) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(q_bf16[q_base + 1u]) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(q_bf16[q_base + 2u]) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(q_bf16[q_base + 3u]) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 0u]) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 1u]) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 2u]) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 3u]) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[row * perseq_row]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(row) * sel_row;
    const uint64_t page_off = seq * pool_row;
    const uint64_t scale_off = seq * scale_row;

    for (uint32_t pi = 0u; pi < n_pages; ++pi) {
        const uint32_t page = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi]));
        #pragma unroll 1
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t j = page * 4u + s;
            if (j > pos_q) continue;

            const uint64_t kv_sc_idx = (static_cast<uint64_t>(page) * 2u + kv_head) * 4u + s;
            const uint64_t kv_base = kv_sc_idx * 256u + lane * 4u;
            const float ksc = k_scales[scale_off + kv_sc_idx];
            const float vsc = v_scales[scale_off + kv_sc_idx];

            const uint32_t kw_lo = reinterpret_cast<const uint32_t*>(k_pages_i8 + page_off)[kv_base >> 2];
            const uint32_t kw_hi = reinterpret_cast<const uint32_t*>(k_pages_i8 + page_off)[(kv_base >> 2) + 32u];
            const uint32_t vw_lo = reinterpret_cast<const uint32_t*>(v_pages_i8 + page_off)[kv_base >> 2];
            const uint32_t vw_hi = reinterpret_cast<const uint32_t*>(v_pages_i8 + page_off)[(kv_base >> 2) + 32u];

            float dot = 0.0f;
            dot = fmaf(q0, static_cast<float>(static_cast<int8_t>((kw_lo >> 0u) & 0xFFu)), dot);
            dot = fmaf(q1, static_cast<float>(static_cast<int8_t>((kw_lo >> 8u) & 0xFFu)), dot);
            dot = fmaf(q2, static_cast<float>(static_cast<int8_t>((kw_lo >> 16u) & 0xFFu)), dot);
            dot = fmaf(q3, static_cast<float>(static_cast<int8_t>((kw_lo >> 24u) & 0xFFu)), dot);
            dot = fmaf(q4, static_cast<float>(static_cast<int8_t>((kw_hi >> 0u) & 0xFFu)), dot);
            dot = fmaf(q5, static_cast<float>(static_cast<int8_t>((kw_hi >> 8u) & 0xFFu)), dot);
            dot = fmaf(q6, static_cast<float>(static_cast<int8_t>((kw_hi >> 16u) & 0xFFu)), dot);
            dot = fmaf(q7, static_cast<float>(static_cast<int8_t>((kw_hi >> 24u) & 0xFFu)), dot);
            const float score = wave32_reduce_sum(dot) * ksc;

            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float pv = p * vsc;

            o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 0u) & 0xFFu)), o0 * alpha);
            o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 8u) & 0xFFu)), o1 * alpha);
            o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 16u) & 0xFFu)), o2 * alpha);
            o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_lo >> 24u) & 0xFFu)), o3 * alpha);
            o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 0u) & 0xFFu)), o4 * alpha);
            o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 8u) & 0xFFu)), o5 * alpha);
            o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 16u) & 0xFFu)), o6 * alpha);
            o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>((vw_hi >> 24u) & 0xFFu)), o7 * alpha);
            m_run = m_new;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_run, 1e-12f);
    const uint64_t g_base = static_cast<uint64_t>(row) * qg_row
        + static_cast<uint64_t>(q_head) * 512u + 256u + lane * 4u;
    o0 = (o0 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 0u])));
    o1 = (o1 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 1u])));
    o2 = (o2 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 2u])));
    o3 = (o3 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 3u])));
    o4 = (o4 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 0u])));
    o5 = (o5 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 1u])));
    o6 = (o6 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 2u])));
    o7 = (o7 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(qg_bf16[g_base + 128u + 3u])));

    ferrite_fwht128_wave32(o0, o1, o2, o3);
    const float amax_lo = wave32_reduce_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    const float inv_lo = 127.0f / fmaxf(amax_lo, 1e-12f);
    out_i8[oi8_base + 0u] = static_cast<int8_t>(__float2int_rn(o0 * inv_lo));
    out_i8[oi8_base + 1u] = static_cast<int8_t>(__float2int_rn(o1 * inv_lo));
    out_i8[oi8_base + 2u] = static_cast<int8_t>(__float2int_rn(o2 * inv_lo));
    out_i8[oi8_base + 3u] = static_cast<int8_t>(__float2int_rn(o3 * inv_lo));

    ferrite_fwht128_wave32(o4, o5, o6, o7);
    const float amax_hi = wave32_reduce_max(fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));
    const float inv_hi = 127.0f / fmaxf(amax_hi, 1e-12f);
    out_i8[oi8_base + 128u + 0u] = static_cast<int8_t>(__float2int_rn(o4 * inv_hi));
    out_i8[oi8_base + 128u + 1u] = static_cast<int8_t>(__float2int_rn(o5 * inv_hi));
    out_i8[oi8_base + 128u + 2u] = static_cast<int8_t>(__float2int_rn(o6 * inv_hi));
    out_i8[oi8_base + 128u + 3u] = static_cast<int8_t>(__float2int_rn(o7 * inv_hi));

    if (lane == 0u) {
        const uint64_t sc_base = static_cast<uint64_t>(row) * scales_row
            + static_cast<uint64_t>(q_head) * 2u;
        out_scales[sc_base + 0u] = fmaxf(amax_lo, 1e-12f) / 127.0f;
        out_scales[sc_base + 1u] = fmaxf(amax_hi, 1e-12f) / 127.0f;
    }
}

// ============================================================================
// Wave 79C — probe-only split-KV 4-wave variant for the n_sel = 512
// long-context case. At T=1 decode the serial exact kernel runs 16 Wave32
// (one per Q head) on 64 CUs, each walking up to 512 pages serially. This
// probe launches blockDim 128 (4 Wave32): wave w owns pages {w, w+4, w+8,
// ...} with its own online-softmax chain (depth-1 prefetch within its
// subset), and the four partials merge through LDS with the exact
// log-sum-exp FlashDecoding combine used by
// ferrite_attn_qsa_decode_h256_gqa8_bs4_i8. That quadruples the wave-level
// parallelism at c=1. The merge reorders the softmax summation (~1 ulp vs
// the serial chain; i8 codes can flip 1 LSB at rounding boundaries), so
// this ships as a probe: promotion needs the live A/B + parity gate at
// integration. Launch contract: block 128 exactly (4 waves), grid
// (n_q_heads, T) like the serial twin.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w79c_attn_qsa_exact_i8_splitkv4(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256]
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T]
    int8_t* __restrict__ out_i8,               // [T, 16, 256]
    float* __restrict__ out_scales,            // [T, 16, 2]
    float attn_scale
) {
    const uint32_t q_head = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8);

    if (n_pages > wave) {
        QsaPageBuf cur, nxt;
        qsa_load_page(cur, wave, n_pages, pages, kv_head, k32, v32, k_scales, v_scales, lane);
        for (uint32_t pi = wave; pi < n_pages; pi += 4u) {
            qsa_load_page(nxt, pi + 4u, n_pages, pages, kv_head, k32, v32, k_scales, v_scales, lane);
            qsa_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                             m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
        }
    }

    // Exact log-sum-exp merge across the 4 waves (same combine as the
    // split-KV decode kernel: ~4.1 KiB static LDS, one barrier).
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    if (lane == 0u) {
        s_m[wave] = m_run;
        s_l[wave] = l_run;
    }
    s_o[wave][lane * 4u + 0u] = o0;
    s_o[wave][lane * 4u + 1u] = o1;
    s_o[wave][lane * 4u + 2u] = o2;
    s_o[wave][lane * 4u + 3u] = o3;
    s_o[wave][128u + lane * 4u + 0u] = o4;
    s_o[wave][128u + lane * 4u + 1u] = o5;
    s_o[wave][128u + lane * 4u + 2u] = o6;
    s_o[wave][128u + lane * 4u + 3u] = o7;
    __syncthreads();

    if (wave == 0u) {
        float m_all = -1e30f;
        for (uint32_t w = 0u; w < 4u; ++w) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) l_all += s_l[w] * __expf(s_m[w] - m_all);
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) {
                const float alpha_w = __expf(s_m[w] - m_all);
                a0 += s_o[w][lane * 4u + 0u] * alpha_w;
                a1 += s_o[w][lane * 4u + 1u] * alpha_w;
                a2 += s_o[w][lane * 4u + 2u] * alpha_w;
                a3 += s_o[w][lane * 4u + 3u] * alpha_w;
                a4 += s_o[w][128u + lane * 4u + 0u] * alpha_w;
                a5 += s_o[w][128u + lane * 4u + 1u] * alpha_w;
                a6 += s_o[w][128u + lane * 4u + 2u] * alpha_w;
                a7 += s_o[w][128u + lane * 4u + 3u] * alpha_w;
            }
        }
        const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
        const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
        qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_all,
                               a0, a1, a2, a3, a4, a5, a6, a7, out_i8, out_scales);
    }
}

// ============================================================================
// Tier 3A — EXACT causal paged QSA attention over i4r (rotated 4-bit) pages.
//
// Same math contract as `ferrite_attn_qsa_exact_i8` (online softmax in
// (page, slot) order, causal mask `page * 4 + slot <= positions[tok]`,
// sigmoid gate from the interleaved qg plane, FWHT-128 + symmetric i8
// epilogue), reading the rotated 4-bit page format written by
// `ferrite_qknorm_rope_kv_store_i4r`. The FWHT rotation is cancelled by
// rotating Q once (see qsa4_load_page / qsa4_compute_page above); the
// accumulator is un-rotated once (FWHT + 1/128) before the shared epilogue.
//
// Tolerance vs the i8 path is the 4-bit midrise error itself (per-row scale
// = rotated amax / 7); this kernel is bit-exact against the CPU i4r
// reference in `crates/ferrite-kv/src/i4r.rs`.
//
// Geometry: grid (n_q_heads, T), block 32 (Wave32). Register-only:
// 0 B private segment, 0 spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_attn_qsa_exact_i4r(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const uint8_t* __restrict__ k_pages_i4r,   // [n_pages, 2, 4, 128] packed u4 codes
    const float* __restrict__ k_scales,        // [n_pages, 2, 4, 2]
    const uint8_t* __restrict__ v_pages_i4r,   // [n_pages, 2, 4, 128]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4, 2]
    const int32_t* __restrict__ selected_pages,// [T, 512] (kernel stride 512/token)
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale                           // 1/sqrt(256) = 0.0625
) {
    const uint32_t q_head = blockIdx.x;        // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;      // GQA = 8 (16 Q heads / 2 KV heads)
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    // Fold attn_scale / 128 into q, then rotate: the score is
    // dot(H(q * attn_scale / 128), codes) * k_scale per half (H symmetric,
    // H * H = 128 I).
    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float qs = attn_scale * 0.0078125f;
    float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * qs;
    float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * qs;
    float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * qs;
    float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * qs;
    float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * qs;
    float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * qs;
    float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * qs;
    float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * qs;
    qsa_fwht128_dpp(q0, q1, q2, q3, lane);
    qsa_fwht128_dpp(q4, q5, q6, q7, lane);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;

    if (n_pages > 0u) {
        // Depth-1 prefetch: the depth-2 i8 schedule spills SGPRs here (the
        // i4r load carries four plane pointers plus per-half scale rows);
        // one page in flight still covers the load latency at 4-warp issue.
        QsaPageBuf4r cur, nxt;
        qsa4_load_page(cur, 0u, n_pages, pages, kv_head, k_pages_i4r, v_pages_i4r, k_scales, v_scales, lane);
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            qsa4_load_page(nxt, pi + 1u, n_pages, pages, kv_head, k_pages_i4r, v_pages_i4r, k_scales, v_scales, lane);
            qsa4_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                              m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
        }
    }

    qsa4_unrotate(lane, o0, o1, o2, o3, o4, o5, o6, o7);
    const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_run,
                           o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// ============================================================================
// Tier 3A — 4-wave split-KV i4r twin (`FERRITE_QSA_SPLITKV4=1` long-context
// path over i4r pages). Same launch contract as
// `ferrite_w79c_attn_qsa_exact_i8_splitkv4`: block 128 (4 waves), grid
// (n_q_heads, T); wave w owns pages {w, w+4, ...}, partials merge through LDS
// with the exact log-sum-exp combine (linear, so it runs in the rotated
// domain), wave 0 un-rotates + epilogues.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w79c_attn_qsa_exact_i4r_splitkv4(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256]
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const uint8_t* __restrict__ k_pages_i4r,   // [n_pages, 2, 4, 128]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4, 2]
    const uint8_t* __restrict__ v_pages_i4r,   // [n_pages, 2, 4, 128]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4, 2]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T]
    int8_t* __restrict__ out_i8,               // [T, 16, 256]
    float* __restrict__ out_scales,            // [T, 16, 2]
    float attn_scale
) {
    const uint32_t q_head = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float qs = attn_scale * 0.0078125f;
    float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * qs;
    float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * qs;
    float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * qs;
    float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * qs;
    float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * qs;
    float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * qs;
    float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * qs;
    float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * qs;
    qsa_fwht128_dpp(q0, q1, q2, q3, lane);
    qsa_fwht128_dpp(q4, q5, q6, q7, lane);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;

    if (n_pages > wave) {
        QsaPageBuf4r cur, nxt;
        qsa4_load_page(cur, wave, n_pages, pages, kv_head, k_pages_i4r, v_pages_i4r, k_scales, v_scales, lane);
        for (uint32_t pi = wave; pi < n_pages; pi += 4u) {
            qsa4_load_page(nxt, pi + 4u, n_pages, pages, kv_head, k_pages_i4r, v_pages_i4r, k_scales, v_scales, lane);
            qsa4_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                              m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    if (lane == 0u) {
        s_m[wave] = m_run;
        s_l[wave] = l_run;
    }
    s_o[wave][lane * 4u + 0u] = o0;
    s_o[wave][lane * 4u + 1u] = o1;
    s_o[wave][lane * 4u + 2u] = o2;
    s_o[wave][lane * 4u + 3u] = o3;
    s_o[wave][128u + lane * 4u + 0u] = o4;
    s_o[wave][128u + lane * 4u + 1u] = o5;
    s_o[wave][128u + lane * 4u + 2u] = o6;
    s_o[wave][128u + lane * 4u + 3u] = o7;
    __syncthreads();

    if (wave == 0u) {
        float m_all = -1e30f;
        for (uint32_t w = 0u; w < 4u; ++w) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) l_all += s_l[w] * __expf(s_m[w] - m_all);
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) {
                const float alpha_w = __expf(s_m[w] - m_all);
                a0 += s_o[w][lane * 4u + 0u] * alpha_w;
                a1 += s_o[w][lane * 4u + 1u] * alpha_w;
                a2 += s_o[w][lane * 4u + 2u] * alpha_w;
                a3 += s_o[w][lane * 4u + 3u] * alpha_w;
                a4 += s_o[w][128u + lane * 4u + 0u] * alpha_w;
                a5 += s_o[w][128u + lane * 4u + 1u] * alpha_w;
                a6 += s_o[w][128u + lane * 4u + 2u] * alpha_w;
                a7 += s_o[w][128u + lane * 4u + 3u] * alpha_w;
            }
        }
        qsa4_unrotate(lane, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
        const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
        qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_all,
                               a0, a1, a2, a3, a4, a5, a6, a7, out_i8, out_scales);
    }
}

// ============================================================================
// Tier 3A — grid.z multiseq companion for LOCKSTEP BATCHED DECODE over i4r
// pages (same 21-arg contract as `ferrite_attn_qsa_exact_i8_multiseq`;
// `pool_row` is BYTES per (layer, seq) i4r page pool = pages * n_kv * 4 * 128,
// `scale_row` is f32 ELEMENTS per pool = pages * n_kv * 4 * 2).
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_attn_qsa_exact_i4r_multiseq(
    const uint16_t* __restrict__ q_bf16,       // normed + rotated queries; row pitch qn_row
    const uint16_t* __restrict__ qg_bf16,      // interleaved q|gate; row pitch qg_row
    const uint8_t* __restrict__ k_pages_i4r,   // LAYER base; seq slot += seq * pool_row BYTES
    const float* __restrict__ k_scales,        // LAYER base; seq slot += seq * scale_row f32
    const uint8_t* __restrict__ v_pages_i4r,   // LAYER base; seq slot += seq * pool_row BYTES
    const float* __restrict__ v_scales,        // LAYER base; seq slot += seq * scale_row f32
    const int32_t* __restrict__ selected_pages,// base; seq row pitch sel_row
    const uint32_t* __restrict__ num_sel_pages,// base; seq index seq * perseq_row
    const uint32_t* __restrict__ positions,    // base; seq index seq * perseq_row
    int8_t* __restrict__ out_i8,               // norm_i8 base; row pitch norm_row
    float* __restrict__ out_scales,            // norm_scales base; row pitch scales_row
    float attn_scale,
    uint64_t qn_row,                           // elements per seq row (n_q * 256)
    uint64_t qg_row,                           // elements per seq row (n_q * 512)
    uint64_t sel_row,                          // i32 elements per seq (512)
    uint64_t perseq_row,                       // u32 elements per seq (1)
    uint64_t pool_row,                         // BYTES per (layer, seq) i4r page pool
    uint64_t scale_row,                        // f32 ELEMENTS per (layer, seq) scale pool
    uint64_t norm_row,                         // BYTES per seq row of out_i8
    uint64_t scales_row,                       // f32 ELEMENTS per seq row of out_scales
    uint64_t tok_row                           // row-plane rows per seq
) {
    const uint32_t q_head = blockIdx.x;        // 0..15
    const uint32_t seq = blockIdx.z;           // lockstep sequence
    const uint32_t tok = ferrite_block_y();
    const uint32_t row = seq * tok_row + tok;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[row * perseq_row]);

    const uint64_t q_base = static_cast<uint64_t>(row) * qn_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const uint64_t oi8_base = static_cast<uint64_t>(row) * norm_row
        + static_cast<uint64_t>(q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float qs = attn_scale * 0.0078125f;
    float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * qs;
    float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * qs;
    float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * qs;
    float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * qs;
    float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * qs;
    float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * qs;
    float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * qs;
    float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * qs;
    qsa_fwht128_dpp(q0, q1, q2, q3, lane);
    qsa_fwht128_dpp(q4, q5, q6, q7, lane);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[row * perseq_row]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(row) * sel_row;
    const uint8_t* krows = k_pages_i4r + seq * pool_row;
    const uint8_t* vrows = v_pages_i4r + seq * pool_row;
    const float* ks_base = k_scales + seq * scale_row;
    const float* vs_base = v_scales + seq * scale_row;

    if (n_pages > 0u) {
        // Depth-1 prefetch (see ferrite_attn_qsa_exact_i4r).
        QsaPageBuf4r cur, nxt;
        qsa4_load_page(cur, 0u, n_pages, pages, kv_head, krows, vrows, ks_base, vs_base, lane);
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            qsa4_load_page(nxt, pi + 1u, n_pages, pages, kv_head, krows, vrows, ks_base, vs_base, lane);
            qsa4_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                              m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
        }
    }

    qsa4_unrotate(lane, o0, o1, o2, o3, o4, o5, o6, o7);
    const uint64_t g_base = static_cast<uint64_t>(row) * qg_row
        + static_cast<uint64_t>(q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = static_cast<uint64_t>(row) * scales_row
        + static_cast<uint64_t>(q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, oi8_base, sc_base, lane, l_run,
                           o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// ============================================================================
// Wave 81 — GQA-8 shared-KV exact causal QSA attention (`grid = (2, T, 1)`,
// `block = 256` = 8 Wave32 warps, 1 warp per Q head sharing one KV head).
//
// Each selected K+V page (2 KiB + 32 B scales) is loaded ONCE from VRAM by all
// 256 threads in a single coalesced burst and staged in double-buffered LDS
// (4.1 KiB), eliminating the 8x redundant KV DRAM traffic of per-Q-head blocks
// during wide prefill (`T >= 16`). Double-buffering overlaps page `pi+1` loads
// with page `pi` compute and requires only ONE `__syncthreads()` per page.
//
// Bit-exact (0.000e0) vs `ferrite_attn_qsa_exact_i8`: identical causal mask
// (`page * 4 + s <= pos_q`), identical (page, slot) online-softmax order,
// identical `qg` gate + FWHT-128 + symmetric i8 epilogue, 0 spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_attn_qsa_exact_gqa8_i8(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale                           // 1/sqrt(256) = 0.0625
) {
    const uint32_t kv_head = blockIdx.x;       // 0..1
    const uint32_t tok = ferrite_block_y();           // 0..T-1
    const uint32_t tid = threadIdx.x;          // 0..255
    const uint32_t wave = tid >> 5;            // 0..7 (8 Q heads per KV head)
    const uint32_t lane = tid & 31u;           // 0..31
    const uint32_t q_head = kv_head * 8u + wave;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8);

    // Double-buffered cooperative KV page staging (4,136 B LDS total).
    __shared__ uint32_t sK[2][256];
    __shared__ uint32_t sV[2][256];
    __shared__ float4 sKsc[2];
    __shared__ float4 sVsc[2];
    __shared__ uint32_t sPage[2];

    if (n_pages > 0u) {
        // Stage page 0 into buffer 0.
        const uint32_t pg0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[0u]));
        const uint64_t scp0 = (static_cast<uint64_t>(pg0) * 2u + kv_head) * 4u;
        const uint64_t wb0 = scp0 * 64u;
        sK[0][tid] = k32[wb0 + tid];
        sV[0][tid] = v32[wb0 + tid];
        if (tid == 0u) {
            sKsc[0] = *reinterpret_cast<const float4*>(k_scales + scp0);
            sVsc[0] = *reinterpret_cast<const float4*>(v_scales + scp0);
            sPage[0] = pg0;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            const uint32_t cur = pi & 1u;
            const uint32_t nxt = cur ^ 1u;

            // Prefetch page `pi + 1` into registers BEFORE computing `pi`
            // so global loads overlap 100% with the 8 warps' online softmax.
            uint32_t nxt_k = 0u, nxt_v = 0u, nxt_pg = 0u;
            float4 nxt_ksc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nxt_vsc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pi + 1u < n_pages) {
                nxt_pg = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi + 1u]));
                const uint64_t scpn = (static_cast<uint64_t>(nxt_pg) * 2u + kv_head) * 4u;
                const uint64_t wbn = scpn * 64u;
                nxt_k = k32[wbn + tid];
                nxt_v = v32[wbn + tid];
                if (tid == 0u) {
                    nxt_ksc = *reinterpret_cast<const float4*>(k_scales + scpn);
                    nxt_vsc = *reinterpret_cast<const float4*>(v_scales + scpn);
                }
            }

            // Compute page `pi` from LDS `cur` (identical order to `qsa_compute_page`).
            const uint32_t j0 = sPage[cur] * 4u;
            const float4 ksc = sKsc[cur];
            const float4 vsc = sVsc[cur];

            const uint32_t kw0 = sK[cur][0u * 64u + lane];
            const uint32_t kw1 = sK[cur][0u * 64u + 32u + lane];
            const uint32_t kw2 = sK[cur][1u * 64u + lane];
            const uint32_t kw3 = sK[cur][1u * 64u + 32u + lane];
            const uint32_t kw4 = sK[cur][2u * 64u + lane];
            const uint32_t kw5 = sK[cur][2u * 64u + 32u + lane];
            const uint32_t kw6 = sK[cur][3u * 64u + lane];
            const uint32_t kw7 = sK[cur][3u * 64u + 32u + lane];

            const float d0 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, kw0, kw1);
            const float d1 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, kw2, kw3);
            const float d2 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, kw4, kw5);
            const float d3 = qsa_dot8(q0, q1, q2, q3, q4, q5, q6, q7, kw6, kw7);

            const float s0 = qsa_dpp_reduce_sum(d0) * ksc.x;
            const float s1 = qsa_dpp_reduce_sum(d1) * ksc.y;
            const float s2 = qsa_dpp_reduce_sum(d2) * ksc.z;
            const float s3 = qsa_dpp_reduce_sum(d3) * ksc.w;

            if (j0 + 0u <= pos_q) {
                qsa_update_slot(s0, vsc.x, sV[cur][0u * 64u + lane], sV[cur][0u * 64u + 32u + lane],
                                m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            }
            if (j0 + 1u <= pos_q) {
                qsa_update_slot(s1, vsc.y, sV[cur][1u * 64u + lane], sV[cur][1u * 64u + 32u + lane],
                                m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            }
            if (j0 + 2u <= pos_q) {
                qsa_update_slot(s2, vsc.z, sV[cur][2u * 64u + lane], sV[cur][2u * 64u + 32u + lane],
                                m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            }
            if (j0 + 3u <= pos_q) {
                qsa_update_slot(s3, vsc.w, sV[cur][3u * 64u + lane], sV[cur][3u * 64u + 32u + lane],
                                m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            }

            // Stage prefetched page `pi + 1` into `nxt` (safe: all warps finished
            // reading `nxt` before the previous iteration's `__syncthreads()`).
            if (pi + 1u < n_pages) {
                sK[nxt][tid] = nxt_k;
                sV[nxt][tid] = nxt_v;
                if (tid == 0u) {
                    sKsc[nxt] = nxt_ksc;
                    sVsc[nxt] = nxt_vsc;
                    sPage[nxt] = nxt_pg;
                }
                __syncthreads();
            }
        }
    }

    const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_run, o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// ============================================================================
// Wave 81 — Zero-spill 4-wave BF16-WMMA GQA-8 exact causal QSA attention
// (`grid = (2, T, 1)`, `block = 128` = 4 Wave32 warps, `__launch_bounds__(128)`).
//
// Each block processes one KV head (`kv_head = blockIdx.x` in 0..1) and all 8
// paired Q heads (`kv_head*8 .. kv_head*8+7`) for one query token `tok = blockIdx.y`.
// The 4 waves split `head_dim = 256` into 4 x 64 dims (`w_d0 = wave * 64`):
//   - Q stays BF16 verbatim in 4 WMMA B-fragments (`qf0..qf3`, 16 VGPRs/wave);
//     `attn_scale * k_scale` is applied in FP32 after `Q @ K^T` WMMA.
//   - Selected pages are tiled 4 pages (16 keys) at a time. A uniform 16-bit
//     causal visibility mask skips completely-masked tiles and avoids OOB or
//     masked-slot KV reads.
//   - K `[16][264]` BF16 (8,448 B, +8-half pad eliminates bank conflicts) and
//     V `[256][16]` BF16 (8,192 B, bit-3 column XOR-swizzled by `(d>>2)&1` for
//     conflict-free 128-bit WMMA reads; transposed in-wave via 2 DPP/permlane
//     ops into 8x `ds_store_b64`) are staged once per 16-key tile.
//   - Scheduling `sV`/`sKsc`/`sVsc` stores between Barrier 1 (`sK` ready) and
//     Barrier 2 (`sScore` + `sV` ready) hides V global loads behind `Q @ K^T`
//     and requires only 2 `__syncthreads()` per 16-key tile (0.5 barriers/page).
//   - Online softmax runs replicated across all 4 waves (1 `permlanex16` for
//     `tile_max` and 1 for `tile_l`), packing `bf16(p * v_scale)` directly into
//     the WMMA B-fragment `pf` (zero LDS for P!) for `P @ V` -> `o_acc0..o_acc3`.
//   - Epilogue unions `sO[8][256]` (8 KiB) with `sK`/`sV` (total static LDS
//     19,360 B -> 3 blocks/CU on gfx1201), and each wave finishes 2 Q heads
//     through `qsa_epilogue_dpp_store` (exact `qg_bf16` gate + FWHT-128 + i8).
// ============================================================================
typedef float ferrite_qsa_w81_f32v __attribute__((ext_vector_type(8)));
typedef short ferrite_qsa_w81_bf16v __attribute__((ext_vector_type(8)));

namespace {
union FerriteW81QsaSmem {
    struct {
        uint16_t sK[16][264]; // 8,448 B (row stride 528 B = 33 * 16 B, 0 bank conflicts)
        uint16_t sV[256][16]; // 8,192 B (row stride 32 B, XOR-swizzled by (d>>2)&1)
    } kv;
    float sO[8][256];         // 8,192 B (epilogue gather plane, unioned with kv)
};

__device__ __forceinline__ ferrite_qsa_w81_f32v ferrite_qsa_w81_bf16_wmma(
    ferrite_qsa_w81_bf16v a, ferrite_qsa_w81_bf16v b, ferrite_qsa_w81_f32v c
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// Bit-exact conversion of 4 packed int8_t bytes -> 4 packed BF16 halves (uint2).
// Every integer in [-128, 127] has <= 7 significant bits, so its FP32 encoding
// always has lower 16 bits == 0: bf16(v) == float_as_uint((float)v) >> 16.
__device__ __forceinline__ uint2 qsa_w81_i8x4_to_bf16x4(uint32_t w) {
    const uint32_t f0 = __float_as_uint(static_cast<float>(static_cast<int8_t>(w & 0xFFu)));
    const uint32_t f1 = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu)));
    const uint32_t f2 = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)));
    const uint32_t f3 = __float_as_uint(static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)));
    return make_uint2((f0 >> 16u) | f1, (f2 >> 16u) | f3);
}

__device__ __forceinline__ void qsa_w81_store_i8x16_as_bf16(uint16_t* dst, uint4 w) {
    const uint2 b0 = qsa_w81_i8x4_to_bf16x4(w.x);
    const uint2 b1 = qsa_w81_i8x4_to_bf16x4(w.y);
    const uint2 b2 = qsa_w81_i8x4_to_bf16x4(w.z);
    const uint2 b3 = qsa_w81_i8x4_to_bf16x4(w.w);
    *reinterpret_cast<uint4*>(dst + 0u) = make_uint4(b0.x, b0.y, b1.x, b1.y);
    *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(b2.x, b2.y, b3.x, b3.y);
}

// In-wave 4x4 byte transpose across slot = lane >> 3 (lanes b, b+8, b+16, b+24):
// Input `w` at slot s: 4 int8 bytes for key (4*wave + s), dims [d0+0..d0+3].
// Output at slot s:    4 int8 bytes for keys [4*wave+0..3], dim (d0 + s).
__device__ __forceinline__ uint32_t qsa_w81_transpose4x4_i8(uint32_t w, uint32_t slot) {
    const uint32_t peer8 = static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(w), 0x128, 0xFu, 0xFu, false));
    const uint32_t k_lo = (slot & 1u) ? peer8 : w;
    const uint32_t k_hi = (slot & 1u) ? w : peer8;
    const uint32_t sh = (slot & 1u) ? 8u : 0u;
    const uint32_t pa =
        ((k_lo >> sh) & 0xFFu) |
        (((k_hi >> sh) & 0xFFu) << 8u) |
        (((k_lo >> (sh + 16u)) & 0xFFu) << 16u) |
        (((k_hi >> (sh + 16u)) & 0xFFu) << 24u);
    const uint32_t peer16 = static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(0, static_cast<int>(pa), 0x76543210u, 0xFEDCBA98u, false, false));
    return (slot & 2u)
        ? ((peer16 >> 16u) | (pa & 0xFFFF0000u))
        : ((pa & 0xFFFFu) | ((peer16 & 0xFFFFu) << 16u));
}

__device__ __forceinline__ void qsa_w81_scale_acc(ferrite_qsa_w81_f32v& v, float alpha) {
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        v[j] *= alpha;
    }
}

__device__ __forceinline__ uint32_t qsa_w81_page_vis_bits(
    uint32_t pg, uint32_t pos_q, uint32_t shift
) {
    const uint32_t bp = pg * 4u;
    uint32_t m = 0u;
    if (bp + 0u <= pos_q) m |= 1u;
    if (bp + 1u <= pos_q) m |= 2u;
    if (bp + 2u <= pos_q) m |= 4u;
    if (bp + 3u <= pos_q) m |= 8u;
    return m << shift;
}
} // namespace

extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_attn_qsa_exact_gqa8_wmma_i8(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale                           // 1/sqrt(256) = 0.0625
) {
    const uint32_t kv_head = blockIdx.x;       // 0..1
    const uint32_t tok = ferrite_block_y();           // 0..T-1
    const uint32_t tid = threadIdx.x;          // 0..127
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
    const uint32_t lane = tid & 31u;           // 0..31
    const uint32_t c = lane & 15u;             // 0..15
    const uint32_t h = lane >> 4;              // 0..1
    const uint32_t w_d0 = wave * 64u;          // 0, 64, 128, 192
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;

    // 1. Preload this wave's 64-dim slice of all 8 Q heads (verbatim BF16, 16 VGPRs).
    // Lane (h, c) holds Q[qh = kv_head*8 + (c&7), w_d0 + ks*16 + h*8 .. +7] for ks=0..3.
    const uint64_t q_row = (static_cast<uint64_t>(tok) * 16u + (kv_head * 8u + (c & 7u))) * 256u
                         + w_d0 + h * 8u;
    const uint4 qv0 = *reinterpret_cast<const uint4*>(q_bf16 + q_row +  0u);
    const uint4 qv1 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 16u);
    const uint4 qv2 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 32u);
    const uint4 qv3 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 48u);
    const ferrite_qsa_w81_bf16v qf0 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv0);
    const ferrite_qsa_w81_bf16v qf1 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv1);
    const ferrite_qsa_w81_bf16v qf2 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv2);
    const ferrite_qsa_w81_bf16v qf3 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv3);

    // Output accumulators for dims [w_d0 .. w_d0+63]: o_acc{dt}[j] at (h, c)
    // holds O[qh = c, dim = w_d0 + dt*16 + h*8 + j] (for c < 8).
    ferrite_qsa_w81_f32v o_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -3.402823466e38f;
    float l_run = 0.0f;

    // Static LDS: 16,640 + 2,560 + 64 + 64 + 32 = 19,360 B (~18.9 KiB -> 3 blocks/CU).
    __shared__ __attribute__((aligned(16))) FerriteW81QsaSmem smem;
    __shared__ __attribute__((aligned(16))) float sScore[4][8][20]; // 2,560 B (0 bank conflicts with float4)
    __shared__ __attribute__((aligned(16))) float sKsc[16];         // 64 B (k_scale * attn_scale)
    __shared__ __attribute__((aligned(16))) float sVsc[16];         // 64 B (v_scale)
    __shared__ float sL[8];                        // 32 B (final softmax denominators)

    // Cooperative K/V loader coordinates: each wave loads 1 contiguous 1 KiB page
    // (4 slots x 256 int8s = 32 threads x 32 bytes = 2 uint4s/thread).
    const uint32_t slot = lane >> 3;               // 0..3 (slot within wave's page)
    const uint32_t k_idx = tid >> 3;               // 0..15 (= wave*4 + slot)
    const uint32_t b = lane & 7u;                  // 0..7
    const uint32_t d_blk = b * 32u;                // 0, 32, ..., 224
    const uint32_t k_even = wave * 4u;             // 0, 4, 8, 12
    const uint32_t k_odd = k_even ^ 8u;            // 8, 12, 0, 4
    const bool odd_b = (b & 1u) != 0u;
    const uint32_t v_col_a = odd_b ? k_odd : k_even;
    const uint32_t v_col_b = odd_b ? k_even : k_odd;
    const uint32_t v_off_a = odd_b ? 4u : 0u;
    const uint32_t v_off_b = odd_b ? 0u : 4u;
    const uint32_t v_rd_col = (h ^ ((c >> 2u) & 1u)) * 8u;
    const uint32_t k_lo_bit = h * 8u;

    // 2. Main loop over selected_pages in 4-page (16-key) tiles.
    #pragma unroll 1
    for (uint32_t pi0 = 0u; pi0 < n_pages; pi0 += 4u) {
        const uint32_t pg0 = (pi0 + 0u < n_pages)
            ? static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi0 + 0u])) : 0u;
        const uint32_t pg1 = (pi0 + 1u < n_pages)
            ? static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi0 + 1u])) : 0u;
        const uint32_t pg2 = (pi0 + 2u < n_pages)
            ? static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi0 + 2u])) : 0u;
        const uint32_t pg3 = (pi0 + 3u < n_pages)
            ? static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(pages[pi0 + 3u])) : 0u;

        uint32_t vis_mask = 0u;
        if (pi0 + 0u < n_pages) vis_mask |= qsa_w81_page_vis_bits(pg0, pos_q, 0u);
        if (pi0 + 1u < n_pages) vis_mask |= qsa_w81_page_vis_bits(pg1, pos_q, 4u);
        if (pi0 + 2u < n_pages) vis_mask |= qsa_w81_page_vis_bits(pg2, pos_q, 8u);
        if (pi0 + 3u < n_pages) vis_mask |= qsa_w81_page_vis_bits(pg3, pos_q, 12u);
        if (vis_mask == 0u) continue;

        const uint32_t pg_w = (wave == 0u) ? pg0 : (wave == 1u) ? pg1 : (wave == 2u) ? pg2 : pg3;
        const bool key_vis = ((vis_mask >> k_idx) & 1u) != 0u;

        // Issue both K and V global loads together so V latency hides behind
        // K staging + Barrier 1 + Q@K^T WMMA.
        uint4 k_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 k_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
        if (key_vis) {
            const uint64_t kv_row =
                ((static_cast<uint64_t>(pg_w) * 2u + kv_head) * 4u + slot) * 256u + d_blk;
            k_lo = *reinterpret_cast<const uint4*>(k_pages_i8 + kv_row + 0u);
            k_hi = *reinterpret_cast<const uint4*>(k_pages_i8 + kv_row + 16u);
            v_lo = *reinterpret_cast<const uint4*>(v_pages_i8 + kv_row + 0u);
            v_hi = *reinterpret_cast<const uint4*>(v_pages_i8 + kv_row + 16u);
        }

        // Stage K tile [16][264] BF16 (safe: previous tile's Q@K^T finished before Barrier 2).
        qsa_w81_store_i8x16_as_bf16(&smem.kv.sK[k_idx][d_blk + 0u], k_lo);
        qsa_w81_store_i8x16_as_bf16(&smem.kv.sK[k_idx][d_blk + 16u], k_hi);

        // Barrier 1: sK ready for Q@K^T; previous tile's P@V finished reading sV/sScore/sKsc/sVsc.
        __syncthreads();

        // Stage K/V scales for this wave's page (1 float4 load per page).
        if (lane == 0u) {
            if ((vis_mask >> (wave * 4u)) & 0xFu) {
                const uint64_t scp = (static_cast<uint64_t>(pg_w) * 2u + kv_head) * 4u;
                float4 ksc4 = *reinterpret_cast<const float4*>(k_scales + scp);
                ksc4.x *= attn_scale;
                ksc4.y *= attn_scale;
                ksc4.z *= attn_scale;
                ksc4.w *= attn_scale;
                *reinterpret_cast<float4*>(&sKsc[wave * 4u]) = ksc4;
                *reinterpret_cast<float4*>(&sVsc[wave * 4u]) =
                    *reinterpret_cast<const float4*>(v_scales + scp);
            } else {
                *reinterpret_cast<float4*>(&sKsc[wave * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&sVsc[wave * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        // Compute partial Q @ K^T (4 BF16 WMMAs per wave -> 8-key partial scores for qh = c).
        ferrite_qsa_w81_f32v s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint4 kv0 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 +  0u + k_lo_bit]);
            const uint4 kv1 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 16u + k_lo_bit]);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv0), qf0, s_part);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv1), qf1, s_part);
            const uint4 kv2 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 32u + k_lo_bit]);
            const uint4 kv3 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 48u + k_lo_bit]);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv2), qf2, s_part);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv3), qf3, s_part);
        }
        if (c < 8u) {
            *reinterpret_cast<float4*>(&sScore[wave][c][k_lo_bit + 0u]) =
                make_float4(s_part[0], s_part[1], s_part[2], s_part[3]);
            *reinterpret_cast<float4*>(&sScore[wave][c][k_lo_bit + 4u]) =
                make_float4(s_part[4], s_part[5], s_part[6], s_part[7]);
        }

        // Transpose V in-wave (4 keys x 4 dims) and store into swizzled sV[256][16] BF16.
        #define FERRITE_W81_STORE_V_PAIR(W_EVEN, W_ODD, D_BASE) do { \
            const uint32_t va = qsa_w81_transpose4x4_i8(odd_b ? (W_ODD) : (W_EVEN), slot); \
            const uint32_t vb = qsa_w81_transpose4x4_i8(odd_b ? (W_EVEN) : (W_ODD), slot); \
            *reinterpret_cast<uint2*>(&smem.kv.sV[(D_BASE) + v_off_a + slot][v_col_a]) = \
                qsa_w81_i8x4_to_bf16x4(va); \
            *reinterpret_cast<uint2*>(&smem.kv.sV[(D_BASE) + v_off_b + slot][v_col_b]) = \
                qsa_w81_i8x4_to_bf16x4(vb); \
        } while (0)
        FERRITE_W81_STORE_V_PAIR(v_lo.x, v_lo.y, d_blk +  0u);
        FERRITE_W81_STORE_V_PAIR(v_lo.z, v_lo.w, d_blk +  8u);
        FERRITE_W81_STORE_V_PAIR(v_hi.x, v_hi.y, d_blk + 16u);
        FERRITE_W81_STORE_V_PAIR(v_hi.z, v_hi.w, d_blk + 24u);
        #undef FERRITE_W81_STORE_V_PAIR

        // Barrier 2: sScore, sKsc, sVsc, and sV are ready; all waves finished reading sK.
        __syncthreads();

        // Replicated online softmax across all 4 waves -> packs pf = bf16(P * V_scale)
        // directly in WMMA B-fragment layout (zero LDS for P).
        const bool v0 = ((vis_mask >> (k_lo_bit + 0u)) & 1u) != 0u;
        const bool v1 = ((vis_mask >> (k_lo_bit + 1u)) & 1u) != 0u;
        const bool v2 = ((vis_mask >> (k_lo_bit + 2u)) & 1u) != 0u;
        const bool v3 = ((vis_mask >> (k_lo_bit + 3u)) & 1u) != 0u;
        const bool v4 = ((vis_mask >> (k_lo_bit + 4u)) & 1u) != 0u;
        const bool v5 = ((vis_mask >> (k_lo_bit + 5u)) & 1u) != 0u;
        const bool v6 = ((vis_mask >> (k_lo_bit + 6u)) & 1u) != 0u;
        const bool v7 = ((vis_mask >> (k_lo_bit + 7u)) & 1u) != 0u;

        float sc0 = -3.402823466e38f, sc1 = -3.402823466e38f;
        float sc2 = -3.402823466e38f, sc3 = -3.402823466e38f;
        float sc4 = -3.402823466e38f, sc5 = -3.402823466e38f;
        float sc6 = -3.402823466e38f, sc7 = -3.402823466e38f;
        float tile_max = -3.402823466e38f;

        if (c < 8u) {
            float4 sum_a = *reinterpret_cast<const float4*>(&sScore[0][c][k_lo_bit + 0u]);
            float4 sum_b = *reinterpret_cast<const float4*>(&sScore[0][c][k_lo_bit + 4u]);
            #pragma unroll
            for (uint32_t w = 1u; w < 4u; ++w) {
                const float4 sa = *reinterpret_cast<const float4*>(&sScore[w][c][k_lo_bit + 0u]);
                const float4 sb = *reinterpret_cast<const float4*>(&sScore[w][c][k_lo_bit + 4u]);
                sum_a.x += sa.x; sum_a.y += sa.y; sum_a.z += sa.z; sum_a.w += sa.w;
                sum_b.x += sb.x; sum_b.y += sb.y; sum_b.z += sb.z; sum_b.w += sb.w;
            }
            const float4 ksa = *reinterpret_cast<const float4*>(&sKsc[k_lo_bit + 0u]);
            const float4 ksb = *reinterpret_cast<const float4*>(&sKsc[k_lo_bit + 4u]);
            if (v0) { sc0 = sum_a.x * ksa.x; tile_max = fmaxf(tile_max, sc0); }
            if (v1) { sc1 = sum_a.y * ksa.y; tile_max = fmaxf(tile_max, sc1); }
            if (v2) { sc2 = sum_a.z * ksa.z; tile_max = fmaxf(tile_max, sc2); }
            if (v3) { sc3 = sum_a.w * ksa.w; tile_max = fmaxf(tile_max, sc3); }
            if (v4) { sc4 = sum_b.x * ksb.x; tile_max = fmaxf(tile_max, sc4); }
            if (v5) { sc5 = sum_b.y * ksb.y; tile_max = fmaxf(tile_max, sc5); }
            if (v6) { sc6 = sum_b.z * ksb.z; tile_max = fmaxf(tile_max, sc6); }
            if (v7) { sc7 = sum_b.w * ksb.w; tile_max = fmaxf(tile_max, sc7); }
        }
        tile_max = fmaxf(tile_max, qsa_dpp_xor16_f(tile_max));

        ferrite_qsa_w81_bf16v pf = {0, 0, 0, 0, 0, 0, 0, 0};
        float alpha = 0.0f;
        float m_new = m_run;
        float local_l = 0.0f;
        if (c < 8u) {
            const bool has_prev = (l_run > 0.0f);
            m_new = has_prev ? fmaxf(m_run, tile_max) : tile_max;
            alpha = has_prev ? __expf(m_run - m_new) : 0.0f;

            const float4 vsa = *reinterpret_cast<const float4*>(&sVsc[k_lo_bit + 0u]);
            if (v0) { const float p = __expf(sc0 - m_new); local_l += p; pf[0] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.x)); }
            if (v1) { const float p = __expf(sc1 - m_new); local_l += p; pf[1] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.y)); }
            if (v2) { const float p = __expf(sc2 - m_new); local_l += p; pf[2] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.z)); }
            if (v3) { const float p = __expf(sc3 - m_new); local_l += p; pf[3] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.w)); }

            const float4 vsb = *reinterpret_cast<const float4*>(&sVsc[k_lo_bit + 4u]);
            if (v4) { const float p = __expf(sc4 - m_new); local_l += p; pf[4] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.x)); }
            if (v5) { const float p = __expf(sc5 - m_new); local_l += p; pf[5] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.y)); }
            if (v6) { const float p = __expf(sc6 - m_new); local_l += p; pf[6] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.z)); }
            if (v7) { const float p = __expf(sc7 - m_new); local_l += p; pf[7] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.w)); }
        }
        const float tile_l = local_l + qsa_dpp_xor16_f(local_l);

        if (c < 8u) {
            qsa_w81_scale_acc(o_acc0, alpha);
            qsa_w81_scale_acc(o_acc1, alpha);
            qsa_w81_scale_acc(o_acc2, alpha);
            qsa_w81_scale_acc(o_acc3, alpha);
            l_run = l_run * alpha + tile_l;
            m_run = m_new;
        }

        // Compute P @ V (4 BF16 WMMAs per wave for dims [w_d0 .. w_d0+63]).
        {
            const uint4 vv0 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 +  0u + c][v_rd_col]);
            const uint4 vv1 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 16u + c][v_rd_col]);
            o_acc0 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv0), pf, o_acc0);
            o_acc1 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv1), pf, o_acc1);
            const uint4 vv2 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 32u + c][v_rd_col]);
            const uint4 vv3 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 48u + c][v_rd_col]);
            o_acc2 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv2), pf, o_acc2);
            o_acc3 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv3), pf, o_acc3);
        }
    }

    // 3. Epilogue: gather 4 waves' 64-dim slices into smem.sO[8][256] (unioned
    // with smem.kv), then each wave runs exact qg_bf16 gate + DPP FWHT-128 + i8
    // quantize for 2 Q heads via `qsa_epilogue_dpp_store`.
    __syncthreads();
    if (c < 8u) {
        const uint32_t d0 = w_d0 + k_lo_bit;
        *reinterpret_cast<float4*>(&smem.sO[c][d0 +  0u]) = make_float4(o_acc0[0], o_acc0[1], o_acc0[2], o_acc0[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 +  4u]) = make_float4(o_acc0[4], o_acc0[5], o_acc0[6], o_acc0[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 16u]) = make_float4(o_acc1[0], o_acc1[1], o_acc1[2], o_acc1[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 20u]) = make_float4(o_acc1[4], o_acc1[5], o_acc1[6], o_acc1[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 32u]) = make_float4(o_acc2[0], o_acc2[1], o_acc2[2], o_acc2[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 36u]) = make_float4(o_acc2[4], o_acc2[5], o_acc2[6], o_acc2[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 48u]) = make_float4(o_acc3[0], o_acc3[1], o_acc3[2], o_acc3[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 52u]) = make_float4(o_acc3[4], o_acc3[5], o_acc3[6], o_acc3[7]);
        if (wave == 0u && h == 0u) {
            sL[c] = l_run;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
        const uint32_t qh_local = wave * 2u + hi;
        const uint32_t q_head = kv_head * 8u + qh_local;
        const float l_val = sL[qh_local];

        const float4 lo = *reinterpret_cast<const float4*>(&smem.sO[qh_local][lane * 4u]);
        const float4 ho = *reinterpret_cast<const float4*>(&smem.sO[qh_local][128u + lane * 4u]);

        const uint64_t oi8_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
        const uint64_t g_base   = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
        const uint64_t sc_base  = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;

        qsa_epilogue_dpp_store(
            qg_bf16, g_base, oi8_base, sc_base, lane, l_val,
            lo.x, lo.y, lo.z, lo.w, ho.x, ho.y, ho.z, ho.w,
            out_i8, out_scales
        );
    }
}

// ============================================================================
// Wave 81 — Zero-LDS BQ=2 GQA-8 f16-WMMA sparse QSA prefill kernel
// (`grid = (2, ceil(t_total / 8), 1)`, `block = 128` = 4 Wave32 warps,
// `__launch_bounds__(128)`).
//
// Each Wave32 warp owns 1 KV head (`kv_head = blockIdx.x` in 0..1) and pairs
// 2 consecutive query tokens `(r0, r1)` across all 8 paired Q heads
// (`2 * 8 = 16` Q rows -> 100% 16x16x16 WMMA fill, 0 B LDS, 0 B private spills):
//   - Inline Wave32 register-cached lockstep merge (32 cached page IDs per query
//     row across the 32 lanes, `__builtin_amdgcn_ballot_w32` + `__builtin_ctz`
//     lookahead) deduplicates shared 4-token KV pages across `(r0, r1)` in any
//     page order while applying exact per-query causal masks (`pg*4 + s <= pos`).
//   - K unpacks int8 -> exact f16 without per-dim scale muls (`k_scale` folded
//     once per key in FP32 softmax); V uses 8x `global_load_tr_b128` directly
//     from contiguous `v_pages` into transposed f16 WMMA A-fragments with
//     `kQsaPairVBoost = 128.0f` folded into `P * v_scale` for normal f16 range.
//   - In-register epilogue applies `qg_bf16` (+256) sigmoid gate, exact
//     unnormalized 128-wide Sylvester FWHT (1 cross-half `permlanex16` stage),
//     and symmetric int8 quantization matching `qsa_epilogue_dpp_store` verbatim.
// ============================================================================
namespace {

typedef short    qsa_pair_v8s  __attribute__((ext_vector_type(8)));
typedef float    qsa_pair_v8f  __attribute__((ext_vector_type(8)));
typedef __fp16   qsa_pair_v8hf __attribute__((ext_vector_type(8)));
typedef __fp16   qsa_pair_v2hf __attribute__((ext_vector_type(2)));
typedef _Float16 qsa_pair_h2   __attribute__((ext_vector_type(2)));

constexpr float kQsaPairLog2E  = 1.4426950408889634f;
constexpr float kQsaPairVBoost = 128.0f;

__device__ __forceinline__ float qsa_pair_ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ bool qsa_pair_wave_any(bool c) {
    return __builtin_amdgcn_ballot_w32(c) != 0u;
}

__device__ __forceinline__ qsa_pair_v8hf qsa_pair_mk_v8hf(uint2 lo, uint2 hi) {
    union { uint32_t w[4]; qsa_pair_v8hf f; } u;
    u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = hi.x; u.w[3] = hi.y;
    return u.f;
}

// Convert two packed bf16 halves in a dword -> two packed f16 halves (3 VALU).
__device__ __forceinline__ uint32_t qsa_pair_from_bf16w(uint32_t w) {
    union { qsa_pair_v2hf h; uint32_t u; } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(
        __builtin_bit_cast(float, w << 16u),
        __builtin_bit_cast(float, w & 0xFFFF0000u));
    return q.u;
}

__device__ __forceinline__ uint32_t qsa_pair_pk_f16(float x, float y) {
    union { qsa_pair_v2hf h; uint32_t u; } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(x, y);
    return q.u;
}

__device__ __forceinline__ qsa_pair_v8f qsa_pair_wmma_f16(
    qsa_pair_v8hf a, qsa_pair_v8hf b, qsa_pair_v8f c
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

// Unpack 8 signed int8 bytes (uint2) into an f16x8 WMMA fragment (-128..127 exact in f16).
__device__ __forceinline__ qsa_pair_v8hf qsa_pair_i8x8_to_v8hf(uint2 raw) {
    const uint32_t lo = raw.x ^ 0x80808080u;
    const uint32_t hi = raw.y ^ 0x80808080u;
    const qsa_pair_h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    const uint32_t x0 = __builtin_amdgcn_perm(hi, lo, 0x0c010c00u) | 0x64006400u;
    const uint32_t x1 = __builtin_amdgcn_perm(hi, lo, 0x0c030c02u) | 0x64006400u;
    const uint32_t x2 = __builtin_amdgcn_perm(hi, lo, 0x0c050c04u) | 0x64006400u;
    const uint32_t x3 = __builtin_amdgcn_perm(hi, lo, 0x0c070c06u) | 0x64006400u;
    const uint32_t w0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, x0) - bias);
    const uint32_t w1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, x1) - bias);
    const uint32_t w2 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, x2) - bias);
    const uint32_t w3 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, x3) - bias);
    return qsa_pair_mk_v8hf(make_uint2(w0, w1), make_uint2(w2, w3));
}

// 8x8 transpose load of 16-bit elements across each 8-lane group directly from global memory.
__device__ __forceinline__ qsa_pair_v8s qsa_pair_load_tr_b128(const void* p) {
    return __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) qsa_pair_v8s*)const_cast<void*>(p));
}

// Unpack a load_tr_b128 result into two f16x8 WMMA A-fragments:
//   vf_even holds even dims across 8 keys; vf_odd holds odd dims across 8 keys.
__device__ __forceinline__ void qsa_pair_unpack_vtr_i8(
    qsa_pair_v8s tr, qsa_pair_v8hf& vf_even, qsa_pair_v8hf& vf_odd
) {
    union { qsa_pair_v8s v; uint32_t w[4]; } u;
    u.v = tr;
    const qsa_pair_h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    uint32_t we[4], wo[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x  = u.w[q] ^ 0x80808080u;
        const uint32_t xe = __builtin_amdgcn_perm(0u, x, 0x0c020c00u) | 0x64006400u;
        const uint32_t xo = __builtin_amdgcn_perm(0u, x, 0x0c030c01u) | 0x64006400u;
        we[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, xe) - bias);
        wo[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(qsa_pair_h2, xo) - bias);
    }
    vf_even = qsa_pair_mk_v8hf(make_uint2(we[0], we[1]), make_uint2(we[2], we[3]));
    vf_odd  = qsa_pair_mk_v8hf(make_uint2(wo[0], wo[1]), make_uint2(wo[2], wo[3]));
}

// 4-bit causal slot visibility mask for page `pg` given `max_pg = pos_q >> 2`
// and `tail_mask = (2u << (pos_q & 3u)) - 1u`. Negative `pg` wraps to >= 2^31
// (> max_pg for all valid contexts < 2^33) and maps branchlessly to 0.
__device__ __forceinline__ uint32_t qsa_pair_page_mask4(
    int32_t pg, uint32_t max_pg, uint32_t tail_mask
) {
    const uint32_t u = static_cast<uint32_t>(pg);
    return (u < max_pg) ? 0xFu : ((u == max_pg) ? tail_mask : 0u);
}

__device__ __forceinline__ uint32_t qsa_pair_pack_i8x4(
    float a, float b, float c, float d, float inv
) {
    const int ia = __float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = __float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = __float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = __float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return (static_cast<uint32_t>(static_cast<int8_t>(ia)) & 0xFFu) |
           ((static_cast<uint32_t>(static_cast<int8_t>(ib)) & 0xFFu) << 8u) |
           ((static_cast<uint32_t>(static_cast<int8_t>(ic)) & 0xFFu) << 16u) |
           ((static_cast<uint32_t>(static_cast<int8_t>(id)) & 0xFFu) << 24u);
}

__device__ __forceinline__ void qsa_pair_gate_pair(
    float ae, float ao, float inv_l, uint32_t gw_pair, float& out_e, float& out_o
) {
    const float ge = __uint_as_float(gw_pair << 16u);
    const float go = __uint_as_float(gw_pair & 0xFFFF0000u);
    out_e = (ae * inv_l) / (1.0f + __expf(-ge));
    out_o = (ao * inv_l) / (1.0f + __expf(-go));
}

// One 16-key step (4 physical pages b0..b3, per-query causal mask `my_mask`):
// Q@K^T f16 WMMA -> online softmax -> P@V f16 WMMA via global_load_tr_b128.
// Zero LDS, zero barriers, zero spills.
__device__ __forceinline__ void qsa_pair_step_16keys(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    const qsa_pair_v8hf (&qf)[16],
    qsa_pair_v8f (&acc)[16],
    float& m_ref, float& l_i,
    uint32_t c, uint32_t h
) {
    // Guard against negative sentinels: clamp invalid pages to 0 and clear their
    // 4-key mask bits so softmax ignores them with zero divergence.
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok = (bid >= 0);
        safe_blk[b] = ok ? static_cast<uint32_t>(bid) : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    // Key pointer for QK: lane (c, h) reads key c, dims 16*t + 8*h .. +7.
    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    // Load 1 k_scale & 1 v_scale per key lane (c=0..15), then broadcast all 16
    // into SGPRs via `readlane` (0 VGPRs held across QK/PV!).
    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    // QK: 2-ahead int8 prefetch in registers -> f16 unpack -> 16x16x16 f16 WMMA.
    qsa_pair_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre0 = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    uint2 k_pre1 = *reinterpret_cast<const uint2*>(kptr + 16u + 8u * h);
    #pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt0 = make_uint2(0u, 0u);
        uint2 k_nxt1 = make_uint2(0u, 0u);
        if (g + 2 < 16) {
            k_nxt0 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 2)) + 8u * h);
            k_nxt1 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 3)) + 8u * h);
        }
        const qsa_pair_v8hf kb0 = qsa_pair_i8x8_to_v8hf(k_pre0);
        const qsa_pair_v8hf kb1 = qsa_pair_i8x8_to_v8hf(k_pre1);
        __builtin_amdgcn_sched_barrier(0);
        s = qsa_pair_wmma_f16(kb0, qf[g + 0], s);
        s = qsa_pair_wmma_f16(kb1, qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre0 = k_nxt0;
            k_pre1 = k_nxt1;
        }
    }

    // Apply k_scale * attn_scale * log2(e) and per-query causal validity mask.
    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    // Online softmax (exact rescale whenever smax > m_ref so p <= 1.0f always).
    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (qsa_pair_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, qsa_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = qsa_pair_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    // Compute p -> l_i, and fold (kQsaPairVBoost * v_scale) into f16 P fragment.
    // Force both p = 0 and pv = 0 on masked slots so uninitialized tail scales
    // can never produce 0 * NaN.
    float pv[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float p   = ok ? qsa_pair_ex2(sc[e] - m_ref) : 0.0f;
        const float vse = ((h == 0u) ? vs_s[e] : vs_s[8 + e]) * kQsaPairVBoost;
        lsum += p;
        pv[e] = ok ? (p * vse) : 0.0f;
    }
    l_i += lsum;

    const uint32_t pw0 = qsa_pair_pk_f16(pv[0], pv[1]);
    const uint32_t pw1 = qsa_pair_pk_f16(pv[2], pv[3]);
    const uint32_t pw2 = qsa_pair_pk_f16(pv[4], pv[5]);
    const uint32_t pw3 = qsa_pair_pk_f16(pv[6], pv[7]);
    const qsa_pair_v8hf pf = qsa_pair_mk_v8hf(make_uint2(pw0, pw1), make_uint2(pw2, pw3));

    // PV: 8x global_load_tr_b128 directly from contiguous int8 v_pages (0 B LDS).
    // Group (h, c>=8) loads keys (8*h + 0..7) at dim offset (32*p + (c>=8 ? 16 : 0)).
    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    qsa_pair_v8s tr0 = qsa_pair_load_tr_b128(vptr);
    qsa_pair_v8s tr1 = qsa_pair_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const qsa_pair_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        acc[2 * p + 0] = qsa_pair_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = qsa_pair_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
    }
}

// Fused in-register epilogue on the paired-row WMMA register layout:
// Lane (c, h) holds query row `c`, dims 32*p + 16*h + 2*e (acc[2*p][e]) and
// +2*e+1 (acc[2*p+1][e]). Applies inv_l, qg_bf16 (+256) sigmoid gate, exact
// unnormalized 128-wide Sylvester FWHT (1 cross-half permlanex16 stage), and
// symmetric i8 quantization matching `qsa_epilogue_dpp_store` verbatim.
__device__ __forceinline__ void qsa_pair_epilogue(
    const uint16_t* __restrict__ qg_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    const qsa_pair_v8f (&acc)[16],
    float l_i,
    uint32_t tok, uint32_t q_head, bool valid_row, uint32_t h
) {
    const float l_tot = l_i + qsa_dpp_xor16_f(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kQsaPairVBoost * l_tot)) : 0.0f;
    const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
    const uint64_t g_row   = row_idx * 512u + 256u;
    const uint64_t o_row   = row_idx * 256u;
    const uint64_t sc_row  = row_idx * 2u;

    // Process 2 groups of 128 dims sequentially to keep VGPR peak minimal.
    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const uint32_t d0 = static_cast<uint32_t>(grp) * 128u;
        float v[4][16];

        // 1. Normalize and apply sigmoid gate from qg_bf16 (+256 offset), in FP32.
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
            uint4 g0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 g1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_row) {
                const uint16_t* gp = qg_bf16 + g_row + d_sub;
                g0 = *reinterpret_cast<const uint4*>(gp + 0u);
                g1 = *reinterpret_cast<const uint4*>(gp + 8u);
            }
            const qsa_pair_v8f ae = acc[grp * 8 + 2 * pr + 0];
            const qsa_pair_v8f ao = acc[grp * 8 + 2 * pr + 1];
            qsa_pair_gate_pair(ae[0], ao[0], inv_l, g0.x, v[pr][ 0], v[pr][ 1]);
            qsa_pair_gate_pair(ae[1], ao[1], inv_l, g0.y, v[pr][ 2], v[pr][ 3]);
            qsa_pair_gate_pair(ae[2], ao[2], inv_l, g0.z, v[pr][ 4], v[pr][ 5]);
            qsa_pair_gate_pair(ae[3], ao[3], inv_l, g0.w, v[pr][ 6], v[pr][ 7]);
            qsa_pair_gate_pair(ae[4], ao[4], inv_l, g1.x, v[pr][ 8], v[pr][ 9]);
            qsa_pair_gate_pair(ae[5], ao[5], inv_l, g1.y, v[pr][10], v[pr][11]);
            qsa_pair_gate_pair(ae[6], ao[6], inv_l, g1.z, v[pr][12], v[pr][13]);
            qsa_pair_gate_pair(ae[7], ao[7], inv_l, g1.w, v[pr][14], v[pr][15]);
        }

        // 2. Exact unnormalized 128-wide Sylvester FWHT (ascending stride 1..64).
        // Stages 1, 2, 4, 8: local within each v[pr][0..15].
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        // Stage 16: cross-half butterfly between h=0 and h=1 (all 32 lanes unconditional).
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = qsa_dpp_xor16_f(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
        // Stage 32: local between pr=(0,1) and pr=(2,3).
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
        // Stage 64: local between pr=(0,2) and pr=(1,3).
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        // 3. Group absmax across all 128 dims (local max + 1x permlanex16).
        float m = 0.0f;
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        }
        m = fmaxf(m, qsa_dpp_xor16_f(m));

        const float amax_s = fmaxf(m, 1e-12f);
        const float inv    = 127.0f / amax_s;
        const float sc     = amax_s / 127.0f;

        // 4. Store f32 scale (once per group) and coalesced 16-byte int8 codes.
        if (valid_row) {
            if (h == 0u) out_scales[sc_row + static_cast<uint64_t>(grp)] = sc;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
                const uint32_t p0 = qsa_pair_pack_i8x4(v[pr][ 0], v[pr][ 1], v[pr][ 2], v[pr][ 3], inv);
                const uint32_t p1 = qsa_pair_pack_i8x4(v[pr][ 4], v[pr][ 5], v[pr][ 6], v[pr][ 7], inv);
                const uint32_t p2 = qsa_pair_pack_i8x4(v[pr][ 8], v[pr][ 9], v[pr][10], v[pr][11], inv);
                const uint32_t p3 = qsa_pair_pack_i8x4(v[pr][12], v[pr][13], v[pr][14], v[pr][15], inv);
                int8_t* qp = out_i8 + o_row + d_sub;
                *reinterpret_cast<uint4*>(qp) = make_uint4(p0, p1, p2, p3);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(32)
void ferrite_w81_attn_qsa_pair_i8(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [max_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [max_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32 (two 128-ch FWHT groups)
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total                               // total query tokens T
) {
    const uint32_t lane  = threadIdx.x & 31u;                                // 0..31
    const uint32_t c     = lane & 15u;                                       // 0..15
    const uint32_t h     = lane >> 4u;                                       // 0..1
    const uint32_t kv_head   = __builtin_amdgcn_readfirstlane(blockIdx.x);   // 0..1
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t r0    = tok_group * 2u;
    const uint32_t r1    = r0 + 1u;
    if (r0 >= t_total) return;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0 = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1 = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;                                      // 0 for r0, 1 for r1
    const uint32_t hi        = c & 7u;                                       // 0..7 GQA head index
    const uint32_t q_head    = kv_head * 8u + hi;                            // 0..15
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    // Load Q into 16 f16x8 WMMA B-fragments (64 VGPRs).
    qsa_pair_v8hf qf[16];
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            qf[t] = qsa_pair_mk_v8hf(
                make_uint2(qsa_pair_from_bf16w(u.x), qsa_pair_from_bf16w(u.y)),
                make_uint2(qsa_pair_from_bf16w(u.z), qsa_pair_from_bf16w(u.w)));
        }
    }

    qsa_pair_v8f acc[16];
    const qsa_pair_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kQsaPairLog2E;

        // Wave32 register-cached symmetric lockstep merge over selected pages
        // (complete + partial causal boundary pages unified). Each wave caches
        // 32 upcoming page IDs from bt0 and bt1 across its 32 lanes (2 VGPRs),
        // refilling once every >= 16 consumed pages.
        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (static_cast<int>(lane) < n0) ? bt0[lane] : -1;
        int w1 = (static_cast<int>(lane) < n1) ? bt1[lane] : -2;
        while (i0 < n0 || i1 < n1) {
            if (i0 - base0 >= 16 && i0 < n0) {
                base0 = i0;
                w0 = (base0 + static_cast<int>(lane) < n0) ? bt0[base0 + static_cast<int>(lane)] : -1;
            }
            if (i1 - base1 >= 16 && i1 < n1) {
                base1 = i1;
                w1 = (base1 + static_cast<int>(lane) < n1) ? bt1[base1 + static_cast<int>(lane)] : -2;
            }
            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < n0 && i1 < n1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < n1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < n0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < n0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < n1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            qsa_pair_step_16keys(
                k_pages, k_scales, v_pages, v_scales, kv_head,
                blk_id, my_mask, mul,
                qf, acc, m_ref, l_i, c, h
            );
        }
    }

    qsa_pair_epilogue(qg_bf16, out_i8, out_scales, acc, l_i, tok, q_head, valid_row, h);
}

// ============================================================================
// Wave 88 — Occupancy-optimized BQ=2 GQA-8 f16-WMMA sparse QSA prefill kernel
// (`ferrite_w88_attn_qsa_pair_i8_lds`).
//
// Same signature, grid (2, ceil(T/2), 1), and block (32, 1, 1) as
// `ferrite_w81_attn_qsa_pair_i8`, but stages `qf[16]` (64 VGPRs) in 8 KiB LDS
// (`smem.q[16][32]`) and reuses the same 8 KiB LDS union (`smem.acc_hi[8][32]`)
// to hold `acc[8..15]` during epilogue group 0, dropping VGPRs from 242 -> <=160
// with 0 B private segment, 0 spills, and bit-exact parity vs `w81`.
// ============================================================================
namespace {

struct __attribute__((aligned(16))) QsaPairW88Smem {
    union {
        uint4 q[16][32];          // 8,192 B: f16 WMMA B-fragments (lane-private)
        struct {
            float4 lo[8][32];     // 4,096 B: acc[8..15] elements 0..3 (epilogue)
            float4 hi[8][32];     // 4,096 B: acc[8..15] elements 4..7 (epilogue)
        } acc_hi;                 // 8,192 B: reuses dead q space in epilogue
    };
    struct {
        float4 lo[2][32];         // 1,024 B: acc[14..15] elements 0..3
        float4 hi[2][32];         // 1,024 B: acc[14..15] elements 4..7
    } acc_tail;                   // 2,048 B: tail 32 dims kept in LDS during loop
};                                // Total = 10,240 B (<= 10.6 KiB -> 6 CTAs/CU)

__device__ __forceinline__ void qsa_pair_step_16keys_lds(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    QsaPairW88Smem& smem,
    qsa_pair_v8f (&acc)[14],
    float& m_ref, float& l_i,
    uint32_t lane, uint32_t c, uint32_t h
) {
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok = (bid >= 0);
        safe_blk[b] = ok ? static_cast<uint32_t>(bid) : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    // QK: stream Q fragments from LDS (zero persistent Q VGPRs) while prefetching K 1-ahead.
    qsa_pair_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    const volatile uint4* qlp = &smem.q[0][lane];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        uint2 k_nxt = make_uint2(0u, 0u);
        if (g + 1 < 16) {
            k_nxt = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 1)) + 8u * h);
        }
        const volatile uint4* p0 = qlp + g * 32;
        const uint4 qraw = make_uint4(p0->x, p0->y, p0->z, p0->w);
        const qsa_pair_v8hf qf0 = qsa_pair_mk_v8hf(make_uint2(qraw.x, qraw.y), make_uint2(qraw.z, qraw.w));
        const qsa_pair_v8hf kb0 = qsa_pair_i8x8_to_v8hf(k_pre);
        __builtin_amdgcn_sched_barrier(0);
        s = qsa_pair_wmma_f16(kb0, qf0, s);
        __builtin_amdgcn_sched_barrier(0);
        if (g + 1 < 16) {
            k_pre = k_nxt;
        }
    }

    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (qsa_pair_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, qsa_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = qsa_pair_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 14; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        #pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            float4 lo4 = smem.acc_tail.lo[t][lane];
            lo4.x *= alpha; lo4.y *= alpha; lo4.z *= alpha; lo4.w *= alpha;
            smem.acc_tail.lo[t][lane] = lo4;
            __builtin_amdgcn_sched_barrier(0);
            float4 hi4 = smem.acc_tail.hi[t][lane];
            hi4.x *= alpha; hi4.y *= alpha; hi4.z *= alpha; hi4.w *= alpha;
            smem.acc_tail.hi[t][lane] = hi4;
            __builtin_amdgcn_sched_barrier(0);
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    float lsum = 0.0f;
    uint32_t pw[4];
    #pragma unroll
    for (int ep = 0; ep < 4; ++ep) {
        const int e0 = 2 * ep + 0;
        const int e1 = 2 * ep + 1;
        const bool ok0 = ((half_mask >> static_cast<uint32_t>(e0)) & 1u) != 0u;
        const bool ok1 = ((half_mask >> static_cast<uint32_t>(e1)) & 1u) != 0u;
        const float p0 = ok0 ? qsa_pair_ex2(sc[e0] - m_ref) : 0.0f;
        const float p1 = ok1 ? qsa_pair_ex2(sc[e1] - m_ref) : 0.0f;
        const float vse0 = ((h == 0u) ? vs_s[e0] : vs_s[8 + e0]) * kQsaPairVBoost;
        const float vse1 = ((h == 0u) ? vs_s[e1] : vs_s[8 + e1]) * kQsaPairVBoost;
        lsum += p0 + p1;
        pw[ep] = qsa_pair_pk_f16(ok0 ? (p0 * vse0) : 0.0f, ok1 ? (p1 * vse1) : 0.0f);
        __builtin_amdgcn_sched_barrier(0);
    }
    l_i += lsum;

    const qsa_pair_v8hf pf = qsa_pair_mk_v8hf(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    qsa_pair_v8s tr0 = qsa_pair_load_tr_b128(vptr);
    qsa_pair_v8s tr1 = qsa_pair_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 7; ++p) {
        const qsa_pair_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        __builtin_amdgcn_sched_barrier(0);
        acc[2 * p + 0] = qsa_pair_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = qsa_pair_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
        __builtin_amdgcn_sched_barrier(0);
    }
    {
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr1, vf_even, vf_odd);
        __builtin_amdgcn_sched_barrier(0);
        {
            const float4 lo0 = smem.acc_tail.lo[0][lane];
            const float4 hi0 = smem.acc_tail.hi[0][lane];
            qsa_pair_v8f a14 = qsa_pair_v8f{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
            a14 = qsa_pair_wmma_f16(vf_even, pf, a14);
            smem.acc_tail.lo[0][lane] = make_float4(a14[0], a14[1], a14[2], a14[3]);
            smem.acc_tail.hi[0][lane] = make_float4(a14[4], a14[5], a14[6], a14[7]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const float4 lo1 = smem.acc_tail.lo[1][lane];
            const float4 hi1 = smem.acc_tail.hi[1][lane];
            qsa_pair_v8f a15 = qsa_pair_v8f{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
            a15 = qsa_pair_wmma_f16(vf_odd, pf, a15);
            smem.acc_tail.lo[1][lane] = make_float4(a15[0], a15[1], a15[2], a15[3]);
            smem.acc_tail.hi[1][lane] = make_float4(a15[4], a15[5], a15[6], a15[7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

__device__ __forceinline__ void qsa_pair_epilogue_lds(
    const uint16_t* __restrict__ qg_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    const QsaPairW88Smem& smem,
    const qsa_pair_v8f& acc0, const qsa_pair_v8f& acc1,
    const qsa_pair_v8f& acc2, const qsa_pair_v8f& acc3,
    const qsa_pair_v8f& acc4, const qsa_pair_v8f& acc5,
    const qsa_pair_v8f& acc6, const qsa_pair_v8f& acc7,
    float l_i,
    uint32_t lane, uint32_t tok, uint32_t q_head, bool valid_row, uint32_t h
) {
    const float l_tot = l_i + qsa_dpp_xor16_f(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kQsaPairVBoost * l_tot)) : 0.0f;
    const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
    const uint64_t g_row   = row_idx * 512u + 256u;
    const uint64_t o_row   = row_idx * 256u;
    const uint64_t sc_row  = row_idx * 2u;

    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const uint32_t d0 = static_cast<uint32_t>(grp) * 128u;
        float v[4][16];

        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
            uint4 g0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 g1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_row) {
                const uint16_t* gp = qg_bf16 + g_row + d_sub;
                g0 = *reinterpret_cast<const uint4*>(gp + 0u);
                g1 = *reinterpret_cast<const uint4*>(gp + 8u);
            }
            qsa_pair_v8f ae, ao;
            if (grp == 0) {
                ae = (pr == 0) ? acc0 : ((pr == 1) ? acc2 : ((pr == 2) ? acc4 : acc6));
                ao = (pr == 0) ? acc1 : ((pr == 1) ? acc3 : ((pr == 2) ? acc5 : acc7));
            } else {
                const float4 elo = smem.acc_hi.lo[2 * pr + 0][lane];
                const float4 ehi = smem.acc_hi.hi[2 * pr + 0][lane];
                ae = qsa_pair_v8f{elo.x, elo.y, elo.z, elo.w, ehi.x, ehi.y, ehi.z, ehi.w};
                const float4 olo = smem.acc_hi.lo[2 * pr + 1][lane];
                const float4 ohi = smem.acc_hi.hi[2 * pr + 1][lane];
                ao = qsa_pair_v8f{olo.x, olo.y, olo.z, olo.w, ohi.x, ohi.y, ohi.z, ohi.w};
            }
            qsa_pair_gate_pair(ae[0], ao[0], inv_l, g0.x, v[pr][ 0], v[pr][ 1]);
            qsa_pair_gate_pair(ae[1], ao[1], inv_l, g0.y, v[pr][ 2], v[pr][ 3]);
            qsa_pair_gate_pair(ae[2], ao[2], inv_l, g0.z, v[pr][ 4], v[pr][ 5]);
            qsa_pair_gate_pair(ae[3], ao[3], inv_l, g0.w, v[pr][ 6], v[pr][ 7]);
            qsa_pair_gate_pair(ae[4], ao[4], inv_l, g1.x, v[pr][ 8], v[pr][ 9]);
            qsa_pair_gate_pair(ae[5], ao[5], inv_l, g1.y, v[pr][10], v[pr][11]);
            qsa_pair_gate_pair(ae[6], ao[6], inv_l, g1.z, v[pr][12], v[pr][13]);
            qsa_pair_gate_pair(ae[7], ao[7], inv_l, g1.w, v[pr][14], v[pr][15]);
        }

        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = qsa_dpp_xor16_f(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        float m = 0.0f;
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        }
        m = fmaxf(m, qsa_dpp_xor16_f(m));

        const float amax_s = fmaxf(m, 1e-12f);
        const float inv    = 127.0f / amax_s;
        const float sc     = amax_s / 127.0f;

        if (valid_row) {
            if (h == 0u) out_scales[sc_row + static_cast<uint64_t>(grp)] = sc;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
                const uint32_t p0 = qsa_pair_pack_i8x4(v[pr][ 0], v[pr][ 1], v[pr][ 2], v[pr][ 3], inv);
                const uint32_t p1 = qsa_pair_pack_i8x4(v[pr][ 4], v[pr][ 5], v[pr][ 6], v[pr][ 7], inv);
                const uint32_t p2 = qsa_pair_pack_i8x4(v[pr][ 8], v[pr][ 9], v[pr][10], v[pr][11], inv);
                const uint32_t p3 = qsa_pair_pack_i8x4(v[pr][12], v[pr][13], v[pr][14], v[pr][15], inv);
                int8_t* qp = out_i8 + o_row + d_sub;
                *reinterpret_cast<uint4*>(qp) = make_uint4(p0, p1, p2, p3);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(32)
void ferrite_w88_attn_qsa_pair_i8_lds(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [max_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [max_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32 (two 128-ch FWHT groups)
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total                               // total query tokens T
) {
    const uint32_t lane  = threadIdx.x & 31u;                                // 0..31
    const uint32_t c     = lane & 15u;                                       // 0..15
    const uint32_t h     = lane >> 4u;                                       // 0..1
    const uint32_t kv_head   = __builtin_amdgcn_readfirstlane(blockIdx.x);   // 0..1
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t r0    = tok_group * 2u;
    const uint32_t r1    = r0 + 1u;
    if (r0 >= t_total) return;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0 = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1 = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;                                      // 0 for r0, 1 for r1
    const uint32_t hi        = c & 7u;                                       // 0..7 GQA head index
    const uint32_t q_head    = kv_head * 8u + hi;                            // 0..15
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    // Stage 16 f16x8 WMMA B-fragments in LDS (saves 64 VGPRs across the merge loop).
    __shared__ QsaPairW88Smem smem;
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            smem.q[t][lane] = make_uint4(
                qsa_pair_from_bf16w(u.x), qsa_pair_from_bf16w(u.y),
                qsa_pair_from_bf16w(u.z), qsa_pair_from_bf16w(u.w));
            __builtin_amdgcn_sched_barrier(0);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    #if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
    #endif
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    }

    qsa_pair_v8f acc[14];
    const qsa_pair_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 14; ++dt) {
        acc[dt] = zero_v8f;
    }
    {
        const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        smem.acc_tail.lo[0][lane] = z4;
        smem.acc_tail.hi[0][lane] = z4;
        smem.acc_tail.lo[1][lane] = z4;
        smem.acc_tail.hi[1][lane] = z4;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    #if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
    #endif
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kQsaPairLog2E;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (static_cast<int>(lane) < n0) ? bt0[lane] : -1;
        int w1 = (static_cast<int>(lane) < n1) ? bt1[lane] : -2;
        while (i0 < n0 || i1 < n1) {
            if (i0 - base0 >= 16 && i0 < n0) {
                base0 = i0;
                w0 = (base0 + static_cast<int>(lane) < n0) ? bt0[base0 + static_cast<int>(lane)] : -1;
            }
            if (i1 - base1 >= 16 && i1 < n1) {
                base1 = i1;
                w1 = (base1 + static_cast<int>(lane) < n1) ? bt1[base1 + static_cast<int>(lane)] : -2;
            }
            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < n0 && i1 < n1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < n1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < n0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < n0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < n1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            qsa_pair_step_16keys_lds(
                k_pages, k_scales, v_pages, v_scales, kv_head,
                blk_id, my_mask, mul,
                smem, acc, m_ref, l_i, lane, c, h
            );
        }
    }

    // Spill acc[8..13] into dead Q LDS union and copy acc_tail[0..1] -> acc_hi[6..7].
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    #pragma unroll
    for (int dt = 0; dt < 6; ++dt) {
        const qsa_pair_v8f a = acc[8 + dt];
        smem.acc_hi.lo[dt][lane] = make_float4(a[0], a[1], a[2], a[3]);
        smem.acc_hi.hi[dt][lane] = make_float4(a[4], a[5], a[6], a[7]);
    }
    smem.acc_hi.lo[6][lane] = smem.acc_tail.lo[0][lane];
    smem.acc_hi.hi[6][lane] = smem.acc_tail.hi[0][lane];
    smem.acc_hi.lo[7][lane] = smem.acc_tail.lo[1][lane];
    smem.acc_hi.hi[7][lane] = smem.acc_tail.hi[1][lane];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

    qsa_pair_epilogue_lds(
        qg_bf16, out_i8, out_scales, smem,
        acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
        l_i, lane, tok, q_head, valid_row, h);
}

// ============================================================================
// Wave 83 — Split-KV companion to `ferrite_w81_attn_qsa_pair_i8` for low-T decode
// (`T=8`, `splits=8` -> `grid = (2, ceil(T/2), splits) = (2, 4, 8) = 64` CTAs).
// Partitions merged pages across `split_id` by `(pg % n_splits) == split_id`
// (fast bitmask when `n_splits` is power-of-2) so shared pages between `(r0, r1)`
// stay in the same split with 0 B LDS and 0 spills, writing `(o_part, m_part,
// l_part)` for `ferrite_w83_attn_qsa_pair_splitkv_combine`.
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_w83_attn_qsa_pair_splitkv_i8(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const int8_t* __restrict__ k_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [max_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [max_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    float* __restrict__ o_part,                    // [T, 16, n_splits, 256] f32
    float* __restrict__ m_part,                    // [T, 16, n_splits] f32
    float* __restrict__ l_part,                    // [T, 16, n_splits] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total                               // total query tokens T
) {
    const uint32_t lane  = threadIdx.x & 31u;                                // 0..31
    const uint32_t c     = lane & 15u;                                       // 0..15
    const uint32_t h     = lane >> 4u;                                       // 0..1
    const uint32_t kv_head   = __builtin_amdgcn_readfirstlane(blockIdx.x);   // 0..1
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t split_id  = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t n_splits  = __builtin_amdgcn_readfirstlane(gridDim.z);
    const uint32_t r0    = tok_group * 2u;
    const uint32_t r1    = r0 + 1u;
    if (r0 >= t_total || n_splits == 0u) return;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0 = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1 = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;                                      // 0 for r0, 1 for r1
    const uint32_t hi        = c & 7u;                                       // 0..7 GQA head index
    const uint32_t q_head    = kv_head * 8u + hi;                            // 0..15
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    // Load Q into 16 f16x8 WMMA B-fragments (64 VGPRs).
    qsa_pair_v8hf qf[16];
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            qf[t] = qsa_pair_mk_v8hf(
                make_uint2(qsa_pair_from_bf16w(u.x), qsa_pair_from_bf16w(u.y)),
                make_uint2(qsa_pair_from_bf16w(u.z), qsa_pair_from_bf16w(u.w)));
        }
    }

    qsa_pair_v8f acc[16];
    const qsa_pair_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kQsaPairLog2E;

        const bool pow2_splits = ((n_splits & (n_splits - 1u)) == 0u);
        const uint32_t split_mask = n_splits - 1u;
        auto split_match = [&](uint32_t pg) -> bool {
            return pow2_splits ? ((pg & split_mask) == split_id) : ((pg % n_splits) == split_id);
        };

        auto refill_list = [&](const int32_t* bt, int n, int i, int& base, int& buf_len,
                               int& w, int& raw_p, uint32_t& raw_mask, int& scan) {
            if ((buf_len - (i - base)) < 16 && (raw_mask != 0u || scan < n)) {
                const int consumed = i - base;
                const int rem = buf_len - consumed;
                if (consumed > 0 && rem > 0) {
                    w = __shfl(w, static_cast<int>(lane) + consumed, 32);
                    buf_len = rem;
                } else if (consumed > 0) {
                    buf_len = 0;
                }
                base = i;
                while (buf_len < 20 && (raw_mask != 0u || scan < n)) {
                    if (raw_mask == 0u) {
                        raw_p = (scan + static_cast<int>(lane) < n)
                              ? bt[scan + static_cast<int>(lane)] : -1;
                        const bool hit = (raw_p >= 0) && split_match(static_cast<uint32_t>(raw_p));
                        raw_mask = __builtin_amdgcn_ballot_w32(hit);
                        scan += 32;
                    }
                    while (raw_mask != 0u && buf_len < 32) {
                        const int sl = __builtin_ctz(raw_mask);
                        raw_mask &= (raw_mask - 1u);
                        const int pg = __builtin_amdgcn_readlane(raw_p, sl);
                        if (static_cast<int>(lane) == buf_len) w = pg;
                        ++buf_len;
                    }
                }
            }
        };

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int buf_len0 = 0, buf_len1 = 0;
        int w0 = -1, w1 = -2;
        int raw_p0 = -1, raw_p1 = -2;
        uint32_t raw_mask0 = 0u, raw_mask1 = 0u;
        int scan0 = 0, scan1 = 0;

        while (true) {
            refill_list(bt0, n0, i0, base0, buf_len0, w0, raw_p0, raw_mask0, scan0);
            refill_list(bt1, n1, i1, base1, buf_len1, w1, raw_p1, raw_mask1, scan1);
            const int end0 = base0 + buf_len0;
            const int end1 = base1 + buf_len1;
            if (i0 >= end0 && i1 >= end1) break;

            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < end0 && i1 < end1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < end1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < end0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < end0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < end1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            qsa_pair_step_16keys(
                k_pages, k_scales, v_pages, v_scales, kv_head,
                blk_id, my_mask, mul,
                qf, acc, m_ref, l_i, c, h
            );
        }
    }

    const float l_tot = l_i + qsa_dpp_xor16_f(l_i);
    if (valid_row) {
        const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
        if (h == 0u) {
            const uint64_t ml_idx = row_idx * n_splits + split_id;
            m_part[ml_idx] = (l_tot > 0.0f) ? m_ref : -3.0e38f;
            l_part[ml_idx] = l_tot;
        }
        const float inv_vboost = 1.0f / kQsaPairVBoost;
        float* op = o_part + (row_idx * n_splits + split_id) * 256u;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t d_sub = static_cast<uint32_t>(p) * 32u + 16u * h;
            const qsa_pair_v8f ae = acc[2 * p + 0];
            const qsa_pair_v8f ao = acc[2 * p + 1];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                *reinterpret_cast<float4*>(op + d_sub + static_cast<uint32_t>(e) * 4u) = make_float4(
                    ae[2 * e + 0] * inv_vboost,
                    ao[2 * e + 0] * inv_vboost,
                    ae[2 * e + 1] * inv_vboost,
                    ao[2 * e + 1] * inv_vboost
                );
            }
        }
    }
}

// ============================================================================
// Wave 83 — Split-KV combine + sigmoid gate + 2x128-ch FWHT + INT8 quantize.
// Grid: (16, T, 1), Block: 64 (2 Wave32s: grp 0 = dims 0..127, grp 1 = 128..255).
// Zero LDS, zero barriers, zero spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void ferrite_w83_attn_qsa_pair_splitkv_combine(
    const float* __restrict__ o_part,              // [T, 16, n_splits, 256] f32
    const float* __restrict__ m_part,              // [T, 16, n_splits] f32
    const float* __restrict__ l_part,              // [T, 16, n_splits] f32
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    uint32_t n_splits
) {
    if (n_splits == 0u) return;
    const uint32_t q_head = blockIdx.x;            // 0..15
    const uint32_t tok    = ferrite_block_y();            // 0..T-1
    const uint32_t tid    = threadIdx.x;           // 0..63
    const uint32_t grp    = tid >> 5u;             // 0..1 (128-ch FWHT group)
    const uint32_t lane   = tid & 31u;             // 0..31

    const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
    const uint64_t ml_base = row_idx * n_splits;

    float m_all = -3.0e38f;
    for (uint32_t s0 = 0u; s0 < n_splits; s0 += 32u) {
        const uint32_t s = s0 + lane;
        const bool ok = (s < n_splits);
        const float l_s = ok ? l_part[ml_base + s] : 0.0f;
        const float m_s = (ok && l_s > 0.0f) ? m_part[ml_base + s] : -3.0e38f;
        m_all = fmaxf(m_all, qsa_dpp_reduce_max(m_s));
    }

    float l_all = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint64_t o_row_base = (row_idx * n_splits) * 256u + grp * 128u + lane * 4u;

    for (uint32_t s0 = 0u; s0 < n_splits; s0 += 32u) {
        const uint32_t s = s0 + lane;
        const bool ok = (s < n_splits);
        const float l_s = ok ? l_part[ml_base + s] : 0.0f;
        const float m_s = (ok && l_s > 0.0f) ? m_part[ml_base + s] : -3.0e38f;
        const float alpha_lane = (ok && l_s > 0.0f) ? qsa_pair_ex2(m_s - m_all) : 0.0f;
        l_all += qsa_dpp_reduce_sum(l_s * alpha_lane);

        const uint32_t cnt = min(32u, n_splits - s0);
        for (uint32_t k = 0u; k < cnt; ++k) {
            const float w = __uint_as_float(static_cast<uint32_t>(
                __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(alpha_lane)), static_cast<int>(k))));
            if (w > 0.0f) {
                const float4 ov = *reinterpret_cast<const float4*>(
                    o_part + o_row_base + static_cast<uint64_t>(s0 + k) * 256u);
                a0 = fmaf(ov.x, w, a0);
                a1 = fmaf(ov.y, w, a1);
                a2 = fmaf(ov.z, w, a2);
                a3 = fmaf(ov.w, w, a3);
            }
        }
    }

    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const uint64_t g_base = row_idx * 512u + 256u + grp * 128u + lane * 4u;
    const uint2 g = *reinterpret_cast<const uint2*>(qg_bf16 + g_base);
    a0 = (a0 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(g.x & 0xFFFFu))));
    a1 = (a1 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(g.x >> 16u))));
    a2 = (a2 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(g.y & 0xFFFFu))));
    a3 = (a3 * inv_l) / (1.0f + __expf(-ferrite_bf16_to_f32(static_cast<uint16_t>(g.y >> 16u))));

    qsa_fwht128_dpp(a0, a1, a2, a3, lane);
    const float amax = qsa_dpp_reduce_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
    const float amax_s = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_s;

    *reinterpret_cast<uint32_t*>(out_i8 + row_idx * 256u + grp * 128u + lane * 4u) =
        qsa_pair_pack_i8x4(a0, a1, a2, a3, inv_s);
    if (lane == 0u) {
        out_scales[row_idx * 2u + grp] = amax_s / 127.0f;
    }
}

// ============================================================================
// Wave 97 — Dynamic Paged Shared-Pool QSA Attention Kernels
//
// Translates per-slot logical page IDs via `page_table[slot, logical_pg]`
// into physical shared KV pool indices while preserving exact logical causal
// masking (`logical_pg * 4 + s <= pos_q`).
// ============================================================================
namespace {

__device__ __forceinline__ void qsa_load_page_paged(
    QsaPageBuf& b, uint32_t pi, uint32_t n_pages, const int32_t* pages,
    const uint32_t* pt, uint32_t pt_stride,
    uint32_t kv_head, const uint32_t* k32, const uint32_t* v32,
    const float* ks, const float* vs, uint32_t lane)
{
    if (pi < n_pages) {
        const int32_t raw_pg = __builtin_amdgcn_readfirstlane(pages[pi]);
        const bool pg_ok = (raw_pg >= 0) && (static_cast<uint32_t>(raw_pg) < pt_stride);
        const uint32_t phys_pg = pg_ok
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(raw_pg)])
            : 0xFFFFFFFFu;
        if (phys_pg != 0xFFFFFFFFu) {
            b.page = static_cast<uint32_t>(raw_pg);
            const uint64_t scp = (static_cast<uint64_t>(phys_pg) * 2u + kv_head) * 4u;
            b.ksc = *reinterpret_cast<const float4*>(ks + scp);
            b.vsc = *reinterpret_cast<const float4*>(vs + scp);
            const uint64_t wb = scp * 64u + lane;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                b.kw[s * 2u + 0u] = k32[wb + s * 64u];
                b.kw[s * 2u + 1u] = k32[wb + s * 64u + 32u];
                b.vw[s * 2u + 0u] = v32[wb + s * 64u];
                b.vw[s * 2u + 1u] = v32[wb + s * 64u + 32u];
            }
            return;
        }
    }
    b.page = 0x3FFFFFFFu;
    b.ksc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    b.vsc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) { b.kw[j] = 0u; b.vw[j] = 0u; }
}

__device__ __forceinline__ void qsa_pair_step_16keys_paged(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ pt,
    uint32_t pt_stride,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    const qsa_pair_v8hf (&qf)[16],
    qsa_pair_v8f (&acc)[16],
    float& m_ref, float& l_i,
    uint32_t c, uint32_t h
) {
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok_log = (bid >= 0) && (static_cast<uint32_t>(bid) < pt_stride);
        const uint32_t phys = ok_log
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(bid)])
            : 0xFFFFFFFFu;
        const bool ok = (phys != 0xFFFFFFFFu);
        safe_blk[b] = ok ? phys : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    qsa_pair_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre0 = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    uint2 k_pre1 = *reinterpret_cast<const uint2*>(kptr + 16u + 8u * h);
    #pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt0 = make_uint2(0u, 0u);
        uint2 k_nxt1 = make_uint2(0u, 0u);
        if (g + 2 < 16) {
            k_nxt0 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 2)) + 8u * h);
            k_nxt1 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 3)) + 8u * h);
        }
        const qsa_pair_v8hf kb0 = qsa_pair_i8x8_to_v8hf(k_pre0);
        const qsa_pair_v8hf kb1 = qsa_pair_i8x8_to_v8hf(k_pre1);
        __builtin_amdgcn_sched_barrier(0);
        s = qsa_pair_wmma_f16(kb0, qf[g + 0], s);
        s = qsa_pair_wmma_f16(kb1, qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre0 = k_nxt0;
            k_pre1 = k_nxt1;
        }
    }

    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (qsa_pair_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, qsa_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = qsa_pair_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    float pv[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float p   = ok ? qsa_pair_ex2(sc[e] - m_ref) : 0.0f;
        const float vse = ((h == 0u) ? vs_s[e] : vs_s[8 + e]) * kQsaPairVBoost;
        lsum += p;
        pv[e] = ok ? (p * vse) : 0.0f;
    }
    l_i += lsum;

    const uint32_t pw0 = qsa_pair_pk_f16(pv[0], pv[1]);
    const uint32_t pw1 = qsa_pair_pk_f16(pv[2], pv[3]);
    const uint32_t pw2 = qsa_pair_pk_f16(pv[4], pv[5]);
    const uint32_t pw3 = qsa_pair_pk_f16(pv[6], pv[7]);
    const qsa_pair_v8hf pf = qsa_pair_mk_v8hf(make_uint2(pw0, pw1), make_uint2(pw2, pw3));

    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    qsa_pair_v8s tr0 = qsa_pair_load_tr_b128(vptr);
    qsa_pair_v8s tr1 = qsa_pair_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const qsa_pair_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        acc[2 * p + 0] = qsa_pair_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = qsa_pair_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
    }
}

__device__ __forceinline__ void qsa_pair_step_16keys_lds_paged(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ pt,
    uint32_t pt_stride,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    QsaPairW88Smem& smem,
    qsa_pair_v8f (&acc)[14],
    float& m_ref, float& l_i,
    uint32_t lane, uint32_t c, uint32_t h
) {
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok_log = (bid >= 0) && (static_cast<uint32_t>(bid) < pt_stride);
        const uint32_t phys = ok_log
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(bid)])
            : 0xFFFFFFFFu;
        const bool ok = (phys != 0xFFFFFFFFu);
        safe_blk[b] = ok ? phys : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    qsa_pair_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    const volatile uint4* qlp = &smem.q[0][lane];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        uint2 k_nxt = make_uint2(0u, 0u);
        if (g + 1 < 16) {
            k_nxt = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 1)) + 8u * h);
        }
        const volatile uint4* p0 = qlp + g * 32;
        const uint4 qraw = make_uint4(p0->x, p0->y, p0->z, p0->w);
        const qsa_pair_v8hf qf0 = qsa_pair_mk_v8hf(make_uint2(qraw.x, qraw.y), make_uint2(qraw.z, qraw.w));
        const qsa_pair_v8hf kb0 = qsa_pair_i8x8_to_v8hf(k_pre);
        __builtin_amdgcn_sched_barrier(0);
        s = qsa_pair_wmma_f16(kb0, qf0, s);
        __builtin_amdgcn_sched_barrier(0);
        if (g + 1 < 16) {
            k_pre = k_nxt;
        }
    }

    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (qsa_pair_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, qsa_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = qsa_pair_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 14; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        #pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            float4 lo4 = smem.acc_tail.lo[t][lane];
            lo4.x *= alpha; lo4.y *= alpha; lo4.z *= alpha; lo4.w *= alpha;
            smem.acc_tail.lo[t][lane] = lo4;
            __builtin_amdgcn_sched_barrier(0);
            float4 hi4 = smem.acc_tail.hi[t][lane];
            hi4.x *= alpha; hi4.y *= alpha; hi4.z *= alpha; hi4.w *= alpha;
            smem.acc_tail.hi[t][lane] = hi4;
            __builtin_amdgcn_sched_barrier(0);
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    float lsum = 0.0f;
    uint32_t pw[4];
    #pragma unroll
    for (int ep = 0; ep < 4; ++ep) {
        const int e0 = 2 * ep + 0;
        const int e1 = 2 * ep + 1;
        const bool ok0 = ((half_mask >> static_cast<uint32_t>(e0)) & 1u) != 0u;
        const bool ok1 = ((half_mask >> static_cast<uint32_t>(e1)) & 1u) != 0u;
        const float p0 = ok0 ? qsa_pair_ex2(sc[e0] - m_ref) : 0.0f;
        const float p1 = ok1 ? qsa_pair_ex2(sc[e1] - m_ref) : 0.0f;
        const float vse0 = ((h == 0u) ? vs_s[e0] : vs_s[8 + e0]) * kQsaPairVBoost;
        const float vse1 = ((h == 0u) ? vs_s[e1] : vs_s[8 + e1]) * kQsaPairVBoost;
        lsum += p0 + p1;
        pw[ep] = qsa_pair_pk_f16(ok0 ? (p0 * vse0) : 0.0f, ok1 ? (p1 * vse1) : 0.0f);
        __builtin_amdgcn_sched_barrier(0);
    }
    l_i += lsum;

    const qsa_pair_v8hf pf = qsa_pair_mk_v8hf(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    qsa_pair_v8s tr0 = qsa_pair_load_tr_b128(vptr);
    qsa_pair_v8s tr1 = qsa_pair_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 7; ++p) {
        const qsa_pair_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = qsa_pair_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        __builtin_amdgcn_sched_barrier(0);
        acc[2 * p + 0] = qsa_pair_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = qsa_pair_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
        __builtin_amdgcn_sched_barrier(0);
    }
    {
        qsa_pair_v8hf vf_even, vf_odd;
        qsa_pair_unpack_vtr_i8(tr1, vf_even, vf_odd);
        __builtin_amdgcn_sched_barrier(0);
        {
            const float4 lo0 = smem.acc_tail.lo[0][lane];
            const float4 hi0 = smem.acc_tail.hi[0][lane];
            qsa_pair_v8f a14 = qsa_pair_v8f{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
            a14 = qsa_pair_wmma_f16(vf_even, pf, a14);
            smem.acc_tail.lo[0][lane] = make_float4(a14[0], a14[1], a14[2], a14[3]);
            smem.acc_tail.hi[0][lane] = make_float4(a14[4], a14[5], a14[6], a14[7]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const float4 lo1 = smem.acc_tail.lo[1][lane];
            const float4 hi1 = smem.acc_tail.hi[1][lane];
            qsa_pair_v8f a15 = qsa_pair_v8f{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
            a15 = qsa_pair_wmma_f16(vf_odd, pf, a15);
            smem.acc_tail.lo[1][lane] = make_float4(a15[0], a15[1], a15[2], a15[3]);
            smem.acc_tail.hi[1][lane] = make_float4(a15[4], a15[5], a15[6], a15[7]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

} // namespace

// 5a: Paged exact serial QSA decode (`grid = (16, T, 1)`, `block = 32`).
extern "C" __global__ __launch_bounds__(32)
void ferrite_w97_attn_qsa_exact_i8_paged(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [pool_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [pool_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512] logical page IDs
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale,                          // 1/sqrt(256) = 0.0625
    const uint32_t* __restrict__ page_table,   // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,  // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t tok_per_seq
) {
    const uint32_t q_head = blockIdx.x;        // 0..15
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_head = q_head >> 3;      // GQA = 8
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane((tok_per_seq > 0u) ? (tok / tok_per_seq) : 0u);
    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8);

    if (n_pages > 0u) {
        QsaPageBuf cur, nxt, nxt2;
        qsa_load_page_paged(cur, 0u, n_pages, pages, pt, pt_stride, kv_head, k32, v32, k_scales, v_scales, lane);
        qsa_load_page_paged(nxt, 1u, n_pages, pages, pt, pt_stride, kv_head, k32, v32, k_scales, v_scales, lane);
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            qsa_load_page_paged(nxt2, pi + 2u, n_pages, pages, pt, pt_stride, kv_head, k32, v32, k_scales, v_scales, lane);
            qsa_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                             m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
            nxt = nxt2;
        }
    }

    const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
    const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
    qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_run, o0, o1, o2, o3, o4, o5, o6, o7, out_i8, out_scales);
}

// 5b: Paged 4-wave split-KV exact QSA decode (`grid = (16, T, 1)`, `block = 128`).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w97_attn_qsa_splitkv4_i8_paged(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256]
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [pool_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [pool_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T]
    int8_t* __restrict__ out_i8,               // [T, 16, 256]
    float* __restrict__ out_scales,            // [T, 16, 2]
    float attn_scale,
    const uint32_t* __restrict__ page_table,   // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,  // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t tok_per_seq
) {
    const uint32_t q_head = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t kv_head = q_head >> 3;
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane((tok_per_seq > 0u) ? (tok / tok_per_seq) : 0u);
    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint2 ql = *reinterpret_cast<const uint2*>(q_bf16 + q_base);
    const uint2 qh = *reinterpret_cast<const uint2*>(q_bf16 + q_base + 128u);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x & 0xFFFFu)) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.x >> 16u)) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y & 0xFFFFu)) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(ql.y >> 16u)) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x & 0xFFFFu)) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.x >> 16u)) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y & 0xFFFFu)) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(static_cast<uint16_t>(qh.y >> 16u)) * attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_pages_i8);
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_pages_i8);

    if (n_pages > wave) {
        QsaPageBuf cur, nxt;
        qsa_load_page_paged(cur, wave, n_pages, pages, pt, pt_stride, kv_head, k32, v32, k_scales, v_scales, lane);
        for (uint32_t pi = wave; pi < n_pages; pi += 4u) {
            qsa_load_page_paged(nxt, pi + 4u, n_pages, pages, pt, pt_stride, kv_head, k32, v32, k_scales, v_scales, lane);
            qsa_compute_page(cur, pos_q, q0, q1, q2, q3, q4, q5, q6, q7,
                             m_run, l_run, o0, o1, o2, o3, o4, o5, o6, o7);
            cur = nxt;
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    if (lane == 0u) {
        s_m[wave] = m_run;
        s_l[wave] = l_run;
    }
    s_o[wave][lane * 4u + 0u] = o0;
    s_o[wave][lane * 4u + 1u] = o1;
    s_o[wave][lane * 4u + 2u] = o2;
    s_o[wave][lane * 4u + 3u] = o3;
    s_o[wave][128u + lane * 4u + 0u] = o4;
    s_o[wave][128u + lane * 4u + 1u] = o5;
    s_o[wave][128u + lane * 4u + 2u] = o6;
    s_o[wave][128u + lane * 4u + 3u] = o7;
    __syncthreads();

    if (wave == 0u) {
        float m_all = -1e30f;
        for (uint32_t w = 0u; w < 4u; ++w) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) l_all += s_l[w] * __expf(s_m[w] - m_all);
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) {
                const float alpha_w = __expf(s_m[w] - m_all);
                a0 += s_o[w][lane * 4u + 0u] * alpha_w;
                a1 += s_o[w][lane * 4u + 1u] * alpha_w;
                a2 += s_o[w][lane * 4u + 2u] * alpha_w;
                a3 += s_o[w][lane * 4u + 3u] * alpha_w;
                a4 += s_o[w][128u + lane * 4u + 0u] * alpha_w;
                a5 += s_o[w][128u + lane * 4u + 1u] * alpha_w;
                a6 += s_o[w][128u + lane * 4u + 2u] * alpha_w;
                a7 += s_o[w][128u + lane * 4u + 3u] * alpha_w;
            }
        }
        const uint64_t g_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
        const uint64_t sc_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;
        qsa_epilogue_dpp_store(qg_bf16, g_base, q_base, sc_base, lane, l_all,
                               a0, a1, a2, a3, a4, a5, a6, a7, out_i8, out_scales);
    }
}

// 5c: Paged multi-seq BQ=2 split-KV pair attention.
// Grid: (2, tiles_per_seq * C, n_splits), Block: 128 (4 Wave32s, 8 toks/tile;
// also adapts cleanly if launched with block = 32, 2 toks/tile).
// Guarantees paired tokens `(tok0, tok1)` belong to the SAME physical `slot`.
extern "C" __global__ __launch_bounds__(128)
void ferrite_w97_attn_qsa_pair_splitkv_i8_paged(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const int8_t* __restrict__ k_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [pool_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [pool_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    float* __restrict__ o_part,                    // [T, 16, n_splits, 256] f32
    float* __restrict__ m_part,                    // [T, 16, n_splits] f32
    float* __restrict__ l_part,                    // [T, 16, n_splits] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total,                              // total query tokens T
    const uint32_t* __restrict__ page_table,       // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,      // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t tok_per_seq
) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = __builtin_amdgcn_readfirstlane(tid >> 5u);        // 0..3
    const uint32_t lane  = tid & 31u;                                        // 0..31
    const uint32_t c     = lane & 15u;                                       // 0..15
    const uint32_t h     = lane >> 4u;                                       // 0..1
    const uint32_t kv_head  = __builtin_amdgcn_readfirstlane(blockIdx.x);    // 0..1
    const uint32_t split_id = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t n_splits = __builtin_amdgcn_readfirstlane(gridDim.z);
    if (tok_per_seq == 0u || n_splits == 0u) return;

    const uint32_t toks_per_tile = __builtin_amdgcn_readfirstlane((blockDim.x >> 5u) * 2u);
    const uint32_t tiles_per_seq = (tok_per_seq + toks_per_tile - 1u) / toks_per_tile;
    const uint32_t batch_idx  = __builtin_amdgcn_readfirstlane(ferrite_block_y() / tiles_per_seq);
    const uint32_t local_tile = __builtin_amdgcn_readfirstlane(ferrite_block_y() - batch_idx * tiles_per_seq);
    const uint32_t slot       = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const uint32_t local_t0 = local_tile * toks_per_tile + wave * 2u;
    const uint32_t local_t1 = local_t0 + 1u;
    const bool valid0 = (local_t0 < tok_per_seq);
    const uint32_t tok0 = batch_idx * tok_per_seq + local_t0;
    if (!valid0 || tok0 >= t_total) return;

    const bool valid1 = (local_t1 < tok_per_seq) && (batch_idx * tok_per_seq + local_t1 < t_total);
    const uint32_t tok1 = valid1 ? (batch_idx * tok_per_seq + local_t1) : tok0;

    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[tok0]);
    const uint32_t raw_n1 = valid1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[tok1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0       = __builtin_amdgcn_readfirstlane(positions[tok0]);
    const uint32_t pos1       = valid1 ? __builtin_amdgcn_readfirstlane(positions[tok1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = valid1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = valid1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;                                      // 0 for tok0, 1 for tok1
    const uint32_t hi        = c & 7u;                                       // 0..7 GQA head index
    const uint32_t q_head    = kv_head * 8u + hi;                            // 0..15
    const uint32_t tok       = (qi == 0u) ? tok0 : tok1;
    const bool     valid_row = (qi == 0u) ? true : valid1;

    qsa_pair_v8hf qf[16];
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            qf[t] = qsa_pair_mk_v8hf(
                make_uint2(qsa_pair_from_bf16w(u.x), qsa_pair_from_bf16w(u.y)),
                make_uint2(qsa_pair_from_bf16w(u.z), qsa_pair_from_bf16w(u.w)));
        }
    }

    qsa_pair_v8f acc[16];
    const qsa_pair_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(tok0) * 512u;
        const int32_t* bt1 = valid1 ? (selected_pages + static_cast<uint64_t>(tok1) * 512u) : bt0;
        const float mul = attn_scale * kQsaPairLog2E;

        const bool pow2_splits = ((n_splits & (n_splits - 1u)) == 0u);
        const uint32_t split_mask = n_splits - 1u;
        auto split_match = [&](uint32_t pg) -> bool {
            return pow2_splits ? ((pg & split_mask) == split_id) : ((pg % n_splits) == split_id);
        };

        auto refill_list = [&](const int32_t* bt, int n, int i, int& base, int& buf_len,
                               int& w, int& raw_p, uint32_t& raw_mask, int& scan) {
            if ((buf_len - (i - base)) < 16 && (raw_mask != 0u || scan < n)) {
                const int consumed = i - base;
                const int rem = buf_len - consumed;
                if (consumed > 0 && rem > 0) {
                    w = __shfl(w, static_cast<int>(lane) + consumed, 32);
                    buf_len = rem;
                } else if (consumed > 0) {
                    buf_len = 0;
                }
                base = i;
                while (buf_len < 20 && (raw_mask != 0u || scan < n)) {
                    if (raw_mask == 0u) {
                        raw_p = (scan + static_cast<int>(lane) < n)
                              ? bt[scan + static_cast<int>(lane)] : -1;
                        const bool hit = (raw_p >= 0) && split_match(static_cast<uint32_t>(raw_p));
                        raw_mask = __builtin_amdgcn_ballot_w32(hit);
                        scan += 32;
                    }
                    while (raw_mask != 0u && buf_len < 32) {
                        const int sl = __builtin_ctz(raw_mask);
                        raw_mask &= (raw_mask - 1u);
                        const int pg = __builtin_amdgcn_readlane(raw_p, sl);
                        if (static_cast<int>(lane) == buf_len) w = pg;
                        ++buf_len;
                    }
                }
            }
        };

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int buf_len0 = 0, buf_len1 = 0;
        int w0 = -1, w1 = -2;
        int raw_p0 = -1, raw_p1 = -2;
        uint32_t raw_mask0 = 0u, raw_mask1 = 0u;
        int scan0 = 0, scan1 = 0;

        while (true) {
            refill_list(bt0, n0, i0, base0, buf_len0, w0, raw_p0, raw_mask0, scan0);
            refill_list(bt1, n1, i1, base1, buf_len1, w1, raw_p1, raw_mask1, scan1);
            const int end0 = base0 + buf_len0;
            const int end1 = base1 + buf_len1;
            if (i0 >= end0 && i1 >= end1) break;

            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < end0 && i1 < end1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < end1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < end0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < end0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < end1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            qsa_pair_step_16keys_paged(
                k_pages, k_scales, v_pages, v_scales, pt, pt_stride, kv_head,
                blk_id, my_mask, mul,
                qf, acc, m_ref, l_i, c, h
            );
        }
    }

    const float l_tot = l_i + qsa_dpp_xor16_f(l_i);
    if (valid_row) {
        const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
        if (h == 0u) {
            const uint64_t ml_idx = row_idx * n_splits + split_id;
            m_part[ml_idx] = (l_tot > 0.0f) ? m_ref : -3.0e38f;
            l_part[ml_idx] = l_tot;
        }
        const float inv_vboost = 1.0f / kQsaPairVBoost;
        float* op = o_part + (row_idx * n_splits + split_id) * 256u;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t d_sub = static_cast<uint32_t>(p) * 32u + 16u * h;
            const qsa_pair_v8f ae = acc[2 * p + 0];
            const qsa_pair_v8f ao = acc[2 * p + 1];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                *reinterpret_cast<float4*>(op + d_sub + static_cast<uint32_t>(e) * 4u) = make_float4(
                    ae[2 * e + 0] * inv_vboost,
                    ao[2 * e + 0] * inv_vboost,
                    ae[2 * e + 1] * inv_vboost,
                    ao[2 * e + 1] * inv_vboost
                );
            }
        }
    }
}

// 5d: Paged 4-wave BF16-WMMA GQA-8 exact QSA attention (`grid = (2, T, 1)`, `block = 128`).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] normed + rotated queries
    const uint16_t* __restrict__ qg_bf16,      // [T, 16, 512] interleaved q|gate
    const int8_t* __restrict__ k_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [pool_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [pool_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [pool_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    const uint32_t* __restrict__ positions,    // [T] query positions
    int8_t* __restrict__ out_i8,               // [T, 16, 256] rotated i8 for o_proj
    float* __restrict__ out_scales,            // [T, 16, 2] per-128-K scales
    float attn_scale,                          // 1/sqrt(256) = 0.0625
    const uint32_t* __restrict__ page_table,   // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,  // slot map in ctrl->flags
    uint32_t pt_stride
) {
    const uint32_t kv_head = blockIdx.x;       // 0..1
    const uint32_t tok = ferrite_block_y();           // 0..T-1
    const uint32_t tid = threadIdx.x;          // 0..127
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
    const uint32_t lane = tid & 31u;           // 0..31
    const uint32_t c = lane & 15u;             // 0..15
    const uint32_t h = lane >> 4;              // 0..1
    const uint32_t w_d0 = wave * 64u;          // 0, 64, 128, 192
    const uint32_t pos_q = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const int32_t* pages = selected_pages + static_cast<uint64_t>(tok) * 512u;
    const uint32_t slot_id = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, 0u));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot_id) * pt_stride;

    const uint64_t q_row = (static_cast<uint64_t>(tok) * 16u + (kv_head * 8u + (c & 7u))) * 256u
                         + w_d0 + h * 8u;
    const uint4 qv0 = *reinterpret_cast<const uint4*>(q_bf16 + q_row +  0u);
    const uint4 qv1 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 16u);
    const uint4 qv2 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 32u);
    const uint4 qv3 = *reinterpret_cast<const uint4*>(q_bf16 + q_row + 48u);
    const ferrite_qsa_w81_bf16v qf0 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv0);
    const ferrite_qsa_w81_bf16v qf1 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv1);
    const ferrite_qsa_w81_bf16v qf2 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv2);
    const ferrite_qsa_w81_bf16v qf3 = *reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&qv3);

    ferrite_qsa_w81_f32v o_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_w81_f32v o_acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -3.402823466e38f;
    float l_run = 0.0f;

    __shared__ __attribute__((aligned(16))) FerriteW81QsaSmem smem;
    __shared__ __attribute__((aligned(16))) float sScore[4][8][20];
    __shared__ __attribute__((aligned(16))) float sKsc[16];
    __shared__ __attribute__((aligned(16))) float sVsc[16];
    __shared__ float sL[8];

    const uint32_t slot = lane >> 3;
    const uint32_t k_idx = tid >> 3;
    const uint32_t b = lane & 7u;
    const uint32_t d_blk = b * 32u;
    const uint32_t k_even = wave * 4u;
    const uint32_t k_odd = k_even ^ 8u;
    const bool odd_b = (b & 1u) != 0u;
    const uint32_t v_col_a = odd_b ? k_odd : k_even;
    const uint32_t v_col_b = odd_b ? k_even : k_odd;
    const uint32_t v_off_a = odd_b ? 4u : 0u;
    const uint32_t v_off_b = odd_b ? 0u : 4u;
    const uint32_t v_rd_col = (h ^ ((c >> 2u) & 1u)) * 8u;
    const uint32_t k_lo_bit = h * 8u;

    #pragma unroll 1
    for (uint32_t pi0 = 0u; pi0 < n_pages; pi0 += 4u) {
        const int32_t r0 = (pi0 + 0u < n_pages) ? __builtin_amdgcn_readfirstlane(pages[pi0 + 0u]) : -1;
        const int32_t r1 = (pi0 + 1u < n_pages) ? __builtin_amdgcn_readfirstlane(pages[pi0 + 1u]) : -1;
        const int32_t r2 = (pi0 + 2u < n_pages) ? __builtin_amdgcn_readfirstlane(pages[pi0 + 2u]) : -1;
        const int32_t r3 = (pi0 + 3u < n_pages) ? __builtin_amdgcn_readfirstlane(pages[pi0 + 3u]) : -1;

        const uint32_t ph0 = (r0 >= 0 && static_cast<uint32_t>(r0) < pt_stride)
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(r0)]) : 0xFFFFFFFFu;
        const uint32_t ph1 = (r1 >= 0 && static_cast<uint32_t>(r1) < pt_stride)
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(r1)]) : 0xFFFFFFFFu;
        const uint32_t ph2 = (r2 >= 0 && static_cast<uint32_t>(r2) < pt_stride)
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(r2)]) : 0xFFFFFFFFu;
        const uint32_t ph3 = (r3 >= 0 && static_cast<uint32_t>(r3) < pt_stride)
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(r3)]) : 0xFFFFFFFFu;

        uint32_t vis_mask = 0u;
        if (ph0 != 0xFFFFFFFFu) vis_mask |= qsa_w81_page_vis_bits(static_cast<uint32_t>(r0), pos_q, 0u);
        if (ph1 != 0xFFFFFFFFu) vis_mask |= qsa_w81_page_vis_bits(static_cast<uint32_t>(r1), pos_q, 4u);
        if (ph2 != 0xFFFFFFFFu) vis_mask |= qsa_w81_page_vis_bits(static_cast<uint32_t>(r2), pos_q, 8u);
        if (ph3 != 0xFFFFFFFFu) vis_mask |= qsa_w81_page_vis_bits(static_cast<uint32_t>(r3), pos_q, 12u);
        if (vis_mask == 0u) continue;

        const uint32_t pg_w = (wave == 0u) ? ph0 : (wave == 1u) ? ph1 : (wave == 2u) ? ph2 : ph3;
        const bool key_vis = ((vis_mask >> k_idx) & 1u) != 0u;

        uint4 k_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 k_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
        if (key_vis) {
            const uint64_t kv_row =
                ((static_cast<uint64_t>(pg_w) * 2u + kv_head) * 4u + slot) * 256u + d_blk;
            k_lo = *reinterpret_cast<const uint4*>(k_pages_i8 + kv_row + 0u);
            k_hi = *reinterpret_cast<const uint4*>(k_pages_i8 + kv_row + 16u);
            v_lo = *reinterpret_cast<const uint4*>(v_pages_i8 + kv_row + 0u);
            v_hi = *reinterpret_cast<const uint4*>(v_pages_i8 + kv_row + 16u);
        }

        qsa_w81_store_i8x16_as_bf16(&smem.kv.sK[k_idx][d_blk + 0u], k_lo);
        qsa_w81_store_i8x16_as_bf16(&smem.kv.sK[k_idx][d_blk + 16u], k_hi);

        __syncthreads();

        if (lane == 0u) {
            if ((vis_mask >> (wave * 4u)) & 0xFu) {
                const uint64_t scp = (static_cast<uint64_t>(pg_w) * 2u + kv_head) * 4u;
                float4 ksc4 = *reinterpret_cast<const float4*>(k_scales + scp);
                ksc4.x *= attn_scale;
                ksc4.y *= attn_scale;
                ksc4.z *= attn_scale;
                ksc4.w *= attn_scale;
                *reinterpret_cast<float4*>(&sKsc[wave * 4u]) = ksc4;
                *reinterpret_cast<float4*>(&sVsc[wave * 4u]) =
                    *reinterpret_cast<const float4*>(v_scales + scp);
            } else {
                *reinterpret_cast<float4*>(&sKsc[wave * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&sVsc[wave * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        ferrite_qsa_w81_f32v s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint4 kv0 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 +  0u + k_lo_bit]);
            const uint4 kv1 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 16u + k_lo_bit]);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv0), qf0, s_part);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv1), qf1, s_part);
            const uint4 kv2 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 32u + k_lo_bit]);
            const uint4 kv3 = *reinterpret_cast<const uint4*>(&smem.kv.sK[c][w_d0 + 48u + k_lo_bit]);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv2), qf2, s_part);
            s_part = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&kv3), qf3, s_part);
        }
        if (c < 8u) {
            *reinterpret_cast<float4*>(&sScore[wave][c][k_lo_bit + 0u]) =
                make_float4(s_part[0], s_part[1], s_part[2], s_part[3]);
            *reinterpret_cast<float4*>(&sScore[wave][c][k_lo_bit + 4u]) =
                make_float4(s_part[4], s_part[5], s_part[6], s_part[7]);
        }

        #define FERRITE_W97_STORE_V_PAIR(W_EVEN, W_ODD, D_BASE) do { \
            const uint32_t va = qsa_w81_transpose4x4_i8(odd_b ? (W_ODD) : (W_EVEN), slot); \
            const uint32_t vb = qsa_w81_transpose4x4_i8(odd_b ? (W_EVEN) : (W_ODD), slot); \
            *reinterpret_cast<uint2*>(&smem.kv.sV[(D_BASE) + v_off_a + slot][v_col_a]) = \
                qsa_w81_i8x4_to_bf16x4(va); \
            *reinterpret_cast<uint2*>(&smem.kv.sV[(D_BASE) + v_off_b + slot][v_col_b]) = \
                qsa_w81_i8x4_to_bf16x4(vb); \
        } while (0)
        FERRITE_W97_STORE_V_PAIR(v_lo.x, v_lo.y, d_blk +  0u);
        FERRITE_W97_STORE_V_PAIR(v_lo.z, v_lo.w, d_blk +  8u);
        FERRITE_W97_STORE_V_PAIR(v_hi.x, v_hi.y, d_blk + 16u);
        FERRITE_W97_STORE_V_PAIR(v_hi.z, v_hi.w, d_blk + 24u);
        #undef FERRITE_W97_STORE_V_PAIR

        __syncthreads();

        const bool v0 = ((vis_mask >> (k_lo_bit + 0u)) & 1u) != 0u;
        const bool v1 = ((vis_mask >> (k_lo_bit + 1u)) & 1u) != 0u;
        const bool v2 = ((vis_mask >> (k_lo_bit + 2u)) & 1u) != 0u;
        const bool v3 = ((vis_mask >> (k_lo_bit + 3u)) & 1u) != 0u;
        const bool v4 = ((vis_mask >> (k_lo_bit + 4u)) & 1u) != 0u;
        const bool v5 = ((vis_mask >> (k_lo_bit + 5u)) & 1u) != 0u;
        const bool v6 = ((vis_mask >> (k_lo_bit + 6u)) & 1u) != 0u;
        const bool v7 = ((vis_mask >> (k_lo_bit + 7u)) & 1u) != 0u;

        float sc0 = -3.402823466e38f, sc1 = -3.402823466e38f;
        float sc2 = -3.402823466e38f, sc3 = -3.402823466e38f;
        float sc4 = -3.402823466e38f, sc5 = -3.402823466e38f;
        float sc6 = -3.402823466e38f, sc7 = -3.402823466e38f;
        float tile_max = -3.402823466e38f;

        if (c < 8u) {
            float4 sum_a = *reinterpret_cast<const float4*>(&sScore[0][c][k_lo_bit + 0u]);
            float4 sum_b = *reinterpret_cast<const float4*>(&sScore[0][c][k_lo_bit + 4u]);
            #pragma unroll
            for (uint32_t w = 1u; w < 4u; ++w) {
                const float4 sa = *reinterpret_cast<const float4*>(&sScore[w][c][k_lo_bit + 0u]);
                const float4 sb = *reinterpret_cast<const float4*>(&sScore[w][c][k_lo_bit + 4u]);
                sum_a.x += sa.x; sum_a.y += sa.y; sum_a.z += sa.z; sum_a.w += sa.w;
                sum_b.x += sb.x; sum_b.y += sb.y; sum_b.z += sb.z; sum_b.w += sb.w;
            }
            const float4 ksa = *reinterpret_cast<const float4*>(&sKsc[k_lo_bit + 0u]);
            const float4 ksb = *reinterpret_cast<const float4*>(&sKsc[k_lo_bit + 4u]);
            if (v0) { sc0 = sum_a.x * ksa.x; tile_max = fmaxf(tile_max, sc0); }
            if (v1) { sc1 = sum_a.y * ksa.y; tile_max = fmaxf(tile_max, sc1); }
            if (v2) { sc2 = sum_a.z * ksa.z; tile_max = fmaxf(tile_max, sc2); }
            if (v3) { sc3 = sum_a.w * ksa.w; tile_max = fmaxf(tile_max, sc3); }
            if (v4) { sc4 = sum_b.x * ksb.x; tile_max = fmaxf(tile_max, sc4); }
            if (v5) { sc5 = sum_b.y * ksb.y; tile_max = fmaxf(tile_max, sc5); }
            if (v6) { sc6 = sum_b.z * ksb.z; tile_max = fmaxf(tile_max, sc6); }
            if (v7) { sc7 = sum_b.w * ksb.w; tile_max = fmaxf(tile_max, sc7); }
        }
        tile_max = fmaxf(tile_max, qsa_dpp_xor16_f(tile_max));

        ferrite_qsa_w81_bf16v pf = {0, 0, 0, 0, 0, 0, 0, 0};
        float alpha = 0.0f;
        float m_new = m_run;
        float local_l = 0.0f;
        if (c < 8u) {
            const bool has_prev = (l_run > 0.0f);
            m_new = has_prev ? fmaxf(m_run, tile_max) : tile_max;
            alpha = has_prev ? __expf(m_run - m_new) : 0.0f;

            const float4 vsa = *reinterpret_cast<const float4*>(&sVsc[k_lo_bit + 0u]);
            if (v0) { const float p = __expf(sc0 - m_new); local_l += p; pf[0] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.x)); }
            if (v1) { const float p = __expf(sc1 - m_new); local_l += p; pf[1] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.y)); }
            if (v2) { const float p = __expf(sc2 - m_new); local_l += p; pf[2] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.z)); }
            if (v3) { const float p = __expf(sc3 - m_new); local_l += p; pf[3] = static_cast<short>(ferrite_f32_to_bf16(p * vsa.w)); }

            const float4 vsb = *reinterpret_cast<const float4*>(&sVsc[k_lo_bit + 4u]);
            if (v4) { const float p = __expf(sc4 - m_new); local_l += p; pf[4] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.x)); }
            if (v5) { const float p = __expf(sc5 - m_new); local_l += p; pf[5] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.y)); }
            if (v6) { const float p = __expf(sc6 - m_new); local_l += p; pf[6] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.z)); }
            if (v7) { const float p = __expf(sc7 - m_new); local_l += p; pf[7] = static_cast<short>(ferrite_f32_to_bf16(p * vsb.w)); }
        }
        const float tile_l = local_l + qsa_dpp_xor16_f(local_l);

        if (c < 8u) {
            qsa_w81_scale_acc(o_acc0, alpha);
            qsa_w81_scale_acc(o_acc1, alpha);
            qsa_w81_scale_acc(o_acc2, alpha);
            qsa_w81_scale_acc(o_acc3, alpha);
            l_run = l_run * alpha + tile_l;
            m_run = m_new;
        }

        {
            const uint4 vv0 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 +  0u + c][v_rd_col]);
            const uint4 vv1 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 16u + c][v_rd_col]);
            o_acc0 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv0), pf, o_acc0);
            o_acc1 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv1), pf, o_acc1);
            const uint4 vv2 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 32u + c][v_rd_col]);
            const uint4 vv3 = *reinterpret_cast<const uint4*>(&smem.kv.sV[w_d0 + 48u + c][v_rd_col]);
            o_acc2 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv2), pf, o_acc2);
            o_acc3 = ferrite_qsa_w81_bf16_wmma(*reinterpret_cast<const ferrite_qsa_w81_bf16v*>(&vv3), pf, o_acc3);
        }
    }

    __syncthreads();
    if (c < 8u) {
        const uint32_t d0 = w_d0 + k_lo_bit;
        *reinterpret_cast<float4*>(&smem.sO[c][d0 +  0u]) = make_float4(o_acc0[0], o_acc0[1], o_acc0[2], o_acc0[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 +  4u]) = make_float4(o_acc0[4], o_acc0[5], o_acc0[6], o_acc0[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 16u]) = make_float4(o_acc1[0], o_acc1[1], o_acc1[2], o_acc1[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 20u]) = make_float4(o_acc1[4], o_acc1[5], o_acc1[6], o_acc1[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 32u]) = make_float4(o_acc2[0], o_acc2[1], o_acc2[2], o_acc2[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 36u]) = make_float4(o_acc2[4], o_acc2[5], o_acc2[6], o_acc2[7]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 48u]) = make_float4(o_acc3[0], o_acc3[1], o_acc3[2], o_acc3[3]);
        *reinterpret_cast<float4*>(&smem.sO[c][d0 + 52u]) = make_float4(o_acc3[4], o_acc3[5], o_acc3[6], o_acc3[7]);
        if (wave == 0u && h == 0u) {
            sL[c] = l_run;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
        const uint32_t qh_local = wave * 2u + hi;
        const uint32_t q_head = kv_head * 8u + qh_local;
        const float l_val = sL[qh_local];

        const float4 lo = *reinterpret_cast<const float4*>(&smem.sO[qh_local][lane * 4u]);
        const float4 ho = *reinterpret_cast<const float4*>(&smem.sO[qh_local][128u + lane * 4u]);

        const uint64_t oi8_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
        const uint64_t g_base   = (static_cast<uint64_t>(tok) * 16u + q_head) * 512u + 256u + lane * 4u;
        const uint64_t sc_base  = (static_cast<uint64_t>(tok) * 16u + q_head) * 2u;

        qsa_epilogue_dpp_store(
            qg_bf16, g_base, oi8_base, sc_base, lane, l_val,
            lo.x, lo.y, lo.z, lo.w, ho.x, ho.y, ho.z, ho.w,
            out_i8, out_scales
        );
    }
}

// 5e: Paged LDS-staged BQ=2 GQA-8 f16-WMMA QSA pair prefill (`grid = (2, ceil(T/2), 1)`, `block = 32`).
extern "C" __global__ __launch_bounds__(32)
void ferrite_w97_attn_qsa_pair_i8_lds_paged(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [pool_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [pool_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total,                              // total query tokens T
    const uint32_t* __restrict__ page_table,       // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,      // slot map in ctrl->flags
    uint32_t pt_stride
) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t c     = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t kv_head   = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t r0    = tok_group * 2u;
    const uint32_t r1    = r0 + 1u;
    if (r0 >= t_total) return;

    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, 0u));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0 = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1 = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;
    const uint32_t hi        = c & 7u;
    const uint32_t q_head    = kv_head * 8u + hi;
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    __shared__ QsaPairW88Smem smem;
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            smem.q[t][lane] = make_uint4(
                qsa_pair_from_bf16w(u.x), qsa_pair_from_bf16w(u.y),
                qsa_pair_from_bf16w(u.z), qsa_pair_from_bf16w(u.w));
            __builtin_amdgcn_sched_barrier(0);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    #if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
    #endif
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    }

    qsa_pair_v8f acc[14];
    const qsa_pair_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 14; ++dt) {
        acc[dt] = zero_v8f;
    }
    {
        const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        smem.acc_tail.lo[0][lane] = z4;
        smem.acc_tail.hi[0][lane] = z4;
        smem.acc_tail.lo[1][lane] = z4;
        smem.acc_tail.hi[1][lane] = z4;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    #if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
    #endif
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kQsaPairLog2E;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (static_cast<int>(lane) < n0) ? bt0[lane] : -1;
        int w1 = (static_cast<int>(lane) < n1) ? bt1[lane] : -2;
        while (i0 < n0 || i1 < n1) {
            if (i0 - base0 >= 16 && i0 < n0) {
                base0 = i0;
                w0 = (base0 + static_cast<int>(lane) < n0) ? bt0[base0 + static_cast<int>(lane)] : -1;
            }
            if (i1 - base1 >= 16 && i1 < n1) {
                base1 = i1;
                w1 = (base1 + static_cast<int>(lane) < n1) ? bt1[base1 + static_cast<int>(lane)] : -2;
            }
            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < n0 && i1 < n1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < n1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < n0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < n0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= qsa_pair_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < n1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= qsa_pair_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            qsa_pair_step_16keys_lds_paged(
                k_pages, k_scales, v_pages, v_scales, pt, pt_stride, kv_head,
                blk_id, my_mask, mul,
                smem, acc, m_ref, l_i, lane, c, h
            );
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    #pragma unroll
    for (int dt = 0; dt < 6; ++dt) {
        const qsa_pair_v8f a = acc[8 + dt];
        smem.acc_hi.lo[dt][lane] = make_float4(a[0], a[1], a[2], a[3]);
        smem.acc_hi.hi[dt][lane] = make_float4(a[4], a[5], a[6], a[7]);
    }
    smem.acc_hi.lo[6][lane] = smem.acc_tail.lo[0][lane];
    smem.acc_hi.hi[6][lane] = smem.acc_tail.hi[0][lane];
    smem.acc_hi.lo[7][lane] = smem.acc_tail.lo[1][lane];
    smem.acc_hi.hi[7][lane] = smem.acc_tail.hi[1][lane];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

    qsa_pair_epilogue_lds(
        qg_bf16, out_i8, out_scales, smem,
        acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
        l_i, lane, tok, q_head, valid_row, h);
}
