#include "ferrite_common.h"

// Zero-spill fused MoE Top-8 router (replaces the 48 B stack-spilling router_topk_scatter_kernel).
// Wave 44A: __launch_bounds__(1024) = 32 Wave32s per token (blockIdx.x =
// tok), dynamically compatible with block 256/512 callers (ferrite_parity
// Test 2): n_waves = blockDim.x >> 5 (8, 16 or 32) and
// exps_per_wave = 256 / n_waves (32, 16 or 8) split the 256 experts per wave.
//   - Cooperative uint4 staging of hidden_bf16[tok] into s_x (16 B = 8 BF16 loads, 8 KiB LDS).
//   - Fast path scores FOUR experts per iteration (e0..e3; Wave 44A promoted
//     the w44a_probe mlp4 twin — 0.54-0.57x of the 2-expert 512-thread
//     manifest at EVERY T = 1/8/16/32, 0 diff bytes): the four uint4 weight
//     loads issue back-to-back (4x memory-level parallelism hides GDDR6
//     latency) and each staged s_x element feeds ALL FOUR dots (4x LDS
//     reuse). Lane l strides k = l*8, k += 256, so every iteration reads
//     512 B contiguous per expert row per wave — bit-identical per-expert
//     fma chains to the single-expert loop.
//   - Wave 0 loads 8 logits into scalar registers (ZERO stack arrays) and runs
//     the exact 8-pass wave-wide top-8 argmax + numerically stable softmax.
// hidden_size <= 2048 fits s_x in one pass; larger hidden sizes (hidden_size % 8 == 0)
// tile in 2048-element chunks with per-expert partial dots written straight to LDS
// (expert loops pinned at unroll 1 -> no stack-indexed accumulator arrays, VGPR budget).
// Gate budget: 0 B private segment, 0 VGPR/SGPR spills (the promoted quad
// body measures 65 VGPRs; the pre-44A 2-expert body measured 40).
extern "C" __global__ __launch_bounds__(1024)
void ferrite_router_topk8_fused(
    const uint16_t* __restrict__ hidden_bf16, // [T, hidden_size]
    const uint16_t* __restrict__ router_w,    // [256, hidden_size] BF16
    int32_t* __restrict__ out_expert_ids,     // [T, 8]
    float* __restrict__ out_expert_weights,   // [T, 8]
    uint32_t hidden_size
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    // Dynamic wave geometry: 8 waves at blockDim.x == 256 (ferrite_parity Test 2)
    // or 16 waves at 512 (Wave 11 live launch). Each wave scores
    // exps_per_wave of the 256 experts.
    const uint32_t n_waves = blockDim.x >> 5;        // 8 or 16
    const uint32_t exps_per_wave = 256u / n_waves;   // 32 or 16

    // s_x layout: 2048 floats + 1 pad float per 32-float row (2112 floats).
    // The pad de-conflicts the scoring reads: lane l reads s_x[8l+j] ->
    // padded index 8l+j+(8l+j)/32 puts all 32 lanes on distinct banks.
    __shared__ float s_x[2112];     // 8.25 KiB staged hidden vector
    __shared__ float s_logits[256]; // 256 routed-expert logits

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;

    // ------------------------------------------------------------------
    // Stage hidden vector into LDS: all 256 threads load uint4 coalesced
    // (tid * 8 element stride). hidden_size % 8 == 0 is assumed.
    // ------------------------------------------------------------------
    if (hidden_size <= 2048u) {
        const uint32_t vec_count = hidden_size >> 3; // uint4 groups (8 BF16 each)
        if (tid < vec_count) {
            const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
            const uint32_t b = tid * 8u;
            s_x[b + 0u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            s_x[b + 1u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            s_x[b + 2u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            s_x[b + 3u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            s_x[b + 4u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
            s_x[b + 5u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
            s_x[b + 6u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
            s_x[b + 7u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
        }
    } else {
        // Tiled fallback (hidden_size > 2048): 2048-element chunks; each wave
        // scores its 32 experts per chunk and accumulates partial dots in LDS.
        s_logits[tid & 255u] = 0.0f; // first 256 threads zero their own slot
        for (uint32_t base = 0u; base < hidden_size; base += 2048u) {
            const uint32_t chunk = (hidden_size - base < 2048u) ? (hidden_size - base) : 2048u;
            const uint32_t vec_count = chunk >> 3;
            if (tid < vec_count) {
                const uint4 raw = reinterpret_cast<const uint4*>(x + base)[tid];
                const uint32_t b = tid * 8u;
                s_x[b + 0u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                s_x[b + 1u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
                s_x[b + 2u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                s_x[b + 3u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
                s_x[b + 4u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
                s_x[b + 5u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
                s_x[b + 6u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
                s_x[b + 7u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
            }
            __syncthreads();
            // unroll 1: keeps one expert's live state in registers (VGPR budget).
            #pragma unroll 1
            for (uint32_t i = 0u; i < exps_per_wave; ++i) {
                const uint32_t e = wave * exps_per_wave + i;
                const uint16_t* __restrict__ wrow = router_w + static_cast<uint64_t>(e) * hidden_size + base;
                float dot = 0.0f;
                for (uint32_t k = lane * 8u; k < chunk; k += 256u) {
                    const uint4 raw = reinterpret_cast<const uint4*>(wrow + k)[0];
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)), s_x[k + 0u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), s_x[k + 1u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)), s_x[k + 2u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), s_x[k + 3u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)), s_x[k + 4u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), s_x[k + 5u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)), s_x[k + 6u + (k >> 5u)], dot);
                    dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), s_x[k + 7u + (k >> 5u)], dot);
                }
                dot = wave32_reduce_sum(dot);
                if (lane == 0u) {
                    s_logits[e] += dot; // LDS read-modify-write; one writer per e
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Score (fast path): each wave streams router_w rows for its
    // exps_per_wave experts, FOUR experts per iteration (Wave 44A):
    // the e0..e3 uint4 loads issue back-to-back (4x memory-level
    // parallelism across the GDDR6 latency) and each staged s_x element
    // feeds all four dot chains (4x LDS reuse). 100% coalesced (32 lanes
    // * 16 B = 512 B contiguous per expert row per iteration), then lane
    // 0 publishes the logits. The w44a_probe leg R A/B measured this
    // body at block 1024 (32 waves x 8 experts) at 0.54-0.57x of the
    // 2-expert 512-thread manifest at EVERY T = 1/8/16/32, bit-exact
    // (0 diff bytes on ids + weights); the 2-expert loop's measured
    // 23.0-23.8 us/call became 12.8-13.5 us/call.
    // ------------------------------------------------------------------
    if (hidden_size <= 2048u) {
        // unroll 1: the 4-expert body already carries 4 in-flight weight
        // loads (a bare unroll inflates the live VGPR set).
        #pragma unroll 1
        for (uint32_t i = 0u; i < exps_per_wave; i += 4u) {
            const uint32_t e0 = wave * exps_per_wave + i;
            const uint16_t* __restrict__ w0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
            const uint16_t* __restrict__ w1 = w0 + hidden_size;
            const uint16_t* __restrict__ w2 = w1 + hidden_size;
            const uint16_t* __restrict__ w3 = w2 + hidden_size;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
                const uint4 r0 = reinterpret_cast<const uint4*>(w0 + k)[0];
                const uint4 r1 = reinterpret_cast<const uint4*>(w1 + k)[0];
                const uint4 r2 = reinterpret_cast<const uint4*>(w2 + k)[0];
                const uint4 r3 = reinterpret_cast<const uint4*>(w3 + k)[0];
                const float x0 = s_x[k + 0u + (k >> 5u)];
                const float x1 = s_x[k + 1u + (k >> 5u)];
                const float x2 = s_x[k + 2u + (k >> 5u)];
                const float x3 = s_x[k + 3u + (k >> 5u)];
                const float x4 = s_x[k + 4u + (k >> 5u)];
                const float x5 = s_x[k + 5u + (k >> 5u)];
                const float x6 = s_x[k + 6u + (k >> 5u)];
                const float x7 = s_x[k + 7u + (k >> 5u)];
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)), x0, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)), x0, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)), x0, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x & 0xFFFFu)), x0, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)), x1, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)), x1, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x >> 16)), x1, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x >> 16)), x1, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)), x2, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)), x2, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)), x2, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y & 0xFFFFu)), x2, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)), x3, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)), x3, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y >> 16)), x3, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y >> 16)), x3, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)), x4, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)), x4, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)), x4, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z & 0xFFFFu)), x4, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)), x5, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)), x5, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z >> 16)), x5, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z >> 16)), x5, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)), x6, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)), x6, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)), x6, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w & 0xFFFFu)), x6, d3);
                d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w >> 16)), x7, d0);
                d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w >> 16)), x7, d1);
                d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w >> 16)), x7, d2);
                d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w >> 16)), x7, d3);
            }
            d0 = wave32_reduce_sum(d0);
            d1 = wave32_reduce_sum(d1);
            d2 = wave32_reduce_sum(d2);
            d3 = wave32_reduce_sum(d3);
            if (lane == 0u) {
                s_logits[e0] = d0;
                s_logits[e0 + 1u] = d1;
                s_logits[e0 + 2u] = d2;
                s_logits[e0 + 3u] = d3;
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Wave 0: 8-pass top-8 argmax + numerically stable softmax over the
    // 8 selected experts, entirely in scalar registers (0 stack arrays).
    // Each lane owns logits s_logits[lane*8 .. lane*8+7] in l0..l7.
    // ------------------------------------------------------------------
    if (wave == 0u) {
        const uint32_t e_base = lane * 8u;
        float l0 = s_logits[e_base + 0u];
        float l1 = s_logits[e_base + 1u];
        float l2 = s_logits[e_base + 2u];
        float l3 = s_logits[e_base + 3u];
        float l4 = s_logits[e_base + 4u];
        float l5 = s_logits[e_base + 5u];
        float l6 = s_logits[e_base + 6u];
        float l7 = s_logits[e_base + 7u];

        // Wave 21 NaN-safety: a NaN logit makes every `bv == win_v` compare
        // FALSE (NaN != NaN), so __ballot yields 0, __ffs(0) - 1 = 0xFFFF_FFFF
        // and win_exp ran to 0xFFFF_FFF8 (-8): the trellis read then faulted
        // with HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION (+4.5 PB). Sanitize
        // non-finite logits to -1e30f so top-8 selection stays deterministic.
        // Finite inputs are untouched (bit-identical to the pre-Wave-21 path).
        l0 = isfinite(l0) ? l0 : -1e30f;
        l1 = isfinite(l1) ? l1 : -1e30f;
        l2 = isfinite(l2) ? l2 : -1e30f;
        l3 = isfinite(l3) ? l3 : -1e30f;
        l4 = isfinite(l4) ? l4 : -1e30f;
        l5 = isfinite(l5) ? l5 : -1e30f;
        l6 = isfinite(l6) ? l6 : -1e30f;
        l7 = isfinite(l7) ? l7 : -1e30f;

        // Numerically stable softmax over all 256 experts (exp is monotone,
        // so top-8 selection order is identical on raw or softmaxed values).
        float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                                fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
        float gmax = wave32_reduce_max(local_max);
        if (!isfinite(gmax)) gmax = 0.0f; // belt: a non-finite gmax poisons every exp
        l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
        l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
        l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
        l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
        // fmaxf(sum, 1e-12f): an all-zero softmax denominator would otherwise
        // yield inf weights. Finite sums above 1e-12 pass through unchanged.
        const float inv_sum = 1.0f / fmaxf(wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)), 1e-12f);
        l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
        l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;

        // Iterative Top-8 selection purely in Wave32 registers (0 stack arrays, 0 spills!).
        float top_sum = 0.0f;
        #pragma unroll
        for (int pick = 0; pick < 8; ++pick) {
            float bv = l0; uint32_t bi = 0u;
            if (l1 > bv) { bv = l1; bi = 1u; }
            if (l2 > bv) { bv = l2; bi = 2u; }
            if (l3 > bv) { bv = l3; bi = 3u; }
            if (l4 > bv) { bv = l4; bi = 4u; }
            if (l5 > bv) { bv = l5; bi = 5u; }
            if (l6 > bv) { bv = l6; bi = 6u; }
            if (l7 > bv) { bv = l7; bi = 7u; }

            const float win_v = wave32_reduce_max(bv);
            const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
            // Wave 21 belt: win_mask == 0 (all-NaN wave) would make
            // __ffs(0) - 1 == 0xFFFF_FFFF and win_exp == 0xFFFF_FFF8.
            const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
            const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
            // & 255u: expert id can never leave 0..255 even on a garbage lane.
            const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;

            if (lane == win_lane) {
                if (bi == 0u) l0 = -1.0f;
                else if (bi == 1u) l1 = -1.0f;
                else if (bi == 2u) l2 = -1.0f;
                else if (bi == 3u) l3 = -1.0f;
                else if (bi == 4u) l4 = -1.0f;
                else if (bi == 5u) l5 = -1.0f;
                else if (bi == 6u) l6 = -1.0f;
                else l7 = -1.0f;
            }
            if (lane == 0u) {
                out_expert_ids[tok * 8u + pick] = static_cast<int32_t>(win_exp);
                out_expert_weights[tok * 8u + pick] = win_v;
            }
            top_sum += win_v;
        }

        // Renormalize Top-8 weights in place.
        if (lane < 8u) {
            const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
            out_expert_weights[tok * 8u + lane] *= inv_top;
        }
    }
}// ============================================================================
// Wave 44A — PROBE-ONLY router twins (adjacent A/B in w44a_probe leg R).
//
// The manifest kernel streams the [256, 2048] BF16 router weight matrix
// (1 MiB) per token with TWO experts in flight per wave at
// __launch_bounds__(512) (16 waves). At T = 8 only 8 of 64 CUs host a
// block and the per-wave 2-load memory-level parallelism leaves GDDR6
// latency half-hidden (22.5 us/call vs a ~7 us BW floor). These twins
// attack the same body three ways — FAST PATH ONLY (hidden_size <= 2048;
// the tiled fallback stays manifest-only, production hidden = 2048):
//
//   b1024 — the manifest body verbatim at __launch_bounds__(1024): 32
//     waves x 8 experts per wave double the weight loads in flight per
//     CU. The body is already blockDim-dynamic (n_waves = blockDim.x >> 5,
//     exps_per_wave = 256 / n_waves), so only the launch bounds change.
//   mlp4  — FOUR experts per iteration at block 512: 4 uint4 weight
//     loads issue back-to-back (4x MLP) and every staged s_x element
//     feeds 4 dot chains (4x LDS reuse).
//   pf    — the 2-expert loop with an explicit next-iteration prefetch:
//     the k+256 weight words load while the current fma chain runs.
//
// All three keep the per-expert fma chain order (lane l strides
// k = l*8, k += 256, j = 0..7) and the wave-0 top-8 phase verbatim ->
// bit-identical logits, expert ids and weights vs the manifest.
// Gate budget: 0 B private segment, 0 VGPR/SGPR spills (the manifest
// measures 40 VGPR / 24 SGPR / 9472 B LDS).
// ============================================================================

// Shared fast-path staging (verbatim manifest fast path): all threads
// with tid < hidden_size/8 load one uint4 and scatter 8 BF16 -> f32 into
// the bank-deconflicted padded LDS row.
__device__ __forceinline__ void ferrite_w44_stage_fast(
    const uint16_t* __restrict__ x, float* __restrict__ s_x,
    uint32_t hidden_size, uint32_t tid) {
    const uint32_t vec_count = hidden_size >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
        const uint32_t b = tid * 8u;
        s_x[b + 0u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        s_x[b + 1u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        s_x[b + 2u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        s_x[b + 3u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        s_x[b + 4u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
        s_x[b + 5u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        s_x[b + 6u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
        s_x[b + 7u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
    }
}

// Shared wave-0 top-8 + softmax phase (verbatim manifest wave-0 block).
__device__ __forceinline__ void ferrite_w44_top8_softmax(
    const float* __restrict__ s_logits,
    int32_t* __restrict__ out_expert_ids, float* __restrict__ out_expert_weights,
    uint32_t tok, uint32_t wave, uint32_t lane) {
    if (wave != 0u) return;
    const uint32_t e_base = lane * 8u;
    float l0 = s_logits[e_base + 0u];
    float l1 = s_logits[e_base + 1u];
    float l2 = s_logits[e_base + 2u];
    float l3 = s_logits[e_base + 3u];
    float l4 = s_logits[e_base + 4u];
    float l5 = s_logits[e_base + 5u];
    float l6 = s_logits[e_base + 6u];
    float l7 = s_logits[e_base + 7u];

    l0 = isfinite(l0) ? l0 : -1e30f;
    l1 = isfinite(l1) ? l1 : -1e30f;
    l2 = isfinite(l2) ? l2 : -1e30f;
    l3 = isfinite(l3) ? l3 : -1e30f;
    l4 = isfinite(l4) ? l4 : -1e30f;
    l5 = isfinite(l5) ? l5 : -1e30f;
    l6 = isfinite(l6) ? l6 : -1e30f;
    l7 = isfinite(l7) ? l7 : -1e30f;

    float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                            fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
    float gmax = wave32_reduce_max(local_max);
    if (!isfinite(gmax)) gmax = 0.0f;
    l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
    l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
    l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
    l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
    const float inv_sum = 1.0f / fmaxf(wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)), 1e-12f);
    l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
    l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;

    float top_sum = 0.0f;
    #pragma unroll
    for (int pick = 0; pick < 8; ++pick) {
        float bv = l0; uint32_t bi = 0u;
        if (l1 > bv) { bv = l1; bi = 1u; }
        if (l2 > bv) { bv = l2; bi = 2u; }
        if (l3 > bv) { bv = l3; bi = 3u; }
        if (l4 > bv) { bv = l4; bi = 4u; }
        if (l5 > bv) { bv = l5; bi = 5u; }
        if (l6 > bv) { bv = l6; bi = 6u; }
        if (l7 > bv) { bv = l7; bi = 7u; }

        const float win_v = wave32_reduce_max(bv);
        const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
        const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
        const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
        const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;

        if (lane == win_lane) {
            if (bi == 0u) l0 = -1.0f;
            else if (bi == 1u) l1 = -1.0f;
            else if (bi == 2u) l2 = -1.0f;
            else if (bi == 3u) l3 = -1.0f;
            else if (bi == 4u) l4 = -1.0f;
            else if (bi == 5u) l5 = -1.0f;
            else if (bi == 6u) l6 = -1.0f;
            else l7 = -1.0f;
        }
        if (lane == 0u) {
            out_expert_ids[tok * 8u + pick] = static_cast<int32_t>(win_exp);
            out_expert_weights[tok * 8u + pick] = win_v;
        }
        top_sum += win_v;
    }

    if (lane < 8u) {
        const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
        out_expert_weights[tok * 8u + lane] *= inv_top;
    }
}

// b1024: the manifest body at 1024 threads (32 waves x 8 experts).
extern "C" __global__ __launch_bounds__(1024)
void ferrite_router_topk8_fused_b1024(
    const uint16_t* __restrict__ hidden_bf16,
    const uint16_t* __restrict__ router_w,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t hidden_size
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_waves = blockDim.x >> 5;        // 32
    const uint32_t exps_per_wave = 256u / n_waves;   // 8

    __shared__ float s_x[2112];
    __shared__ float s_logits[256];

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    ferrite_w44_stage_fast(x, s_x, hidden_size, tid);
    __syncthreads();

    // The manifest's 2-expert interleaved scoring loop, verbatim.
    #pragma unroll 1
    for (uint32_t i = 0u; i < exps_per_wave; i += 2u) {
        const uint32_t e0 = wave * exps_per_wave + i;
        const uint32_t e1 = e0 + 1u;
        const uint16_t* __restrict__ wrow0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
        const uint16_t* __restrict__ wrow1 = router_w + static_cast<uint64_t>(e1) * hidden_size;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
            const uint4 raw0 = reinterpret_cast<const uint4*>(wrow0 + k)[0];
            const uint4 raw1 = reinterpret_cast<const uint4*>(wrow1 + k)[0];
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.x & 0xFFFFu)), s_x[k + 0u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.x & 0xFFFFu)), s_x[k + 0u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.x >> 16)), s_x[k + 1u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.x >> 16)), s_x[k + 1u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.y & 0xFFFFu)), s_x[k + 2u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.y & 0xFFFFu)), s_x[k + 2u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.y >> 16)), s_x[k + 3u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.y >> 16)), s_x[k + 3u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.z & 0xFFFFu)), s_x[k + 4u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.z & 0xFFFFu)), s_x[k + 4u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.z >> 16)), s_x[k + 5u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.z >> 16)), s_x[k + 5u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.w & 0xFFFFu)), s_x[k + 6u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.w & 0xFFFFu)), s_x[k + 6u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.w >> 16)), s_x[k + 7u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.w >> 16)), s_x[k + 7u + (k >> 5u)], dot1);
        }
        dot0 = wave32_reduce_sum(dot0);
        dot1 = wave32_reduce_sum(dot1);
        if (lane == 0u) {
            s_logits[e0] = dot0;
            s_logits[e1] = dot1;
        }
    }
    __syncthreads();
    ferrite_w44_top8_softmax(s_logits, out_expert_ids, out_expert_weights, tok, wave, lane);
}

// mlp4: FOUR experts per iteration (4x MLP, 4x LDS reuse), block 512
// (the launch bounds also admit the 1024-thread b1024 geometry — the
// body is blockDim-dynamic; w44a_probe A/Bs both).
extern "C" __global__ __launch_bounds__(1024)
void ferrite_router_topk8_fused_mlp4(
    const uint16_t* __restrict__ hidden_bf16,
    const uint16_t* __restrict__ router_w,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t hidden_size
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_waves = blockDim.x >> 5;        // 16
    const uint32_t exps_per_wave = 256u / n_waves;   // 16

    __shared__ float s_x[2112];
    __shared__ float s_logits[256];

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    ferrite_w44_stage_fast(x, s_x, hidden_size, tid);
    __syncthreads();

    // unroll 1: the 4-expert body already carries 4 in-flight weight loads.
    #pragma unroll 1
    for (uint32_t i = 0u; i < exps_per_wave; i += 4u) {
        const uint32_t e0 = wave * exps_per_wave + i;
        const uint16_t* __restrict__ w0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
        const uint16_t* __restrict__ w1 = w0 + hidden_size;
        const uint16_t* __restrict__ w2 = w1 + hidden_size;
        const uint16_t* __restrict__ w3 = w2 + hidden_size;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
            const uint4 r0 = reinterpret_cast<const uint4*>(w0 + k)[0];
            const uint4 r1 = reinterpret_cast<const uint4*>(w1 + k)[0];
            const uint4 r2 = reinterpret_cast<const uint4*>(w2 + k)[0];
            const uint4 r3 = reinterpret_cast<const uint4*>(w3 + k)[0];
            const float x0 = s_x[k + 0u + (k >> 5u)];
            const float x1 = s_x[k + 1u + (k >> 5u)];
            const float x2 = s_x[k + 2u + (k >> 5u)];
            const float x3 = s_x[k + 3u + (k >> 5u)];
            const float x4 = s_x[k + 4u + (k >> 5u)];
            const float x5 = s_x[k + 5u + (k >> 5u)];
            const float x6 = s_x[k + 6u + (k >> 5u)];
            const float x7 = s_x[k + 7u + (k >> 5u)];
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)), x0, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)), x0, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)), x0, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x & 0xFFFFu)), x0, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)), x1, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)), x1, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x >> 16)), x1, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x >> 16)), x1, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)), x2, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)), x2, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)), x2, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y & 0xFFFFu)), x2, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)), x3, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)), x3, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y >> 16)), x3, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y >> 16)), x3, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)), x4, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)), x4, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)), x4, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z & 0xFFFFu)), x4, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)), x5, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)), x5, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z >> 16)), x5, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z >> 16)), x5, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)), x6, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)), x6, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)), x6, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w & 0xFFFFu)), x6, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w >> 16)), x7, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w >> 16)), x7, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w >> 16)), x7, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w >> 16)), x7, d3);
        }
        d0 = wave32_reduce_sum(d0);
        d1 = wave32_reduce_sum(d1);
        d2 = wave32_reduce_sum(d2);
        d3 = wave32_reduce_sum(d3);
        if (lane == 0u) {
            s_logits[e0] = d0;
            s_logits[e0 + 1u] = d1;
            s_logits[e0 + 2u] = d2;
            s_logits[e0 + 3u] = d3;
        }
    }
    __syncthreads();
    ferrite_w44_top8_softmax(s_logits, out_expert_ids, out_expert_weights, tok, wave, lane);
}

// pf: the 2-expert loop with an explicit next-iteration prefetch.
extern "C" __global__ __launch_bounds__(512)
void ferrite_router_topk8_fused_pf(
    const uint16_t* __restrict__ hidden_bf16,
    const uint16_t* __restrict__ router_w,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t hidden_size
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t exps_per_wave = 256u / n_waves;

    __shared__ float s_x[2112];
    __shared__ float s_logits[256];

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    ferrite_w44_stage_fast(x, s_x, hidden_size, tid);
    __syncthreads();

    #pragma unroll 1
    for (uint32_t i = 0u; i < exps_per_wave; i += 2u) {
        const uint32_t e0 = wave * exps_per_wave + i;
        const uint32_t e1 = e0 + 1u;
        const uint16_t* __restrict__ wrow0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
        const uint16_t* __restrict__ wrow1 = router_w + static_cast<uint64_t>(e1) * hidden_size;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        // Prologue: iteration 0's weight words.
        uint4 raw0 = reinterpret_cast<const uint4*>(wrow0 + lane * 8u)[0];
        uint4 raw1 = reinterpret_cast<const uint4*>(wrow1 + lane * 8u)[0];
        for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
            // Prefetch the NEXT iteration's words while this fma chain runs.
            uint4 nxt0, nxt1;
            const uint32_t kn = k + 256u;
            if (kn < hidden_size) {
                nxt0 = reinterpret_cast<const uint4*>(wrow0 + kn)[0];
                nxt1 = reinterpret_cast<const uint4*>(wrow1 + kn)[0];
            }
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.x & 0xFFFFu)), s_x[k + 0u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.x & 0xFFFFu)), s_x[k + 0u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.x >> 16)), s_x[k + 1u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.x >> 16)), s_x[k + 1u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.y & 0xFFFFu)), s_x[k + 2u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.y & 0xFFFFu)), s_x[k + 2u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.y >> 16)), s_x[k + 3u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.y >> 16)), s_x[k + 3u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.z & 0xFFFFu)), s_x[k + 4u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.z & 0xFFFFu)), s_x[k + 4u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.z >> 16)), s_x[k + 5u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.z >> 16)), s_x[k + 5u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.w & 0xFFFFu)), s_x[k + 6u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.w & 0xFFFFu)), s_x[k + 6u + (k >> 5u)], dot1);
            dot0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw0.w >> 16)), s_x[k + 7u + (k >> 5u)], dot0);
            dot1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw1.w >> 16)), s_x[k + 7u + (k >> 5u)], dot1);
            raw0 = nxt0;
            raw1 = nxt1;
        }
        dot0 = wave32_reduce_sum(dot0);
        dot1 = wave32_reduce_sum(dot1);
        if (lane == 0u) {
            s_logits[e0] = dot0;
            s_logits[e1] = dot1;
        }
    }
    __syncthreads();
    ferrite_w44_top8_softmax(s_logits, out_expert_ids, out_expert_weights, tok, wave, lane);
}
// ===========================================================================
// Wave 47A — PROBE-ONLY fused router + MoE group builder twin (NOT a
// manifest entry; the w47a_probe leg F A/B decides). The live T=8 profile
// spends 13.2 us/call (router, 40 layers) + 7.2 us/call (builder, one
// workgroup on one CU) per layer; the fusion removes one launch and the
// ids/weights global round trip per layer. Grid (T, 1, 1), block 1024
// (32 waves): phase 1 = the manifest ferrite_router_topk8_fused body VERBATIM
// (hidden_size <= 2048 fast path only — the live shape), phase 2 = the
// manifest ferrite_moe_build_groups_m16 body with its work guarded to threads
// 0..255 and its two __syncthreads block-wide. A global arrive/depart
// barrier separates the phases (T <= 32 workgroups of 1024 threads are
// co-resident on 64 CUs; the last leaver resets both words, so the plane
// is zeroed once host-side). Bit-exact vs the pair by construction: the
// builder reads the same ids/weights the router wrote, in the same slot
// order, with the same 8-chunk scan and prefix sum.
// ===========================================================================
// Wave 62C promotion (w62c_probe 5-round A/B: 0.877-0.899x at T=6,8 and 0.839x
// at T=16, 0 diffs): float4 LDS hidden staging (ds_read_b128) + unroll-2 K-loop,
// coalesced top-8 expert store (eliminating 8x global writes + global RMW),
// zero-spin last-arriver Phase 2 handoff, and 64/128-bit bitmask slot scan.
extern "C" __global__ __launch_bounds__(1024)
void ferrite_router_topk8_fused_buildgrp(
    const uint16_t* __restrict__ hidden_bf16, // [T, hidden_size]
    const uint16_t* __restrict__ router_w,    // [256, hidden_size] BF16
    int32_t* __restrict__ out_expert_ids,     // [T, 8]
    float* __restrict__ out_expert_weights,   // [T, 8]
    uint32_t* __restrict__ grp_exp_ids,       // [max_groups]
    uint32_t* __restrict__ grp_counts,        // [max_groups]
    uint32_t* __restrict__ grp_tok_ids,       // [max_groups, 16]
    uint32_t* __restrict__ grp_out_slots,     // [max_groups, 16]
    float* __restrict__ grp_weights,          // [max_groups, 16]
    uint32_t* __restrict__ barrier,           // [2], zeroed once host-side
    uint32_t hidden_size,
    uint32_t n_tokens,
    uint32_t max_groups
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ __align__(16) float4 s_x[512]; // 8 KiB staged hidden vector (float4)
    __shared__ float s_logits[256];           // 256 routed-expert logits
    __shared__ int32_t s_ids[512];            // builder: slot ids (2 KiB)
    __shared__ float s_w[512];                // builder: slot weights (2 KiB)
    __shared__ uint32_t s_part[8];            // builder: 8 wave partials (32 B)
    __shared__ uint32_t s_is_last;            // last-arriver Phase 2 gate

    // ------------------------------------------------------------------
    // Phase 1a: stage the hidden vector as float4 into LDS (hidden_size <= 2048).
    // ------------------------------------------------------------------
    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    const uint32_t vec_count = hidden_size >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
        float4* dst = s_x + tid * 2u;
        dst[0] = make_float4(
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
        dst[1] = make_float4(
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 1b: quad scoring — 32 waves x 8 experts, 4 experts/iter, unroll-2 K.
    // ------------------------------------------------------------------
    const uint32_t exps_per_wave = 8u;
    #pragma unroll 1
    for (uint32_t i = 0u; i < exps_per_wave; i += 4u) {
        const uint32_t e0 = wave * exps_per_wave + i;
        const uint16_t* __restrict__ w0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
        const uint16_t* __restrict__ w1 = w0 + hidden_size;
        const uint16_t* __restrict__ w2 = w1 + hidden_size;
        const uint16_t* __restrict__ w3 = w2 + hidden_size;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 2
        for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
            const uint4 r0 = *reinterpret_cast<const uint4*>(w0 + k);
            const uint4 r1 = *reinterpret_cast<const uint4*>(w1 + k);
            const uint4 r2 = *reinterpret_cast<const uint4*>(w2 + k);
            const uint4 r3 = *reinterpret_cast<const uint4*>(w3 + k);
            const float4* src = s_x + (k >> 2u);
            const float4 xv0 = src[0];
            const float4 xv1 = src[1];
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)), xv0.x, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)), xv0.x, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)), xv0.x, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x & 0xFFFFu)), xv0.x, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)), xv0.y, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)), xv0.y, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x >> 16)), xv0.y, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x >> 16)), xv0.y, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)), xv0.z, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)), xv0.z, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)), xv0.z, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y & 0xFFFFu)), xv0.z, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)), xv0.w, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)), xv0.w, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y >> 16)), xv0.w, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y >> 16)), xv0.w, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)), xv1.x, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)), xv1.x, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)), xv1.x, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z & 0xFFFFu)), xv1.x, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)), xv1.y, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)), xv1.y, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z >> 16)), xv1.y, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z >> 16)), xv1.y, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)), xv1.z, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)), xv1.z, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)), xv1.z, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w & 0xFFFFu)), xv1.z, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w >> 16)), xv1.w, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w >> 16)), xv1.w, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w >> 16)), xv1.w, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w >> 16)), xv1.w, d3);
        }
        d0 = wave32_reduce_sum(d0);
        d1 = wave32_reduce_sum(d1);
        d2 = wave32_reduce_sum(d2);
        d3 = wave32_reduce_sum(d3);
        if (lane == 0u) {
            s_logits[e0] = d0;
            s_logits[e0 + 1u] = d1;
            s_logits[e0 + 2u] = d2;
            s_logits[e0 + 3u] = d3;
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 1c: wave-0 top-8 + softmax + coalesced normalized store.
    // ------------------------------------------------------------------
    if (wave == 0u) {
        const uint32_t e_base = lane * 8u;
        float l0 = s_logits[e_base + 0u];
        float l1 = s_logits[e_base + 1u];
        float l2 = s_logits[e_base + 2u];
        float l3 = s_logits[e_base + 3u];
        float l4 = s_logits[e_base + 4u];
        float l5 = s_logits[e_base + 5u];
        float l6 = s_logits[e_base + 6u];
        float l7 = s_logits[e_base + 7u];
        l0 = isfinite(l0) ? l0 : -1e30f;
        l1 = isfinite(l1) ? l1 : -1e30f;
        l2 = isfinite(l2) ? l2 : -1e30f;
        l3 = isfinite(l3) ? l3 : -1e30f;
        l4 = isfinite(l4) ? l4 : -1e30f;
        l5 = isfinite(l5) ? l5 : -1e30f;
        l6 = isfinite(l6) ? l6 : -1e30f;
        l7 = isfinite(l7) ? l7 : -1e30f;
        float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                                fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
        float gmax = wave32_reduce_max(local_max);
        if (!isfinite(gmax)) gmax = 0.0f;
        l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
        l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
        l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
        l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
        const float inv_sum = 1.0f / fmaxf(wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)), 1e-12f);
        l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
        l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;
        float top_sum = 0.0f;
        uint32_t my_exp = 0u;
        float my_w = 0.0f;
        #pragma unroll
        for (int pick = 0; pick < 8; ++pick) {
            float bv = l0; uint32_t bi = 0u;
            if (l1 > bv) { bv = l1; bi = 1u; }
            if (l2 > bv) { bv = l2; bi = 2u; }
            if (l3 > bv) { bv = l3; bi = 3u; }
            if (l4 > bv) { bv = l4; bi = 4u; }
            if (l5 > bv) { bv = l5; bi = 5u; }
            if (l6 > bv) { bv = l6; bi = 6u; }
            if (l7 > bv) { bv = l7; bi = 7u; }
            const float win_v = wave32_reduce_max(bv);
            const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
            const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
            const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
            const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;
            if (lane == win_lane) {
                if (bi == 0u) l0 = -1.0f;
                else if (bi == 1u) l1 = -1.0f;
                else if (bi == 2u) l2 = -1.0f;
                else if (bi == 3u) l3 = -1.0f;
                else if (bi == 4u) l4 = -1.0f;
                else if (bi == 5u) l5 = -1.0f;
                else if (bi == 6u) l6 = -1.0f;
                else l7 = -1.0f;
            }
            if (lane == static_cast<uint32_t>(pick)) {
                my_exp = win_exp;
                my_w = win_v;
            }
            top_sum += win_v;
        }
        if (lane < 8u) {
            const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
            out_expert_ids[tok * 8u + lane] = static_cast<int32_t>(my_exp);
            out_expert_weights[tok * 8u + lane] = my_w * inv_top;
        }
    }

    // ------------------------------------------------------------------
    // Zero-spin last-arriver handoff: early WGs fence + increment barrier
    // and return immediately; the last arriver resets barrier[0] and runs
    // Phase 2 once (eliminating spin-waits and T-way redundant Phase 2).
    // ------------------------------------------------------------------
    __syncthreads();
    if (tid == 0u) {
        if (n_tokens == 1u) {
            s_is_last = 1u;
        } else {
            __threadfence();
            const uint32_t arrived = atomicAdd(&barrier[0], 1u);
            if (arrived + 1u == n_tokens) {
                barrier[0] = 0u;
                __threadfence();
                s_is_last = 1u;
            } else {
                s_is_last = 0u;
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // ------------------------------------------------------------------
    // Phase 2: single-WG group builder (64/128-bit bitmask fast path).
    // ------------------------------------------------------------------
    const uint32_t n_slots = n_tokens * 8u;
    if (tid < 256u) {
        for (uint32_t s = tid; s < n_slots; s += 256u) {
            s_ids[s] = __hip_atomic_load(&out_expert_ids[s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_w[s] = __hip_atomic_load(&out_expert_weights[s], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();

    uint32_t cnt = 0u;
    uint64_t m_lo = 0ull;
    uint64_t m_hi = 0ull;
    if (tid < 256u) {
        if (n_slots <= 64u) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                if (static_cast<uint32_t>(s_ids[s]) == tid) m_lo |= (1ull << s);
            }
            cnt = static_cast<uint32_t>(__builtin_popcountll(m_lo));
        } else if (n_slots <= 128u) {
            for (uint32_t s = 0u; s < 64u; ++s) {
                if (static_cast<uint32_t>(s_ids[s]) == tid) m_lo |= (1ull << s);
            }
            for (uint32_t s = 64u; s < n_slots; ++s) {
                if (static_cast<uint32_t>(s_ids[s]) == tid) m_hi |= (1ull << (s - 64u));
            }
            cnt = static_cast<uint32_t>(__builtin_popcountll(m_lo) + __builtin_popcountll(m_hi));
        } else {
            uint32_t s = 0u;
            for (; s + 8u <= n_slots; s += 8u) {
                const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
                const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
                const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
                const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
                const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
                const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
                const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
                const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
                cnt += m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
            }
            for (; s < n_slots; ++s) {
                cnt += (static_cast<uint32_t>(s_ids[s]) == tid) ? 1u : 0u;
            }
        }
    }
    const uint32_t ntiles = (cnt + 15u) >> 4;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (tid < 256u && lane == 31u) {
        s_part[wave] = incl;
    }
    __syncthreads();
    if (tid >= 256u) return;

    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = s_part[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;

    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_counts[g] = 0u;
    }
    if (cnt == 0u) return;

    uint32_t within = 0u;
    uint32_t g = g_base;
    if (n_slots <= 128u) {
        while (m_lo != 0ull) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctzll(m_lo));
            m_lo &= (m_lo - 1ull);
            const uint32_t row = g * 16u + within;
            grp_tok_ids[row] = s >> 3;
            grp_out_slots[row] = s;
            grp_weights[row] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = 16u;
                within = 0u;
                ++g;
            }
        }
        while (m_hi != 0ull) {
            const uint32_t s = 64u + static_cast<uint32_t>(__builtin_ctzll(m_hi));
            m_hi &= (m_hi - 1ull);
            const uint32_t row = g * 16u + within;
            grp_tok_ids[row] = s >> 3;
            grp_out_slots[row] = s;
            grp_weights[row] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = 16u;
                within = 0u;
                ++g;
            }
        }
    } else {
        uint32_t s = 0u;
        for (; s + 8u <= n_slots; s += 8u) {
            const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
            const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
            const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
            const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
            const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
            const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
            const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
            const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
            const uint32_t tot = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
            if (within + tot <= 16u) {
                const uint32_t p0 = within;
                const uint32_t p1 = p0 + m0;
                const uint32_t p2 = p1 + m1;
                const uint32_t p3 = p2 + m2;
                const uint32_t p4 = p3 + m3;
                const uint32_t p5 = p4 + m4;
                const uint32_t p6 = p5 + m5;
                const uint32_t p7 = p6 + m6;
                const uint32_t row = g * 16u;
                if (m0) { grp_tok_ids[row + p0] = (s + 0u) >> 3; grp_out_slots[row + p0] = s + 0u; grp_weights[row + p0] = s_w[s + 0u]; }
                if (m1) { grp_tok_ids[row + p1] = (s + 1u) >> 3; grp_out_slots[row + p1] = s + 1u; grp_weights[row + p1] = s_w[s + 1u]; }
                if (m2) { grp_tok_ids[row + p2] = (s + 2u) >> 3; grp_out_slots[row + p2] = s + 2u; grp_weights[row + p2] = s_w[s + 2u]; }
                if (m3) { grp_tok_ids[row + p3] = (s + 3u) >> 3; grp_out_slots[row + p3] = s + 3u; grp_weights[row + p3] = s_w[s + 3u]; }
                if (m4) { grp_tok_ids[row + p4] = (s + 4u) >> 3; grp_out_slots[row + p4] = s + 4u; grp_weights[row + p4] = s_w[s + 4u]; }
                if (m5) { grp_tok_ids[row + p5] = (s + 5u) >> 3; grp_out_slots[row + p5] = s + 5u; grp_weights[row + p5] = s_w[s + 5u]; }
                if (m6) { grp_tok_ids[row + p6] = (s + 6u) >> 3; grp_out_slots[row + p6] = s + 6u; grp_weights[row + p6] = s_w[s + 6u]; }
                if (m7) { grp_tok_ids[row + p7] = (s + 7u) >> 3; grp_out_slots[row + p7] = s + 7u; grp_weights[row + p7] = s_w[s + 7u]; }
                within += tot;
                if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = 16u; within = 0u; ++g; }
            } else {
                for (uint32_t u = 0u; u < 8u; ++u) {
                    if (static_cast<uint32_t>(s_ids[s + u]) != tid) continue;
                    grp_tok_ids[g * 16u + within] = (s + u) >> 3;
                    grp_out_slots[g * 16u + within] = s + u;
                    grp_weights[g * 16u + within] = s_w[s + u];
                    ++within;
                    if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = within; within = 0u; ++g; }
                }
            }
        }
        for (; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) != tid) continue;
            grp_tok_ids[g * 16u + within] = s >> 3;
            grp_out_slots[g * 16u + within] = s;
            grp_weights[g * 16u + within] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = within;
                within = 0u;
                ++g;
            }
        }
    }
    if (within != 0u) {
        grp_exp_ids[g] = tid;
        grp_counts[g] = within;
    }
}

// ===========================================================================
// Wave 62C — PROBE-ONLY fused router + MoE group builder baseline & candidates.
// ===========================================================================
extern "C" __global__ __launch_bounds__(1024)
void ferrite_w62c_router_pre(
    const uint16_t* __restrict__ hidden_bf16, // [T, hidden_size]
    const uint16_t* __restrict__ router_w,    // [256, hidden_size] BF16
    int32_t* __restrict__ out_expert_ids,     // [T, 8]
    float* __restrict__ out_expert_weights,   // [T, 8]
    uint32_t* __restrict__ grp_exp_ids,       // [max_groups]
    uint32_t* __restrict__ grp_counts,        // [max_groups]
    uint32_t* __restrict__ grp_tok_ids,       // [max_groups, 16]
    uint32_t* __restrict__ grp_out_slots,     // [max_groups, 16]
    float* __restrict__ grp_weights,          // [max_groups, 16]
    uint32_t* __restrict__ barrier,           // [2], zeroed once host-side
    uint32_t hidden_size,
    uint32_t n_tokens,
    uint32_t max_groups
) {
    const uint32_t tok  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float s_x[2112];
    __shared__ float s_logits[256];
    __shared__ int32_t s_ids[512];
    __shared__ float s_w[512];
    __shared__ float s_part[8];

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    const uint32_t vec_count = hidden_size >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
        const uint32_t b = tid * 8u;
        s_x[b + 0u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        s_x[b + 1u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        s_x[b + 2u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        s_x[b + 3u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        s_x[b + 4u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
        s_x[b + 5u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        s_x[b + 6u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
        s_x[b + 7u + (b >> 5u)] = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
    }
    __syncthreads();

    const uint32_t exps_per_wave = 8u;
    #pragma unroll 1
    for (uint32_t i = 0u; i < exps_per_wave; i += 4u) {
        const uint32_t e0 = wave * exps_per_wave + i;
        const uint16_t* __restrict__ w0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
        const uint16_t* __restrict__ w1 = w0 + hidden_size;
        const uint16_t* __restrict__ w2 = w1 + hidden_size;
        const uint16_t* __restrict__ w3 = w2 + hidden_size;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
            const uint4 r0 = reinterpret_cast<const uint4*>(w0 + k)[0];
            const uint4 r1 = reinterpret_cast<const uint4*>(w1 + k)[0];
            const uint4 r2 = reinterpret_cast<const uint4*>(w2 + k)[0];
            const uint4 r3 = reinterpret_cast<const uint4*>(w3 + k)[0];
            const float x0 = s_x[k + 0u + (k >> 5u)];
            const float x1 = s_x[k + 1u + (k >> 5u)];
            const float x2 = s_x[k + 2u + (k >> 5u)];
            const float x3 = s_x[k + 3u + (k >> 5u)];
            const float x4 = s_x[k + 4u + (k >> 5u)];
            const float x5 = s_x[k + 5u + (k >> 5u)];
            const float x6 = s_x[k + 6u + (k >> 5u)];
            const float x7 = s_x[k + 7u + (k >> 5u)];
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)), x0, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)), x0, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)), x0, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x & 0xFFFFu)), x0, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)), x1, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)), x1, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x >> 16)), x1, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x >> 16)), x1, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)), x2, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)), x2, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)), x2, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y & 0xFFFFu)), x2, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)), x3, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)), x3, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y >> 16)), x3, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y >> 16)), x3, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)), x4, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)), x4, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)), x4, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z & 0xFFFFu)), x4, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)), x5, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)), x5, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z >> 16)), x5, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z >> 16)), x5, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)), x6, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)), x6, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)), x6, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w & 0xFFFFu)), x6, d3);
            d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w >> 16)), x7, d0);
            d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w >> 16)), x7, d1);
            d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w >> 16)), x7, d2);
            d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w >> 16)), x7, d3);
        }
        d0 = wave32_reduce_sum(d0);
        d1 = wave32_reduce_sum(d1);
        d2 = wave32_reduce_sum(d2);
        d3 = wave32_reduce_sum(d3);
        if (lane == 0u) {
            s_logits[e0] = d0;
            s_logits[e0 + 1u] = d1;
            s_logits[e0 + 2u] = d2;
            s_logits[e0 + 3u] = d3;
        }
    }
    __syncthreads();

    if (wave == 0u) {
        const uint32_t e_base = lane * 8u;
        float l0 = s_logits[e_base + 0u];
        float l1 = s_logits[e_base + 1u];
        float l2 = s_logits[e_base + 2u];
        float l3 = s_logits[e_base + 3u];
        float l4 = s_logits[e_base + 4u];
        float l5 = s_logits[e_base + 5u];
        float l6 = s_logits[e_base + 6u];
        float l7 = s_logits[e_base + 7u];
        l0 = isfinite(l0) ? l0 : -1e30f;
        l1 = isfinite(l1) ? l1 : -1e30f;
        l2 = isfinite(l2) ? l2 : -1e30f;
        l3 = isfinite(l3) ? l3 : -1e30f;
        l4 = isfinite(l4) ? l4 : -1e30f;
        l5 = isfinite(l5) ? l5 : -1e30f;
        l6 = isfinite(l6) ? l6 : -1e30f;
        l7 = isfinite(l7) ? l7 : -1e30f;
        float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                                fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
        float gmax = wave32_reduce_max(local_max);
        if (!isfinite(gmax)) gmax = 0.0f;
        l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
        l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
        l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
        l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
        const float inv_sum = 1.0f / fmaxf(wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)), 1e-12f);
        l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
        l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;
        float top_sum = 0.0f;
        #pragma unroll
        for (int pick = 0; pick < 8; ++pick) {
            float bv = l0; uint32_t bi = 0u;
            if (l1 > bv) { bv = l1; bi = 1u; }
            if (l2 > bv) { bv = l2; bi = 2u; }
            if (l3 > bv) { bv = l3; bi = 3u; }
            if (l4 > bv) { bv = l4; bi = 4u; }
            if (l5 > bv) { bv = l5; bi = 5u; }
            if (l6 > bv) { bv = l6; bi = 6u; }
            if (l7 > bv) { bv = l7; bi = 7u; }
            const float win_v = wave32_reduce_max(bv);
            const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
            const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
            const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
            const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;
            if (lane == win_lane) {
                if (bi == 0u) l0 = -1.0f;
                else if (bi == 1u) l1 = -1.0f;
                else if (bi == 2u) l2 = -1.0f;
                else if (bi == 3u) l3 = -1.0f;
                else if (bi == 4u) l4 = -1.0f;
                else if (bi == 5u) l5 = -1.0f;
                else if (bi == 6u) l6 = -1.0f;
                else l7 = -1.0f;
            }
            if (lane == 0u) {
                out_expert_ids[tok * 8u + pick] = static_cast<int32_t>(win_exp);
                out_expert_weights[tok * 8u + pick] = win_v;
            }
            top_sum += win_v;
        }
        if (lane < 8u) {
            const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
            out_expert_weights[tok * 8u + lane] *= inv_top;
        }
    }

    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        atomicAdd(&barrier[0], 1u);
        while (atomicAdd(&barrier[0], 0u) < n_tokens) { }
        __threadfence();
        const uint32_t d = atomicAdd(&barrier[1], 1u);
        if (d + 1u == n_tokens) {
            barrier[0] = 0u;
            barrier[1] = 0u;
        }
    }
    __syncthreads();

    const uint32_t n_slots = n_tokens * 8u;
    if (tid < 256u) {
        for (uint32_t s = tid; s < n_slots; s += 256u) {
            s_ids[s] = out_expert_ids[s];
            s_w[s] = out_expert_weights[s];
        }
    }
    __syncthreads();

    uint32_t cnt = 0u;
    uint32_t s = 0u;
    if (tid < 256u) {
        for (; s + 8u <= n_slots; s += 8u) {
            const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
            const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
            const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
            const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
            const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
            const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
            const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
            const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
            cnt += m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
        }
        for (; s < n_slots; ++s) {
            cnt += (static_cast<uint32_t>(s_ids[s]) == tid) ? 1u : 0u;
        }
    }
    const uint32_t ntiles = (cnt + 15u) >> 4;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (tid < 256u && lane == 31u) {
        reinterpret_cast<uint32_t*>(s_part)[wave] = incl;
    }
    __syncthreads();
    if (tid >= 256u) return;

    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = reinterpret_cast<uint32_t*>(s_part)[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;

    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_counts[g] = 0u;
    }

    uint32_t within = 0u;
    uint32_t g = g_base;
    s = 0u;
    for (; s + 8u <= n_slots; s += 8u) {
        const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
        const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
        const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
        const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
        const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
        const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
        const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
        const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
        const uint32_t tot = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
        if (within + tot <= 16u) {
            const uint32_t p0 = within;
            const uint32_t p1 = p0 + m0;
            const uint32_t p2 = p1 + m1;
            const uint32_t p3 = p2 + m2;
            const uint32_t p4 = p3 + m3;
            const uint32_t p5 = p4 + m4;
            const uint32_t p6 = p5 + m5;
            const uint32_t p7 = p6 + m6;
            const uint32_t row = g * 16u;
            if (m0) { grp_tok_ids[row + p0] = (s + 0u) >> 3; grp_out_slots[row + p0] = s + 0u; grp_weights[row + p0] = s_w[s + 0u]; }
            if (m1) { grp_tok_ids[row + p1] = (s + 1u) >> 3; grp_out_slots[row + p1] = s + 1u; grp_weights[row + p1] = s_w[s + 1u]; }
            if (m2) { grp_tok_ids[row + p2] = (s + 2u) >> 3; grp_out_slots[row + p2] = s + 2u; grp_weights[row + p2] = s_w[s + 2u]; }
            if (m3) { grp_tok_ids[row + p3] = (s + 3u) >> 3; grp_out_slots[row + p3] = s + 3u; grp_weights[row + p3] = s_w[s + 3u]; }
            if (m4) { grp_tok_ids[row + p4] = (s + 4u) >> 3; grp_out_slots[row + p4] = s + 4u; grp_weights[row + p4] = s_w[s + 4u]; }
            if (m5) { grp_tok_ids[row + p5] = (s + 5u) >> 3; grp_out_slots[row + p5] = s + 5u; grp_weights[row + p5] = s_w[s + 5u]; }
            if (m6) { grp_tok_ids[row + p6] = (s + 6u) >> 3; grp_out_slots[row + p6] = s + 6u; grp_weights[row + p6] = s_w[s + 6u]; }
            if (m7) { grp_tok_ids[row + p7] = (s + 7u) >> 3; grp_out_slots[row + p7] = s + 7u; grp_weights[row + p7] = s_w[s + 7u]; }
            within += tot;
            if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = 16u; within = 0u; ++g; }
        } else {
            for (uint32_t u = 0u; u < 8u; ++u) {
                if (static_cast<uint32_t>(s_ids[s + u]) != tid) continue;
                grp_tok_ids[g * 16u + within] = (s + u) >> 3;
                grp_out_slots[g * 16u + within] = s + u;
                grp_weights[g * 16u + within] = s_w[s + u];
                ++within;
                if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = within; within = 0u; ++g; }
            }
        }
    }
    for (; s < n_slots; ++s) {
        if (static_cast<uint32_t>(s_ids[s]) != tid) continue;
        grp_tok_ids[g * 16u + within] = s >> 3;
        grp_out_slots[g * 16u + within] = s;
        grp_weights[g * 16u + within] = s_w[s];
        ++within;
        if (within == 16u) {
            grp_exp_ids[g] = tid;
            grp_counts[g] = within;
            within = 0u;
            ++g;
        }
    }
    if (within != 0u) {
        grp_exp_ids[g] = tid;
        grp_counts[g] = within;
    }
}

// ===========================================================================
// Wave 83 — BF16 16x16x16 WMMA Top-8 Router for T <= 16.
//
// Block: 256 (8 Wave32s):
//   - Phase 1: 8 waves x 2 N-tiles (32 experts/wave) compute [16, hidden] @
//     [256, hidden]^T via gfx1201 BF16 16x16x16 WMMA into s_logits[16][260].
//   - Single __syncthreads() barrier.
//   - Phase 2: each wave processes up to 2 tokens independently in Wave32
//     registers (exact NaN-safe softmax + 8-pass tie-broken top-8 + renorm).
// ===========================================================================
typedef float ferrite_w83_f32v __attribute__((ext_vector_type(8)));
typedef short ferrite_w83_bf16v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ferrite_w83_f32v ferrite_w83_bf16_wmma(
    ferrite_w83_bf16v a, ferrite_w83_bf16v b, ferrite_w83_f32v c
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ void ferrite_w83_top8_softmax_wave(
    const float* __restrict__ row_logits,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t tok,
    uint32_t lane
) {
    const float4* __restrict__ src = reinterpret_cast<const float4*>(row_logits + lane * 8u);
    const float4 v0 = src[0];
    const float4 v1 = src[1];
    float l0 = isfinite(v0.x) ? v0.x : -1e30f;
    float l1 = isfinite(v0.y) ? v0.y : -1e30f;
    float l2 = isfinite(v0.z) ? v0.z : -1e30f;
    float l3 = isfinite(v0.w) ? v0.w : -1e30f;
    float l4 = isfinite(v1.x) ? v1.x : -1e30f;
    float l5 = isfinite(v1.y) ? v1.y : -1e30f;
    float l6 = isfinite(v1.z) ? v1.z : -1e30f;
    float l7 = isfinite(v1.w) ? v1.w : -1e30f;

    float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                            fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
    float gmax = wave32_reduce_max(local_max);
    if (!isfinite(gmax)) gmax = 0.0f;
    l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
    l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
    l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
    l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
    const float inv_sum = 1.0f / fmaxf(
        wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)),
        1e-12f);
    l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
    l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;

    float top_sum = 0.0f;
    uint32_t my_exp = 0u;
    float my_w = 0.0f;
    #pragma unroll
    for (int pick = 0; pick < 8; ++pick) {
        float bv = l0; uint32_t bi = 0u;
        if (l1 > bv) { bv = l1; bi = 1u; }
        if (l2 > bv) { bv = l2; bi = 2u; }
        if (l3 > bv) { bv = l3; bi = 3u; }
        if (l4 > bv) { bv = l4; bi = 4u; }
        if (l5 > bv) { bv = l5; bi = 5u; }
        if (l6 > bv) { bv = l6; bi = 6u; }
        if (l7 > bv) { bv = l7; bi = 7u; }

        const float win_v = wave32_reduce_max(bv);
        const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
        const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
        const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
        const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;

        if (lane == win_lane) {
            if (bi == 0u) l0 = -1.0f;
            else if (bi == 1u) l1 = -1.0f;
            else if (bi == 2u) l2 = -1.0f;
            else if (bi == 3u) l3 = -1.0f;
            else if (bi == 4u) l4 = -1.0f;
            else if (bi == 5u) l5 = -1.0f;
            else if (bi == 6u) l6 = -1.0f;
            else l7 = -1.0f;
        }
        if (lane == static_cast<uint32_t>(pick)) {
            my_exp = win_exp;
            my_w = win_v;
        }
        top_sum += win_v;
    }

    if (lane < 8u) {
        const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
        const float norm_w = my_w * inv_top;
        const uint64_t out_idx = static_cast<uint64_t>(tok) * 8u + lane;
        out_expert_ids[out_idx] = static_cast<int32_t>(my_exp);
        out_expert_weights[out_idx] = norm_w;
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_router_topk8_wmma_t16(
    const uint16_t* __restrict__ hidden_bf16, // [t_total, hidden_size]
    const uint16_t* __restrict__ router_w,    // [256, hidden_size] BF16
    int32_t* __restrict__ out_expert_ids,     // [t_total, 8]
    float* __restrict__ out_expert_weights,   // [t_total, 8]
    uint32_t hidden_size,
    uint32_t t_total
) {
    const uint32_t t0 = blockIdx.x * 16u;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(16u, t_total - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t c = lane & 15u;            // 0..15
    const uint32_t h = lane >> 4;             // 0 or 1

    const uint32_t tok_idx = t0 + min(c, t_cnt - 1u);
    const uint32_t n0_a = wave * 32u;
    const uint32_t n0_b = n0_a + 16u;

    const uint16_t* __restrict__ x_row = hidden_bf16 + static_cast<uint64_t>(tok_idx) * hidden_size + h * 8u;
    const uint16_t* __restrict__ w_row0 = router_w + static_cast<uint64_t>(n0_a + c) * hidden_size + h * 8u;
    const uint16_t* __restrict__ w_row1 = router_w + static_cast<uint64_t>(n0_b + c) * hidden_size + h * 8u;

    ferrite_w83_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w83_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t k = 0u;
    #pragma unroll 1
    for (; k + 32u <= hidden_size; k += 32u) {
        const uint4 xv0 = *reinterpret_cast<const uint4*>(x_row + k);
        const uint4 w0v0 = *reinterpret_cast<const uint4*>(w_row0 + k);
        const uint4 w1v0 = *reinterpret_cast<const uint4*>(w_row1 + k);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(x_row + k + 16u);
        const uint4 w0v1 = *reinterpret_cast<const uint4*>(w_row0 + k + 16u);
        const uint4 w1v1 = *reinterpret_cast<const uint4*>(w_row1 + k + 16u);

        const ferrite_w83_bf16v bf0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv0);
        const ferrite_w83_bf16v af00 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w0v0);
        const ferrite_w83_bf16v af10 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w1v0);
        acc0 = ferrite_w83_bf16_wmma(af00, bf0, acc0);
        acc1 = ferrite_w83_bf16_wmma(af10, bf0, acc1);

        const ferrite_w83_bf16v bf1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv1);
        const ferrite_w83_bf16v af01 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w0v1);
        const ferrite_w83_bf16v af11 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w1v1);
        acc0 = ferrite_w83_bf16_wmma(af01, bf1, acc0);
        acc1 = ferrite_w83_bf16_wmma(af11, bf1, acc1);
    }
    for (; k + 16u <= hidden_size; k += 16u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k);
        const uint4 w0v = *reinterpret_cast<const uint4*>(w_row0 + k);
        const uint4 w1v = *reinterpret_cast<const uint4*>(w_row1 + k);
        const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv);
        const ferrite_w83_bf16v af0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w0v);
        const ferrite_w83_bf16v af1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w1v);
        acc0 = ferrite_w83_bf16_wmma(af0, bf, acc0);
        acc1 = ferrite_w83_bf16_wmma(af1, bf, acc1);
    }
    if ((hidden_size & 15u) >= 8u) {
        uint4 xv = {0u, 0u, 0u, 0u};
        uint4 w0v = {0u, 0u, 0u, 0u};
        uint4 w1v = {0u, 0u, 0u, 0u};
        if (h == 0u) {
            xv = *reinterpret_cast<const uint4*>(x_row + k);
            w0v = *reinterpret_cast<const uint4*>(w_row0 + k);
            w1v = *reinterpret_cast<const uint4*>(w_row1 + k);
        }
        const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv);
        const ferrite_w83_bf16v af0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w0v);
        const ferrite_w83_bf16v af1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&w1v);
        acc0 = ferrite_w83_bf16_wmma(af0, bf, acc0);
        acc1 = ferrite_w83_bf16_wmma(af1, bf, acc1);
    }

    // Stride 260 (16-byte aligned, % 32 == 4) avoids Phase-1 write bank conflicts
    // across c = 0..7 while staying at 16,640 B LDS (2 WGs/CU on gfx1201).
    __shared__ __align__(16) float s_logits[16][260];
    *reinterpret_cast<float4*>(&s_logits[c][n0_a + h * 8u + 0u]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(&s_logits[c][n0_a + h * 8u + 4u]) = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
    *reinterpret_cast<float4*>(&s_logits[c][n0_b + h * 8u + 0u]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
    *reinterpret_cast<float4*>(&s_logits[c][n0_b + h * 8u + 4u]) = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
    __syncthreads();

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t ti = wave + pass * 8u;
        if (ti >= t_cnt) break;
        ferrite_w83_top8_softmax_wave(
            s_logits[ti],
            out_expert_ids,
            out_expert_weights,
            t0 + ti,
            lane);
    }
}

// ===========================================================================
// Wave 90A — Split high-occupancy MoE router for small T (T <= 16).
//
// Replaces the low-occupancy single-launch `ferrite_router_topk8_fused_buildgrp`
// (grid=(T,1,1) = 4-8 CTAs on 64 CUs, 12.5% CU occupancy) with two small,
// zero-spill kernels:
//   1. `ferrite_w90_router_scores_e32_bf16`: grid=(8, T, 1), block=(256, 1, 1)
//      (64 CTAs at T=8, 32 CTAs at T=4). Stages hidden_bf16[t] once into
//      8 KiB LDS (float4), each of the 8 Wave32s scores 4 experts (e0..e3)
//      using uint4 weight loads and the exact FMA + wave32_reduce_sum order
//      of `ferrite_router_topk8_fused_buildgrp`, writing FP32 logits_out[t, e].
//   2. `ferrite_w90_router_topk8_buildgrp_from_logits`: grid=(1, 1, 1),
//      block=(256, 1, 1). Reads [T, 256] FP32 logits_in (<= 16 KiB, hot in
//      L2/MALL), runs 8 waves in parallel across tokens (tok = wave; tok < T;
//      tok += 8) for exact NaN-safe softmax + 8-pass tie-broken top-8 + renorm
//      into LDS + global out_expert_{ids,weights}, then runs the exact bitmask
//      group-builder pass from LDS with zero global round-trip or barrier.
// ===========================================================================

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w90_router_scores_e32_bf16(
    const uint16_t* __restrict__ hidden_bf16, // [T, hidden_size] BF16
    const uint16_t* __restrict__ router_w,    // [n_experts, hidden_size] BF16
    float* __restrict__ logits_out,           // [T, n_experts] FP32
    uint32_t hidden_size,
    uint32_t n_experts
) {
    const uint32_t tok  = ferrite_block_y();
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    const uint32_t e0   = blockIdx.x * 32u + wave * 4u;

    __shared__ __align__(16) float4 s_x[512]; // 8 KiB staged hidden vector (hidden_size <= 2048)

    const uint16_t* __restrict__ x = hidden_bf16 + static_cast<uint64_t>(tok) * hidden_size;
    const uint32_t vec_count = hidden_size >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[tid];
        float4* dst = s_x + tid * 2u;
        dst[0] = make_float4(
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)));
        dst[1] = make_float4(
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)),
            ferrite_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)));
    }
    __syncthreads();

    if (e0 >= n_experts) return;

    const uint32_t e1 = (e0 + 1u < n_experts) ? (e0 + 1u) : e0;
    const uint32_t e2 = (e0 + 2u < n_experts) ? (e0 + 2u) : e0;
    const uint32_t e3 = (e0 + 3u < n_experts) ? (e0 + 3u) : e0;

    const uint16_t* __restrict__ w0 = router_w + static_cast<uint64_t>(e0) * hidden_size;
    const uint16_t* __restrict__ w1 = router_w + static_cast<uint64_t>(e1) * hidden_size;
    const uint16_t* __restrict__ w2 = router_w + static_cast<uint64_t>(e2) * hidden_size;
    const uint16_t* __restrict__ w3 = router_w + static_cast<uint64_t>(e3) * hidden_size;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 1
    for (uint32_t k = lane * 8u; k < hidden_size; k += 256u) {
        const uint4 r0 = *reinterpret_cast<const uint4*>(w0 + k);
        const uint4 r1 = *reinterpret_cast<const uint4*>(w1 + k);
        const uint4 r2 = *reinterpret_cast<const uint4*>(w2 + k);
        const uint4 r3 = *reinterpret_cast<const uint4*>(w3 + k);
        const float4* src = s_x + (k >> 2u);
        const float4 xv0 = src[0];
        const float4 xv1 = src[1];
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x & 0xFFFFu)), xv0.x, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x & 0xFFFFu)), xv0.x, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x & 0xFFFFu)), xv0.x, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x & 0xFFFFu)), xv0.x, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.x >> 16)), xv0.y, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.x >> 16)), xv0.y, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.x >> 16)), xv0.y, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.x >> 16)), xv0.y, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y & 0xFFFFu)), xv0.z, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y & 0xFFFFu)), xv0.z, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y & 0xFFFFu)), xv0.z, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y & 0xFFFFu)), xv0.z, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.y >> 16)), xv0.w, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.y >> 16)), xv0.w, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.y >> 16)), xv0.w, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.y >> 16)), xv0.w, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z & 0xFFFFu)), xv1.x, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z & 0xFFFFu)), xv1.x, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z & 0xFFFFu)), xv1.x, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z & 0xFFFFu)), xv1.x, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.z >> 16)), xv1.y, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.z >> 16)), xv1.y, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.z >> 16)), xv1.y, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.z >> 16)), xv1.y, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w & 0xFFFFu)), xv1.z, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w & 0xFFFFu)), xv1.z, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w & 0xFFFFu)), xv1.z, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w & 0xFFFFu)), xv1.z, d3);
        d0 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r0.w >> 16)), xv1.w, d0);
        d1 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r1.w >> 16)), xv1.w, d1);
        d2 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r2.w >> 16)), xv1.w, d2);
        d3 = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(r3.w >> 16)), xv1.w, d3);
    }

    d0 = wave32_reduce_sum(d0);
    d1 = wave32_reduce_sum(d1);
    d2 = wave32_reduce_sum(d2);
    d3 = wave32_reduce_sum(d3);

    if (lane == 0u) {
        float* __restrict__ out_row = logits_out + static_cast<uint64_t>(tok) * n_experts + e0;
        out_row[0] = d0;
        if (e0 + 1u < n_experts) out_row[1] = d1;
        if (e0 + 2u < n_experts) out_row[2] = d2;
        if (e0 + 3u < n_experts) out_row[3] = d3;
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_router_topk8_buildgrp_from_logits(
    const float* __restrict__ logits_in,      // [T, 256] FP32
    int32_t* __restrict__ out_expert_ids,     // [T, 8]
    float* __restrict__ out_expert_weights,   // [T, 8]
    uint32_t* __restrict__ grp_exp_ids,       // [max_groups]
    uint32_t* __restrict__ grp_counts,        // [max_groups]
    uint32_t* __restrict__ grp_tok_ids,       // [max_groups, 16]
    uint32_t* __restrict__ grp_out_slots,     // [max_groups, 16]
    float* __restrict__ grp_weights,          // [max_groups, 16]
    uint32_t n_tokens,
    uint32_t max_groups
) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..7
    if (n_tokens > 64u) return;

    __shared__ int32_t s_ids[512];            // up to T=64 (512 slots, 2 KiB)
    __shared__ float s_w[512];                // up to T=64 (512 slots, 2 KiB)
    __shared__ uint32_t s_part[8];            // 8 wave partials (32 B)

    // ------------------------------------------------------------------
    // Phase 1: 8 waves handle tokens in parallel (tok = wave; tok < T; tok += 8).
    // Matches ferrite_router_topk8_fused_buildgrp's softmax + tie-broken top-8.
    // ------------------------------------------------------------------
    for (uint32_t tok = wave; tok < n_tokens; tok += 8u) {
        const float4* __restrict__ src = reinterpret_cast<const float4*>(
            logits_in + static_cast<uint64_t>(tok) * 256u + lane * 8u);
        const float4 v0 = src[0];
        const float4 v1 = src[1];
        float l0 = isfinite(v0.x) ? v0.x : -1e30f;
        float l1 = isfinite(v0.y) ? v0.y : -1e30f;
        float l2 = isfinite(v0.z) ? v0.z : -1e30f;
        float l3 = isfinite(v0.w) ? v0.w : -1e30f;
        float l4 = isfinite(v1.x) ? v1.x : -1e30f;
        float l5 = isfinite(v1.y) ? v1.y : -1e30f;
        float l6 = isfinite(v1.z) ? v1.z : -1e30f;
        float l7 = isfinite(v1.w) ? v1.w : -1e30f;

        float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                                fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
        float gmax = wave32_reduce_max(local_max);
        if (!isfinite(gmax)) gmax = 0.0f;
        l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
        l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
        l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
        l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
        const float inv_sum = 1.0f / fmaxf(
            wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)),
            1e-12f);
        l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
        l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;

        float top_sum = 0.0f;
        uint32_t my_exp = 0u;
        float my_w = 0.0f;
        #pragma unroll
        for (int pick = 0; pick < 8; ++pick) {
            float bv = l0; uint32_t bi = 0u;
            if (l1 > bv) { bv = l1; bi = 1u; }
            if (l2 > bv) { bv = l2; bi = 2u; }
            if (l3 > bv) { bv = l3; bi = 3u; }
            if (l4 > bv) { bv = l4; bi = 4u; }
            if (l5 > bv) { bv = l5; bi = 5u; }
            if (l6 > bv) { bv = l6; bi = 6u; }
            if (l7 > bv) { bv = l7; bi = 7u; }
            const float win_v = wave32_reduce_max(bv);
            const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
            const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
            const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
            const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;
            if (lane == win_lane) {
                if (bi == 0u) l0 = -1.0f;
                else if (bi == 1u) l1 = -1.0f;
                else if (bi == 2u) l2 = -1.0f;
                else if (bi == 3u) l3 = -1.0f;
                else if (bi == 4u) l4 = -1.0f;
                else if (bi == 5u) l5 = -1.0f;
                else if (bi == 6u) l6 = -1.0f;
                else l7 = -1.0f;
            }
            if (lane == static_cast<uint32_t>(pick)) {
                my_exp = win_exp;
                my_w = win_v;
            }
            top_sum += win_v;
        }
        if (lane < 8u) {
            const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
            const float norm_w = my_w * inv_top;
            const uint32_t slot = tok * 8u + lane;
            s_ids[slot] = static_cast<int32_t>(my_exp);
            s_w[slot] = norm_w;
            out_expert_ids[slot] = static_cast<int32_t>(my_exp);
            out_expert_weights[slot] = norm_w;
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 2: single-WG group builder directly from LDS (64/128-bit bitmask fast path).
    // ------------------------------------------------------------------
    const uint32_t n_slots = n_tokens * 8u;
    uint32_t cnt = 0u;
    uint64_t m_lo = 0ull;
    uint64_t m_hi = 0ull;
    if (n_slots <= 64u) {
        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m_lo |= (1ull << s);
        }
        cnt = static_cast<uint32_t>(__builtin_popcountll(m_lo));
    } else if (n_slots <= 128u) {
        for (uint32_t s = 0u; s < 64u; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m_lo |= (1ull << s);
        }
        for (uint32_t s = 64u; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m_hi |= (1ull << (s - 64u));
        }
        cnt = static_cast<uint32_t>(__builtin_popcountll(m_lo) + __builtin_popcountll(m_hi));
    } else {
        uint32_t s = 0u;
        for (; s + 8u <= n_slots; s += 8u) {
            const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
            const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
            const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
            const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
            const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
            const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
            const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
            const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
            cnt += m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
        }
        for (; s < n_slots; ++s) {
            cnt += (static_cast<uint32_t>(s_ids[s]) == tid) ? 1u : 0u;
        }
    }
    const uint32_t ntiles = (cnt + 15u) >> 4;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31u) {
        s_part[wave] = incl;
    }
    __syncthreads();

    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = s_part[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;

    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_counts[g] = 0u;
    }
    if (cnt == 0u) return;

    uint32_t within = 0u;
    uint32_t g = g_base;
    if (n_slots <= 128u) {
        while (m_lo != 0ull) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctzll(m_lo));
            m_lo &= (m_lo - 1ull);
            const uint32_t row = g * 16u + within;
            grp_tok_ids[row] = s >> 3;
            grp_out_slots[row] = s;
            grp_weights[row] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = 16u;
                within = 0u;
                ++g;
            }
        }
        while (m_hi != 0ull) {
            const uint32_t s = 64u + static_cast<uint32_t>(__builtin_ctzll(m_hi));
            m_hi &= (m_hi - 1ull);
            const uint32_t row = g * 16u + within;
            grp_tok_ids[row] = s >> 3;
            grp_out_slots[row] = s;
            grp_weights[row] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = 16u;
                within = 0u;
                ++g;
            }
        }
    } else {
        uint32_t s = 0u;
        for (; s + 8u <= n_slots; s += 8u) {
            const uint32_t m0 = (static_cast<uint32_t>(s_ids[s + 0u]) == tid) ? 1u : 0u;
            const uint32_t m1 = (static_cast<uint32_t>(s_ids[s + 1u]) == tid) ? 1u : 0u;
            const uint32_t m2 = (static_cast<uint32_t>(s_ids[s + 2u]) == tid) ? 1u : 0u;
            const uint32_t m3 = (static_cast<uint32_t>(s_ids[s + 3u]) == tid) ? 1u : 0u;
            const uint32_t m4 = (static_cast<uint32_t>(s_ids[s + 4u]) == tid) ? 1u : 0u;
            const uint32_t m5 = (static_cast<uint32_t>(s_ids[s + 5u]) == tid) ? 1u : 0u;
            const uint32_t m6 = (static_cast<uint32_t>(s_ids[s + 6u]) == tid) ? 1u : 0u;
            const uint32_t m7 = (static_cast<uint32_t>(s_ids[s + 7u]) == tid) ? 1u : 0u;
            const uint32_t tot = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7;
            if (within + tot <= 16u) {
                const uint32_t p0 = within;
                const uint32_t p1 = p0 + m0;
                const uint32_t p2 = p1 + m1;
                const uint32_t p3 = p2 + m2;
                const uint32_t p4 = p3 + m3;
                const uint32_t p5 = p4 + m4;
                const uint32_t p6 = p5 + m5;
                const uint32_t p7 = p6 + m6;
                const uint32_t row = g * 16u;
                if (m0) { grp_tok_ids[row + p0] = (s + 0u) >> 3; grp_out_slots[row + p0] = s + 0u; grp_weights[row + p0] = s_w[s + 0u]; }
                if (m1) { grp_tok_ids[row + p1] = (s + 1u) >> 3; grp_out_slots[row + p1] = s + 1u; grp_weights[row + p1] = s_w[s + 1u]; }
                if (m2) { grp_tok_ids[row + p2] = (s + 2u) >> 3; grp_out_slots[row + p2] = s + 2u; grp_weights[row + p2] = s_w[s + 2u]; }
                if (m3) { grp_tok_ids[row + p3] = (s + 3u) >> 3; grp_out_slots[row + p3] = s + 3u; grp_weights[row + p3] = s_w[s + 3u]; }
                if (m4) { grp_tok_ids[row + p4] = (s + 4u) >> 3; grp_out_slots[row + p4] = s + 4u; grp_weights[row + p4] = s_w[s + 4u]; }
                if (m5) { grp_tok_ids[row + p5] = (s + 5u) >> 3; grp_out_slots[row + p5] = s + 5u; grp_weights[row + p5] = s_w[s + 5u]; }
                if (m6) { grp_tok_ids[row + p6] = (s + 6u) >> 3; grp_out_slots[row + p6] = s + 6u; grp_weights[row + p6] = s_w[s + 6u]; }
                if (m7) { grp_tok_ids[row + p7] = (s + 7u) >> 3; grp_out_slots[row + p7] = s + 7u; grp_weights[row + p7] = s_w[s + 7u]; }
                within += tot;
                if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = 16u; within = 0u; ++g; }
            } else {
                for (uint32_t u = 0u; u < 8u; ++u) {
                    if (static_cast<uint32_t>(s_ids[s + u]) != tid) continue;
                    grp_tok_ids[g * 16u + within] = (s + u) >> 3;
                    grp_out_slots[g * 16u + within] = s + u;
                    grp_weights[g * 16u + within] = s_w[s + u];
                    ++within;
                    if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = within; within = 0u; ++g; }
                }
            }
        }
        for (; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) != tid) continue;
            grp_tok_ids[g * 16u + within] = s >> 3;
            grp_out_slots[g * 16u + within] = s;
            grp_weights[g * 16u + within] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = within;
                within = 0u;
                ++g;
            }
        }
    }
    if (within != 0u) {
        grp_exp_ids[g] = tid;
        grp_counts[g] = within;
    }
}

// ===========================================================================
// Wave 91A — Single-launch 32-CTA Cooperative BF16 WMMA Router + Buildgrp
// (T <= 16, n_experts == 256, hidden_size == 2048 or multiple of 2048).
//
// Grid:  [32, 1, 1] -> e_tile = blockIdx.x & 15 (16 experts/tile, 256 total),
//                      k_split = blockIdx.x >> 4 (splits K into 2 halves).
// Block: [256, 1, 1] (8 Wave32s, __launch_bounds__(256, 2)).
//
// Phase 1: Each CTA reads 1/32 of router_w (32 KiB for K=2048) once across
//          all T <= 16 tokens via gfx1201 16x16x16 BF16 WMMA, reduces the 8
//          waves in LDS s_reduce[8][16][20], and writes [T, 16] FP32 partials
//          to scratch_logits[k_split * T * 256 + t * 256 + e_tile * 16 + e].
// Phase 2: Zero-spin cooperative arrival (__threadfence + ACQ_REL atomicAdd
//          on barrier). Early 31 CTAs exit immediately; last arriver (done==31)
//          resets *barrier = 0, sums both K-halves from scratch_logits across
//          its 8 waves (tok = wave; tok < T; tok += 8), runs exact NaN-safe
//          softmax + 8-pass tie-broken top-8 + renorm, and executes the
//          bitmask buildgrp pass directly from LDS.
// ===========================================================================
__device__ __forceinline__ __amdgpu_buffer_rsrc_t ferrite_w91_router_make_rsrc(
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

__device__ __forceinline__ uint4 ferrite_w91_router_load_rt_nt_u4(
    __amdgpu_buffer_rsrc_t rsrc, uint32_t voff
) {
    // RDNA4 (gfx1201) TH_LOAD_RT_NT (aux = 5): L0/L1/L2 temporal, MALL non-temporal
    // so 41.9 MiB/step of once-read router_w never evicts MALL right before MoE.
    const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 5);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w91_router_topk8_wmma_fused_buildgrp(
    const uint16_t* __restrict__ hidden_bf16, // [T, hidden_size] BF16
    const uint16_t* __restrict__ router_w,    // [256, hidden_size] BF16
    float* __restrict__ scratch_logits,       // [2, T, 256] FP32
    int32_t* __restrict__ out_expert_ids,     // [T, 8]
    float* __restrict__ out_expert_weights,   // [T, 8]
    uint32_t* __restrict__ grp_exp_ids,       // [max_groups]
    uint32_t* __restrict__ grp_counts,        // [max_groups]
    uint32_t* __restrict__ grp_tok_ids,       // [max_groups, 16]
    uint32_t* __restrict__ grp_out_slots,     // [max_groups, 16]
    float* __restrict__ grp_weights,          // [max_groups, 16]
    uint32_t* __restrict__ barrier,           // [1], zeroed host-side, self-reset
    uint32_t hidden_size,
    uint32_t n_tokens,
    uint32_t max_groups
) {
    if (n_tokens > 32u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave    = tid >> 5;           // 0..7
    const uint32_t e_tile  = blockIdx.x & 15u;   // 0..15 (16 experts/tile)
    const uint32_t k_split = blockIdx.x >> 4;    // 0 or 1

    __shared__ __align__(16) float s_reduce[8][16][20]; // 10,240 B (bank-conflict-free)
    __shared__ int32_t s_ids[256];                      // 1024 B (T <= 32 -> <= 256 slots)
    __shared__ float s_w[256];                          // 1024 B
    __shared__ uint32_t s_part[8];                      // 32 B
    __shared__ uint32_t s_done;                         // 4 B

    // ------------------------------------------------------------------
    // Phase 1: 8-wave BF16 WMMA GEMM over [T, hidden_size] @ [16, hidden_size]^T
    //          (T <= 16: 1 M-tile; 17 <= T <= 32: 2 M-tiles sharing router_w).
    // ------------------------------------------------------------------
    if (n_tokens > 0u) {
        const uint32_t c = lane & 15u;           // 0..15
        const uint32_t h = lane >> 4;            // 0 or 1
        const uint32_t n_tok0 = min(n_tokens, 16u);
        const uint32_t tok_idx0 = min(c, n_tok0 - 1u);
        const uint32_t exp_idx = e_tile * 16u + c;

        const uint16_t* __restrict__ x_row0 =
            hidden_bf16 + static_cast<uint64_t>(tok_idx0) * hidden_size + h * 8u;
        const __amdgpu_buffer_rsrc_t rw_rsrc = ferrite_w91_router_make_rsrc(
            router_w + static_cast<uint64_t>(e_tile * 16u) * hidden_size,
            16u * hidden_size * 2u);
        const uint32_t w_row_off = (c * hidden_size + h * 8u) * 2u;

        ferrite_w83_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w83_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool dual_tile = (n_tokens > 16u);
        const uint32_t n_tok1 = dual_tile ? (n_tokens - 16u) : 0u;
        const uint32_t tok_idx1 = dual_tile ? (16u + min(c, n_tok1 - 1u)) : 0u;
        const uint16_t* __restrict__ x_row1 =
            hidden_bf16 + static_cast<uint64_t>(tok_idx1) * hidden_size + h * 8u;

        for (uint32_t k_outer = 0u; k_outer < hidden_size; k_outer += 2048u) {
            const uint32_t k_base = k_outer + k_split * 1024u + wave * 128u;
            if (k_base + 128u <= hidden_size) {
                #pragma unroll 2
                for (uint32_t k_off = 0u; k_off < 128u; k_off += 32u) {
                    const uint32_t k = k_base + k_off;
                    const uint4 wv0 = ferrite_w91_router_load_rt_nt_u4(rw_rsrc, w_row_off + k * 2u);
                    const uint4 wv1 = ferrite_w91_router_load_rt_nt_u4(rw_rsrc, w_row_off + (k + 16u) * 2u);
                    const ferrite_w83_bf16v af0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&wv0);
                    const ferrite_w83_bf16v af1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&wv1);

                    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_row0 + k);
                    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_row0 + k + 16u);
                    const ferrite_w83_bf16v bf0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv0);
                    const ferrite_w83_bf16v bf1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv1);
                    acc0 = ferrite_w83_bf16_wmma(af0, bf0, acc0);
                    acc0 = ferrite_w83_bf16_wmma(af1, bf1, acc0);

                    if (dual_tile) {
                        const uint4 xv0b = *reinterpret_cast<const uint4*>(x_row1 + k);
                        const uint4 xv1b = *reinterpret_cast<const uint4*>(x_row1 + k + 16u);
                        const ferrite_w83_bf16v bf0b = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv0b);
                        const ferrite_w83_bf16v bf1b = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv1b);
                        acc1 = ferrite_w83_bf16_wmma(af0, bf0b, acc1);
                        acc1 = ferrite_w83_bf16_wmma(af1, bf1b, acc1);
                    }
                }
            } else if (k_base < hidden_size) {
                const uint32_t k_end = min(hidden_size, k_base + 128u);
                uint32_t k = k_base;
                for (; k + 16u <= k_end; k += 16u) {
                    const uint4 wv = ferrite_w91_router_load_rt_nt_u4(rw_rsrc, w_row_off + k * 2u);
                    const ferrite_w83_bf16v af = *reinterpret_cast<const ferrite_w83_bf16v*>(&wv);
                    const uint4 xv = *reinterpret_cast<const uint4*>(x_row0 + k);
                    const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv);
                    acc0 = ferrite_w83_bf16_wmma(af, bf, acc0);
                    if (dual_tile) {
                        const uint4 xvb = *reinterpret_cast<const uint4*>(x_row1 + k);
                        const ferrite_w83_bf16v bfb = *reinterpret_cast<const ferrite_w83_bf16v*>(&xvb);
                        acc1 = ferrite_w83_bf16_wmma(af, bfb, acc1);
                    }
                }
                if ((k_end - k) >= 8u) {
                    uint4 wv = {0u, 0u, 0u, 0u};
                    uint4 xv = {0u, 0u, 0u, 0u};
                    uint4 xvb = {0u, 0u, 0u, 0u};
                    if (h == 0u) {
                        wv = ferrite_w91_router_load_rt_nt_u4(rw_rsrc, w_row_off + k * 2u);
                        xv = *reinterpret_cast<const uint4*>(x_row0 + k);
                        if (dual_tile) xvb = *reinterpret_cast<const uint4*>(x_row1 + k);
                    }
                    const ferrite_w83_bf16v af = *reinterpret_cast<const ferrite_w83_bf16v*>(&wv);
                    const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv);
                    acc0 = ferrite_w83_bf16_wmma(af, bf, acc0);
                    if (dual_tile) {
                        const ferrite_w83_bf16v bfb = *reinterpret_cast<const ferrite_w83_bf16v*>(&xvb);
                        acc1 = ferrite_w83_bf16_wmma(af, bfb, acc1);
                    }
                }
            }
        }

        *reinterpret_cast<float4*>(&s_reduce[wave][c][h * 8u + 0u]) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(&s_reduce[wave][c][h * 8u + 4u]) =
            make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
        __syncthreads();

        if (tid < n_tok0 * 16u) {
            const uint32_t tok = tid >> 4;
            const uint32_t e_local = tid & 15u;
            const float sum = s_reduce[0][tok][e_local]
                            + s_reduce[1][tok][e_local]
                            + s_reduce[2][tok][e_local]
                            + s_reduce[3][tok][e_local]
                            + s_reduce[4][tok][e_local]
                            + s_reduce[5][tok][e_local]
                            + s_reduce[6][tok][e_local]
                            + s_reduce[7][tok][e_local];
            const uint64_t out_idx =
                static_cast<uint64_t>(k_split) * (static_cast<uint64_t>(n_tokens) * 256u)
                + static_cast<uint64_t>(tok) * 256u
                + e_tile * 16u + e_local;
            scratch_logits[out_idx] = sum;
        }
        if (dual_tile) {
            __syncthreads();
            *reinterpret_cast<float4*>(&s_reduce[wave][c][h * 8u + 0u]) =
                make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
            *reinterpret_cast<float4*>(&s_reduce[wave][c][h * 8u + 4u]) =
                make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
            __syncthreads();

            if (tid < n_tok1 * 16u) {
                const uint32_t tok_l = tid >> 4;
                const uint32_t e_local = tid & 15u;
                const float sum = s_reduce[0][tok_l][e_local]
                                + s_reduce[1][tok_l][e_local]
                                + s_reduce[2][tok_l][e_local]
                                + s_reduce[3][tok_l][e_local]
                                + s_reduce[4][tok_l][e_local]
                                + s_reduce[5][tok_l][e_local]
                                + s_reduce[6][tok_l][e_local]
                                + s_reduce[7][tok_l][e_local];
                const uint64_t out_idx =
                    static_cast<uint64_t>(k_split) * (static_cast<uint64_t>(n_tokens) * 256u)
                    + static_cast<uint64_t>(16u + tok_l) * 256u
                    + e_tile * 16u + e_local;
                scratch_logits[out_idx] = sum;
            }
        }
    }

    // ------------------------------------------------------------------
    // Phase 2a: Single-CTA cooperative arrival (HIP-graph replay safe).
    // ------------------------------------------------------------------
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t done = __hip_atomic_fetch_add(
            barrier, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_done = done;
        if (done == 31u) {
            __hip_atomic_store(barrier, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (s_done != 31u) return;

    // Ensure every wave on the last-arriving WGP sees fresh GL2 scratch_logits
    // across HIP-graph replays (invalidates per-CU GL0 on all active waves).
    if (lane == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }

    // ------------------------------------------------------------------
    // Phase 2b: 8 waves sum both K-halves + NaN-safe softmax + top-8.
    // ------------------------------------------------------------------
    const uint64_t half_stride = static_cast<uint64_t>(n_tokens) * 256u;
    for (uint32_t tok = wave; tok < n_tokens; tok += 8u) {
        const uint64_t row_off = static_cast<uint64_t>(tok) * 256u + lane * 8u;
        const float4* __restrict__ src0 = reinterpret_cast<const float4*>(scratch_logits + row_off);
        const float4* __restrict__ src1 = reinterpret_cast<const float4*>(scratch_logits + half_stride + row_off);
        const float4 a0 = src0[0];
        const float4 a1 = src0[1];
        const float4 b0 = src1[0];
        const float4 b1 = src1[1];
        const float r0 = a0.x + b0.x;
        const float r1 = a0.y + b0.y;
        const float r2 = a0.z + b0.z;
        const float r3 = a0.w + b0.w;
        const float r4 = a1.x + b1.x;
        const float r5 = a1.y + b1.y;
        const float r6 = a1.z + b1.z;
        const float r7 = a1.w + b1.w;

        float l0 = isfinite(r0) ? r0 : -1e30f;
        float l1 = isfinite(r1) ? r1 : -1e30f;
        float l2 = isfinite(r2) ? r2 : -1e30f;
        float l3 = isfinite(r3) ? r3 : -1e30f;
        float l4 = isfinite(r4) ? r4 : -1e30f;
        float l5 = isfinite(r5) ? r5 : -1e30f;
        float l6 = isfinite(r6) ? r6 : -1e30f;
        float l7 = isfinite(r7) ? r7 : -1e30f;

        const float local_max = fmaxf(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)),
                                      fmaxf(fmaxf(l4, l5), fmaxf(l6, l7)));
        float gmax = wave32_reduce_max(local_max);
        if (!isfinite(gmax)) gmax = 0.0f;
        l0 = __expf(l0 - gmax); l1 = __expf(l1 - gmax);
        l2 = __expf(l2 - gmax); l3 = __expf(l3 - gmax);
        l4 = __expf(l4 - gmax); l5 = __expf(l5 - gmax);
        l6 = __expf(l6 - gmax); l7 = __expf(l7 - gmax);
        const float inv_sum = 1.0f / fmaxf(
            wave32_reduce_sum((l0 + l1) + (l2 + l3) + (l4 + l5) + (l6 + l7)),
            1e-12f);
        l0 *= inv_sum; l1 *= inv_sum; l2 *= inv_sum; l3 *= inv_sum;
        l4 *= inv_sum; l5 *= inv_sum; l6 *= inv_sum; l7 *= inv_sum;

        float top_sum = 0.0f;
        uint32_t my_exp = 0u;
        float my_w = 0.0f;
        #pragma unroll
        for (int pick = 0; pick < 8; ++pick) {
            float bv = l0; uint32_t bi = 0u;
            if (l1 > bv) { bv = l1; bi = 1u; }
            if (l2 > bv) { bv = l2; bi = 2u; }
            if (l3 > bv) { bv = l3; bi = 3u; }
            if (l4 > bv) { bv = l4; bi = 4u; }
            if (l5 > bv) { bv = l5; bi = 5u; }
            if (l6 > bv) { bv = l6; bi = 6u; }
            if (l7 > bv) { bv = l7; bi = 7u; }
            const float win_v = wave32_reduce_max(bv);
            const uint32_t win_mask = static_cast<uint32_t>(__ballot(bv == win_v));
            const uint32_t win_lane = (win_mask != 0u) ? static_cast<uint32_t>(__ffs(win_mask) - 1) : 0u;
            const uint32_t win_sub = static_cast<uint32_t>(__shfl(static_cast<int>(bi), static_cast<int>(win_lane), 32));
            const uint32_t win_exp = (win_lane * 8u + win_sub) & 255u;
            if (lane == win_lane) {
                if (bi == 0u) l0 = -1.0f;
                else if (bi == 1u) l1 = -1.0f;
                else if (bi == 2u) l2 = -1.0f;
                else if (bi == 3u) l3 = -1.0f;
                else if (bi == 4u) l4 = -1.0f;
                else if (bi == 5u) l5 = -1.0f;
                else if (bi == 6u) l6 = -1.0f;
                else l7 = -1.0f;
            }
            if (lane == static_cast<uint32_t>(pick)) {
                my_exp = win_exp;
                my_w = win_v;
            }
            top_sum += win_v;
        }
        if (lane < 8u) {
            const float inv_top = 1.0f / fmaxf(top_sum, 1e-12f);
            const float norm_w = my_w * inv_top;
            const uint32_t slot = tok * 8u + lane;
            s_ids[slot] = static_cast<int32_t>(my_exp);
            s_w[slot] = norm_w;
            out_expert_ids[slot] = static_cast<int32_t>(my_exp);
            out_expert_weights[slot] = norm_w;
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 2c: single-WG group builder from LDS (64/128/256-bit bitmask fast path).
    // ------------------------------------------------------------------
    const uint32_t n_slots = n_tokens * 8u;
    uint32_t cnt = 0u;
    uint64_t m0 = 0ull;
    uint64_t m1 = 0ull;
    uint64_t m2 = 0ull;
    uint64_t m3 = 0ull;
    if (n_slots <= 64u) {
        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m0 |= (1ull << s);
        }
        cnt = static_cast<uint32_t>(__builtin_popcountll(m0));
    } else if (n_slots <= 128u) {
        for (uint32_t s = 0u; s < 64u; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m0 |= (1ull << s);
        }
        for (uint32_t s = 64u; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m1 |= (1ull << (s - 64u));
        }
        cnt = static_cast<uint32_t>(__builtin_popcountll(m0) + __builtin_popcountll(m1));
    } else {
        for (uint32_t s = 0u; s < 64u; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m0 |= (1ull << s);
        }
        for (uint32_t s = 64u; s < 128u; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m1 |= (1ull << (s - 64u));
        }
        const uint32_t lim2 = min(n_slots, 192u);
        for (uint32_t s = 128u; s < lim2; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m2 |= (1ull << (s - 128u));
        }
        for (uint32_t s = 192u; s < n_slots; ++s) {
            if (static_cast<uint32_t>(s_ids[s]) == tid) m3 |= (1ull << (s - 192u));
        }
        cnt = static_cast<uint32_t>(
            __builtin_popcountll(m0) + __builtin_popcountll(m1)
            + __builtin_popcountll(m2) + __builtin_popcountll(m3));
    }
    const uint32_t ntiles = (cnt + 15u) >> 4;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31u) {
        s_part[wave] = incl;
    }
    __syncthreads();

    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = s_part[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;

    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_counts[g] = 0u;
    }
    if (cnt == 0u) return;

    uint32_t within = 0u;
    uint32_t g = g_base;
    auto emit_mask = [&](uint64_t m, uint32_t base_slot) {
        while (m != 0ull) {
            const uint32_t s = base_slot + static_cast<uint32_t>(__builtin_ctzll(m));
            m &= (m - 1ull);
            const uint32_t row = g * 16u + within;
            grp_tok_ids[row] = s >> 3;
            grp_out_slots[row] = s;
            grp_weights[row] = s_w[s];
            ++within;
            if (within == 16u) {
                grp_exp_ids[g] = tid;
                grp_counts[g] = 16u;
                within = 0u;
                ++g;
            }
        }
    };
    emit_mask(m0, 0u);
    emit_mask(m1, 64u);
    if (n_slots > 128u) {
        emit_mask(m2, 128u);
        emit_mask(m3, 192u);
    }
    if (within != 0u) {
        grp_exp_ids[g] = tid;
        grp_counts[g] = within;
    }
}
