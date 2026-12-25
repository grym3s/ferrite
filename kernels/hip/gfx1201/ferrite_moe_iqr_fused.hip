#include "ferrite_common.h"

// Zero-spill fused MoE `gate_up (TrellisMad) -> SiLU * mul -> FWHT-128 -> int8 + f32 scale`
// Eliminates 40 separate `gated_had_quant_i8g` launches and BF16 `b_egu` HBM round-trips per step!
// Weights are TRUE 4-bit packed trellis bitstreams (8 codes per u32 word, little-endian,
// low nibble first): 4x smaller gate_up VRAM traffic than the old 16-bit state-word planes.
// Each lane reads its 8 weight rows (4 gate + 4 up) as words; a 16-bit shift register per
// row feeds the tail-biting state windows (state of code i = 16-bit window of codes i..i+3,
// wrapping to the row start).
// Grid: (n_128_blocks = moe_inter / 128, n_active_slots = T * top_k), Block: 32 (Wave32).
// Requires k_dim % 8 == 0 (words never straddle rows).
extern "C" __global__ __launch_bounds__(32)
void ferrite_moe_iqr_gate_up_silu_had_i8(
    const int8_t* __restrict__ x_i8,          // [T, K] FWHT-128 rotated int8 activations
    const float* __restrict__ x_scales,       // [T, K/128]
    const uint32_t* __restrict__ trellis_gate_u4, // [n_exp, inter, K/8] packed 4-bit trellis bitstream words
    const uint32_t* __restrict__ trellis_up_u4,   // [n_exp, inter, K/8] packed 4-bit trellis bitstream words
    const float* __restrict__ row_scale_gate, // [n_exp, inter]
    const float* __restrict__ row_scale_up,   // [n_exp, inter]
    const int32_t* __restrict__ slot_exp_ids, // [T * top_k]
    const uint32_t* __restrict__ slot_tok_ids,// [T * top_k]
    int8_t* __restrict__ out_i8,              // [T * top_k, inter]
    float* __restrict__ out_scales,           // [T * top_k, inter / 128]
    uint32_t k_dim,
    uint32_t inter_dim
) {
    const uint32_t grp128 = blockIdx.x;
    const uint32_t slot = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs) — see ferrite_wmma_fp8_gemm.hip.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const uint32_t tok_id = __builtin_amdgcn_readfirstlane(slot_tok_ids[slot]);
    const uint32_t out_base = grp128 * 128u + lane * 4u;

    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok_id) * k_dim;
    const float* xs_row = x_scales + static_cast<uint64_t>(tok_id) * (k_dim / 128u);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    const uint32_t words_per_row = k_dim >> 3;
    const uint64_t exp_stride = static_cast<uint64_t>(inter_dim) * words_per_row;
    const uint32_t* wg_base = trellis_gate_u4 + exp_id * exp_stride;
    const uint32_t* wu_base = trellis_up_u4 + exp_id * exp_stride;

    for (uint32_t kb = 0; kb < k_dim; kb += 128u) {
        const float xsc = xs_row[kb >> 7];
        int acc_g0 = 0, acc_g1 = 0, acc_g2 = 0, acc_g3 = 0;
        int acc_u0 = 0, acc_u1 = 0, acc_u2 = 0, acc_u3 = 0;

        // Tail-biting warm-up: seed each row's register from the word BEFORE this
        // block (row's last word for block 0): (P >> 16) & 0xFFF0 = [0, c_{e-3},
        // c_{e-2}, c_{e-1}] where e = kb is the block's first code, so feeding
        // code e completes the wrapping window [e-3, e-2, e-1, e] == state_{e-3}
        // (tail-biting, mod k_dim).
        const uint32_t last = words_per_row - 1u;
        const uint32_t seed_w = kb == 0u ? last : (kb >> 3) - 1u;
        const uint32_t wbase = kb >> 3;
        const uint32_t row0 = out_base * words_per_row;

        // Pass 1 (gate, 4 rows): keeps live VGPRs well below 64 with 0 spills.
        {
            uint32_t st0 = (wg_base[row0 + 0u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st1 = (wg_base[row0 + 1u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st2 = (wg_base[row0 + 2u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st3 = (wg_base[row0 + 3u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            #pragma unroll 1
            for (uint32_t w = 0; w < 16u; ++w) {
                const uint32_t w0 = wg_base[row0 + 0u * words_per_row + wbase + w];
                const uint32_t w1 = wg_base[row0 + 1u * words_per_row + wbase + w];
                const uint32_t w2 = wg_base[row0 + 2u * words_per_row + wbase + w];
                const uint32_t w3 = wg_base[row0 + 3u * words_per_row + wbase + w];
                #pragma unroll 1
                for (uint32_t n = 0; n < 8u; ++n) {
                    const uint32_t sh = n << 2;
                    const uint32_t xi = kb + w * 8u + n;
                    const uint32_t xk = xi >= 3u ? xi - 3u : xi + k_dim - 3u;
                    const int xv = static_cast<int>(x_row[xk]);
                    st0 = ((st0 >> 4) | (((w0 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_g0 += xv * ferrite_trellis_mad_q(st0, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st1 = ((st1 >> 4) | (((w1 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_g1 += xv * ferrite_trellis_mad_q(st1, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st2 = ((st2 >> 4) | (((w2 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_g2 += xv * ferrite_trellis_mad_q(st2, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st3 = ((st3 >> 4) | (((w3 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_g3 += xv * ferrite_trellis_mad_q(st3, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                }
            }
        }
        // Pass 2 (up, 4 rows): reuses the same VGPR slots.
        {
            uint32_t st0 = (wu_base[row0 + 0u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st1 = (wu_base[row0 + 1u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st2 = (wu_base[row0 + 2u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            uint32_t st3 = (wu_base[row0 + 3u * words_per_row + seed_w] >> 16) & 0xFFF0u;
            #pragma unroll 1
            for (uint32_t w = 0; w < 16u; ++w) {
                const uint32_t w0 = wu_base[row0 + 0u * words_per_row + wbase + w];
                const uint32_t w1 = wu_base[row0 + 1u * words_per_row + wbase + w];
                const uint32_t w2 = wu_base[row0 + 2u * words_per_row + wbase + w];
                const uint32_t w3 = wu_base[row0 + 3u * words_per_row + wbase + w];
                #pragma unroll 1
                for (uint32_t n = 0; n < 8u; ++n) {
                    const uint32_t sh = n << 2;
                    const uint32_t xi = kb + w * 8u + n;
                    const uint32_t xk = xi >= 3u ? xi - 3u : xi + k_dim - 3u;
                    const int xv = static_cast<int>(x_row[xk]);
                    st0 = ((st0 >> 4) | (((w0 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_u0 += xv * ferrite_trellis_mad_q(st0, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st1 = ((st1 >> 4) | (((w1 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_u1 += xv * ferrite_trellis_mad_q(st1, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st2 = ((st2 >> 4) | (((w2 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_u2 += xv * ferrite_trellis_mad_q(st2, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                    st3 = ((st3 >> 4) | (((w3 >> sh) & 0xFu) << 12)) & 0xFFFFu;
                    acc_u3 += xv * ferrite_trellis_mad_q(st3, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                }
            }
        }
        g0 = fmaf(static_cast<float>(acc_g0), xsc, g0);
        g1 = fmaf(static_cast<float>(acc_g1), xsc, g1);
        g2 = fmaf(static_cast<float>(acc_g2), xsc, g2);
        g3 = fmaf(static_cast<float>(acc_g3), xsc, g3);

        u0 = fmaf(static_cast<float>(acc_u0), xsc, u0);
        u1 = fmaf(static_cast<float>(acc_u1), xsc, u1);
        u2 = fmaf(static_cast<float>(acc_u2), xsc, u2);
        u3 = fmaf(static_cast<float>(acc_u3), xsc, u3);
    }

    const uint64_t rbase = static_cast<uint64_t>(exp_id) * inter_dim + out_base;
    g0 *= row_scale_gate[rbase + 0u]; u0 *= row_scale_up[rbase + 0u];
    g1 *= row_scale_gate[rbase + 1u]; u1 *= row_scale_up[rbase + 1u];
    g2 *= row_scale_gate[rbase + 2u]; u2 *= row_scale_up[rbase + 2u];
    g3 *= row_scale_gate[rbase + 3u]; u3 *= row_scale_up[rbase + 3u];

    // Fused SwiGLU: SiLU(gate) * up
    float v0 = (g0 / (1.0f + __expf(-g0))) * u0;
    float v1 = (g1 / (1.0f + __expf(-g1))) * u1;
    float v2 = (g2 / (1.0f + __expf(-g2))) * u2;
    float v3 = (g3 / (1.0f + __expf(-g3))) * u3;

    // Fused register-only FWHT-128 + symmetric int8 quantization (0 LDS, 0 extra launch!).
    ferrite_fwht128_wave32(v0, v1, v2, v3);
    const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float scale = fmaxf(amax, 1e-12f) / 127.0f;
    const float inv_s = 127.0f / fmaxf(amax, 1e-12f);

    const uint64_t dst_off = static_cast<uint64_t>(slot) * inter_dim + out_base;
    out_i8[dst_off + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
    out_i8[dst_off + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
    out_i8[dst_off + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
    out_i8[dst_off + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
    if (lane == 0u) {
        out_scales[static_cast<uint64_t>(slot) * (inter_dim / 128u) + grp128] = scale;
    }
}

// Zero-spill `w4nl64a8h` MoE down projection consuming the fused int8 + f32 scale output.
extern "C" __global__ __launch_bounds__(32)
void ferrite_moe_w4nl_down_i8(
    const int8_t* __restrict__ mid_i8,        // [T * top_k, inter]
    const float* __restrict__ mid_scales,     // [T * top_k, inter / 128]
    const uint8_t* __restrict__ w4_codes,     // [n_exp, hidden, inter / 2] packed u4 nibbles
    const uint8_t* __restrict__ w4_e4m3_sc,   // [n_exp, hidden, inter / 64] fp8_e4m3 scales
    const int32_t* __restrict__ slot_exp_ids, // [T * top_k]
    const float* __restrict__ slot_weights,   // [T * top_k]
    const uint32_t* __restrict__ slot_tok_ids,// [T * top_k]
    float* __restrict__ out_accum_f32,        // [T, hidden]
    uint32_t hidden_dim,
    uint32_t inter_dim
) {
    const uint32_t row = blockIdx.x * 32u + (threadIdx.x & 31u);
    const uint32_t slot = ferrite_block_y();
    if (row >= hidden_dim) return;

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs) — see ferrite_wmma_fp8_gemm.hip.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const uint32_t tok_id = __builtin_amdgcn_readfirstlane(slot_tok_ids[slot]);
    const float rw = ferrite_readfirstlane_f32(slot_weights[slot]);

    const int8_t* x = mid_i8 + static_cast<uint64_t>(slot) * inter_dim;
    const float* xs = mid_scales + static_cast<uint64_t>(slot) * (inter_dim / 128u);
    const uint8_t* wc = w4_codes + (static_cast<uint64_t>(exp_id) * hidden_dim + row) * (inter_dim / 2u);
    const uint8_t* ws = w4_e4m3_sc + (static_cast<uint64_t>(exp_id) * hidden_dim + row) * (inter_dim / 64u);

    float sum = 0.0f;
    for (uint32_t g64 = 0; g64 < inter_dim / 64u; ++g64) {
        const float wsc = __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(ws[g64]), 0) * FERRITE_W4NL_SCALE2;
        const float comb_sc = wsc * xs[g64 >> 1];
        float psum = 0.0f;
        const uint32_t k0 = g64 * 64u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint8_t packed = wc[(k0 >> 1) + j];
            const float w_lo = ferrite_w4nl_code_to_f32(packed & 0x0Fu);
            const float w_hi = ferrite_w4nl_code_to_f32((packed >> 4) & 0x0Fu);
            psum = fmaf(w_lo, static_cast<float>(x[k0 + j * 2u]), psum);
            psum = fmaf(w_hi, static_cast<float>(x[k0 + j * 2u + 1u]), psum);
        }
        sum = fmaf(psum, comb_sc, sum);
    }
    atomicAdd(&out_accum_f32[static_cast<uint64_t>(tok_id) * hidden_dim + row], sum * rw);
}
