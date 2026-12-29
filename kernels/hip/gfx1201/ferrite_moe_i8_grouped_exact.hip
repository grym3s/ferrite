#include "ferrite_common.h"

// Zero-spill exact AffineI8Bf16 grouped MoE kernels for AMD RDNA 4 (gfx1201).
//
// Enables UD3.5-style per-layer mixed-precision MoE inside Ferrite: sensitive
// boundary layers (e.g. L00/L01/L39) can promote `ffn_down_exps` and/or
// `ffn_gate_up_exps` from 4-bit TrellisU4 to rotated 8-bit `AffineI8Bf16`
// (`codes=i8`, `scale=bf16` per 128-K group, `transform=fwht128`) while all
// remaining layers stay on the fast 4-bit TrellisU4 path.
//
// Activation contract (zero re-quantization vs TrellisU4 layers):
//   - Gate/Up reads the exact same FWHT-128 rotated `x_i8` + `x_scales` and
//     writes `SiLU(gate) * up` into `moe_mid_bf16` (`F32` when
//     `FERRITE_W50_MID_F32` is true, matching `ferrite_moe_mid_fwht128_quant_i8`).
//   - Down reads the exact same FWHT-128 rotated `mid_i8` + `mid_scales` and
//     writes router-weighted per-slot outputs into `moe_slot_f32` (`F32` or
//     `BF16` depending on the active HC writer route).
//
// Zero-spill contract: no stack-indexed arrays, `#pragma unroll 1` on outer
// K/plane loops, and `ferrite_block_y()` masking on all 2D launches.

static constexpr uint32_t FERRITE_I8MOE_PITCH_X = 128u + 8u; // 136 B, bank-conflict-free

template <uint32_t M_GRP>
__device__ __forceinline__ void ferrite_moe_i8_gate_up_body(
    const int8_t* __restrict__ x_i8,             // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,          // [T, k_dim / 128]
    const int8_t* __restrict__ codes,            // expert-strided [2*inter_dim, k_dim] i8
    const uint16_t* __restrict__ w_scales_bf16,  // expert-strided [2*inter_dim, k_dim / 128] bf16
    const int32_t* __restrict__ grp_exp_ids,     // [n_groups]
    const uint32_t* __restrict__ grp_counts,     // [n_groups] valid tokens 1..=M_GRP
    const int32_t* __restrict__ grp_tok_ids,     // [n_groups, M_GRP]
    const int32_t* __restrict__ grp_out_slots,   // [n_groups, M_GRP]
    uint16_t* __restrict__ out_bf16,             // [n_slots, inter_dim] (F32 when FERRITE_W50_MID_F32)
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u || k_dim == 0u || inter_dim == 0u) return;

    const uint32_t exp_id =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;

    const uint32_t col = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t col_clamped = min(col, inter_dim - 1u);
    const uint32_t row_g = col_clamped;
    const uint32_t row_u = col_clamped + inter_dim;

    const uint32_t n_kblocks = k_dim >> 7;
    const uint64_t exp_off = static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const int8_t* const w_exp = codes + exp_off;
    const uint16_t* const ws_exp = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(w_scales_bf16) + exp_off);

    const uint32_t srow = threadIdx.x >> 3;         // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u; // 0..112
    const uint32_t gbase = group * M_GRP;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16u * FERRITE_I8MOE_PITCH_X];
    __shared__ float s_xsc[16u];

    #pragma unroll 1
    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += 16u) {
        const uint32_t m_chunk = min(16u, m_cnt - m0);
        const uint32_t sm = min(srow, m_chunk - 1u);
        const int32_t tok_m = grp_tok_ids[gbase + m0 + sm];
        const int8_t* const x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

        ferrite_w38_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
            *reinterpret_cast<uint4*>(s_x + srow * FERRITE_I8MOE_PITCH_X + scol) = xv;
            if (threadIdx.x < 16u) {
                const int32_t tok_s = grp_tok_ids[gbase + m0 + min(threadIdx.x, m_chunk - 1u)];
                s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * n_kblocks + kb];
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t plane = 0u; plane < 2u; ++plane) {
                const uint32_t row = (plane == 0u) ? row_g : row_u;
                const int8_t* const w_row =
                    w_exp + static_cast<uint64_t>(row) * k_dim + kb * 128u + h * 8u;
                const float wsc =
                    ferrite_bf16_to_f32(ws_exp[static_cast<uint64_t>(row) * n_kblocks + kb]);

                ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll 2
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                        s_x + c * FERRITE_I8MOE_PITCH_X + ks * 16u + h * 8u);
                    const ferrite_w38_i2v b_frag =
                        *reinterpret_cast<const ferrite_w38_i2v*>(w_row + ks * 16u);
                    raw = ferrite_w38_i8_step(a_frag, b_frag, raw);
                }

                if (plane == 0u) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc_g[j] = fmaf(static_cast<float>(raw[j]), wsc * s_xsc[h * 8u + j], acc_g[j]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc_u[j] = fmaf(static_cast<float>(raw[j]), wsc * s_xsc[h * 8u + j], acc_u[j]);
                    }
                }
            }
            __syncthreads();
        }

        if (col < inter_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                if (row_j < m_chunk) {
                    const int32_t out_slot = grp_out_slots[gbase + m0 + row_j];
                    const float g = acc_g[j];
                    const float v = (g / (1.0f + __expf(-g))) * acc_u[j];
                    const uint64_t dst_idx = static_cast<uint64_t>(out_slot) * inter_dim + col;
                    if (FERRITE_W50_MID_F32) {
                        reinterpret_cast<float*>(out_bf16)[dst_idx] = v;
                    } else {
                        out_bf16[dst_idx] = ferrite_f32_to_bf16(v);
                    }
                }
            }
        }
    }
}

template <uint32_t M_GRP, bool OUT_BF16>
__device__ __forceinline__ void ferrite_moe_i8_down_body(
    const int8_t* __restrict__ mid_i8,           // [n_slots, inter_dim] rotated i8
    const float* __restrict__ mid_scales,        // [n_slots, inter_dim / 128]
    const int8_t* __restrict__ codes,            // expert-strided [hidden_dim, inter_dim] i8
    const uint16_t* __restrict__ w_scales_bf16,  // expert-strided [hidden_dim, inter_dim / 128] bf16
    const int32_t* __restrict__ grp_exp_ids,     // [n_groups]
    const uint32_t* __restrict__ grp_counts,     // [n_groups] valid slots 1..=M_GRP
    const int32_t* __restrict__ grp_in_slots,    // [n_groups, M_GRP]
    const float* __restrict__ grp_weights,       // [n_groups, M_GRP]
    void* __restrict__ out_slot,                 // [n_slots, hidden_dim] f32 or bf16
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u || hidden_dim == 0u || inter_dim == 0u) return;

    const uint32_t exp_id =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;

    const uint32_t row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t row_clamped = min(row, hidden_dim - 1u);

    const uint32_t n_kblocks = inter_dim >> 7;
    const uint64_t exp_off = static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const int8_t* const w_exp = codes + exp_off;
    const uint16_t* const ws_exp = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(w_scales_bf16) + exp_off);

    const uint32_t srow = threadIdx.x >> 3;         // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u; // 0..112
    const uint32_t gbase = group * M_GRP;

    __shared__ __attribute__((aligned(16))) int8_t s_mid[16u * FERRITE_I8MOE_PITCH_X];
    __shared__ float s_msc[16u];

    #pragma unroll 1
    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += 16u) {
        const uint32_t m_chunk = min(16u, m_cnt - m0);
        const uint32_t sm = min(srow, m_chunk - 1u);
        const int32_t slot_m = grp_in_slots[gbase + m0 + sm];
        const int8_t* const m_src = mid_i8 + static_cast<uint64_t>(slot_m) * inter_dim + scol;

        ferrite_w38_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
            const uint4 mv = *reinterpret_cast<const uint4*>(m_src + kb * 128u);
            *reinterpret_cast<uint4*>(s_mid + srow * FERRITE_I8MOE_PITCH_X + scol) = mv;
            if (threadIdx.x < 16u) {
                const int32_t slot_s = grp_in_slots[gbase + m0 + min(threadIdx.x, m_chunk - 1u)];
                s_msc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * n_kblocks + kb];
            }
            __syncthreads();

            const int8_t* const w_row =
                w_exp + static_cast<uint64_t>(row_clamped) * inter_dim + kb * 128u + h * 8u;
            const float wsc =
                ferrite_bf16_to_f32(ws_exp[static_cast<uint64_t>(row_clamped) * n_kblocks + kb]);

            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    s_mid + c * FERRITE_I8MOE_PITCH_X + ks * 16u + h * 8u);
                const ferrite_w38_i2v b_frag =
                    *reinterpret_cast<const ferrite_w38_i2v*>(w_row + ks * 16u);
                raw = ferrite_w38_i8_step(a_frag, b_frag, raw);
            }

            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(static_cast<float>(raw[j]), wsc * s_msc[h * 8u + j], acc[j]);
            }
            __syncthreads();
        }

        if (row < hidden_dim) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                if (row_j < m_chunk) {
                    const int32_t out_s = grp_in_slots[gbase + m0 + row_j];
                    const float wt = grp_weights[gbase + m0 + row_j];
                    const float val = acc[j] * wt;
                    const uint64_t dst_idx = static_cast<uint64_t>(out_s) * hidden_dim + row;
                    if (OUT_BF16) {
                        reinterpret_cast<uint16_t*>(out_slot)[dst_idx] = ferrite_f32_to_bf16(val);
                    } else {
                        reinterpret_cast<float*>(out_slot)[dst_idx] = val;
                    }
                }
            }
        }
    }
}

// ---- Exported AffineI8Bf16 grouped MoE gate_up entry points (12 args) ----

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_gate_up_grouped_m16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_gate_up_body<16u>(
        x_i8, x_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_bf16, k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_gate_up_grouped_m64(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_gate_up_body<64u>(
        x_i8, x_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_bf16, k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_gate_up_grouped_m128(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_gate_up_body<128u>(
        x_i8, x_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_bf16, k_dim, inter_dim, exp_stride_bytes);
}

// ---- Exported AffineI8Bf16 grouped MoE down entry points (12 args) ----

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_down_grouped_m16_f32(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_down_body<16u, false>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_down_grouped_m64_f32(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_down_body<64u, false>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_down_grouped_m128_f32(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_down_body<128u, false>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_down_grouped_m64_bf16(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_down_body<64u, true>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_i8_down_grouped_m128_bf16(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ w_scales_bf16,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_moe_i8_down_body<128u, true>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}
