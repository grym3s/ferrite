#include "ferrite_common.h"

// Zero-spill high-throughput exact AffineI8Bf16 grouped MoE kernels for AMD RDNA 4 (gfx1201).
//
// Enables UD3.5-style per-layer mixed-precision MoE inside Ferrite: sensitive
// layers can promote `ffn_down_exps` and/or `ffn_gate_up_exps` from 4-bit
// TrellisU4 to rotated 8-bit `AffineI8Bf16` (`codes=i8`, `scale=bf16` per
// 128-K group, `transform=fwht128`) while remaining layers stay on TrellisU4.
//
// Performance architecture (v2):
//   - `ferrite_i8moe_lds_barrier()` (LDS-only barrier; zero L0/L1 global cache
//     invalidation on gfx1201).
//   - Active-row guarded LDS staging (`srow < m_chunk`) so low-T decode groups
//     (`m_cnt = 1..2`) skip redundant global activation fetches.
//   - Weight-reuse register tiling: `NT=2` (32 tokens/pass) on `gate_up` m64/m128
//     and `NT=4` (64 slots/pass) on `down` m64/m128 — cutting VRAM weight traffic
//     2x–4x vs single-tile passes and outperforming 4-bit TrellisU4 on prefill.
//   - Nontemporal output stores (`TH_STORE_NT`) on `m128_bf16` to avoid L2/MALL
//     thrash at wide prefill (`T >= 1024`).
//
// Zero-spill contract: no stack-indexed arrays, `#pragma unroll 1` on outer
// K/tile loops, and `ferrite_block_y()` masking on all 2D launches.

static constexpr uint32_t FERRITE_I8MOE_PITCH_X = 128u + 8u; // 136 B, bank-conflict-free

__device__ __forceinline__ void ferrite_i8moe_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ============================================================================
// Gate/Up Grouped AffineI8Bf16 Kernel Body
// ============================================================================

template <uint32_t M_GRP, uint32_t NT>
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
    static_assert(NT == 1u || NT == 2u, "gate_up supports NT=1 or NT=2");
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
    constexpr uint32_t kStepM = NT * 16u;
    constexpr uint32_t kTileBytes = 16u * FERRITE_I8MOE_PITCH_X;

    __shared__ __attribute__((aligned(16))) int8_t s_x[kStepM * FERRITE_I8MOE_PITCH_X];
    __shared__ float s_xsc[kStepM];

    #pragma unroll 1
    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kStepM) {
        const uint32_t m_chunk = min(kStepM, m_cnt - m0);
        const bool has_t1 = (NT == 2u) && (m_chunk > 16u);
        const bool load_r0 = (srow < m_chunk);
        const int32_t tok_m0 = load_r0 ? grp_tok_ids[gbase + m0 + srow] : 0;
        const int8_t* const x_src0 = x_i8 + static_cast<uint64_t>(tok_m0) * k_dim + scol;
        const bool load_r1 = has_t1 && (16u + srow < m_chunk);
        const int32_t tok_m1 = load_r1 ? grp_tok_ids[gbase + m0 + 16u + srow] : 0;
        const int8_t* const x_src1 = x_i8 + static_cast<uint64_t>(tok_m1) * k_dim + scol;

        ferrite_w38_f32v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
            const uint32_t k_off = kb * 128u;
            if (load_r0) {
                *reinterpret_cast<uint4*>(s_x + srow * FERRITE_I8MOE_PITCH_X + scol) =
                    *reinterpret_cast<const uint4*>(x_src0 + k_off);
            }
            if constexpr (NT == 2u) {
                if (load_r1) {
                    *reinterpret_cast<uint4*>(s_x + kTileBytes + srow * FERRITE_I8MOE_PITCH_X + scol) =
                        *reinterpret_cast<const uint4*>(x_src1 + k_off);
                }
            }
            if (threadIdx.x < m_chunk) {
                const int32_t tok_s = grp_tok_ids[gbase + m0 + threadIdx.x];
                s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * n_kblocks + kb];
            }
            ferrite_i8moe_lds_barrier();

            const int8_t* const sx0 = s_x + c * FERRITE_I8MOE_PITCH_X + h * 8u;
            const int8_t* const sx1 = sx0 + kTileBytes;

            #pragma unroll 1
            for (uint32_t plane = 0u; plane < 2u; ++plane) {
                const uint32_t row = (plane == 0u) ? row_g : row_u;
                const int8_t* const w_row =
                    w_exp + static_cast<uint64_t>(row) * k_dim + k_off + h * 8u;
                const float wsc =
                    ferrite_bf16_to_f32(ws_exp[static_cast<uint64_t>(row) * n_kblocks + kb]);

                ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
                ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t ks_off = ks * 16u;
                    const ferrite_w38_i2v b_frag =
                        *reinterpret_cast<const ferrite_w38_i2v*>(w_row + ks_off);
                    const ferrite_w38_i2v a0 =
                        *reinterpret_cast<const ferrite_w38_i2v*>(sx0 + ks_off);
                    raw0 = ferrite_w38_i8_step(a0, b_frag, raw0);
                    if constexpr (NT == 2u) {
                        if (has_t1) {
                            const ferrite_w38_i2v a1 =
                                *reinterpret_cast<const ferrite_w38_i2v*>(sx1 + ks_off);
                            raw1 = ferrite_w38_i8_step(a1, b_frag, raw1);
                        }
                    }
                }

                if (plane == 0u) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (h * 8u + j < m_chunk) {
                            acc_g0[j] = fmaf(static_cast<float>(raw0[j]), wsc * s_xsc[h * 8u + j], acc_g0[j]);
                        }
                    }
                    if constexpr (NT == 2u) {
                        if (has_t1) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                if (16u + h * 8u + j < m_chunk) {
                                    acc_g1[j] = fmaf(static_cast<float>(raw1[j]), wsc * s_xsc[16u + h * 8u + j], acc_g1[j]);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (h * 8u + j < m_chunk) {
                            acc_u0[j] = fmaf(static_cast<float>(raw0[j]), wsc * s_xsc[h * 8u + j], acc_u0[j]);
                        }
                    }
                    if constexpr (NT == 2u) {
                        if (has_t1) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                if (16u + h * 8u + j < m_chunk) {
                                    acc_u1[j] = fmaf(static_cast<float>(raw1[j]), wsc * s_xsc[16u + h * 8u + j], acc_u1[j]);
                                }
                            }
                        }
                    }
                }
            }
            ferrite_i8moe_lds_barrier();
        }

        if (col < inter_dim) {
            auto store_gu_tile = [&](uint32_t t_off, const ferrite_w38_f32v& ag, const ferrite_w38_f32v& au) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = t_off + h * 8u + j;
                    if (row_j < m_chunk) {
                        const int32_t out_slot = grp_out_slots[gbase + m0 + row_j];
                        const float g = ag[j];
                        const float v = (g / (1.0f + __expf(-g))) * au[j];
                        const uint64_t dst_idx = static_cast<uint64_t>(out_slot) * inter_dim + col;
                        if (FERRITE_W50_MID_F32) {
                            reinterpret_cast<float*>(out_bf16)[dst_idx] = v;
                        } else {
                            out_bf16[dst_idx] = ferrite_f32_to_bf16(v);
                        }
                    }
                }
            };
            store_gu_tile(0u, acc_g0, acc_u0);
            if constexpr (NT == 2u) {
                if (has_t1) store_gu_tile(16u, acc_g1, acc_u1);
            }
        }
    }
}

// ============================================================================
// Down Grouped AffineI8Bf16 Kernel Body
// ============================================================================

template <uint32_t M_GRP, uint32_t NT, bool OUT_BF16, bool NONTEMPORAL_OUT>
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
    static_assert(NT == 1u || NT == 4u, "down supports NT=1 or NT=4");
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
    constexpr uint32_t kStepM = NT * 16u;
    constexpr uint32_t kTileBytes = 16u * FERRITE_I8MOE_PITCH_X;

    __shared__ __attribute__((aligned(16))) int8_t s_mid[kStepM * FERRITE_I8MOE_PITCH_X];
    __shared__ float s_msc[kStepM];

    auto write_val = [&](uint64_t dst_idx, float val) {
        if constexpr (OUT_BF16) {
            uint16_t bf = ferrite_f32_to_bf16(val);
            uint16_t* dst = reinterpret_cast<uint16_t*>(out_slot) + dst_idx;
            if constexpr (NONTEMPORAL_OUT) {
                __builtin_nontemporal_store(bf, dst);
            } else {
                *dst = bf;
            }
        } else {
            reinterpret_cast<float*>(out_slot)[dst_idx] = val;
        }
    };

    #pragma unroll 1
    for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kStepM) {
        const uint32_t m_chunk = min(kStepM, m_cnt - m0);
        const bool has_t1 = (NT == 4u) && (m_chunk > 16u);
        const bool has_t2 = (NT == 4u) && (m_chunk > 32u);
        const bool has_t3 = (NT == 4u) && (m_chunk > 48u);

        const bool load_r0 = (srow < m_chunk);
        const int32_t slot_m0 = load_r0 ? grp_in_slots[gbase + m0 + srow] : 0;
        const int8_t* const m_src0 = mid_i8 + static_cast<uint64_t>(slot_m0) * inter_dim + scol;
        const bool load_r1 = has_t1 && (16u + srow < m_chunk);
        const int32_t slot_m1 = load_r1 ? grp_in_slots[gbase + m0 + 16u + srow] : 0;
        const int8_t* const m_src1 = mid_i8 + static_cast<uint64_t>(slot_m1) * inter_dim + scol;
        const bool load_r2 = has_t2 && (32u + srow < m_chunk);
        const int32_t slot_m2 = load_r2 ? grp_in_slots[gbase + m0 + 32u + srow] : 0;
        const int8_t* const m_src2 = mid_i8 + static_cast<uint64_t>(slot_m2) * inter_dim + scol;
        const bool load_r3 = has_t3 && (48u + srow < m_chunk);
        const int32_t slot_m3 = load_r3 ? grp_in_slots[gbase + m0 + 48u + srow] : 0;
        const int8_t* const m_src3 = mid_i8 + static_cast<uint64_t>(slot_m3) * inter_dim + scol;

        ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w38_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
            const uint32_t k_off = kb * 128u;
            if (load_r0) {
                *reinterpret_cast<uint4*>(s_mid + srow * FERRITE_I8MOE_PITCH_X + scol) =
                    *reinterpret_cast<const uint4*>(m_src0 + k_off);
            }
            if constexpr (NT == 4u) {
                if (load_r1) {
                    *reinterpret_cast<uint4*>(s_mid + 1u * kTileBytes + srow * FERRITE_I8MOE_PITCH_X + scol) =
                        *reinterpret_cast<const uint4*>(m_src1 + k_off);
                }
                if (load_r2) {
                    *reinterpret_cast<uint4*>(s_mid + 2u * kTileBytes + srow * FERRITE_I8MOE_PITCH_X + scol) =
                        *reinterpret_cast<const uint4*>(m_src2 + k_off);
                }
                if (load_r3) {
                    *reinterpret_cast<uint4*>(s_mid + 3u * kTileBytes + srow * FERRITE_I8MOE_PITCH_X + scol) =
                        *reinterpret_cast<const uint4*>(m_src3 + k_off);
                }
            }
            if (threadIdx.x < m_chunk) {
                const int32_t slot_s = grp_in_slots[gbase + m0 + threadIdx.x];
                s_msc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * n_kblocks + kb];
            }
            ferrite_i8moe_lds_barrier();

            const int8_t* const w_row =
                w_exp + static_cast<uint64_t>(row_clamped) * inter_dim + k_off + h * 8u;
            const float wsc =
                ferrite_bf16_to_f32(ws_exp[static_cast<uint64_t>(row_clamped) * n_kblocks + kb]);
            const int8_t* const sm0 = s_mid + c * FERRITE_I8MOE_PITCH_X + h * 8u;

            ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw2 = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw3 = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t ks_off = ks * 16u;
                const ferrite_w38_i2v b_frag =
                    *reinterpret_cast<const ferrite_w38_i2v*>(w_row + ks_off);
                const ferrite_w38_i2v a0 =
                    *reinterpret_cast<const ferrite_w38_i2v*>(sm0 + ks_off);
                raw0 = ferrite_w38_i8_step(a0, b_frag, raw0);
                if constexpr (NT == 4u) {
                    if (has_t1) {
                        const ferrite_w38_i2v a1 =
                            *reinterpret_cast<const ferrite_w38_i2v*>(sm0 + 1u * kTileBytes + ks_off);
                        raw1 = ferrite_w38_i8_step(a1, b_frag, raw1);
                    }
                    if (has_t2) {
                        const ferrite_w38_i2v a2 =
                            *reinterpret_cast<const ferrite_w38_i2v*>(sm0 + 2u * kTileBytes + ks_off);
                        raw2 = ferrite_w38_i8_step(a2, b_frag, raw2);
                    }
                    if (has_t3) {
                        const ferrite_w38_i2v a3 =
                            *reinterpret_cast<const ferrite_w38_i2v*>(sm0 + 3u * kTileBytes + ks_off);
                        raw3 = ferrite_w38_i8_step(a3, b_frag, raw3);
                    }
                }
            }

            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (h * 8u + j < m_chunk) {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), wsc * s_msc[h * 8u + j], acc0[j]);
                }
            }
            if constexpr (NT == 4u) {
                if (has_t1) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (16u + h * 8u + j < m_chunk) {
                            acc1[j] = fmaf(static_cast<float>(raw1[j]), wsc * s_msc[16u + h * 8u + j], acc1[j]);
                        }
                    }
                }
                if (has_t2) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (32u + h * 8u + j < m_chunk) {
                            acc2[j] = fmaf(static_cast<float>(raw2[j]), wsc * s_msc[32u + h * 8u + j], acc2[j]);
                        }
                    }
                }
                if (has_t3) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (48u + h * 8u + j < m_chunk) {
                            acc3[j] = fmaf(static_cast<float>(raw3[j]), wsc * s_msc[48u + h * 8u + j], acc3[j]);
                        }
                    }
                }
            }
            ferrite_i8moe_lds_barrier();
        }

        if (row < hidden_dim) {
            auto store_dn_tile = [&](uint32_t t_off, const ferrite_w38_f32v& a) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = t_off + h * 8u + j;
                    if (row_j < m_chunk) {
                        const int32_t out_s = grp_in_slots[gbase + m0 + row_j];
                        const float wt = grp_weights[gbase + m0 + row_j];
                        write_val(static_cast<uint64_t>(out_s) * hidden_dim + row, a[j] * wt);
                    }
                }
            };
            store_dn_tile(0u, acc0);
            if constexpr (NT == 4u) {
                if (has_t1) store_dn_tile(16u, acc1);
                if (has_t2) store_dn_tile(32u, acc2);
                if (has_t3) store_dn_tile(48u, acc3);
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
    ferrite_moe_i8_gate_up_body<16u, 1u>(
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
    ferrite_moe_i8_gate_up_body<64u, 2u>(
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
    ferrite_moe_i8_gate_up_body<128u, 2u>(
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
    ferrite_moe_i8_down_body<16u, 1u, false, false>(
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
    ferrite_moe_i8_down_body<64u, 4u, false, false>(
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
    ferrite_moe_i8_down_body<128u, 4u, false, false>(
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
    ferrite_moe_i8_down_body<64u, 4u, true, false>(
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
    ferrite_moe_i8_down_body<128u, 4u, true, true>(
        mid_i8, mid_scales, codes, w_scales_bf16,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}
