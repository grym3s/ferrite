#include "ferrite_common.h"

// Wave 26A — zero-spill GPU Layer-1 PLE kernels for the live R9700 run.
//
// The CPU `PleExact::step` (crates/ferrite-runtime/src/ple_exact.rs, verified
// 100% against libref/ref_ple.cpp) spent ~21 ms/tok on the [8192, 2048]
// ple_key and [2048, 2048] ple_value f64 matmuls even though BOTH planes are
// already VRAM-resident in the `.rad` upload plan. Only the 19.07 GiB
// blk.1.ple_ngram table stays CPU-mmap: the CPU gathers the 4 KiB [T, 2048]
// BF16 row `e` (< 20 us) and this bundle does everything else on-GPU:
//   ferrite_ple_fwht_quant_i8      register-only FWHT-128 + symmetric per-128 i8
//       quantize of `e`, so the EXISTING ferrite_dense_i8_proj_bf16 computes
//       k_bf16[T, 8192] = ple_key @ e and v_bf16[T, 2048] = ple_value @ e
//       (the stored weight scales already carry the FWHT 1/128 — see
//       PleExact::dequant_projected: (H e).(H c) = 128 e·c).
//   ferrite_ple_ngram_gather_bf16  device twin of PleExact::gather for an
//       already-uploaded table (the live path gathers on CPU and uploads).
//   ferrite_ple_gate_bf16          exact twin of the ple_exact.rs gate stage:
//       grouped RMSNorm(k)/RMSNorm(q) with gain 1+w (eps 1e-6), dot /
//       sqrt(2048), signed sqrt, sigmoid -> g[t, s], gv = bf16(g * v),
//       gvn = RMSNorm(gv) with gain 1 + norm_conv.
//   ferrite_ple_conv_inject_bf16   exact twin of the ple_exact.rs dilated causal
//       depthwise conv (width 4, dilation 3) with the persistent 9-slot
//       history [9, 8192] rolling in registers per channel and being written
//       back in place at the end of the call: out = bf16(gv + silu(conv(gvn))),
//       h[t, ch] = bf16(h[t, ch] + out).
// Gate budget (ADR 0003): 0 B private segment, 0 VGPR/SGPR spills, <= 48
// VGPRs, no LDS where a register-only wave32 fits. Grids:
//   ferrite_ple_fwht_quant_i8      (T, 1, 1)         512 threads
//   ferrite_ple_ngram_gather_bf16  (ceil(T*256/256), 1, 1)  256 threads
//   ferrite_ple_gate_bf16          (T, 4, 1)         256 threads
//   ferrite_ple_conv_inject_bf16   (1, 32, 1)        256 threads (all T inside)

#define PLE_HC 4u             // hyper-connection streams
#define PLE_N_EMBD 2048u      // residual width
#define PLE_HN 8192u          // PLE_HC * PLE_N_EMBD (conv channels)
#define PLE_EMBED_DIM 2048u   // ple_embed_dim
#define PLE_HEADS 16u         // ngram heads
#define PLE_HEAD_DIM 128u     // table row width
#define PLE_CONV_WIDTH 4u
#define PLE_DILATION 3u
#define PLE_HIST 9u           // (width - 1) * dilation
#define PLE_EPS 1e-6f
#define PLE_RSQRT_N 0.02209708691207961f // 1 / sqrt(2048.0)

// One wave per 128-column group: register-only FWHT-128 + symmetric per-128
// int8 quantize (identical math to the trunk's ferrite_shexp_i8_gate_up_silu_had
// epilogue: scale = max(amax, 1e-12)/127, RN codes). Block (T, 1, 1) x 512
// threads = 16 waves = the 16 groups of one token row.
extern "C" __global__ __launch_bounds__(512)
void ferrite_ple_fwht_quant_i8(
    const uint16_t* __restrict__ e_bf16, // [T, PLE_EMBED_DIM]
    int8_t* __restrict__ out_i8,         // [T, PLE_EMBED_DIM] rotated i8
    float* __restrict__ out_scales       // [T, PLE_EMBED_DIM / 128]
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t src = (uint64_t)tok * PLE_EMBED_DIM + wave * 128u + lane * 4u;
    const uint4 raw = *reinterpret_cast<const uint4*>(e_bf16 + src);
    float v0 = ferrite_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
    float v1 = ferrite_bf16_to_f32((uint16_t)(raw.x >> 16));
    float v2 = ferrite_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
    float v3 = ferrite_bf16_to_f32((uint16_t)(raw.y >> 16));
    ferrite_fwht128_wave32(v0, v1, v2, v3);
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    const uint64_t dst = (uint64_t)tok * PLE_EMBED_DIM + wave * 128u + lane * 4u;
    out_i8[dst + 0u] = (int8_t)__float2int_rn(v0 * inv_s);
    out_i8[dst + 1u] = (int8_t)__float2int_rn(v1 * inv_s);
    out_i8[dst + 2u] = (int8_t)__float2int_rn(v2 * inv_s);
    out_i8[dst + 3u] = (int8_t)__float2int_rn(v3 * inv_s);
    if (lane == 0u) {
        out_scales[(uint64_t)tok * (PLE_EMBED_DIM / 128u) + wave] = amax_safe / 127.0f;
    }
}

// Device twin of PleExact::gather for an already-uploaded E4M3 table. Each
// thread writes 8 consecutive output columns; because PLE_HEAD_DIM (128) is
// a multiple of 8, its 8 bytes always live inside ONE head row:
// e[t][h*128 + hd + i] = bf16(e4m3(table[head_rows[t][h] % n_rows][hd + i])
//                              * bf16(table_scale)).
extern "C" __global__ __launch_bounds__(256)
void ferrite_ple_ngram_gather_bf16(
    const uint8_t* __restrict__ table,       // [n_rows, PLE_HEAD_DIM] e4m3
    const uint64_t* __restrict__ head_rows,  // [T, PLE_HEADS] hashed rows
    uint16_t* __restrict__ e_bf16,           // [T, PLE_EMBED_DIM]
    uint16_t table_scale_bf16,
    uint64_t n_rows,
    uint32_t t_len
) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = t_len * (PLE_EMBED_DIM / 8u);
    if (tid >= total) return;
    const uint32_t elem = tid * 8u;
    const uint32_t t = elem >> 11;                 // / PLE_EMBED_DIM
    const uint32_t d = elem & (PLE_EMBED_DIM - 1u);
    const uint64_t row = head_rows[(uint64_t)t * PLE_HEADS + (d >> 7)] % n_rows;
    const float scale = ferrite_bf16_to_f32(table_scale_bf16);
    const uint4 codes = *reinterpret_cast<const uint4*>(
        table + row * PLE_HEAD_DIM + (d & 127u));
    const uint8_t* cb = reinterpret_cast<const uint8_t*>(&codes);
    uint32_t packed[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float lo = __builtin_amdgcn_cvt_f32_fp8(cb[2 * i + 0u], 0) * scale;
        const float hi = __builtin_amdgcn_cvt_f32_fp8(cb[2 * i + 1u], 0) * scale;
        packed[i] = (uint32_t)ferrite_f32_to_bf16(lo) |
                    ((uint32_t)ferrite_f32_to_bf16(hi) << 16);
    }
    *reinterpret_cast<uint4*>(e_bf16 + (uint64_t)elem) =
        *reinterpret_cast<const uint4*>(packed);
}

__device__ __forceinline__ float ple_dpp_xor1_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ple_dpp_xor2_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ple_dpp_xor4_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ple_dpp_xor8_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ple_dpp_xor16_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ple_dpp_reduce_sum(float v) {
    v += ple_dpp_xor16_f(v);
    v += ple_dpp_xor8_f(v);
    v += ple_dpp_xor4_f(v);
    v += ple_dpp_xor2_f(v);
    v += ple_dpp_xor1_f(v);
    return v;
}

// Exact GPU twin of the ple_exact.rs gate stage (ple_gate in ref_ple.cpp).
// Block (t, s): one hyper-connection stream row of 2048 columns, 256 threads
// x 8 columns. Wave reductions use register-only gfx1201 DPP; cross-wave
// reductions use a single 16-float LDS buffer (64 B) with 1 ds_read_b32 +
// 3 DPP adds and readfirstlane broadcast.
extern "C" __global__ __launch_bounds__(256)
void ferrite_ple_gate_bf16(
    const uint16_t* __restrict__ k_bf16,     // [T, PLE_HN]  = ple_key @ e
    const uint16_t* __restrict__ q_bf16,     // [T, PLE_HN]  = incoming h
    const uint16_t* __restrict__ v_bf16,     // [T, PLE_N_EMBD] = ple_value @ e
    const uint16_t* __restrict__ norm_key,   // [PLE_HN] bf16 gains
    const uint16_t* __restrict__ norm_query, // [PLE_HN]
    const uint16_t* __restrict__ norm_conv,  // [PLE_HN]
    uint16_t* __restrict__ gv_bf16,          // [T, PLE_HN] out
    uint16_t* __restrict__ gvn_bf16          // [T, PLE_HN] out
) {
    // 32 floats (128 B): [0..7]=ss_k, [8..15]=ss_q, [16..23]=dot, [24..31]=ss_gv.
    // Disjoint slots per reduction phase eliminate cross-wave WAR hazards
    // without extra barriers.
    __shared__ __align__(16) float s_buf[32];
    const uint32_t t = blockIdx.x;
    const uint32_t s = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t row = (uint64_t)t * PLE_HN + s * PLE_N_EMBD + tid * 8u;
    const uint64_t vrow = (uint64_t)t * PLE_N_EMBD + tid * 8u;
    const uint32_t gcol = s * PLE_N_EMBD + tid * 8u;

    const uint4 kraw = *reinterpret_cast<const uint4*>(k_bf16 + row);
    const uint4 qraw = *reinterpret_cast<const uint4*>(q_bf16 + row);
    const uint4 nk_raw = *reinterpret_cast<const uint4*>(norm_key + gcol);
    const uint4 nq_raw = *reinterpret_cast<const uint4*>(norm_query + gcol);
    const uint4 vraw = *reinterpret_cast<const uint4*>(v_bf16 + vrow);
    const uint4 nc_raw = *reinterpret_cast<const uint4*>(norm_conv + gcol);

    float kk[8], qq[8];
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kraw);
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qraw);
    float ss_k = 0.0f, ss_q = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        kk[i] = ferrite_bf16_to_f32(kp[i]);
        qq[i] = ferrite_bf16_to_f32(qp[i]);
        ss_k = fmaf(kk[i], kk[i], ss_k);
        ss_q = fmaf(qq[i], qq[i], ss_q);
    }
    ss_k = ple_dpp_reduce_sum(ss_k);
    ss_q = ple_dpp_reduce_sum(ss_q);
    if (lane == 0u) {
        s_buf[wave] = ss_k;
        s_buf[8u + wave] = ss_q;
    }
    __syncthreads();

    float sv1 = s_buf[lane & 15u];
    sv1 += ple_dpp_xor4_f(sv1);
    sv1 += ple_dpp_xor2_f(sv1);
    sv1 += ple_dpp_xor1_f(sv1);
    const float tot_k = ferrite_readfirstlane_f32(sv1);
    const float tot_q = ferrite_readfirstlane_f32(ple_dpp_xor8_f(sv1));
    const float rk = rsqrtf(tot_k * (1.0f / PLE_N_EMBD) + PLE_EPS);
    const float rq = rsqrtf(tot_q * (1.0f / PLE_N_EMBD) + PLE_EPS);

    const uint16_t* nk = reinterpret_cast<const uint16_t*>(&nk_raw);
    const uint16_t* nq = reinterpret_cast<const uint16_t*>(&nq_raw);
    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float a = ferrite_bf16_to_f32(ferrite_f32_to_bf16(
            kk[i] * rk * (ferrite_bf16_to_f32(nk[i]) + 1.0f)));
        const float b = ferrite_bf16_to_f32(ferrite_f32_to_bf16(
            qq[i] * rq * (ferrite_bf16_to_f32(nq[i]) + 1.0f)));
        dot = fmaf(a, b, dot);
    }
    dot = ple_dpp_reduce_sum(dot);
    if (lane == 0u) s_buf[16u + wave] = dot;
    __syncthreads();

    float sv2 = s_buf[16u + (lane & 7u)];
    sv2 += ple_dpp_xor4_f(sv2);
    sv2 += ple_dpp_xor2_f(sv2);
    sv2 += ple_dpp_xor1_f(sv2);
    const float tot_d = ferrite_readfirstlane_f32(sv2);
    float gsc = tot_d * PLE_RSQRT_N;
    const float mag = sqrtf(fmaxf(fabsf(gsc), PLE_EPS));
    gsc = gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f);
    const float g = 1.0f / (1.0f + __expf(-gsc));

    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vraw);
    const uint16_t* nc = reinterpret_cast<const uint16_t*>(&nc_raw);
    uint16_t gv[8];
    float ss_gv = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        gv[i] = ferrite_f32_to_bf16(g * ferrite_bf16_to_f32(vp[i]));
        const float f = ferrite_bf16_to_f32(gv[i]);
        ss_gv = fmaf(f, f, ss_gv);
    }
    ss_gv = ple_dpp_reduce_sum(ss_gv);
    if (lane == 0u) s_buf[24u + wave] = ss_gv;
    *reinterpret_cast<uint4*>(gv_bf16 + row) = *reinterpret_cast<const uint4*>(gv);
    __syncthreads();

    float sv3 = s_buf[24u + (lane & 7u)];
    sv3 += ple_dpp_xor4_f(sv3);
    sv3 += ple_dpp_xor2_f(sv3);
    sv3 += ple_dpp_xor1_f(sv3);
    const float tot_g = ferrite_readfirstlane_f32(sv3);
    const float rg = rsqrtf(tot_g * (1.0f / PLE_N_EMBD) + PLE_EPS);
    uint16_t gvn[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        gvn[i] = ferrite_f32_to_bf16(
            ferrite_bf16_to_f32(gv[i]) * rg * (ferrite_bf16_to_f32(nc[i]) + 1.0f));
    }
    *reinterpret_cast<uint4*>(gvn_bf16 + row) = *reinterpret_cast<const uint4*>(gvn);
}

// Exact twin of the ple_exact.rs dilated causal depthwise conv + injection
// (ple_conv in ref_ple.cpp). Grid (1, 32): ONE thread per channel ch, tokens
// t = 0..T-1 advance inside the thread in 4-token unrolled batches with
// uint2 conv_w loads and pre-decoded float weights.
extern "C" __global__ __launch_bounds__(256)
void ferrite_ple_conv_inject_bf16(
    const uint16_t* __restrict__ gv_bf16,  // [T, PLE_HN]
    const uint16_t* __restrict__ gvn_bf16, // [T, PLE_HN]
    const uint16_t* __restrict__ conv_w,   // [PLE_HN * PLE_CONV_WIDTH] bf16
    uint16_t* __restrict__ hist,           // [PLE_HIST, PLE_HN] persistent
    uint16_t* __restrict__ h_bf16,         // [T, PLE_HN] updated in place
    uint32_t t_len
) {
    const uint32_t ch = ferrite_block_y() * 256u + threadIdx.x;
    const uint2 wraw = *reinterpret_cast<const uint2*>(conv_w + ch * PLE_CONV_WIDTH);
    const float cw0 = ferrite_bf16_to_f32((uint16_t)(wraw.x & 0xFFFFu));
    const float cw1 = ferrite_bf16_to_f32((uint16_t)(wraw.x >> 16u));
    const float cw2 = ferrite_bf16_to_f32((uint16_t)(wraw.y & 0xFFFFu));
    const float cw3 = ferrite_bf16_to_f32((uint16_t)(wraw.y >> 16u));

    float r[PLE_HIST];
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        r[i] = ferrite_bf16_to_f32(hist[(uint64_t)i * PLE_HN + ch]);
    }

    uint32_t t = 0u;
    for (; t + 3u < t_len; t += 4u) {
        const uint64_t g0 = (uint64_t)(t + 0u) * PLE_HN + ch;
        const uint64_t g1 = (uint64_t)(t + 1u) * PLE_HN + ch;
        const uint64_t g2 = (uint64_t)(t + 2u) * PLE_HN + ch;
        const uint64_t g3 = (uint64_t)(t + 3u) * PLE_HN + ch;

        const float gvn0 = ferrite_bf16_to_f32(gvn_bf16[g0]);
        const float gvn1 = ferrite_bf16_to_f32(gvn_bf16[g1]);
        const float gvn2 = ferrite_bf16_to_f32(gvn_bf16[g2]);
        const float gvn3 = ferrite_bf16_to_f32(gvn_bf16[g3]);

        const float gv0 = ferrite_bf16_to_f32(gv_bf16[g0]);
        const float gv1 = ferrite_bf16_to_f32(gv_bf16[g1]);
        const float gv2 = ferrite_bf16_to_f32(gv_bf16[g2]);
        const float gv3 = ferrite_bf16_to_f32(gv_bf16[g3]);

        const float h0 = ferrite_bf16_to_f32(h_bf16[g0]);
        const float h1 = ferrite_bf16_to_f32(h_bf16[g1]);
        const float h2 = ferrite_bf16_to_f32(h_bf16[g2]);
        const float h3 = ferrite_bf16_to_f32(h_bf16[g3]);

        const float acc0 = fmaf(r[6], cw2, fmaf(r[3], cw1, fmaf(r[0], cw0, gvn0 * cw3)));
        const float acc1 = fmaf(r[7], cw2, fmaf(r[4], cw1, fmaf(r[1], cw0, gvn1 * cw3)));
        const float acc2 = fmaf(r[8], cw2, fmaf(r[5], cw1, fmaf(r[2], cw0, gvn2 * cw3)));
        const float acc3 = fmaf(gvn0, cw2, fmaf(r[6], cw1, fmaf(r[3], cw0, gvn3 * cw3)));

        const float s0 = acc0 / (1.0f + expf(-acc0));
        const float s1 = acc1 / (1.0f + expf(-acc1));
        const float s2 = acc2 / (1.0f + expf(-acc2));
        const float s3 = acc3 / (1.0f + expf(-acc3));

        h_bf16[g0] = ferrite_f32_to_bf16(h0 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv0 + s0)));
        h_bf16[g1] = ferrite_f32_to_bf16(h1 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv1 + s1)));
        h_bf16[g2] = ferrite_f32_to_bf16(h2 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv2 + s2)));
        h_bf16[g3] = ferrite_f32_to_bf16(h3 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv3 + s3)));

        r[0] = r[4]; r[1] = r[5]; r[2] = r[6]; r[3] = r[7]; r[4] = r[8];
        r[5] = gvn0; r[6] = gvn1; r[7] = gvn2; r[8] = gvn3;
    }

    for (; t < t_len; ++t) {
        const uint64_t grow = (uint64_t)t * PLE_HN + ch;
        const float gvn = ferrite_bf16_to_f32(gvn_bf16[grow]);
        const float gv = ferrite_bf16_to_f32(gv_bf16[grow]);
        const float old = ferrite_bf16_to_f32(h_bf16[grow]);
        const float acc = fmaf(r[6], cw2, fmaf(r[3], cw1, fmaf(r[0], cw0, gvn * cw3)));
        const float silu = acc / (1.0f + expf(-acc));
        const uint16_t out = ferrite_f32_to_bf16(gv + silu);
        h_bf16[grow] = ferrite_f32_to_bf16(old + ferrite_bf16_to_f32(out));
        #pragma unroll
        for (uint32_t i = 0u; i + 1u < PLE_HIST; ++i) r[i] = r[i + 1u];
        r[PLE_HIST - 1u] = gvn;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        hist[(uint64_t)i * PLE_HN + ch] = ferrite_f32_to_bf16(r[i]);
    }
}

// ============================================================================
// Wave 30B — grid.z multiseq companion for LOCKSTEP BATCHED DECODE.
//
// The Wave 29A dispatch replicated the PLE conv-inject launch once per
// sequence (one t_len = 1 launch per sequence). This companion folds the C
// launches into ONE parallel launch: `seq = blockIdx.z`, grid (1, 32,
// n_seqs), block 256. ONE token per sequence (t_len = 1): each thread owns
// channel ch = blockIdx.y * 256 + threadIdx.x, seeds its 9-slot rolling
// window from the sequence's OWN history slot (`hist + seq * hist_row`),
// runs the single kernel's t = 0 body VERBATIM (bit-exact 0.000e0 vs the
// replicated per-seq launches) and persists the rolled window back in
// place. Per-seq plane bases are UNOFFSET and indexed by
// `seq * <stride>`: gv / gvn / h = hc_stream rows (PLE_HN elements),
// hist rows (PLE_HIST * PLE_HN elements).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_ple_conv_inject_bf16_multiseq(
    const uint16_t* __restrict__ gv_bf16,   // base; seq row pitch PLE_HN
    const uint16_t* __restrict__ gvn_bf16,  // base; seq row pitch PLE_HN
    const uint16_t* __restrict__ conv_w,    // [PLE_HN * PLE_CONV_WIDTH] bf16
    uint16_t* __restrict__ hist,            // base; seq slot += seq * hist_row
    uint16_t* __restrict__ h_bf16,          // hc_stream base; seq row pitch PLE_HN
    uint64_t hist_row                       // elements per seq history slot
) {
    const uint32_t ch = ferrite_block_y() * 256u + threadIdx.x;
    const uint32_t seq = blockIdx.z;
    const uint64_t grow = seq * PLE_HN + ch;
    const uint64_t hist_off = seq * hist_row;

    // The thread's 4 conv weights for its channel.
    const uint4 wraw = *reinterpret_cast<const uint4*>(conv_w + ch * PLE_CONV_WIDTH);
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(&wraw);

    // Seed the rolling window from THIS sequence's persistent history.
    float r[PLE_HIST];
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        r[i] = ferrite_bf16_to_f32(hist[hist_off + (uint64_t)i * PLE_HN + ch]);
    }

    // The ONE decode token (t_len = 1): the single kernel's t = 0 body.
    const uint16_t gvn_raw = gvn_bf16[grow];
    const float gvn = ferrite_bf16_to_f32(gvn_raw);
    float acc = fmaf(r[6], ferrite_bf16_to_f32(cw[2]),
                fmaf(r[3], ferrite_bf16_to_f32(cw[1]),
                fmaf(r[0], ferrite_bf16_to_f32(cw[0]),
                     gvn * ferrite_bf16_to_f32(cw[3]))));
    const float silu = acc / (1.0f + expf(-acc));
    const float gv = ferrite_bf16_to_f32(gv_bf16[grow]);
    const uint16_t out = ferrite_f32_to_bf16(gv + silu);
    const float old = ferrite_bf16_to_f32(h_bf16[grow]);
    h_bf16[grow] = ferrite_f32_to_bf16(old + ferrite_bf16_to_f32(out));
    // Roll the window: position i for token t+1 held position i+1's value.
    #pragma unroll
    for (uint32_t i = 0u; i + 1u < PLE_HIST; ++i) r[i] = r[i + 1u];
    r[PLE_HIST - 1u] = gvn;

    // Persist the shifted history (exactly the CPU copy_within + append).
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        hist[hist_off + (uint64_t)i * PLE_HN + ch] = ferrite_f32_to_bf16(r[i]);
    }
}

// ============================================================================
// Wave 68C — Probe-only _pre baselines and DPP/vectorized/pipelined candidates
// ============================================================================

extern "C" __global__ __launch_bounds__(512)
void ferrite_w68c_ple_fwht_quant_i8_pre(
    const uint16_t* __restrict__ e_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t src = (uint64_t)tok * PLE_EMBED_DIM + wave * 128u + lane * 4u;
    const uint4 raw = *reinterpret_cast<const uint4*>(e_bf16 + src);
    float v0 = ferrite_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
    float v1 = ferrite_bf16_to_f32((uint16_t)(raw.x >> 16));
    float v2 = ferrite_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
    float v3 = ferrite_bf16_to_f32((uint16_t)(raw.y >> 16));
    ferrite_fwht128_wave32(v0, v1, v2, v3);
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    const uint64_t dst = (uint64_t)tok * PLE_EMBED_DIM + wave * 128u + lane * 4u;
    out_i8[dst + 0u] = (int8_t)__float2int_rn(v0 * inv_s);
    out_i8[dst + 1u] = (int8_t)__float2int_rn(v1 * inv_s);
    out_i8[dst + 2u] = (int8_t)__float2int_rn(v2 * inv_s);
    out_i8[dst + 3u] = (int8_t)__float2int_rn(v3 * inv_s);
    if (lane == 0u) {
        out_scales[(uint64_t)tok * (PLE_EMBED_DIM / 128u) + wave] = amax_safe / 127.0f;
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68c_ple_ngram_gather_bf16_pre(
    const uint8_t* __restrict__ table,
    const uint64_t* __restrict__ head_rows,
    uint16_t* __restrict__ e_bf16,
    uint16_t table_scale_bf16,
    uint64_t n_rows,
    uint32_t t_len
) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = t_len * (PLE_EMBED_DIM / 8u);
    if (tid >= total) return;
    const uint32_t elem = tid * 8u;
    const uint32_t t = elem >> 11;
    const uint32_t d = elem & (PLE_EMBED_DIM - 1u);
    const uint64_t row = head_rows[(uint64_t)t * PLE_HEADS + (d >> 7)] % n_rows;
    const float scale = ferrite_bf16_to_f32(table_scale_bf16);
    const uint4 codes = *reinterpret_cast<const uint4*>(
        table + row * PLE_HEAD_DIM + (d & 127u));
    const uint8_t* cb = reinterpret_cast<const uint8_t*>(&codes);
    uint32_t packed[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float lo = __builtin_amdgcn_cvt_f32_fp8(cb[2 * i + 0u], 0) * scale;
        const float hi = __builtin_amdgcn_cvt_f32_fp8(cb[2 * i + 1u], 0) * scale;
        packed[i] = (uint32_t)ferrite_f32_to_bf16(lo) |
                    ((uint32_t)ferrite_f32_to_bf16(hi) << 16);
    }
    *reinterpret_cast<uint4*>(e_bf16 + (uint64_t)elem) =
        *reinterpret_cast<const uint4*>(packed);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68c_ple_gate_bf16_pre(
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ v_bf16,
    const uint16_t* __restrict__ norm_key,
    const uint16_t* __restrict__ norm_query,
    const uint16_t* __restrict__ norm_conv,
    uint16_t* __restrict__ gv_bf16,
    uint16_t* __restrict__ gvn_bf16
) {
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    const uint32_t t = blockIdx.x;
    const uint32_t s = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t row = (uint64_t)t * PLE_HN + s * PLE_N_EMBD + tid * 8u;
    const uint64_t vrow = (uint64_t)t * PLE_N_EMBD + tid * 8u;
    const uint32_t gcol = s * PLE_N_EMBD + tid * 8u;

    const uint4 kraw = *reinterpret_cast<const uint4*>(k_bf16 + row);
    const uint4 qraw = *reinterpret_cast<const uint4*>(q_bf16 + row);
    float kk[8], qq[8];
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kraw);
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qraw);
    float ss_k = 0.0f, ss_q = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        kk[i] = ferrite_bf16_to_f32(kp[i]);
        qq[i] = ferrite_bf16_to_f32(qp[i]);
        ss_k = fmaf(kk[i], kk[i], ss_k);
        ss_q = fmaf(qq[i], qq[i], ss_q);
    }
    ss_k = wave32_reduce_sum(ss_k);
    ss_q = wave32_reduce_sum(ss_q);
    if (lane == 0u) { s0[wave] = ss_k; s1[wave] = ss_q; }
    __syncthreads();
    float tot_k = 0.0f, tot_q = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) { tot_k += s0[w]; tot_q += s1[w]; }
    const float rk = 1.0f / sqrtf(tot_k * (1.0f / PLE_N_EMBD) + PLE_EPS);
    const float rq = 1.0f / sqrtf(tot_q * (1.0f / PLE_N_EMBD) + PLE_EPS);

    const uint4 nk_raw = *reinterpret_cast<const uint4*>(norm_key + gcol);
    const uint4 nq_raw = *reinterpret_cast<const uint4*>(norm_query + gcol);
    const uint16_t* nk = reinterpret_cast<const uint16_t*>(&nk_raw);
    const uint16_t* nq = reinterpret_cast<const uint16_t*>(&nq_raw);
    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float a = ferrite_bf16_to_f32(ferrite_f32_to_bf16(
            kk[i] * rk * (ferrite_bf16_to_f32(nk[i]) + 1.0f)));
        const float b = ferrite_bf16_to_f32(ferrite_f32_to_bf16(
            qq[i] * rq * (ferrite_bf16_to_f32(nq[i]) + 1.0f)));
        dot = fmaf(a, b, dot);
    }
    dot = wave32_reduce_sum(dot);
    if (lane == 0u) s2[wave] = dot;
    __syncthreads();
    float tot_d = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tot_d += s2[w];
    float gsc = tot_d * PLE_RSQRT_N;
    const float mag = sqrtf(fmaxf(fabsf(gsc), PLE_EPS));
    gsc = gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f);
    const float g = 1.0f / (1.0f + expf(-gsc));

    const uint4 vraw = *reinterpret_cast<const uint4*>(v_bf16 + vrow);
    const uint4 nc_raw = *reinterpret_cast<const uint4*>(norm_conv + gcol);
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vraw);
    const uint16_t* nc = reinterpret_cast<const uint16_t*>(&nc_raw);
    uint16_t gv[8];
    float ss_gv = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        gv[i] = ferrite_f32_to_bf16(g * ferrite_bf16_to_f32(vp[i]));
        const float f = ferrite_bf16_to_f32(gv[i]);
        ss_gv = fmaf(f, f, ss_gv);
    }
    ss_gv = wave32_reduce_sum(ss_gv);
    if (lane == 0u) s3[wave] = ss_gv;
    __syncthreads();
    float tot_g = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tot_g += s3[w];
    const float rg = 1.0f / sqrtf(tot_g * (1.0f / PLE_N_EMBD) + PLE_EPS);
    uint16_t gvn[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        gvn[i] = ferrite_f32_to_bf16(
            ferrite_bf16_to_f32(gv[i]) * rg * (ferrite_bf16_to_f32(nc[i]) + 1.0f));
    }
    *reinterpret_cast<uint4*>(gv_bf16 + row) = *reinterpret_cast<const uint4*>(gv);
    *reinterpret_cast<uint4*>(gvn_bf16 + row) = *reinterpret_cast<const uint4*>(gvn);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68c_ple_conv_inject_bf16_pre(
    const uint16_t* __restrict__ gv_bf16,
    const uint16_t* __restrict__ gvn_bf16,
    const uint16_t* __restrict__ conv_w,
    uint16_t* __restrict__ hist,
    uint16_t* __restrict__ h_bf16,
    uint32_t t_len
) {
    const uint32_t ch = ferrite_block_y() * 256u + threadIdx.x;
    const uint4 wraw = *reinterpret_cast<const uint4*>(conv_w + ch * PLE_CONV_WIDTH);
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(&wraw);
    float r[PLE_HIST];
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        r[i] = ferrite_bf16_to_f32(hist[(uint64_t)i * PLE_HN + ch]);
    }
    for (uint32_t t = 0u; t < t_len; ++t) {
        const uint64_t grow = (uint64_t)t * PLE_HN + ch;
        const uint16_t gvn_raw = gvn_bf16[grow];
        const float gvn = ferrite_bf16_to_f32(gvn_raw);
        float acc = fmaf(r[6], ferrite_bf16_to_f32(cw[2]),
                    fmaf(r[3], ferrite_bf16_to_f32(cw[1]),
                    fmaf(r[0], ferrite_bf16_to_f32(cw[0]),
                         gvn * ferrite_bf16_to_f32(cw[3]))));
        const float silu = acc / (1.0f + expf(-acc));
        const float gv = ferrite_bf16_to_f32(gv_bf16[grow]);
        const uint16_t out = ferrite_f32_to_bf16(gv + silu);
        const float old = ferrite_bf16_to_f32(h_bf16[grow]);
        h_bf16[grow] = ferrite_f32_to_bf16(old + ferrite_bf16_to_f32(out));
        #pragma unroll
        for (uint32_t i = 0u; i + 1u < PLE_HIST; ++i) r[i] = r[i + 1u];
        r[PLE_HIST - 1u] = gvn;
    }
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        hist[(uint64_t)i * PLE_HN + ch] = ferrite_f32_to_bf16(r[i]);
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68c_ple_conv_inject_bf16_multiseq_pre(
    const uint16_t* __restrict__ gv_bf16,
    const uint16_t* __restrict__ gvn_bf16,
    const uint16_t* __restrict__ conv_w,
    uint16_t* __restrict__ hist,
    uint16_t* __restrict__ h_bf16,
    uint64_t hist_row
) {
    const uint32_t ch = ferrite_block_y() * 256u + threadIdx.x;
    const uint32_t seq = blockIdx.z;
    const uint64_t grow = seq * PLE_HN + ch;
    const uint64_t hist_off = seq * hist_row;
    const uint4 wraw = *reinterpret_cast<const uint4*>(conv_w + ch * PLE_CONV_WIDTH);
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(&wraw);
    float r[PLE_HIST];
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        r[i] = ferrite_bf16_to_f32(hist[hist_off + (uint64_t)i * PLE_HN + ch]);
    }
    const uint16_t gvn_raw = gvn_bf16[grow];
    const float gvn = ferrite_bf16_to_f32(gvn_raw);
    float acc = fmaf(r[6], ferrite_bf16_to_f32(cw[2]),
                fmaf(r[3], ferrite_bf16_to_f32(cw[1]),
                fmaf(r[0], ferrite_bf16_to_f32(cw[0]),
                     gvn * ferrite_bf16_to_f32(cw[3]))));
    const float silu = acc / (1.0f + expf(-acc));
    const float gv = ferrite_bf16_to_f32(gv_bf16[grow]);
    const uint16_t out = ferrite_f32_to_bf16(gv + silu);
    const float old = ferrite_bf16_to_f32(h_bf16[grow]);
    h_bf16[grow] = ferrite_f32_to_bf16(old + ferrite_bf16_to_f32(out));
    #pragma unroll
    for (uint32_t i = 0u; i + 1u < PLE_HIST; ++i) r[i] = r[i + 1u];
    r[PLE_HIST - 1u] = gvn;
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        hist[hist_off + (uint64_t)i * PLE_HN + ch] = ferrite_f32_to_bf16(r[i]);
    }
}

// ============================================================================
// Wave 97 — Slot-mapped batched speculative PLE conv+inject with inline
// pre-step history snapshot (`ple_pre`).
// Grid: (1, 32, C), Block: 256.
// Maps active `batch_idx = blockIdx.z` -> physical slot via `ctrl->flags`,
// copies the pre-step 9-slot history to `ple_pre[slot]` (when non-null), runs
// bit-exact `ferrite_ple_conv_inject_bf16` math over `t = 0..t_len-1` on rows
// `batch_idx * seq_tok_stride + t`, and writes the rolled history back to
// `hist[slot]`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w97_ple_conv_inject_bf16_spec_batched(
    const uint16_t* __restrict__ gv_bf16,     // [C * t_stride, PLE_HN]
    const uint16_t* __restrict__ gvn_bf16,    // [C * t_stride, PLE_HN]
    const uint16_t* __restrict__ conv_w,      // [PLE_HN * PLE_CONV_WIDTH] bf16
    uint16_t* __restrict__ hist,              // [carved_ns, PLE_HIST, PLE_HN]
    uint16_t* __restrict__ ple_pre,           // [carved_ns, PLE_HIST, PLE_HN] or nullptr
    uint16_t* __restrict__ h_bf16,            // [C * t_stride, PLE_HN] updated in place
    const StepControlSlot* __restrict__ ctrl, // batch_tokens (1..=8) + flags slot map
    uint64_t hist_row,                        // PLE_HIST * PLE_HN
    uint64_t seq_tok_stride                   // t_stride (block_len)
) {
    const uint32_t ch = ferrite_block_y() * 256u + threadIdx.x;
    const uint32_t batch_idx = blockIdx.z;
    const uint32_t slot = ferrite_ctrl_slot_id(ctrl, batch_idx);
    const uint32_t t_len = ctrl ? min(ctrl->batch_tokens, 8u) : 0u;
    const uint64_t hist_off = static_cast<uint64_t>(slot) * hist_row;
    const uint64_t tok_base = static_cast<uint64_t>(batch_idx) * seq_tok_stride;

    const uint2 wraw = *reinterpret_cast<const uint2*>(conv_w + ch * PLE_CONV_WIDTH);
    const float cw0 = ferrite_bf16_to_f32((uint16_t)(wraw.x & 0xFFFFu));
    const float cw1 = ferrite_bf16_to_f32((uint16_t)(wraw.x >> 16u));
    const float cw2 = ferrite_bf16_to_f32((uint16_t)(wraw.y & 0xFFFFu));
    const float cw3 = ferrite_bf16_to_f32((uint16_t)(wraw.y >> 16u));

    float r[PLE_HIST];
    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        const uint64_t idx = hist_off + static_cast<uint64_t>(i) * PLE_HN + ch;
        const uint16_t hraw = hist[idx];
        if (ple_pre != nullptr) {
            ple_pre[idx] = hraw;
        }
        r[i] = ferrite_bf16_to_f32(hraw);
    }

    uint32_t t = 0u;
    for (; t + 3u < t_len; t += 4u) {
        const uint64_t g0 = (tok_base + t + 0u) * PLE_HN + ch;
        const uint64_t g1 = (tok_base + t + 1u) * PLE_HN + ch;
        const uint64_t g2 = (tok_base + t + 2u) * PLE_HN + ch;
        const uint64_t g3 = (tok_base + t + 3u) * PLE_HN + ch;

        const float gvn0 = ferrite_bf16_to_f32(gvn_bf16[g0]);
        const float gvn1 = ferrite_bf16_to_f32(gvn_bf16[g1]);
        const float gvn2 = ferrite_bf16_to_f32(gvn_bf16[g2]);
        const float gvn3 = ferrite_bf16_to_f32(gvn_bf16[g3]);

        const float gv0 = ferrite_bf16_to_f32(gv_bf16[g0]);
        const float gv1 = ferrite_bf16_to_f32(gv_bf16[g1]);
        const float gv2 = ferrite_bf16_to_f32(gv_bf16[g2]);
        const float gv3 = ferrite_bf16_to_f32(gv_bf16[g3]);

        const float h0 = ferrite_bf16_to_f32(h_bf16[g0]);
        const float h1 = ferrite_bf16_to_f32(h_bf16[g1]);
        const float h2 = ferrite_bf16_to_f32(h_bf16[g2]);
        const float h3 = ferrite_bf16_to_f32(h_bf16[g3]);

        const float acc0 = fmaf(r[6], cw2, fmaf(r[3], cw1, fmaf(r[0], cw0, gvn0 * cw3)));
        const float acc1 = fmaf(r[7], cw2, fmaf(r[4], cw1, fmaf(r[1], cw0, gvn1 * cw3)));
        const float acc2 = fmaf(r[8], cw2, fmaf(r[5], cw1, fmaf(r[2], cw0, gvn2 * cw3)));
        const float acc3 = fmaf(gvn0, cw2, fmaf(r[6], cw1, fmaf(r[3], cw0, gvn3 * cw3)));

        const float s0 = acc0 / (1.0f + expf(-acc0));
        const float s1 = acc1 / (1.0f + expf(-acc1));
        const float s2 = acc2 / (1.0f + expf(-acc2));
        const float s3 = acc3 / (1.0f + expf(-acc3));

        h_bf16[g0] = ferrite_f32_to_bf16(h0 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv0 + s0)));
        h_bf16[g1] = ferrite_f32_to_bf16(h1 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv1 + s1)));
        h_bf16[g2] = ferrite_f32_to_bf16(h2 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv2 + s2)));
        h_bf16[g3] = ferrite_f32_to_bf16(h3 + ferrite_bf16_to_f32(ferrite_f32_to_bf16(gv3 + s3)));

        r[0] = r[4]; r[1] = r[5]; r[2] = r[6]; r[3] = r[7]; r[4] = r[8];
        r[5] = gvn0; r[6] = gvn1; r[7] = gvn2; r[8] = gvn3;
    }

    for (; t < t_len; ++t) {
        const uint64_t grow = (tok_base + t) * PLE_HN + ch;
        const float gvn = ferrite_bf16_to_f32(gvn_bf16[grow]);
        const float gv = ferrite_bf16_to_f32(gv_bf16[grow]);
        const float old = ferrite_bf16_to_f32(h_bf16[grow]);
        const float acc = fmaf(r[6], cw2, fmaf(r[3], cw1, fmaf(r[0], cw0, gvn * cw3)));
        const float silu = acc / (1.0f + expf(-acc));
        const uint16_t out = ferrite_f32_to_bf16(gv + silu);
        h_bf16[grow] = ferrite_f32_to_bf16(old + ferrite_bf16_to_f32(out));
        #pragma unroll
        for (uint32_t i = 0u; i + 1u < PLE_HIST; ++i) r[i] = r[i + 1u];
        r[PLE_HIST - 1u] = gvn;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < PLE_HIST; ++i) {
        hist[hist_off + static_cast<uint64_t>(i) * PLE_HN + ch] = ferrite_f32_to_bf16(r[i]);
    }
}
