#include "ferrite_common.h"

// Wave 26B: two zero-spill EXACT TrellisU4 grouped-M16 RDNA 4 (gfx1201) Wave32
// WMMA MoE kernels. The Wave 23B exact kernels
// (`ferrite_moe_trellis_u4_gate_up_exact_i8` / `ferrite_moe_trellis_u4_down_exact_i8`)
// ran M=1 row-broadcast: every WMMA instruction computed one token and each
// expert's 4-bit weights were decoded once PER SLOT. Grouping up to 16 tokens
// routed to the same expert decodes each expert's TrellisU4 stream ONCE and
// multiplies all 16 tokens in one 16x16x16 INT8 WMMA step per K-step.
//
// Container contract (verified on the live IQ4R-V4 `.rad`, Wave 26B probe):
// BOTH `ffn_gate_up_exps` ([1024, 2048], tcq_rows 128) AND `ffn_down_exps`
// ([2048, 512], tcq_rows 256) are scheme=trellis u4 with transform="fwht128".
// Reference `lq::grid_tcq_decode` (libquant/lq_grid.cpp:1290) undoes the
// rotation per 128-column block of every decoded ROW, so the LOGICAL weight is
// H_128 * (lut[state] * row_scale * colf) per 128-K block (stored scale carries
// the 1/128; H*H = 128 I). The GPU fast path never rotates the weights: it
// rotates the ACTIVATIONS instead (ferrite_gemm_iqr.hip `gated_tail`,
// ferrite_fused_quant.hip `had_quant_act_i8g`):
//   - gate_up reads x_i8 = quant(H_128 * x_logical) per 128-K block and its
//     dots against the stored codes already yield the LOGICAL gate/up values;
//   - the gate_up epilogue computes v = SiLU(gate) * up in the logical domain,
//     applies `ferrite_fwht128_wave32` (unnormalized Sylvester H_128, bit-identical
//     butterfly to `fwht_inplace`) over each full 128-column group, quantizes
//     with scale amax/127 (round-ties-even, clamp +-127, `q8_pack4<true>`
//     semantics), and writes mid_i8 + mid_scales;
//   - the down kernel dots the stored (rotated-domain) codes against mid_i8,
//     which equals down_logical @ v because (H D_logical/128)^T (H v) =
//     D_logical^T v.
//
// Trellis decode (identical to the Wave 23B exact kernels): the 16-bit state of
// weight element (row r, column j) chains CODES DOWN THE COLUMN, state =
// codes(r-3..r, j) newest in the low nibble, inside tail-biting runs of
// tcq_rows rows (128 gate_up / 256 down); value = ferrite_trellis_mad_q(state,
// FERRITE_TRELLIS_A, FERRITE_TRELLIS_B) * row_scale[r] * colf[j/128], colf == nullptr
// folds 1.0f (the live container's scale.col is all-ones).
//
// Grouping contract (host-built per layer, one entry per active expert):
//   grp_exp_ids  [n_groups]        expert id per group (clamped & 255u)
//   grp_counts   [n_groups]        valid tokens in 1..=16 per group
//   grp_tok_ids  [n_groups, 16]    token indices (gate_up x source / down dst)
//   grp_out_slots[n_groups, 16]    destination mid slot indices (gate_up out)
//   grp_in_slots [n_groups, 16]    source mid slot indices (down)
//   grp_weights  [n_groups, 16]    router renormalized weights (down)
//
// Lane->element map (undocumented by AMD, ROCm issue #6025; identical to
// ferrite_wmma_fp8_gemm.hip / ferrite_wmma_moe_down.hip / ferrite_wmma_moe_grouped.hip):
// with lane l, c = l % 16, h = l / 16:
//   A row-major A[m][k]: lane l holds A[c][h*8 + j], j = 0..7
//   B row-major B[k][n]: lane l holds B[h*8 + j][c], j = 0..7
//   accumulator slot j IS D[h*8 + j][c].
//
// Zero-spill rules (ADR 0003): no stack-indexed local arrays — every
// fixed-size buffer is an ext_vector_type or named scalars; the gate/up decode
// passes carry `#pragma unroll 1` so the register allocator sees one live set
// at a time (VGPR budget <= 80, zero spills).

typedef int ferrite_i2v __attribute__((ext_vector_type(2)));      // i8 A/B operand: 2 VGPRs
typedef float ferrite_f32v __attribute__((ext_vector_type(8)));   // f32 accumulator: 8 VGPRs
typedef int ferrite_i8v __attribute__((ext_vector_type(8)));      // i32 accumulator: 8 VGPRs

// Always the _gfx12-suffixed builtin; the unsuffixed RDNA3 form has different operand widths.
__device__ __forceinline__ ferrite_i8v ferrite_gx_i8_step(ferrite_i2v a, ferrite_i2v b, ferrite_i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// ---- Wave 38C: the Wave 38A m_cnt <= 2 dot-run branch is REVERTED --------
//
// Wave 38A's adjacent in-binary A/B (w37a_probe leg 3) proved the inline
// `if (m_cnt <= 2u)` sudot4 dot-run path ~1.3x SLOWER than the WMMA path
// at the real T=8/T=32 DFlash2 verify widths (gate_up mixed 276/357 vs
// WMMA 202/271 us; down mixed 121/171 vs WMMA 79/112 us): ~85-95% of
// groups have m_cnt <= 2, so the branch dragged every live MoE launch
// through the slower per-column scalar chain. Both grouped-M16 kernels
// now run the EXACT INT8 WMMA path for ALL m_cnt >= 1 (rows past m_cnt
// clamp to the last valid token and never store); the count=1, 2, 5, 16
// parity fixture in ferrite_moe_grouped_exact_parity.rs stays as the permanent
// small-m_cnt WMMA regression test. VGPRs return to the pre-38A budget.

// Bank-conflict-free LDS row pitches (same analysis as ferrite_wmma_fp8_gemm.hip:
// P = 128 + 8 separates all sixteen fragment rows on gfx1201's 32 banks of 4 B,
// 34 words: 34*r % 32 = 2*r % 32 gives 16 distinct even banks). The v-plane
// pitch 137 (odd) makes every epilogue transpose read/write bank-distinct:
// 137*l % 32 = 9*l % 32 is distinct over l = 0..15.
static constexpr uint32_t FERRITE_GX_PITCH_X = 128u + 8u;    // 136 B, 2176 B total
static constexpr uint32_t FERRITE_GX_PITCH_V = 128u + 9u;    // 137 floats, 8768 B total

// ---- 1. EXACT grouped-M16 TrellisU4 gate_up: decode once -> i8 WMMA ->
//           SiLU * mul -> fwht128 -> per-token int8 quant ----------------------
//
// Grid (inter_dim / 128, n_active_groups, 1), block 128 = four Wave32 warps.
// Each workgroup owns ONE (group, 128-column) tile: 16 tokens x a FULL 128-
// column quantization/FWHT group of one expert's gate_up, so the epilogue runs
// ferrite_fwht128_wave32 per token entirely in registers + one LDS transpose.
// Per 128-K block all 128 threads cooperatively stage the group's 16 token rows
// (int8, pitch 136 B) and the 16 per-token activation scales into LDS; the gate
// and up planes then run as sequential `#pragma unroll 1` passes so only one
// live shift-register + WMMA accumulator set exists at a time.
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact(
    const int8_t* __restrict__ x_i8,            // [n_tokens, k_dim] rotated i8 activations
    const float* __restrict__ x_scales,         // [n_tokens, k_dim / 128]
    const uint8_t* __restrict__ codes,          // expert-strided u4 nibble planes
    const float* __restrict__ row_scales,       // expert-strided per-row f32 scales
    const float* __restrict__ colf,             // expert-strided per-128-K f32 factors (or nullptr)
    const int32_t* __restrict__ grp_exp_ids,    // [n_groups]
    const uint32_t* __restrict__ grp_counts,    // [n_groups] valid tokens 1..=16
    const int32_t* __restrict__ grp_tok_ids,    // [n_groups, 16] token indices
    const int32_t* __restrict__ grp_out_slots,  // [n_groups, 16] destination mid slots
    int8_t* __restrict__ out_i8,                // [n_total_slots, inter_dim] rotated i8
    float* __restrict__ out_scales,             // [n_total_slots, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t h = lane >> 4;                   // K half: 8 of the 16 K per WMMA step
    const uint32_t c = lane & 15u;                  // token row (A) / tile column (B)

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;   // Wave 27B: empty trailing group (fixed grid.y) exits in 1 cycle

    // The block covers a full 128-column FWHT group as two 64-column halves
    // (each wave owns 16 columns per half at wave*16 + c); the accumulators
    // restart per half and both halves land in the same s_v plane.
    const uint32_t words_per_row = k_dim >> 3;      // 8 codes per u32 word

    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);

    // Gate rows sit first, up rows inter_dim later (the .rad fused gate_up part order).
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;          // k_dim % 128 == 0

    __shared__ float s_v[16 * FERRITE_GX_PITCH_V];

    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
    const uint32_t col = blockIdx.x * 128u + half * 64u + wave * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    // Cooperative staging geometry: 8 threads per token row, 16 B each; 128
    // threads cover 16 rows in one pass. Rows past m_cnt clamp to the last
    // valid token (their accumulators are never stored).
    const uint32_t srow = threadIdx.x >> 3;          // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u;  // 0..112
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    // 16 tokens x 128 K at pitch 136 B (2176 B) + 16 activation scales.
    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    // Eight f32 accumulators per plane (the sequential plane passes keep one
    // plane's accumulators live at a time).
    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < n_kblocks; ++kb) {
        // Stage the group's 16 token rows x 128 K columns into LDS + scales.
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        // Sequential gate/up passes: one live shift-register + WMMA set.
        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            // Tail-biting: rows run0..run0+2 wrap their predecessor codes to
            // the run's last rows (row % 128 < d reads run's row 128 - d).
            constexpr uint32_t kTcqRows = 128u;     // the live gate_up trellis run length
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            // Row word offsets (uniform per wave up to c; 4 x u32 beats 4 x 64-bit
            // pointers in the live register set — the VGPR budget gate).
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            // Wave 35A: unroll 2 — two ks steps' W loads issue together so
            // one L2 latency exposure covers two WMMA steps (the probe showed
            // ~82 us per-WG serial latency = 256 x one un-hidden load chain).
            #pragma unroll 2
            for (uint32_t ks = 0; ks < 8u; ++ks) {   // 8 x 16-K steps = one 128-K group
                // A operand: token c's 8 activation bytes at staged K column
                // ks*16 + h*8 — one bank-conflict-free ds_read_b64.
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

                // B operand: the lane's 8 decoded column-chained trellis
                // values of weight row `col` at K j0..j0+7 (aligned 1:1 with
                // the staged activation bytes).
                const uint32_t woff = ((kb * 8u + ks) << 1) + h;
                const uint32_t W0 = w_words[o0 + woff];
                const uint32_t W1 = w_words[o1 + woff];
                const uint32_t W2 = w_words[o2 + woff];
                const uint32_t W3 = w_words[o3 + woff];
                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

                // |sum| over one 128-K group <= 128 * 127 * 127 < 2^24, exact
                // in the f32 fold below.
                raw = ferrite_gx_i8_step(a_frag, b, raw);
            }

            // 128-K group boundary: fold raw[j] (token h*8+j x column col)
            // with the group's colf factor times this token's activation
            // scale (ferrite serving fold); the row's f32 scale meets the
            // sum once in the epilogue. colf == nullptr uses 1.0f.
            const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
            }
        }
        __syncthreads();   // s_x / s_xsc re-stage next block
    }

    // Pass 1 for this half: v = SiLU(gate) * up, written into this half's 64
    // columns of the block's 16 x 128 v-plane (pitch 137 floats: every access
    // bank-distinct). Lane l holds token rows h*8+j of column col.
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float g = acc_g[j];
        const float v = (g / (1.0f + __expf(-g))) * acc_u[j];
        s_v[row_j * FERRITE_GX_PITCH_V + half * 64u + wave * 16u + c] = v;
    }
    __syncthreads();
    }   // half loop

    // Epilogue pass 2: one token row per wave at a time (gated_tail
    // pattern): lane l holds columns l*4..l*4+3 of this token's 128-column
    // group; ferrite_fwht128_wave32 rotates it in registers (bit-exact Sylvester
    // H_128), the wave reduces the exact 128-element amax, then the lanes write
    // their 4 quantized codes and lane 0 the group scale. Rows >= m_cnt skip.
    for (uint32_t m = wave; m < m_cnt; m += 4u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

// ---- 2. EXACT grouped-M16 TrellisU4 down: decode once -> i8 WMMA ->
//           weighted per-slot plain store (Wave 32B: zero atomics) ------
//
// Grid (hidden_dim / 64, n_active_groups, 1), block 128 = four Wave32 warps.
// Each workgroup owns ONE (group, 64-hidden-row) tile: 16 mid slots x 64
// output hidden rows of one expert's down projection. The mid_i8 activations
// arrive ALREADY fwht128-rotated by the gate_up epilogue above, and the stored
// TrellisU4 down codes are the rotated-domain weights, so the dot IS the
// logical down result (H^T H = 128 I cancels against the 1/128 in the stored
// scale). Per 128-K block all 128 threads cooperatively stage the group's 16
// mid rows (int8, pitch 136 B) and the 16 mid scales into LDS; each wave owns
// 16 hidden rows and decodes exactly those rows' column-chained trellis stream
// ONCE for all 16 slots (one WMMA step per 16-K step covers every slot).
// Wave 58A D2: the body moved VERBATIM into `ferrite_w58_dn_body` (the
// w44/w50 shared-body pattern) below the file's tail so the launch-bounds
// twins can reuse it; this wrapper keeps the manifest ABI/geometry. The
// gate re-pins the wrapper at 107 VGPR / 0 spills (forceinline must not
// move codegen).
__device__ __forceinline__ void ferrite_w58_dn_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes,
    // Wave 60A D2-B/D2-A: the output-row tile width and the group index.
    // Defaults keep every existing call site verbatim (blockIdx.y group,
    // 64-row tiles); the n128 twin passes 128 and the persistent twin
    // passes its loop variable.
    uint32_t ntile = 64u,
    uint32_t group = ferrite_block_y()
);

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact(
    const int8_t* __restrict__ mid_i8,          // [n_total_slots, inter_dim] rotated i8
    const float* __restrict__ mid_scales,       // [n_total_slots, inter_dim / 128]
    const uint8_t* __restrict__ codes,          // expert-strided u4 nibble planes
    const float* __restrict__ row_scales,       // expert-strided per-hidden-row f32 scales
    const float* __restrict__ colf,             // expert-strided per-128-K f32 factors (or nullptr)
    const int32_t* __restrict__ grp_exp_ids,    // [n_groups]
    const uint32_t* __restrict__ grp_counts,    // [n_groups] valid slots 1..=16
    const int32_t* __restrict__ grp_in_slots,   // [n_groups, 16] source mid slot indices
    const int32_t* __restrict__ grp_tok_ids,    // [n_groups, 16] (Wave 32B: ABI only —
                                                //  the slot store reads no token id)
    const float* __restrict__ grp_weights,      // [n_groups, 16] router weights
    float* __restrict__ out_slot_f32,           // [n_slots, hidden_dim] f32 per-slot plane
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ---------------------------------------------------------------------------
// Wave 37A — the 8-WAVE split-K twin of the exact grouped-M16 gate_up.
//
// The 4-wave kernel gives each workgroup (grid.x = inter_dim / 128, grid.y =
// n_active_groups) four waves that EACH walk the FULL K = 2048 twice (two
// 64-column halves x 16 128-K blocks x gate/up planes = 512 serial WMMA
// steps per wave). At the T=8 spec-verify pattern (~45 active groups ->
// 180 workgroups on 64 CUs) the per-wave serial latency dominates.
//
// This twin keeps the SAME grid and adds four waves: block 256 = eight
// Wave32 warps = four column waves (colw = wave & 3, owning the same 16
// columns per half as the 4-wave kernel) x two K halves (khalf = wave >> 2;
// khalf 0 walks 128-K blocks 0..7, khalf 1 walks 8..15 — the split never
// cuts a 128-K scale group). Every wave now walks HALF the serial K
// (256 WMMA steps), and the two K-half accumulator sets combine through
// one 8 KiB LDS plane before the SiLU * up + FWHT-128 epilogue — ZERO
// extra global buffers, ZERO atomics, ZERO extra launches (the Wave 28A
// reduction pattern applied to the grouped kernel).
//
// Fold order: acc = (blocks 0..7 partial) + (blocks 8..15 partial) — the
// pairwise reassociation of the old sequential 16-block f32 fold (within
// the 2e-2 parity tolerance; the CPU oracle folds in f64). Everything
// else — the column-chained tail-biting decode, the per-block i32/f32
// exact WMMA fold, the s_v plane, the FWHT + quantize epilogue — is the
// 4-wave kernel's code verbatim.
//
// Staging: 256 threads = 16 per token row x 8 B (uint2); 16 rows x 128 B
// land in one pass at pitch 136 B (the bank-conflict-free analysis of
// FERRITE_GX_PITCH_X is unchanged).
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w(
    const int8_t* __restrict__ x_i8,            // [n_tokens, k_dim] rotated i8 activations
    const float* __restrict__ x_scales,         // [n_tokens, k_dim / 128]
    const uint8_t* __restrict__ codes,          // expert-strided u4 nibble planes
    const float* __restrict__ row_scales,       // expert-strided per-row f32 scales
    const float* __restrict__ colf,             // expert-strided per-128-K f32 factors (or nullptr)
    const int32_t* __restrict__ grp_exp_ids,    // [n_groups]
    const uint32_t* __restrict__ grp_counts,    // [n_groups] valid tokens 1..=16
    const int32_t* __restrict__ grp_tok_ids,    // [n_groups, 16] token indices
    const int32_t* __restrict__ grp_out_slots,  // [n_groups, 16] destination mid slots
    int8_t* __restrict__ out_i8,                // [n_total_slots, inter_dim] rotated i8
    float* __restrict__ out_scales,             // [n_total_slots, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..7
    const uint32_t h = lane >> 4;                   // K half: 8 of the 16 K per WMMA step
    const uint32_t c = lane & 15u;                  // token row (A) / tile column (B)
    const uint32_t colw = wave & 3u;                // the wave's 16-column group
    const uint32_t khalf = wave >> 2;               // K half: 0 -> blocks 0..7, 1 -> 8..15

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;   // empty trailing group (fixed grid.y) exits in 1 cycle

    const uint32_t words_per_row = k_dim >> 3;      // 8 codes per u32 word
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;          // k_dim % 128 == 0
    // This wave's 128-K block range (the split never cuts a scale group;
    // an odd block count gives the upper half the remainder).
    const uint32_t kb_per = n_kblocks >> 1;
    const uint32_t kb_lo = khalf * kb_per;
    const uint32_t kb_hi = (khalf == 1u) ? n_kblocks : (kb_lo + kb_per);

    __shared__ float s_v[16 * FERRITE_GX_PITCH_V];
    // K-half reduction buffer for the UPPER half only: [token row
    // 0..15][128 columns][plane] = 16 * 128 * 2 = 4096 floats = 16 KiB.
    // The lower-half waves keep their partials in REGISTERS and add the
    // upper half's stored partials in the SiLU epilogue, so only one
    // buffer is needed (the trailing half-loop barrier orders its reuse).
    // The token-row dimension is what keeps the 16 lanes' acc[j] values
    // apart (an earlier layout without it collapsed every token row onto
    // the last writer's value).
    __shared__ float s_acc[16 * 128 * 2];

    // Cooperative staging geometry: 8 threads per token row, 16 B each
    // (uint4); the 128 threads of ONE khalf group cover all 16 rows in one
    // pass at pitch 136 B. Each khalf group stages its OWN kb stream into
    // its own buffer, because the two halves walk different 128-K blocks
    // concurrently. Rows past m_cnt clamp to the last valid token (their
    // accumulators are never stored).
    const uint32_t ltid = threadIdx.x & 127u;       // per-khalf-group thread id
    const uint32_t srow = ltid >> 3;                // 0..15
    const uint32_t scol = (ltid & 7u) * 16u;        // 0..112
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[2 * 16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[2 * 16];

    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
    const uint32_t col = blockIdx.x * 128u + half * 64u + colw * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    // Eight f32 accumulators per plane, FRESH PER HALF (the 4-wave
    // kernel's contract: each half's columns get their own dot sums;
    // hoisting these above the half loop would let half 1's folds
    // accumulate on top of half 0's).
    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        // Stage the group's 16 token rows x 128 K columns into THIS
        // khalf's LDS buffer + scales.
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + khalf * 16u * FERRITE_GX_PITCH_X + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (ltid < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(ltid, m_cnt - 1u)];
            s_xsc[khalf * 16u + ltid] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        // Sequential gate/up passes: one live shift-register + WMMA set.
        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            // Tail-biting: rows run0..run0+2 wrap their predecessor codes to
            // the run's last rows (row % 128 < d reads run's row 128 - d).
            constexpr uint32_t kTcqRows = 128u;     // the live gate_up trellis run length
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            // Wave 35A unroll-2 kept: two ks steps' W loads share one L2
            // latency exposure.
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {   // 8 x 16-K steps = one 128-K group
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + khalf * 16u * FERRITE_GX_PITCH_X + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

                const uint32_t woff = ((kb * 8u + ks) << 1) + h;
                const uint32_t W0 = w_words[o0 + woff];
                const uint32_t W1 = w_words[o1 + woff];
                const uint32_t W2 = w_words[o2 + woff];
                const uint32_t W3 = w_words[o3 + woff];
                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

                raw = ferrite_gx_i8_step(a_frag, b, raw);
            }

            // 128-K group boundary: fold raw[j] (token h*8+j x column col)
            // with the group's colf factor times this token's activation
            // scale; the row's f32 scale meets the sum once in the epilogue.
            const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[khalf * 16u + row_j], acc[j]);
            }
        }
        __syncthreads();   // s_x / s_xsc re-stage next block
    }

    // The upper K half stores its partial sums; the lower half keeps its
    // partials in registers and adds them in the SiLU epilogue. Slot =
    // (token row, column, plane): the token-row dimension is what keeps
    // the 16 lanes' acc[j] values apart.
    if (khalf == 1u) {
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const uint32_t cidx = colw * 16u + c;   // column inside the 128-group
        const uint32_t sbase = (row_j * 128u + cidx) * 2u;
        s_acc[sbase + 0u] = acc_g[j];
        s_acc[sbase + 1u] = acc_u[j];
    }
    }
    __syncthreads();

    // Combined SiLU * up epilogue for THIS half (Wave 28A pattern): waves
    // w < 4 (the LOWER half — their partials are in registers) add the
    // upper half's stored partials, apply the row scales folded per-block
    // (cf = colf * rs in the kb loop, the grouped kernel's contract), and
    // write the block's 16 x 128 v-plane. The trailing barrier orders the
    // s_acc reuse by the next half AND publishes s_v for pass 2.
    if (wave < 4u) {
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const uint32_t cidx = colw * 16u + c;
        const float g = acc_g[j] + s_acc[(row_j * 128u + cidx) * 2u + 0u];
        const float u = acc_u[j] + s_acc[(row_j * 128u + cidx) * 2u + 1u];
        const float v = (g / (1.0f + __expf(-g))) * u;
        s_v[row_j * FERRITE_GX_PITCH_V + half * 64u + colw * 16u + c] = v;
    }
    }
    __syncthreads();
    }   // half loop

    // Epilogue pass 2: one token row per wave at a time (the 4-wave
    // kernel's exact code; all eight waves participate).
    for (uint32_t m = wave; m < m_cnt; m += 8u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 42A — PROBE-ONLY dot-run twins + staging-skip twins.
//
// Target 1: the unsigned-bias sudot4 dot_run for the
// m_cnt <= 2 groups (~85-95% of the T=8 spec-verify distribution).
// Wave 38A's inline branch lost (~1.3x) because each wave looped 16
// output rows sequentially with a full wave32 shfl reduction per row;
// the reference `dot_run` (ferrite_moe_iqr.hip L124-209) instead gives every
// wave ONE column and reduces ONE value per token with a single
// wave32 reduction. These twins take that shape:
//
//   grid (inter_dim / 128, G) / (hidden_dim / 64, G), block 32 = ONE
//   wave. The wave's 16 lanes split K (h = lane >> 4, 8 K per lane per
//   16-K step — the SAME split the WMMA kernels use) and its 16 c-lanes
//   own the block's columns (gate_up: col = blockIdx.x*128 + half*64 + c
//   for BOTH 64-column halves; down: out_row = blockIdx.x*64 + c). Each
//   lane decodes its column's TrellisU4 stream once and dots it against
//   BOTH token rows with scalar int accumulation (exact: |sum| <= 128 *
//   127 * 127 < 2^24 per 128-K group), then ONE wave32 reduce per
//   (column, token) folds the K halves. Activations ride global x_i8 /
//   mid_i8 directly (the reference dot_run reads xrow from global too;
//   the 2-KiB token row stays L1-resident across the block's columns).
//
//   m_cnt <= 2 only (the probe fixtures and the future in-place branch
//   guard the rest to WMMA). The gate_up epilogue is the manifest
//   kernel's: v = SiLU(gate) * up into an s_v plane, then the per-token
//   ferrite_fwht128_wave32 + amax/127 quantize + plain store; rows >= m_cnt
//   never store. Bit-exactness contract: the same 2e-2 parity tolerance
//   as the WMMA path (the int dots agree exactly; only the f32 fold
//   order could differ, and it does not — one fmaf per 128-K group in
//   both paths).
//
// The `_stskip` twins are the manifest WMMA kernels with the cooperative
// s_x / s_xsc staging guarded to rows < m_cnt (the clamped duplicate
// rows past m_cnt re-stage the same last valid row 15x at m_cnt = 1).
// ---------------------------------------------------------------------------

// Shared decode helper: the lane's 8 TrellisU4 values of weight row
// `row` at K positions ks*16 + h*8 .. +7, from the four column-chained
// code words (rows r-3..r). Identical arithmetic to the manifest
// kernels' inline decode.
__device__ __forceinline__ void ferrite_w42_decode8(
    const uint32_t* __restrict__ p0, const uint32_t* __restrict__ p1,
    const uint32_t* __restrict__ p2, const uint32_t* __restrict__ p3,
    uint32_t woff,
    int (&q)[8]
) {
    const uint32_t W0 = p0[woff];
    const uint32_t W1 = p1[woff];
    const uint32_t W2 = p2[woff];
    const uint32_t W3 = p3[woff];
    q[0] = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[1] = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[2] = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[3] = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[4] = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[5] = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[6] = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    q[7] = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
}
// ============================================================================
// Wave 44A — PROBE-ONLY grouped-M16 twins (adjacent A/B in w44a_probe leg M).
//
// Target 2.1 (stskip): at T = 8 ~85-95% of groups carry m_cnt = 1..2, yet
// the manifest kernels stage ALL 16 rows every 128-K block — at m_cnt = 1
// the clamped duplicate re-stages the same last valid row 15x per block
// (the Wave 42A comment block planned these guards; the twins never
// materialized). The `_stskip` twins guard the cooperative s_x / s_xsc
// staging to rows < m_cnt. Rows past m_cnt read stale/garbage LDS, but
// their accumulators are never stored (gate_up: the SiLU pass writes
// s_v rows >= m_cnt that pass 2 never reads; down: the epilogue checks
// row_j < m_cnt), and garbage i8 A operands stay exact in i32 — the
// fold is |sum| <= 128*127*127 < 2^24 for ANY byte pair.
//
// Target 2.2 (ks-loop MLP): `_u4` raises the ks-loop pragma from
// unroll 2 to unroll 4 (four ks steps' W loads in flight); `_pf` keeps
// unroll 2 and adds an EXPLICIT next-iteration prefetch (the ks+1 W
// words load while the current decode + WMMA run). The unsigned-bias
// MAD item needs no twin: ferrite_trellis_mad_q IS (__umul24(state, A) + B)
// & 0x3F3F3F3F -> sudot4 -> -126, and the -126 bias is forced by the
// i8 B packing (bytesum(h) alone spans [0, 252] > i8 range).
//
// Target 2.2 (2-wave down): `..._2w` runs block 64 = TWO Wave32 warps;
// each block covers 32 hidden rows (grid.x = hidden_dim / 32) instead of
// 64. The per-wave serial K walk is unchanged; the block count doubles.
//
// All twins keep the manifest kernels' arithmetic verbatim (same decode,
// same fold order, same epilogues) -> bit-exact vs the manifest at every
// fixture. Gate budget: 0 B private segment, 0 VGPR/SGPR spills
// (manifest baselines: gate_up 95 VGPR / 11008 B LDS, down 107 VGPR /
// 2240 B LDS). Probe-only: NOT in the bundle's expected_kernels, loaded
// by w44a_probe through LoadedKernelTable::load_from_paths.
// ============================================================================

// ---- gate_up ks-loop variants (the manifest decode body verbatim) ----------

__device__ __forceinline__ void ferrite_w44_gu_ks_u2(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ w_words, uint32_t o0, uint32_t o1,
    uint32_t o2, uint32_t o3, uint32_t kb, ferrite_i8v& raw) {
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        const uint32_t woff = ((kb * 8u + ks) << 1) + h;
        const uint32_t W0 = w_words[o0 + woff];
        const uint32_t W1 = w_words[o1 + woff];
        const uint32_t W2 = w_words[o2 + woff];
        const uint32_t W3 = w_words[o3 + woff];
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
    }
}

__device__ __forceinline__ void ferrite_w44_gu_ks_u4(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ w_words, uint32_t o0, uint32_t o1,
    uint32_t o2, uint32_t o3, uint32_t kb, ferrite_i8v& raw) {
    #pragma unroll 4
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        const uint32_t woff = ((kb * 8u + ks) << 1) + h;
        const uint32_t W0 = w_words[o0 + woff];
        const uint32_t W1 = w_words[o1 + woff];
        const uint32_t W2 = w_words[o2 + woff];
        const uint32_t W3 = w_words[o3 + woff];
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
    }
}

__device__ __forceinline__ void ferrite_w44_gu_ks_pf(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ w_words, uint32_t o0, uint32_t o1,
    uint32_t o2, uint32_t o3, uint32_t kb, ferrite_i8v& raw) {
    // Prologue: ks = 0's weight words.
    uint32_t woff = ((kb * 8u) << 1) + h;
    uint32_t W0 = w_words[o0 + woff];
    uint32_t W1 = w_words[o1 + woff];
    uint32_t W2 = w_words[o2 + woff];
    uint32_t W3 = w_words[o3 + woff];
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        // Prefetch ks+1's words while this decode + WMMA run.
        uint32_t nW0 = 0, nW1 = 0, nW2 = 0, nW3 = 0;
        if (ks + 1u < 8u) {
            const uint32_t nwoff = ((kb * 8u + ks + 1u) << 1) + h;
            nW0 = w_words[o0 + nwoff];
            nW1 = w_words[o1 + nwoff];
            nW2 = w_words[o2 + nwoff];
            nW3 = w_words[o3 + nwoff];
        }
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
        W0 = nW0; W1 = nW1; W2 = nW2; W3 = nW3;
    }
}

// ---- Wave 47A: prefetch-depth-2 ks helpers (the w44 `_pf` body with a
// second lookahead stage). The w44a_probe verdicts were measured on
// SINGLE-expert fixtures (every group read the same 1 MiB expert, L2
// resident); the live T=8 verify reads ~45 DISTINCT experts (47 MiB of
// gate_up codes per layer), so DRAM latency dominates and one lookahead
// stage may not cover it. pf2 keeps TWO next steps' W words in flight
// (12 u32 registers, named scalars — no private segment). ----
__device__ __forceinline__ void ferrite_w47_gu_ks_pf2(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ w_words, uint32_t o0, uint32_t o1,
    uint32_t o2, uint32_t o3, uint32_t kb, ferrite_i8v& raw) {
    uint32_t w0 = ((kb * 8u) << 1) + h;
    uint32_t w1 = w0 + 2u;
    uint32_t W0 = w_words[o0 + w0], W1 = w_words[o1 + w0], W2 = w_words[o2 + w0], W3 = w_words[o3 + w0];
    uint32_t N0 = w_words[o0 + w1], N1 = w_words[o1 + w1], N2 = w_words[o2 + w1], N3 = w_words[o3 + w1];
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        uint32_t M0 = 0, M1 = 0, M2 = 0, M3 = 0;
        if (ks + 2u < 8u) {
            const uint32_t mwoff = ((kb * 8u + ks + 2u) << 1) + h;
            M0 = w_words[o0 + mwoff];
            M1 = w_words[o1 + mwoff];
            M2 = w_words[o2 + mwoff];
            M3 = w_words[o3 + mwoff];
        }
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
        W0 = N0; W1 = N1; W2 = N2; W3 = N3;
        N0 = M0; N1 = M1; N2 = M2; N3 = M3;
    }
}

__device__ __forceinline__ void ferrite_w47_dn_ks_pf2(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ p0, const uint32_t* __restrict__ p1,
    const uint32_t* __restrict__ p2, const uint32_t* __restrict__ p3,
    uint32_t kb, ferrite_i8v& raw) {
    uint32_t w0 = ((kb * 8u) << 1) + h;
    uint32_t w1 = w0 + 2u;
    uint32_t W0 = p0[w0], W1 = p1[w0], W2 = p2[w0], W3 = p3[w0];
    uint32_t N0 = p0[w1], N1 = p1[w1], N2 = p2[w1], N3 = p3[w1];
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        uint32_t M0 = 0, M1 = 0, M2 = 0, M3 = 0;
        if (ks + 2u < 8u) {
            const uint32_t mwoff = ((kb * 8u + ks + 2u) << 1) + h;
            M0 = p0[mwoff];
            M1 = p1[mwoff];
            M2 = p2[mwoff];
            M3 = p3[mwoff];
        }
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
        W0 = N0; W1 = N1; W2 = N2; W3 = N3;
        N0 = M0; N1 = M1; N2 = M2; N3 = M3;
    }
}

// ---- the gate_up template body (the manifest kernel's structure verbatim) --
// STSKIP 1: stage only rows < m_cnt. MODE: 0 = unroll 2, 1 = unroll 4,
// 2 = explicit prefetch, 3 = prefetch depth 2 (Wave 47A).
template <uint32_t STSKIP, uint32_t MODE>
__device__ __forceinline__ void ferrite_w44_gu_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t h = lane >> 4;
    const uint32_t c = lane & 15u;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t words_per_row = k_dim >> 3;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;

    __shared__ float s_v[16 * FERRITE_GX_PITCH_V];

    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
    const uint32_t col = blockIdx.x * 128u + half * 64u + wave * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    const uint32_t srow = threadIdx.x >> 3;
    const uint32_t scol = (threadIdx.x & 7u) * 16u;
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < n_kblocks; ++kb) {
        if constexpr (STSKIP) {
            if (srow < m_cnt) {
                const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
                *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
            }
            if (threadIdx.x < m_cnt) {
                const int32_t tok_s = grp_tok_ids[group * 16u + threadIdx.x];
                s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
            }
        } else {
            const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
            *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
            if (threadIdx.x < 16u) {
                const int32_t tok_s = grp_tok_ids[group * 16u + min(threadIdx.x, m_cnt - 1u)];
                s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            constexpr uint32_t kTcqRows = 128u;
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            if constexpr (MODE == 1) {
                ferrite_w44_gu_ks_u4(s_x, c, h, w_words, o0, o1, o2, o3, kb, raw);
            } else if constexpr (MODE == 2) {
                ferrite_w44_gu_ks_pf(s_x, c, h, w_words, o0, o1, o2, o3, kb, raw);
            } else if constexpr (MODE == 3) {
                ferrite_w47_gu_ks_pf2(s_x, c, h, w_words, o0, o1, o2, o3, kb, raw);
            } else {
                ferrite_w44_gu_ks_u2(s_x, c, h, w_words, o0, o1, o2, o3, kb, raw);
            }

            const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float g = acc_g[j];
        const float v = (g / (1.0f + __expf(-g))) * acc_u[j];
        s_v[row_j * FERRITE_GX_PITCH_V + half * 64u + wave * 16u + c] = v;
    }
    __syncthreads();
    }

    for (uint32_t m = wave; m < m_cnt; m += 4u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

#define FERRITE_W44_GU_ARGS \
    const int8_t* __restrict__ x_i8, \
    const float* __restrict__ x_scales, \
    const uint8_t* __restrict__ codes, \
    const float* __restrict__ row_scales, \
    const float* __restrict__ colf, \
    const int32_t* __restrict__ grp_exp_ids, \
    const uint32_t* __restrict__ grp_counts, \
    const int32_t* __restrict__ grp_tok_ids, \
    const int32_t* __restrict__ grp_out_slots, \
    int8_t* __restrict__ out_i8, \
    float* __restrict__ out_scales, \
    uint32_t k_dim, \
    uint32_t inter_dim, \
    uint64_t exp_stride_bytes

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_stskip(FERRITE_W44_GU_ARGS) {
    ferrite_w44_gu_body<1u, 0u>(x_i8, x_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_u4(FERRITE_W44_GU_ARGS) {
    ferrite_w44_gu_body<0u, 1u>(x_i8, x_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_pf(FERRITE_W44_GU_ARGS) {
    ferrite_w44_gu_body<0u, 2u>(x_i8, x_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        k_dim, inter_dim, exp_stride_bytes);
}

// ---- Wave 47A probe-only twins: prefetch depth 2 and the stskip+pf
// combination (w44a measured stskip winning the low-group fixtures and
// pf winning the mixed fixtures; nobody combined them, and every w44a
// fixture was single-expert — the live T=8 shape reads distinct
// experts per group). ----

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_pf2(FERRITE_W44_GU_ARGS) {
    ferrite_w44_gu_body<0u, 3u>(x_i8, x_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_stskip_pf(FERRITE_W44_GU_ARGS) {
    ferrite_w44_gu_body<1u, 2u>(x_i8, x_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        k_dim, inter_dim, exp_stride_bytes);
}

// ---- down ks-loop variants (the manifest decode body verbatim) ------------

__device__ __forceinline__ void ferrite_w44_dn_ks_u2(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ p0, const uint32_t* __restrict__ p1,
    const uint32_t* __restrict__ p2, const uint32_t* __restrict__ p3,
    uint32_t kb, ferrite_i8v& raw) {
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        const uint32_t woff = ((kb * 8u + ks) << 1) + h;
        const uint32_t W0 = p0[woff];
        const uint32_t W1 = p1[woff];
        const uint32_t W2 = p2[woff];
        const uint32_t W3 = p3[woff];
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
    }
}

__device__ __forceinline__ void ferrite_w44_dn_ks_u4(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ p0, const uint32_t* __restrict__ p1,
    const uint32_t* __restrict__ p2, const uint32_t* __restrict__ p3,
    uint32_t kb, ferrite_i8v& raw) {
    #pragma unroll 4
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        const uint32_t woff = ((kb * 8u + ks) << 1) + h;
        const uint32_t W0 = p0[woff];
        const uint32_t W1 = p1[woff];
        const uint32_t W2 = p2[woff];
        const uint32_t W3 = p3[woff];
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
    }
}

__device__ __forceinline__ void ferrite_w44_dn_ks_pf(
    const int8_t* __restrict__ s_x, uint32_t c, uint32_t h,
    const uint32_t* __restrict__ p0, const uint32_t* __restrict__ p1,
    const uint32_t* __restrict__ p2, const uint32_t* __restrict__ p3,
    uint32_t kb, ferrite_i8v& raw) {
    uint32_t woff = ((kb * 8u) << 1) + h;
    uint32_t W0 = p0[woff];
    uint32_t W1 = p1[woff];
    uint32_t W2 = p2[woff];
    uint32_t W3 = p3[woff];
    #pragma unroll 2
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
            s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
        uint32_t nW0 = 0, nW1 = 0, nW2 = 0, nW3 = 0;
        if (ks + 1u < 8u) {
            const uint32_t nwoff = ((kb * 8u + ks + 1u) << 1) + h;
            nW0 = p0[nwoff];
            nW1 = p1[nwoff];
            nW2 = p2[nwoff];
            nW3 = p3[nwoff];
        }
        ferrite_i2v b;
        const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
        raw = ferrite_gx_i8_step(a_frag, b, raw);
        W0 = nW0; W1 = nW1; W2 = nW2; W3 = nW3;
    }
}

// ---- the down template body (the manifest kernel's structure verbatim) ----
template <uint32_t STSKIP, uint32_t MODE>
__device__ __forceinline__ void ferrite_w44_dn_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t h = lane >> 4;
    const uint32_t c = lane & 15u;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    const uint32_t srow = threadIdx.x >> 3;
    const uint32_t scol = (threadIdx.x & 7u) * 16u;
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        if constexpr (STSKIP) {
            if (srow < m_cnt) {
                const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
                *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
            }
            if (threadIdx.x < m_cnt) {
                const int32_t slot_s = grp_in_slots[group * 16u + threadIdx.x];
                s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
            }
        } else {
            const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
            *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
            if (threadIdx.x < 16u) {
                const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
                s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
            }
        }
        __syncthreads();

        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

        if constexpr (MODE == 1) {
            ferrite_w44_dn_ks_u4(s_x, c, h, p0, p1, p2, p3, kb, raw);
        } else if constexpr (MODE == 2) {
            ferrite_w44_dn_ks_pf(s_x, c, h, p0, p1, p2, p3, kb, raw);
        } else if constexpr (MODE == 3) {
            ferrite_w47_dn_ks_pf2(s_x, c, h, p0, p1, p2, p3, kb, raw);
        } else {
            ferrite_w44_dn_ks_u2(s_x, c, h, p0, p1, p2, p3, kb, raw);
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[j] * w;
        }
    }
}

#define FERRITE_W44_DN_ARGS \
    const int8_t* __restrict__ mid_i8, \
    const float* __restrict__ mid_scales, \
    const uint8_t* __restrict__ codes, \
    const float* __restrict__ row_scales, \
    const float* __restrict__ colf, \
    const int32_t* __restrict__ grp_exp_ids, \
    const uint32_t* __restrict__ grp_counts, \
    const int32_t* __restrict__ grp_in_slots, \
    const int32_t* __restrict__ grp_tok_ids, \
    const float* __restrict__ grp_weights, \
    float* __restrict__ out_slot_f32, \
    uint32_t hidden_dim, \
    uint32_t inter_dim, \
    uint64_t exp_stride_bytes

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_stskip(FERRITE_W44_DN_ARGS) {
    ferrite_w44_dn_body<1u, 0u>(mid_i8, mid_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_in_slots, grp_tok_ids, grp_weights, out_slot_f32,
        hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_u4(FERRITE_W44_DN_ARGS) {
    ferrite_w44_dn_body<0u, 1u>(mid_i8, mid_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_in_slots, grp_tok_ids, grp_weights, out_slot_f32,
        hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_pf(FERRITE_W44_DN_ARGS) {
    ferrite_w44_dn_body<0u, 2u>(mid_i8, mid_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_in_slots, grp_tok_ids, grp_weights, out_slot_f32,
        hidden_dim, inter_dim, exp_stride_bytes);
}

// ---- Wave 47A probe-only down twins (see the gate_up pair above). ----

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_pf2(FERRITE_W44_DN_ARGS) {
    ferrite_w44_dn_body<0u, 3u>(mid_i8, mid_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_in_slots, grp_tok_ids, grp_weights, out_slot_f32,
        hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_stskip_pf(FERRITE_W44_DN_ARGS) {
    ferrite_w44_dn_body<1u, 2u>(mid_i8, mid_scales, codes, row_scales, colf, grp_exp_ids,
        grp_counts, grp_in_slots, grp_tok_ids, grp_weights, out_slot_f32,
        hidden_dim, inter_dim, exp_stride_bytes);
}

// ---- the 2-wave down twin: block 64 = two Wave32 warps, grid.x =
// hidden_dim / 32 (32 hidden rows per block). Staging: 4 threads per slot
// row x 32 B each (two uint4) covers the 16 rows with 64 threads.
extern "C" __global__ __launch_bounds__(64)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_2w(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..1
    const uint32_t h = lane >> 4;
    const uint32_t c = lane & 15u;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t out_row = blockIdx.x * 32u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    // 4 threads per slot row x 32 B (two uint4) = 16 rows with 64 threads.
    const uint32_t srow = threadIdx.x >> 2;          // 0..15
    const uint32_t scol = (threadIdx.x & 3u) * 32u;  // 0, 32, 64, 96
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        const uint4 v1 = *reinterpret_cast<const uint4*>(x_src + kb * 128u + 16u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v0;
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol + 16u) = v1;
        if (threadIdx.x < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
        }
        __syncthreads();

        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w44_dn_ks_u2(s_x, c, h, p0, p1, p2, p3, kb, raw);

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[j] * w;
        }
    }
}
// ---------------------------------------------------------------------------
// Wave 48A — PROBE-ONLY occupancy twins (w48a_probe legs M1/M2 A/B).
//
// M1: `..._gate_up_grouped_m16_exact_8w_l2` — the 8w split-K kernel
// RE-BODIED for 2 WGs/CU. The manifest 8w carries 29,632 B of LDS
// (s_v 8,768 + s_acc 16,384 + s_x 2x2,176 + s_xsc 128) -> 1 WG/CU.
// Two observations shrink it:
//   1. s_acc only ever holds ONE 64-column half at a time (cidx =
//      colw*16 + c is 0..63 inside the half loop) while its layout
//      reserves 128 columns -> 8 KiB of the 16 KiB plane is dead.
//   2. s_v (written after the s_acc reads) and s_acc (dead after those
//      reads) never live at the same time -> one __shared__ union.
// The twin instead runs the SINGLE-PASS 8-column-wave form: colw =
// wave (8 x 16 = the FULL 128-column tile in one pass), NO K split, NO
// s_acc at all (every column's gate+up accumulators stay in the owning
// wave's registers; the SiLU * up combine needs no cross-wave traffic).
// LDS = s_v 8,768 + s_x 2,176 + s_xsc 64 = 11,008 B <= 16 KiB. The
// measured VGPR count decides whether 2 WGs/CU actually co-schedule.
// Same grid (inter_dim/128, groups), same 14-arg ABI, same fold order
// per column (blocks 0..15 sequential, gate then up) -> the out planes
// are BIT-EXACT vs the manifest 8w by construction (the probe still
// diffs them).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w_l2(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..7
    const uint32_t h = lane >> 4;                   // K half of the WMMA step
    const uint32_t c = lane & 15u;                  // token row (A) / tile column (B)
    const uint32_t colw = wave;                     // the wave's 16-column group

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t words_per_row = k_dim >> 3;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;

    __shared__ float s_v[16 * FERRITE_GX_PITCH_V];
    // Cooperative staging: 256 threads = 16 token rows x 16 threads x 8 B
    // (uint2) = the full 16 x 128 B tile in ONE pass at pitch 136 B.
    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    const uint32_t srow = threadIdx.x >> 4;          // 0..15
    const uint32_t scol = (threadIdx.x & 15u) * 8u;  // 0..120
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    const uint32_t col = blockIdx.x * 128u + colw * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
        const uint2 v = *reinterpret_cast<const uint2*>(x_src + kb * 128u);
        *reinterpret_cast<uint2*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            constexpr uint32_t kTcqRows = 128u;
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

                const uint32_t woff = ((kb * 8u + ks) << 1) + h;
                const uint32_t W0 = w_words[o0 + woff];
                const uint32_t W1 = w_words[o1 + woff];
                const uint32_t W2 = w_words[o2 + woff];
                const uint32_t W3 = w_words[o3 + woff];
                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

                raw = ferrite_gx_i8_step(a_frag, b, raw);
            }

            const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
            }
        }
        __syncthreads();
    }

    // Combined SiLU * up epilogue — every (row, column) pair lives in the
    // OWNING wave's registers (no cross-wave reduction, no s_acc).
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float g = acc_g[j];
        const float u = acc_u[j];
        const float v = (g / (1.0f + __expf(-g))) * u;
        s_v[row_j * FERRITE_GX_PITCH_V + colw * 16u + c] = v;
    }
    __syncthreads();

    // Epilogue pass 2: one token row per wave at a time (the 8w kernel's
    // exact code; all eight waves participate).
    for (uint32_t m = wave; m < m_cnt; m += 8u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// M2: `..._down_grouped_m16_exact_4w` — the manifest 4-wave down kernel
// (block 128, each wave owns 16 of the block's 64 hidden rows and walks
// ALL 16 128-K groups) re-bodied as a 256-thread 2-way K-split: waves
// 0..3 = khalf 0 (blocks 0..7), waves 4..7 = khalf 1 (blocks 8..15);
// the row ownership is UNCHANGED (rowwave = wave & 3, the same
// out_row = blockIdx.x*64 + rowwave*16 + c). Each wave's serial K walk
// halves (8 vs 16 blocks) — the w37a/w47a gate_up 8w lever applied to
// the down kernel. The upper-half partials ride ONE 4-KiB s_acc plane
// ([rowwave][lane][j] = 4 * 32 * 8 f32); the lower half adds them in
// the epilogue (the gate_up 8w pattern). Fold order = (blocks 0..7) +
// (blocks 8..15) — the same pairwise reassociation as the gate_up 8w
// (2e-2 chained-vs-oracle parity, NOT bit-exact vs the manifest).
// Same grid (hidden/64, groups), same 14-arg ABI. LDS = s_x 2x2,176 +
// s_xsc 2x64 + s_acc 4,096 = 8,704 B.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_4w(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..7
    const uint32_t h = lane >> 4;                   // K half of the WMMA step
    const uint32_t c = lane & 15u;                  // slot row (A) / tile column (B)
    const uint32_t khalf = wave >> 2;               // 0 -> blocks 0..7, 1 -> 8..15
    const uint32_t rowwave = wave & 3u;             // the 16-row owner (as in the 4-wave kernel)

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t out_row = blockIdx.x * 64u + rowwave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    // Per-khalf staging geometry: 128 threads = 16 slot rows x 8 threads
    // x 16 B (uint4), the manifest down kernel's one-pass form.
    const uint32_t ltid = threadIdx.x & 127u;
    const uint32_t srow = ltid >> 3;                // 0..15
    const uint32_t scol = (ltid & 7u) * 16u;        // 0..112
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[2 * 16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[2 * 16];
    __shared__ float s_acc[4 * 32 * 8];             // upper-half partials

    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t kb_per = n_groups >> 1;
    const uint32_t kb_lo = khalf * kb_per;
    const uint32_t kb_hi = (khalf == 1u) ? n_groups : (kb_lo + kb_per);

    #pragma unroll 1
    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + khalf * 16u * FERRITE_GX_PITCH_X + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (ltid < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(ltid, m_cnt - 1u)];
            s_xsc[khalf * 16u + ltid] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
        }
        __syncthreads();

        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                s_x + khalf * 16u * FERRITE_GX_PITCH_X + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

            const uint32_t woff = ((kb * 8u + ks) << 1) + h;
            const uint32_t W0 = p0[woff];
            const uint32_t W1 = p1[woff];
            const uint32_t W2 = p2[woff];
            const uint32_t W3 = p3[woff];
            ferrite_i2v b;
            const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
            b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

            raw = ferrite_gx_i8_step(a_frag, b, raw);
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[khalf * 16u + row_j], acc[j]);
        }
        __syncthreads();
    }

    // Upper-half partials to LDS; the lower half adds them (the gate_up
    // 8w pattern). Slot = (rowwave, lane, j).
    if (khalf == 1u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_acc[(rowwave * 32u + lane) * 8u + j] = acc[j];
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float a = (khalf == 0u)
            ? (acc[j] + s_acc[(rowwave * 32u + lane) * 8u + j])
            : acc[j];
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = a * w;
        }
    }
}
// ---------------------------------------------------------------------------
// Wave 49A — PROBE-ONLY narrow-M (m_cnt <= 4) scalar dot twins.
//
// Forensics (ferrite_moe_iqr.hip + ferrite_moe.hip, read
// 2026-12-17): the baseline decode band runs its T=8 verify on a RUN-AWARE
// grid — grid.x = sorted-row slots (T), grid.y = narrow N strips — with
// block 256 (gate_up PAIRS: KW=4 K-split waves x RTB=2, 145-148 VGPR,
// 8.7-17.4 KiB LDS) and block 128 (down: moe_down_dec_kernel, 110-112
// VGPR, 11.5 KiB LDS): 2048 / 2208 workgroups per launch, runs of 1-2
// rows take a sudot4 `dot_run` GEMV path with NO LDS staging and NO WMMA
// M-lane waste. The manifest 8w gate_up instead runs grid (4, max_groups)
// = 256 WGs at 102 VGPR + 29.6 KiB LDS (1 WG/CU) with a 16-row WMMA tile
// for m_cnt = 1..3 (87.5-93.75% of M wasted). Wave 42A's 1-wave dot twin
// lost (WMMA/dot 0.555-0.633) at 139/125 VGPR on SINGLE-expert L2-resident
// fixtures; the baseline evidence says the dot path wins when the grid is
// wide and the per-lane serial chain is short. These twins test that:
//
//   _nm4 gate_up: block 128 = four waves; wave = a 32-column slice of the
//     block's 128-column FWHT group; LANE = one intermediate column, full
//     K walk, exact int dots per 128-K group folded once per token (the
//     manifest's fold shape -> BIT-EXACT vs the 4-wave manifest order).
//     m_cnt <= 4 guard; the trailing 8w launch covers m_cnt 5..16.
//   _nm8 gate_up: block 256 = four 32-column quarter-waves x two K halves
//     (the baseline in-wave K split); s_acc 4 KiB partial-sum plane; the
//     khalf fold reassociates the f32 (2e-2 parity, NOT bit-exact).
//   _nm4 down: block 128 = four waves; wave = 16 hidden rows; lane =
//     (row c, K half h); per-slot exact int dots folded per 128-K group
//     (the manifest's fold shape -> BIT-EXACT vs the manifest down).
//
// All three keep the manifest 14-arg ABI and the epilogues verbatim
// (gate_up: s_v + fwht128 + amax/127 quantize; down: plain weighted
// store). LDS: gate_up s_v 2,188 B (+ s_acc 4,096 for _nm8); down none.
// Probe-only: NOT in expected_kernels; loaded by w49a_probe through
// LoadedKernelTable::load_from_paths.
// ---------------------------------------------------------------------------

// ---- Wave 49A gate_up narrow-M, 4 waves (lane = column, full K) ----------
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_nm4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u || m_cnt > 4u) return;          // the trailing 8w launch covers 5..16

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t words_per_row = k_dim >> 3;
    const uint32_t n_kblocks = k_dim >> 7;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);

    // This lane's ONE intermediate column and its gate/up weight rows.
    const uint32_t col = blockIdx.x * 128u + wave * 32u + lane;

    // Token rows ride global x_i8 directly (the 4 x 2-KiB rows stay
    // L1-resident across the block's columns; the Wave 42A twin pattern).
    // Clamp to the last valid token (entries past m_cnt may be garbage;
    // the manifest kernels clamp the same way). u32 BYTE offsets keep the
    // four token rows in 4 VGPRs instead of 4 pointer pairs.
    const uint32_t tm = m_cnt - 1u;
    const uint32_t xoff[4] = {
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(0u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(1u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(2u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(3u, tm)]) * k_dim,
    };
    const uint32_t xs_off[4] = {
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(0u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(1u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(2u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(3u, tm)]) * n_kblocks,
    };

    // v = SiLU(gate) * up plane: m_cnt rows x the block's 128 columns
    // (the manifest epilogue's pitch; rows >= m_cnt never store).
    __shared__ float s_v[4 * FERRITE_GX_PITCH_V];

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // ONE decode feeds BOTH planes: the gate and up rows share the
    // column-chained woff stream position; only the row pointers differ.
    // The per-plane f32 fold keeps the manifest's kb-ascending order
    // (gate folds first, then up — the 4-wave manifest's association).
    for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
        const float cfg = (colf != nullptr ? cf_exp[kb] : 1.0f);
        int dg[4] = {0, 0, 0, 0};
        int du[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            #pragma unroll
            for (uint32_t hh = 0u; hh < 2u; ++hh) {
                const uint32_t woff = ((kb * 8u + ks) << 1) + hh;
                const uint32_t rg = col;
                const uint32_t ru = col + inter_dim;
                constexpr uint32_t kTcqRows = 128u;
                const uint32_t r1 = (rg % kTcqRows) >= 1u ? (rg - 1u) : (rg - 1u + kTcqRows);
                const uint32_t r2 = (rg % kTcqRows) >= 2u ? (rg - 2u) : (rg - 2u + kTcqRows);
                const uint32_t r3 = (rg % kTcqRows) >= 3u ? (rg - 3u) : (rg - 3u + kTcqRows);
                const uint32_t og0 = rg * words_per_row;
                const uint32_t og1 = r1 * words_per_row;
                const uint32_t og2 = r2 * words_per_row;
                const uint32_t og3 = r3 * words_per_row;
                const uint32_t ou0 = ru * words_per_row;
                const uint32_t ou1 = ((ru % kTcqRows) >= 1u ? (ru - 1u) : (ru - 1u + kTcqRows)) * words_per_row;
                const uint32_t ou2 = ((ru % kTcqRows) >= 2u ? (ru - 2u) : (ru - 2u + kTcqRows)) * words_per_row;
                const uint32_t ou3 = ((ru % kTcqRows) >= 3u ? (ru - 3u) : (ru - 3u + kTcqRows)) * words_per_row;
                int q[8];
                ferrite_w42_decode8(w_words + og0, w_words + og1, w_words + og2, w_words + og3, woff, q);
                int q2[8];
                ferrite_w42_decode8(w_words + ou0, w_words + ou1, w_words + ou2, w_words + ou3, woff, q2);
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const int8_t* xg = x_i8 + xoff[m] + kb * 128u + ks * 16u + hh * 8u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dg[m] += q[j] * (int)xg[j];
                        du[m] += q2[j] * (int)xg[j];
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            ag[m] = fmaf(static_cast<float>(dg[m]), cfg * rs_exp[col] * x_scales[xs_off[m] + kb], ag[m]);
            au[m] = fmaf(static_cast<float>(du[m]), cfg * rs_exp[col + inter_dim] * x_scales[xs_off[m] + kb], au[m]);
        }
    }

    // SiLU * up for this lane's column (one lane owns the column, so the
    // store is unconditional for rows < m_cnt).
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        if (m < m_cnt) {
            const float g = ag[m];
            const float v = (g / (1.0f + __expf(-g))) * au[m];
            s_v[m * FERRITE_GX_PITCH_V + wave * 32u + lane] = v;
        }
    }
    __syncthreads();

    // Epilogue pass 2: the manifest kernel's verbatim (one token row per
    // wave at a time; all four waves participate).
    for (uint32_t m = wave; m < m_cnt; m += 4u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

// ---- Wave 49A gate_up narrow-M, 8 waves (4 column quarters x 2 K halves) --
//
// The baseline in-wave K split: wave = (quarter q = wave >> 1, K half
// kh = wave & 1); each lane owns one column of its quarter and walks
// HALF the K (8 of the 16 128-K blocks... no: the kh split takes whole
// 128-K blocks, kh 0 -> blocks 0..7, kh 1 -> 8..15, so no scale group is
// cut). The upper half stores its per-(column, token) partials through
// one 4-KiB s_acc plane; the lower half adds them and runs the manifest
// SiLU + fwht + quantize epilogue. The khalf fold REASSOCIATES the f32
// accumulation (2e-2 chained-vs-oracle parity, NOT bit-exact vs _nm4).
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_nm8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..7
    const uint32_t q = wave >> 1;                   // 32-column quarter 0..3
    const uint32_t kh = wave & 1u;                  // K half: 0 -> blocks 0..7, 1 -> 8..15
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u || m_cnt > 4u) return;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t words_per_row = k_dim >> 3;
    const uint32_t n_kblocks = k_dim >> 7;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);

    const uint32_t col = blockIdx.x * 128u + q * 32u + lane;

    // Clamp to the last valid token; u32 BYTE offsets (4 VGPRs per plane).
    const uint32_t tm = m_cnt - 1u;
    const uint32_t xoff[4] = {
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(0u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(1u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(2u, tm)]) * k_dim,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(3u, tm)]) * k_dim,
    };
    const uint32_t xs_off[4] = {
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(0u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(1u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(2u, tm)]) * n_kblocks,
        static_cast<uint32_t>(grp_tok_ids[group * 16u + min(3u, tm)]) * n_kblocks,
    };

    __shared__ float s_v[4 * FERRITE_GX_PITCH_V];
    // Upper-half partials: [token][quarter*32+lane][2 planes] f32 =
    // 4 * 128 * 2 = 1024 f32 = 4 KiB.
    __shared__ float s_acc[4 * 128 * 2];

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t kb_per = n_kblocks >> 1;
    const uint32_t kb_lo = kh * kb_per;
    const uint32_t kb_hi = (kh == 1u) ? n_kblocks : (kb_lo + kb_per);

    // Shared-x fold (the _nm4 body): one x load feeds both planes; the
    // gate/up row pointers differ. Per-plane f32 folds keep the manifest's
    // kb-ascending association within each K half.
    const uint32_t rg = col;
    const uint32_t ru = col + inter_dim;
    constexpr uint32_t kTcqRows = 128u;
    const uint32_t og0 = rg * words_per_row;
    const uint32_t og1 = ((rg % kTcqRows) >= 1u ? (rg - 1u) : (rg - 1u + kTcqRows)) * words_per_row;
    const uint32_t og2 = ((rg % kTcqRows) >= 2u ? (rg - 2u) : (rg - 2u + kTcqRows)) * words_per_row;
    const uint32_t og3 = ((rg % kTcqRows) >= 3u ? (rg - 3u) : (rg - 3u + kTcqRows)) * words_per_row;
    const uint32_t ou0 = ru * words_per_row;
    const uint32_t ou1 = ((ru % kTcqRows) >= 1u ? (ru - 1u) : (ru - 1u + kTcqRows)) * words_per_row;
    const uint32_t ou2 = ((ru % kTcqRows) >= 2u ? (ru - 2u) : (ru - 2u + kTcqRows)) * words_per_row;
    const uint32_t ou3 = ((ru % kTcqRows) >= 3u ? (ru - 3u) : (ru - 3u + kTcqRows)) * words_per_row;
    const float rsg = rs_exp[rg];
    const float rsu = rs_exp[ru];

    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        const float cfg = (colf != nullptr ? cf_exp[kb] : 1.0f);
        int dg[4] = {0, 0, 0, 0};
        int du[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            #pragma unroll
            for (uint32_t hh = 0u; hh < 2u; ++hh) {
                const uint32_t woff = ((kb * 8u + ks) << 1) + hh;
                int q[8];
                ferrite_w42_decode8(w_words + og0, w_words + og1, w_words + og2, w_words + og3, woff, q);
                int q2[8];
                ferrite_w42_decode8(w_words + ou0, w_words + ou1, w_words + ou2, w_words + ou3, woff, q2);
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const int8_t* xg = x_i8 + xoff[m] + kb * 128u + ks * 16u + hh * 8u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dg[m] += q[j] * (int)xg[j];
                        du[m] += q2[j] * (int)xg[j];
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            ag[m] = fmaf(static_cast<float>(dg[m]), cfg * rsg * x_scales[xs_off[m] + kb], ag[m]);
            au[m] = fmaf(static_cast<float>(du[m]), cfg * rsu * x_scales[xs_off[m] + kb], au[m]);
        }
    }

    // The upper K half stores its partials; the lower half combines and
    // runs the epilogue (the 8w kernel's reduction pattern).
    if (kh == 1u) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t sbase = (m * 128u + q * 32u + lane) * 2u;
            s_acc[sbase + 0u] = ag[m];
            s_acc[sbase + 1u] = au[m];
        }
    }
    __syncthreads();

    if (kh == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (m < m_cnt) {
                const uint32_t sbase = (m * 128u + q * 32u + lane) * 2u;
                const float g = ag[m] + s_acc[sbase + 0u];
                const float u = au[m] + s_acc[sbase + 1u];
                const float v = (g / (1.0f + __expf(-g))) * u;
                s_v[m * FERRITE_GX_PITCH_V + q * 32u + lane] = v;
            }
        }
    }
    __syncthreads();

    // Epilogue pass 2: the manifest kernel's verbatim (eight waves).
    for (uint32_t m = wave; m < m_cnt; m += 8u) {
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + blockIdx.x * 128u;
        const float* v_row = s_v + m * FERRITE_GX_PITCH_V + lane * 4u;
        float v0 = v_row[0], v1 = v_row[1], v2 = v_row[2], v3 = v_row[3];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(o_row + lane * 4u) = packed;
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + blockIdx.x] = denom / 127.0f;
        }
    }
}

// ---- Wave 49A down narrow-M (lane = (row, K half), full slots) ------------
//
// Block 128 = four waves; a wave owns 16 hidden rows (out_row =
// blockIdx.x*64 + wave*16 + c); lane = (c, h): c = the hidden row, h =
// the K half of each 16-K step (the manifest's lane map). Per 128-K group
// the lane's exact int dot for slot m is folded once with cf * mid scale
// — the manifest down's fold shape, so the out plane is BIT-EXACT vs the
// manifest. m_cnt <= 4 guard; the trailing manifest launch covers 5..16.
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_nm4(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t h = lane >> 4;                   // K half
    const uint32_t c = lane & 15u;                  // hidden row within the wave
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u || m_cnt > 4u) return;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    // Tail-biting wrap for the run's first rows (run length 256).
    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    const uint32_t tm = m_cnt - 1u;
    const int32_t islot[4] = {
        grp_in_slots[group * 16u + min(0u, tm)],
        grp_in_slots[group * 16u + min(1u, tm)],
        grp_in_slots[group * 16u + min(2u, tm)],
        grp_in_slots[group * 16u + min(3u, tm)],
    };
    const int8_t* mrow[4];
    const float* mscrow[4];
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        mrow[m] = mid_i8 + static_cast<uint64_t>(islot[m]) * inter_dim;
        mscrow[m] = mid_scales + static_cast<uint64_t>(islot[m]) * n_groups;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0u; kb < n_groups; ++kb) {
        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        int d[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t woff = ((kb * 8u + ks) << 1) + h;
            int q[8];
            ferrite_w42_decode8(p0, p1, p2, p3, woff, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const int8_t* xb = mrow[m] + kb * 128u + ks * 16u + h * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    d[m] += q[j] * (int)xb[j];
                }
            }
        }
        // The K-half fold: lanes (c, h=0) and (c, h=1) share the row; ONE
        // shfl_xor(16) adds the halves (exact int), then the manifest's
        // per-group f32 fold with the per-slot mid scale.
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            d[m] += __shfl_xor(d[m], 16, 32);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            acc[m] = fmaf(static_cast<float>(d[m]), cf * mscrow[m][kb], acc[m]);
        }
    }

    // Epilogue: the manifest down's plain weighted store (one slot row
    // per m; rows >= m_cnt skip).
    #pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        if (m < m_cnt) {
            const int32_t slot = islot[m];
            const float w = grp_weights[group * 16u + m];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[m] * w;
        }
    }
}
// ---------------------------------------------------------------------------
// Wave 50A — PROBE-ONLY wide-grid decoupled gate_up twins + the L2-resident
// fwht128+quant kernel (w50a_probe leg D1 A/B).
//
// The Wave 49A forensics: the manifest fused 8w gate_up couples fwht128 +
// quant_i8 into the GEMM epilogue, which forces N_TILE = 128 -> grid.x = 4
// (256 WGs at T8-G45) and 29.6 KiB LDS -> 1 WG/CU. The baseline instead
// writes BF16 (silu(gate)*up) and runs a SEPARATE fwht+quant launch: the
// decoupling lets the GEMM take a wide grid (N_TILE 32/16, K-split waves)
// at <= 12 KiB LDS -> 2-4 WGs/CU and 4-8x more workgroups with a 4x shorter
// serial K walk. The bf16 mid plane is T * 8 * 512 * 2 B = 64 KiB at T = 8
// (256 KiB at T = 32) — 0.1% of the 64 MiB L2/Infinity Cache, never HBM.
//
//   ..._exact_wg32 — grid (inter_dim / 32, G), block 128 = two 16-column
//     waves x two K halves (each wave walks HALF the 16 128-K blocks, the
//     8w's split). LDS = s_x 2x2176 + s_xsc 128 + s_acc 4096 = 8,576 B.
//   ..._exact_wg16 — grid (inter_dim / 16, G), block 128 = ONE 16-column
//     wave x FOUR K quarters (4 blocks each). LDS = 4352 + 128 + 2048 =
//     6,528 B.
//
// Both write `out_bf16[slot * inter_dim + col] = bf16(SiLU(gate) * up)` —
// the 8w epilogue's v plane as BF16 instead of i8 — and NOTHING else: the
// per-128-column fwht128 + amax/127 quantize moves to
//   ferrite_moe_mid_fwht128_quant_i8 — grid (n_slots, 1), block 128; wave w
//   owns the slot's w-th 128-column group (the 8w epilogue pass 2's exact
//   lane*4 + ferrite_fwht128_wave32 + amax/127 + packed store, reading the
//   bf16 plane). The combined B chain (wg + fwq) produces mid_i8/mid_scales
// for the manifest down; the only value difference vs the fused 8w is the
// bf16 rounding of v before the FWHT (the chain tolerance absorbs it; the
// probe diffs the planes).
//
// Probe-only: NOT in the bundle's expected_kernels until a winner ships;
// loaded by w50a_probe through LoadedKernelTable::load_from_paths.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Wave 53A D2 — the wide-grid sdot4 GEMV branch helpers (the baseline
// `dot_run` trick, re-hosted from the Wave 38A revert: commit
// 0a62254's ferrite_gx_dotrun_* trio verbatim).
// ---------------------------------------------------------------------------

// One lane's 4 decoded column-chained TrellisU4 values at one code word:
// state(col) = codes(r-3..r, col) newest in the low nibble, tail-biting
// within the run; q = ferrite_trellis_mad_q(state) in [-126, 126]. The word
// carries 8 nibbles = 8 K columns; `nib0` = 16*(lane & 1) selects the
// lane's 4 columns (lane l owns K columns 4l..4l+3 of each 128-K block).
__device__ __forceinline__ void ferrite_gx_dotrun_decode4(
    uint32_t W0, uint32_t W1, uint32_t W2, uint32_t W3, uint32_t nib0, int (&q)[4]) {
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        const uint32_t s = nib0 + 4u * e;
        q[e] = ferrite_trellis_mad_q(
            (((W3 >> s) & 0xFu) << 12) | (((W2 >> s) & 0xFu) << 8)
                | (((W1 >> s) & 0xFu) << 4) | ((W0 >> s) & 0xFu),
            FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
    }
}

// The dot-run inner step: the four decoded q values pack into one signed
// i8x4 dword and ONE signed sudot4 dots them against the activation's four
// bytes — the scalar TrellisU5 kernel's proven fold (|sum| <= 4*126*127 <
// 2^16, exact int). NOTE: sudot4 consumes FOUR BYTES per operand, so a
// scalar int q must NOT be passed directly (sign extension pollutes all
// four bytes — the Wave 38A first-cut bug).
__device__ __forceinline__ uint32_t ferrite_gx_dotrun_pack4(const int (&q)[4]) {
    uint32_t pq = 0u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        pq |= (static_cast<uint32_t>(q[e]) & 0xFFu) << (8u * e);
    }
    return pq;
}

__device__ __forceinline__ int ferrite_gx_dotrun_sudot4(uint32_t pq, uint32_t xa) {
    return __builtin_amdgcn_sudot4(true, pq, true, xa, 0, false);
}

// Shared body of the two wide-grid twins: NW = 1 or 2 column waves per
// workgroup (the tile is NW * 16 columns; the K split is 8 / NW quarters).
// Wave 52A: PAIRWISE re-bodies the epilogue's quarter combine as a
// pairwise tree ((q0+q1)+(q2+q3)) instead of the sequential left fold
// (((q0+q1)+q2)+q3) — only meaningful at kq_cnt == 4 (the NW = 1
// four-quarter twin); the NW = 2 instantiation keeps its single add.
// Wave 53A D2: SDOT4 adds the m_cnt <= 2 wide-grid sdot4 GEMV branch
// (the baseline `dot_run` trick). The w53a A/B (four runs, interleaved
// round-robin) never cleared the KEEP rule — the columns-outer body
// re-decodes the trellis per column, ~4-13x the ALU work of the reference
// decode-once-per-block structure — so the PRODUCTION twins keep
// SDOT4 = false (pure WMMA, the w50a/52A state) and the branch rides
// the probe-only `..._wg32_sd` twin. A faithful port needs the
// decode-once/red16 re-body (a future wave's lever).
template <uint32_t NW, bool PAIRWISE = false, bool SDOT4 = false>
__device__ __forceinline__ void ferrite_w50_gu_wide_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes,
    // Wave 60A D2-A: the group index as a parameter (default = the
    // fixed-grid launch's blockIdx.y) so the persistent twin can call the
    // body verbatim once per loop iteration.
    uint32_t group = ferrite_block_y()
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;          // 0..3
    const uint32_t h = lane >> 4;                    // K half of the WMMA step
    const uint32_t c = lane & 15u;                   // token row (A) / tile column (B)
    const uint32_t colw = wave & (NW - 1u);          // the wave's 16-column group
    const uint32_t kq = wave / NW;                   // K quarter 0..(8/NW - 1)

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t words_per_row = k_dim >> 3;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;           // 16

    // ---- Wave 53A D2: the m_cnt <= 2 wide-grid sdot4 GEMV branch -------
    // Reference moe_iqr_kernel trick: a run of one or two rows
    // takes NO tile at all. The WMMA path stages 16 token rows x 128 K per
    // quarter and burns 87.5-93.75% of its M lanes on clamped rows; this
    // branch skips LDS staging + WMMA entirely. Each wave dots its OWN
    // 16-column tile against the 1-2 live token rows: lane l owns K
    // columns 4l..4l+3 of every 128-K block (one code word, kw = kb*16 +
    // (l>>1), nibbles 16*(l&1)..+3 — the four tail-biting chain loads
    // serve all four columns), and ONE signed sudot4 dots the packed
    // decoded quad against the activation quad. Columns run ONE AT A TIME
    // (columns outer, K blocks inner): only four f32 partials live per
    // column, the per-block int dot is exact (|d| <= 4*126*127 < 2^16),
    // and the f32 fold keeps the WMMA path's per-block algebra
    // (colf * row_scale * x_scale) in ascending block order. The
    // activation bytes ride straight from global memory (L2-resident):
    // zero LDS staging, zero barriers in the K loop, zero WMMA M-lane
    // waste. Rows >= m_cnt never store; the mid-plane form (and its
    // fwq epilogue parity) is the WMMA path's by construction.
    //
    // Wave 38A ran this shape inside the NARROW fused 8w (grid.x = 4,
    // 29.6 KiB LDS, 256 WGs) and lost ~1.3x — ~85-95% of groups took the
    // scalar chain on a long serial K walk. The wide-grid geometry
    // (grid.x = 16, 8.6 KiB LDS, 16x the workgroups, two-quarter fold)
    // is the re-test; w53a_probe A/Bs it against the pure-WMMA `_nosd`
    // twin and the fused 8w on the real distinct-expert fixtures.
    if (SDOT4 && m_cnt <= 2u) {
        const uint32_t nib0 = 16u * (lane & 1u);
        const int32_t tok0 = grp_tok_ids[group * 16u];
        const int32_t tok1 = grp_tok_ids[group * 16u + 1u];
        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * (k_dim >> 7);
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * (k_dim >> 7);
        // The wave's 16-column tile inside the workgroup's NW*16 tile.
        const uint32_t col_base = blockIdx.x * (NW * 16u) + colw * 16u;

        for (uint32_t cc = 0u; cc < 16u; ++cc) {
            const uint32_t row_g = col_base + cc;
            const uint32_t row_u = row_g + inter_dim;
            // Tail-biting chain rows (run length 128), the WMMA path's
            // exact wrap.
            constexpr uint32_t kTcqRows = 128u;
            const uint32_t r1 = (row_g % kTcqRows) >= 1u ? (row_g - 1u) : (row_g - 1u + kTcqRows);
            const uint32_t r2 = (row_g % kTcqRows) >= 2u ? (row_g - 2u) : (row_g - 2u + kTcqRows);
            const uint32_t r3 = (row_g % kTcqRows) >= 3u ? (row_g - 3u) : (row_g - 3u + kTcqRows);
            const uint32_t o0 = row_g * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rsg = rs_exp[row_g];
            const uint32_t p0 = row_u * words_per_row;
            const uint32_t p1 = ((row_u % kTcqRows) >= 1u ? (row_u - 1u) : (row_u - 1u + kTcqRows)) * words_per_row;
            const uint32_t p2 = ((row_u % kTcqRows) >= 2u ? (row_u - 2u) : (row_u - 2u + kTcqRows)) * words_per_row;
            const uint32_t p3 = ((row_u % kTcqRows) >= 3u ? (row_u - 3u) : (row_u - 3u + kTcqRows)) * words_per_row;
            const float rsu = rs_exp[row_u];

            // Per-block exact int dots + the f32 fold. Token 0 always;
            // token 1 only when m_cnt == 2 (never stored otherwise).
            float pg0 = 0.0f, pg1 = 0.0f, pu0 = 0.0f, pu1 = 0.0f;
            for (uint32_t kb = 0u; kb < n_kblocks; ++kb) {
                const uint32_t kw = (kb << 4) + (lane >> 1);
                // The lane's 4 activation bytes at K kb*128 + 4*lane .. +3.
                const uint32_t xa0 = *reinterpret_cast<const uint32_t*>(x0 + kb * 128u + lane * 4u);
                const uint32_t xa1 = (m_cnt == 2u)
                    ? *reinterpret_cast<const uint32_t*>(x1 + kb * 128u + lane * 4u) : 0u;
                const float cfg = (colf != nullptr ? cf_exp[kb] : 1.0f);
                const float s0 = cfg * rsg * xs0[kb];
                const float s1 = cfg * rsg * xs1[kb];
                const float t0 = cfg * rsu * xs0[kb];
                const float t1 = cfg * rsu * xs1[kb];
                int q[4];
                // gate plane: decode once, fold against both tokens.
                ferrite_gx_dotrun_decode4(w_words[o0 + kw], w_words[o1 + kw],
                                      w_words[o2 + kw], w_words[o3 + kw], nib0, q);
                const uint32_t pq = ferrite_gx_dotrun_pack4(q);
                const int d0 = ferrite_gx_dotrun_sudot4(pq, xa0);
                const int d1 = ferrite_gx_dotrun_sudot4(pq, xa1); // xa1 == 0 when m_cnt == 1
                pg0 = fmaf(static_cast<float>(d0), s0, pg0);
                pg1 = fmaf(static_cast<float>(d1), s1, pg1);
                // up plane
                ferrite_gx_dotrun_decode4(w_words[p0 + kw], w_words[p1 + kw],
                                      w_words[p2 + kw], w_words[p3 + kw], nib0, q);
                const uint32_t pu = ferrite_gx_dotrun_pack4(q);
                const int u0 = ferrite_gx_dotrun_sudot4(pu, xa0);
                const int u1 = ferrite_gx_dotrun_sudot4(pu, xa1);
                pu0 = fmaf(static_cast<float>(u0), t0, pu0);
                pu1 = fmaf(static_cast<float>(u1), t1, pu1);
            }
            // Complete both dots; SiLU(gate) * up lands in the mid plane
            // (the FERRITE_W50_MID_F32 form, bit-comparable to the WMMA
            // path's epilogue). Every lane holds the same wave-uniform
            // value after the reduction; lane 0 stores both rows.
            const float vg0 = wave32_reduce_sum(pg0);
            const float vg1 = wave32_reduce_sum(pg1);
            const float vu0 = wave32_reduce_sum(pu0);
            const float vu1 = wave32_reduce_sum(pu1);
            const float v0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
            const float v1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
            if (lane == 0u) {
                if (FERRITE_W50_MID_F32) {
                    reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(grp_out_slots[group * 16u]) * inter_dim + row_g] = v0;
                    if (m_cnt == 2u) {
                        reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(grp_out_slots[group * 16u + 1u]) * inter_dim + row_g] = v1;
                    }
                } else {
                    out_bf16[static_cast<uint64_t>(grp_out_slots[group * 16u]) * inter_dim + row_g] = ferrite_f32_to_bf16(v0);
                    if (m_cnt == 2u) {
                        out_bf16[static_cast<uint64_t>(grp_out_slots[group * 16u + 1u]) * inter_dim + row_g] = ferrite_f32_to_bf16(v1);
                    }
                }
            }
        }
        return;
    }

    // This wave's 128-K block range: the split never cuts a scale group.
    // (4 / NW) K quarters share the block range; NW = 2 -> 2 quarters x 8
    // blocks, NW = 1 -> 4 quarters x 4 blocks.
    const uint32_t kb_per = n_kblocks * NW / 4u;     // 8 (NW=2) or 4 (NW=1)
    const uint32_t kq_cnt = 4u / NW;                 // K quarters: 2 or 4
    const uint32_t kb_lo = kq * kb_per;
    const uint32_t kb_hi = kb_lo + kb_per;

    // K-quarter reduction buffer (the UPPER quarters store their partials;
    // quarter 0 keeps its own in registers and adds them in the epilogue).
    // Slot = (token row, tile column, storing quarter kq-1, plane): with
    // kq_cnt > 2 every upper quarter owns a disjoint slice (the NW = 1
    // four-quarter twin would otherwise race three writers on one slot).
    __shared__ float s_acc[16 * NW * 16u * (4u / NW - 1u) * 2u];
    __shared__ __attribute__((aligned(16))) int8_t s_x[kq_cnt * 16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[kq_cnt * 16];

    // Staging geometry: kq_cnt K-quarter groups of 64 threads; 4 threads
    // per token row x 32 B (two uint4) = 16 rows x 128 K in one pass at
    // pitch 136 B. Rows past m_cnt clamp to the last valid token.
    const uint32_t gtid = threadIdx.x & 63u;
    const uint32_t srow = gtid >> 2;                 // 0..15
    const uint32_t scol = (gtid & 3u) * 32u;         // 0, 32, 64, 96
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    const uint32_t col = blockIdx.x * (NW * 16u) + colw * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    // Eight f32 accumulators per plane (the 8w's sequential plane passes).
    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        // Stage this quarter's 16 token rows x 128 K into ITS buffer.
        const uint4 v0 = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        const uint4 v1 = *reinterpret_cast<const uint4*>(x_src + kb * 128u + 16u);
        const uint32_t kbase = kq * 16u * FERRITE_GX_PITCH_X;
        *reinterpret_cast<uint4*>(s_x + kbase + srow * FERRITE_GX_PITCH_X + scol) = v0;
        *reinterpret_cast<uint4*>(s_x + kbase + srow * FERRITE_GX_PITCH_X + scol + 16u) = v1;
        if (gtid < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(gtid, m_cnt - 1u)];
            s_xsc[kq * 16u + gtid] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        // Sequential gate/up passes: one live shift-register + WMMA set.
        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            // Tail-biting: rows run0..run0+2 wrap their predecessor codes.
            constexpr uint32_t kTcqRows = 128u;
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + kbase + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
                const uint32_t woff = ((kb * 8u + ks) << 1) + h;
                const uint32_t W0 = w_words[o0 + woff];
                const uint32_t W1 = w_words[o1 + woff];
                const uint32_t W2 = w_words[o2 + woff];
                const uint32_t W3 = w_words[o3 + woff];
                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
                raw = ferrite_gx_i8_step(a_frag, b, raw);
            }

            // 128-K group fold: the manifest's per-group f32 fold verbatim.
            const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[kq * 16u + row_j], acc[j]);
            }
        }
        __syncthreads();   // s_x / s_xsc re-stage next block
    }

    // Upper K quarters store their partial sums; quarter 0 keeps its own in
    // registers and adds them in the bf16 epilogue.
    if (kq != 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            const uint32_t cidx = colw * 16u + c;
            const uint32_t sbase = ((row_j * NW * 16u + cidx) * (kq_cnt - 1u) + (kq - 1u)) * 2u;
            s_acc[sbase + 0u] = acc_g[j];
            s_acc[sbase + 1u] = acc_u[j];
        }
    }
    __syncthreads();

    // bf16/f32 epilogue (quarter-0 waves only): combine the partials, apply
    // SiLU(gate) * up, and write the tile's mid plane rows (FERRITE_W50_MID_F32
    // selects the f32 form — bit-exact vs the fused 8w's s_v plane; the
    // bf16 form is the L2-minimal probe variant). Rows >= m_cnt never
    // store; the fwht128 + quant kernel owns the i8 planes.
    if (kq == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const uint32_t cidx = colw * 16u + c;
                float g = acc_g[j];
                float u = acc_u[j];
                if (PAIRWISE && kq_cnt == 4u) {
                    // Wave 52A pairwise combine: (q0+q1)+(q2+q3) instead
                    // of the sequential (((q0+q1)+q2)+q3) left fold.
                    const uint32_t srow = (row_j * NW * 16u + cidx) * 3u;
                    const float g01 = g + s_acc[(srow + 0u) * 2u + 0u];
                    const float g23 = s_acc[(srow + 1u) * 2u + 0u]
                        + s_acc[(srow + 2u) * 2u + 0u];
                    g = g01 + g23;
                    const float u01 = u + s_acc[(srow + 0u) * 2u + 1u];
                    const float u23 = s_acc[(srow + 1u) * 2u + 1u]
                        + s_acc[(srow + 2u) * 2u + 1u];
                    u = u01 + u23;
                } else {
                    #pragma unroll
                    for (uint32_t sq = 0u; sq < kq_cnt - 1u; ++sq) {
                        const uint32_t sbase = ((row_j * NW * 16u + cidx) * (kq_cnt - 1u) + sq) * 2u;
                        g += s_acc[sbase + 0u];
                        u += s_acc[sbase + 1u];
                    }
                }
                const float v = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                if (FERRITE_W50_MID_F32) {
                    reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(out_slot) * inter_dim + col] = v;
                } else {
                    out_bf16[static_cast<uint64_t>(out_slot) * inter_dim + col] = ferrite_f32_to_bf16(v);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<2>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// Wave 53A D2 — PROBE-ONLY wide-grid sdot4 HYBRID: identical
// geometry/ABI to `_wg32` with the m_cnt <= 2 sdot4 GEMV branch compiled
// IN (SDOT4 = true). The w53a A/B (four runs) never cleared the KEEP
// rule, so the production `_wg32` keeps SDOT4 = false and this twin is
// the A/B record. Not in the bundle's expected_kernels (probe-only like
// the w50a twins).
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_sd(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<2, false, true>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<1>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// Wave 52A — PROBE-ONLY pairwise-combine twin (w52a_probe leg 2): the
// wg16 four-quarter body with the epilogue combine re-bodied as the
// pairwise tree ((q0+q1)+(q2+q3)) instead of the sequential left fold.
// Same grid (inter/16, G), block 128, same ABI; FERRITE_W50_MID_F32 still
// selects the f32 mid plane. Probe diffs the mid plane + slot plane vs
// the sequential wg16 and the fused 8w.
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16_pair(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<1, true>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// ---- L2-resident fwht128 + quant_i8: the decoupled epilogue -------------
//
// Grid (n_slots, 1), block 128 = four Wave32 warps; wave w owns the slot's
// w-th 128-column group. Wave 66B promotion: float4/uint2 vectorized loads +
// DPP FWHT-128 + DPP reduce_max (`ferrite_w66_mid_fwht128_dpp`, 0.957-0.962x,
// bit-exact 0 diffs, 0 spills). out_scales gets one f32 per (slot, 128-group).
__device__ __forceinline__ float ferrite_w66_xor1_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w66_xor2_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w66_xor4_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ferrite_w66_xor8_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w66_xor16_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ uint32_t ferrite_w66_xor1_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ uint32_t ferrite_w66_xor2_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ uint32_t ferrite_w66_xor4_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlane16(0, static_cast<int>(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ uint32_t ferrite_w66_xor8_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ uint32_t ferrite_w66_xor16_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(0, static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ferrite_w66_reduce_max_dpp(float v) {
    v = fmaxf(v, ferrite_w66_xor16_f(v));
    v = fmaxf(v, ferrite_w66_xor8_f(v));
    v = fmaxf(v, ferrite_w66_xor4_f(v));
    v = fmaxf(v, ferrite_w66_xor2_f(v));
    v = fmaxf(v, ferrite_w66_xor1_f(v));
    return v;
}

__device__ __forceinline__ void ferrite_w66_fwht128_dpp(float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    {
        const float s = (lane & 1u) ? -1.0f : 1.0f;
        float p0 = ferrite_w66_xor1_f(v0), p1 = ferrite_w66_xor1_f(v1);
        float p2 = ferrite_w66_xor1_f(v2), p3 = ferrite_w66_xor1_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2u) ? -1.0f : 1.0f;
        float p0 = ferrite_w66_xor2_f(v0), p1 = ferrite_w66_xor2_f(v1);
        float p2 = ferrite_w66_xor2_f(v2), p3 = ferrite_w66_xor2_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4u) ? -1.0f : 1.0f;
        float p0 = ferrite_w66_xor4_f(v0), p1 = ferrite_w66_xor4_f(v1);
        float p2 = ferrite_w66_xor4_f(v2), p3 = ferrite_w66_xor4_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8u) ? -1.0f : 1.0f;
        float p0 = ferrite_w66_xor8_f(v0), p1 = ferrite_w66_xor8_f(v1);
        float p2 = ferrite_w66_xor8_f(v2), p3 = ferrite_w66_xor8_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16u) ? -1.0f : 1.0f;
        float p0 = ferrite_w66_xor16_f(v0), p1 = ferrite_w66_xor16_f(v1);
        float p2 = ferrite_w66_xor16_f(v2), p3 = ferrite_w66_xor16_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

__device__ __forceinline__ void ferrite_w66_fwht_quant_store_wave(
    float v0, float v1, float v2, float v3,
    uint32_t lane,
    int8_t* __restrict__ o_row,
    float* __restrict__ o_scale
) {
    ferrite_w66_fwht128_dpp(v0, v1, v2, v3, lane);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = ferrite_w66_reduce_max_dpp(amax);
    const float denom = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / denom;
    const int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_s, -127.0f), 127.0f));
    const int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_s, -127.0f), 127.0f));
    const int32_t q2 = __float2int_rn(fminf(fmaxf(v2 * inv_s, -127.0f), 127.0f));
    const int32_t q3 = __float2int_rn(fminf(fmaxf(v3 * inv_s, -127.0f), 127.0f));
    const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                          | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                          | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                          | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(o_row) = packed;
    if (lane == 0u) {
        *o_scale = denom / 127.0f;
    }
}

__device__ __forceinline__ void ferrite_w66_mid_fwht128_dpp_body(
    const uint16_t* __restrict__ mid_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t inter_dim
) {
    const uint32_t slot = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    float v0, v1, v2, v3;
    if (FERRITE_W50_MID_F32) {
        const float4 fv = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(mid_bf16)
            + static_cast<uint64_t>(slot) * inter_dim + wave * 128u + lane * 4u);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    } else {
        const uint2 bv = *reinterpret_cast<const uint2*>(
            mid_bf16 + static_cast<uint64_t>(slot) * inter_dim + wave * 128u + lane * 4u);
        v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
        v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(bv.x >> 16));
        v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
        v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(bv.y >> 16));
    }
    int8_t* o_row = out_i8 + static_cast<uint64_t>(slot) * inter_dim + wave * 128u + lane * 4u;
    float* o_scale = out_scales + static_cast<uint64_t>(slot) * (inter_dim >> 7) + wave;
    ferrite_w66_fwht_quant_store_wave(v0, v1, v2, v3, lane, o_row, o_scale);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_mid_fwht128_quant_i8(
    const uint16_t* __restrict__ mid_bf16,   // [n_slots, inter_dim]
    int8_t* __restrict__ out_i8,             // [n_slots, inter_dim] rotated i8
    float* __restrict__ out_scales,          // [n_slots, inter_dim / 128]
    uint32_t inter_dim
) {
    ferrite_w66_mid_fwht128_dpp_body(mid_bf16, out_i8, out_scales, inter_dim);
}

// ---- Wave 56A leg M — the decode-once dot_run re-body ----------------------
//
// Reference moe_iqr dot_run decodes each 128-K unit ONCE per lane
// (D::fetch + columns + mids into cw/mw registers) and dots all 16 tile
// columns x NR token rows from those registers. The w53a `_wg32_sd` branch
// re-decoded PER COLUMN (columns outer, K inner): 16 columns x 16 K-blocks
// x 8 word loads = 2048 loads per lane per full K, and the per-column
// serial chain never fed the machine's ILP.
//
// This twin keeps the w50a geometry and ABI EXACTLY (grid (inter/32, G),
// block 128 = two 16-column waves x two K halves) and re-bodies the
// m_cnt <= 2 path DECODE-ONCE per (lane, K-block): the wave's 16-column
// code window (22 rows: the 19-row span plus the 3 tail-biting wrap rows
// at a 128-run boundary) loads ONCE into registers, then all 16 columns
// x 2 planes (gate + up) decode + pack + sudot4 from registers with the
// sd branch's exact fold algebra (per-block exact int dot, the ascending
// per-128-K f32 fold, wave32_reduce_sum, SiLU(gate)*up into the FERRITE_W50_
// MID_F32 mid plane). m_cnt >= 3 falls through to the WMMA body verbatim.
// The in-place promotion of a winner is a body swap under the SAME name +
// ABI + geometry: zero routing ripple (the w54a PRECOMP precedent).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w56_gu_dot(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t wave = threadIdx.x >> 5;          // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t colw = wave & 1u;                 // the wave's 16-column group
    const uint32_t kq = wave >> 1u;                  // K half 0/1 (the w50a split)
    const uint32_t exp_id =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt =
        __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;
    if (m_cnt > 2u) {
        // The WMMA path verbatim (same ABI/geometry; the body re-derives
        // wave/colw/kq from threadIdx, so the call is a pure fall-through).
        ferrite_w50_gu_wide_body<2>(x_i8, x_scales, codes, row_scales, colf,
            grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
            k_dim, inter_dim, exp_stride_bytes);
        return;
    }

    const uint32_t nib0 = 16u * (lane & 1u);
    const uint32_t wsel = lane >> 1u;                // the lane's code word (0..15)
    const int32_t tok0 = grp_tok_ids[group * 16u];
    const int32_t tok1 = grp_tok_ids[group * 16u + 1u];
    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * (k_dim >> 7);
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * (k_dim >> 7);
    const uint32_t words_per_row = k_dim >> 3;       // 256
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;           // 16
    constexpr uint32_t kTcqRows = 128u;

    // The wave's 16-column tile (the w50a body's mapping, verbatim:
    // col = blockIdx.x*(NW*16) + colw*16 + c).
    const uint32_t col_base = blockIdx.x * 32u + colw * 16u;

    // The 22-row code window: W[0..18] = rows col_base-3 .. col_base+15
    // (each tail-biting wrapped per 128-row run, the sd branch's exact
    // wrap); W[19..21] = rows col_base+125..127 (the run-tail entries the
    // three boundary columns read when col_base % 128 == 0). Column jj's
    // chain (o0..o3 = rows jj, jj-1, jj-2, jj-3 wrapped) reads
    // W[g0], W[g0-1], W[g0-2], W[g0-3] with g0 = jj+3 (or 19+jj for the
    // boundary columns). The up plane's rows sit inter_dim further along
    // the SAME run structure (inter_dim = 512 = 4 whole 128-runs, so the
    // boundary coincides): WU[i] = the same window at +inter_dim rows.
    const uint32_t run0 = col_base & ~(kTcqRows - 1u);
    const bool wrap = (col_base % kTcqRows) == 0u;
    uint32_t woff_g[22], woff_u[22];
    #pragma unroll
    for (uint32_t i = 0u; i < 22u; ++i) {
        const uint32_t ru = (i < 19u)
            ? static_cast<uint32_t>(static_cast<int32_t>(col_base) - 3 + static_cast<int32_t>(i)) % kTcqRows
            : (kTcqRows - 3u + (i - 19u));
        woff_g[i] = (run0 + ru) * words_per_row;
        woff_u[i] = woff_g[i] + inter_dim * words_per_row;
    }

    // Per-column f32 fold accumulators (the sd branch's exact algebra).
    float pg[16][2], pu[16][2];
    #pragma unroll
    for (uint32_t jj = 0u; jj < 16u; ++jj) {
        pg[jj][0] = 0.0f; pg[jj][1] = 0.0f;
        pu[jj][0] = 0.0f; pu[jj][1] = 0.0f;
    }

    // This wave's K-half range (the w50a split: kq 0 -> blocks 0..7,
    // kq 1 -> blocks 8..15; the split never cuts a 128-K scale group).
    const uint32_t kb_lo = kq * (n_kblocks / 2u);
    const uint32_t kb_hi = kb_lo + n_kblocks / 2u;

    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        // The lane's 4 activation bytes at K kb*128 + 4*lane .. +3.
        const uint32_t xa0 = *reinterpret_cast<const uint32_t*>(x0 + kb * 128u + lane * 4u);
        const uint32_t xa1 = *reinterpret_cast<const uint32_t*>(x1 + kb * 128u + lane * 4u);
        const float cfg = (colf != nullptr ? cf_exp[kb] : 1.0f);

        // DECODE ONCE: the 22-row window at the lane's code word, both
        // planes (44 loads per (lane, K-block) instead of the sd branch's
        // 128).
        uint32_t W[22], WU[22];
        #pragma unroll
        for (uint32_t i = 0u; i < 22u; ++i) {
            W[i] = w_words[woff_g[i] + kb * 16u + wsel];
            WU[i] = w_words[woff_u[i] + kb * 16u + wsel];
        }

        #pragma unroll
        for (uint32_t jj = 0u; jj < 16u; ++jj) {
            // The chain words o0..o3 (newest..oldest): W[jj+3-c]; for the
            // WRAP tiles (col_base % 128 == 0) the boundary columns read
            // the run-tail entries W[19..21] past the run start.
            const uint32_t i0 = jj + 3u;
            const uint32_t i1 = (jj >= 1u || !wrap) ? (jj + 2u) : 21u;
            const uint32_t i2 = (jj >= 2u || !wrap) ? (jj + 1u) : (20u + jj);
            const uint32_t i3 = (jj >= 3u || !wrap) ? jj : (19u + jj);
            // gate plane
            int q[4];
            ferrite_gx_dotrun_decode4(W[i0], W[i1], W[i2], W[i3], nib0, q);
            const uint32_t pq = ferrite_gx_dotrun_pack4(q);
            const float rsg = rs_exp[col_base + jj];
            const float s0 = cfg * rsg * xs0[kb];
            const float s1 = cfg * rsg * xs1[kb];
            pg[jj][0] = fmaf(static_cast<float>(ferrite_gx_dotrun_sudot4(pq, xa0)), s0, pg[jj][0]);
            pg[jj][1] = fmaf(static_cast<float>(ferrite_gx_dotrun_sudot4(pq, xa1)), s1, pg[jj][1]);
            // up plane (the same window at +inter_dim rows)
            ferrite_gx_dotrun_decode4(WU[i0], WU[i1], WU[i2], WU[i3], nib0, q);
            const uint32_t puw = ferrite_gx_dotrun_pack4(q);
            const float rsu = rs_exp[col_base + jj + inter_dim];
            const float t0 = cfg * rsu * xs0[kb];
            const float t1 = cfg * rsu * xs1[kb];
            pu[jj][0] = fmaf(static_cast<float>(ferrite_gx_dotrun_sudot4(puw, xa0)), t0, pu[jj][0]);
            pu[jj][1] = fmaf(static_cast<float>(ferrite_gx_dotrun_sudot4(puw, xa1)), t1, pu[jj][1]);
        }
    }

    // Complete both dots; SiLU(gate) * up lands in the mid plane (the sd
    // branch's epilogue verbatim).
    const uint32_t row_base = col_base;
    #pragma unroll
    for (uint32_t jj = 0u; jj < 16u; ++jj) {
        const uint32_t row_g = row_base + jj;
        const float vg0 = wave32_reduce_sum(pg[jj][0]);
        const float vg1 = wave32_reduce_sum(pg[jj][1]);
        const float vu0 = wave32_reduce_sum(pu[jj][0]);
        const float vu1 = wave32_reduce_sum(pu[jj][1]);
        const float v0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
        const float v1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
        if (lane == 0u) {
            if (FERRITE_W50_MID_F32) {
                reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(grp_out_slots[group * 16u]) * inter_dim + row_g] = v0;
                if (m_cnt == 2u) {
                    reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(grp_out_slots[group * 16u + 1u]) * inter_dim + row_g] = v1;
                }
            } else {
                out_bf16[static_cast<uint64_t>(grp_out_slots[group * 16u]) * inter_dim + row_g] = ferrite_f32_to_bf16(v0);
                if (m_cnt == 2u) {
                    out_bf16[static_cast<uint64_t>(grp_out_slots[group * 16u + 1u]) * inter_dim + row_g] = ferrite_f32_to_bf16(v1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 58A D2 — the 96-VGPR occupancy-cliff twins (PROBE-ONLY until a
// multi-run A/B win promotes them; the keep-the-twins precedent).
//
// Live T=8 MoE is ~8.4 ms (43% of verify) and the routed pair sits just
// above the gfx1201 cliff: `_wg32` measures 98 VGPR and the manifest down
// 107 VGPR at block 128 (the 57A handoff record: "occupancy 2 waves/SIMD
// at block 128"). The twins are launch-bounds variants of the SAME bodies
// (the rocm-kernel-workflow lesson: min-blocks is a HINT — measure the
// real VGPR before believing an occupancy claim) plus, for down, a u32
// word-offset re-body of the four tail-biting row pointers (the gate_up
// body's proven "4 x u32 beats 4 x 64-bit pointers" trick) and an
// unroll-1 variant of the paired W-load ks loop (the w35a unroll-2 lever
// reversed: fewer live pipeline registers, occupancy hides the latency).
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(128, 3)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_lb3(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<2>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128, 4)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_lb4(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w50_gu_wide_body<2>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// The manifest down body VERBATIM as a device function (the w44/w50 shared-
// body pattern) so the launch-bounds twins below reuse it without a 140-line
// duplication. The manifest kernel keeps its ABI/geometry; a forceinline
// wrapper must not move its codegen (the gate re-pins 107 VGPR).
__device__ __forceinline__ void ferrite_w58_dn_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes,
    uint32_t ntile,
    uint32_t group
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3 (0..7 for ntile 128)
    const uint32_t h = lane >> 4;                   // K half
    const uint32_t c = lane & 15u;                  // slot row (A) / tile column (B)

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;   // Wave 27B: empty trailing group (fixed grid.y) exits in 1 cycle

    // This wave's 16 output hidden rows inside the block's ntile-row tile.
    const uint32_t out_row = blockIdx.x * ntile + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;       // 128-K groups

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    // Tail-biting wrap for the run's first rows (run length 256, the live down trellis).
    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    // Cooperative staging geometry: 8 threads per slot row, 16 B each; rows
    // past m_cnt clamp to the last valid slot (their accumulators never add).
    // Wave 60A D2-B: the n128 twin launches 256 threads; the mask keeps
    // threads 128..255 on the same 16 staged token rows (duplicate
    // identical stores) instead of overflowing s_x. 128-thread launches
    // are unchanged (t & 127 == t).
    const uint32_t srow = (threadIdx.x & 127u) >> 3;          // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u;  // 0..112
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    // One f32 accumulator per group slot (raw[j] IS slot h*8+j's partial dot
    // for this thread's out_row; a single scalar would mix slots).
    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        // Stage the group's 16 mid rows x 128 K columns + this block's scales.
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
        }
        __syncthreads();

        // One fold factor per 128-K group: the block's shared colf factor
        // meets the row scale once here (the row scale is wave-uniform); the
        // per-slot mid scale rides the fold below (ferrite serving fold).
        // colf == nullptr uses 1.0f (live container scale.col is all-ones).
        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

        // Wave 35A: unroll 2 — paired W loads share one L2 latency exposure.
        #pragma unroll 2
        for (uint32_t ks = 0; ks < 8u; ++ks) {   // 8 x 16-K steps = one 128-K group
            // A operand: slot c's 8 mid bytes at staged K column ks*16 + h*8.
            const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

            // B operand: the lane's 8 decoded column-chained trellis values
            // of hidden row out_row at K j0..j0+7.
            const uint32_t woff = ((kb * 8u + ks) << 1) + h;
            const uint32_t W0 = p0[woff];
            const uint32_t W1 = p1[woff];
            const uint32_t W2 = p2[woff];
            const uint32_t W3 = p3[woff];
            ferrite_i2v b;
            const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
            b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

            raw = ferrite_gx_i8_step(a_frag, b, raw);
        }

        // Fold raw[j] (slot h*8+j x hidden row out_row) with the per-slot mid
        // scale; |sum| <= 128 * 127 * 127 < 2^24, exact in the f32 fold.
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
        }
        __syncthreads();   // s_x / s_xsc re-stage next group
    }

    // Epilogue (Wave 32B): one PLAIN weighted store per (slot, out_row) into
    // this slot's OWN plane row — zero atomics, bit-identical on every run.
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[j] * w;
        }
    }
}

// Wave 58A D2 launch-bounds twins of the manifest down (PROBE-ONLY):
// the SAME body at min-blocks 3 / 4. The gate re-measures their real
// VGPR — min-blocks is a hint, so the occupancy claim needs the reading.
extern "C" __global__ __launch_bounds__(128, 3)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_lb3(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128, 4)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_lb4(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ---------------------------------------------------------------------------
// Wave 58A D2 — the down u32-offset re-body (PROBE-ONLY twins). The
// manifest body carries FOUR u64 row pointers (p0..p3, 8 VGPR) plus FOUR
// u64 tail-biting row indices (wr/w1/w2/w3, 8 VGPR) = 16 VGPR of address
// state. This re-body keeps ONE u32-word base pointer and FOUR u32 word
// offsets (6 VGPR) — the manifest gate_up body's proven "4 x u32 beats
// 4 x 64-bit pointers in the live register set" trick (the w44 VGPR
// budget gate comment) — and folds the per-row byte stride into the
// offset math. Arithmetic is IDENTICAL (word offsets == byte offsets / 4;
// the loads read the same words), so the twins are bit-exact vs the
// manifest by construction; the probe diffs the slot plane to prove it.
// Target: 107 -> <= 96 VGPR (the gfx1201 occupancy cliff for block 128).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ferrite_w58_dn_body_u32(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t h = lane >> 4;                   // K half
    const uint32_t c = lane & 15u;                  // slot row (A) / tile column (B)

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    // u32 word arithmetic: one code row = inter_dim >> 1 bytes =
    // inter_dim >> 3 u32 words (inter_dim % 8 == 0 on this container).
    const uint32_t words_per_row = inter_dim >> 3;
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(
        codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    // Tail-biting wrap for the run's first rows (run length 256, the live
    // down trellis) — u32 word offsets, no u64 row pointers.
    constexpr uint32_t kTcqRowsDown = 256u;
    const uint32_t r0 = out_row % kTcqRowsDown;
    const uint32_t off0 = out_row * words_per_row;
    const uint32_t off1 = ((r0 >= 1u) ? (out_row - 1u) : (out_row - 1u + kTcqRowsDown)) * words_per_row;
    const uint32_t off2 = ((r0 >= 2u) ? (out_row - 2u) : (out_row - 2u + kTcqRowsDown)) * words_per_row;
    const uint32_t off3 = ((r0 >= 3u) ? (out_row - 3u) : (out_row - 3u + kTcqRowsDown)) * words_per_row;

    const uint32_t srow = threadIdx.x >> 3;
    const uint32_t scol = (threadIdx.x & 7u) * 16u;
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
        }
        __syncthreads();

        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 2
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

            const uint32_t woff = ((kb * 8u + ks) << 1) + h;
            const uint32_t W0 = w_words[off0 + woff];
            const uint32_t W1 = w_words[off1 + woff];
            const uint32_t W2 = w_words[off2 + woff];
            const uint32_t W3 = w_words[off3 + woff];
            ferrite_i2v b;
            const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
            b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

            raw = ferrite_gx_i8_step(a_frag, b, raw);
        }

        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[j] * w;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_u32(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body_u32(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128, 3)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_u32_lb3(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body_u32(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128, 4)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_u32_lb4(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body_u32(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ---------------------------------------------------------------------------
// Wave 58A D2 — the down UNROLL-REVERSAL twin (PROBE-ONLY). The manifest
// pointer body VERBATIM with the w35a ks-loop `#pragma unroll 2` reversed
// to `unroll 1`: one W-load pair in flight at a time. The u32 re-body's
// occupancy win (77 VGPR) lost 1.08-1.17x on every fixture (run 1), so
// this twin tests the other side of the same trade — fewer live pipeline
// registers at the manifest's own addressing — before the down cliff
// question closes. Bit-exact expected (the fold order per group is
// unchanged by unrolling; the w36a rule).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ferrite_w58_dn_body_nu(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t h = lane >> 4;
    const uint32_t c = lane & 15u;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float rs = rs_exp[out_row];

    constexpr uint32_t kTcqRowsDown = 256u;
    const uint64_t wr = out_row;
    const uint64_t w1 = (out_row % kTcqRowsDown) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRowsDown);
    const uint64_t w2 = (out_row % kTcqRowsDown) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRowsDown);
    const uint64_t w3 = (out_row % kTcqRowsDown) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRowsDown);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes);

    const uint32_t srow = threadIdx.x >> 3;
    const uint32_t scol = (threadIdx.x & 7u) * 16u;
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[16];

    ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GX_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + kb];
        }
        __syncthreads();

        const float cf = (colf != nullptr ? cf_exp[kb] : 1.0f) * rs;
        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

        // Wave 58A D2 nu: the w35a unroll-2 lever REVERSED.
        #pragma unroll 1
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                s_x + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);

            const uint32_t woff = ((kb * 8u + ks) << 1) + h;
            const uint32_t W0 = p0[woff];
            const uint32_t W1 = p1[woff];
            const uint32_t W2 = p2[woff];
            const uint32_t W3 = p3[woff];
            ferrite_i2v b;
            const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
            b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

            raw = ferrite_gx_i8_step(a_frag, b, raw);
        }

        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[row_j], acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t slot = grp_in_slots[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc[j] * w;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_nu(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body_nu(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ---------------------------------------------------------------------------
// Wave 58A D2 — the gate_up TRIM twin (PROBE-ONLY): ferrite_w50_gu_wide_body<2>
// VERBATIM (the NW = 2 K-split form; the SDOT4 branch is omitted — the
// trim twin compiles SDOT4 = false only) with the two register trims the
// brief's "98 -> <= 96" ask needs:
//   1. NCOLF — the live container always passes colf = nullptr, so the
//      cf_exp pointer (2 VGPR) and its per-kb branch leave the body;
//      cf = rs verbatim (the nullptr arm's value).
//   2. u32 x offset — the staged-activation row pointer becomes the base
//      + u32 element offset (the w44 "4 x u32 beats 4 x 64-bit pointers"
//      trick; the down u32 re-body measured this form bit-exact).
// The down trims (75/77 VGPR) LOST 1.05-1.18x on every fixture across two
// probe runs, so this twin tests whether the gate_up trim crosses the
// cliff at any cost. NCOLF is value-exact (the dropped arm was the taken
// one); the probe diffs the f32 mid plane.
// ---------------------------------------------------------------------------
template <uint32_t NW, bool NCOLF = false>
__device__ __forceinline__ void ferrite_w58_gu_trim_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t h = lane >> 4;
    const uint32_t c = lane & 15u;
    const uint32_t colw = wave & (NW - 1u);
    const uint32_t kq = wave / NW;

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t words_per_row = k_dim >> 3;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    // Trim 1 (NCOLF): the cf_exp pointer leaves the body when the live
    // container's colf is nullptr — cf folds to rs below.
    const float* cf_exp = NCOLF ? nullptr
        : colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const uint32_t* w_words = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t n_kblocks = k_dim >> 7;

    // This wave's 128-K block range: the split never cuts a scale group.
    const uint32_t kb_per = n_kblocks * NW / 4u;
    const uint32_t kq_cnt = 4u / NW;
    const uint32_t kb_lo = kq * kb_per;
    const uint32_t kb_hi = kb_lo + kb_per;

    // K-quarter reduction buffer (the UPPER quarters store their partials;
    // quarter 0 keeps its own in registers and adds them in the epilogue).
    __shared__ float s_acc[16 * NW * 16u * (4u / NW - 1u) * 2u];
    __shared__ __attribute__((aligned(16))) int8_t s_x[kq_cnt * 16 * FERRITE_GX_PITCH_X];
    __shared__ float s_xsc[kq_cnt * 16];

    const uint32_t gtid = threadIdx.x & 63u;
    const uint32_t srow = gtid >> 2;
    const uint32_t scol = (gtid & 3u) * 32u;
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    // Trim 2: u32 element offset into the i8 activation plane.
    const uint32_t x_off = static_cast<uint32_t>(tok_m) * k_dim + scol;

    const uint32_t col = blockIdx.x * (NW * 16u) + colw * 16u + c;
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;

    ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(x_i8 + x_off + kb * 128u);
        const uint4 v1 = *reinterpret_cast<const uint4*>(x_i8 + x_off + kb * 128u + 16u);
        const uint32_t kbase = kq * 16u * FERRITE_GX_PITCH_X;
        *reinterpret_cast<uint4*>(s_x + kbase + srow * FERRITE_GX_PITCH_X + scol) = v0;
        *reinterpret_cast<uint4*>(s_x + kbase + srow * FERRITE_GX_PITCH_X + scol + 16u) = v1;
        if (gtid < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(gtid, m_cnt - 1u)];
            s_xsc[kq * 16u + gtid] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            constexpr uint32_t kTcqRows = 128u;
            const uint32_t r1 = (row % kTcqRows) >= 1u ? (row - 1u) : (row - 1u + kTcqRows);
            const uint32_t r2 = (row % kTcqRows) >= 2u ? (row - 2u) : (row - 2u + kTcqRows);
            const uint32_t r3 = (row % kTcqRows) >= 3u ? (row - 3u) : (row - 3u + kTcqRows);
            const uint32_t o0 = row * words_per_row;
            const uint32_t o1 = r1 * words_per_row;
            const uint32_t o2 = r2 * words_per_row;
            const uint32_t o3 = r3 * words_per_row;
            const float rs = rs_exp[row];
            ferrite_f32v& acc = plane == 0u ? acc_g : acc_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + kbase + c * FERRITE_GX_PITCH_X + ks * 16u + h * 8u);
                const uint32_t woff = ((kb * 8u + ks) << 1) + h;
                const uint32_t W0 = w_words[o0 + woff];
                const uint32_t W1 = w_words[o1 + woff];
                const uint32_t W2 = w_words[o2 + woff];
                const uint32_t W3 = w_words[o3 + woff];
                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q((((W3 >> 0) & 0xFu) << 12) | (((W2 >> 0) & 0xFu) << 8) | (((W1 >> 0) & 0xFu) << 4) | ((W0 >> 0) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q((((W3 >> 4) & 0xFu) << 12) | (((W2 >> 4) & 0xFu) << 8) | (((W1 >> 4) & 0xFu) << 4) | ((W0 >> 4) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q((((W3 >> 8) & 0xFu) << 12) | (((W2 >> 8) & 0xFu) << 8) | (((W1 >> 8) & 0xFu) << 4) | ((W0 >> 8) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q((((W3 >>12) & 0xFu) << 12) | (((W2 >>12) & 0xFu) << 8) | (((W1 >>12) & 0xFu) << 4) | ((W0 >>12) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q((((W3 >>16) & 0xFu) << 12) | (((W2 >>16) & 0xFu) << 8) | (((W1 >>16) & 0xFu) << 4) | ((W0 >>16) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q((((W3 >>20) & 0xFu) << 12) | (((W2 >>20) & 0xFu) << 8) | (((W1 >>20) & 0xFu) << 4) | ((W0 >>20) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q((((W3 >>24) & 0xFu) << 12) | (((W2 >>24) & 0xFu) << 8) | (((W1 >>24) & 0xFu) << 4) | ((W0 >>24) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q((((W3 >>28) & 0xFu) << 12) | (((W2 >>28) & 0xFu) << 8) | (((W1 >>28) & 0xFu) << 4) | ((W0 >>28) & 0xFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);
                raw = ferrite_gx_i8_step(a_frag, b, raw);
            }

            // Trim 1 (NCOLF): cf = rs — the colf == nullptr arm verbatim.
            const float cf = (NCOLF ? 1.0f : (colf != nullptr ? cf_exp[kb] : 1.0f)) * rs;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), cf * s_xsc[kq * 16u + row_j], acc[j]);
            }
        }
        __syncthreads();
    }

    if (kq != 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            const uint32_t cidx = colw * 16u + c;
            const uint32_t sbase = ((row_j * NW * 16u + cidx) * (kq_cnt - 1u) + (kq - 1u)) * 2u;
            s_acc[sbase + 0u] = acc_g[j];
            s_acc[sbase + 1u] = acc_u[j];
        }
    }
    __syncthreads();

    if (kq == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const uint32_t cidx = colw * 16u + c;
                float g = acc_g[j];
                float u = acc_u[j];
                #pragma unroll
                for (uint32_t sq = 0u; sq < kq_cnt - 1u; ++sq) {
                    const uint32_t sbase = ((row_j * NW * 16u + cidx) * (kq_cnt - 1u) + sq) * 2u;
                    g += s_acc[sbase + 0u];
                    u += s_acc[sbase + 1u];
                }
                const float v = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                if (FERRITE_W50_MID_F32) {
                    reinterpret_cast<float*>(out_bf16)[static_cast<uint64_t>(out_slot) * inter_dim + col] = v;
                } else {
                    out_bf16[static_cast<uint64_t>(out_slot) * inter_dim + col] = ferrite_f32_to_bf16(v);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_trim(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w58_gu_trim_body<2, true>(x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// ---------------------------------------------------------------------------
// Wave 60A D2-B — the N_TILE = 128 down twin (PROBE-ONLY until a multi-run
// A/B win): the manifest body verbatim with 128-row tiles (grid.x =
// hidden/128 = 16, block 256 = eight 16-row waves). Halves the workgroup
// count and the empty-group tail at T = 5..8; the per-wave serial K walk
// is unchanged. Bit-exact vs the manifest by construction (same body, same
// fold order); the gate re-measures its real VGPR.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_n128(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w58_dn_body(mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes, 128u);
}

// ---------------------------------------------------------------------------
// Wave 60A D2-A — the persistent/compacted MoE twins (PROBE-ONLY until a
// multi-run A/B win). The routed T = 5..8 grouped launches carry
// grid.y = max_groups = T * 8 with ~30-33% trailing count=0 groups (the
// T8-G45 fixture: 19 empty y-rows x the x-tile count). Both twins launch
// grid.y = P <= max_groups and walk the builder's DENSE active-group range
// [0, n_groups) with stride P — the builder (ferrite_w55_build_groups_body)
// packs active groups at the front and zeroes the tail — so ZERO empty
// workgroups are ever launched while n_groups >= P, and the CU load
// balancing across variable m_cnt = 1..16 is automatic.
//
// Arithmetic = the manifest body verbatim, one group per iteration -> the
// output planes are bit-exact vs the fixed-grid twin at every fixture (the
// probe diffs both). The leading __syncthreads() orders the previous
// iteration's s_acc reads (gate_up) / s_x WMMA reads (down) against the
// next iteration's staging writes; it is uniform across the workgroup
// because g depends only on blockIdx.y.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_persist(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    const uint32_t stride = gridDim.y;
    for (uint32_t g = ferrite_block_y(); ; g += stride) {
        const uint32_t m = __builtin_amdgcn_readfirstlane(grp_counts[g]);
        if (m == 0u) break;   // dense packing: the first zero ends the range
        __syncthreads();
        ferrite_w50_gu_wide_body<2>(x_i8, x_scales, codes, row_scales, colf,
            grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
            k_dim, inter_dim, exp_stride_bytes, g);
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_grouped_m16_exact_persist(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t stride = gridDim.y;
    for (uint32_t g = ferrite_block_y(); ; g += stride) {
        const uint32_t m = __builtin_amdgcn_readfirstlane(grp_counts[g]);
        if (m == 0u) break;   // dense packing: the first zero ends the range
        __syncthreads();
        ferrite_w58_dn_body(mid_i8, mid_scales, codes, row_scales, colf,
            grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
            out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes, 64u, g);
    }
}

// ============================================================================
// Wave 65A — Clean-room unit-tiled 1024-B layout + sudot4/kRbBias/red16/rot
// dot_run MoE kernels (Stage 1: clean-room kernels + cold-DRAM proof).
//
// Unit-tiled 1024-byte layout:
//   [n_experts][out_dim / 16][K / 128][32 lanes][8 u32s]
//   Inside unit (rt, kb), lane l in 0..31 owns 4 consecutive K-columns
//   (kb*128 + 4*l + e, e = 0..3) across 16 rows (rt*16 + r, r = 0..15):
//     d[2*e + 0] holds rows r = 15..8 in nibbles 0..7 (q = 0..7, r = 15 - q)
//     d[2*e + 1] holds rows r =  7..0 in nibbles 0..7 (q = 8..15, r = 15 - q)
//   Total byte size = out_dim * (K / 2) — ZERO extra VRAM vs row-major.
// ============================================================================

typedef float ferrite_w65_f16v __attribute__((ext_vector_type(16)));

template <class T>
__device__ __forceinline__ T ferrite_w65_ldg(const T* p) {
    return *(const __attribute__((address_space(1))) T*)p;
}

template <class T>
__device__ __forceinline__ T* ferrite_w65_uniform(T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u)));
    const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    return reinterpret_cast<T*>((hi << 32) | lo);
}

__device__ __forceinline__ float ferrite_w65_pick(bool c, float x, float y) {
    return c ? x : y;
}

template <int CTRL>
__device__ __forceinline__ float ferrite_w65_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xFu, 0xFu, true)
    );
}

__device__ __forceinline__ float ferrite_w65_swap16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ferrite_w65_red16(ferrite_w65_f16v& a, uint32_t lane) {
    const bool l1 = (lane & 1u) != 0u;
    const bool l2 = (lane & 2u) != 0u;
    const bool l4 = (lane & 4u) != 0u;
    const bool l8 = (lane & 8u) != 0u;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        a[q] = ferrite_w65_dpp_xor_add<0x161>(a[q]);
    }
    b0 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[8],  a[0]));
    b1 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[9],  a[1]));
    b2 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[10], a[2]));
    b3 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[11], a[3]));
    b4 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[12], a[4]));
    b5 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[13], a[5]));
    b6 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[14], a[6]));
    b7 = ferrite_w65_dpp_xor_add<0x162>(ferrite_w65_pick(l1, a[15], a[7]));
    const float c0 = ferrite_w65_dpp_xor_add<0x164>(ferrite_w65_pick(l2, b4, b0));
    const float c1 = ferrite_w65_dpp_xor_add<0x164>(ferrite_w65_pick(l2, b5, b1));
    const float c2 = ferrite_w65_dpp_xor_add<0x164>(ferrite_w65_pick(l2, b6, b2));
    const float c3 = ferrite_w65_dpp_xor_add<0x164>(ferrite_w65_pick(l2, b7, b3));
    const float d0 = ferrite_w65_dpp_xor_add<0x168>(ferrite_w65_pick(l4, c2, c0));
    const float d1 = ferrite_w65_dpp_xor_add<0x168>(ferrite_w65_pick(l4, c3, c1));
    const float v = ferrite_w65_pick(l8, d1, d0);
    return v + ferrite_w65_swap16(v);
}

__device__ __forceinline__ uint32_t ferrite_w65_red16_row(uint32_t lane) {
    return ((lane & 1u) << 3) | ((lane & 2u) << 1) | ((lane & 4u) >> 1) | ((lane & 8u) >> 3);
}

struct FerriteW65Raw {
    uint32_t d[8];
    uint32_t p[4];
};

__device__ __forceinline__ FerriteW65Raw ferrite_w65_fetch_unit(
    const uint8_t* w_units,
    uint32_t rt,
    uint32_t kb,
    uint32_t nkb,
    uint32_t run_tiles,
    uint32_t lane,
    bool live
) {
    FerriteW65Raw r{};
    if (!live) return r;
    const uint64_t lane_off = static_cast<uint64_t>(lane) * 32ull;
    const uint8_t* unit = w_units + (static_cast<uint64_t>(rt) * nkb + kb) * 1024ull + lane_off;
    const uint4 v0 = ferrite_w65_ldg(reinterpret_cast<const uint4*>(unit));
    const uint4 v1 = ferrite_w65_ldg(reinterpret_cast<const uint4*>(unit + 16ull));
    r.d[0] = v0.x; r.d[1] = v0.y; r.d[2] = v0.z; r.d[3] = v0.w;
    r.d[4] = v1.x; r.d[5] = v1.y; r.d[6] = v1.z; r.d[7] = v1.w;

    const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
    const uint32_t* up = reinterpret_cast<const uint32_t*>(
        w_units + (static_cast<uint64_t>(rp) * nkb + kb) * 1024ull + lane_off);
    r.p[0] = ferrite_w65_ldg(up + 0);
    r.p[1] = ferrite_w65_ldg(up + 2);
    r.p[2] = ferrite_w65_ldg(up + 4);
    r.p[3] = ferrite_w65_ldg(up + 6);
    return r;
}

__device__ __forceinline__ uint32_t ferrite_w65_state(
    const FerriteW65Raw& r,
    uint32_t mw0,
    uint32_t mw1,
    uint32_t q,
    uint32_t e
) {
    const uint32_t o = 4u * q;
    const uint32_t i = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t lo = (i == 0u) ? r.d[2u * e] : r.d[2u * e + 1u];
    if (s + 16u <= 32u) {
        return (lo >> s) & 0xFFFFu;
    }
    if (s == 24u) {
        const uint32_t hi = (i == 0u) ? r.d[2u * e + 1u] : r.p[e];
        return __builtin_amdgcn_perm(hi, lo, 0x0C0C0403u);
    }
    const uint32_t mw = (i == 0u) ? mw0 : mw1;
    return (mw >> (s - 16u)) & 0xFFFFu;
}

// GPU repack kernel: converts [n_experts, out_dim, k_dim/2] row-major codes
// into the 1024-byte unit-tiled layout [n_experts, out_dim/16, k_dim/128, 32, 8].
// Grid (ceil((out_dim/16 * k_dim/128) / 4), n_experts, 1), block 128 (4 waves).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_repack_trellis_u4_unit(
    const uint8_t* __restrict__ src_codes,
    uint8_t* __restrict__ dst_units,
    uint32_t n_experts,
    uint32_t out_dim,
    uint32_t k_dim,
    uint64_t src_exp_stride_bytes,
    uint64_t dst_exp_stride_bytes
) {
    const uint32_t exp_id = ferrite_block_y();
    if (exp_id >= n_experts) return;
    const uint32_t n_rt = out_dim >> 4;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t unit_idx = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (unit_idx >= n_rt * nkb) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rt = unit_idx / nkb;
    const uint32_t kb = unit_idx - rt * nkb;

    const uint64_t row_bytes = static_cast<uint64_t>(k_dim) >> 1;
    const uint8_t* src_base = src_codes
        + static_cast<uint64_t>(exp_id) * src_exp_stride_bytes
        + static_cast<uint64_t>(rt * 16u) * row_bytes;
    const uint64_t col_byte_off = static_cast<uint64_t>(kb) * 64ull + static_cast<uint64_t>(lane) * 2ull;

    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
    uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;

    #pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint32_t r = 15u - q;
        const uint32_t w = *reinterpret_cast<const uint16_t*>(
            src_base + static_cast<uint64_t>(r) * row_bytes + col_byte_off);
        const uint32_t sh = q * 4u;
        d0 |= ((w >> 0) & 0xFu) << sh;
        d2 |= ((w >> 4) & 0xFu) << sh;
        d4 |= ((w >> 8) & 0xFu) << sh;
        d6 |= ((w >> 12) & 0xFu) << sh;
    }
    #pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint32_t r = 7u - q;
        const uint32_t w = *reinterpret_cast<const uint16_t*>(
            src_base + static_cast<uint64_t>(r) * row_bytes + col_byte_off);
        const uint32_t sh = q * 4u;
        d1 |= ((w >> 0) & 0xFu) << sh;
        d3 |= ((w >> 4) & 0xFu) << sh;
        d5 |= ((w >> 8) & 0xFu) << sh;
        d7 |= ((w >> 12) & 0xFu) << sh;
    }

    uint8_t* dst_lane = dst_units
        + static_cast<uint64_t>(exp_id) * dst_exp_stride_bytes
        + static_cast<uint64_t>(unit_idx) * 1024ull
        + static_cast<uint64_t>(lane) * 32ull;
    *reinterpret_cast<uint4*>(dst_lane) = make_uint4(d0, d1, d2, d3);
    *reinterpret_cast<uint4*>(dst_lane + 16ull) = make_uint4(d4, d5, d6, d7);
}

// Core dot_run<KW, NR, RUN_TILES> for 1 or 2 activation rows.
// Computes unscaled-by-row_scale dot sums for 16 output rows of tile `rt`,
// returning lane `l`'s reduced value for tile row `ferrite_w65_red16_row(l)`
// in out_v[0..NR-1].
template <uint32_t KW, uint32_t NR, uint32_t RUN_TILES>
__device__ __forceinline__ void ferrite_w65_dot_run(
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const float* __restrict__ xs0,
    const float* __restrict__ xs1,
    float (&out_v)[2]
) {
    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t rot = (KW == 1u) ? (rt % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kx(kph), nkb, RUN_TILES, lane, kph < nkb);
    FerriteW65Raw nxt{};
    uint32_t xc0 = (kph < nkb)
        ? ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kx(kph) * 128u + 4u * lane))
        : 0u;
    uint32_t xc1 = (NR == 2u && kph < nkb)
        ? ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kx(kph) * 128u + 4u * lane))
        : 0u;

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        uint32_t xn0 = 0u;
        uint32_t xn1 = 0u;
        if (kq + KW < nkb) {
            const uint32_t kn = kx(kq + KW);
            nxt = ferrite_w65_fetch_unit(w_units, rt, kn, nkb, RUN_TILES, lane, true);
            xn0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kn * 128u + 4u * lane));
            if constexpr (NR == 2u) {
                xn1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kn * 128u + 4u * lane));
            }
        }

        const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
        const uint32_t xs0_0 = __builtin_amdgcn_perm(0u, xc0, 0x00000000u);
        const uint32_t xs0_1 = __builtin_amdgcn_perm(0u, xc0, 0x01010101u);
        const uint32_t xs0_2 = __builtin_amdgcn_perm(0u, xc0, 0x02020202u);
        const uint32_t xs0_3 = __builtin_amdgcn_perm(0u, xc0, 0x03030303u);
        const float s0 = fb * ferrite_w65_ldg(xs0 + kb);
        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        uint32_t xs1_0 = 0u, xs1_1 = 0u, xs1_2 = 0u, xs1_3 = 0u;
        float s1 = 0.0f;
        int b0_1 = 0;
        if constexpr (NR == 2u) {
            xs1_0 = __builtin_amdgcn_perm(0u, xc1, 0x00000000u);
            xs1_1 = __builtin_amdgcn_perm(0u, xc1, 0x01010101u);
            xs1_2 = __builtin_amdgcn_perm(0u, xc1, 0x02020202u);
            xs1_3 = __builtin_amdgcn_perm(0u, xc1, 0x03030303u);
            s1 = fb * ferrite_w65_ldg(xs1 + kb);
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        const uint32_t mw0_0 = __builtin_amdgcn_alignbit(cur.d[1], cur.d[0], 16u);
        const uint32_t mw0_1 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
        const uint32_t mw0_2 = __builtin_amdgcn_alignbit(cur.d[5], cur.d[4], 16u);
        const uint32_t mw0_3 = __builtin_amdgcn_alignbit(cur.d[7], cur.d[6], 16u);
        const uint32_t mw1_0 = __builtin_amdgcn_alignbit(cur.p[0], cur.d[1], 16u);
        const uint32_t mw1_1 = __builtin_amdgcn_alignbit(cur.p[1], cur.d[3], 16u);
        const uint32_t mw1_2 = __builtin_amdgcn_alignbit(cur.p[2], cur.d[5], 16u);
        const uint32_t mw1_3 = __builtin_amdgcn_alignbit(cur.p[3], cur.d[7], 16u);

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            const uint32_t h0 = (__umul24(ferrite_w65_state(cur, mw0_0, mw1_0, q, 0u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h0), true, static_cast<int>(xs0_0), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h0), true, static_cast<int>(xs1_0), d1, false);
            }

            const uint32_t h1 = (__umul24(ferrite_w65_state(cur, mw0_1, mw1_1, q, 1u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h1), true, static_cast<int>(xs0_1), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h1), true, static_cast<int>(xs1_1), d1, false);
            }

            const uint32_t h2 = (__umul24(ferrite_w65_state(cur, mw0_2, mw1_2, q, 2u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h2), true, static_cast<int>(xs0_2), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h2), true, static_cast<int>(xs1_2), d1, false);
            }

            const uint32_t h3 = (__umul24(ferrite_w65_state(cur, mw0_3, mw1_3, q, 3u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h3), true, static_cast<int>(xs0_3), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h3), true, static_cast<int>(xs1_3), d1, false);
            }

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if constexpr (NR == 2u) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if constexpr (NR == 2u) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if constexpr (NR == 2u) fsum1 = 0.0f;
            nflush = 0u;
        }
        cur = nxt;
        xc0 = xn0;
        if constexpr (NR == 2u) xc1 = xn1;
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if constexpr (NR == 2u) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if constexpr (NR == 2u) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }
}

__device__ __forceinline__ void ferrite_w65_decode_to_lds(
    const FerriteW65Raw& cur,
    uint32_t lane,
    uint8_t* trw
) {
    const uint32_t mw0_0 = __builtin_amdgcn_alignbit(cur.d[1], cur.d[0], 16u);
    const uint32_t mw0_1 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
    const uint32_t mw0_2 = __builtin_amdgcn_alignbit(cur.d[5], cur.d[4], 16u);
    const uint32_t mw0_3 = __builtin_amdgcn_alignbit(cur.d[7], cur.d[6], 16u);
    const uint32_t mw1_0 = __builtin_amdgcn_alignbit(cur.p[0], cur.d[1], 16u);
    const uint32_t mw1_1 = __builtin_amdgcn_alignbit(cur.p[1], cur.d[3], 16u);
    const uint32_t mw1_2 = __builtin_amdgcn_alignbit(cur.p[2], cur.d[5], 16u);
    const uint32_t mw1_3 = __builtin_amdgcn_alignbit(cur.p[3], cur.d[7], 16u);

    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        const int v0 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_0, mw1_0, q, 0u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v1 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_1, mw1_1, q, 1u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v2 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_2, mw1_2, q, 2u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v3 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_3, mw1_3, q, 3u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const uint32_t packed = (static_cast<uint32_t>(v0) & 0xFFu)
                              | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(trw + (15u - q) * 144u + 4u * lane) = packed;
    }
}

// Shared body for fused dot_run gate_up:
//   - RTB output tiles per block (each 16 rows -> RTB*16 columns/block)
//   - KW waves per tile (KW=1: zero barriers, zero LDS for dot_run; KW=2: 2 K-waves + LDS reduction)
//   - m_cnt <= 3: unit-tiled dot_run (2.2x faster on cold DRAM)
//   - m_cnt >= 4: unit-tiled WMMA (decodes each 1024-B unit once across up to 16 rows)
template <uint32_t KW, uint32_t RTB>
__device__ __forceinline__ void ferrite_w65_gu_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t rtb = wave / KW;
    const uint32_t kph = wave % KW;

    const uint32_t rt_g = blockIdx.x * RTB + rtb;
    const uint32_t row_g = rt_g * 16u;
    if (m_cnt <= 3u && row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    union GuShared {
        uint8_t tr[KW * RTB * kTrBytes];
        float acc[RTB * KW * 16u * 16u * 2u];
        float red[RTB * KW * 32u * 2u];
    };
    __shared__ __attribute__((aligned(16))) GuShared u_lds;
    __shared__ float s_xsc[KW * RTB * 16u];

    if (m_cnt >= 4u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool live_tile = (row_g < inter_dim);

        if (live_tile) {
            uint8_t* const trw = u_lds.tr + wave * kTrBytes;
            for (uint32_t kb = kph; kb < nkb; kb += KW) {
                if (h == 0u) {
                    s_xsc[wave * 16u + c] = ferrite_w65_ldg(xs_c + kb);
                }
                ferrite_i2v a8[8];
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    a8[ks] = *reinterpret_cast<const ferrite_i2v*>(
                        x_c + kb * 128u + ks * 16u + h * 8u);
                }
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;

                #pragma unroll 1
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                    const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 8u, lane, true);
                    ferrite_w65_decode_to_lds(cur, lane, trw);
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                            trw + c * kTrPitch + ks * 16u + h * 8u);
                        raw = ferrite_gx_i8_step(a8[ks], b_frag, raw);
                    }
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        acc[j] = __builtin_fmaf(
                            static_cast<float>(raw[j]), fb * s_xsc[wave * 16u + row_j], acc[j]);
                    }
                }
            }
        }

        if constexpr (KW > 1u) {
            __syncthreads();
            if (live_tile && kph != 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const uint32_t idx = ((wave * 16u + row_j) * 16u + c) * 2u;
                    u_lds.acc[idx + 0u] = acc_g[j];
                    u_lds.acc[idx + 1u] = acc_u[j];
                }
            }
            __syncthreads();
            if (!live_tile || kph != 0u) return;
        } else if (!live_tile) {
            return;
        }

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        float* out_f32 = reinterpret_cast<float*>(out_bf16);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                float g = acc_g[j];
                float u = acc_u[j];
                if constexpr (KW > 1u) {
                    #pragma unroll
                    for (uint32_t w = 1u; w < KW; ++w) {
                        const uint32_t idx = (((rtb * KW + w) * 16u + row_j) * 16u + c) * 2u;
                        g += u_lds.acc[idx + 0u];
                        u += u_lds.acc[idx + 1u];
                    }
                }
                g *= rs_g;
                u *= rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
            }
        }
        return;
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    float* out_f32 = reinterpret_cast<float*>(out_bf16);

    auto run_pair = [&](uint32_t m_base, bool is_single, float* s_red) {
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + ((m_base + 1u < m_cnt) ? (m_base + 1u) : m_base);
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w65_dot_run<KW, 1u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<KW, 1u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w65_dot_run<KW, 2u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<KW, 2u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        if constexpr (KW > 1u) {
            const uint32_t woff = wave * 32u * 2u + lane * 2u;
            s_red[woff + 0u] = og;
            s_red[woff + 1u] = ou;
            __syncthreads();
            if (kph == 0u) {
                og = 0.0f;
                ou = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < KW; ++w) {
                    const uint32_t roff = (rtb * KW + w) * 32u * 2u + lane * 2u;
                    og += s_red[roff + 0u];
                    ou += s_red[roff + 1u];
                }
                const uint32_t m = lane >> 4;
                if (m_base + m < m_cnt) {
                    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
                    const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
                    const float g = og * rs_g;
                    const float u = ou * rs_u;
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    const int32_t out_slot = (m == 0u) ? slot0 : slot1;
                    out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
                }
            }
        } else {
            (void)s_red;
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
                const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
                const float g = og * rs_g;
                const float u = ou * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = (m == 0u) ? slot0 : slot1;
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
            }
        }
    };

    float* s_red_ptr = (KW > 1u) ? u_lds.red : nullptr;

    if (m_cnt == 1u) {
        run_pair(0u, true, s_red_ptr);
    } else {
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            run_pair(m_base, m_base + 1u >= m_cnt, s_red_ptr);
            if constexpr (KW > 1u) {
                if (m_base + 2u < m_cnt) __syncthreads();
            }
        }
    }
}

// Shared body for dot_run down:
//   - RTB waves per block, TPW output tiles per wave (KW=1 zero-barrier, zero-LDS for dot_run)
//   - K-block channel rotation rot = rt % nkb inside ferrite_w65_dot_run
//   - m_cnt >= 4: unit-tiled WMMA (decodes each 1024-B unit once across up to 16 rows)
template <uint32_t RTB, uint32_t TPW>
__device__ __forceinline__ void ferrite_w65_dn_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[RTB * kTrBytes];
    __shared__ float s_xsc[RTB * 16u];

    if (m_cnt >= 4u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t in_slot_c = grp_in_slots[group * 16u + sm];
        const int8_t* x_c = mid_i8 + static_cast<uint64_t>(in_slot_c) * inter_dim;
        const float* xs_c = mid_scales + static_cast<uint64_t>(in_slot_c) * nkb;
        uint8_t* const trw = s_tr + wave * kTrBytes;

        #pragma unroll
        for (uint32_t tw = 0u; tw < TPW; ++tw) {
            const uint32_t rt = (blockIdx.x * RTB + wave) * TPW + tw;
            const uint32_t row0 = rt * 16u;
            if (row0 >= hidden_dim) continue;

            ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                if (h == 0u) {
                    s_xsc[wave * 16u + c] = ferrite_w65_ldg(xs_c + kb);
                }
                const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 16u, lane, true);
                ferrite_w65_decode_to_lds(cur, lane, trw);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        x_c + kb * 128u + ks * 16u + h * 8u);
                    const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw + c * kTrPitch + ks * 16u + h * 8u);
                    raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                }
                if (kb + 1u < nkb || tw + 1u < TPW) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                }
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    acc[j] = __builtin_fmaf(
                        static_cast<float>(raw[j]), fb * s_xsc[wave * 16u + row_j], acc[j]);
                }
            }

            const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                if (row_j < m_cnt) {
                    const int32_t slot = grp_in_slots[group * 16u + row_j];
                    const float w = grp_weights[group * 16u + row_j];
                    out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                        acc[j] * rsq * w;
                }
            }
        }
        return;
    }

    auto do_tile = [&](uint32_t rt) {
        const uint32_t row0 = rt * 16u;
        if (row0 >= hidden_dim) return;
        const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);

        auto run_pair = [&](uint32_t m_base, bool is_single) {
            const uint32_t i0 = group * 16u + m_base;
            const uint32_t i1 = group * 16u + ((m_base + 1u < m_cnt) ? (m_base + 1u) : m_base);
            const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
            const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
            const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
            const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);

            const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
            const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
            const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
            const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;

            float v[2];
            if (is_single) {
                ferrite_w65_dot_run<1u, 1u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            } else {
                ferrite_w65_dot_run<1u, 2u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            }
            const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const int32_t slot = (m == 0u) ? slot0 : slot1;
                const float w = (m == 0u) ? w0 : w1;
                out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
            }
        };

        if (m_cnt == 1u) {
            run_pair(0u, true);
        } else {
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                run_pair(m_base, m_base + 1u >= m_cnt);
            }
        }
    };

    #pragma unroll
    for (uint32_t tw = 0u; tw < TPW; ++tw) {
        do_tile((blockIdx.x * RTB + wave) * TPW + tw);
    }
}

// ============================================================================
// Wave 66B — Probe candidates:
//   1. ferrite_w66_mid_fwht128_dpp: float4 load + DPP FWHT-128 + DPP reduce_max
//   2. Zero-LDS register-transpose WMMA + dot_run variants (down & gate_up)
//   3. ferrite_w66_moe_dotrun_gu_fwht_i8: Fused dot_run gate_up + SiLU*up +
//      FWHT-128 + quant_i8 (eliminates f32 mid DRAM round-trip & 40 launches)
// ============================================================================

// Wave 66B — DPP helpers moved above ferrite_moe_mid_fwht128_quant_i8 on promotion.
extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_mid_fwht128_dpp(
    const uint16_t* __restrict__ mid_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t inter_dim
) {
    ferrite_w66_mid_fwht128_dpp_body(mid_bf16, out_i8, out_scales, inter_dim);
}

typedef uint32_t ferrite_w66_u16v __attribute__((ext_vector_type(16)));

// Zero-LDS decode + 16x16 in-register transpose directly into WMMA B fragments.
__device__ __forceinline__ void ferrite_w66_decode_to_wmma_reg(
    const FerriteW65Raw& cur,
    uint32_t lane,
    ferrite_i2v (&b_out)[8]
) {
    const uint32_t mw0_0 = __builtin_amdgcn_alignbit(cur.d[1], cur.d[0], 16u);
    const uint32_t mw0_1 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
    const uint32_t mw0_2 = __builtin_amdgcn_alignbit(cur.d[5], cur.d[4], 16u);
    const uint32_t mw0_3 = __builtin_amdgcn_alignbit(cur.d[7], cur.d[6], 16u);
    const uint32_t mw1_0 = __builtin_amdgcn_alignbit(cur.p[0], cur.d[1], 16u);
    const uint32_t mw1_1 = __builtin_amdgcn_alignbit(cur.p[1], cur.d[3], 16u);
    const uint32_t mw1_2 = __builtin_amdgcn_alignbit(cur.p[2], cur.d[5], 16u);
    const uint32_t mw1_3 = __builtin_amdgcn_alignbit(cur.p[3], cur.d[7], 16u);

    ferrite_w66_u16v t;
    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        const int v0 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_0, mw1_0, q, 0u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v1 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_1, mw1_1, q, 1u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v2 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_2, mw1_2, q, 2u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v3 = ferrite_trellis_mad_q(ferrite_w65_state(cur, mw0_3, mw1_3, q, 3u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        t[15u - q] = (static_cast<uint32_t>(v0) & 0xFFu)
                   | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
                   | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
                   | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
    }

    const bool b0 = (lane & 1u) != 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; i += 2u) {
        const uint32_t p = ferrite_w66_xor1_u32(b0 ? t[i] : t[i + 1u]);
        if (b0) t[i] = p; else t[i + 1u] = p;
    }
    const bool b1 = (lane & 2u) != 0u;
    #pragma unroll
    for (uint32_t base = 0u; base < 16u; base += 4u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t p = ferrite_w66_xor2_u32(b1 ? t[base + j] : t[base + 2u + j]);
            if (b1) t[base + j] = p; else t[base + 2u + j] = p;
        }
    }
    const bool b2 = (lane & 4u) != 0u;
    #pragma unroll
    for (uint32_t base = 0u; base < 16u; base += 8u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t p = ferrite_w66_xor4_u32(b2 ? t[base + j] : t[base + 4u + j]);
            if (b2) t[base + j] = p; else t[base + 4u + j] = p;
        }
    }
    const bool b3 = (lane & 8u) != 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t p = ferrite_w66_xor8_u32(b3 ? t[j] : t[8u + j]);
        if (b3) t[j] = p; else t[8u + j] = p;
    }

    const uint32_t h = lane >> 4;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t sx = ferrite_w66_xor16_u32((h == 0u) ? t[4u * k + 2u] : t[4u * k + 0u]);
        const uint32_t sy = ferrite_w66_xor16_u32((h == 0u) ? t[4u * k + 3u] : t[4u * k + 1u]);
        b_out[k][0]      = static_cast<int>((h == 0u) ? t[4u * k + 0u] : sx);
        b_out[k][1]      = static_cast<int>((h == 0u) ? t[4u * k + 1u] : sy);
        b_out[4u + k][0] = static_cast<int>((h == 0u) ? sx : t[4u * k + 2u]);
        b_out[4u + k][1] = static_cast<int>((h == 0u) ? sy : t[4u * k + 3u]);
    }
}

// dot_run with K-block rotation enabled for ALL KW (not just KW==1)
template <uint32_t KW, uint32_t NR, uint32_t RUN_TILES>
__device__ __forceinline__ void ferrite_w66_dot_run_rot(
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const float* __restrict__ xs0,
    const float* __restrict__ xs1,
    float (&out_v)[2]
) {
    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t rot = rt % nkb;
    auto kx = [&](uint32_t k) -> uint32_t {
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kx(kph), nkb, RUN_TILES, lane, kph < nkb);
    FerriteW65Raw nxt{};
    uint32_t xc0 = (kph < nkb)
        ? ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kx(kph) * 128u + 4u * lane))
        : 0u;
    uint32_t xc1 = (NR == 2u && kph < nkb)
        ? ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kx(kph) * 128u + 4u * lane))
        : 0u;

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        uint32_t xn0 = 0u;
        uint32_t xn1 = 0u;
        if (kq + KW < nkb) {
            const uint32_t kn = kx(kq + KW);
            nxt = ferrite_w65_fetch_unit(w_units, rt, kn, nkb, RUN_TILES, lane, true);
            xn0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kn * 128u + 4u * lane));
            if constexpr (NR == 2u) {
                xn1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kn * 128u + 4u * lane));
            }
        }

        const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
        const uint32_t xs0_0 = __builtin_amdgcn_perm(0u, xc0, 0x00000000u);
        const uint32_t xs0_1 = __builtin_amdgcn_perm(0u, xc0, 0x01010101u);
        const uint32_t xs0_2 = __builtin_amdgcn_perm(0u, xc0, 0x02020202u);
        const uint32_t xs0_3 = __builtin_amdgcn_perm(0u, xc0, 0x03030303u);
        const float s0 = fb * ferrite_w65_ldg(xs0 + kb);
        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        uint32_t xs1_0 = 0u, xs1_1 = 0u, xs1_2 = 0u, xs1_3 = 0u;
        float s1 = 0.0f;
        int b0_1 = 0;
        if constexpr (NR == 2u) {
            xs1_0 = __builtin_amdgcn_perm(0u, xc1, 0x00000000u);
            xs1_1 = __builtin_amdgcn_perm(0u, xc1, 0x01010101u);
            xs1_2 = __builtin_amdgcn_perm(0u, xc1, 0x02020202u);
            xs1_3 = __builtin_amdgcn_perm(0u, xc1, 0x03030303u);
            s1 = fb * ferrite_w65_ldg(xs1 + kb);
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        const uint32_t mw0_0 = __builtin_amdgcn_alignbit(cur.d[1], cur.d[0], 16u);
        const uint32_t mw0_1 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
        const uint32_t mw0_2 = __builtin_amdgcn_alignbit(cur.d[5], cur.d[4], 16u);
        const uint32_t mw0_3 = __builtin_amdgcn_alignbit(cur.d[7], cur.d[6], 16u);
        const uint32_t mw1_0 = __builtin_amdgcn_alignbit(cur.p[0], cur.d[1], 16u);
        const uint32_t mw1_1 = __builtin_amdgcn_alignbit(cur.p[1], cur.d[3], 16u);
        const uint32_t mw1_2 = __builtin_amdgcn_alignbit(cur.p[2], cur.d[5], 16u);
        const uint32_t mw1_3 = __builtin_amdgcn_alignbit(cur.p[3], cur.d[7], 16u);

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            const uint32_t h0 = (__umul24(ferrite_w65_state(cur, mw0_0, mw1_0, q, 0u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h0), true, static_cast<int>(xs0_0), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h0), true, static_cast<int>(xs1_0), d1, false);
            }

            const uint32_t h1 = (__umul24(ferrite_w65_state(cur, mw0_1, mw1_1, q, 1u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h1), true, static_cast<int>(xs0_1), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h1), true, static_cast<int>(xs1_1), d1, false);
            }

            const uint32_t h2 = (__umul24(ferrite_w65_state(cur, mw0_2, mw1_2, q, 2u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h2), true, static_cast<int>(xs0_2), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h2), true, static_cast<int>(xs1_2), d1, false);
            }

            const uint32_t h3 = (__umul24(ferrite_w65_state(cur, mw0_3, mw1_3, q, 3u), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h3), true, static_cast<int>(xs0_3), d0, false);
            if constexpr (NR == 2u) {
                d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h3), true, static_cast<int>(xs1_3), d1, false);
            }

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if constexpr (NR == 2u) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if constexpr (NR == 2u) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if constexpr (NR == 2u) fsum1 = 0.0f;
            nflush = 0u;
        }
        cur = nxt;
        xc0 = xn0;
        if constexpr (NR == 2u) xc1 = xn1;
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if constexpr (NR == 2u) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if constexpr (NR == 2u) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }
}

// Down probe candidate 1: zero-LDS dot_run for all m_cnt
template <uint32_t RTB, uint32_t TPW>
__device__ __forceinline__ void ferrite_w66_dn_nol_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    #pragma unroll
    for (uint32_t tw = 0u; tw < TPW; ++tw) {
        const uint32_t rt = (blockIdx.x * RTB + wave) * TPW + tw;
        const uint32_t row0 = rt * 16u;
        if (row0 >= hidden_dim) continue;
        const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);

        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            const bool is_single = (m_base + 1u >= m_cnt);
            const uint32_t i0 = group * 16u + m_base;
            const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
            const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
            const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
            const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
            const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);

            const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
            const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
            const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
            const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;

            float v[2];
            if (is_single) {
                ferrite_w65_dot_run<1u, 1u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            } else {
                ferrite_w65_dot_run<1u, 2u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            }
            const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const int32_t slot = (m == 0u) ? slot0 : slot1;
                const float w = (m == 0u) ? w0 : w1;
                out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
            }
        }
    }
}

// Down probe candidate 2: ZERO-LDS for BOTH m_cnt <= 3 (dot_run) AND m_cnt >= 4 (reg-transpose WMMA)
template <uint32_t RTB, uint32_t TPW>
__device__ __forceinline__ void ferrite_w66_dn_regwmma_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    if (m_cnt >= 4u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t in_slot_c = grp_in_slots[group * 16u + sm];
        const int8_t* x_c = mid_i8 + static_cast<uint64_t>(in_slot_c) * inter_dim;
        const float* xs_c = mid_scales + static_cast<uint64_t>(in_slot_c) * nkb;

        #pragma unroll
        for (uint32_t tw = 0u; tw < TPW; ++tw) {
            const uint32_t rt = (blockIdx.x * RTB + wave) * TPW + tw;
            const uint32_t row0 = rt * 16u;
            if (row0 >= hidden_dim) continue;

            ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

                const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 16u, lane, true);
                ferrite_i2v b_frags[8];
                ferrite_w66_decode_to_wmma_reg(cur, lane, b_frags);

                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        x_c + kb * 128u + ks * 16u + h * 8u);
                    raw = ferrite_gx_i8_step(a_frag, b_frags[ks], raw);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const float sc_j = __shfl(xsc_fb, row_j, 32);
                    acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                }
            }

            const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                if (row_j < m_cnt) {
                    const int32_t slot = grp_in_slots[group * 16u + row_j];
                    const float w = grp_weights[group * 16u + row_j];
                    out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                        acc[j] * rsq * w;
                }
            }
        }
        return;
    }

    auto do_tile = [&](uint32_t rt) {
        const uint32_t row0 = rt * 16u;
        if (row0 >= hidden_dim) return;
        const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);

        auto run_pair = [&](uint32_t m_base, bool is_single) {
            const uint32_t i0 = group * 16u + m_base;
            const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
            const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
            const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
            const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
            const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);

            const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
            const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
            const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
            const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;

            float v[2];
            if (is_single) {
                ferrite_w65_dot_run<1u, 1u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            } else {
                ferrite_w65_dot_run<1u, 2u, 16u>(w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            }
            const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const int32_t slot = (m == 0u) ? slot0 : slot1;
                const float w = (m == 0u) ? w0 : w1;
                out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
            }
        };

        if (m_cnt == 1u) {
            run_pair(0u, true);
        } else {
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                run_pair(m_base, m_base + 1u >= m_cnt);
            }
        }
    };

    #pragma unroll
    for (uint32_t tw = 0u; tw < TPW; ++tw) {
        do_tile((blockIdx.x * RTB + wave) * TPW + tw);
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_dn_nol(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w66_dn_nol_body<4u, 1u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_dn_regwmma(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w66_dn_regwmma_body<4u, 1u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_dn_regwmma_tpw2(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w66_dn_regwmma_body<4u, 2u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// Gate_Up probe candidates:
//   - ferrite_w66_gu_kw2_rot: KW=2, RTB=2, rot=rt%nkb, reg-transpose WMMA (4096 B LDS vs 9472 B)
//   - ferrite_w66_gu_kw2_nol: KW=2, RTB=2, rot=rt%nkb, dot_run-only (1024 B LDS)
//   - ferrite_w66_gu_kw1_regwmma: KW=1, RTB=4, reg-transpose WMMA (0 B LDS!)
template <uint32_t KW, uint32_t RTB, bool USE_WMMA>
__device__ __forceinline__ void ferrite_w66_gu_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t rtb = wave / KW;
    const uint32_t kph = wave % KW;

    const uint32_t rt_g = blockIdx.x * RTB + rtb;
    const uint32_t row_g = rt_g * 16u;
    if (m_cnt <= 3u && row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    float* s_red_ptr = nullptr;
    float* s_acc_ptr = nullptr;
    if constexpr (KW > 1u) {
        if constexpr (USE_WMMA) {
            // Only kph > 0 writes to acc: RTB * (KW - 1) * 16 * 16 * 2 floats = 4096 B for KW=2, RTB=2.
            union GuRedAcc {
                float acc[RTB * (KW - 1u) * 16u * 16u * 2u];
                float red[RTB * KW * 32u * 2u];
            };
            __shared__ GuRedAcc u_lds;
            s_acc_ptr = u_lds.acc;
            s_red_ptr = u_lds.red;
        } else {
            __shared__ float s_red[RTB * KW * 32u * 2u];
            s_red_ptr = s_red;
        }
    }

    if constexpr (USE_WMMA) {
        if (m_cnt >= 4u) {
            const uint32_t c = lane & 15u;
            const uint32_t h = lane >> 4;
            const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
            const int32_t tok_c = grp_tok_ids[group * 16u + sm];
            const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
            const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

            ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const bool live_tile = (row_g < inter_dim);

            if (live_tile) {
                for (uint32_t kb = kph; kb < nkb; kb += KW) {
                    const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                    const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

                    ferrite_i2v a8[8];
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        a8[ks] = *reinterpret_cast<const ferrite_i2v*>(
                            x_c + kb * 128u + ks * 16u + h * 8u);
                    }

                    #pragma unroll 1
                    for (uint32_t plane = 0u; plane < 2u; ++plane) {
                        const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                        const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 8u, lane, true);
                        ferrite_i2v b_frags[8];
                        ferrite_w66_decode_to_wmma_reg(cur, lane, b_frags);

                        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 8u; ++ks) {
                            raw = ferrite_gx_i8_step(a8[ks], b_frags[ks], raw);
                        }
                        ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t row_j = h * 8u + j;
                            const float sc_j = __shfl(xsc_fb, row_j, 32);
                            acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                        }
                    }
                }
            }

            if constexpr (KW > 1u) {
                if (live_tile && kph != 0u) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const uint32_t idx = (((rtb * (KW - 1u) + (kph - 1u)) * 16u + row_j) * 16u + c) * 2u;
                        s_acc_ptr[idx + 0u] = acc_g[j];
                        s_acc_ptr[idx + 1u] = acc_u[j];
                    }
                }
                __syncthreads();
                if (!live_tile || kph != 0u) return;
            } else if (!live_tile) {
                return;
            }

            const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
            const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
            float* out_f32 = reinterpret_cast<float*>(out_bf16);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                if (row_j < m_cnt) {
                    float g = acc_g[j];
                    float u = acc_u[j];
                    if constexpr (KW > 1u) {
                        #pragma unroll
                        for (uint32_t w = 1u; w < KW; ++w) {
                            const uint32_t idx = (((rtb * (KW - 1u) + (w - 1u)) * 16u + row_j) * 16u + c) * 2u;
                            g += s_acc_ptr[idx + 0u];
                            u += s_acc_ptr[idx + 1u];
                        }
                    }
                    g *= rs_g;
                    u *= rs_u;
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                    out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
                }
            }
            return;
        }
    }

    if (row_g >= inter_dim) return;
    const uint32_t q = ferrite_w65_red16_row(lane);
    float* out_f32 = reinterpret_cast<float*>(out_bf16);
    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
    const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);

    auto run_pair = [&](uint32_t m_base, bool is_single) {
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w66_dot_run_rot<KW, 1u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w66_dot_run_rot<KW, 1u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w66_dot_run_rot<KW, 2u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w66_dot_run_rot<KW, 2u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        if constexpr (KW > 1u) {
            const uint32_t woff = wave * 32u * 2u + lane * 2u;
            s_red_ptr[woff + 0u] = og;
            s_red_ptr[woff + 1u] = ou;
            __syncthreads();
            if (kph == 0u) {
                og = 0.0f;
                ou = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < KW; ++w) {
                    const uint32_t roff = (rtb * KW + w) * 32u * 2u + lane * 2u;
                    og += s_red_ptr[roff + 0u];
                    ou += s_red_ptr[roff + 1u];
                }
                const uint32_t m = lane >> 4;
                if (m_base + m < m_cnt) {
                    const float g = og * rs_g;
                    const float u = ou * rs_u;
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    const int32_t out_slot = (m == 0u) ? slot0 : slot1;
                    out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
                }
            }
        } else {
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const float g = og * rs_g;
                const float u = ou * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = (m == 0u) ? slot0 : slot1;
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
            }
        }
    };

    if (m_cnt == 1u) {
        run_pair(0u, true);
    } else {
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            run_pair(m_base, m_base + 1u >= m_cnt);
            if constexpr (KW > 1u) {
                if (m_base + 2u < m_cnt) __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_gu_kw2_rot(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w66_gu_body<2u, 2u, true>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_gu_kw2_nol(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w66_gu_body<2u, 2u, false>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_gu_kw1_regwmma(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes, const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids, const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids, const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim, uint32_t inter_dim, uint64_t exp_stride_bytes
) {
    ferrite_w66_gu_body<1u, 4u, true>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// Fused gate_up + SiLU*up + FWHT-128 + quant_i8:
// Grid (inter_dim / 128 = 4, max_g, 1), block 256 (8 waves = 128 columns).
// Only 1024 B LDS (2 rows x 128 floats) for BOTH m_cnt <= 3 (dot_run) and
// m_cnt >= 4 (zero-LDS reg-transpose WMMA)!
extern "C" __global__ __launch_bounds__(256)
void ferrite_w66_moe_dotrun_gu_fwht_i8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..7
    const uint32_t fwht_grp = blockIdx.x;
    const uint32_t rt_g = fwht_grp * 8u + wave;
    const uint32_t row_g = rt_g * 16u;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t fwht_col_base = fwht_grp * 128u;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    __shared__ __attribute__((aligned(16))) float s_v[2u * 128u];

    if (m_cnt >= 4u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

            ferrite_i2v a8[8];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                a8[ks] = *reinterpret_cast<const ferrite_i2v*>(
                    x_c + kb * 128u + ks * 16u + h * 8u);
            }

            #pragma unroll 1
            for (uint32_t plane = 0u; plane < 2u; ++plane) {
                const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 8u, lane, true);
                ferrite_i2v b_frags[8];
                ferrite_w66_decode_to_wmma_reg(cur, lane, b_frags);

                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    raw = ferrite_gx_i8_step(a8[ks], b_frags[ks], raw);
                }
                ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const float sc_j = __shfl(xsc_fb, row_j, 32);
                    acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                }
            }
        }

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        #pragma unroll 1
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const float g = acc_g[j] * rs_g;
                const float u = acc_u[j] * rs_u;
                s_v[h * 128u + wave * 16u + c] = (g / (1.0f + __expf(-g))) * u;
            }
            __syncthreads();
            if (wave < 2u && (wave * 8u + j) < m_cnt) {
                const float4 fv = *reinterpret_cast<const float4*>(&s_v[wave * 128u + lane * 4u]);
                const int32_t out_slot = grp_out_slots[group * 16u + wave * 8u + j];
                int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
                float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
                ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
            }
            if (j + 1u < 8u) __syncthreads();
        }
        return;
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
    const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);

    auto run_pair = [&](uint32_t m_base, bool is_single) {
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w65_dot_run<1u, 1u, 8u>(w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<1u, 1u, 8u>(w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w65_dot_run<1u, 2u, 8u>(w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<1u, 2u, 8u>(w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        const float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        const float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        const uint32_t m = lane >> 4;
        if (m_base + m < m_cnt) {
            const float g = og * rs_g;
            const float u = ou * rs_u;
            s_v[m * 128u + wave * 16u + q] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();
        if (wave == 0u || (!is_single && wave == 1u)) {
            const float4 fv = *reinterpret_cast<const float4*>(&s_v[wave * 128u + lane * 4u]);
            const int32_t out_slot = (wave == 0u) ? slot0 : slot1;
            int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
            float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
            ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
        }
    };

    if (m_cnt == 1u) {
        run_pair(0u, true);
    } else {
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            run_pair(m_base, m_base + 1u >= m_cnt);
            if (m_base + 2u < m_cnt) __syncthreads();
        }
    }
}

// Fused gate_up + SiLU*up + FWHT-128 + quant_i8 with LDS WMMA for m_cnt >= 4
// (keeps VGPRs <= 120 like ferrite_w65_moe_dotrun_gate_up, and aliases s_tr + s_v in a union).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w66_moe_dotrun_gu_fwht_i8_ldswmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..7
    const uint32_t fwht_grp = blockIdx.x;
    const uint32_t rt_g = fwht_grp * 8u + wave;
    const uint32_t row_g = rt_g * 16u;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t fwht_col_base = fwht_grp * 128u;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    union FusedLds {
        uint8_t tr[8u * kTrBytes];
        float v[2u * 128u];
    };
    __shared__ __attribute__((aligned(16))) FusedLds u_lds;
    __shared__ float s_xsc[8u * 16u];

    if (m_cnt >= 4u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint8_t* const trw = u_lds.tr + wave * kTrBytes;

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            if (h == 0u) {
                s_xsc[wave * 16u + c] = ferrite_w65_ldg(xs_c + kb);
            }
            ferrite_i2v a8[8];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                a8[ks] = *reinterpret_cast<const ferrite_i2v*>(
                    x_c + kb * 128u + ks * 16u + h * 8u);
            }
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;

            #pragma unroll 1
            for (uint32_t plane = 0u; plane < 2u; ++plane) {
                const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 8u, lane, true);
                ferrite_w65_decode_to_lds(cur, lane, trw);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw + c * kTrPitch + ks * 16u + h * 8u);
                    raw = ferrite_gx_i8_step(a8[ks], b_frag, raw);
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    acc[j] = __builtin_fmaf(
                        static_cast<float>(raw[j]), fb * s_xsc[wave * 16u + row_j], acc[j]);
                }
            }
        }
        __syncthreads(); // ensure all waves done with u_lds.tr before reusing u_lds.v

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        #pragma unroll 1
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const float g = acc_g[j] * rs_g;
                const float u = acc_u[j] * rs_u;
                u_lds.v[h * 128u + wave * 16u + c] = (g / (1.0f + __expf(-g))) * u;
            }
            __syncthreads();
            if (wave < 2u && (wave * 8u + j) < m_cnt) {
                const float4 fv = *reinterpret_cast<const float4*>(&u_lds.v[wave * 128u + lane * 4u]);
                const int32_t out_slot = grp_out_slots[group * 16u + wave * 8u + j];
                int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
                float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
                ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
            }
            if (j + 1u < 8u) __syncthreads();
        }
        return;
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
    const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);

    auto run_pair = [&](uint32_t m_base, bool is_single) {
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w65_dot_run<1u, 1u, 8u>(w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<1u, 1u, 8u>(w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w65_dot_run<1u, 2u, 8u>(w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<1u, 2u, 8u>(w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        const float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        const float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        const uint32_t m = lane >> 4;
        if (m_base + m < m_cnt) {
            const float g = og * rs_g;
            const float u = ou * rs_u;
            u_lds.v[m * 128u + wave * 16u + q] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();
        if (wave == 0u || (!is_single && wave == 1u)) {
            const float4 fv = *reinterpret_cast<const float4*>(&u_lds.v[wave * 128u + lane * 4u]);
            const int32_t out_slot = (wave == 0u) ? slot0 : slot1;
            int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
            float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
            ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
        }
    };

    if (m_cnt == 1u) {
        run_pair(0u, true);
    } else {
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            run_pair(m_base, m_base + 1u >= m_cnt);
            if (m_base + 2u < m_cnt) __syncthreads();
        }
    }
}

// Fused gate_up + SiLU*up + FWHT-128 + quant_i8 with KW=2, RTB=8, block=512.
// Grid (inter_dim / 128 = 4, max_g, 1).
template <bool USE_WMMA>
__device__ __forceinline__ void ferrite_w66_gu_fwht_kw2_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..15
    const uint32_t rtb = wave >> 1; // 0..7
    const uint32_t kph = wave & 1u; // 0..1
    const uint32_t fwht_grp = blockIdx.x;
    const uint32_t rt_g = fwht_grp * 8u + rtb;
    const uint32_t row_g = rt_g * 16u;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t fwht_col_base = fwht_grp * 128u;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    float* s_red_ptr = nullptr;
    float* s_v_ptr = nullptr;
    float* s_acc_ptr = nullptr;
    if constexpr (USE_WMMA) {
        union Kw2Lds {
            float acc[8u * 16u * 16u * 2u]; // 16384 B
            struct {
                float red[8u * 32u * 2u];   // 2048 B
                float v[2u * 128u];         // 1024 B
            } dr;
        };
        __shared__ __attribute__((aligned(16))) Kw2Lds u_lds;
        s_acc_ptr = u_lds.acc;
        s_red_ptr = u_lds.dr.red;
        s_v_ptr = u_lds.dr.v;
    } else {
        __shared__ __attribute__((aligned(16))) float s_red[8u * 32u * 2u];
        __shared__ __attribute__((aligned(16))) float s_v[2u * 128u];
        s_red_ptr = s_red;
        s_v_ptr = s_v;
    }

    if constexpr (USE_WMMA) {
        if (m_cnt >= 4u) {
            const uint32_t c = lane & 15u;
            const uint32_t h = lane >> 4;
            const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
            const int32_t tok_c = grp_tok_ids[group * 16u + sm];
            const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
            const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

            ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t kb = kph; kb < nkb; kb += 2u) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

                #pragma unroll 1
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                    const FerriteW65Raw cur = ferrite_w65_fetch_unit(w_units, rt, kb, nkb, 8u, lane, true);
                    ferrite_i2v b_frags[8];
                    ferrite_w66_decode_to_wmma_reg(cur, lane, b_frags);

                    ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                            x_c + kb * 128u + ks * 16u + h * 8u);
                        raw = ferrite_gx_i8_step(a_frag, b_frags[ks], raw);
                    }
                    ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const float sc_j = __shfl(xsc_fb, row_j, 32);
                        acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                    }
                }
            }

            if (kph != 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const uint32_t idx = ((rtb * 16u + row_j) * 16u + c) * 2u;
                    s_acc_ptr[idx + 0u] = acc_g[j];
                    s_acc_ptr[idx + 1u] = acc_u[j];
                }
            }
            __syncthreads();

            const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
            const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
            if (kph == 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    if (row_j < m_cnt) {
                        const uint32_t idx = ((rtb * 16u + row_j) * 16u + c) * 2u;
                        const float g = (acc_g[j] + s_acc_ptr[idx + 0u]) * rs_g;
                        const float u = (acc_u[j] + s_acc_ptr[idx + 1u]) * rs_u;
                        acc_g[j] = (g / (1.0f + __expf(-g))) * u;
                    }
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (kph == 0u) {
                    const uint32_t row_j = h * 8u + j;
                    if (row_j < m_cnt) {
                        s_v_ptr[h * 128u + rtb * 16u + c] = acc_g[j];
                    }
                }
                __syncthreads();
                if (wave < 2u && (wave * 8u + j) < m_cnt) {
                    const float4 fv = *reinterpret_cast<const float4*>(&s_v_ptr[wave * 128u + lane * 4u]);
                    const int32_t out_slot = grp_out_slots[group * 16u + wave * 8u + j];
                    int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
                    float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
                    ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
                }
                if (j + 1u < 8u) __syncthreads();
            }
            return;
        }
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
    const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);

    auto run_pair = [&](uint32_t m_base, bool is_single) {
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w65_dot_run<2u, 1u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<2u, 1u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w65_dot_run<2u, 2u, 8u>(w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w65_dot_run<2u, 2u, 8u>(w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        const float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        const float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        if (kph != 0u) {
            const uint32_t woff = rtb * 32u * 2u + lane * 2u;
            s_red_ptr[woff + 0u] = og;
            s_red_ptr[woff + 1u] = ou;
        }
        __syncthreads();
        if (kph == 0u) {
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const uint32_t woff = rtb * 32u * 2u + lane * 2u;
                const float g = (og + s_red_ptr[woff + 0u]) * rs_g;
                const float u = (ou + s_red_ptr[woff + 1u]) * rs_u;
                s_v_ptr[m * 128u + rtb * 16u + q] = (g / (1.0f + __expf(-g))) * u;
            }
        }
        __syncthreads();
        if (wave == 0u || (!is_single && wave == 1u)) {
            const float4 fv = *reinterpret_cast<const float4*>(&s_v_ptr[wave * 128u + lane * 4u]);
            const int32_t out_slot = (wave == 0u) ? slot0 : slot1;
            int8_t* o_row = out_i8 + static_cast<uint64_t>(out_slot) * inter_dim + fwht_col_base + lane * 4u;
            float* o_scale = out_scales + static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + fwht_grp;
            ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
        }
    };

    if (m_cnt == 1u) {
        run_pair(0u, true);
    } else {
        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            run_pair(m_base, m_base + 1u >= m_cnt);
            if (m_base + 2u < m_cnt) __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(512)
void ferrite_w66_moe_dotrun_gu_fwht_i8_kw2(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w66_gu_fwht_kw2_body<true>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_i8, out_scales, k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(512)
void ferrite_w66_moe_dotrun_gu_fwht_i8_kw2_nol(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w66_gu_fwht_kw2_body<false>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_i8, out_scales, k_dim, inter_dim, exp_stride_bytes);
}


// Winning Stage-1 gate_up kernel (`ferrite_w65_moe_dotrun_gate_up`) is defined
// alongside `ferrite_w69b_gu_c12_body` below after the Wave 69B helpers.
// Probe variants for w65a_probe geometry exploration (KW=1 RTB=4, KW=1 RTB=2, KW=2 RTB=2, KW=4 RTB=1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_moe_dotrun_gate_up_kw1(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_gu_body<1u, 4u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(64)
void ferrite_w65_moe_dotrun_gate_up_rtb2(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_gu_body<1u, 2u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_moe_dotrun_gate_up_kw4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_gu_body<4u, 1u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// Wave 69B helpers: direct state extraction (drops mw0/mw1 8 VGPRs), uniform
// addrspace(1) unit loads, zero-prefetch/zero-xs-cache dot_run, and swizzled
// 8192 B + 4-block/CU LDS sizing for cold-DRAM MoE down throughput.
__device__ __forceinline__ uint32_t ferrite_w69b_state(
    const FerriteW65Raw& r,
    uint32_t q,
    uint32_t e
) {
    const uint32_t o = 4u * q;
    const uint32_t i = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t lo = (i == 0u) ? r.d[2u * e] : r.d[2u * e + 1u];
    if (s + 16u <= 32u) {
        return (lo >> s) & 0xFFFFu;
    }
    const uint32_t hi = (i == 0u) ? r.d[2u * e + 1u] : r.p[e];
    if (s == 24u) {
        return __builtin_amdgcn_perm(hi, lo, 0x0C0C0403u);
    }
    return __builtin_amdgcn_alignbit(hi, lo, s) & 0xFFFFu;
}

template <bool RT_NT = true>
__device__ __forceinline__ FerriteW65Raw ferrite_w69b_fetch_unit(
    const uint8_t* w_units,
    uint32_t rt,
    uint32_t kb,
    uint32_t nkb,
    uint32_t run_tiles,
    uint32_t lane_off
) {
    FerriteW65Raw r{};
    const uint8_t* u_base = ferrite_w65_uniform(
        w_units + (static_cast<uint64_t>(rt) * nkb + kb) * 1024ull);
    const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
    const uint8_t* up_base = ferrite_w65_uniform(
        w_units + (static_cast<uint64_t>(rp) * nkb + kb) * 1024ull);
    if constexpr (RT_NT) {
        // RDNA4 (gfx1201) raw buffer load with TH_LOAD_RT_NT (aux = 5): Regular
        // Temporal in near L0/L1/L2 caches (preserves adjacent-tile `rp` reuse),
        // Non-Temporal in the 64 MiB MALL so 1-2 GiB/step of sparse MoE weights
        // do not evict hot QSA KV pages, GDN states, or DFlash2 weights from MALL.
        // Official gfx120x SRD word 3 = 0x31004000u (raw 32-bit, OOB_SELECT=3).
        typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
        constexpr int kThLoadRtNt = 5;
        constexpr uint32_t kGfx12RawSrdW3 = 0x31004000u;
        __amdgpu_buffer_rsrc_t u_rsrc = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<uint8_t*>(u_base), 0, 1024u, kGfx12RawSrdW3);
        const u32x4 v0 = __builtin_amdgcn_raw_buffer_load_b128(u_rsrc, lane_off, 0, kThLoadRtNt);
        const u32x4 v1 = __builtin_amdgcn_raw_buffer_load_b128(u_rsrc, lane_off, 16, kThLoadRtNt);
        r.d[0] = v0.x; r.d[1] = v0.y; r.d[2] = v0.z; r.d[3] = v0.w;
        r.d[4] = v1.x; r.d[5] = v1.y; r.d[6] = v1.z; r.d[7] = v1.w;

        __amdgpu_buffer_rsrc_t up_rsrc = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<uint8_t*>(up_base), 0, 1024u, kGfx12RawSrdW3);
        r.p[0] = __builtin_amdgcn_raw_buffer_load_b32(up_rsrc, lane_off, 0, kThLoadRtNt);
        r.p[1] = __builtin_amdgcn_raw_buffer_load_b32(up_rsrc, lane_off, 8, kThLoadRtNt);
        r.p[2] = __builtin_amdgcn_raw_buffer_load_b32(up_rsrc, lane_off, 16, kThLoadRtNt);
        r.p[3] = __builtin_amdgcn_raw_buffer_load_b32(up_rsrc, lane_off, 24, kThLoadRtNt);
    } else {
        using GPtr8 = const __attribute__((address_space(1))) uint8_t*;
        using GPtr32 = const __attribute__((address_space(1))) uint32_t*;
        using GPtrU4 = const __attribute__((address_space(1))) uint4*;
        GPtr8 unit = (GPtr8)u_base + lane_off;
        const uint4 v0 = *reinterpret_cast<GPtrU4>(unit);
        const uint4 v1 = *reinterpret_cast<GPtrU4>(unit + 16u);
        r.d[0] = v0.x; r.d[1] = v0.y; r.d[2] = v0.z; r.d[3] = v0.w;
        r.d[4] = v1.x; r.d[5] = v1.y; r.d[6] = v1.z; r.d[7] = v1.w;

        GPtr32 up = reinterpret_cast<GPtr32>((GPtr8)up_base + lane_off);
        r.p[0] = up[0];
        r.p[1] = up[2];
        r.p[2] = up[4];
        r.p[3] = up[6];
    }
    return r;
}

template <uint32_t KW, uint32_t NR, uint32_t RUN_TILES, bool ROT, bool PREFETCH = false, bool X_LDS = false>
__device__ __forceinline__ void ferrite_w69b_dot_run(
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    const int8_t* x0,
    const int8_t* x1,
    const float* xs0,
    const float* xs1,
    float (&out_v)[2]
) {
    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t lane_u = lane * 32u;
    const uint32_t lane_x = lane * 4u;
    const uint32_t rot = ROT ? (rt % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (!ROT) return k;
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        if constexpr (PREFETCH) {
            if (kq + KW < nkb) {
                const uint32_t kn = kx(kq + KW);
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb + kn) * 1024ull);
            }
        }
        const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, RUN_TILES, lane_u);
        uint32_t xc0;
        uint32_t xc1 = 0u;
        float xs0_val;
        float xs1_val = 0.0f;
        if constexpr (X_LDS) {
            xc0 = *reinterpret_cast<const uint32_t*>(x0 + kb * 128u + lane_x);
            xs0_val = xs0[kb];
            if constexpr (NR == 2u) {
                xc1 = *reinterpret_cast<const uint32_t*>(x1 + kb * 128u + lane_x);
                xs1_val = xs1[kb];
            }
        } else {
            const int8_t* x0_b = ferrite_w65_uniform(x0 + kb * 128u);
            xc0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0_b + lane_x));
            xs0_val = ferrite_w65_ldg(xs0 + kb);
            if constexpr (NR == 2u) {
                const int8_t* x1_b = ferrite_w65_uniform(x1 + kb * 128u);
                xc1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1_b + lane_x));
                xs1_val = ferrite_w65_ldg(xs1 + kb);
            }
        }

        const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
        const float s0 = fb * xs0_val;
        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        float s1 = 0.0f;
        int b0_1 = 0;
        if constexpr (NR == 2u) {
            s1 = fb * xs1_val;
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            auto step_e = [&](uint32_t e, uint32_t x0_e, uint32_t x1_e) {
                const uint32_t h = (__umul24(ferrite_w69b_state(cur, q, e), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
                d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x0_e), d0, false);
                if constexpr (NR == 2u) {
                    d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x1_e), d1, false);
                }
            };

            step_e(0u, __builtin_amdgcn_perm(0u, xc0, 0x00000000u),
                   NR == 2u ? __builtin_amdgcn_perm(0u, xc1, 0x00000000u) : 0u);
            step_e(1u, __builtin_amdgcn_perm(0u, xc0, 0x01010101u),
                   NR == 2u ? __builtin_amdgcn_perm(0u, xc1, 0x01010101u) : 0u);
            step_e(2u, __builtin_amdgcn_perm(0u, xc0, 0x02020202u),
                   NR == 2u ? __builtin_amdgcn_perm(0u, xc1, 0x02020202u) : 0u);
            step_e(3u, __builtin_amdgcn_perm(0u, xc0, 0x03030303u),
                   NR == 2u ? __builtin_amdgcn_perm(0u, xc1, 0x03030303u) : 0u);

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if constexpr (NR == 2u) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if constexpr (NR == 2u) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if constexpr (NR == 2u) fsum1 = 0.0f;
            nflush = 0u;
        }
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if constexpr (NR == 2u) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if constexpr (NR == 2u) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }
}

__device__ __forceinline__ uint32_t ferrite_w69b_swz_col(uint32_t row, uint32_t byte_off) {
    return byte_off ^ ((row & 7u) << 4) ^ (row & 8u);
}

template <bool SCHED_BARRIER>
__device__ __forceinline__ void ferrite_w69b_decode_to_lds_swz(
    const FerriteW65Raw& cur,
    uint32_t lane,
    uint8_t* trw
) {
    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        const int v0 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 0u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v1 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 1u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v2 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 2u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v3 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 3u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const uint32_t packed = (static_cast<uint32_t>(v0) & 0xFFu)
                              | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
        const uint32_t r = 15u - q;
        *reinterpret_cast<uint32_t*>(trw + r * 128u + ferrite_w69b_swz_col(r, 4u * lane)) = packed;
        if constexpr (SCHED_BARRIER) {
            if ((q & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <bool PREFETCH = false>
__device__ __forceinline__ void ferrite_w69b_dn_4blk_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    // 13312 B LDS caps concurrent workgroups to 4 blocks/CU (16 waves/CU) on gfx1201,
    // avoiding L1/DRAM thrashing across 32 waves/CU during non-prefetched dot_run.
    union DnShared {
        uint8_t tr[4u * 16u * 128u];
        uint32_t pad[2048u + 1280u];
    };
    __shared__ __attribute__((aligned(16))) DnShared u_lds;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t in_slot_c = grp_in_slots[group * 16u + sm];
        const int8_t* x_c = mid_i8 + static_cast<uint64_t>(in_slot_c) * inter_dim;
        const float* xs_c = mid_scales + static_cast<uint64_t>(in_slot_c) * nkb;
        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);

        ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (nkb > 0u) {
            FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, 0u, nkb, 16u, lane * 32u);
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);
                ferrite_w69b_decode_to_lds_swz<false>(cur, lane, trw);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                // Overlap next kb's TH_LOAD_RT_NT fetch with the 8 INT8 WMMAs.
                if (kb + 1u < nkb) {
                    cur = ferrite_w69b_fetch_unit(w_units, rt, kb + 1u, nkb, 16u, lane * 32u);
                }
                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        x_c + kb * 128u + ks * 16u + h * 8u);
                    const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                    raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                }
                if (kb + 1u < nkb) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const float sc_j = __shfl(xsc_fb, row_j, 32);
                    acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                }
            }
        }
        const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const int32_t slot = grp_in_slots[group * 16u + row_j];
                const float w = grp_weights[group * 16u + row_j];
                out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                    acc[j] * rsq * w;
            }
        }
        return;
    }

    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    #pragma unroll 1
    for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
        const bool is_single = (m_base + 1u >= m_cnt);
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
        const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
        const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
        const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
        const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
        const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
        const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
        float v[2];
        if (is_single) {
            ferrite_w69b_dot_run<1u, 1u, 16u, true, PREFETCH>(
                w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        } else {
            ferrite_w69b_dot_run<1u, 2u, 16u, true, PREFETCH>(
                w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        }
        const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
        const uint32_t m = lane >> 4;
        if (m_base + m < m_cnt) {
            const int32_t slot = (m == 0u) ? slot0 : slot1;
            const float w = (m == 0u) ? w0 : w1;
            out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_moe_dotrun_down(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w69b_dn_4blk_body<false>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w75_moe_dotrun_down_pf(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w69b_dn_4blk_body<true>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// Probe variant for w65a_probe (TPW=2: grid.x = hidden/128 = 16)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_moe_dotrun_down_tpw2(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_dn_body<4u, 2u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// Probe variant for w65a_probe (RTB=2: grid.x = hidden/32 = 64, block 64)
extern "C" __global__ __launch_bounds__(64)
void ferrite_w65_moe_dotrun_down_rtb2(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_dn_body<2u, 1u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 69B — probe-only baselines & unpromoted gate_up candidate
// ============================================================================

extern "C" __global__ __launch_bounds__(128)
void ferrite_w69b_gu_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_gu_body<2u, 2u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w69b_dn_pre(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w65_dn_body<4u, 1u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_slot_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

template <bool PREFETCH = false>
__device__ __forceinline__ void ferrite_w69b_gu_c12_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t rtb = wave >> 1;
    const uint32_t kph = wave & 1u;

    const uint32_t rt_g = blockIdx.x * 2u + rtb;
    const uint32_t row_g = rt_g * 16u;
    if (m_cnt <= 2u && row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union GuShared8K {
        uint8_t tr[4u * 16u * 128u];
        float acc[2u * 2u * 16u * 16u * 2u];
        float red[2u * 2u * 32u * 2u];
    };
    __shared__ __attribute__((aligned(16))) GuShared8K u_lds;
    float* out_f32 = reinterpret_cast<float*>(out_bf16);

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool live_tile = (row_g < inter_dim);

        if (live_tile && kph < nkb) {
            uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
            FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt_g, kph, nkb, 8u, lane * 32u);
            for (uint32_t kb = kph; kb < nkb; kb += 2u) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

                #pragma unroll 1
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    ferrite_w69b_decode_to_lds_swz<true>(cur, lane, trw);
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    // Overlap next plane/kb TH_LOAD_RT_NT fetch with all 8 INT8 WMMAs.
                    const bool has_nxt = (plane == 0u) || (kb + 2u < nkb);
                    if (has_nxt) {
                        const uint32_t nxt_rt = (plane == 0u) ? rt_u : rt_g;
                        const uint32_t nxt_kb = (plane == 0u) ? kb : (kb + 2u);
                        cur = ferrite_w69b_fetch_unit(w_units, nxt_rt, nxt_kb, nkb, 8u, lane * 32u);
                    }
                    ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                            x_c + kb * 128u + ks * 16u + h * 8u);
                        const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                            trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                        raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                    }
                    if (has_nxt) {
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    }
                    ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const float sc_j = __shfl(xsc_fb, row_j, 32);
                        acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                    }
                }
            }
        }

        __syncthreads();
        if (live_tile && kph != 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                const uint32_t idx = ((wave * 16u + row_j) * 16u + c) * 2u;
                u_lds.acc[idx + 0u] = acc_g[j];
                u_lds.acc[idx + 1u] = acc_u[j];
            }
        }
        __syncthreads();
        if (!live_tile || kph != 0u) return;

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const uint32_t idx = (((rtb * 2u + 1u) * 16u + row_j) * 16u + c) * 2u;
                const float g = (acc_g[j] + u_lds.acc[idx + 0u]) * rs_g;
                const float u = (acc_u[j] + u_lds.acc[idx + 1u]) * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
            }
        }
        return;
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    #pragma unroll 1
    for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
        const bool is_single = (m_base + 1u >= m_cnt);
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float vg[2], vu[2];
        if (is_single) {
            ferrite_w69b_dot_run<2u, 1u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w69b_dot_run<2u, 1u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        } else {
            ferrite_w69b_dot_run<2u, 2u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_g, kph, nkb, lane, x0, x1, xs0, xs1, vg);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w69b_dot_run<2u, 2u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_u, kph, nkb, lane, x0, x1, xs0, xs1, vu);
        }

        const float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
        const float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
        const uint32_t woff = wave * 32u * 2u + lane * 2u;
        u_lds.red[woff + 0u] = og;
        u_lds.red[woff + 1u] = ou;
        __syncthreads();
        if (kph == 0u) {
            const uint32_t r0 = (rtb * 2u + 0u) * 32u * 2u + lane * 2u;
            const uint32_t r1 = (rtb * 2u + 1u) * 32u * 2u + lane * 2u;
            const float sum_g = u_lds.red[r0 + 0u] + u_lds.red[r1 + 0u];
            const float sum_u = u_lds.red[r0 + 1u] + u_lds.red[r1 + 1u];
            const uint32_t m = lane >> 4;
            if (m_base + m < m_cnt) {
                const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
                const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
                const float g = sum_g * rs_g;
                const float u = sum_u * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = (m == 0u) ? slot0 : slot1;
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
            }
        }
        if (m_base + 2u < m_cnt) __syncthreads();
    }
}

// Winning Stage-1 gate_up kernel: KW=2, RTB=2 (grid.x = inter_dim / 32 = 16,
// block 128). Wave 69B promotion: direct state extraction + swizzled 8 KiB LDS
// + zero-prefetch/zero-xs-cache dot_run (`ferrite_w69b_gu_c12`, 0.951-0.975x,
// bit-exact 0.00e0, 112 VGPR, 0 spills).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w65_moe_dotrun_gate_up(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w69b_gu_c12_body<false>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w75_moe_dotrun_gate_up_pf(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w69b_gu_c12_body<true>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w69b_gu_c12(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w69b_gu_c12_body<false>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 75D — Persistent Single-Launch MoE Tail (pk_moe style, gfx1201)
//
// Runs the full routed MoE tail in ONE launch (grid = 56 CTAs = 1 CTA/CU with
// 8 CUs headroom for shared_expert aux_stream, __launch_bounds__(256, 2),
// 0 spills):
//   Phase 1: gate_up + SiLU*mul (64 cols/item = 4 tiles x 2 K-halves, bit-exact
//            with ferrite_w65_moe_dotrun_gate_up) -> mid_f32 + atomic done[g]
//   Phase 2: per-(group, 128-row span) items:
//            - on group change, spin-wait done[g] == nx then run FWHT-128 +
//              quant_i8 straight into LDS (hq_i8[16*512], hq_scales[16*4])
//            - run down (8 waves x 16 rows = 128 rows, bit-exact with
//              ferrite_w65_moe_dotrun_down) -> out_slot_f32
//            - last arriver on span_done[sp] == ng runs ascending-k weighted
//              combine -> out_combined_f32 [T, hidden]
//   End:     last CTA on pk_barrier[0] == gridDim.x resets all counters to 0
//            for unlimited hipGraph replays.
// ============================================================================
union FerriteW75PkLds {
    uint8_t gu_tr[8u * 16u * 128u];               // 16384 B
    float gu_acc[4u * 2u * 16u * 16u * 2u];       // 16384 B
    float gu_red[4u * 2u * 32u * 2u];             //  2048 B
    struct {
        __align__(16) int8_t hq_i8[16u * 512u];   //  8192 B
        __align__(16) float hq_scales[16u * 4u];  //   256 B
        __align__(16) uint8_t dn_tr[8u * 16u * 128u]; // 16384 B
    } dn;
};

// Runtime-uniform `two_rows` variant of ferrite_w69b_dot_run for pk_moe
// (halves code size and SGPR/VGPR pressure vs instantiating both NR=1 and NR=2
// inside the same persistent kernel, while skipping x1/sudot4 when !two_rows).
template <uint32_t KW, uint32_t RUN_TILES, bool ROT, bool PREFETCH, bool X_LDS>
__device__ __forceinline__ void ferrite_w75_pk_dot_run(
    const uint8_t* __restrict__ w_units,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    bool two_rows,
    const int8_t* x0,
    const int8_t* x1,
    const float* xs0,
    const float* xs1,
    uint32_t lds_x0_off,
    uint32_t lds_x1_off,
    uint32_t lds_xs0_off,
    uint32_t lds_xs1_off,
    FerriteW75PkLds& u_lds,
    float (&out_v)[2]
) {
    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t lane_u = lane * 32u;
    const uint32_t lane_x = lane * 4u;
    const uint32_t rot = ROT ? (rt % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (!ROT) return k;
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        if constexpr (PREFETCH) {
            if (kq + KW < nkb) {
                const uint32_t kn = kx(kq + KW);
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb + kn) * 1024ull);
            }
        }
        const FerriteW65Raw cur = ferrite_w69b_fetch_unit<false>(w_units, rt, kb, nkb, RUN_TILES, lane_u);
        uint32_t xc0;
        uint32_t xc1 = 0u;
        float s0;
        float s1 = 0.0f;
        if constexpr (X_LDS) {
            xc0 = *reinterpret_cast<const uint32_t*>(u_lds.dn.hq_i8 + lds_x0_off + kb * 128u + lane_x);
            s0 = u_lds.dn.hq_scales[lds_xs0_off + kb];
            if (two_rows) {
                xc1 = *reinterpret_cast<const uint32_t*>(u_lds.dn.hq_i8 + lds_x1_off + kb * 128u + lane_x);
                s1 = u_lds.dn.hq_scales[lds_xs1_off + kb];
            }
        } else {
            xc0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kb * 128u + lane_x));
            s0 = ferrite_w65_ldg(xs0 + kb);
            if (two_rows) {
                xc1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kb * 128u + lane_x));
                s1 = ferrite_w65_ldg(xs1 + kb);
            }
        }

        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        int b0_1 = 0;
        if (two_rows) {
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            auto step_e = [&](uint32_t e, uint32_t x0_e, uint32_t x1_e) {
                const uint32_t h = (__umul24(ferrite_w69b_state(cur, q, e), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
                d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x0_e), d0, false);
                if (two_rows) {
                    d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x1_e), d1, false);
                }
            };

            step_e(0u, __builtin_amdgcn_perm(0u, xc0, 0x00000000u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x00000000u) : 0u);
            step_e(1u, __builtin_amdgcn_perm(0u, xc0, 0x01010101u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x01010101u) : 0u);
            step_e(2u, __builtin_amdgcn_perm(0u, xc0, 0x02020202u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x02020202u) : 0u);
            step_e(3u, __builtin_amdgcn_perm(0u, xc0, 0x03030303u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x03030303u) : 0u);

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if (two_rows) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if (two_rows) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if (two_rows) fsum1 = 0.0f;
            nflush = 0u;
        }
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if (two_rows) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if (two_rows) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }
}

template <bool PREFETCH>
__device__ __forceinline__ void ferrite_w75_pk_phase1(
    FerriteW75PkLds& u_lds,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ done,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t gu_stride_bytes,
    uint32_t ng
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t nkb_gu = k_dim >> 7;
    const uint32_t nx = inter_dim >> 6;
    const uint32_t rtb = wave >> 1;
    const uint32_t kph = wave & 1u;
    const uint32_t q = ferrite_w65_red16_row(lane);

    #pragma unroll 1
    for (uint32_t it = bx; it < nx * ng; it += gx) {
        const uint32_t by = it / nx;
        const uint32_t item_x = it - by * nx;
        const uint32_t exp_id =
            static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[by])) & 255u;
        const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[by]);
        const uint32_t rt_g = item_x * 4u + rtb;
        const uint32_t row_g = rt_g * 16u;
        const uint32_t rt_u = rt_g + (inter_dim >> 4);

        const uint8_t* w_units = gu_codes + static_cast<uint64_t>(exp_id) * gu_stride_bytes;
        const float* rs_exp = gu_row_scales + static_cast<uint64_t>(exp_id) * (gu_stride_bytes >> 2);

        if (m_cnt >= 4u) {
            const uint32_t c = lane & 15u;
            const uint32_t h = lane >> 4;
            const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
            const int32_t tok_c = grp_tok_ids[by * 16u + sm];
            const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
            const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb_gu;

            ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const bool live_tile = (row_g < inter_dim);

            if (live_tile) {
                uint8_t* const trw = u_lds.gu_tr + wave * (16u * 128u);
                for (uint32_t kb = kph; kb < nkb_gu; kb += 2u) {
                    if constexpr (PREFETCH) {
                        if (kb + 2u < nkb_gu) {
                            ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt_g) * nkb_gu + kb + 2u) * 1024ull);
                        }
                    }
                    const float xsc_fb = ferrite_w65_ldg(xs_c + kb);

                    #pragma unroll 1
                    for (uint32_t plane = 0u; plane < 2u; ++plane) {
                        const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                        const FerriteW65Raw cur = ferrite_w69b_fetch_unit<false>(w_units, rt, kb, nkb_gu, 8u, lane * 32u);
                        ferrite_w69b_decode_to_lds_swz<true>(cur, lane, trw);
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll 2
                        for (uint32_t ks = 0u; ks < 8u; ++ks) {
                            const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                                x_c + kb * 128u + ks * 16u + h * 8u);
                            const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                                trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                            raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                        }
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                        ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t row_j = h * 8u + j;
                            const float sc_j = __shfl(xsc_fb, row_j, 32);
                            acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                        }
                    }
                }
            }

            __syncthreads();
            if (live_tile && kph != 0u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const uint32_t idx = ((wave * 16u + row_j) * 16u + c) * 2u;
                    u_lds.gu_acc[idx + 0u] = acc_g[j];
                    u_lds.gu_acc[idx + 1u] = acc_u[j];
                }
            }
            __syncthreads();
            if (live_tile && kph == 0u) {
                const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
                const float rs_u = ferrite_w65_ldg(rs_exp + row_g + inter_dim + c);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    if (row_j < m_cnt) {
                        const uint32_t idx = (((rtb * 2u + 1u) * 16u + row_j) * 16u + c) * 2u;
                        const float g = (acc_g[j] + u_lds.gu_acc[idx + 0u]) * rs_g;
                        const float u = (acc_u[j] + u_lds.gu_acc[idx + 1u]) * rs_u;
                        const float val = (g / (1.0f + __expf(-g))) * u;
                        const int32_t out_slot = grp_out_slots[by * 16u + row_j];
                        mid_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
                    }
                }
            }
            __syncthreads();
        } else {
            #pragma unroll 1
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                const bool is_single = (m_base + 1u >= m_cnt);
                const uint32_t i0 = by * 16u + m_base;
                const uint32_t i1 = by * 16u + (is_single ? m_base : (m_base + 1u));
                const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
                const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));

                const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
                const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
                const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb_gu;
                const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb_gu;

                if (row_g < inter_dim) {
                    const uint32_t woff = wave * 32u * 2u + lane * 2u;
                    #pragma unroll 1
                    for (uint32_t plane = 0u; plane < 2u; ++plane) {
                        const uint32_t rt_p = (plane == 0u) ? rt_g : rt_u;
                        float vp[2];
                        ferrite_w75_pk_dot_run<2u, 8u, false, PREFETCH, false>(
                            w_units, rt_p, kph, nkb_gu, lane, !is_single,
                            x0, x1, xs0, xs1, 0u, 0u, 0u, 0u, u_lds, vp);
                        u_lds.gu_red[woff + plane] = ferrite_w65_pick(lane < 16u, vp[0], vp[1]);
                    }
                }
                __syncthreads();
                if (row_g < inter_dim && kph == 0u) {
                    const uint32_t r0 = (rtb * 2u + 0u) * 32u * 2u + lane * 2u;
                    const uint32_t r1 = (rtb * 2u + 1u) * 32u * 2u + lane * 2u;
                    const float sum_g = u_lds.gu_red[r0 + 0u] + u_lds.gu_red[r1 + 0u];
                    const float sum_u = u_lds.gu_red[r0 + 1u] + u_lds.gu_red[r1 + 1u];
                    const uint32_t m = lane >> 4;
                    if (m_base + m < m_cnt) {
                        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
                        const float rs_u = ferrite_w65_ldg(rs_exp + row_g + inter_dim + q);
                        const float g = sum_g * rs_g;
                        const float u = sum_u * rs_u;
                        const float val = (g / (1.0f + __expf(-g))) * u;
                        const int32_t out_slot = grp_out_slots[by * 16u + m_base + m];
                        mid_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            __threadfence();
            __hip_atomic_fetch_add(&done[by], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <bool PREFETCH>
__device__ __forceinline__ void ferrite_w75_pk_phase2(
    FerriteW75PkLds& u_lds,
    uint32_t& s_flag,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    const float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ done,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups,
    uint32_t ng
) {
    uint32_t* const span_done = done + max_groups;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t nkb_dn = inter_dim >> 7;
    const uint32_t nx = inter_dim >> 6;
    const uint32_t nsp = (hidden_dim + 127u) >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);

    uint32_t g_staged = 0xFFFFFFFFu;
    #pragma unroll 1
    for (uint32_t it = bx; it < ng * nsp; it += gx) {
        const uint32_t g = it / nsp;
        const uint32_t sp = it - g * nsp;
        const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[g]);

        if (g != g_staged) {
            if (tid == 0u) {
                while (__hip_atomic_load(&done[g], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < nx) {
                    __builtin_amdgcn_s_sleep(2);
                }
                __threadfence();
            }
            __syncthreads();

            const uint32_t fw = wave & 3u;
            const uint32_t sm_off = wave >> 2;
            #pragma unroll 1
            for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                const uint32_t m = m_base + sm_off;
                if (fw < nkb_dn && m < m_cnt) {
                    const int32_t out_slot = grp_out_slots[g * 16u + m];
                    const float4 fv = *reinterpret_cast<const float4*>(
                        mid_f32 + static_cast<uint64_t>(out_slot) * inter_dim + fw * 128u + lane * 4u);
                    int8_t* o_row = u_lds.dn.hq_i8 + m * inter_dim + fw * 128u + lane * 4u;
                    float* o_scale = u_lds.dn.hq_scales + m * nkb_dn + fw;
                    ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
                }
            }
            g_staged = g;
            __syncthreads();
        }

        const uint32_t exp_id =
            static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[g])) & 255u;
        const uint32_t rt = sp * 8u + wave;
        const uint32_t row0 = rt * 16u;
        const uint8_t* w_units = dn_codes + static_cast<uint64_t>(exp_id) * dn_stride_bytes;
        const float* rs_exp = dn_row_scales + static_cast<uint64_t>(exp_id) * (dn_stride_bytes >> 2);

        if (m_cnt >= 4u) {
            if (row0 < hidden_dim) {
                const uint32_t c = lane & 15u;
                const uint32_t h = lane >> 4;
                const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
                const int8_t* x_c = u_lds.dn.hq_i8 + sm * inter_dim;
                const float* xs_c = u_lds.dn.hq_scales + sm * nkb_dn;
                uint8_t* const trw = u_lds.dn.dn_tr + wave * (16u * 128u);

                ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t kb = 0u; kb < nkb_dn; ++kb) {
                    if constexpr (PREFETCH) {
                        if (kb + 1u < nkb_dn) {
                            ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb_dn + kb + 1u) * 1024ull);
                        }
                    }
                    const float xsc_fb = xs_c[kb];
                    const FerriteW65Raw cur = ferrite_w69b_fetch_unit<false>(w_units, rt, kb, nkb_dn, 16u, lane * 32u);
                    ferrite_w69b_decode_to_lds_swz<false>(cur, lane, trw);
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll 2
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                            x_c + kb * 128u + ks * 16u + h * 8u);
                        const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                            trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                        raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                    }
                    if (kb + 1u < nkb_dn) {
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    }
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const float sc_j = __shfl(xsc_fb, row_j, 32);
                        acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                    }
                }
                const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    if (row_j < m_cnt) {
                        const int32_t slot = grp_out_slots[g * 16u + row_j];
                        const float w = grp_weights[g * 16u + row_j];
                        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                            acc[j] * rsq * w;
                    }
                }
            }
        } else {
            if (row0 < hidden_dim) {
                const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
                #pragma unroll 1
                for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                    const bool is_single = (m_base + 1u >= m_cnt);
                    const uint32_t m1 = is_single ? m_base : (m_base + 1u);
                    const uint32_t lx0 = m_base * inter_dim;
                    const uint32_t lx1 = m1 * inter_dim;
                    const uint32_t lxs0 = m_base * nkb_dn;
                    const uint32_t lxs1 = m1 * nkb_dn;
                    float v[2];
                    ferrite_w75_pk_dot_run<1u, 16u, true, PREFETCH, true>(
                        w_units, rt, 0u, nkb_dn, lane, !is_single,
                        nullptr, nullptr, nullptr, nullptr, lx0, lx1, lxs0, lxs1, u_lds, v);
                    const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
                    const uint32_t m = lane >> 4;
                    if (m_base + m < m_cnt) {
                        const int32_t slot = grp_out_slots[g * 16u + m_base + m];
                        const float w = grp_weights[g * 16u + m_base + m];
                        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
                    }
                }
            }
        }

        __syncthreads();
        if (out_combined_f32 != nullptr) {
            if (tid == 0u) {
                __threadfence();
                const uint32_t prev = __hip_atomic_fetch_add(
                    &span_done[sp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_flag = (prev + 1u == ng) ? 1u : 0u;
                if (s_flag != 0u) __threadfence();
            }
            __syncthreads();
            if (s_flag != 0u) {
                const uint32_t col = sp * 128u + lane * 4u;
                if (col < hidden_dim) {
                    for (uint32_t tok = wave; tok < n_tokens; tok += 8u) {
                        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                        if (top_k == 8u) {
                            const uint64_t base_off = static_cast<uint64_t>(tok) * 8u * hidden_dim + col;
                            #pragma unroll 8
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                const float4 m = *reinterpret_cast<const float4*>(
                                    out_slot_f32 + base_off + static_cast<uint64_t>(k) * hidden_dim);
                                y0 += m.x; y1 += m.y; y2 += m.z; y3 += m.w;
                            }
                        } else {
                            #pragma unroll 1
                            for (uint32_t k = 0u; k < top_k; ++k) {
                                const float4 m = *reinterpret_cast<const float4*>(
                                    out_slot_f32 + (static_cast<uint64_t>(tok) * top_k + k) * hidden_dim + col);
                                y0 += m.x; y1 += m.y; y2 += m.z; y3 += m.w;
                            }
                        }
                        *reinterpret_cast<float4*>(
                            out_combined_f32 + static_cast<uint64_t>(tok) * hidden_dim + col) =
                            make_float4(y0, y1, y2, y3);
                    }
                }
                __syncthreads();
            }
        }
    }
}

template <bool PREFETCH>
__device__ __forceinline__ void ferrite_w75_pk_moe_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ pk_barrier,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t gu_stride_bytes,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups,
    const void* pf0_ptr,
    uint32_t pf0_bytes
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;

    __shared__ __align__(16) FerriteW75PkLds u_lds;
    __shared__ uint32_t s_ng;
    __shared__ uint32_t s_flag;
    __shared__ uint32_t s_part[8];

    {
        uint32_t cnt = 0u;
        for (uint32_t g = tid; g < max_groups; g += 256u) {
            if (grp_counts[g] > 0u) ++cnt;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            cnt += __shfl_xor(cnt, off, 32);
        }
        if (lane == 0u) s_part[wave] = cnt;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_part[w];
            s_ng = tot;
        }
        __syncthreads();
    }

    const uint32_t ng = __builtin_amdgcn_readfirstlane(s_ng);
    uint32_t* const done = pk_barrier + 1u;

    ferrite_w75_pk_phase1<PREFETCH>(
        u_lds, x_i8, x_scales, gu_codes, gu_row_scales,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        mid_f32, done, k_dim, inter_dim, gu_stride_bytes, ng);

    if constexpr (PREFETCH) {
        ferrite_s_prefetch_stripe(pf0_ptr, pf0_bytes, bx, gx, wave);
    }

    ferrite_w75_pk_phase2<PREFETCH>(
        u_lds, s_flag, dn_codes, dn_row_scales,
        grp_exp_ids, grp_counts, grp_out_slots, grp_weights,
        mid_f32, out_slot_f32, out_combined_f32, done,
        inter_dim, hidden_dim, dn_stride_bytes, n_tokens, top_k, max_groups, ng);

    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t prev = __hip_atomic_fetch_add(
            &pk_barrier[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_flag = (prev + 1u == gx) ? 1u : 0u;
    }
    __syncthreads();
    if (s_flag != 0u) {
        const uint32_t nsp = (hidden_dim + 127u) >> 7;
        const uint32_t total_words = 1u + max_groups + nsp;
        for (uint32_t i = tid; i < total_words; i += 256u) {
            pk_barrier[i] = 0u;
        }
        __syncthreads();
        if (tid == 0u) __threadfence();
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_pk_moe_u4_t8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ pk_barrier,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t gu_stride_bytes,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups
) {
    ferrite_w75_pk_moe_body<false>(
        x_i8, x_scales, gu_codes, gu_row_scales, dn_codes, dn_row_scales,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, grp_weights,
        mid_f32, out_slot_f32, out_combined_f32, pk_barrier,
        k_dim, inter_dim, hidden_dim, gu_stride_bytes, dn_stride_bytes,
        n_tokens, top_k, max_groups, nullptr, 0u);
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_pk_moe_u4_t8_pf(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ pk_barrier,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t gu_stride_bytes,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups,
    const void* pf0_ptr,
    uint32_t pf0_bytes
) {
    ferrite_w75_pk_moe_body<true>(
        x_i8, x_scales, gu_codes, gu_row_scales, dn_codes, dn_row_scales,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, grp_weights,
        mid_f32, out_slot_f32, out_combined_f32, pk_barrier,
        k_dim, inter_dim, hidden_dim, gu_stride_bytes, dn_stride_bytes,
        n_tokens, top_k, max_groups, pf0_ptr, pf0_bytes);
}

// ============================================================================
// Wave 81 — Wide-Prefill KW=1, RTB=4 MoE gate_up (zero K-split, zero __syncthreads())
//
// Exact 13-arg ABI match with `ferrite_w65_moe_dotrun_gate_up` (`out_bf16` holds
// `float*`). Launch geometry:
//   grid  = ((inter_dim + 63) / 64, max_groups, 1)  (= (8, max_groups, 1) for inter_dim=512)
//   block = (128, 1, 1)                             (4 Wave32 warps, 64 output cols/block)
//
// Each wave owns one 16-col (gate, up) weight tile pair (`rt_g = blockIdx.x * 4 + wave`,
// `rt_u = rt_g + (inter_dim >> 4)`) and walks all `kb = 0 .. nkb - 1` sequentially using
// its own private 2 KiB swizzled LDS slice (`8 KiB` total LDS, wave-local barriers only,
// zero block `__syncthreads()`, zero cross-wave reduction).
// ============================================================================
template <bool PREFETCH = false>
__device__ __forceinline__ void ferrite_w81_gu_kw1_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);

    const uint32_t rt_g = blockIdx.x * 4u + wave;
    const uint32_t row_g = rt_g * 16u;
    if (row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union GuKw1Shared8K {
        uint8_t tr[4u * 16u * 128u];
    };
    __shared__ __attribute__((aligned(16))) GuKw1Shared8K u_lds;
    float* out_f32 = reinterpret_cast<float*>(out_bf16);

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

            #pragma unroll 1
            for (uint32_t plane = 0u; plane < 2u; ++plane) {
                const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                if constexpr (PREFETCH) {
                    if (kb + 1u < nkb) {
                        const uint32_t rp = (rt % 8u == 0u) ? (rt + 7u) : (rt - 1u);
                        ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb + kb + 1u) * 1024ull);
                        ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rp) * nkb + kb + 1u) * 1024ull);
                    }
                }
                const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, 8u, lane * 32u);
                ferrite_w69b_decode_to_lds_swz<true>(cur, lane, trw);
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        x_c + kb * 128u + ks * 16u + h * 8u);
                    const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                    raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t row_j = h * 8u + j;
                    const float sc_j = __shfl(xsc_fb, row_j, 32);
                    acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                }
            }
        }

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const float g = acc_g[j] * rs_g;
                const float u = acc_u[j] * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
            }
        }
        return;
    }

    #pragma unroll 1
    for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
        const bool is_single = (m_base + 1u >= m_cnt);
        const uint32_t i0 = group * 16u + m_base;
        const uint32_t i1 = group * 16u + (is_single ? m_base : (m_base + 1u));
        const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
        const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
        const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
        const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

        const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
        const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
        const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
        const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

        float og, ou;
        if (is_single) {
            float v[2];
            ferrite_w69b_dot_run<1u, 1u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            og = v[0];
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w69b_dot_run<1u, 1u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            ou = v[0];
        } else {
            float v[2];
            ferrite_w69b_dot_run<1u, 2u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            og = ferrite_w65_pick(lane < 16u, v[0], v[1]);
            __builtin_amdgcn_sched_barrier(0);
            ferrite_w69b_dot_run<1u, 2u, 8u, false, PREFETCH>(
                w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
            ou = ferrite_w65_pick(lane < 16u, v[0], v[1]);
        }

        const uint32_t m = lane >> 4;
        if (m_base + m < m_cnt) {
            const uint32_t q = ferrite_w65_red16_row(lane);
            const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
            const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
            const float g = og * rs_g;
            const float u = ou * rs_u;
            const float val = (g / (1.0f + __expf(-g))) * u;
            const int32_t out_slot = (m == 0u) ? slot0 : slot1;
            out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_moe_dotrun_gu_kw1(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w81_gu_kw1_body<false>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_moe_dotrun_gu_kw1_pf(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w81_gu_kw1_body<true>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots, out_bf16,
        k_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 82 — Wide-Prefill M=64 (NT=4 x 16-row tiles) KW=1, RTB=4 MoE kernels
//
// Each 16x128 TrellisU4 weight unit is fetched and decoded ONCE into the
// wave's private 2 KiB swizzled LDS slice (`8 KiB` total LDS across 4 waves,
// zero `__syncthreads()`), then reused across up to 4 active 16-row token
// tiles (64 slots/group) via INT8 WMMA. Groups with m_cnt <= 2 take the
// KW=1 dot-run fast path reading from stride-64 descriptors.
// ============================================================================
__device__ __forceinline__ void ferrite_w82_wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

// Identical to ferrite_w69b_decode_to_lds_swz<true>, but pins `l4 = 4*lane` locally
// so LICM does not keep 15 swizzled ds_store address VGPRs live across all 4
// M=64 WMMA tiles (saves ~15 VGPRs to cross gfx1201's 144/120-VGPR cliffs).
__device__ __forceinline__ void ferrite_w82_decode_to_lds_swz(
    const FerriteW65Raw& cur,
    uint32_t lane,
    uint8_t* trw
) {
    uint32_t l4 = 4u * lane;
    asm volatile("" : "+v"(l4));
    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        const int v0 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 0u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v1 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 1u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v2 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 2u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const int v3 = ferrite_trellis_mad_q(ferrite_w69b_state(cur, q, 3u), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
        const uint32_t packed = (static_cast<uint32_t>(v0) & 0xFFu)
                              | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
        const uint32_t r = 15u - q;
        *reinterpret_cast<uint32_t*>(trw + r * 128u + ferrite_w69b_swz_col(r, l4)) = packed;
        if ((q & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
    }
}

// 13-arg ABI exact match with `ferrite_w81_moe_dotrun_gu_kw1` (`out_bf16` holds `float*`).
// Launch geometry:
//   grid  = ((inter_dim + 63) / 64, max_groups_m64, 1)  (= (8, max_groups_m64, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w82_moe_dotrun_gu_m64(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);

    const uint32_t rt_g = blockIdx.x * 4u + wave;
    const uint32_t row_g = rt_g * 16u;
    if (row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union GuM64Shared8K {
        uint8_t tr[4u * 16u * 128u];
    };
    __shared__ __attribute__((aligned(16))) GuM64Shared8K u_lds;
    float* out_f32 = reinterpret_cast<float*>(out_bf16);
    const uint32_t gbase = group * 64u;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        const int32_t tok0 = grp_tok_ids[gbase + ((c < m_cnt) ? c : m_last)];
        const int32_t tok1 = (m_cnt > 16u)
            ? grp_tok_ids[gbase + ((16u + c < m_cnt) ? (16u + c) : m_last)]
            : tok0;
        const int32_t tok2 = (m_cnt > 32u)
            ? grp_tok_ids[gbase + ((32u + c < m_cnt) ? (32u + c) : m_last)]
            : tok0;
        const int32_t tok3 = (m_cnt > 48u)
            ? grp_tok_ids[gbase + ((48u + c < m_cnt) ? (48u + c) : m_last)]
            : tok0;

        ferrite_f32v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        const uint32_t rp_g = (rt_g % 8u == 0u) ? (rt_g + 7u) : (rt_g - 1u);
        const uint32_t rp_u = (rt_u % 8u == 0u) ? (rt_u + 7u) : (rt_u - 1u);

        auto run_tile = [&](int32_t tok, uint32_t kb, float xsc_fb, ferrite_f32v& acc) {
            const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok) * k_dim + kb * 128u + h * 8u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u);
                const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                    trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t row_k = h * 8u + k;
                const float sc_k = __shfl(xsc_fb, row_k, 32);
                acc[k] = __builtin_fmaf(static_cast<float>(raw[k]), sc_k, acc[k]);
            }
            asm volatile(""
                : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                  "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
        };

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            const float xsc0 = fb * ferrite_w65_ldg(x_scales + static_cast<uint64_t>(tok0) * nkb + kb);
            const float xsc1 = (m_cnt > 16u)
                ? (fb * ferrite_w65_ldg(x_scales + static_cast<uint64_t>(tok1) * nkb + kb))
                : 0.0f;
            const float xsc2 = (m_cnt > 32u)
                ? (fb * ferrite_w65_ldg(x_scales + static_cast<uint64_t>(tok2) * nkb + kb))
                : 0.0f;
            const float xsc3 = (m_cnt > 48u)
                ? (fb * ferrite_w65_ldg(x_scales + static_cast<uint64_t>(tok3) * nkb + kb))
                : 0.0f;

            // Plane 0: gate (decode once into trw, prefetch up unit into L2/MALL, run 1..4 tiles)
            {
                const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt_g, kb, nkb, 8u, lane * 32u);
                ferrite_w82_decode_to_lds_swz(cur, lane, trw);
                ferrite_w82_wave_lds_sync();
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt_u) * nkb + kb) * 1024ull);
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rp_u) * nkb + kb) * 1024ull);

                run_tile(tok0, kb, xsc0, acc_g0);
                if (m_cnt > 16u) run_tile(tok1, kb, xsc1, acc_g1);
                if (m_cnt > 32u) run_tile(tok2, kb, xsc2, acc_g2);
                if (m_cnt > 48u) run_tile(tok3, kb, xsc3, acc_g3);
                ferrite_w82_wave_lds_sync();
            }

            // Plane 1: up (decode once into trw, prefetch next kb gate unit, run 1..4 tiles)
            {
                const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt_u, kb, nkb, 8u, lane * 32u);
                ferrite_w82_decode_to_lds_swz(cur, lane, trw);
                ferrite_w82_wave_lds_sync();
                if (kb + 1u < nkb) {
                    ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt_g) * nkb + kb + 1u) * 1024ull);
                    ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rp_g) * nkb + kb + 1u) * 1024ull);
                }

                run_tile(tok0, kb, xsc0, acc_u0);
                if (m_cnt > 16u) run_tile(tok1, kb, xsc1, acc_u1);
                if (m_cnt > 32u) run_tile(tok2, kb, xsc2, acc_u2);
                if (m_cnt > 48u) run_tile(tok3, kb, xsc3, acc_u3);
                if (kb + 1u < nkb) ferrite_w82_wave_lds_sync();
            }
        }

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        auto store_tile = [&](uint32_t tile_base, const ferrite_f32v& ag, const ferrite_f32v& au) {
            if (tile_base < m_cnt) {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t row_k = tile_base + h * 8u + k;
                    if (row_k < m_cnt) {
                        const float g = ag[k] * rs_g;
                        const float u = au[k] * rs_u;
                        const float val = (g / (1.0f + __expf(-g))) * u;
                        const int32_t out_slot = grp_out_slots[gbase + row_k];
                        out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
                    }
                }
            }
        };
        store_tile(0u, acc_g0, acc_u0);
        store_tile(16u, acc_g1, acc_u1);
        store_tile(32u, acc_g2, acc_u2);
        store_tile(48u, acc_g3, acc_u3);
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path reading stride-64 descriptors.
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

    float og, ou;
    if (is_single) {
        float v[2];
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        og = v[0];
        __builtin_amdgcn_sched_barrier(0);
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        ou = v[0];
    } else {
        float v[2];
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        og = ferrite_w65_pick(lane < 16u, v[0], v[1]);
        __builtin_amdgcn_sched_barrier(0);
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        ou = ferrite_w65_pick(lane < 16u, v[0], v[1]);
    }

    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const uint32_t q = ferrite_w65_red16_row(lane);
        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
        const float g = og * rs_g;
        const float u = ou * rs_u;
        const float val = (g / (1.0f + __expf(-g))) * u;
        const int32_t out_slot = (m == 0u) ? slot0 : slot1;
        out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
    }
}

// 14-arg ABI exact match with `ferrite_w65_moe_dotrun_down` (`grp_tok_ids` unused).
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m64, 1)  (= (32, max_groups_m64, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w82_moe_dotrun_dn_m64(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union DnM64Shared8K {
        uint8_t tr[4u * 16u * 128u];
    };
    __shared__ __attribute__((aligned(16))) DnM64Shared8K u_lds;
    const uint32_t gbase = group * 64u;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        const int32_t slot0 = grp_in_slots[gbase + ((c < m_cnt) ? c : m_last)];
        const int32_t slot1 = (m_cnt > 16u)
            ? grp_in_slots[gbase + ((16u + c < m_cnt) ? (16u + c) : m_last)]
            : slot0;
        const int32_t slot2 = (m_cnt > 32u)
            ? grp_in_slots[gbase + ((32u + c < m_cnt) ? (32u + c) : m_last)]
            : slot0;
        const int32_t slot3 = (m_cnt > 48u)
            ? grp_in_slots[gbase + ((48u + c < m_cnt) ? (48u + c) : m_last)]
            : slot0;

        ferrite_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        const uint32_t rp = (rt % 16u == 0u) ? (rt + 15u) : (rt - 1u);

        auto run_tile = [&](int32_t in_slot, uint32_t kb, float fb, ferrite_f32v& acc) {
            const int8_t* x_c = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + kb * 128u + h * 8u;
            const float xsc_fb = fb * ferrite_w65_ldg(mid_scales + static_cast<uint64_t>(in_slot) * nkb + kb);
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u);
                const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                    trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t row_k = h * 8u + k;
                const float sc_k = __shfl(xsc_fb, row_k, 32);
                acc[k] = __builtin_fmaf(static_cast<float>(raw[k]), sc_k, acc[k]);
            }
            asm volatile(""
                : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                  "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
        };

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, 16u, lane * 32u);
            ferrite_w82_decode_to_lds_swz(cur, lane, trw);
            ferrite_w82_wave_lds_sync();
            if (kb + 1u < nkb) {
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb + kb + 1u) * 1024ull);
                ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rp) * nkb + kb + 1u) * 1024ull);
            }

            run_tile(slot0, kb, fb, acc0);
            if (m_cnt > 16u) run_tile(slot1, kb, fb, acc1);
            if (m_cnt > 32u) run_tile(slot2, kb, fb, acc2);
            if (m_cnt > 48u) run_tile(slot3, kb, fb, acc3);
            if (kb + 1u < nkb) ferrite_w82_wave_lds_sync();
        }

        const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
        auto store_tile = [&](uint32_t tile_base, const ferrite_f32v& acc) {
            if (tile_base < m_cnt) {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t row_k = tile_base + h * 8u + k;
                    if (row_k < m_cnt) {
                        const int32_t slot = grp_in_slots[gbase + row_k];
                        const float w = grp_weights[gbase + row_k];
                        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                            acc[k] * rsq * w;
                    }
                }
            }
        };
        store_tile(0u, acc0);
        store_tile(16u, acc1);
        store_tile(32u, acc2);
        store_tile(48u, acc3);
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path reading stride-64 descriptors (run_tiles=16).
    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const int32_t slot = (m == 0u) ? slot0 : slot1;
        const float w = (m == 0u) ? w0 : w1;
        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
    }
}

// ============================================================================
// Wave 83 — Wide-Prefill M=128 (NT=8 x 16-row tiles) + Double-Buffered Weight
//           Prefetch + Swapped WMMA (w=A, x=B) MoE Trio
//
// 1. `ferrite_w83_moe_build_groups_m128_fast`: 9-arg ABI match with w82_m64_fast,
//    grouping up to 128 slots/group in strict increasing slot order.
// 2. `ferrite_w83_moe_dotrun_gu_m128`: 13-arg ABI match with w82_gu_m64, NT=8
//    (128 slots/group), `nxt = fetch(...)` double-buffered weight prefetch
//    across gate/up planes, swapped WMMA (`w=A, x=B`) eliminating 8 `__shfl`/tile
//    and enabling float4 stores.
// 3. `ferrite_w83_moe_dotrun_dn_m128`: 14-arg ABI match with w82_dn_m64, NT=8
//    (128 slots/group), `nxt = fetch(...)` double-buffered weight prefetch,
//    swapped WMMA (`w=A, x=B`) with zero `__shfl`/tile and float4 stores.
// ============================================================================
__device__ __forceinline__ void ferrite_w83_wg_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// 9-arg ABI exact match with `ferrite_w82_moe_build_groups_m64_fast`.
// Launch geometry:
//   grid  = (1, 1, 1)
//   block = (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_moe_build_groups_m128_fast(
    const int32_t* __restrict__ router_ids,
    const float* __restrict__ router_weights,
    uint32_t* __restrict__ grp_exp_ids,
    uint32_t* __restrict__ grp_counts,
    uint32_t* __restrict__ grp_tok_ids,
    uint32_t* __restrict__ grp_out_slots,
    float* __restrict__ grp_weights,
    uint32_t n_tokens,
    uint32_t max_groups
) {
    const uint32_t tid = threadIdx.x;   // 0..255
    const uint32_t lane = tid & 31u;    // 0..31
    const uint32_t wave = tid >> 5;     // 0..7

    __shared__ uint32_t s_wcnt[8u * 256u];      // 8 KiB
    __shared__ uint32_t s_gbase[256u];          // 1 KiB
    __shared__ uint32_t s_part[8u];             // 32 B

    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        s_wcnt[w * 256u + tid] = 0u;
    }
    ferrite_w83_wg_lds_barrier();

    // Pass 1: wave-private contiguous histogram over [wave*T, (wave+1)*T).
    const uint32_t seg_start = wave * n_tokens;
    const uint32_t w_off = wave * 256u;
    for (uint32_t off = lane; off < n_tokens; off += 32u) {
        const uint32_t e = static_cast<uint32_t>(router_ids[seg_start + off]);
        if (e < 256u) {
            atomicAdd(&s_wcnt[w_off + e], 1u);
        }
    }
    ferrite_w83_wg_lds_barrier();

    // Pass 2: exclusive inter-wave prefix sum per expert + block prefix sum of ntiles (M=128).
    uint32_t cnt = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t c = s_wcnt[w * 256u + tid];
        s_wcnt[w * 256u + tid] = cnt;
        cnt += c;
    }
    const uint32_t ntiles = (cnt + 127u) >> 7;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31u) {
        s_part[wave] = incl;
    }
    ferrite_w83_wg_lds_barrier();
    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = s_part[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;
    s_gbase[tid] = g_base;

    for (uint32_t t = 0u; t < ntiles; ++t) {
        const uint32_t g = g_base + t;
        grp_exp_ids[g] = tid;
        const uint32_t rem = cnt - t * 128u;
        grp_counts[g] = (rem < 128u) ? rem : 128u;
    }
    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_exp_ids[g] = 0u;
        grp_counts[g] = 0u;
    }
    ferrite_w83_wg_lds_barrier();

    // Pass 3: strict increasing slot-order scatter per wave via pure-register
    // Wave32 readfirstlane + ballot matching (zero s_min_lane LDS, zero atomics).
    for (uint32_t base = 0u; base < n_tokens; base += 32u) {
        const uint32_t off = base + lane;
        const uint32_t slot = seg_start + off;
        uint32_t e = 256u;
        if (off < n_tokens) {
            e = static_cast<uint32_t>(router_ids[slot]);
        }
        const bool valid = (e < 256u);
        bool active = valid;
        uint32_t my_rank = 0u;
        while (active) {
            const uint32_t cur_exp = __builtin_amdgcn_readfirstlane(e);
            const bool match = (e == cur_exp);
            const uint32_t mask = __builtin_amdgcn_ballot_w32(match);
            if (match) {
                const uint32_t lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                const uint32_t local_rank = __popc(mask & lane_mask);
                const uint32_t count = __popc(mask);
                const uint32_t first_lane = static_cast<uint32_t>(__builtin_ctz(mask));
                uint32_t base_rank = 0u;
                if (local_rank == 0u) {
                    const uint32_t idx = w_off + cur_exp;
                    base_rank = s_wcnt[idx];
                    s_wcnt[idx] = base_rank + count;
                }
                base_rank = __builtin_amdgcn_readlane(base_rank, first_lane);
                my_rank = base_rank + local_rank;
                active = false;
            }
        }
#if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
        if (valid) {
            const uint32_t g = s_gbase[e] + (my_rank >> 7);
            const uint32_t in_g = my_rank & 127u;
            const uint32_t dst = g * 128u + in_g;
            grp_tok_ids[dst] = slot >> 3;
            grp_out_slots[dst] = slot;
            grp_weights[dst] = router_weights[slot];
        }
    }
}

// Wave 99 (Overnight E17D): 1024-thread (32-wave = 100% CU fill) BIT-EXACT
// increasing-slot-order M=128 MoE group builder for wide prefill (`T >= 1024`).
// Produces the EXACT bit-identical `(grp_exp_ids, grp_counts, grp_tok_ids,
// grp_out_slots, grp_weights)` arrays as `ferrite_w83_moe_build_groups_m128_fast`
// with 4x more hardware waves (32 vs 8), 4x shorter per-wave slices, and
// overlapped `router_weights` prefetch during the ballot pass.
// Launch geometry: grid = (1, 1, 1), block = (1024, 1, 1), LDS = 33,828 B.
extern "C" __global__ __launch_bounds__(1024)
void ferrite_w99_moe_build_groups_m128_atomic(
    const int32_t* __restrict__ router_ids,
    const float* __restrict__ router_weights,
    uint32_t* __restrict__ grp_exp_ids,
    uint32_t* __restrict__ grp_counts,
    uint32_t* __restrict__ grp_tok_ids,
    uint32_t* __restrict__ grp_out_slots,
    float* __restrict__ grp_weights,
    uint32_t n_tokens,
    uint32_t max_groups
) {
    const uint32_t tid = threadIdx.x;   // 0..1023
    const uint32_t lane = tid & 31u;    // 0..31
    const uint32_t wave = tid >> 5;     // 0..31

    __shared__ uint32_t s_wcnt[32u * 256u]; // 32 KiB wave-private counts/offsets
    __shared__ uint32_t s_gbase[256u];      // 1 KiB
    __shared__ uint32_t s_part[8u];         // 32 B
    __shared__ uint32_t s_total;            // 4 B

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_wcnt[i * 1024u + tid] = 0u;
    }
    __syncthreads();

    // Pass 1: 32-wave contiguous wave-private histogram over [seg_start, seg_end).
    const uint32_t total_slots = n_tokens * 8u;
    const uint32_t seg_len = (total_slots + 31u) >> 5;
    const uint32_t seg_start = wave * seg_len;
    const uint32_t seg_end = (seg_start + seg_len < total_slots) ? (seg_start + seg_len) : total_slots;
    const uint32_t w_off = wave * 256u;

    for (uint32_t slot = seg_start + lane; slot < seg_end; slot += 32u) {
        const uint32_t e = static_cast<uint32_t>(router_ids[slot]);
        if (e < 256u) {
            atomicAdd(&s_wcnt[w_off + e], 1u);
        }
    }
    __syncthreads();

    // Pass 2: 256-thread exclusive inter-wave prefix sum + M=128 tile scan.
    uint32_t cnt = 0u;
    uint32_t ntiles = 0u;
    uint32_t incl = 0u;
    if (tid < 256u) {
        #pragma unroll
        for (uint32_t w = 0u; w < 32u; ++w) {
            const uint32_t c = s_wcnt[w * 256u + tid];
            s_wcnt[w * 256u + tid] = cnt;
            cnt += c;
        }
        ntiles = (cnt + 127u) >> 7;
        incl = ntiles;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t o = __shfl_up(incl, d);
            if (lane >= d) incl += o;
        }
        if (lane == 31u) {
            s_part[wave] = incl;
        }
    }
    __syncthreads();

    if (tid < 256u) {
        uint32_t wbase = 0u;
        uint32_t total_groups = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t v = s_part[k];
            if (k < wave) wbase += v;
            total_groups += v;
        }
        const uint32_t g_base = wbase + incl - ntiles;
        s_gbase[tid] = g_base;
        if (tid == 0u) s_total = total_groups;
        for (uint32_t t = 0u; t < ntiles; ++t) {
            const uint32_t g = g_base + t;
            if (g < max_groups) {
                grp_exp_ids[g] = tid;
                const uint32_t rem = cnt - t * 128u;
                grp_counts[g] = (rem < 128u) ? rem : 128u;
            }
        }
    }
    __syncthreads();

    const uint32_t total_groups = s_total;
    for (uint32_t g = total_groups + tid; g < max_groups; g += 1024u) {
        grp_exp_ids[g] = 0u;
        grp_counts[g] = 0u;
    }

    // Pass 3: 32-wave strict increasing slot-order scatter (100% bit-identical to w83).
    for (uint32_t base = seg_start; base < seg_end; base += 32u) {
        const uint32_t slot = base + lane;
        uint32_t e = 256u;
        float w_val = 0.0f;
        if (slot < seg_end) {
            e = static_cast<uint32_t>(router_ids[slot]);
            w_val = router_weights[slot];
        }
        const bool valid = (e < 256u);
        bool active = valid;
        uint32_t my_rank = 0u;
        while (active) {
            const uint32_t cur_exp = __builtin_amdgcn_readfirstlane(e);
            const bool match = (e == cur_exp);
            const uint32_t mask = __builtin_amdgcn_ballot_w32(match);
            if (match) {
                const uint32_t lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                const uint32_t local_rank = __popc(mask & lane_mask);
                const uint32_t count = __popc(mask);
                const uint32_t first_lane = static_cast<uint32_t>(__builtin_ctz(mask));
                uint32_t base_rank = 0u;
                if (local_rank == 0u) {
                    const uint32_t idx = w_off + cur_exp;
                    base_rank = s_wcnt[idx];
                    s_wcnt[idx] = base_rank + count;
                }
                base_rank = __builtin_amdgcn_readlane(base_rank, first_lane);
                my_rank = base_rank + local_rank;
                active = false;
            }
        }
#if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
        if (valid) {
            const uint32_t g = s_gbase[e] + (my_rank >> 7);
            if (g < max_groups) {
                const uint32_t dst = (g << 7) + (my_rank & 127u);
                grp_tok_ids[dst] = slot >> 3;
                grp_out_slots[dst] = slot;
                grp_weights[dst] = w_val;
            }
        }
    }
}

// 13-arg ABI exact match with `ferrite_w82_moe_dotrun_gu_m64` (`out_bf16` holds `float*`).
// Launch geometry:
//   grid  = ((inter_dim + 63) / 64, max_groups_m128, 1)  (= (8, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w83_moe_dotrun_gu_m128(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);

    const uint32_t rt_g = blockIdx.x * 4u + wave;
    const uint32_t row_g = rt_g * 16u;
    if (row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct GuM128Shared12K {
        uint8_t tr[4u * 16u * 128u];
        float xsc[4u * 128u];
        int32_t tok[4u * 128u];
    };
    __shared__ __attribute__((aligned(16))) GuM128Shared12K u_lds;
    float* out_f32 = reinterpret_cast<float*>(out_bf16);
    const uint32_t gbase = group * 128u;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const tok_w = u_lds.tok + wave * 128u;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    tok_w[tile_base + c] = grp_tok_ids[gbase + idx];
                }
            }
        }

        ferrite_f32v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g4 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g5 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_g7 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u4 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u5 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u7 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        float* const xsc_w = u_lds.xsc + wave * 128u;
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));
        const uint32_t lane_u = lane * 32u;

        // Swapped WMMA (w=A, x=B):
        //   A[m][k] = weight row m (`c`), K `ks*16 + h*8 + j` (from swizzled LDS `trw`)
        //   B[k][n] = token n (`c`), K `ks*16 + h*8 + j` (from `x_i8[tok, ...]`)
        //   D[m][n] = acc[k] holds weight row `row_g + h*8 + k`, token `c` -> ZERO `__shfl`!
        auto run_tile = [&](uint32_t tile_idx, uint32_t kb, ferrite_f32v& acc) {
            uint32_t tk = static_cast<uint32_t>(tok_w[tile_idx * 16u + c]);
            uint32_t swz_k = (c & 7u) << 4;
            asm volatile("" : "+v"(tk), "+v"(swz_k));
            const int8_t* x_c = x_i8 + static_cast<uint64_t>(tk) * k_dim + kb * 128u + h * 8u;
            const float xsc_fb = xsc_w[tile_idx * 16u + c];
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    trw_ch + ((ks * 16u) ^ swz_k));
                const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u);
                raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                if (ks == 3u) __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                acc[k] = __builtin_fmaf(static_cast<float>(raw[k]), xsc_fb, acc[k]);
            }
            asm volatile(""
                : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                  "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
        };

        auto store_xsc = [&](uint32_t tile_idx, uint32_t kb, float fb) {
            uint32_t tk = static_cast<uint32_t>(tok_w[tile_idx * 16u + c]);
            asm volatile("" : "+v"(tk));
            xsc_w[tile_idx * 16u + c] = fb * ferrite_w65_ldg(x_scales + static_cast<uint64_t>(tk) * nkb + kb);
        };

        FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt_g, 0u, nkb, 8u, lane_u);
        FerriteW65Raw nxt{};

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            if (h == 0u) {
                store_xsc(0u, kb, fb);
                if (m_cnt > 16u)  store_xsc(1u, kb, fb);
                if (m_cnt > 32u)  store_xsc(2u, kb, fb);
                if (m_cnt > 48u)  store_xsc(3u, kb, fb);
                if (m_cnt > 64u)  store_xsc(4u, kb, fb);
                if (m_cnt > 80u)  store_xsc(5u, kb, fb);
                if (m_cnt > 96u)  store_xsc(6u, kb, fb);
                if (m_cnt > 112u) store_xsc(7u, kb, fb);
            }

            // Plane 0: gate (issue nxt = up fetch, decode cur into trw, run up to 8 tiles)
            {
                nxt = ferrite_w69b_fetch_unit(w_units, rt_u, kb, nkb, 8u, lane_u);
                ferrite_w82_decode_to_lds_swz(cur, lane, trw);
                ferrite_w82_wave_lds_sync();

                run_tile(0u, kb, acc_g0);
                if (m_cnt > 16u)  run_tile(1u, kb, acc_g1);
                if (m_cnt > 32u)  run_tile(2u, kb, acc_g2);
                if (m_cnt > 48u)  run_tile(3u, kb, acc_g3);
                if (m_cnt > 64u)  run_tile(4u, kb, acc_g4);
                if (m_cnt > 80u)  run_tile(5u, kb, acc_g5);
                if (m_cnt > 96u)  run_tile(6u, kb, acc_g6);
                if (m_cnt > 112u) run_tile(7u, kb, acc_g7);
                ferrite_w82_wave_lds_sync();
                cur = nxt;
            }

            // Plane 1: up (issue nxt = next kb gate fetch, decode cur into trw, run up to 8 tiles)
            {
                if (kb + 1u < nkb) {
                    nxt = ferrite_w69b_fetch_unit(w_units, rt_g, kb + 1u, nkb, 8u, lane_u);
                }
                ferrite_w82_decode_to_lds_swz(cur, lane, trw);
                ferrite_w82_wave_lds_sync();

                run_tile(0u, kb, acc_u0);
                if (m_cnt > 16u)  run_tile(1u, kb, acc_u1);
                if (m_cnt > 32u)  run_tile(2u, kb, acc_u2);
                if (m_cnt > 48u)  run_tile(3u, kb, acc_u3);
                if (m_cnt > 64u)  run_tile(4u, kb, acc_u4);
                if (m_cnt > 80u)  run_tile(5u, kb, acc_u5);
                if (m_cnt > 96u)  run_tile(6u, kb, acc_u6);
                if (m_cnt > 112u) run_tile(7u, kb, acc_u7);
                if (kb + 1u < nkb) {
                    ferrite_w82_wave_lds_sync();
                    cur = nxt;
                }
            }
        }

        const float4 rsg_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_g + h * 8u));
        const float4 rsg_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_g + h * 8u + 4u));
        const float4 rsu_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_u + h * 8u));
        const float4 rsu_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_u + h * 8u + 4u));

        auto silu_mul = [](float ag_v, float au_v, float rsg, float rsu) -> float {
            const float g = ag_v * rsg;
            const float u = au_v * rsu;
            return (g / (1.0f + __expf(-g))) * u;
        };

        auto store_tile = [&](uint32_t tile_base, const ferrite_f32v& ag, const ferrite_f32v& au) {
            if (tile_base + c < m_cnt) {
                const int32_t out_slot = grp_out_slots[gbase + tile_base + c];
                float* dst = out_f32 + static_cast<uint64_t>(out_slot) * inter_dim + row_g + h * 8u;
                const float4 v0 = make_float4(
                    silu_mul(ag[0], au[0], rsg_lo.x, rsu_lo.x),
                    silu_mul(ag[1], au[1], rsg_lo.y, rsu_lo.y),
                    silu_mul(ag[2], au[2], rsg_lo.z, rsu_lo.z),
                    silu_mul(ag[3], au[3], rsg_lo.w, rsu_lo.w));
                *reinterpret_cast<float4*>(dst) = v0;
                __builtin_amdgcn_sched_barrier(0);
                const float4 v1 = make_float4(
                    silu_mul(ag[4], au[4], rsg_hi.x, rsu_hi.x),
                    silu_mul(ag[5], au[5], rsg_hi.y, rsu_hi.y),
                    silu_mul(ag[6], au[6], rsg_hi.z, rsu_hi.z),
                    silu_mul(ag[7], au[7], rsg_hi.w, rsu_hi.w));
                *reinterpret_cast<float4*>(dst + 4u) = v1;
            }
            __builtin_amdgcn_sched_barrier(0);
        };
        store_tile(0u, acc_g0, acc_u0);
        store_tile(16u, acc_g1, acc_u1);
        store_tile(32u, acc_g2, acc_u2);
        store_tile(48u, acc_g3, acc_u3);
        store_tile(64u, acc_g4, acc_u4);
        store_tile(80u, acc_g5, acc_u5);
        store_tile(96u, acc_g6, acc_u6);
        store_tile(112u, acc_g7, acc_u7);
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path reading stride-128 descriptors.
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

    float og, ou;
    if (is_single) {
        float v[2];
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        og = v[0];
        __builtin_amdgcn_sched_barrier(0);
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        ou = v[0];
    } else {
        float v[2];
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt_g, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        og = ferrite_w65_pick(lane < 16u, v[0], v[1]);
        __builtin_amdgcn_sched_barrier(0);
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt_u, 0u, nkb, lane, x0, x1, xs0, xs1, v);
        ou = ferrite_w65_pick(lane < 16u, v[0], v[1]);
    }

    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const uint32_t q = ferrite_w65_red16_row(lane);
        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
        const float g = og * rs_g;
        const float u = ou * rs_u;
        const float val = (g / (1.0f + __expf(-g))) * u;
        const int32_t out_slot = (m == 0u) ? slot0 : slot1;
        out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
    }
}

// 14-arg ABI exact match with `ferrite_w82_moe_dotrun_dn_m64` (`grp_tok_ids` unused).
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m128, 1)  (= (32, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w83_moe_dotrun_dn_m128(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct DnM128Shared10K {
        uint8_t tr[4u * 16u * 128u];
        int32_t slot[4u * 128u];
    };
    __shared__ __attribute__((aligned(16))) DnM128Shared10K u_lds;
    const uint32_t gbase = group * 128u;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const slot_w = u_lds.slot + wave * 128u;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    slot_w[tile_base + c] = grp_in_slots[gbase + idx];
                }
            }
        }

        ferrite_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc4 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc5 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc7 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));
        const uint32_t lane_u = lane * 32u;

        // Swapped WMMA (w=A, x=B): zero `__shfl` per tile + float4 epilogue stores.
        auto run_tile = [&](uint32_t tile_idx, uint32_t kb, float fb, ferrite_f32v& acc) {
            uint32_t sl = static_cast<uint32_t>(slot_w[tile_idx * 16u + c]);
            uint32_t swz_k = (c & 7u) << 4;
            asm volatile("" : "+v"(sl), "+v"(swz_k));
            const int8_t* x_c = mid_i8 + static_cast<uint64_t>(sl) * inter_dim + kb * 128u + h * 8u;
            const float xsc_fb = fb * ferrite_w65_ldg(mid_scales + static_cast<uint64_t>(sl) * nkb + kb);
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    trw_ch + ((ks * 16u) ^ swz_k));
                const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u);
                raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                if (ks == 3u) __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                acc[k] = __builtin_fmaf(static_cast<float>(raw[k]), xsc_fb, acc[k]);
            }
            asm volatile(""
                : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                  "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]));
        };

        FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, 0u, nkb, 16u, lane_u);
        FerriteW65Raw nxt{};

        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            if (kb + 1u < nkb) {
                nxt = ferrite_w69b_fetch_unit(w_units, rt, kb + 1u, nkb, 16u, lane_u);
            }
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            ferrite_w82_decode_to_lds_swz(cur, lane, trw);
            ferrite_w82_wave_lds_sync();

            run_tile(0u, kb, fb, acc0);
            if (m_cnt > 16u)  run_tile(1u, kb, fb, acc1);
            if (m_cnt > 32u)  run_tile(2u, kb, fb, acc2);
            if (m_cnt > 48u)  run_tile(3u, kb, fb, acc3);
            if (m_cnt > 64u)  run_tile(4u, kb, fb, acc4);
            if (m_cnt > 80u)  run_tile(5u, kb, fb, acc5);
            if (m_cnt > 96u)  run_tile(6u, kb, fb, acc6);
            if (m_cnt > 112u) run_tile(7u, kb, fb, acc7);
            if (kb + 1u < nkb) {
                ferrite_w82_wave_lds_sync();
                cur = nxt;
            }
        }

        const float4 rsq_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u));
        const float4 rsq_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u + 4u));
        auto store_tile = [&](uint32_t tile_base, const ferrite_f32v& acc) {
            if (tile_base + c < m_cnt) {
                const int32_t slot = grp_in_slots[gbase + tile_base + c];
                const float w = grp_weights[gbase + tile_base + c];
                float* dst = out_slot_f32 + static_cast<uint64_t>(slot) * hidden_dim + row0 + h * 8u;
                const float4 v0 = make_float4(
                    acc[0] * (rsq_lo.x * w),
                    acc[1] * (rsq_lo.y * w),
                    acc[2] * (rsq_lo.z * w),
                    acc[3] * (rsq_lo.w * w));
                const float4 v1 = make_float4(
                    acc[4] * (rsq_hi.x * w),
                    acc[5] * (rsq_hi.y * w),
                    acc[6] * (rsq_hi.z * w),
                    acc[7] * (rsq_hi.w * w));
                *reinterpret_cast<float4*>(dst) = v0;
                *reinterpret_cast<float4*>(dst + 4u) = v1;
            }
        };
        store_tile(0u, acc0);
        store_tile(16u, acc1);
        store_tile(32u, acc2);
        store_tile(48u, acc3);
        store_tile(64u, acc4);
        store_tile(80u, acc5);
        store_tile(96u, acc6);
        store_tile(112u, acc7);
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path reading stride-128 descriptors (run_tiles=16).
    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const int32_t slot = (m == 0u) ? slot0 : slot1;
        const float w = (m == 0u) ? w0 : w1;
        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
    }
}

// ============================================================================
// Wave 84 — Wide-Prefill Occupancy + Bandwidth Optimization Trio
//
// 1. `ferrite_w84_moe_dotrun_gu_m128_split_bf16` / `ferrite_w84_moe_dotrun_gu_m64_split_bf16`:
//    Splits gate and up across `grid.x = 2 * ((inter_dim + 63) / 64)` so each
//    CTA holds only ONE plane's accumulators (`acc[NT]`), doubling occupancy
//    from 188 VGPRs down to <= 128 VGPRs. Double-buffers both `FerriteW65Raw`
//    TrellisU4 weights (overlapped `cur` reuse after decode) and 2x4 `x_i8`
//    (`bload_half`) fragments across tiles with clean `fmaf` accumulation,
//    and writes `[n_slots, 2 * inter_dim]` `bf16` via coalesced `uint4` stores
//    (same VRAM footprint as old `[n_slots, inter_dim] f32`).
// 2. `ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8`:
//    Fuses `bf16 -> f32` + `silu(gate) * up` + DPP FWHT-128 + symmetric i8
//    quantization from `[n_slots, 2 * inter_dim]` `bf16`.
// 3. `ferrite_w84_moe_dotrun_dn_m128_atomic` / `ferrite_w84_moe_dotrun_dn_m64_atomic`:
//    Swapped WMMA (`w=A, x=B`) with double-buffered 2x4 `x_i8` (`bload_half`),
//    overlapped TrellisU4 weight prefetch, clean `fmaf`, and direct hardware
//    `atomicAdd` (`global_atomic_add_f32`) into `[n_tokens, hidden_dim]` `f32`
//    (`out_combined_f32`) in both WMMA and `m_cnt <= 2` dot-run epilogues.
// ============================================================================

template <uint32_t NT, uint32_t RUN_TILES>
__device__ __forceinline__ void ferrite_w84_wmma_trellis_u4_loop(
    const int8_t* __restrict__ x_src,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    const int32_t* __restrict__ id_w,
    uint8_t* __restrict__ trw,
    const uint8_t* __restrict__ trw_ch,
    uint32_t rt,
    uint32_t nkb,
    uint32_t x_stride,
    uint32_t m_cnt,
    uint32_t lane,
    uint32_t c,
    uint32_t h,
    ferrite_f32v (&acc)[NT]
) {
    #pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        acc[j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    if (nkb == 0u) return;

    const uint32_t lane_u = lane * 32u;

    auto bload_half_tk = [&](uint32_t tk, uint32_t kb, uint32_t ks_off, ferrite_i2v (&b)[4]) {
        const int8_t* x_c = x_src + static_cast<uint64_t>(tk) * x_stride + kb * 128u + h * 8u + ks_off * 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            b[ks] = ferrite_w65_ldg(reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u));
        }
    };
    auto bload_half = [&](uint32_t tile_idx, uint32_t kb, uint32_t ks_off, ferrite_i2v (&b)[4]) {
        uint32_t tk = static_cast<uint32_t>(id_w[tile_idx * 16u + c]);
        asm volatile("" : "+v"(tk));
        bload_half_tk(tk, kb, ks_off, b);
    };

    FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, 0u, nkb, RUN_TILES, lane_u);
    ferrite_i2v bq_lo[4];
    ferrite_i2v bq_hi[4];
    bload_half(0u, 0u, 0u, bq_lo);

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
        ferrite_w82_decode_to_lds_swz(cur, lane, trw);
        ferrite_w82_wave_lds_sync();
        if (kb + 1u < nkb) {
            cur = ferrite_w69b_fetch_unit(w_units, rt, kb + 1u, nkb, RUN_TILES, lane_u);
        }

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if (j * 16u < m_cnt) {
                uint32_t tk = static_cast<uint32_t>(id_w[j * 16u + c]);
                uint32_t swz_k = (c & 7u) << 4;
                asm volatile("" : "+v"(tk), "+v"(swz_k));
                const float xsc = ferrite_w65_ldg(
                    x_scales + static_cast<uint64_t>(tk) * nkb + kb);
                bload_half_tk(tk, kb, 4u, bq_hi);

                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw_ch + ((ks * 16u) ^ swz_k));
                    raw = ferrite_gx_i8_step(a_frag, bq_lo[ks], raw);
                }

                float xsc_fb = fb * xsc;
                asm volatile("" : "+v"(xsc_fb));

                if (j + 1u < NT && (j + 1u) * 16u < m_cnt) {
                    bload_half(j + 1u, kb, 0u, bq_lo);
                } else if (kb + 1u < nkb) {
                    bload_half(0u, kb + 1u, 0u, bq_lo);
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw_ch + (((4u + ks) * 16u) ^ swz_k));
                    raw = ferrite_gx_i8_step(a_frag, bq_hi[ks], raw);
                }

                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    acc[j][k] = __builtin_fmaf(static_cast<float>(raw[k]), xsc_fb, acc[j][k]);
                }
                asm volatile(""
                    : "+v"(acc[j][0]), "+v"(acc[j][1]), "+v"(acc[j][2]), "+v"(acc[j][3]),
                      "+v"(acc[j][4]), "+v"(acc[j][5]), "+v"(acc[j][6]), "+v"(acc[j][7]));
            }
        }

        if (kb + 1u < nkb) {
            ferrite_w82_wave_lds_sync();
        }
    }
}

template <uint32_t NT>
__device__ __forceinline__ void ferrite_w84_gu_split_bf16_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_gu_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    constexpr uint32_t M_GRP = NT * 16u;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);

    const uint32_t half_grid = (inter_dim + 63u) >> 6;
    const bool is_up = (blockIdx.x >= half_grid);
    const uint32_t blk_in_half = is_up ? (blockIdx.x - half_grid) : blockIdx.x;
    const uint32_t rt_local = blk_in_half * 4u + wave;
    const uint32_t row_local = rt_local * 16u;
    if (row_local >= inter_dim) return;

    const uint32_t rt = is_up ? (rt_local + (inter_dim >> 4)) : rt_local;
    const uint32_t row_abs = is_up ? (row_local + inter_dim) : row_local;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct GuSplitShared {
        uint8_t tr[4u * 16u * 128u];
        int32_t tok[4u * M_GRP];
    };
    __shared__ __attribute__((aligned(16))) GuSplitShared u_lds;
    const uint32_t gbase = group * M_GRP;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const tok_w = u_lds.tok + wave * M_GRP;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    tok_w[tile_base + c] = grp_tok_ids[gbase + idx];
                }
            }
        }
        ferrite_w82_wave_lds_sync();

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));

        ferrite_f32v acc[NT];
        ferrite_w84_wmma_trellis_u4_loop<NT, 8u>(
            x_i8, x_scales, w_units, cf_exp, tok_w, trw, trw_ch,
            rt, nkb, k_dim, m_cnt, lane, c, h, acc);

        const float4 rs_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_abs + h * 8u));
        const float4 rs_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_abs + h * 8u + 4u));
        const uint64_t out_stride = static_cast<uint64_t>(inter_dim) << 1;

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tile_base = j * 16u;
            if (tile_base + c < m_cnt) {
                const int32_t out_slot = grp_out_slots[gbase + tile_base + c];
                uint16_t* dst = out_gu_bf16 + static_cast<uint64_t>(out_slot) * out_stride + row_abs + h * 8u;
                const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][0] * rs_lo.x))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][1] * rs_lo.y)) << 16);
                const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][2] * rs_lo.z))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][3] * rs_lo.w)) << 16);
                const uint32_t p2 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][4] * rs_hi.x))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][5] * rs_hi.y)) << 16);
                const uint32_t p3 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][6] * rs_hi.z))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][7] * rs_hi.w)) << 16);
                *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path for single plane (gate or up).
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = is_single ? v[0] : ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const uint32_t q = ferrite_w65_red16_row(lane);
        const float rs = ferrite_w65_ldg(rs_exp + row_abs + q);
        const int32_t out_slot = (m == 0u) ? slot0 : slot1;
        out_gu_bf16[static_cast<uint64_t>(out_slot) * (2ull * inter_dim) + row_abs + q] =
            ferrite_f32_to_bf16(o * rs);
    }
}

// 13-arg ABI match with `ferrite_w83_moe_dotrun_gu_m128`; writes `[n_slots, 2*inter_dim]` bf16.
// Launch geometry:
//   grid  = (2 * ((inter_dim + 63) / 64), max_groups_m128, 1)  (= (16, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w84_moe_dotrun_gu_m128_split_bf16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_gu_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w84_gu_split_bf16_body<8u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_gu_bf16, k_dim, inter_dim, exp_stride_bytes);
}

// 13-arg ABI match with `ferrite_w82_moe_dotrun_gu_m64`; writes `[n_slots, 2*inter_dim]` bf16.
// Launch geometry:
//   grid  = (2 * ((inter_dim + 63) / 64), max_groups_m64, 1)  (= (16, max_groups_m64, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w84_moe_dotrun_gu_m64_split_bf16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_gu_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w84_gu_split_bf16_body<4u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_gu_bf16, k_dim, inter_dim, exp_stride_bytes);
}

// Replaces `ferrite_moe_mid_fwht128_quant_i8` when split bf16 gate_up is used.
// Matches `ferrite_moe_mid_fwht128_quant_i8` wave layout (4 waves = 512 cols,
// zero loop overhead) + fast `__builtin_amdgcn_rcpf` SiLU (~20 VGPRs).
// Launch geometry:
//   grid  = (n_slots, 1, 1)
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8(
    const uint16_t* __restrict__ gu_bf16,    // [n_slots, 2 * inter_dim]
    int8_t* __restrict__ out_i8,             // [n_slots, inter_dim] rotated i8
    float* __restrict__ out_scales,          // [n_slots, inter_dim / 128]
    uint32_t inter_dim
) {
    const uint32_t slot = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = wave * 128u + lane * 4u;
    if (col >= inter_dim) return;

    const uint64_t slot_gu_off = static_cast<uint64_t>(slot) * (static_cast<uint64_t>(inter_dim) << 1);
    const uint2 gv = ferrite_w65_ldg(reinterpret_cast<const uint2*>(gu_bf16 + slot_gu_off + col));
    const uint2 uv = ferrite_w65_ldg(reinterpret_cast<const uint2*>(gu_bf16 + slot_gu_off + inter_dim + col));

    auto silu_mul = [](uint16_t g_raw, uint16_t u_raw) -> float {
        const float g = ferrite_bf16_to_f32(g_raw);
        const float u = ferrite_bf16_to_f32(u_raw);
        return (g * __builtin_amdgcn_rcpf(1.0f + __expf(-g))) * u;
    };

    const float v0 = silu_mul(static_cast<uint16_t>(gv.x & 0xFFFFu), static_cast<uint16_t>(uv.x & 0xFFFFu));
    const float v1 = silu_mul(static_cast<uint16_t>(gv.x >> 16),     static_cast<uint16_t>(uv.x >> 16));
    const float v2 = silu_mul(static_cast<uint16_t>(gv.y & 0xFFFFu), static_cast<uint16_t>(uv.y & 0xFFFFu));
    const float v3 = silu_mul(static_cast<uint16_t>(gv.y >> 16),     static_cast<uint16_t>(uv.y >> 16));

    int8_t* o_row = out_i8 + static_cast<uint64_t>(slot) * inter_dim + col;
    float* o_scale = out_scales + static_cast<uint64_t>(slot) * (inter_dim >> 7) + wave;
    ferrite_w66_fwht_quant_store_wave(v0, v1, v2, v3, lane, o_row, o_scale);
}

template <uint32_t NT>
__device__ __forceinline__ void ferrite_w84_dn_atomic_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_combined_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    constexpr uint32_t M_GRP = NT * 16u;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct DnAtomicShared {
        uint8_t tr[4u * 16u * 128u];
        int32_t slot[4u * M_GRP];
    };
    __shared__ __attribute__((aligned(16))) DnAtomicShared u_lds;
    const uint32_t gbase = group * M_GRP;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const slot_w = u_lds.slot + wave * M_GRP;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    slot_w[tile_base + c] = grp_in_slots[gbase + idx];
                }
            }
        }
        ferrite_w82_wave_lds_sync();

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));

        ferrite_f32v acc[NT];
        ferrite_w84_wmma_trellis_u4_loop<NT, 16u>(
            mid_i8, mid_scales, w_units, cf_exp, slot_w, trw, trw_ch,
            rt, nkb, inter_dim, m_cnt, lane, c, h, acc);

        const float4 rsq_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u));
        const float4 rsq_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u + 4u));

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tile_base = j * 16u;
            if (tile_base + c < m_cnt) {
                const int32_t tok = grp_tok_ids[gbase + tile_base + c];
                const float w = grp_weights[gbase + tile_base + c];
                float* dst = out_combined_f32 + static_cast<uint64_t>(tok) * hidden_dim + row0 + h * 8u;
                atomicAdd(dst + 0u, acc[j][0] * (rsq_lo.x * w));
                atomicAdd(dst + 1u, acc[j][1] * (rsq_lo.y * w));
                atomicAdd(dst + 2u, acc[j][2] * (rsq_lo.z * w));
                atomicAdd(dst + 3u, acc[j][3] * (rsq_lo.w * w));
                atomicAdd(dst + 4u, acc[j][4] * (rsq_hi.x * w));
                atomicAdd(dst + 5u, acc[j][5] * (rsq_hi.y * w));
                atomicAdd(dst + 6u, acc[j][6] * (rsq_hi.z * w));
                atomicAdd(dst + 7u, acc[j][7] * (rsq_hi.w * w));
            }
        }
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path with direct atomicAdd into [n_tokens, hidden_dim].
    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = is_single ? v[0] : ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const int32_t tok = (m == 0u) ? tok0 : tok1;
        const float w = (m == 0u) ? w0 : w1;
        atomicAdd(&out_combined_f32[static_cast<uint64_t>(tok) * hidden_dim + row0 + q],
                  o * rsq * w);
    }
}

// 14-arg ABI match with `ferrite_w83_moe_dotrun_dn_m128`; atomicAdds into `[n_tokens, hidden_dim]` f32.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m128, 1)  (= (32, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w84_moe_dotrun_dn_m128_atomic(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_combined_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w84_dn_atomic_body<8u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_combined_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// 14-arg ABI match with `ferrite_w82_moe_dotrun_dn_m64`; atomicAdds into `[n_tokens, hidden_dim]` f32.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m64, 1)  (= (32, max_groups_m64, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w84_moe_dotrun_dn_m64_atomic(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_combined_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w84_dn_atomic_body<4u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_combined_f32, hidden_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 85 — Zero-Atomic BF16-Slot MoE Down-Projection (Coalesced uint4)
//
// Writes `[n_slots, hidden_dim]` bf16 (`grp_in_slots` == `out_slot = tok * top_k + k`)
// with zero atomics:
//   - WMMA path (`m_cnt >= 3`): packs 8 contiguous output columns (`acc[j][0..7]`)
//     for token `c = lane & 15` into a single `uint4` (`global_store_b128`), half
//     the bytes of `float4` (`32 MiB` @ T=1024, `64 MiB` @ T=2048).
//   - `m_cnt <= 2` dot-run path: writes `ferrite_f32_to_bf16(o * rsq * w)` per slot.
// ============================================================================

template <uint32_t NT, bool NONTEMPORAL_OUT = false>
__device__ __forceinline__ void ferrite_w85_dn_bf16_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    constexpr uint32_t M_GRP = NT * 16u;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct DnBf16Shared {
        uint8_t tr[4u * 16u * 128u];
        int32_t slot[4u * M_GRP];
    };
    __shared__ __attribute__((aligned(16))) DnBf16Shared u_lds;
    const uint32_t gbase = group * M_GRP;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const slot_w = u_lds.slot + wave * M_GRP;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    slot_w[tile_base + c] = grp_in_slots[gbase + idx];
                }
            }
        }
        ferrite_w82_wave_lds_sync();

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));

        ferrite_f32v acc[NT];
        ferrite_w84_wmma_trellis_u4_loop<NT, 16u>(
            mid_i8, mid_scales, w_units, cf_exp, slot_w, trw, trw_ch,
            rt, nkb, inter_dim, m_cnt, lane, c, h, acc);

        const float4 rsq_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u));
        const float4 rsq_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u + 4u));

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tile_base = j * 16u;
            if (tile_base + c < m_cnt) {
                const int32_t out_slot = slot_w[tile_base + c];
                const float w = grp_weights[gbase + tile_base + c];
                uint16_t* dst = out_slot_bf16 + static_cast<uint64_t>(out_slot) * hidden_dim + row0 + h * 8u;
                const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][0] * (rsq_lo.x * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][1] * (rsq_lo.y * w))) << 16);
                const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][2] * (rsq_lo.z * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][3] * (rsq_lo.w * w))) << 16);
                const uint32_t p2 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][4] * (rsq_hi.x * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][5] * (rsq_hi.y * w))) << 16);
                const uint32_t p3 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][6] * (rsq_hi.z * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][7] * (rsq_hi.w * w))) << 16);
                if constexpr (NONTEMPORAL_OUT) {
                    const ferrite_w38_u4v nt_v = { p0, p1, p2, p3 };
                    __builtin_nontemporal_store(nt_v, reinterpret_cast<ferrite_w38_u4v*>(dst));
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path writing [n_slots, hidden_dim] bf16.
    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = is_single ? v[0] : ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const int32_t out_slot = (m == 0u) ? slot0 : slot1;
        const float w = (m == 0u) ? w0 : w1;
        uint16_t* const dst_s =
            &out_slot_bf16[static_cast<uint64_t>(out_slot) * hidden_dim + row0 + q];
        const uint16_t bf_val = ferrite_f32_to_bf16(o * rsq * w);
        if constexpr (NONTEMPORAL_OUT) {
            __builtin_nontemporal_store(bf_val, dst_s);
        } else {
            *dst_s = bf_val;
        }
    }
}

// 13-arg zero-atomic MoE down-projection (M=128) writing `[n_slots, hidden_dim]` bf16.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m128, 1)  (= (32, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w85_moe_dotrun_dn_m128_bf16(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w85_dn_bf16_body<8u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}

// 13-arg zero-atomic MoE down-projection (M=64) writing `[n_slots, hidden_dim]` bf16.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m64, 1)  (= (32, max_groups_m64, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w85_moe_dotrun_dn_m64_bf16(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w85_dn_bf16_body<4u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 88 — MoE MALL-Friendly Streaming & 120-VGPR Cliff Kernels
//
// 1. `ferrite_w88_moe_dotrun_gu_m128_split_bf16`:
//    Same exact signature & launch geometry as `ferrite_w84_moe_dotrun_gu_m128_split_bf16`,
//    crossing gfx1201's 120-VGPR occupancy cliff (124 -> <=120 VGPRs, +25%
//    occupancy: 8 -> 10 waves/SIMD) with 0 B priv, 0 spills, 12 KiB LDS:
//    - Hoists `x_scales` cleanly out of the `j=0..7` WMMA tile loop into LDS
//      (`xsc_w`), removing 64-bit address math and `fb` live range inside `j`.
//    - Replaces live-across-WMMA `FerriteW65Raw cur` (12 VGPRs) with zero-VGPR
//      SMEM->L2/MALL `ferrite_s_prefetch_const<8u>` during `j=0..7`.
// 2. `ferrite_w88_moe_dotrun_dn_m128_bf16_nt`:
//    Same exact signature & math as `ferrite_w85_moe_dotrun_dn_m128_bf16`, writing
//    `out_slot_bf16` via `__builtin_nontemporal_store` (`TH_STORE_NT`) so
//    64 MiB `moe_slot_bf16` at T=2048 never pollutes L2/MALL.
// 3. `ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic`:
//    Native gfx1201 packed-BF16 hardware atomic (`global_atomic_pk_add_bf16`,
//    single instruction, no CAS loop) into `[n_tokens, hidden_dim]` bf16.
// ============================================================================

template <uint32_t NT, uint32_t RUN_TILES>
__device__ __forceinline__ void ferrite_w88_wmma_trellis_u4_loop(
    const int8_t* __restrict__ x_src,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    const int32_t* __restrict__ id_w,
    uint8_t* __restrict__ trw,
    const uint8_t* __restrict__ trw_ch,
    float* __restrict__ xsc_w,
    uint32_t rt,
    uint32_t nkb,
    uint32_t x_stride,
    uint32_t m_cnt,
    uint32_t lane,
    uint32_t c,
    uint32_t h,
    ferrite_f32v (&acc)[NT]
) {
    #pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        acc[j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    if (nkb == 0u) return;

    const uint32_t lane_u = lane * 32u;
    const uint32_t rp = (rt % RUN_TILES == 0u) ? (rt + RUN_TILES - 1u) : (rt - 1u);

    auto bload_half_tk = [&](uint32_t tk, uint32_t kb, uint32_t ks_off, ferrite_i2v (&b)[4]) {
        const int8_t* x_c = x_src + static_cast<uint64_t>(tk) * x_stride + kb * 128u + h * 8u + ks_off * 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            b[ks] = ferrite_w65_ldg(reinterpret_cast<const ferrite_i2v*>(x_c + ks * 16u));
        }
    };
    auto bload_half = [&](uint32_t tile_idx, uint32_t kb, uint32_t ks_off, ferrite_i2v (&b)[4]) {
        uint32_t tk = static_cast<uint32_t>(id_w[tile_idx * 16u + c]);
        asm volatile("" : "+v"(tk));
        bload_half_tk(tk, kb, ks_off, b);
    };

    ferrite_i2v bq_lo[4];
    ferrite_i2v bq_hi[4];
    bload_half(0u, 0u, 0u, bq_lo);

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        {
            const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, RUN_TILES, lane_u);
            if (h == 0u) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                #pragma unroll 1
                for (uint32_t j = 0u; j < NT; ++j) {
                    if (j * 16u < m_cnt) {
                        const uint32_t tk = static_cast<uint32_t>(id_w[j * 16u + c]);
                        xsc_w[j * 16u + c] = fb * ferrite_w65_ldg(
                            x_scales + static_cast<uint64_t>(tk) * nkb + kb);
                    }
                }
            }
            ferrite_w82_decode_to_lds_swz(cur, lane, trw);
            ferrite_w82_wave_lds_sync();
        }
        if (kb + 1u < nkb) {
            ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rt) * nkb + kb + 1u) * 1024ull);
            ferrite_s_prefetch_const<8u>(w_units + (static_cast<uint64_t>(rp) * nkb + kb + 1u) * 1024ull);
        }

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            if (j * 16u < m_cnt) {
                uint32_t tk = static_cast<uint32_t>(id_w[j * 16u + c]);
                uint32_t swz_k = (c & 7u) << 4;
                asm volatile("" : "+v"(tk), "+v"(swz_k));
                bload_half_tk(tk, kb, 4u, bq_hi);

                ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw_ch + ((ks * 16u) ^ swz_k));
                    raw = ferrite_gx_i8_step(a_frag, bq_lo[ks], raw);
                }

                if (j + 1u < NT && (j + 1u) * 16u < m_cnt) {
                    bload_half(j + 1u, kb, 0u, bq_lo);
                } else if (kb + 1u < nkb) {
                    bload_half(0u, kb + 1u, 0u, bq_lo);
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                        trw_ch + (((4u + ks) * 16u) ^ swz_k));
                    raw = ferrite_gx_i8_step(a_frag, bq_hi[ks], raw);
                }

                const float xsc_fb = xsc_w[j * 16u + c];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    acc[j][k] = __builtin_fmaf(static_cast<float>(raw[k]), xsc_fb, acc[j][k]);
                }
                asm volatile(""
                    : "+v"(acc[j][0]), "+v"(acc[j][1]), "+v"(acc[j][2]), "+v"(acc[j][3]),
                      "+v"(acc[j][4]), "+v"(acc[j][5]), "+v"(acc[j][6]), "+v"(acc[j][7]));
            }
        }

        if (kb + 1u < nkb) {
            ferrite_w82_wave_lds_sync();
        }
    }
}

template <uint32_t NT>
__device__ __forceinline__ void ferrite_w88_gu_split_bf16_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_gu_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    constexpr uint32_t M_GRP = NT * 16u;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);

    const uint32_t half_grid = (inter_dim + 63u) >> 6;
    const bool is_up = (blockIdx.x >= half_grid);
    const uint32_t blk_in_half = is_up ? (blockIdx.x - half_grid) : blockIdx.x;
    const uint32_t rt_local = blk_in_half * 4u + wave;
    const uint32_t row_local = rt_local * 16u;
    if (row_local >= inter_dim) return;

    const uint32_t rt = is_up ? (rt_local + (inter_dim >> 4)) : rt_local;
    const uint32_t row_abs = is_up ? (row_local + inter_dim) : row_local;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct GuSplitSharedW88 {
        uint8_t tr[4u * 16u * 128u];
        int32_t tok[4u * M_GRP];
        float xsc[4u * M_GRP];
    };
    __shared__ __attribute__((aligned(16))) GuSplitSharedW88 u_lds;
    const uint32_t gbase = group * M_GRP;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        if (nkb > 0u) {
            const uint32_t rp = (rt % 8u == 0u) ? (rt + 7u) : (rt - 1u);
            ferrite_s_prefetch_const<8u>(w_units + static_cast<uint64_t>(rt) * nkb * 1024ull);
            ferrite_s_prefetch_const<8u>(w_units + static_cast<uint64_t>(rp) * nkb * 1024ull);
        }

        int32_t* const tok_w = u_lds.tok + wave * M_GRP;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    tok_w[tile_base + c] = grp_tok_ids[gbase + idx];
                }
            }
        }
        ferrite_w82_wave_lds_sync();

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));
        float* const xsc_w = u_lds.xsc + wave * M_GRP;

        ferrite_f32v acc[NT];
        ferrite_w88_wmma_trellis_u4_loop<NT, 8u>(
            x_i8, x_scales, w_units, cf_exp, tok_w, trw, trw_ch, xsc_w,
            rt, nkb, k_dim, m_cnt, lane, c, h, acc);

        const float4 rs_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_abs + h * 8u));
        const float4 rs_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row_abs + h * 8u + 4u));
        const uint64_t out_stride = static_cast<uint64_t>(inter_dim) << 1;

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tile_base = j * 16u;
            if (tile_base + c < m_cnt) {
                const int32_t out_slot = grp_out_slots[gbase + tile_base + c];
                uint16_t* dst = out_gu_bf16 + static_cast<uint64_t>(out_slot) * out_stride + row_abs + h * 8u;
                const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][0] * rs_lo.x))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][1] * rs_lo.y)) << 16);
                const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][2] * rs_lo.z))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][3] * rs_lo.w)) << 16);
                const uint32_t p2 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][4] * rs_hi.x))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][5] * rs_hi.y)) << 16);
                const uint32_t p3 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][6] * rs_hi.z))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][7] * rs_hi.w)) << 16);
                *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path for single plane (gate or up).
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 8u, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 8u, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = is_single ? v[0] : ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const uint32_t q = ferrite_w65_red16_row(lane);
        const float rs = ferrite_w65_ldg(rs_exp + row_abs + q);
        const int32_t out_slot = (m == 0u) ? slot0 : slot1;
        out_gu_bf16[static_cast<uint64_t>(out_slot) * (2ull * inter_dim) + row_abs + q] =
            ferrite_f32_to_bf16(o * rs);
    }
}

// 13-arg ABI match with `ferrite_w84_moe_dotrun_gu_m128_split_bf16`; writes `[n_slots, 2*inter_dim]` bf16.
// Launch geometry:
//   grid  = (2 * ((inter_dim + 63) / 64), max_groups_m128, 1)  (= (16, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void ferrite_w88_moe_dotrun_gu_m128_split_bf16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_gu_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w88_gu_split_bf16_body<8u>(
        x_i8, x_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        out_gu_bf16, k_dim, inter_dim, exp_stride_bytes);
}

// 13-arg zero-atomic MoE down-projection (M=128) writing `[n_slots, hidden_dim]` bf16
// via non-temporal stores (`TH_STORE_NT`) so 64 MiB `moe_slot_bf16` never pollutes MALL.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m128, 1)  (= (32, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w88_moe_dotrun_dn_m128_bf16_nt(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_slot_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w85_dn_bf16_body<8u, true>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_weights,
        out_slot_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}

typedef __bf16 ferrite_w88_v2bf16 __attribute__((ext_vector_type(2)));

template <uint32_t NT>
__device__ __forceinline__ void ferrite_w88_dn_pk_bf16_atomic_body(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_combined_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    constexpr uint32_t M_GRP = NT * 16u;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    struct DnPkBf16Shared {
        uint8_t tr[4u * 16u * 128u];
        int32_t slot[4u * M_GRP];
    };
    __shared__ __attribute__((aligned(16))) DnPkBf16Shared u_lds;
    const uint32_t gbase = group * M_GRP;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t m_last = m_cnt - 1u;

        int32_t* const slot_w = u_lds.slot + wave * M_GRP;
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
                const uint32_t tile_base = j * 16u;
                if (m_cnt > tile_base) {
                    const uint32_t idx = (tile_base + c < m_cnt) ? (tile_base + c) : m_last;
                    slot_w[tile_base + c] = grp_in_slots[gbase + idx];
                }
            }
        }
        ferrite_w82_wave_lds_sync();

        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
        uint8_t* const trw_ch = trw + c * 128u + ((h * 8u) ^ (c & 8u));

        ferrite_f32v acc[NT];
        ferrite_w84_wmma_trellis_u4_loop<NT, 16u>(
            mid_i8, mid_scales, w_units, cf_exp, slot_w, trw, trw_ch,
            rt, nkb, inter_dim, m_cnt, lane, c, h, acc);

        const float4 rsq_lo = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u));
        const float4 rsq_hi = ferrite_w65_ldg(reinterpret_cast<const float4*>(rs_exp + row0 + h * 8u + 4u));

        #pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t tile_base = j * 16u;
            if (tile_base + c < m_cnt) {
                const int32_t tok = grp_tok_ids[gbase + tile_base + c];
                const float w = grp_weights[gbase + tile_base + c];
                uint16_t* dst = out_combined_bf16 + static_cast<uint64_t>(tok) * hidden_dim + row0 + h * 8u;
                const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][0] * (rsq_lo.x * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][1] * (rsq_lo.y * w))) << 16);
                const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][2] * (rsq_lo.z * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][3] * (rsq_lo.w * w))) << 16);
                const uint32_t p2 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][4] * (rsq_hi.x * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][5] * (rsq_hi.y * w))) << 16);
                const uint32_t p3 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][6] * (rsq_hi.z * w)))
                                  | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[j][7] * (rsq_hi.w * w))) << 16);
                __builtin_amdgcn_global_atomic_fadd_v2bf16(
                    reinterpret_cast<ferrite_w88_v2bf16*>(dst + 0u), __builtin_bit_cast(ferrite_w88_v2bf16, p0));
                __builtin_amdgcn_global_atomic_fadd_v2bf16(
                    reinterpret_cast<ferrite_w88_v2bf16*>(dst + 2u), __builtin_bit_cast(ferrite_w88_v2bf16, p1));
                __builtin_amdgcn_global_atomic_fadd_v2bf16(
                    reinterpret_cast<ferrite_w88_v2bf16*>(dst + 4u), __builtin_bit_cast(ferrite_w88_v2bf16, p2));
                __builtin_amdgcn_global_atomic_fadd_v2bf16(
                    reinterpret_cast<ferrite_w88_v2bf16*>(dst + 6u), __builtin_bit_cast(ferrite_w88_v2bf16, p3));
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        return;
    }

    // m_cnt in {1, 2}: KW=1 dot-run fast path with packed-BF16 hardware atomic.
    const uint32_t q = ferrite_w65_red16_row(lane);
    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = gbase;
    const uint32_t i1 = gbase + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;
    float v[2];
    if (is_single) {
        ferrite_w69b_dot_run<1u, 1u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    } else {
        ferrite_w69b_dot_run<1u, 2u, 16u, true, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, x0, x1, xs0, xs1, v);
    }
    const float o = is_single ? v[0] : ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    const int32_t tok = (m == 0u) ? tok0 : tok1;
    const float w = (m == 0u) ? w0 : w1;
    const float val = o * rsq * w;
    const float partner_val = __shfl_xor(val, 8, 32);
    if (m < m_cnt && (q & 1u) == 0u) {
        const uint32_t packed = static_cast<uint32_t>(ferrite_f32_to_bf16(val))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(partner_val)) << 16);
        __builtin_amdgcn_global_atomic_fadd_v2bf16(
            reinterpret_cast<ferrite_w88_v2bf16*>(
                &out_combined_bf16[static_cast<uint64_t>(tok) * hidden_dim + row0 + q]),
            __builtin_bit_cast(ferrite_w88_v2bf16, packed));
    }
}

// 14-arg ABI match with `ferrite_w84_moe_dotrun_dn_m128_atomic`; packed-BF16 atomicAdds
// (`global_atomic_pk_add_bf16`) into pre-zeroed `[n_tokens, hidden_dim]` bf16.
// Launch geometry:
//   grid  = ((hidden_dim + 63) / 64, max_groups_m128, 1)  (= (32, max_groups_m128, 1))
//   block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    uint16_t* __restrict__ out_combined_bf16,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    ferrite_w88_dn_pk_bf16_atomic_body<8u>(
        mid_i8, mid_scales, codes, row_scales, colf,
        grp_exp_ids, grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        out_combined_bf16, hidden_dim, inter_dim, exp_stride_bytes);
}

// ============================================================================
// Wave 92 — Double-buffered cur/nxt unit-prefetch dot_run & low-VGPR/low-LDS
// persistent MoE tail for T <= 16 (`ferrite_w92_pk_moe_u4_lowt`).
// ============================================================================

// Shared double-buffered cur/nxt dot_run helper:
//   - NR_STATIC == 1 or 2: compile-time fixed row count (gate_up / down)
//   - NR_STATIC == 0: runtime-uniform `two_rows` (persistent pk_moe)
//   - SEED_OUT / SEED_IN: overlaps `rt_next`'s first unit + x load behind the
//     final iteration of `rt` (used in gate_up to hide rt_u's cold latency).
template <
    uint32_t KW,
    uint32_t NR_STATIC,
    uint32_t RUN_TILES,
    bool ROT,
    bool X_LDS,
    bool SEED_OUT = false,
    bool SEED_IN = false
>
__device__ __forceinline__ void ferrite_w92_dot_run(
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ cf_exp,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    bool two_rows,
    const int8_t* x0,
    const int8_t* x1,
    const float* xs0,
    const float* xs1,
    uint32_t rt_next,
    FerriteW65Raw& seed_w,
    uint32_t& seed_x0,
    uint32_t& seed_x1,
    float (&out_v)[2]
) {
    const bool active2 = (NR_STATIC == 2u) || (NR_STATIC == 0u && two_rows);

    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t lane_u = lane * 32u;
    const uint32_t lane_x = lane * 4u;
    const uint32_t rot = ROT ? (rt % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (!ROT) return k;
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    auto load_x_pair = [&](uint32_t kb_idx, uint32_t& out0, uint32_t& out1) {
        if constexpr (X_LDS) {
            out0 = *reinterpret_cast<const uint32_t*>(x0 + kb_idx * 128u + lane_x);
            if (active2) {
                out1 = *reinterpret_cast<const uint32_t*>(x1 + kb_idx * 128u + lane_x);
            }
        } else {
            const int8_t* x0_b = ferrite_w65_uniform(x0 + kb_idx * 128u);
            out0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0_b + lane_x));
            if (active2) {
                const int8_t* x1_b = ferrite_w65_uniform(x1 + kb_idx * 128u);
                out1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1_b + lane_x));
            }
        }
    };

    FerriteW65Raw cur{};
    FerriteW65Raw nxt{};
    uint32_t xc0 = 0u;
    uint32_t xc1 = 0u;
    if constexpr (SEED_IN) {
        cur = seed_w;
        xc0 = seed_x0;
        if (active2) xc1 = seed_x1;
    } else if (kph < nkb) {
        const uint32_t k0 = kx(kph);
        cur = ferrite_w69b_fetch_unit(w_units, rt, k0, nkb, RUN_TILES, lane_u);
        load_x_pair(k0, xc0, xc1);
    }

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        uint32_t xn0 = 0u;
        uint32_t xn1 = 0u;
        if (kq + KW < nkb) {
            const uint32_t kn = kx(kq + KW);
            nxt = ferrite_w69b_fetch_unit(w_units, rt, kn, nkb, RUN_TILES, lane_u);
            load_x_pair(kn, xn0, xn1);
        } else if constexpr (SEED_OUT) {
            if (kph < nkb) {
                const uint32_t rot_n = ROT ? (rt_next % nkb) : 0u;
                const uint32_t r_n = kph + rot_n;
                const uint32_t k_seed = (ROT && r_n >= nkb) ? (r_n - nkb) : (ROT ? r_n : kph);
                nxt = ferrite_w69b_fetch_unit(w_units, rt_next, k_seed, nkb, RUN_TILES, lane_u);
                load_x_pair(k_seed, xn0, xn1);
            }
        }

        const float xs0_val = X_LDS ? xs0[kb] : ferrite_w65_ldg(xs0 + kb);
        const float xs1_val = active2 ? (X_LDS ? xs1[kb] : ferrite_w65_ldg(xs1 + kb)) : 0.0f;
        const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
        const float s0 = fb * xs0_val;
        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        float s1 = 0.0f;
        int b0_1 = 0;
        if (active2) {
            s1 = fb * xs1_val;
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            auto step_e = [&](uint32_t e, uint32_t x0_e, uint32_t x1_e) {
                const uint32_t h = (__umul24(ferrite_w69b_state(cur, q, e), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
                d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x0_e), d0, false);
                if (active2) {
                    d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x1_e), d1, false);
                }
            };

            step_e(0u, __builtin_amdgcn_perm(0u, xc0, 0x00000000u),
                   active2 ? __builtin_amdgcn_perm(0u, xc1, 0x00000000u) : 0u);
            step_e(1u, __builtin_amdgcn_perm(0u, xc0, 0x01010101u),
                   active2 ? __builtin_amdgcn_perm(0u, xc1, 0x01010101u) : 0u);
            step_e(2u, __builtin_amdgcn_perm(0u, xc0, 0x02020202u),
                   active2 ? __builtin_amdgcn_perm(0u, xc1, 0x02020202u) : 0u);
            step_e(3u, __builtin_amdgcn_perm(0u, xc0, 0x03030303u),
                   active2 ? __builtin_amdgcn_perm(0u, xc1, 0x03030303u) : 0u);

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if (active2) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if (active2) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if (active2) fsum1 = 0.0f;
            nflush = 0u;
        }

        cur = nxt;
        xc0 = xn0;
        if (active2) xc1 = xn1;
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if (active2) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if (active2) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }

    if constexpr (SEED_OUT) {
        seed_w = cur;
        seed_x0 = xc0;
        if (active2) seed_x1 = xc1;
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w92_moe_dotrun_gate_up(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t rtb = wave >> 1;
    const uint32_t kph = wave & 1u;

    const uint32_t rt_g = blockIdx.x * 2u + rtb;
    const uint32_t row_g = rt_g * 16u;
    if (m_cnt <= 2u && row_g >= inter_dim) return;
    const uint32_t rt_u = rt_g + (inter_dim >> 4);
    const uint32_t row_u = row_g + inter_dim;
    const uint32_t nkb = k_dim >> 7;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union GuShared8K {
        uint8_t tr[4u * 16u * 128u];
        float acc[2u * 2u * 16u * 16u * 2u];
        float red[2u * 2u * 32u * 2u];
    };
    __shared__ __attribute__((aligned(16))) GuShared8K u_lds;
    float* out_f32 = reinterpret_cast<float*>(out_bf16);

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t tok_c = grp_tok_ids[group * 16u + sm];
        const int8_t* x_c = x_i8 + static_cast<uint64_t>(tok_c) * k_dim;
        const float* xs_c = x_scales + static_cast<uint64_t>(tok_c) * nkb;

        ferrite_f32v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_f32v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const bool live_tile = (row_g < inter_dim);

        if (live_tile) {
            uint8_t* const trw = u_lds.tr + wave * (16u * 128u);
            for (uint32_t kb = kph; kb < nkb; kb += 2u) {
                const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
                const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);

                #pragma unroll 1
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    const uint32_t rt = (plane == 0u) ? rt_g : rt_u;
                    const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, 8u, lane * 32u);
                    ferrite_w69b_decode_to_lds_swz<true>(cur, lane, trw);
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                            x_c + kb * 128u + ks * 16u + h * 8u);
                        const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                            trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                        raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
                    }
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
                    ferrite_f32v& acc = (plane == 0u) ? acc_g : acc_u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const float sc_j = __shfl(xsc_fb, row_j, 32);
                        acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
                    }
                }
            }
        }

        __syncthreads();
        if (live_tile && kph != 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                const uint32_t idx = ((wave * 16u + row_j) * 16u + c) * 2u;
                u_lds.acc[idx + 0u] = acc_g[j];
                u_lds.acc[idx + 1u] = acc_u[j];
            }
        }
        __syncthreads();
        if (!live_tile || kph != 0u) return;

        const float rs_g = ferrite_w65_ldg(rs_exp + row_g + c);
        const float rs_u = ferrite_w65_ldg(rs_exp + row_u + c);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const uint32_t idx = (((rtb * 2u + 1u) * 16u + row_j) * 16u + c) * 2u;
                const float g = (acc_g[j] + u_lds.acc[idx + 0u]) * rs_g;
                const float u = (acc_u[j] + u_lds.acc[idx + 1u]) * rs_u;
                const float val = (g / (1.0f + __expf(-g))) * u;
                const int32_t out_slot = grp_out_slots[group * 16u + row_j];
                out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + c] = val;
            }
        }
        return;
    }

    const uint32_t q = ferrite_w65_red16_row(lane);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = group * 16u;
    const uint32_t i1 = group * 16u + (is_single ? 0u : 1u);
    const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
    const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_out_slots[i1]));

    const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
    const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
    const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb;
    const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb;

    float vg[2], vu[2];
    FerriteW65Raw seed_w{};
    uint32_t seed_x0 = 0u, seed_x1 = 0u;
    if (is_single) {
        ferrite_w92_dot_run<2u, 1u, 8u, false, false, true, false>(
            w_units, cf_exp, rt_g, kph, nkb, lane, false,
            x0, x1, xs0, xs1, rt_u, seed_w, seed_x0, seed_x1, vg);
        ferrite_w92_dot_run<2u, 1u, 8u, false, false, false, true>(
            w_units, cf_exp, rt_u, kph, nkb, lane, false,
            x0, x1, xs0, xs1, 0u, seed_w, seed_x0, seed_x1, vu);
    } else {
        ferrite_w92_dot_run<2u, 2u, 8u, false, false, true, false>(
            w_units, cf_exp, rt_g, kph, nkb, lane, true,
            x0, x1, xs0, xs1, rt_u, seed_w, seed_x0, seed_x1, vg);
        ferrite_w92_dot_run<2u, 2u, 8u, false, false, false, true>(
            w_units, cf_exp, rt_u, kph, nkb, lane, true,
            x0, x1, xs0, xs1, 0u, seed_w, seed_x0, seed_x1, vu);
    }

    const float og = ferrite_w65_pick(lane < 16u, vg[0], vg[1]);
    const float ou = ferrite_w65_pick(lane < 16u, vu[0], vu[1]);
    const uint32_t woff = wave * 32u * 2u + lane * 2u;
    u_lds.red[woff + 0u] = og;
    u_lds.red[woff + 1u] = ou;
    __syncthreads();
    if (kph == 0u) {
        const uint32_t r0 = (rtb * 2u + 0u) * 32u * 2u + lane * 2u;
        const uint32_t r1 = (rtb * 2u + 1u) * 32u * 2u + lane * 2u;
        const float sum_g = u_lds.red[r0 + 0u] + u_lds.red[r1 + 0u];
        const float sum_u = u_lds.red[r0 + 1u] + u_lds.red[r1 + 1u];
        const uint32_t m = lane >> 4;
        if (m < m_cnt) {
            const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
            const float rs_u = ferrite_w65_ldg(rs_exp + row_u + q);
            const float g = sum_g * rs_g;
            const float u = sum_u * rs_u;
            const float val = (g / (1.0f + __expf(-g))) * u;
            const int32_t out_slot = (m == 0u) ? slot0 : slot1;
            out_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w92_moe_dotrun_down(
    const int8_t* __restrict__ mid_i8,
    const float* __restrict__ mid_scales,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ row_scales,
    const float* __restrict__ colf,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_in_slots,
    const int32_t* __restrict__ grp_tok_ids,
    const float* __restrict__ grp_weights,
    float* __restrict__ out_slot_f32,
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    (void)grp_tok_ids;
    const uint32_t group = ferrite_block_y();
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);
    if (m_cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t nkb = inter_dim >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);
    const uint32_t rt = blockIdx.x * 4u + wave;
    const uint32_t row0 = rt * 16u;
    if (row0 >= hidden_dim) return;

    const uint8_t* w_units = ferrite_w65_uniform(codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes);
    const float* rs_exp = ferrite_w65_uniform(row_scales + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2));
    const float* cf_exp = (colf != nullptr)
        ? ferrite_w65_uniform(colf + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2))
        : nullptr;

    union DnShared {
        uint8_t tr[4u * 16u * 128u];
        uint32_t pad[2048u + 1280u];
    };
    __shared__ __attribute__((aligned(16))) DnShared u_lds;

    if (m_cnt >= 3u) {
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t sm = (c < m_cnt) ? c : (m_cnt - 1u);
        const int32_t in_slot_c = grp_in_slots[group * 16u + sm];
        const int8_t* x_c = mid_i8 + static_cast<uint64_t>(in_slot_c) * inter_dim;
        const float* xs_c = mid_scales + static_cast<uint64_t>(in_slot_c) * nkb;
        uint8_t* const trw = u_lds.tr + wave * (16u * 128u);

        ferrite_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const float fb = (cf_exp != nullptr) ? ferrite_w65_ldg(cf_exp + kb) : 1.0f;
            const float xsc_fb = fb * ferrite_w65_ldg(xs_c + kb);
            const FerriteW65Raw cur = ferrite_w69b_fetch_unit(w_units, rt, kb, nkb, 16u, lane * 32u);
            ferrite_w69b_decode_to_lds_swz<false>(cur, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    x_c + kb * 128u + ks * 16u + h * 8u);
                const ferrite_i2v b_frag = *reinterpret_cast<const ferrite_i2v*>(
                    trw + c * 128u + ferrite_w69b_swz_col(c, ks * 16u + h * 8u));
                raw = ferrite_gx_i8_step(a_frag, b_frag, raw);
            }
            if (kb + 1u < nkb) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                const float sc_j = __shfl(xsc_fb, row_j, 32);
                acc[j] = __builtin_fmaf(static_cast<float>(raw[j]), sc_j, acc[j]);
            }
        }
        const float rsq = ferrite_w65_ldg(rs_exp + row0 + c);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            if (row_j < m_cnt) {
                const int32_t slot = grp_in_slots[group * 16u + row_j];
                const float w = grp_weights[group * 16u + row_j];
                out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + c] =
                    acc[j] * rsq * w;
            }
        }
        return;
    }

    const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
    const bool is_single = (m_cnt == 1u);
    const uint32_t i0 = group * 16u;
    const uint32_t i1 = group * 16u + (is_single ? 0u : 1u);
    const int32_t slot0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i0]));
    const int32_t slot1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_in_slots[i1]));
    const float w0 = ferrite_readfirstlane_f32(grp_weights[i0]);
    const float w1 = ferrite_readfirstlane_f32(grp_weights[i1]);
    const int8_t* x0 = mid_i8 + static_cast<uint64_t>(slot0) * inter_dim;
    const int8_t* x1 = mid_i8 + static_cast<uint64_t>(slot1) * inter_dim;
    const float* xs0 = mid_scales + static_cast<uint64_t>(slot0) * nkb;
    const float* xs1 = mid_scales + static_cast<uint64_t>(slot1) * nkb;

    float v[2];
    FerriteW65Raw dummy_w{};
    uint32_t dummy_x0 = 0u, dummy_x1 = 0u;
    if (is_single) {
        ferrite_w92_dot_run<1u, 1u, 16u, true, false, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, false,
            x0, x1, xs0, xs1, 0u, dummy_w, dummy_x0, dummy_x1, v);
    } else {
        ferrite_w92_dot_run<1u, 2u, 16u, true, false, false, false>(
            w_units, cf_exp, rt, 0u, nkb, lane, true,
            x0, x1, xs0, xs1, 0u, dummy_w, dummy_x0, dummy_x1, v);
    }
    const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
    const uint32_t m = lane >> 4;
    if (m < m_cnt) {
        const int32_t slot = (m == 0u) ? slot0 : slot1;
        const float w = (m == 0u) ? w0 : w1;
        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
    }
}

template <
    uint32_t KW,
    uint32_t RUN_TILES,
    bool ROT,
    bool X_LDS
>
__device__ __forceinline__ void ferrite_w92_pk_dot_run(
    const uint8_t* __restrict__ w_units,
    uint32_t rt,
    uint32_t kph,
    uint32_t nkb,
    uint32_t lane,
    bool two_rows,
    const int8_t* x0,
    const int8_t* x1,
    const float* xs0,
    const float* xs1,
    float (&out_v)[2]
) {
    ferrite_w65_f16v acc0{};
    ferrite_w65_f16v acc1{};
    float fsum0 = 0.0f;
    float fsum1 = 0.0f;
    uint32_t nflush = 0u;

    const uint32_t lane_u = lane * 32u;
    const uint32_t lane_x = lane * 4u;
    const uint32_t rot = ROT ? (rt % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (!ROT) return k;
        const uint32_t r = k + rot;
        return r >= nkb ? (r - nkb) : r;
    };

    auto load_x_pair = [&](uint32_t kb_idx, uint32_t& out0, uint32_t& out1) {
        if constexpr (X_LDS) {
            out0 = *reinterpret_cast<const uint32_t*>(x0 + kb_idx * 128u + lane_x);
            if (two_rows) {
                out1 = *reinterpret_cast<const uint32_t*>(x1 + kb_idx * 128u + lane_x);
            }
        } else {
            out0 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x0 + kb_idx * 128u + lane_x));
            if (two_rows) {
                out1 = ferrite_w65_ldg(reinterpret_cast<const uint32_t*>(x1 + kb_idx * 128u + lane_x));
            }
        }
    };

    using GPtr8 = const __attribute__((address_space(1))) uint8_t*;
    using GPtr32 = const __attribute__((address_space(1))) uint32_t*;
    using GPtrU4 = const __attribute__((address_space(1))) uint4*;

    FerriteW65Raw cur{};
    uint4 nxt_v0{};
    uint32_t xc0 = 0u;
    uint32_t xc1 = 0u;
    if (kph < nkb) {
        const uint32_t k0 = kx(kph);
        const uint8_t* u0 = ferrite_w65_uniform(w_units + (static_cast<uint64_t>(rt) * nkb + k0) * 1024ull);
        nxt_v0 = *reinterpret_cast<GPtrU4>((GPtr8)u0 + lane_u);
        load_x_pair(k0, xc0, xc1);
    }

    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        const uint32_t kb = kx(kq);
        {
            const uint8_t* u_base = ferrite_w65_uniform(w_units + (static_cast<uint64_t>(rt) * nkb + kb) * 1024ull);
            const uint4 v1 = *reinterpret_cast<GPtrU4>((GPtr8)u_base + lane_u + 16u);
            cur.d[0] = nxt_v0.x; cur.d[1] = nxt_v0.y; cur.d[2] = nxt_v0.z; cur.d[3] = nxt_v0.w;
            cur.d[4] = v1.x;     cur.d[5] = v1.y;     cur.d[6] = v1.z;     cur.d[7] = v1.w;
            const uint32_t rp = (rt % RUN_TILES == 0u) ? (rt + RUN_TILES - 1u) : (rt - 1u);
            const uint8_t* up_base = ferrite_w65_uniform(w_units + (static_cast<uint64_t>(rp) * nkb + kb) * 1024ull);
            GPtr32 up = reinterpret_cast<GPtr32>((GPtr8)up_base + lane_u);
            cur.p[0] = up[0]; cur.p[1] = up[2]; cur.p[2] = up[4]; cur.p[3] = up[6];
        }
        uint32_t xn0 = 0u;
        uint32_t xn1 = 0u;
        if (kq + KW < nkb) {
            const uint32_t kn = kx(kq + KW);
            const uint8_t* un_base = ferrite_w65_uniform(w_units + (static_cast<uint64_t>(rt) * nkb + kn) * 1024ull);
            ferrite_s_prefetch_const<8u>(un_base);
            nxt_v0 = *reinterpret_cast<GPtrU4>((GPtr8)un_base + lane_u);
            load_x_pair(kn, xn0, xn1);
        }

        const float s0 = X_LDS ? xs0[kb] : ferrite_w65_ldg(xs0 + kb);
        fsum0 += s0;
        const int b0_0 = 0x4B400000
            - __builtin_amdgcn_sudot4(true, static_cast<int>(xc0), false, 0x7E7E7E7E, 0, false);

        float s1 = 0.0f;
        int b0_1 = 0;
        if (two_rows) {
            s1 = X_LDS ? xs1[kb] : ferrite_w65_ldg(xs1 + kb);
            fsum1 += s1;
            b0_1 = 0x4B400000
                - __builtin_amdgcn_sudot4(true, static_cast<int>(xc1), false, 0x7E7E7E7E, 0, false);
        }

        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            int d0 = b0_0;
            int d1 = b0_1;

            auto step_e = [&](uint32_t e, uint32_t x0_e, uint32_t x1_e) {
                const uint32_t h = (__umul24(ferrite_w69b_state(cur, q, e), FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
                d0 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x0_e), d0, false);
                if (two_rows) {
                    d1 = __builtin_amdgcn_sudot4(false, static_cast<int>(h), true, static_cast<int>(x1_e), d1, false);
                }
            };

            step_e(0u, __builtin_amdgcn_perm(0u, xc0, 0x00000000u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x00000000u) : 0u);
            step_e(1u, __builtin_amdgcn_perm(0u, xc0, 0x01010101u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x01010101u) : 0u);
            step_e(2u, __builtin_amdgcn_perm(0u, xc0, 0x02020202u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x02020202u) : 0u);
            step_e(3u, __builtin_amdgcn_perm(0u, xc0, 0x03030303u),
                   two_rows ? __builtin_amdgcn_perm(0u, xc1, 0x03030303u) : 0u);

            acc0[15u - q] = __builtin_fmaf(__int_as_float(d0), s0, acc0[15u - q]);
            if (two_rows) {
                acc1[15u - q] = __builtin_fmaf(__int_as_float(d1), s1, acc1[15u - q]);
            }
        }

        if (++nflush == 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
                if (two_rows) {
                    acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
                }
            }
            fsum0 = 0.0f;
            if (two_rows) fsum1 = 0.0f;
            nflush = 0u;
        }

        xc0 = xn0;
        if (two_rows) xc1 = xn1;
    }

    if (nflush > 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            acc0[q] = __builtin_fmaf(-12582912.0f, fsum0, acc0[q]);
            if (two_rows) {
                acc1[q] = __builtin_fmaf(-12582912.0f, fsum1, acc1[q]);
            }
        }
    }

    out_v[0] = ferrite_w65_red16(acc0, lane);
    if (two_rows) {
        out_v[1] = ferrite_w65_red16(acc1, lane);
    } else {
        out_v[1] = 0.0f;
    }
}

union FerriteW92PkLowTLds {
    float gu_red[2u * 2u * 32u * 2u];          // 1024 B (Phase 1 reduction: RTB=2, KW=2, gate+up)
    struct {
        __align__(16) int8_t hq_i8[16u * 512u];  // 8192 B
        __align__(16) float hq_scales[16u * 4u]; //  256 B
    } dn;                                        // 8448 B
};

__device__ __forceinline__ void ferrite_w92_pk_lowt_phase1(
    FerriteW92PkLowTLds& u_lds,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    float* __restrict__ mid_f32,
    uint32_t* __restrict__ done,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t gu_stride_bytes,
    uint32_t ng
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t nkb_gu = k_dim >> 7;
    const uint32_t nx = inter_dim >> 5;
    const uint32_t rtb = wave >> 1;
    const uint32_t kph = wave & 1u;
    const uint32_t q = ferrite_w65_red16_row(lane);

    #pragma unroll 1
    for (uint32_t it = bx; it < nx * ng; it += gx) {
        const uint32_t by = it / nx;
        const uint32_t item_x = it - by * nx;
        const uint32_t exp_id =
            static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[by])) & 255u;
        const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[by]);
        const uint32_t rt_g = item_x * 2u + rtb;
        const uint32_t row_g = rt_g * 16u;
        const uint32_t rt_u = rt_g + (inter_dim >> 4);

        const uint8_t* w_units = gu_codes + static_cast<uint64_t>(exp_id) * gu_stride_bytes;
        const float* rs_exp = gu_row_scales + static_cast<uint64_t>(exp_id) * (gu_stride_bytes >> 2);

        #pragma unroll 1
        for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
            const bool is_single = (m_base + 1u >= m_cnt);
            const uint32_t i0 = by * 16u + m_base;
            const uint32_t i1 = by * 16u + (is_single ? m_base : (m_base + 1u));
            const int32_t tok0 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i0]));
            const int32_t tok1 = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(grp_tok_ids[i1]));

            const int8_t* x0 = x_i8 + static_cast<uint64_t>(tok0) * k_dim;
            const int8_t* x1 = x_i8 + static_cast<uint64_t>(tok1) * k_dim;
            const float* xs0 = x_scales + static_cast<uint64_t>(tok0) * nkb_gu;
            const float* xs1 = x_scales + static_cast<uint64_t>(tok1) * nkb_gu;

            if (row_g < inter_dim) {
                const uint32_t woff = wave * 32u * 2u + lane * 2u;
                #pragma unroll 1
                for (uint32_t plane = 0u; plane < 2u; ++plane) {
                    const uint32_t rt_p = (plane == 0u) ? rt_g : rt_u;
                    float vp[2];
                    ferrite_w92_pk_dot_run<2u, 8u, false, false>(
                        w_units, rt_p, kph, nkb_gu, lane, !is_single,
                        x0, x1, xs0, xs1, vp);
                    u_lds.gu_red[woff + plane] = ferrite_w65_pick(lane < 16u, vp[0], vp[1]);
                }
            }
            __syncthreads();
            if (row_g < inter_dim && kph == 0u) {
                const uint32_t r0 = (rtb * 2u + 0u) * 32u * 2u + lane * 2u;
                const uint32_t r1 = (rtb * 2u + 1u) * 32u * 2u + lane * 2u;
                const float sum_g = u_lds.gu_red[r0 + 0u] + u_lds.gu_red[r1 + 0u];
                const float sum_u = u_lds.gu_red[r0 + 1u] + u_lds.gu_red[r1 + 1u];
                const uint32_t m = lane >> 4;
                if (m_base + m < m_cnt) {
                    const float rs_g = ferrite_w65_ldg(rs_exp + row_g + q);
                    const float rs_u = ferrite_w65_ldg(rs_exp + row_g + inter_dim + q);
                    const float g = sum_g * rs_g;
                    const float u = sum_u * rs_u;
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    const int32_t out_slot = grp_out_slots[by * 16u + m_base + m];
                    mid_f32[static_cast<uint64_t>(out_slot) * inter_dim + row_g + q] = val;
                }
            }
            __syncthreads();
        }

        if (tid == 0u) {
            __threadfence();
            __hip_atomic_fetch_add(&done[by], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__device__ __forceinline__ void ferrite_w92_pk_lowt_phase2(
    FerriteW92PkLowTLds& u_lds,
    uint32_t& s_flag,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    const float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ done,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups,
    uint32_t ng
) {
    uint32_t* const span_done = done + max_groups;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bx = blockIdx.x;
    const uint32_t gx = gridDim.x;
    const uint32_t nkb_dn = inter_dim >> 7;
    const uint32_t nx = inter_dim >> 5;
    const uint32_t nsp = (hidden_dim + 127u) >> 7;
    const uint32_t q = ferrite_w65_red16_row(lane);

    uint32_t g_staged = 0xFFFFFFFFu;
    #pragma unroll 1
    for (uint32_t it = bx; it < ng * nsp; it += gx) {
        const uint32_t g = it / nsp;
        const uint32_t sp = it - g * nsp;
        const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[g]);

        if (g != g_staged) {
            if (tid == 0u) {
                while (__hip_atomic_load(&done[g], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < nx) {
                    __builtin_amdgcn_s_sleep(2);
                }
                __threadfence();
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                const int32_t out_slot = grp_out_slots[g * 16u + m];
                for (uint32_t fw = wave; fw < nkb_dn; fw += 4u) {
                    const float4 fv = *reinterpret_cast<const float4*>(
                        mid_f32 + static_cast<uint64_t>(out_slot) * inter_dim + fw * 128u + lane * 4u);
                    int8_t* o_row = u_lds.dn.hq_i8 + m * inter_dim + fw * 128u + lane * 4u;
                    float* o_scale = u_lds.dn.hq_scales + m * nkb_dn + fw;
                    ferrite_w66_fwht_quant_store_wave(fv.x, fv.y, fv.z, fv.w, lane, o_row, o_scale);
                }
            }
            g_staged = g;
            __syncthreads();
        }

        const uint32_t exp_id =
            static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[g])) & 255u;
        const uint8_t* w_units = dn_codes + static_cast<uint64_t>(exp_id) * dn_stride_bytes;
        const float* rs_exp = dn_row_scales + static_cast<uint64_t>(exp_id) * (dn_stride_bytes >> 2);

        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t rt = sp * 8u + wave * 2u + sub;
            const uint32_t row0 = rt * 16u;
            if (row0 < hidden_dim) {
                const float rsq = ferrite_w65_ldg(rs_exp + row0 + q);
                #pragma unroll 1
                for (uint32_t m_base = 0u; m_base < m_cnt; m_base += 2u) {
                    const bool is_single = (m_base + 1u >= m_cnt);
                    const uint32_t m1 = is_single ? m_base : (m_base + 1u);
                    const int8_t* lx0 = u_lds.dn.hq_i8 + m_base * inter_dim;
                    const int8_t* lx1 = u_lds.dn.hq_i8 + m1 * inter_dim;
                    const float* lxs0 = u_lds.dn.hq_scales + m_base * nkb_dn;
                    const float* lxs1 = u_lds.dn.hq_scales + m1 * nkb_dn;
                    float v[2];
                    ferrite_w92_pk_dot_run<1u, 16u, true, true>(
                        w_units, rt, 0u, nkb_dn, lane, !is_single,
                        lx0, lx1, lxs0, lxs1, v);
                    const float o = ferrite_w65_pick(lane < 16u, v[0], v[1]);
                    const uint32_t m = lane >> 4;
                    if (m_base + m < m_cnt) {
                        const int32_t slot = grp_out_slots[g * 16u + m_base + m];
                        const float w = grp_weights[g * 16u + m_base + m];
                        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + row0 + q] = o * rsq * w;
                    }
                }
            }
        }

        __syncthreads();
        if (out_combined_f32 != nullptr) {
            if (tid == 0u) {
                __threadfence();
                const uint32_t prev = __hip_atomic_fetch_add(
                    &span_done[sp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_flag = (prev + 1u == ng) ? 1u : 0u;
                if (s_flag != 0u) __threadfence();
            }
            __syncthreads();
            if (s_flag != 0u) {
                const uint32_t col = sp * 128u + lane * 4u;
                if (col < hidden_dim) {
                    for (uint32_t tok = wave; tok < n_tokens; tok += 4u) {
                        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                        #pragma unroll 1
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            const float4 m = *reinterpret_cast<const float4*>(
                                out_slot_f32 + (static_cast<uint64_t>(tok) * top_k + k) * hidden_dim + col);
                            y0 += m.x; y1 += m.y; y2 += m.z; y3 += m.w;
                        }
                        *reinterpret_cast<float4*>(
                            out_combined_f32 + static_cast<uint64_t>(tok) * hidden_dim + col) =
                            make_float4(y0, y1, y2, y3);
                    }
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w92_pk_moe_u4_lowt(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ gu_codes,
    const float* __restrict__ gu_row_scales,
    const uint8_t* __restrict__ dn_codes,
    const float* __restrict__ dn_row_scales,
    const int32_t* __restrict__ grp_exp_ids,
    const uint32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_tok_ids,
    const int32_t* __restrict__ grp_out_slots,
    const float* __restrict__ grp_weights,
    float* __restrict__ mid_f32,
    float* __restrict__ out_slot_f32,
    float* __restrict__ out_combined_f32,
    uint32_t* __restrict__ pk_barrier,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    uint64_t gu_stride_bytes,
    uint64_t dn_stride_bytes,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t max_groups
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t gx = gridDim.x;

    __shared__ __align__(16) FerriteW92PkLowTLds u_lds;
    __shared__ uint32_t s_ng;
    __shared__ uint32_t s_flag;
    __shared__ uint32_t s_part[4];

    {
        uint32_t cnt = 0u;
        for (uint32_t g = tid; g < max_groups; g += 128u) {
            if (grp_counts[g] > 0u) ++cnt;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            cnt += __shfl_xor(cnt, off, 32);
        }
        if (lane == 0u) s_part[wave] = cnt;
        __syncthreads();
        if (tid == 0u) {
            s_ng = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        }
        __syncthreads();
    }

    const uint32_t ng = __builtin_amdgcn_readfirstlane(s_ng);
    uint32_t* const done = pk_barrier + 1u;

    ferrite_w92_pk_lowt_phase1(
        u_lds, x_i8, x_scales, gu_codes, gu_row_scales,
        grp_exp_ids, grp_counts, grp_tok_ids, grp_out_slots,
        mid_f32, done, k_dim, inter_dim, gu_stride_bytes, ng);

    ferrite_w92_pk_lowt_phase2(
        u_lds, s_flag, dn_codes, dn_row_scales,
        grp_exp_ids, grp_counts, grp_out_slots, grp_weights,
        mid_f32, out_slot_f32, out_combined_f32, done,
        inter_dim, hidden_dim, dn_stride_bytes, n_tokens, top_k, max_groups, ng);

    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t prev = __hip_atomic_fetch_add(
            &pk_barrier[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_flag = (prev + 1u == gx) ? 1u : 0u;
    }
    __syncthreads();
    if (s_flag != 0u) {
        const uint32_t nsp = (hidden_dim + 127u) >> 7;
        const uint32_t total_words = 1u + max_groups + nsp;
        for (uint32_t i = tid; i < total_words; i += 128u) {
            pk_barrier[i] = 0u;
        }
        __syncthreads();
        if (tid == 0u) __threadfence();
    }
}
