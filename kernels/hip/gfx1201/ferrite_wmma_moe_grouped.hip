#include "ferrite_common.h"

// Wave 12 Slice A: two zero-spill M=16 grouped-expert RDNA 4 (gfx1201)
// Wave32 WMMA MoE kernels. The Wave 11 per-slot
// `ferrite_wmma_moe_trellis_u4_i8` ran M=1 row-broadcast and used only 1/16th
// of the RDNA 4 16x16x16 WMMA matrix rows (417.5 us at T=16 over 128
// slots). Grouping up to 16 tokens routed to the same expert decodes each
// expert's 4-bit / w4nl weights ONCE and multiplies 16 tokens
// simultaneously at the full WMMA rate.
//
// Grouping contract (host-built per layer, one entry per active expert):
//   grp_exp_ids  [n_groups]        expert id per group
//   grp_counts   [n_groups]        valid tokens in 1..=16 per group
//   grp_tok_ids  [n_groups, 16]    token indices (gate_up destination)
//   grp_out_slots[n_groups, 16]    destination slot indices (gate_up out)
//   grp_in_slots [n_groups, 16]    source mid_i8 slot indices (down)
//   grp_weights  [n_groups, 16]    routing weights (down)
//
// Lane->element map (undocumented by AMD, ROCm issue #6025; identical to
// ferrite_wmma_fp8_gemm.hip / ferrite_wmma_moe_down.hip): with lane l,
// c = l % 16, h = l / 16:
//   A row-major A[m][k]: lane l holds A[c][h*8 + j], j = 0..7
//   B row-major B[k][n]: lane l holds B[h*8 + j][c], j = 0..7
//   accumulator slot j IS D[h*8 + j][c] (column-distributed: a lane owns
//   one column and eight consecutive rows).
//
// Zero-spill rules (ADR 0003): no stack-indexed local arrays — every
// fixed-size buffer is an ext_vector_type or named scalars; the gate/up
// decode passes carry `#pragma unroll 1` so the register allocator sees
// one live set at a time (rocm-kernel-workflow's sequential-pass
// technique keeps VGPRs <= 80 with zero spills).

typedef int ferrite_f8_a __attribute__((ext_vector_type(2)));     // fp8 A/B operand: 2 VGPRs
typedef int ferrite_i2v __attribute__((ext_vector_type(2)));      // i8 A/B operand: 2 VGPRs
typedef float ferrite_f8v __attribute__((ext_vector_type(8)));    // f32 accumulator: 8 VGPRs
typedef int ferrite_i8v __attribute__((ext_vector_type(8)));      // i32 accumulator: 8 VGPRs

// Always the _gfx12-suffixed builtin; the unsuffixed RDNA3 form has different operand widths.
__device__ __forceinline__ ferrite_i8v ferrite_grouped_i8_step(ferrite_i2v a, ferrite_i2v b, ferrite_i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ ferrite_f8v ferrite_grouped_fp8_step(ferrite_f8_a a, ferrite_f8_a b, ferrite_f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// Bank-conflict-free LDS row pitch for a 128-byte staged row: P = 128 + 8
// (34 words; 34*r % 32 = 2*r % 32 gives 16 distinct even banks — one bank
// cycle per ds_read_b64). Same pitch as ferrite_wmma_fp8_gemm.hip.
static constexpr uint32_t FERRITE_GROUP_LDS_PITCH_X = 128u + 8u;   // 136 B, 2176 B total
// 64-byte staged row pitch for the w4nl down kernel: P = 64 + 8 = 72 B
// (18 words; 18*r % 32 gives 16 distinct banks over r = 0..15), 1152 B total.
static constexpr uint32_t FERRITE_GROUP_LDS_PITCH_W = 64u + 8u;    // 72 B

// Bit-exact w4nl64a8h nibble -> FP8 E4M3FN byte, register-only (twin of
// ferrite_wmma_moe_down.hip; each bundle compiles separately, so the helper is
// re-declared here). Codes 0..7 = -22.0 .. -1.125 -> bytes DB D9 D6 D3 D0
// CB C5 B9; codes 8..15 = +1.125 .. +22.0 -> bytes 39 45 4B 50 53 56 59 5B.
__device__ __forceinline__ uint32_t ferrite_grouped_w4nl_to_fp8_e4m3(uint32_t code4) {
    const uint64_t lut = (code4 & 8u) ? 0x5B595653504B4539ULL : 0xB9C5CBD0D3D6D9DBULL;
    return static_cast<uint32_t>((lut >> ((code4 & 7u) * 8u)) & 0xFFu);
}

// ---- 1. grouped M=16 trellis gate_up: 4-bit decode -> i8 WMMA -> SiLU * mul ---------------
//
// Grid (inter_dim / 64, n_active_groups, 1), block 128 = four Wave32 warps.
// Each workgroup owns ONE (group, 64-column) tile: 16 tokens x 64 output
// columns of one expert's gate_up. Per 128-K block all 128 threads
// cooperatively stage the group's 16 token rows (int8, pitch 136 B) and the
// 16 per-token activation scales into LDS; the gate and up planes then run
// as sequential `#pragma unroll 1` passes so only one live shift-register +
// WMMA accumulator set exists at a time (VGPR budget <= 80).
//
// Tail-biting trellis decode: each element k in 0..k_dim has its 16-bit
// trellis state at bit offset k * 4 (wrapping mod k_dim * 4). Lane half h
// owns 8 codes starting at word wi = ((kb * 8 + ks) << 1) + h: loading
// w_curr = wrow[wi] and w_next = wrow[(wi + 1) % words_per_row] forms a
// 64-bit sliding window `win = w_curr | (w_next << 32)` whose 16-bit
// slices `(win >> (n * 4)) & 0xFFFF` are bit-exact with `state_{k+n}`
// (aligned 1:1 with `x[k+n]` and `x_scales[kb]`, with no shift-by-3
// cross-block wrap or serial dependency chain). The A operand is the
// group's 16 token activations (one token per M row), so accumulator slot
// j on lane l IS the exact dot product of token (h*8 + j) with weight
// column col.
extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_moe_trellis_grouped_m16(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const uint32_t* __restrict__ trellis,       // Wave 18: per-expert device stream
    const float* __restrict__ row_scales,       //   [2*inter*k/8 u32 words][2*inter f32]
    const int32_t* __restrict__ grp_exp_ids,    // [n_active_groups] expert id per group
    const uint32_t* __restrict__ grp_counts,    // [n_active_groups] valid tokens in 1..=16
    const int32_t* __restrict__ grp_tok_ids,    // [n_active_groups, 16] token indices
    const int32_t* __restrict__ grp_out_slots,  // [n_active_groups, 16] destination slot indices
    int8_t* __restrict__ out_i8,                // [n_total_slots, inter_dim]
    float* __restrict__ out_scales,             // [n_total_slots, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim
) {
    const uint32_t group = ferrite_block_y();          // 0..n_active_groups-1
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t h = lane >> 4;               // K half: 8 of the 16 K per WMMA step
    const uint32_t c = lane & 15u;              // token row (A) / tile column (B)

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs) — see ferrite_wmma_fp8_gemm.hip.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);

    // This wave's 16 output columns inside the block's 64-column tile.
    const uint32_t col = blockIdx.x * 64u + wave * 16u + c;
    if (col >= inter_dim) return;               // inter_dim % 64 == 0: never trips

    const uint32_t words_per_row = k_dim >> 3;
    const uint32_t n_ksteps = k_dim >> 4;
    const uint32_t n_kblocks = n_ksteps >> 3;   // k_dim % 128 == 0
    // Wave 18: one expert's device stream is [codes][row_scales] back-to-back
    // (the inert trailing trellis planes are dropped at upload), so expert E
    // sits at E * 2*inter*(words_per_row + 1) u32 words from the family base
    // for BOTH planes: the packed codes AND the f32 scale table share the
    // placement stride (the 2*inter scale floats are exactly 2*inter words).
    // The plan places each layer's 256 gate_up experts back-to-back with
    // exactly device_bytes stride (ferrite-weights Wave 18 Slice B).
    const uint64_t exp_stride = static_cast<uint64_t>(2u * inter_dim) * (words_per_row + 1u);
    const uint32_t* w_base = trellis + exp_id * exp_stride;

    // This lane's weight row: gate row col, up row inter_dim later.
    const uint32_t row_g = col * words_per_row;
    const uint32_t row_u = row_g + inter_dim * words_per_row;
    const float* rs_g = row_scales
        + static_cast<uint64_t>(exp_id) * (2u * inter_dim) * (words_per_row + 1u) + col;
    const float* rs_u = rs_g + inter_dim;

    // Cooperative staging geometry: 8 threads per token row, 16 B each;
    // 128 threads cover 16 rows in one pass. Rows past m_cnt clamp to the
    // last valid token (their accumulators are never stored).
    const uint32_t srow = threadIdx.x >> 3;          // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u;  // 0..112
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t tok_m = grp_tok_ids[group * 16u + sm];
    const int8_t* x_src = x_i8 + static_cast<uint64_t>(tok_m) * k_dim + scol;

    // 16 tokens x 128 K at pitch 136 B (2176 B) + 16 activation scales.
    __shared__ __attribute__((aligned(16))) int8_t s_x[16 * FERRITE_GROUP_LDS_PITCH_X];
    __shared__ float s_xsc[16];

    // Eight f32 accumulators per plane (8 VGPRs each; the sequential plane
    // passes keep one plane's accumulators live at a time).
    ferrite_f8v acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_f8v acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < n_kblocks; ++kb) {
        // Stage the group's 16 token rows x 128 K columns into LDS.
        const uint4 v = *reinterpret_cast<const uint4*>(x_src + kb * 128u);
        *reinterpret_cast<uint4*>(s_x + srow * FERRITE_GROUP_LDS_PITCH_X + scol) = v;
        if (threadIdx.x < 16u) {
            const int32_t tok_s = grp_tok_ids[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_xsc[threadIdx.x] = x_scales[static_cast<uint64_t>(tok_s) * (k_dim >> 7) + kb];
        }
        __syncthreads();

        // Sequential gate/up passes: one live shift-register + WMMA set.
        #pragma unroll 1
        for (uint32_t plane = 0; plane < 2u; ++plane) {
            const uint32_t rowo = plane == 0u ? row_g : row_u;
            const uint32_t* wrow = w_base + rowo;
            const float* rs = plane == 0u ? rs_g : rs_u;
            ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_f8v& acc = plane == 0u ? acc_g : acc_u;

            #pragma unroll 1
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                // A operand: token c's 8 activation bytes at staged K column
                // ks*16 + h*8 — one bank-conflict-free ds_read_b64.
                const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(
                    s_x + c * FERRITE_GROUP_LDS_PITCH_X + ks * 16u + h * 8u);

                // B operand: decode the lane's 8 packed trellis states for
                // weight column col at K half h*8 (aligned 1:1 with x[k]).
                const uint32_t wi = ((kb * 8u + ks) << 1) + h;
                const uint32_t w_curr = wrow[wi];
                const uint32_t w_next = wrow[(wi + 1u == words_per_row) ? 0u : (wi + 1u)];
                const uint64_t win = static_cast<uint64_t>(w_curr)
                                   | (static_cast<uint64_t>(w_next) << 32);

                ferrite_i2v b;
                const int q0 = ferrite_trellis_mad_q(static_cast<uint32_t>(win & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q1 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 4) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q2 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 8) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q3 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 12) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q4 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 16) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q5 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 20) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q6 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 24) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
                const int q7 = ferrite_trellis_mad_q(static_cast<uint32_t>((win >> 28) & 0xFFFFu), FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);

                b[0] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
                b[1] = (q4 & 0xFFu) | ((q5 & 0xFFu) << 8) | ((q6 & 0xFFu) << 16) | ((q7 & 0xFFu) << 24);

                raw = ferrite_grouped_i8_step(a_frag, b, raw);
            }

            // 128-K group boundary: fold raw[j] (token h*8+j x column col)
            // into the f32 accumulator with this token's activation scale
            // and the row's weight scale, then reset raw. |sum| over one
            // group <= 128 * 127 * 127 < 2^24, exact in the f32 fold.
            const float rs_v = rs[0];
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc[j] = fmaf(static_cast<float>(raw[j]), s_xsc[row_j] * rs_v, acc[j]);
            }
            raw = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        __syncthreads();   // s_x / s_xsc re-stage next block
    }

    // Epilogue: SiLU(gate) * up per (token row, column), then per-token
    // int8 quantization across this block's 64 columns. Lane l holds token
    // rows h*8+j (j = 0..7) of column col; rows >= m_cnt never write.
    __shared__ float s_amx[16][4];   // per-(token, wave) amax over 16 columns

    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float g = acc_g[j];
        const float u = acc_u[j];
        const float v = (g / (1.0f + __expf(-g))) * u;
        float amax = fabsf(v);
        // 16-lane max within this lane's half-wave: lanes sharing h own the
        // same 8 token rows, one column each (xor 8/4/2/1 stays in-half).
        #pragma unroll
        for (uint32_t off = 8u; off >= 1u; off >>= 1u) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        if (c == 0u) s_amx[row_j][wave] = amax;
    }
    __syncthreads();

    // Quantize per token across the block's 64 columns (one 128-column
    // group spans two blocks; the even block owns the scale slot — strictly
    // in bounds for out_scales[n_total_slots, inter_dim / 128]).
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        const float denom = fmaxf(fmaxf(fmaxf(s_amx[row_j][0], s_amx[row_j][1]),
                                        fmaxf(s_amx[row_j][2], s_amx[row_j][3])), 1e-12f);
        const float inv_s = 127.0f / denom;
        if (row_j < m_cnt) {
            const float g = acc_g[j];
            const float u = acc_u[j];
            const float v = (g / (1.0f + __expf(-g))) * u;
            const int32_t out_slot = grp_out_slots[group * 16u + row_j];
            out_i8[static_cast<uint64_t>(out_slot) * inter_dim + col] =
                static_cast<int8_t>(__float2int_rn(v * inv_s));
        }
    }
    // One scale per 128-column group per token: the even block of each pair
    // owns the slot (the same conservative choice the M=1 trellis kernel
    // makes — the group scale is the even block's 64-column per-token gmax).
    // Strictly in bounds for out_scales[n_total_slots, inter_dim / 128].
    if ((blockIdx.x & 1u) == 0u && threadIdx.x < m_cnt) {
        const uint32_t m = threadIdx.x;
        const float denom = fmaxf(fmaxf(fmaxf(s_amx[m][0], s_amx[m][1]),
                                        fmaxf(s_amx[m][2], s_amx[m][3])), 1e-12f);
        const int32_t out_slot = grp_out_slots[group * 16u + m];
        out_scales[static_cast<uint64_t>(out_slot) * (inter_dim >> 7) + (blockIdx.x >> 1)] =
            denom / 127.0f;
    }
}

// ---- 2. grouped M=16 w4nl down: E4M3 staging -> FP8 WMMA -> weighted atomicAdd ------------
//
// Grid (hidden_dim / 64, n_active_groups, 1), block 128 = four Wave32
// warps. Each workgroup owns ONE (group, 64-hidden-row) tile: 16 slots'
// mid activations x 64 output hidden rows of one expert's down projection.
// Per 64-K group all 128 threads cooperatively convert the 16 slots'
// int8 mid rows to FP8 E4M3FN bytes in LDS (pitch 72 B, 1152 B total, via
// __builtin_amdgcn_cvt_pk_fp8_f32) and stage the 16 mid scales; the w4nl
// codebook is bit-exact in E4M3FN, so nibble -> fp8 is a two-op register
// LUT (ferrite_grouped_w4nl_to_fp8_e4m3) and the only rounding difference from
// the scalar path is the bounded int8 -> E4M3 activation conversion.
//
// A operand = the group's 16 slot activations (one slot per M row); B
// operand = 8 packed w4nl nibbles of hidden row col = blockIdx.x*64 +
// wave*16 + c. Accumulator slot j on lane l IS the exact dot product of
// slot (h*8 + j) with weight row col, so the epilogue does exactly one
// atomicAdd per (m, out_row) with the routing weight.
extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_moe_w4nl_down_grouped_m16(
    const int8_t* __restrict__ mid_i8,          // [n_total_slots, inter_dim]
    const float* __restrict__ mid_scales,       // [n_total_slots, inter_dim / 128]
    const uint8_t* __restrict__ w4_codes,       // Wave 18: per-expert device stream
    const uint8_t* __restrict__ w4_e4m3_sc,     //   [hidden*inter/2 nibbles][hidden*inter/64 E4M3]
    const int32_t* __restrict__ grp_exp_ids,    // [n_active_groups]
    const uint32_t* __restrict__ grp_counts,    // [n_active_groups] 1..=16
    const int32_t* __restrict__ grp_in_slots,   // [n_active_groups, 16] source mid_i8 slot indices
    const int32_t* __restrict__ grp_tok_ids,    // [n_active_groups, 16] destination token indices
    const float* __restrict__ grp_weights,      // [n_active_groups, 16] routing weights
    float* __restrict__ out_accum_f32,          // [T, hidden_dim]
    uint32_t hidden_dim,
    uint32_t inter_dim
) {
    const uint32_t group = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t h = lane >> 4;               // K half
    const uint32_t c = lane & 15u;              // tile column = weight row in tile

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs) — see ferrite_wmma_fp8_gemm.hip.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(grp_exp_ids[group])) & 255u;
    const uint32_t m_cnt = __builtin_amdgcn_readfirstlane(grp_counts[group]);

    // This wave's 16 output hidden rows inside the block's 64-row tile.
    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 6;   // inter_dim % 128 == 0

    // Wave 18: one expert's device stream is [codes][E4M3 scales] back-to-back
    // (device_bytes = hidden*inter/2 + hidden*inter/64, exactly 256 B
    // aligned), so expert E's row `out_row` sits at E * (codes + scales
    // bytes) + out_row * row_stride from the family base — codes and scales
    // share the placement stride (ferrite-weights Wave 18 family-contiguous plan).
    const uint64_t codes_exp_bytes = static_cast<uint64_t>(hidden_dim) * (inter_dim >> 1);
    const uint64_t scales_exp_bytes = static_cast<uint64_t>(hidden_dim) * n_groups;
    const uint64_t exp_stride = codes_exp_bytes + scales_exp_bytes;
    const uint8_t* wc_row = w4_codes + exp_id * exp_stride
        + static_cast<uint64_t>(out_row) * (inter_dim >> 1);
    const uint8_t* ws_row = w4_e4m3_sc + exp_id * exp_stride
        + static_cast<uint64_t>(out_row) * n_groups;

    // Cooperative staging geometry: 8 threads per slot row, 8 B each;
    // 128 threads cover 16 rows in one pass. Rows past m_cnt clamp to the
    // last valid slot (their accumulators are never added).
    const uint32_t srow = threadIdx.x >> 3;          // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 8u;   // 0..56
    const uint32_t sm = min(srow, m_cnt - 1u);
    const int32_t in_slot = grp_in_slots[group * 16u + sm];
    const int8_t* x_src = mid_i8 + static_cast<uint64_t>(in_slot) * inter_dim + scol;

    // 16 slots x 64 K of E4M3 bytes at pitch 72 B (1152 B) + 16 mid scales.
    __shared__ __attribute__((aligned(16))) uint8_t s_a[16 * FERRITE_GROUP_LDS_PITCH_W];
    __shared__ float s_msc[16];

    ferrite_f8v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // One 64-K scale group per iteration: four unscaled 16-K WMMA steps
    // into raw, then one fold with the group's combined scale (exact
    // scalar-kernel fold order).
    #pragma unroll 1
    for (uint32_t g64 = 0; g64 < n_groups; ++g64) {
        // Stage the 16 slots' 64-K slice as E4M3FN bytes (two pk_cvt per
        // int8 half) plus this group's mid scales.
        const uint64_t xv = *reinterpret_cast<const uint64_t*>(x_src + g64 * 64u);
        int p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            static_cast<float>(static_cast<int8_t>(xv & 0xFFu)),
            static_cast<float>(static_cast<int8_t>((xv >> 8) & 0xFFu)), 0, false);
        int p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            static_cast<float>(static_cast<int8_t>((xv >> 16) & 0xFFu)),
            static_cast<float>(static_cast<int8_t>((xv >> 24) & 0xFFu)), p0, true);
        int p2 = __builtin_amdgcn_cvt_pk_fp8_f32(
            static_cast<float>(static_cast<int8_t>((xv >> 32) & 0xFFu)),
            static_cast<float>(static_cast<int8_t>((xv >> 40) & 0xFFu)), 0, false);
        int p3 = __builtin_amdgcn_cvt_pk_fp8_f32(
            static_cast<float>(static_cast<int8_t>((xv >> 48) & 0xFFu)),
            static_cast<float>(static_cast<int8_t>((xv >> 56) & 0xFFu)), p2, true);
        // p1 holds all 4 packed E4M3 bytes for xv[0..3]; p3 holds xv[4..7].
        // Store all 8 bytes in one non-overlapping uint2 write at scol.
        const uint2 packed = make_uint2(static_cast<uint32_t>(p1), static_cast<uint32_t>(p3));
        *reinterpret_cast<uint2*>(s_a + srow * FERRITE_GROUP_LDS_PITCH_W + scol) = packed;
        if (threadIdx.x < 16u) {
            const int32_t slot_s = grp_in_slots[group * 16u + min(threadIdx.x, m_cnt - 1u)];
            s_msc[threadIdx.x] = mid_scales[static_cast<uint64_t>(slot_s) * (inter_dim >> 7) + (g64 >> 1)];
        }
        __syncthreads();

        const float w_sc = __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(ws_row[g64]), 0);

        ferrite_f8v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t ks = 0; ks < 4u; ++ks) {
            // A fragment: slot c's 8 E4M3 bytes at staged K column ks*16 +
            // h*8 — one bank-conflict-free ds_read_b64.
            const ferrite_f8_a af = *reinterpret_cast<const ferrite_f8_a*>(
                s_a + c * FERRITE_GROUP_LDS_PITCH_W + ks * 16u + h * 8u);

            // B fragment: 4 packed code bytes = 8 nibbles -> 8 bit-exact
            // E4M3FN bytes for hidden row out_row at K half h*8.
            const uint32_t packed_w = *reinterpret_cast<const uint32_t*>(wc_row + ((g64 * 64u + ks * 16u + h * 8u) >> 1));
            ferrite_f8_a bf;
            bf[0] = ferrite_grouped_w4nl_to_fp8_e4m3(packed_w & 0xFu)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 4) & 0xFu) << 8)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 8) & 0xFu) << 16)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 12) & 0xFu) << 24);
            bf[1] = ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 16) & 0xFu)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 20) & 0xFu) << 8)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 24) & 0xFu) << 16)
                  | (ferrite_grouped_w4nl_to_fp8_e4m3((packed_w >> 28) & 0xFu) << 24);

            raw = ferrite_grouped_fp8_step(af, bf, raw);
        }

        // Fold: acc[j] += raw[j] * w_sc * 2^-13 * mid_scale[slot h*8+j].
        const float comb = w_sc * FERRITE_W4NL_SCALE2;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc[j] = fmaf(raw[j], comb * s_msc[row_j], acc[j]);
        }
        __syncthreads();   // s_a / s_msc re-stage next group
    }

    // Epilogue: one atomicAdd per (m, out_row) — lane l adds token
    // (h*8+j)'s accumulator * its routing weight. Rows >= m_cnt skip.
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t row_j = h * 8u + j;
        if (row_j < m_cnt) {
            const int32_t tok = grp_tok_ids[group * 16u + row_j];
            const float w = grp_weights[group * 16u + row_j];
            atomicAdd(&out_accum_f32[static_cast<uint64_t>(tok) * hidden_dim + out_row],
                      acc[j] * w);
        }
    }
}