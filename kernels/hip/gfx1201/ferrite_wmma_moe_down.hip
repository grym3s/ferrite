#include "ferrite_common.h"

// Wave 7 Slice C: zero-spill native RDNA 4 (gfx1201) Wave32 WMMA replacement for the
// scalar w4nl64a8h MoE down projection `ferrite_moe_w4nl_down_i8` (894.4 us at T=16 on the
// live R9700; the Wave 6 i8 WMMA trellis gate_up ran the same shape class at 84.6 us).
//
// Mathematical key: every entry of the 16-entry w4nl64a8h symmetric codebook
// +/-{1.125, 3.25, 5.5, 8.0, 11.0, 14.0, 18.0, 22.0} has at most 3 mantissa bits, so it
// is 100% bit-exact in FP8 E4M3FN. Decoding any 4-bit nibble into its bit-exact E4M3FN
// byte is two register ops with zero memory reads (byte LUT split across two 64-bit
// register immediates); the activation int8s convert to E4M3FN with the native
// v_cvt_pk_fp8_f32 (4 instructions per 8 bytes; int8 in [-127, 127] sits inside the
// E4M3FN [-448, 448] range). The per-64-K weight group scale stays an E4M3 byte decoded
// with v_cvt_f32_fp8, and the fold `raw * e4m3(w4_e4m3_sc[g64]) * 2^-13 * mid_scales[g64>>1]`
// is the exact scalar-kernel group fold, so the only rounding difference from the scalar
// path is the (bounded) int8 -> E4M3 activation conversion.
//
// Geometry: grid (hidden_dim / 64, n_slots, 1), block 128 = 4 Wave32 warps. Each wave
// owns 16 output hidden rows row_base = blockIdx.x*64 + wave*16; lane l owns weight row
// row_base + (l & 15) in the B operand and K half h = l >> 4 (8 K elements of every
// 16-K WMMA step). The A operand is the slot's activation vector broadcast across all 16
// A rows, so every accumulator column c holds the same dot product in all 16 M rows:
// D[r][c] = dot(mid, weight row row_base + c) for every r. With the Wave32 lane map
// (acc slot j is D[(l>>4)*8 + j][l&15]), acc[0] on each lane l < 16 IS the exact dot for
// hidden row row_base + l, so only 16 lanes per wave ever atomicAdd — zero duplicate adds.
//
// Zero-spill rules (ADR 0003): no stack-indexed local arrays; every fixed-size buffer is
// an ext_vector_type or named scalars. Requires hidden_dim % 64 == 0 and inter_dim % 128
// == 0 (the mid_scales 128-K groups), matching the scalar kernel's plane contract from
// ferrite-weights/src/relayout_gpu.rs.

typedef int ferrite_f8_a __attribute__((ext_vector_type(2)));     // fp8 A/B operand: 2 VGPRs
typedef float ferrite_f8v __attribute__((ext_vector_type(8)));    // f32 accumulator: 8 VGPRs

// Bit-exact w4nl64a8h nibble -> FP8 E4M3FN byte, register-only (zero memory reads).
// Codes 0..7 = -22.0 .. -1.125 -> bytes DB D9 D6 D3 D0 CB C5 B9 (LUT_LO, byte i = code i);
// codes 8..15 = +1.125 .. +22.0 -> bytes 39 45 4B 50 53 56 59 5B (LUT_HI, byte i-8 = code i).
__device__ __forceinline__ uint32_t ferrite_w4nl_to_fp8_e4m3(uint32_t code4) {
    const uint64_t lut = (code4 & 8u) ? 0x5B595653504B4539ULL : 0xB9C5CBD0D3D6D9DBULL;
    return static_cast<uint32_t>((lut >> ((code4 & 7u) * 8u)) & 0xFFu);
}

// Always the _gfx12-suffixed builtin; the unsuffixed RDNA3 form has different operand widths.
__device__ __forceinline__ ferrite_f8v ferrite_wmma_moe_down_fp8_step(ferrite_f8_a a, ferrite_f8_a b, ferrite_f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_moe_w4nl_down_i8(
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
    const uint32_t slot = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t c = lane & 15u;                 // tile column = weight row in tile
    const uint32_t h = lane >> 4;                  // K half: 8 of the 16 K per WMMA step

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs) — see ferrite_wmma_fp8_gemm.hip.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const uint32_t tok_id = __builtin_amdgcn_readfirstlane(slot_tok_ids[slot]);
    const float rw = ferrite_readfirstlane_f32(slot_weights[slot]);

    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 6;

    const int8_t* x_row = mid_i8 + static_cast<uint64_t>(slot) * inter_dim;
    const float* xs_row = mid_scales + static_cast<uint64_t>(slot) * (inter_dim >> 7);
    // Wave 18: one expert's device stream is [codes][E4M3 scales] back-to-back
    // (device_bytes = hidden*inter/2 + hidden*inter/64, exactly 256 B aligned),
    // so expert E's row `out_row` sits at E * (codes + scales bytes) +
    // out_row * row_stride from the family base — codes and scales share the
    // placement stride. The plan places each layer's 256 down experts
    // back-to-back with exactly device_bytes stride (ferrite-weights Wave 18).
    const uint64_t codes_exp_bytes = static_cast<uint64_t>(hidden_dim) * (inter_dim >> 1);
    const uint64_t scales_exp_bytes = static_cast<uint64_t>(hidden_dim) * n_groups;
    const uint64_t exp_stride = codes_exp_bytes + scales_exp_bytes;
    const uint8_t* wc_row = w4_codes + exp_id * exp_stride
        + static_cast<uint64_t>(out_row) * (inter_dim >> 1);
    const uint8_t* ws_row = w4_e4m3_sc + exp_id * exp_stride
        + static_cast<uint64_t>(out_row) * n_groups;

    float acc = 0.0f;

    // One 64-K scale group per iteration: four unscaled 16-K WMMA steps into raw, then
    // one fold with the group's combined scale (exact scalar-kernel fold order).
    #pragma unroll 1
    for (uint32_t g64 = 0; g64 < n_groups; ++g64) {
        const float comb = __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(ws_row[g64]), 0)
                           * FERRITE_W4NL_SCALE2 * xs_row[g64 >> 1];
        ferrite_f8v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 4u; ++ks) {
            const uint32_t k0 = g64 * 64u + ks * 16u + h * 8u;

            // A fragment: 8 int8 activations -> 8 E4M3FN bytes (two pk_cvt per int half).
            const uint64_t xv = *reinterpret_cast<const uint64_t*>(x_row + k0);
            ferrite_f8_a af;
            int a0 = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(static_cast<int8_t>(xv & 0xFFu)),
                static_cast<float>(static_cast<int8_t>((xv >> 8) & 0xFFu)), 0, false);
            af[0] = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(static_cast<int8_t>((xv >> 16) & 0xFFu)),
                static_cast<float>(static_cast<int8_t>((xv >> 24) & 0xFFu)), a0, true);
            int a1 = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(static_cast<int8_t>((xv >> 32) & 0xFFu)),
                static_cast<float>(static_cast<int8_t>((xv >> 40) & 0xFFu)), 0, false);
            af[1] = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(static_cast<int8_t>((xv >> 48) & 0xFFu)),
                static_cast<float>(static_cast<int8_t>((xv >> 56) & 0xFFu)), a1, true);

            // B fragment: 4 packed code bytes = 8 nibbles -> 8 bit-exact E4M3FN bytes.
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(wc_row + (k0 >> 1));
            ferrite_f8_a bf;
            bf[0] = ferrite_w4nl_to_fp8_e4m3(packed & 0xFu)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 4) & 0xFu) << 8)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 8) & 0xFu) << 16)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 12) & 0xFu) << 24);
            bf[1] = ferrite_w4nl_to_fp8_e4m3((packed >> 16) & 0xFu)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 20) & 0xFu) << 8)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 24) & 0xFu) << 16)
                  | (ferrite_w4nl_to_fp8_e4m3((packed >> 28) & 0xFu) << 24);

            raw = ferrite_wmma_moe_down_fp8_step(af, bf, raw);
        }

        acc = fmaf(raw[0], comb, acc);
    }

    // A is row-broadcast, so acc == dot(mid, weight row out_row) on every lane l < 16
    // (the l >= 16 half holds the duplicate rows 8..15 of the same column).
    // One atomicAdd per hidden row: 16 per wave instead of 32.
    if (lane < 16u) {
        atomicAdd(&out_accum_f32[static_cast<uint64_t>(tok_id) * hidden_dim + out_row], acc * rw);
    }
}

// ---- Wave 23B: EXACT TrellisU4 MoE down — grid_tcq_decode semantics ------------------------
//
// ferrite_wmma_moe_w4nl_down_i8 stays intact for the existing tests. This twin decodes the real
// container's `ffn_down_exps` ([hidden=2048, inter=512], scheme=trellis u4 — NOT w4nl64a8h;
// the old uploader's raw-nibble-into-w4nl copy made all 10,240 down experts garbage) with the
// verified lq::grid_tcq_decode contract: per-COLUMN 16-bit state chains across rows inside
// tail-biting runs of kTcqRowsDown = 256 rows (the .rad trellis plane's block[0]); the state of
// (row r, column j) = codes (r-3..r, j), newest in the low nibble. The stored i8 LUT equals the
// MAD hash of every state (0/65536 mismatches on the live container).
//
// Geometry mirrors ferrite_wmma_moe_w4nl_down_i8: grid (hidden/64, n_slots), block 128 = 4 Wave32
// warps; each wave owns 16 hidden rows, lane l<16 owns row row_base + l. The A operand is the
// slot's mid_i8 vector row-broadcast, so acc[0] on lane l<16 IS the exact dot for that hidden
// row. INT8 WMMA (not the w4nl path's E4M3 convert): decoded values are integers in [-126, 126],
// exact in one signed byte, and the i32 accumulator is exact over a 128-K group (|sum| <= 128 *
// 126 * 127 < 2^24).
//
// Wave 32B — deterministic zero-atomic epilogue: the 8 routed slots of one token
// previously atomicAdd-ed into one shared [T, hidden] f32 accumulator in arbitrary
// CU completion order (the c=4/c=16 step-12 tie flip between " Germany" and
// " Portugal"). Each workgroup now plain-stores its weighted row into its OWN
// per-slot plane `out_slot_f32[slot * hidden + row]` (slot == blockIdx.y ==
// tok * top_k + k, no two workgroups share a row): zero atomics, zero contention,
// zero zeroing launch, and bit-identical output on every run. The ascending
// k = 0..7 fold happens in the HC-write consumers (`ferrite_hc_write_residual_f32_tok_slots`
// / `ferrite_hc_write_f32_and_grouped_rmsnorm_slots`, ferrite_perf_fused.hip).
//
// Fold (ferrite serving order): per 128-K group, raw i32 dots fold with colf[kb] *
// mid_scales[slot][kb]; the row's f32 scale and the slot weight meet the sum once at the
// atomicAdd. All three expert planes share ONE exp_stride_bytes, so any repacked expert
// stride works; exp_id is clamped & 255u.
//
// Requires inter_dim % 128 == 0 and hidden_dim % 64 == 0. Zero-spill rules (ADR 0003).
typedef int ferrite_i2v_d __attribute__((ext_vector_type(2)));     // i8 A/B operand: 2 VGPRs
typedef int ferrite_i8v_d __attribute__((ext_vector_type(8)));     // i32 accumulator: 8 VGPRs

// One 16x16x16 INT8 WMMA step, signed operands at the fp8 rate (same builtin as
// ferrite_wmma_fp8_gemm.hip's ferrite_wmma_i8_step; duplicated here so this file needs no
// cross-header typedef).
__device__ __forceinline__ ferrite_i8v_d ferrite_wmma_i8_step_down(ferrite_i2v_d a, ferrite_i2v_d b, ferrite_i8v_d c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_moe_trellis_u4_down_exact_i8(
    const int8_t* __restrict__ mid_i8,        // [n_slots, inter_dim] i8 activations
    const float* __restrict__ mid_scales,     // [n_slots, inter_dim / 128]
    const uint8_t* __restrict__ codes,        // expert-strided u4 nibble planes
    const float* __restrict__ row_scales,     // expert-strided per-hidden-row f32 scales
    const float* __restrict__ colf,           // expert-strided per-128-K f32 factors
    const int32_t* __restrict__ slot_exp_ids, // [n_slots]
    const float* __restrict__ slot_weights,   // [n_slots] router renormalized weights
    const int32_t* __restrict__ slot_tok_ids, // [n_slots] (Wave 32B: ABI only — the
                                              //  slot store no longer reads a token id)
    float* __restrict__ out_slot_f32,         // [n_slots, hidden_dim] f32 per-slot plane
    uint32_t hidden_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t slot = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t c = lane & 15u;              // tile column = hidden row within the wave's 16
    const uint32_t h = lane >> 4;               // K half: 8 of the 16 K per WMMA step

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const float rw = ferrite_readfirstlane_f32(slot_weights[slot]);

    const uint32_t out_row = blockIdx.x * 64u + wave * 16u + c;
    const uint32_t n_groups = inter_dim >> 7;   // 128-K groups

    const int8_t* x_row = mid_i8 + static_cast<uint64_t>(slot) * inter_dim;
    const float* xs_row = mid_scales + static_cast<uint64_t>(slot) * n_groups;

    const uint64_t code_row_bytes = static_cast<uint64_t>(inter_dim) >> 1;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_stride_bytes;
    const float* rs_exp = row_scales
        + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
    const float* cf_exp = colf
        + static_cast<uint64_t>(exp_id) * (exp_stride_bytes >> 2);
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

    float acc = 0.0f;

    #pragma unroll 1
    for (uint32_t kb = 0; kb < n_groups; ++kb) {
        // One fold factor per 128-K group: the block's shared colf factor times the
        // activation's per-128 scale (ferrite serving fold). colf == nullptr uses
        // 1.0f (the live container's scale.col is all-ones, so the runtime passes
        // nullptr and saves the stride-matched companion plane).
        const float factor = (colf != nullptr ? cf_exp[kb] : 1.0f) * xs_row[kb];
        ferrite_i8v_d raw = {0, 0, 0, 0, 0, 0, 0, 0};

        // Wave 36A: unroll 2 — paired W loads share one L2 latency exposure
        // (the Wave 35A grouped-M16 pattern).
        #pragma unroll 2
        for (uint32_t ks = 0; ks < 8u; ++ks) {   // 8 x 16-K steps = one 128-K group
            const uint32_t j0 = kb * 128u + ks * 16u + h * 8u;
            const uint32_t woff = j0 >> 3;   // word index: 8 codes per u32

            // A fragment: 8 int8 activations (row-broadcast trick: identical on every lane).
            const ferrite_i2v_d a_frag = *reinterpret_cast<const ferrite_i2v_d*>(x_row + j0);

            // B fragment: the lane's 8 decoded trellis values of hidden row out_row, K j0..j0+7.
            const uint32_t W0 = p0[woff];
            const uint32_t W1 = p1[woff];
            const uint32_t W2 = p2[woff];
            const uint32_t W3 = p3[woff];
            ferrite_i2v_d b;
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

            raw = ferrite_wmma_i8_step_down(a_frag, b, raw);
        }

        acc = fmaf(static_cast<float>(raw[0]), factor, acc);
    }

    // The row's f32 scale and the slot weight meet the sum once, at the store.
    // Wave 32B: a PLAIN store into this slot's own plane row (slot = blockIdx.y);
    // no atomicAdd — the deterministic ascending k = 0..top_k-1 fold happens in
    // the HC-write consumers (ferrite_perf_fused.hip `_slots` twins).
    if (lane < 16u) {
        out_slot_f32[static_cast<uint64_t>(slot) * hidden_dim + out_row] = acc * rs * rw;
    }
}

// Wave 23B: zero one f32 buffer on-GPU between layers (< 2 us at [8, 2048], no host sync).
// Grid-stride over 4-float vectors; grid (ceil(count/4/256), 1, 1) x 256 threads.
extern "C" __global__ __launch_bounds__(256)
void ferrite_zero_f32_buf(float* __restrict__ buf, uint32_t count) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < count; i += stride) {
        buf[i] = 0.0f;
    }
}
