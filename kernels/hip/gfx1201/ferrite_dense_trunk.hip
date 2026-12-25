#include "ferrite_common.h"

// RDNA4 (gfx1201) non-temporal streaming helpers (`TH_LOAD_NT`) for coalesced
// 512-byte/wave dense trunk weight loads (`1.22 GiB/step` across 40 layers):
// zero cross-iteration/cross-CTA reuse -> bypass MALL so hot DFlash2 weights
// and selected QSA KV pages stay resident in the 64 MiB Infinity Cache.
typedef uint32_t ferrite_dense_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ferrite_dense_load_nt_u4(const void* ptr) {
    const ferrite_dense_u4v v = __builtin_nontemporal_load(
        reinterpret_cast<const ferrite_dense_u4v*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint16_t ferrite_dense_load_nt_u16(const uint16_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

// Wave 10 Slice A — zero-spill dense trunk kernels for the Qwen4-35B-A3B
// projections that are NOT routed experts. Live `.rad` census
// (qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad): every dense trunk projection
// across all 40 layers is one of
//   affine i8 (per-128-K bf16 group scales, fwht128-rotated):
//     attn_k / attn_v [512, 2048], attn_output [2048, 4096] (10 QSA layers)
//     ssm_out [2048, 4096] (30 GDN layers)
//     ffn_gate_up_shexp [1024, 2048], ffn_down_shexp [2048, 512] (40 layers)
//   plain BF16:
//     ssm_ab [64, 2048] (30 GDN), qsa_qk [640, 2048] (10 QSA),
//     ffn_gate_shexp [1, 2048] (40 layers)
// All three kernels: __launch_bounds__(256) = 8 Wave32s, ONE wave per output
// row (or per 16 shared-expert outputs), 100% coalesced uint4 weight loads,
// signed __builtin_amdgcn_sudot4 for the i8 operands, one wave32_reduce_sum
// per row. Gate budget (ADR 0003): 0 B private segment, 0 VGPR/SGPR spills,
// <= 48 VGPRs. Grids:
//   ferrite_dense_i8_proj_bf16      (ceil(out_dim / 8), T, 1)
//   ferrite_shexp_i8_gate_up_silu_had (inter_dim / 128, T, 1)
//   ferrite_dense_bf16_proj         (ceil(out_dim / 8), T, 1)

// Cooperative dot over ONE weight row shared by all 32 lanes of a wave:
// every step reads 512 B of w_row + the matching 512 B of staged s_x, so a
// lane's 16 B never crosses a 128-weight scale group (g = step*4 + lane>>3).
// Returns the lane's partially folded dot; the caller reduces wave-wide.
template <uint32_t K_MAX, uint32_t XS_MAX>
__device__ __forceinline__ float ferrite_dense_row_i8_dot(
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    const int8_t (&s_x)[K_MAX],
    const float (&s_xs)[XS_MAX],
    uint32_t k_dim,
    uint32_t groups,
    uint32_t lane
) {
    float acc = 0.0f;
    // unroll 1: keeps the live VGPR set at one step (register budget).
    #pragma unroll 1
    for (uint32_t step = 0u; step * 512u < k_dim; ++step) {
        const uint32_t byte0 = step * 512u + lane * 16u;
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
        const uint4 xv = *reinterpret_cast<const uint4*>(s_x + byte0);
        const uint32_t g = step * 4u + (lane >> 3);
        const float comb = s_xs[g] * ferrite_bf16_to_f32(ws_row[g]);
        int32_t iacc = 0;
        // Signed int8 x int8: BOTH operand selects are always `true`.
        iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
        acc = fmaf(static_cast<float>(iacc), comb, acc);
    }
    return acc;
}

// affine i8 dense projection -> BF16 output: out[tok, row] =
// sum_g (x_scale[tok, g] * w_scale_bf16[row, g]) * dot128(x_i8, w_i8).
// Each wave owns ONE output row (row = blockIdx.x * 8 + wave); all 32 lanes
// stream w_i8[row, 0..k_dim) in coalesced uint4 (16 B = 512 B/wave) loads.
// k_dim is a multiple of 512 and <= 4096, so s_x[4096] (4 KiB LDS) stages the
// token's activations in ONE pass — no tiling, no second barrier.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_bf16(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim
) {
    __shared__ __align__(16) int8_t s_x[4096]; // k_dim <= 4096 in one pass
    __shared__ float s_xs[32];                 // k_dim / 128 <= 32

    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;

    // Cooperative staging: uint2 (8 B) loads, 2048 B per iteration.
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok) * k_dim;
    for (uint32_t b = tid * 8u; b < k_dim; b += 2048u) {
        *reinterpret_cast<uint2*>(s_x + b) = *reinterpret_cast<const uint2*>(x_row + b);
    }
    if (tid < groups) s_xs[tid] = x_scales[static_cast<uint64_t>(tok) * groups + tid];
    __syncthreads();

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(row) * groups;
    float acc = ferrite_dense_row_i8_dot<4096, 32>(w_row, ws_row, s_x, s_xs, k_dim, groups, lane);
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) {
        out_bf16[static_cast<uint64_t>(tok) * out_dim + row] = ferrite_f32_to_bf16(acc);
    }
}

// Shared-expert gate_up projection: SiLU(gate) * up * shexp_gate_scalar,
// then register-only FWHT-128 + symmetric per-128 int8 quantize. Each of the
// 8 waves computes 16 of this block's 128 outputs (128 / 8 = 16): row
// r = blk * 128 + wave * 16 + i is the GATE row, r + inter_dim the matching
// UP row; both dots stream coalesced uint4 with signed sudot4 over the
// staged activations. The 128 mid values land in s_mid[128]; wave 0 then
// loads v0..v3 = s_mid[lane * 4 + 0..3], runs ferrite_fwht128_wave32, symmetric
// INT8 quantizes (one scale per 128-output group) and writes out_i8 +
// out_scales. k_dim <= 2048 stages in one pass (s_x[2048] = 2 KiB LDS).
extern "C" __global__ __launch_bounds__(256)
void ferrite_shexp_i8_gate_up_silu_had(
    const int8_t* __restrict__ x_i8,             // [T, k_dim]
    const float* __restrict__ x_scales,          // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,     // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const float* __restrict__ shexp_gate_scalar, // [T] pre-computed sigmoid(ffn_gate_shexp . x) or 1.0
    int8_t* __restrict__ out_i8,                 // [T, inter_dim] FWHT-128 rotated i8
    float* __restrict__ out_scales,              // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim
) {
    __shared__ __align__(16) int8_t s_x[2048]; // k_dim <= 2048 in one pass
    __shared__ float s_xs[16];                 // k_dim / 128 <= 16
    __shared__ float s_mid[128];               // this block's SiLU(g)*u*shexp values

    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = k_dim / 128u;

    // Cooperative staging of the token's i8 activations + per-128-K scales.
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok) * k_dim;
    for (uint32_t b = tid * 8u; b < k_dim; b += 2048u) {
        *reinterpret_cast<uint2*>(s_x + b) = *reinterpret_cast<const uint2*>(x_row + b);
    }
    if (tid < groups) s_xs[tid] = x_scales[static_cast<uint64_t>(tok) * groups + tid];
    __syncthreads();

    const float shexp = ferrite_readfirstlane_f32(shexp_gate_scalar[tok]);

    // Each wave streams its 16 rows and stores every mid value straight into
    // its own s_mid region (wave w owns s_mid[w*16 .. w*16+16), disjoint ->
    // no intra-loop barrier; the single sync below hands the block to wave 0).
    // Direct LDS stores keep the live VGPR set at ONE row dot (<= 48 budget);
    // 16 held scalars measured 59 VGPR.
    #pragma unroll 1
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t r = blk * 128u + wave * 16u + i;
        const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r) * k_dim;
        const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r + inter_dim) * k_dim;
        const uint16_t* ws_gate = ws_gate_up_bf16 + static_cast<uint64_t>(r) * groups;
        const uint16_t* ws_up = ws_gate_up_bf16 + static_cast<uint64_t>(r + inter_dim) * groups;
        float g = wave32_reduce_sum(
            ferrite_dense_row_i8_dot<2048, 16>(w_gate, ws_gate, s_x, s_xs, k_dim, groups, lane));
        float u = wave32_reduce_sum(
            ferrite_dense_row_i8_dot<2048, 16>(w_up, ws_up, s_x, s_xs, k_dim, groups, lane));
        // SiLU(gate) * up * shared-expert gate scalar.
        s_mid[wave * 16u + i] = (g / (1.0f + __expf(-g))) * u * shexp;
    }
    __syncthreads();

    // Wave 0: lane l owns s_mid[l*4 .. l*4+3] -> FWHT-128 -> symmetric i8.
    if (wave == 0u) {
        float v0 = s_mid[lane * 4u + 0u];
        float v1 = s_mid[lane * 4u + 1u];
        float v2 = s_mid[lane * 4u + 2u];
        float v3 = s_mid[lane * 4u + 3u];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint64_t dst = static_cast<uint64_t>(tok) * inter_dim + blk * 128u + lane * 4u;
        out_i8[dst + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
        out_i8[dst + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
        out_i8[dst + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
        out_i8[dst + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(tok) * (inter_dim / 128u) + blk] = amax_safe / 127.0f;
        }
    }
}

// Plain BF16 dense projection -> f32 output: out[tok, row] = dot(w_bf16[row],
// x_bf16[tok]). Bank-conflict-free s_x[2112] staging (one pad float per
// 32-float row, exactly like the fast Wave 7 ferrite_router_topk8_fused): lane l
// reads s_x[8l + j + ((8l + j) >> 5)], putting all 32 lanes on distinct
// banks. One wave per output row; 100% coalesced uint4 BF16 weight reads
// (32 lanes x 16 B = 512 B per step); k_dim <= 2048 stages in one pass.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_bf16_proj(
    const uint16_t* __restrict__ x_bf16,        // [T, k_dim]
    const uint16_t* __restrict__ w_bf16,        // [out_dim, k_dim]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim
) {
    // s_x layout: 2048 floats + 1 pad float per 32-float row (2112 floats).
    __shared__ float s_x[2112];

    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;

    const uint16_t* x_row = x_bf16 + static_cast<uint64_t>(tok) * k_dim;
    // Cooperative staging: uint4 (16 B = 8 BF16) loads, 2048 elements per
    // iteration (k_dim <= 2048 -> exactly one iteration).
    const uint32_t vec_count = k_dim >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x_row)[tid];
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

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const uint16_t* w_row = w_bf16 + static_cast<uint64_t>(row) * k_dim;
    float dot = 0.0f;
    // unroll 1: one 256-element step live at a time (register budget).
    #pragma unroll 1
    for (uint32_t k = lane * 8u; k < k_dim; k += 256u) {
        const uint4 raw = reinterpret_cast<const uint4*>(w_row + k)[0];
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
        out_f32[static_cast<uint64_t>(tok) * out_dim + row] = dot;
    }
}

// ---------------------------------------------------------------------------
// Wave 22B — TrellisU5 dense projection (GDN `ssm_inz` / QSA `attn_qg`).
//
// Exact device contract (verified bit-for-bit against the reference
// `lq::grid_tcq_decode` on the real `.rad`, see quant_ref.rs tests):
//   * codes plane: row-major u5 bitstream, LSB-first, crow = k_dim*5/8 bytes
//     per output row, staged verbatim; row f32 scales ride right after it.
//   * the 16-bit trellis chain runs DOWN the columns (per K position) inside
//     tail-biting runs of 256 rows (`tcq_rows=256`):
//         state(r,j) = ((state(r-1,j) << 5) | code(r,j)) & 0xFFFF
//     seeded circularly from the run's last 4 codes, so the state entering
//     row r column j is (code(r-3,j)&1)<<15 | code(r-2,j)<<10 |
//     code(r-1,j)<<5 | code(r,j) with rows taken mod the run length.
//   * value = zero-LUT MAD hash `ferrite_trellis_mad_q(state, FERRITE_TRELLIS_A,
//     FERRITE_TRELLIS_B)` times the row's f32 scale; `scale.col` is all 1.0 on
//     the live container (verified) and is dropped by the uploader.
//   * the decoded values are the FWHT-128-ROTATED weights: they dot directly
//     with the rotated i8 activations this trunk already produces (the
//     rotation factor lives in the scale, `lq::grid_tcq_settle`).
//
// 32-bit window of the u5 code plane starting at bit `sh` (0..31) of the
// 4-byte-aligned pointer `p`: bits [sh, sh+32) of the little-endian stream,
// one aligned u32 pair + one funnel shift (covers the lane's 20-bit span and
// the state's bit-15 tap).
__device__ __forceinline__ uint32_t ferrite_trellis_u5_window(const uint8_t* __restrict__ p,
                                                         uint32_t sh) {
    const uint32_t lo = *reinterpret_cast<const uint32_t*>(p);
    if (sh == 0u) return lo;
    const uint32_t hi = *reinterpret_cast<const uint32_t*>(p + 4);
    return __builtin_amdgcn_alignbit(hi, lo, sh);
}

// One wave per output row: lane l owns columns 4l..4l+3 of each 128-K group
// (20 contiguous bits per row -> one u32 per row per group, 4 rows per
// group). Each decoded code is one umul24+mask+sudot4 hash; the four values
// pack into an i8x4 dword for a signed sudot4 against the staged s_x. LDS is
// the shared s_x[4096] + s_xs[32] only; zero LUT, zero private segment.
// Grid (ceil(out_dim / 8), T, 1); out_dim is a multiple of 256 on the live
// container (12288 / 8192 rows), and out_dim % 4 == 0 keeps tail rows inside
// full runs.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16(
    const int8_t* __restrict__ x_i8,     // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,  // [T, k_dim / 128]
    const uint8_t* __restrict__ trellis_u5, // codes plane [out_dim, crow]
    const float* __restrict__ row_scales,   // [out_dim] f32
    uint16_t* __restrict__ out_bf16,     // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim
) {
    __shared__ __align__(16) int8_t s_x[4096]; // k_dim <= 4096 in one pass
    __shared__ float s_xs[32];                 // k_dim / 128 <= 32

    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;

    // Cooperative staging of the token's rotated i8 activations + scales.
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok) * k_dim;
    for (uint32_t b = tid * 8u; b < k_dim; b += 2048u) {
        *reinterpret_cast<uint2*>(s_x + b) = *reinterpret_cast<const uint2*>(x_row + b);
    }
    if (tid < groups) s_xs[tid] = x_scales[static_cast<uint64_t>(tok) * groups + tid];
    __syncthreads();

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const float rs = ferrite_readfirstlane_f32(row_scales[row]);

    // Tail-biting run geometry: rows above row 0 of a run wrap to its end.
    const uint32_t crow = k_dim * 5u / 8u;
    const uint32_t run_first = row & ~255u;
    const uint32_t run_rows = min(256u, out_dim - run_first);
    const uint32_t pos = row - run_first;
    const uint64_t row_base = static_cast<uint64_t>(row) * crow;
    const uint64_t up1_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 1u) % run_rows) * crow;
    const uint64_t up2_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 2u) % run_rows) * crow;
    const uint64_t up3_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 3u) % run_rows) * crow;
    // Lane's 4 columns of a group start at bit 20*lane of its 640-bit span;
    // two aligned u32 fetches + one funnel shift cover the 20-bit span.
    const uint32_t bit0 = lane * 20u;
    const uint32_t word0 = bit0 >> 5u;
    const uint32_t sh = bit0 & 31u;

    float acc = 0.0f;
    // Wave 36A: unroll 2 — two groups' code-plane window loads issue together
    // so one L2 latency exposure covers two decode folds (the Wave 35A
    // grouped-M16 pattern; the trellis chain is serial ALU + load-bound).
    #pragma unroll 2
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t gb = g * 80u + word0 * 4u; // 640 bits = 80 B per group
        const uint32_t cur = ferrite_trellis_u5_window(trellis_u5 + row_base + gb, sh);
        const uint32_t p1 = ferrite_trellis_u5_window(trellis_u5 + up1_base + gb, sh);
        const uint32_t p2 = ferrite_trellis_u5_window(trellis_u5 + up2_base + gb, sh);
        const uint32_t p3 = ferrite_trellis_u5_window(trellis_u5 + up3_base + gb, sh);
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            // state = (code(r-3)<<15 | code(r-2)<<10 | code(r-1)<<5 | code(r))
            //         & 0xFFFF  -> only code(r-3)'s LSB survives the mask.
            const uint32_t s5 = 5u * m;
            const uint32_t code = (cur >> s5) & 31u;
            const uint32_t c1 = (p1 >> s5) & 31u;
            const uint32_t c2 = (p2 >> s5) & 31u;
            const uint32_t c3 = (p3 >> s5) & 1u; // LSB of code(r-3,j) = window bit 5m
            const uint32_t st = (c3 << 15u) | (c2 << 10u) | (c1 << 5u) | code;
            packed |= static_cast<uint32_t>(
                ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B) & 0xFF) << (8u * m);
        }
        const uint32_t xv = *reinterpret_cast<const uint32_t*>(s_x + g * 128u + lane * 4u);
        int32_t iacc = 0;
        iacc = __builtin_amdgcn_sudot4(true, packed, true, xv, iacc, false);
        acc = fmaf(static_cast<float>(iacc), s_xs[g] * rs, acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) {
        out_bf16[static_cast<uint64_t>(tok) * out_dim + row] = ferrite_f32_to_bf16(acc);
    }
}

// affine i8 dense projection -> F32 output: exact twin of
// ferrite_dense_i8_proj_bf16 above, writing float instead of BF16. Wave 22B
// dispatches the shared-expert down projection (`ffn_down_shexp`,
// AffineI8Bf16 [2048, 512]) here so `HcWriteFfn` receives exact f32.
// Grid (ceil(out_dim / 8), T, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_f32(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim
) {
    __shared__ __align__(16) int8_t s_x[4096]; // k_dim <= 4096 in one pass
    __shared__ float s_xs[32];                 // k_dim / 128 <= 32

    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;

    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok) * k_dim;
    for (uint32_t b = tid * 8u; b < k_dim; b += 2048u) {
        *reinterpret_cast<uint2*>(s_x + b) = *reinterpret_cast<const uint2*>(x_row + b);
    }
    if (tid < groups) s_xs[tid] = x_scales[static_cast<uint64_t>(tok) * groups + tid];
    __syncthreads();

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(row) * groups;
    float acc = ferrite_dense_row_i8_dot<4096, 32>(w_row, ws_row, s_x, s_xs, k_dim, groups, lane);
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) {
        out_f32[static_cast<uint64_t>(tok) * out_dim + row] = acc;
    }
}

// Shared-expert gate scalar: out[tok] = sigmoid(dot(w_bf16, x_bf16[tok]))
// for the plain BF16 `ffn_gate_shexp.weight` [1, 2048]. One block per token
// (grid (T, 1, 1), 256 threads): the token's row stages into padded LDS
// (bank pattern as ferrite_dense_bf16_proj), all 8 waves split K (256 elements
// per step), one block reduce, lane 0 of wave 0 writes the scalar. Zero
// private segment, <= 24 VGPRs.
extern "C" __global__ __launch_bounds__(256)
void ferrite_shexp_gate_sigmoid_bf16(
    const uint16_t* __restrict__ x_bf16, // [T, hidden_dim]
    const uint16_t* __restrict__ w_bf16, // [hidden_dim]
    float* __restrict__ out_f32,         // [T]
    uint32_t hidden_dim
) {
    __shared__ float s_x[2112]; // 2048 floats + 1 pad per 32-float row
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* x_row = x_bf16 + static_cast<uint64_t>(tok) * hidden_dim;
    const uint32_t vec_count = hidden_dim >> 3;
    if (tid < vec_count) {
        const uint4 raw = reinterpret_cast<const uint4*>(x_row)[tid];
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

    float dot = 0.0f;
    #pragma unroll 1
    for (uint32_t k = tid * 8u; k < hidden_dim; k += 2048u) {
        const uint4 raw = reinterpret_cast<const uint4*>(w_bf16 + k)[0];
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
    if (lane == 0u) s_red[wave] = dot;
    __syncthreads();
    if (tid == 0u) {
        float total = s_red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) total += s_red[w];
        out_f32[tok] = 1.0f / (1.0f + expf(-total));
    }
}

// ---------------------------------------------------------------------------
// Wave 30A — batched weight-sharing companions (T_TILE = 8, zero spill).
//
// The five single-token kernels above map `tok = blockIdx.y`, so a T-token
// launch re-reads EVERY dense weight row T times (~1.56 GiB x 16 = ~25 GiB
// at T = 16 on the live R9700). Each companion below stages up to
// T_TILE = 8 token rows in LDS and reads every weight row ONCE for the
// tile (`grid.y = ceil(T / 8)`; `t_cnt = min(8, t_total - blockIdx.y * 8)`).
// The per-token arithmetic is the single-token kernel's chain VERBATIM —
// same step order, same sudot4/fmaf folds, same wave32_reduce_sum — so the
// outputs are bit-exact (0.000e0) against the single-token kernel for every
// token. T = 1 never reaches these kernels (the exact tape keeps the
// single-token kernels at batch_t == 1). Gate budget: 0 B private segment,
// 0 VGPR/SGPR spills; `float acc[8]` stays in VGPRs (the token loop is
// fully unrolled, never dynamically indexed).
// ---------------------------------------------------------------------------

// Cooperative batched dot over ONE weight row shared by a tile of up to 8
// tokens: every step reads 512 B of w_row ONCE (coalesced, lane's 16 B never
// crosses a 128-weight scale group) + the matching 512 B of each staged
// token row, folding each token's i32 partial dot into acc[tt]. The token
// loop is fully unrolled (acc stays in VGPRs; rows past t_cnt hold staged
// garbage that is never stored). `#pragma unroll 1` on the step loop keeps
// the live VGPR set at one weight step + 8 accumulators.
template <uint32_t ROW_BYTES, uint32_t XS_N>
__device__ __forceinline__ void ferrite_dense_rows_i8_dot_batched(
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    const int8_t (&s_x)[8 * ROW_BYTES],
    const float (&s_xs)[8 * XS_N],
    uint32_t k_dim,
    uint32_t groups,
    uint32_t lane,
    float (&acc)[8]
) {
    // unroll 1: one weight step live at a time (register budget).
    #pragma unroll 1
    for (uint32_t step = 0; step * 512u < k_dim; ++step) {
        const uint32_t byte0 = step * 512u + lane * 16u;
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
        const uint32_t g = step * 4u + (lane >> 3);
        const float wsc = ferrite_bf16_to_f32(ws_row[g]);
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            // Signed int8 x int8: BOTH operand selects are always `true`.
            const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * ROW_BYTES + byte0);
            int32_t iacc = 0;
            iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
            acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * XS_N + g] * wsc, acc[tt]);
        }
    }
}

// Cooperative staging of one tile's t_cnt activation rows + per-128-K scales
// into the batched s_x/s_xs layout (row tt at byte offset tt * ROW_BYTES).
// Wave 34A: TT-templated (the tile width); TT = 8 keeps every existing form.
template <uint32_t TT, uint32_t ROW_BYTES, uint32_t XS_N>
__device__ __forceinline__ void ferrite_dense_stage_x_batched(
    int8_t (&s_x)[TT * ROW_BYTES],
    float (&s_xs)[TT * XS_N],
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    uint32_t t0,
    uint32_t t_cnt,
    uint32_t k_dim,
    uint32_t groups,
    uint32_t tid
) {
    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const int8_t* x_row = x_i8 + tok * k_dim;
        int8_t* s_row = s_x + tt * ROW_BYTES;
        // uint2 (8 B) loads, 2048 B per iteration (as the single-token twin).
        for (uint32_t b = tid * 8u; b < k_dim; b += 2048u) {
            *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
        }
        if (tid < groups) s_xs[tt * XS_N + tid] = x_scales[tok * groups + tid];
    }
}

// Wave 31A — chunked staging + dot for the 2048-column K-chunks of
// `ferrite_dense_i8_proj_bf16_batched`. The stage helper copies ONE chunk
// (256 threads x 8 B = 2048 B: a single uint2 per thread per token row)
// plus the chunk's 16 per-128-K scales; the dot helper folds the chunk's
// 512 B steps into acc[tt] with the SAME global step order, the same
// sudot4 folds and the same scale lookup as the one-pass
// `ferrite_dense_rows_i8_dot_batched`, so the acc[tt] chain is bit-identical
// (0.000e0) against the 32 KiB single-pass form.
__device__ __forceinline__ void ferrite_dense_stage_x_chunk_batched(
    int8_t (&s_x)[8 * 2048],
    float (&s_xs)[8 * 16],
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    uint32_t t0,
    uint32_t t_cnt,
    uint32_t k0,
    uint32_t k_dim,
    uint32_t groups,
    uint32_t tid
) {
    const uint32_t chunk = min(2048u, k_dim - k0);
    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const int8_t* x_row = x_i8 + tok * k_dim + k0;
        int8_t* s_row = s_x + tt * 2048u;
        for (uint32_t b = tid * 8u; b < chunk; b += 2048u) {
            *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
        }
        if (tid < chunk / 128u) s_xs[tt * 16u + tid] = x_scales[tok * groups + k0 / 128u + tid];
    }
}

__device__ __forceinline__ void ferrite_dense_rows_i8_dot_chunk_batched(
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    const int8_t (&s_x)[8 * 2048],
    const float (&s_xs)[8 * 16],
    uint32_t k0,
    uint32_t chunk,
    uint32_t lane,
    float (&acc)[8]
) {
    // unroll 1: one weight step live at a time (register budget), exactly
    // as the one-pass helper. `chunk` bounds the final short chunk.
    #pragma unroll 1
    for (uint32_t step = 0; step * 512u < chunk; ++step) {
        const uint32_t gstep = k0 / 512u + step;             // global 512 B step
        const uint32_t byte0 = gstep * 512u + lane * 16u;    // weight-row offset
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
        const uint32_t g = gstep * 4u + (lane >> 3);         // global scale group
        const float wsc = ferrite_bf16_to_f32(ws_row[g]);
        const uint32_t lbyte = step * 512u + lane * 16u;     // chunk-local offset
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            // Signed int8 x int8: BOTH operand selects are always `true`.
            const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048u + lbyte);
            int32_t iacc = 0;
            iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
            acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 16u + (g - k0 / 128u)] * wsc, acc[tt]);
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 38A operand types + the ONE exact i8 WMMA step: MOVED to
// ferrite_common.h (Wave 39C — the WMMA LM head bundle needs them too).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Wave 38C — EXACT INT8 WMMA bodies for the two affine-i8 batched dense
// twins (T_TILE = 16, in-place upgrade of the scalar sudot4 kernels).
//
// Same operand contract as `ferrite_dense_trellis_u5_proj_bf16_wmma` above,
// minus the trellis decode: `w_i8` is ALREADY int8_t[out_dim, k_dim], so
// the A operand is a plain 8-byte global read. Lane (c, h) loads
//   A: w_i8[row = tile + c][k0 + ks*16 + h*8 .. +7]   (uint2, 8 B)
//   B: s_x[c][k0 + ks*16 + h*8 .. +7]                 (uint2, LDS)
// and runs ONE `ferrite_w38_i8_step` per 16-K step. A 128-K group is 8 exact
// steps; |sum| <= 128 * 127 * 127 = 2,064,512 << 2^31, so the int32
// partials are EXACT (zero operand rounding — both planes are int8) and
// the scales fold ONCE per group:
//   acc[j] = fmaf((float)raw[j], wsc * s_xsc[c], acc[j])
// — the scalar twin's per-group fmaf chain with the group order preserved;
// the only difference vs the scalar kernel is the f32 association inside
// the per-group sum (exact i32 vs 32 per-lane partials).
//
// Block geometry is RUNTIME-GENERAL (the adjacent A/B in one binary):
// `__launch_bounds__(256)` accepts 128 or 256 threads; every row/staging
// index derives from `blockDim.x`, so 4-wave (64 rows/block, grid.x =
// ceil(out_dim / 64)) and 8-wave (128 rows/block, grid.x = ceil(out_dim /
// 128)) geometries both work. LDS: s_x[16 * 136] int8 (2,176 B, the
// proven bank-conflict-free pitch) + s_xsc[16] f32 = 2,240 B total.
// Rows past out_dim clamp to the last valid row (their accumulators are
// never stored); tokens past t_total clamp the same way.
// ---------------------------------------------------------------------------
template <bool F32_OUT>
__device__ __forceinline__ void ferrite_dense_i8_proj_wmma_batched_body(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    void* __restrict__ out,                     // [T, out_dim] bf16 (F32_OUT=false) or f32
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16 * 136];
    __shared__ float s_xsc[16];
    // Wave 38C: the block tile's per-row bf16 weight scales of the CURRENT
    // 128-K group (waves * 16 rows, <= 128). The fold needs the PER-SLOT
    // row scale s_ws[wave*16 + h*8 + j]; 8 scattered u16 global loads per
    // lane per group measured 0.38-0.72x of scalar — this cooperative
    // stage removes them.
    __shared__ uint16_t s_ws[128];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;   // tile row (A) / token (B)
    const uint32_t h = lane >> 4;    // K half: 8 of the 16 K per WMMA step

    const uint32_t waves = blockDim.x >> 5;      // 4 or 8 (runtime A/B)
    const uint32_t row = blockIdx.x * (waves * 16u) + wave * 16u + c;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    // Staging geometry: 16 chunks of 8 B per token row (256 chunks total);
    // any thread count covers them in 256 / blockDim.x passes. Rows past
    // t_cnt clamp to the last valid token (their accumulators never store).

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    // Tail-block rows past out_dim: clamp every weight read to the last
    // valid row; the store mask below drops them.
    const uint32_t row_c = min(row, out_dim - 1u);
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row_c) * k_dim;
    const uint32_t row_tile = blockIdx.x * (waves * 16u) + wave * 16u;
    const uint32_t row_block = blockIdx.x * (waves * 16u);

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage this group's 16 token rows x 128 K + the 16 activation
        // scales (uint2 8 B loads, blockDim.x threads per pass).
        for (uint32_t i = tid; i < 256u; i += blockDim.x) {
            const uint32_t srow = i >> 4;
            const uint32_t sc = (i & 15u) * 8u;
            const uint32_t smk = min(srow, t_cnt - 1u);
            const int8_t* src = x_i8 + (static_cast<uint64_t>(t0) + smk) * k_dim + k0 + sc;
            *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                *reinterpret_cast<const uint2*>(src);
        }
        if (tid < 16u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        // Stage the tile's per-row weight scales for this group (tail rows
        // clamp to the last valid row; the store mask drops their cells).
        for (uint32_t i = tid; i < waves * 16u; i += blockDim.x) {
            const uint32_t rs_i = min(row_block + i, out_dim - 1u);
            s_ws[i] = w_scales_bf16[static_cast<uint64_t>(rs_i) * groups + g];
        }
        __syncthreads();

        // One 128-K group = 8 exact i8 WMMA steps into the exact int32
        // accumulator. Wave 36A pattern: unroll 2 shares one L2 latency
        // exposure across paired W loads.
        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_row + k0 + ks * 16u + h * 8u);
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw = ferrite_w38_i8_step(af, bf, raw);
        }

        // One fold per 128-K group: slot j of lane (c, h) is
        // D[row = tile_base + h*8+j][token c] (the proven grouped-M16
        // contract — the SAME per-slot row mapping the TrellisU5 WMMA
        // kernel's fold uses). The row's bf16 scale therefore varies with
        // h*8+j (the staged s_ws[wave*16 + h*8 + j]); the token scale is
        // this lane's OWN s_xsc[c] (staged clamped past t_cnt; those
        // accumulators never store).
        const float xsc = s_xsc[c];
        const uint16_t* ws_row = s_ws + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            const float wsc = ferrite_bf16_to_f32(ws_row[row_j]);
            acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
        }
        __syncthreads();   // s_x / s_xsc re-stage next group
    }

    // Store: lane (c, h) slot j = out[token t0 + c][row tile_base + h*8 +
    // j] — eight CONSECUTIVE output rows of ONE token (the fp8 gemm's
    // token-major uint4 epilogue). Tokens past t_total never store; tail
    // rows clamp their stores.
    if (t0 + c < t_total) {
        const uint32_t row_base = blockIdx.x * (waves * 16u) + wave * 16u + h * 8u;
        if constexpr (F32_OUT) {
            float* dst = static_cast<float*>(out)
                + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = acc[j];
            }
        } else {
            uint16_t packed[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                packed[j] = ferrite_f32_to_bf16(acc[j]);
            }
            uint16_t* dst = static_cast<uint16_t*>(out)
                + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
            if (row_base + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                    *reinterpret_cast<const ferrite_w38_u4v*>(packed);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = packed[j];
                }
            }
        }
    }
}

// affine i8 dense projection -> BF16 output, batched twin of
// ferrite_dense_i8_proj_bf16 above. Wave 38C: the body is the EXACT INT8 WMMA
// kernel above (T_TILE = 16); the scalar sudot4 form stays compiled as
// `ferrite_dense_i8_proj_bf16_batched_scalar` for the adjacent A/B probe and
// the bit-exact parity leg. Grid (ceil(out_dim / (waves * 16)),
// ceil(t_total / 16), 1); block 256 (8 waves = 128 rows) or 128 (4 waves =
// 64 rows) — the probe picks the winner, the backend mirrors it.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_bf16_batched(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_dense_i8_proj_wmma_batched_body<false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_bf16, k_dim, out_dim, t_total);
}

// affine i8 dense projection -> F32 output, batched twin of
// ferrite_dense_i8_proj_f32 above (ExactShexpDown `ffn_down_shexp`). Wave 68B:
// for k_dim == 512 (the 40x/step production ExactShexpDown shape), stage all
// 4 groups of x_i8 + x_scales + w_scales once (1 barrier, 12,480 B LDS) and
// double-buffer direct uint2 weight loads (`a0`/`a1`) across unrolled groups
// (`B/A = 0.743-0.764` at T=6..32, bit-exact 0 diffs, 0 B priv, 0 spills).
// Non-512 shapes fall back cleanly to `ferrite_dense_i8_proj_wmma_batched_body<true>`.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_f32_batched(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    if (k_dim != 512u) {
        ferrite_dense_i8_proj_wmma_batched_body<true>(
            x_i8, x_scales, w_i8, w_scales_bf16, out_f32, k_dim, out_dim, t_total);
        return;
    }

    __shared__ __align__(16) int8_t s_x[4u * 16u * 136u];
    __shared__ float s_xsc[4u * 16u];
    __shared__ __align__(16) uint16_t s_ws[128u * 4u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint32_t waves = blockDim.x >> 5u;
    const uint32_t row_block = blockIdx.x * (waves * 16u);
    const uint32_t row = row_block + wave * 16u + c;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    for (uint32_t i = tid; i < 512u; i += blockDim.x) {
        const uint32_t srow = i >> 5u;
        const uint32_t g = (i >> 3u) & 3u;
        const uint32_t col = (i & 7u) << 4u;
        const uint32_t smk = min(srow, t_cnt - 1u);
        *reinterpret_cast<uint4*>(s_x + (g * 16u + srow) * 136u + col) =
            *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(t0) + smk) * 512u + g * 128u + col);
    }
    if (tid < 64u) {
        const uint32_t stok = min(tid >> 2u, t_cnt - 1u);
        const uint32_t sg = tid & 3u;
        s_xsc[(tid >> 2u) * 4u + sg] = x_scales[(static_cast<uint64_t>(t0) + stok) * 4u + sg];
    }
    for (uint32_t i = tid; i < waves * 16u; i += blockDim.x) {
        const uint32_t rs_i = min(row_block + i, out_dim - 1u);
        *reinterpret_cast<uint2*>(s_ws + i * 4u) =
            *reinterpret_cast<const uint2*>(w_scales_bf16 + static_cast<uint64_t>(rs_i) * 4u);
    }

    const uint32_t row_c = min(row, out_dim - 1u);
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row_c) * 512u;

    ferrite_w38_i2v a0[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        a0[ks] = *reinterpret_cast<const ferrite_w38_i2v*>(w_row + ks * 16u + h * 8u);
    }
    __syncthreads();

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    const uint16_t* ws_row = s_ws + wave * 16u * 4u;
    ferrite_w38_i2v a1[8];
    auto run_group = [&](uint32_t g, const ferrite_w38_i2v (&cur_a)[8], bool prefetch_nxt, ferrite_w38_i2v (&nxt_a)[8]) {
        if (prefetch_nxt) {
            const int8_t* np = w_row + (g + 1u) * 128u + h * 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                nxt_a[ks] = *reinterpret_cast<const ferrite_w38_i2v*>(np + ks * 16u);
            }
        }
        const int8_t* sx_g = s_x + (g * 16u + c) * 136u;
        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_g + ks * 16u + h * 8u);
            raw = ferrite_w38_i8_step(cur_a[ks], bf, raw);
        }
        const float xsc = s_xsc[c * 4u + g];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float wsc = ferrite_bf16_to_f32(ws_row[(h * 8u + j) * 4u + g]);
            acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    run_group(0u, a0, true, a1);
    run_group(1u, a1, true, a0);
    run_group(2u, a0, true, a1);
    run_group(3u, a1, false, a0);

    if (t0 + c < t_total) {
        const uint32_t row_base = row_block + wave * 16u + h * 8u;
        float* dst = out_f32 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (row_base + j < out_dim) dst[j] = acc[j];
        }
    }
}

// ===========================================================================
// Wave 81 — Wide-prefill T_TILE=64 exact INT8 WMMA affine-i8 dense projections
// (`ferrite_w81_dense_i8_proj_bf16_t64`, `ferrite_w81_dense_i8_proj_f32_t64`).
//
// Each 256-thread (8-wave) workgroup computes 128 output rows x 64 tokens
// (8 waves x 16 rows x 4 token tiles of 16), reusing each weight fragment
// across 4 INT8 WMMAs to cut weight reads 4x vs `ferrite_dense_i8_proj_*_batched`
// while preserving the exact per-128-K group scale fold order:
//   acc[mt][j] = fmaf((float)raw[mt][j], wsc * s_xsc[mt*16 + c], acc[mt][j]).
//
// LDS: double-buffered s_x[2][64 * 136] (bank-conflict-free 136-B pitch) +
// s_xsc[2][64] + s_ws[2][128] = 18,432 B -> ONLY 1 __syncthreads() per 128-K
// group (zero trailing barrier on the final group). Zero local arrays ->
// 0 B private segment, 0 VGPR/SGPR spills on gfx1201.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
// ===========================================================================
// Wave 81: LDS-only workgroup barrier (zero L0/L1 global cache invalidation).
__device__ __forceinline__ void ferrite_w81_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <bool F32_OUT>
__device__ __forceinline__ void ferrite_w81_dense_i8_proj_wmma_t64_body(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    void* __restrict__ out,                     // [T, out_dim] bf16 (F32_OUT=false) or f32
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPitch = 136u;
    constexpr uint32_t kTileBytes = 16u * kPitch; // 2176 B per 16-token tile
    __shared__ __align__(16) int8_t s_x[2u][64u * kPitch];
    __shared__ float s_xsc[2u][64u];
    __shared__ uint16_t s_ws[2u][128u];

    const uint32_t groups = k_dim >> 7u;
    const uint32_t t0 = ferrite_block_y() * 64u;
    if (t0 >= t_total || groups == 0u || out_dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;   // tile row (A) / token-in-tile (B)
    const uint32_t h = lane >> 4u;   // K half: 8 of the 16 K per WMMA step

    const uint32_t row_block = blockIdx.x * 128u;
    const uint32_t row = row_block + wave * 16u + c;
    const uint32_t row_c = min(row, out_dim - 1u);
    const uint32_t t_cnt = min(64u, t_total - t0);

    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row_c) * k_dim;

    // Cooperative staging: 256 threads x 2 uint4s = 512 uint4s = 64 rows x 128 B.
    const uint32_t srow0 = tid >> 3u;           // 0..31
    const uint32_t srow1 = srow0 + 32u;         // 32..63
    const uint32_t scol = (tid & 7u) << 4u;     // 0, 16, ..., 112
    const uint32_t smk0 = min(srow0, t_cnt - 1u);
    const uint32_t smk1 = min(srow1, t_cnt - 1u);

    auto stage_group = [&](uint32_t g, uint32_t slot) {
        const uint32_t k0 = g * 128u;
        const uint4 v0 = *reinterpret_cast<const uint4*>(
            x_i8 + (static_cast<uint64_t>(t0) + smk0) * k_dim + k0 + scol);
        const uint4 v1 = *reinterpret_cast<const uint4*>(
            x_i8 + (static_cast<uint64_t>(t0) + smk1) * k_dim + k0 + scol);
        uint2* dst0 = reinterpret_cast<uint2*>(s_x[slot] + srow0 * kPitch + scol);
        uint2* dst1 = reinterpret_cast<uint2*>(s_x[slot] + srow1 * kPitch + scol);
        dst0[0] = make_uint2(v0.x, v0.y);
        dst0[1] = make_uint2(v0.z, v0.w);
        dst1[0] = make_uint2(v1.x, v1.y);
        dst1[1] = make_uint2(v1.z, v1.w);
        if (tid < 64u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[slot][tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        if (tid >= 128u) {
            const uint32_t idx = tid - 128u;
            const uint32_t rs_i = min(row_block + idx, out_dim - 1u);
            s_ws[slot][idx] = w_scales_bf16[static_cast<uint64_t>(rs_i) * groups + g];
        }
    };

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    stage_group(0u, 0u);
    ferrite_w38_i2v af_next_g = *reinterpret_cast<const ferrite_w38_i2v*>(w_row + h * 8u);
    ferrite_w81_lds_barrier();

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t nxt = buf ^ 1u;
        const int8_t* wk = w_row + g * 128u + h * 8u;
        const int8_t* sx_base = s_x[buf] + c * kPitch + h * 8u;

        ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v raw2 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v raw3 = {0, 0, 0, 0, 0, 0, 0, 0};

        ferrite_w38_i2v af = af_next_g;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            ferrite_w38_i2v af_nxt = {0, 0};
            if (ks + 1u < 8u) {
                af_nxt = *reinterpret_cast<const ferrite_w38_i2v*>(wk + (ks + 1u) * 16u);
            }
            const uint32_t k_off = ks * 16u;
            const ferrite_w38_i2v bf0 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 0u * kTileBytes + k_off);
            const ferrite_w38_i2v bf1 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 1u * kTileBytes + k_off);
            const ferrite_w38_i2v bf2 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 2u * kTileBytes + k_off);
            const ferrite_w38_i2v bf3 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 3u * kTileBytes + k_off);
            raw0 = ferrite_w38_i8_step(af, bf0, raw0);
            raw1 = ferrite_w38_i8_step(af, bf1, raw1);
            raw2 = ferrite_w38_i8_step(af, bf2, raw2);
            raw3 = ferrite_w38_i8_step(af, bf3, raw3);
            if (ks + 1u < 8u) af = af_nxt;
            __builtin_amdgcn_sched_barrier(0);
        }

        const float xsc0 = s_xsc[buf][0u * 16u + c];
        const float xsc1 = s_xsc[buf][1u * 16u + c];
        const float xsc2 = s_xsc[buf][2u * 16u + c];
        const float xsc3 = s_xsc[buf][3u * 16u + c];
        const uint16_t* ws_row = s_ws[buf] + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float wsc = ferrite_bf16_to_f32(ws_row[h * 8u + j]);
            acc0[j] = fmaf(static_cast<float>(raw0[j]), wsc * xsc0, acc0[j]);
            acc1[j] = fmaf(static_cast<float>(raw1[j]), wsc * xsc1, acc1[j]);
            acc2[j] = fmaf(static_cast<float>(raw2[j]), wsc * xsc2, acc2[j]);
            acc3[j] = fmaf(static_cast<float>(raw3[j]), wsc * xsc3, acc3[j]);
        }

        if (g + 1u < groups) {
            stage_group(g + 1u, nxt);
            af_next_g = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_row + (g + 1u) * 128u + h * 8u);
            ferrite_w81_lds_barrier();
        }
    }

    const uint32_t row_base = row_block + wave * 16u + h * 8u;
    const bool vec_aligned = (row_base + 8u <= out_dim) &&
        (F32_OUT ? ((out_dim & 3u) == 0u) : ((out_dim & 7u) == 0u));

    auto store_tile = [&](uint32_t mt, const ferrite_w38_f32v& acc) {
        const uint32_t tok = t0 + mt * 16u + c;
        if (tok >= t_total) return;
        if constexpr (F32_OUT) {
            float* dst = static_cast<float*>(out)
                + static_cast<uint64_t>(tok) * out_dim + row_base;
            if (vec_aligned) {
                *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                *reinterpret_cast<float4*>(dst + 4u) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = acc[j];
                }
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(out)
                + static_cast<uint64_t>(tok) * out_dim + row_base;
            if (vec_aligned) {
                ferrite_w38_u4v p;
                p[0] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[0]))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[1])) << 16u);
                p[1] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[2]))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[3])) << 16u);
                p[2] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[4]))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[5])) << 16u);
                p[3] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[6]))
                     | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[7])) << 16u);
                *reinterpret_cast<ferrite_w38_u4v*>(dst) = p;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = ferrite_f32_to_bf16(acc[j]);
                }
            }
        }
    };

    store_tile(0u, acc0);
    store_tile(1u, acc1);
    store_tile(2u, acc2);
    store_tile(3u, acc3);
}

// Wide-prefill T_TILE=64 affine-i8 dense projection -> BF16 output.
// Same 8-arg ABI as `ferrite_dense_i8_proj_bf16_batched`.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_dense_i8_proj_bf16_t64(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w81_dense_i8_proj_wmma_t64_body<false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_bf16, k_dim, out_dim, t_total);
}

// Wide-prefill T_TILE=64 affine-i8 dense projection -> F32 output (ExactShexpDown).
// Same 8-arg ABI as `ferrite_dense_i8_proj_f32_batched`.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_dense_i8_proj_f32_t64(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w81_dense_i8_proj_wmma_t64_body<true>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_f32, k_dim, out_dim, t_total);
}

// ---------------------------------------------------------------------------
// Wave 38C — the PRE-38C scalar sudot4 batched bodies, kept compiled under
// `_scalar` names (NOT manifest entries; the gate stays at 95 kernels). The
// adjacent A/B probe and the bit-exact parity leg resolve them through
// `LoadedKernelTable::load_from_paths` on the dense-trunk bundle. Old
// geometry: grid (ceil(out_dim / 8), ceil(t_total / 8), 1), block 256.
// ---------------------------------------------------------------------------

// affine i8 dense projection -> BF16 output, scalar batched twin.
// Wave 31A form (2048-column K-chunks, s_x[8*2048] + s_xs[8*16] = 16.5 KiB LDS,
// acc[tt] fold order -> 0.000e0 bit-exact vs single-token).
// Wave 60C promotion: flattened uint4 bit-shift staging, pre-barrier step-0
// weight/scale prefetch, 1-step lookahead weight prefetch, and 4-token xv
// pairing with sched_barrier.
// Wave 73A (from Wave 68B): t_cnt <= 6 fast branch (6-token dot_step + 4-step
// weight hoist on 2048-col chunks) + trailing barrier skip on final K-chunk.
// Wave 76C: the FAST6 (<true>) dispatch is RETIRED (see the kernel entry
// comment); only the <false> lookahead body runs at every width.
template <uint32_t TB, uint32_t CNT>
__device__ __forceinline__ void ferrite_dense_i8_scalar_dot_sub(
    const int8_t* __restrict__ s_x,
    const float* __restrict__ s_xs,
    const uint4& wv,
    float wsc,
    uint32_t lbyte,
    uint32_t lg,
    float* acc
) {
    uint4 xv[CNT];
    float xs[CNT];
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        xv[t] = *reinterpret_cast<const uint4*>(s_x + (TB + t) * 2048u + lbyte);
        xs[t] = s_xs[(TB + t) * 16u + lg];
    }
    int32_t iv[CNT];
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        int32_t i = 0;
        i = __builtin_amdgcn_sudot4(true, wv.x, true, xv[t].x, i, false);
        i = __builtin_amdgcn_sudot4(true, wv.y, true, xv[t].y, i, false);
        i = __builtin_amdgcn_sudot4(true, wv.z, true, xv[t].z, i, false);
        i = __builtin_amdgcn_sudot4(true, wv.w, true, xv[t].w, i, false);
        iv[t] = i;
    }
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        acc[TB + t] = fmaf(static_cast<float>(iv[t]), xs[t] * wsc, acc[TB + t]);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <bool FAST6>
__device__ __forceinline__ void ferrite_dense_i8_scalar_dot_step(
    const int8_t* __restrict__ s_x,
    const float* __restrict__ s_xs,
    const uint4& wv,
    uint16_t ws_raw,
    uint32_t lbyte,
    uint32_t lg,
    float* acc
) {
    const float wsc = ferrite_bf16_to_f32(ws_raw);
    ferrite_dense_i8_scalar_dot_sub<0u, 4u>(s_x, s_xs, wv, wsc, lbyte, lg, acc);
    if constexpr (FAST6) {
        ferrite_dense_i8_scalar_dot_sub<4u, 2u>(s_x, s_xs, wv, wsc, lbyte, lg, acc);
    } else {
        ferrite_dense_i8_scalar_dot_sub<4u, 4u>(s_x, s_xs, wv, wsc, lbyte, lg, acc);
    }
}

template <bool FAST6>
__device__ __forceinline__ void ferrite_dense_i8_scalar_body(
    int8_t* __restrict__ s_x,
    float* __restrict__ s_xs,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t groups,
    uint32_t t0,
    uint32_t t_cnt,
    uint32_t row,
    bool row_valid,
    uint32_t tid,
    uint32_t lane
) {
    constexpr uint32_t N_ACC = FAST6 ? 6u : 8u;
    float acc[N_ACC];
    #pragma unroll
    for (uint32_t tt = 0u; tt < N_ACC; ++tt) acc[tt] = 0.0f;

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 2048u) {
        const uint32_t chunk = min(2048u, k_dim - k0);
        if (chunk == 2048u) {
            const uint32_t n_vec = t_cnt << 7u;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t tt = i >> 7u;
                const uint32_t col = (i & 127u) << 4u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                *reinterpret_cast<uint4*>(s_x + tt * 2048u + col) =
                    *reinterpret_cast<const uint4*>(x_i8 + tok * k_dim + k0 + col);
            }
            const uint32_t n_sc = t_cnt << 4u;
            if (tid < n_sc) {
                const uint32_t tt = tid >> 4u;
                const uint32_t sg = tid & 15u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                s_xs[tid] = x_scales[tok * groups + (k0 >> 7u) + sg];
            }

            if constexpr (FAST6) {
                uint4 wv0 = {0u, 0u, 0u, 0u}, wv1 = wv0, wv2 = wv0, wv3 = wv0;
                uint16_t ws0 = 0u, ws1 = 0u, ws2 = 0u, ws3 = 0u;
                if (row_valid) {
                    const int8_t* wk = w_row + k0 + lane * 16u;
                    const uint16_t* wsk = ws_row + (k0 >> 7u) + (lane >> 3u);
                    wv0 = *reinterpret_cast<const uint4*>(wk + 0u * 512u);
                    wv1 = *reinterpret_cast<const uint4*>(wk + 1u * 512u);
                    wv2 = *reinterpret_cast<const uint4*>(wk + 2u * 512u);
                    wv3 = *reinterpret_cast<const uint4*>(wk + 3u * 512u);
                    ws0 = wsk[0u];
                    ws1 = wsk[4u];
                    ws2 = wsk[8u];
                    ws3 = wsk[12u];
                }
                __syncthreads();
                if (row_valid) {
                    const uint32_t b_base = lane * 16u;
                    const uint32_t g_base = lane >> 3u;
                    ferrite_dense_i8_scalar_dot_step<true>(s_x, s_xs, wv0, ws0, b_base + 0u * 512u, g_base + 0u, acc);
                    ferrite_dense_i8_scalar_dot_step<true>(s_x, s_xs, wv1, ws1, b_base + 1u * 512u, g_base + 4u, acc);
                    ferrite_dense_i8_scalar_dot_step<true>(s_x, s_xs, wv2, ws2, b_base + 2u * 512u, g_base + 8u, acc);
                    ferrite_dense_i8_scalar_dot_step<true>(s_x, s_xs, wv3, ws3, b_base + 3u * 512u, g_base + 12u, acc);
                }
                if (k0 + 2048u < k_dim) __syncthreads();
                continue;
            }
        } else {
            const uint32_t vec_per_row = chunk >> 4u;
            const uint32_t n_vec = t_cnt * vec_per_row;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t tt = i / vec_per_row;
                const uint32_t col = (i - tt * vec_per_row) << 4u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                *reinterpret_cast<uint4*>(s_x + tt * 2048u + col) =
                    *reinterpret_cast<const uint4*>(x_i8 + tok * k_dim + k0 + col);
            }
            const uint32_t sc_per_row = chunk >> 7u;
            const uint32_t n_sc = t_cnt * sc_per_row;
            for (uint32_t i = tid; i < n_sc; i += 256u) {
                const uint32_t tt = i / sc_per_row;
                const uint32_t sg = i - tt * sc_per_row;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                s_xs[tt * 16u + sg] = x_scales[tok * groups + (k0 >> 7u) + sg];
            }
        }

        const uint32_t n_steps = (chunk + 511u) >> 9u;
        uint4 cur_wv = {0u, 0u, 0u, 0u};
        uint16_t cur_ws = 0u;
        if (row_valid && n_steps > 0u) {
            cur_wv = *reinterpret_cast<const uint4*>(w_row + k0 + lane * 16u);
            cur_ws = ws_row[(k0 >> 7u) + (lane >> 3u)];
        }
        __syncthreads();

        if (row_valid && n_steps > 0u) {
            #pragma unroll 1
            for (uint32_t step = 0u; step < n_steps; ++step) {
                uint4 nxt_wv = {0u, 0u, 0u, 0u};
                uint16_t nxt_ws = 0u;
                if (step + 1u < n_steps) {
                    const uint32_t ngstep = (k0 >> 9u) + step + 1u;
                    nxt_wv = *reinterpret_cast<const uint4*>(w_row + ngstep * 512u + lane * 16u);
                    nxt_ws = ws_row[ngstep * 4u + (lane >> 3u)];
                }
                const uint32_t lg = step * 4u + (lane >> 3u);
                ferrite_dense_i8_scalar_dot_step<FAST6>(s_x, s_xs, cur_wv, cur_ws, step * 512u + lane * 16u, lg, acc);
                cur_wv = nxt_wv;
                cur_ws = nxt_ws;
            }
        }
        if (k0 + 2048u < k_dim) __syncthreads();
    }

    if (row_valid) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < N_ACC; ++tt) {
            if (tt < t_cnt) {
                const float r = wave32_reduce_sum(acc[tt]);
                if (lane == 0u) {
                    out_bf16[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = ferrite_f32_to_bf16(r);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_bf16_batched_scalar(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048]; // ONE 2048-column K-chunk
    __shared__ float s_xs[8 * 16];                 // 16 scale groups per chunk

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    const bool row_valid = (row < out_dim);
    const int8_t* w_row = row_valid ? (w_i8 + static_cast<uint64_t>(row) * k_dim) : nullptr;
    const uint16_t* ws_row = row_valid ? (w_scales_bf16 + static_cast<uint64_t>(row) * groups) : nullptr;

    // Wave 76C: the Wave 73A `t_cnt <= 6` FAST6 dispatch is RETIRED. The
    // live Wave 75 --dflash2 verify measured T=5/T=6 at 16.6-17.2 ms vs
    // 10.1-11.6 ms at T=7/T=8; this branch is the ONLY T-dependent code
    // difference between those widths in the whole verify path (spec tape
    // kernel sequences are identical across T=4..8, graph keys are stable,
    // capture policy is uniform). The hoisted 4-step weight burst loses
    // under back-to-back hipGraph replay despite the isolated-row A/B win
    // the promotion measured. The Wave 60C lookahead body (<false>) runs
    // at EVERY width now: per-token accumulate order is unchanged, so the
    // bit-exact parity contract holds for every t_cnt.
    ferrite_dense_i8_scalar_body<false>(
        s_x, s_xs, x_i8, x_scales, w_row, ws_row, out_bf16,
        k_dim, out_dim, groups, t0, t_cnt, row, row_valid, tid, lane);
}

// Pre-Wave 60C scalar batched baseline (kept probe-only for w60c_probe A/B).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w60c_i8_scalar_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    if (row >= out_dim) return;
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(row) * groups;
    float acc[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;

    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 2048u) {
        ferrite_dense_stage_x_chunk_batched(s_x, s_xs, x_i8, x_scales, t0, t_cnt, k0, k_dim, groups, tid);
        __syncthreads();
        ferrite_dense_rows_i8_dot_chunk_batched(
            w_row, ws_row, s_x, s_xs, k0, min(2048u, k_dim - k0), lane, acc);
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        if (tt < t_cnt) {
            const float r = wave32_reduce_sum(acc[tt]);
            if (lane == 0u) {
                out_bf16[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = ferrite_f32_to_bf16(r);
            }
        }
    }
}

// ===========================================================================
// Wave 46B — probe-only dense-i8 scalar twin (NOT a manifest entry; the
// w46b_probe adjacent A/B decides). Same ABI + geometry as
// `ferrite_dense_i8_proj_bf16_batched_scalar` (grid (ceil(out_dim / 8),
// ceil(t_total / 8)), block 256, 16.5 KiB LDS); the ONLY change is the
// weight-load width: each lane reads TWO consecutive uint4 (32 codes) per
// step, halving the serial step count (k_dim 4096: 16 -> 8 steps) and
// doubling the in-flight global loads. The per-token acc[tt] fold order
// inside one lane is unchanged; only the wave-reduce input partitioning
// moves (16 -> 32 codes per lane partial), so parity is <= 1e-4 f32,
// not bit-exact.
// ===========================================================================
__device__ __forceinline__ void ferrite_w46b_dense_rows_i8_dot_chunk_v16(
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    const int8_t (&s_x)[8 * 2048],
    const float (&s_xs)[8 * 16],
    uint32_t k0,
    uint32_t chunk,
    uint32_t lane,
    float (&acc)[8]
) {
    // unroll 1: one 1024 B weight step live at a time (register budget).
    #pragma unroll 1
    for (uint32_t step = 0; step * 1024u < chunk; ++step) {
        const uint32_t gstep = k0 / 1024u + step;             // global 1024 B step
        const uint32_t byte0 = gstep * 1024u + lane * 32u;    // weight-row offset
        const uint4 wv0 = *reinterpret_cast<const uint4*>(w_row + byte0);
        const uint4 wv1 = *reinterpret_cast<const uint4*>(w_row + byte0 + 16u);
        const uint32_t g = gstep * 8u + (lane >> 2);          // global scale group
        const float wsc = ferrite_bf16_to_f32(ws_row[g]);
        const uint32_t lbyte = step * 1024u + lane * 32u;     // chunk-local offset
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            // Signed int8 x int8: BOTH operand selects are always `true`.
            const uint4 xv0 = *reinterpret_cast<const uint4*>(s_x + tt * 2048u + lbyte);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(s_x + tt * 2048u + lbyte + 16u);
            int32_t iacc = 0;
            iacc = __builtin_amdgcn_sudot4(true, wv0.x, true, xv0.x, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv0.y, true, xv0.y, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv0.z, true, xv0.z, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv0.w, true, xv0.w, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv1.x, true, xv1.x, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv1.y, true, xv1.y, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv1.z, true, xv1.z, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv1.w, true, xv1.w, iacc, false);
            acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 16u + (g - k0 / 128u)] * wsc, acc[tt]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w46b_dense_i8_scalar_v16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048]; // ONE 2048-column K-chunk
    __shared__ float s_xs[8 * 16];                 // 16 scale groups per chunk

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(row) * groups;
    float acc[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;

    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 2048u) {
        ferrite_dense_stage_x_chunk_batched(s_x, s_xs, x_i8, x_scales, t0, t_cnt, k0, k_dim, groups, tid);
        __syncthreads();
        ferrite_w46b_dense_rows_i8_dot_chunk_v16(
            w_row, ws_row, s_x, s_xs, k0, min(2048u, k_dim - k0), lane, acc);
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        if (tt < t_cnt) {
            const float r = wave32_reduce_sum(acc[tt]);
            if (lane == 0u) {
                out_bf16[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = ferrite_f32_to_bf16(r);
            }
        }
    }
}

// affine i8 dense projection -> F32 output, scalar batched twin (ExactShexpDown
// `ffn_down_shexp` [2048, 512], k_dim <= 512 in one pass: 4 KiB + 128 B LDS).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_i8_proj_f32_batched_scalar(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 512]; // k_dim <= 512 in one pass
    __shared__ float s_xs[8 * 4];                 // k_dim / 128 <= 4

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    ferrite_dense_stage_x_batched<8, 512, 4>(s_x, s_xs, x_i8, x_scales, t0, t_cnt, k_dim, groups, tid);
    __syncthreads();

    if (row >= out_dim) return;
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(row) * groups;
    float acc[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;
    ferrite_dense_rows_i8_dot_batched<512, 4>(w_row, ws_row, s_x, s_xs, k_dim, groups, lane, acc);
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        if (tt < t_cnt) {
            const float r = wave32_reduce_sum(acc[tt]);
            if (lane == 0u) {
                out_f32[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = r;
            }
        }
    }
}

// Wave 81: DPP/permlane Wave32 XOR primitives for bit-exact FWHT-128 & max
// reduction without ds_bpermute LDS traffic (identical math & butterfly order
// to ferrite_fwht128_wave32 / wave32_reduce_max).
__device__ __forceinline__ float ferrite_w81_dpp_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w81_dpp_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w81_dpp_xor4(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ferrite_w81_dpp_xor8(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_w81_dpp_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ferrite_w81_dpp_reduce_max(float v) {
    v = fmaxf(v, ferrite_w81_dpp_xor16(v));
    v = fmaxf(v, ferrite_w81_dpp_xor8(v));
    v = fmaxf(v, ferrite_w81_dpp_xor4(v));
    v = fmaxf(v, ferrite_w81_dpp_xor2(v));
    v = fmaxf(v, ferrite_w81_dpp_xor1(v));
    return v;
}

__device__ __forceinline__ void ferrite_w81_fwht128_dpp(
    float &v0, float &v1, float &v2, float &v3, uint32_t lane
) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    {
        const float s = (lane & 1u) ? -1.0f : 1.0f;
        float p0 = ferrite_w81_dpp_xor1(v0), p1 = ferrite_w81_dpp_xor1(v1);
        float p2 = ferrite_w81_dpp_xor1(v2), p3 = ferrite_w81_dpp_xor1(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2u) ? -1.0f : 1.0f;
        float p0 = ferrite_w81_dpp_xor2(v0), p1 = ferrite_w81_dpp_xor2(v1);
        float p2 = ferrite_w81_dpp_xor2(v2), p3 = ferrite_w81_dpp_xor2(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4u) ? -1.0f : 1.0f;
        float p0 = ferrite_w81_dpp_xor4(v0), p1 = ferrite_w81_dpp_xor4(v1);
        float p2 = ferrite_w81_dpp_xor4(v2), p3 = ferrite_w81_dpp_xor4(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8u) ? -1.0f : 1.0f;
        float p0 = ferrite_w81_dpp_xor8(v0), p1 = ferrite_w81_dpp_xor8(v1);
        float p2 = ferrite_w81_dpp_xor8(v2), p3 = ferrite_w81_dpp_xor8(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16u) ? -1.0f : 1.0f;
        float p0 = ferrite_w81_dpp_xor16(v0), p1 = ferrite_w81_dpp_xor16(v1);
        float p2 = ferrite_w81_dpp_xor16(v2), p3 = ferrite_w81_dpp_xor16(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

__device__ __forceinline__ void ferrite_w43a_shexp_wmma_body(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const float* __restrict__ shexp_gate_scalar,  // [T]
    int8_t* __restrict__ out_i8,                  // [T, inter_dim]
    float* __restrict__ out_scales,               // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16 * 136];
    __shared__ float s_xsc[16];
    __shared__ uint16_t s_wsg[128];   // wave-local gate row scales (this group)
    __shared__ uint16_t s_wsu[128];   // wave-local up row scales (this group)
    __shared__ __align__(16) float s_mid[16 * 128]; // per-token SiLU(g)*u*shexp plane

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;  // tile row (A) / token (B)
    const uint32_t h = lane >> 4;   // K half: 8 of the 16 K per WMMA step
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    if (t0 >= t_total) return;
    const uint32_t t_cnt = min(16u, t_total - t0);

    // This wave's 16 gate rows and their up partners (rows clamped past
    // inter_dim are never stored; the D mapping is wave-local).
    const uint32_t m0 = blockIdx.x * 128u + wave * 16u;   // mid index base
    const uint32_t r_g = m0 + c;                          // gate row (lane c)
    const uint32_t r_u = r_g + inter_dim;                 // up row
    const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r_g) * k_dim;
    const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r_u) * k_dim;

    float acc_g[8];
    float acc_u[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc_g[j] = 0.0f;
        acc_u[j] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage this group's 16 token rows x 128 K + the activation scales.
        for (uint32_t i = tid; i < 256u; i += 256u) {
            const uint32_t srow = i >> 4;
            const uint32_t sc = (i & 15u) * 8u;
            const uint32_t smk = min(srow, t_cnt - 1u);
            const int8_t* src = x_i8 + (static_cast<uint64_t>(t0) + smk) * k_dim + k0 + sc;
            *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                *reinterpret_cast<const uint2*>(src);
        }
        if (tid < 16u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        // Stage this wave's 16 gate + 16 up row scales for this group (the
        // fold needs the PER-SLOT row scale s_wsg[wave*16 + h*8 + j]).
        // Thread tid stages row (m0 + (tid & 15)) into slot (wave * 16 +
        // (tid & 15)); the two threads per slot write the same value.
        for (uint32_t i = tid; i < 256u; i += 256u) {
            const uint32_t slot = (wave * 16u) + (i & 15u);
            s_wsg[slot] = ws_gate_up_bf16[static_cast<uint64_t>(m0 + (i & 15u)) * groups + g];
            s_wsu[slot] = ws_gate_up_bf16[static_cast<uint64_t>(m0 + (i & 15u) + inter_dim) * groups + g];
        }
        ferrite_w81_lds_barrier();

        ferrite_w38_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_gate + k0 + ks * 16u + h * 8u);
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw_g = ferrite_w38_i8_step(af, bf, raw_g);
            const ferrite_w38_i2v cf = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_up + k0 + ks * 16u + h * 8u);
            raw_u = ferrite_w38_i8_step(cf, bf, raw_u);
        }

        const float xsc = s_xsc[c];
        const uint16_t* wsg = s_wsg + wave * 16u;
        const uint16_t* wsu = s_wsu + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc_g[j] = fmaf(static_cast<float>(raw_g[j]),
                            ferrite_bf16_to_f32(wsg[row_j]) * xsc, acc_g[j]);
            acc_u[j] = fmaf(static_cast<float>(raw_u[j]),
                            ferrite_bf16_to_f32(wsu[row_j]) * xsc, acc_u[j]);
        }
        if (g + 1u < groups) ferrite_w81_lds_barrier();
    }

    // SiLU(gate) * up * shexp scalar into the per-token s_mid plane (lane
    // (c, h) slot j = mid row wave*16 + h*8 + j of token c).
    if (t0 + c < t_total) {
        // The PER-LANE token scalar: c is this lane's own token column
        // (a readfirstlane broadcast would collapse every lane to token
        // t0's scalar — the T=4 debug caught the per-token ratio drift).
        const float shexp = shexp_gate_scalar[t0 + c];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = wave * 16u + h * 8u + j;   // wave-local mid index
            const float g = acc_g[j];
            const float u = acc_u[j];
            s_mid[c * 128u + m] = (g / (1.0f + __expf(-g))) * u * shexp;
        }
    }
    ferrite_w81_lds_barrier();

    // Wave 81: 8-wave parallel epilogue — every wave processes up to 2 tokens
    // (`tt = wave, wave + 8`) with bit-exact DPP FWHT-128 + DPP reduce_max and
    // a single coalesced uint32_t store per lane (4x fewer store ops, 8x
    // epilogue parallelism vs the serial wave-0 loop).
    const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave);
    #pragma unroll 1
    for (uint32_t tt = wave_u; tt < t_cnt; tt += 8u) {
        const float4 mv = *reinterpret_cast<const float4*>(s_mid + tt * 128u + lane * 4u);
        float v0 = mv.x;
        float v1 = mv.y;
        float v2 = mv.z;
        float v3 = mv.w;
        ferrite_w81_fwht128_dpp(v0, v1, v2, v3, lane);
        const float amax = ferrite_w81_dpp_reduce_max(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))));
        const uint32_t packed = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        const uint64_t dst = (static_cast<uint64_t>(t0) + tt) * inter_dim + blockIdx.x * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + dst) = packed;
        if (lane == 0u) {
            out_scales[(static_cast<uint64_t>(t0) + tt) * (inter_dim / 128u) + blockIdx.x] = amax_safe / 127.0f;
        }
    }
}

// ============================================================================
// Wave 61C — PROBE-ONLY shared-expert fused gate+gate_up baseline & candidates.
// ============================================================================

extern "C" __global__ __launch_bounds__(256)
void ferrite_w61c_shexp_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_gate_up_i8,
    const uint16_t* __restrict__ ws_gate_up_bf16,
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_gate_bf16,
    float* __restrict__ shexp_gate_scalar,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    __shared__ float s_gred[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t tt = 0u; tt < t_total; ++tt) {
        const uint4 raw_w = *reinterpret_cast<const uint4*>(w_gate_bf16 + tid * 8u);
        const uint4 raw_x = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<uint64_t>(tt) * k_dim + tid * 8u);
        float dot = 0.0f;
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w >> 16)), dot);
        dot = wave32_reduce_sum(dot);
        if (lane == 0u) s_gred[wave] = dot;
        __syncthreads();
        if (tid == 0u) {
            float total = s_gred[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) total += s_gred[w];
            shexp_gate_scalar[tt] = 1.0f / (1.0f + expf(-total));
        }
        __syncthreads();
    }
    ferrite_w43a_shexp_wmma_body(
        x_i8, x_scales, w_gate_up_i8, ws_gate_up_bf16, shexp_gate_scalar,
        out_i8, out_scales, k_dim, inter_dim, t_total);
}

// Shared-expert gate_up + SiLU + FWHT-128 + symmetric i8 quantize, batched
// twin of ferrite_shexp_i8_gate_up_silu_had above.
//
// Wave 43A re-geometry (w43a_probe leg 3, live R9700, best of 3x20,
// us/launch at T = 8/16/32): single 28.7/28.9/29.5; the Wave 30B
// 512-thread T_TILE = 8 form 30.8/30.1/30.1; the EXACT INT8 WMMA T_TILE = 16
// form (THE ROUTED BODY, shared `ferrite_w43a_shexp_wmma_body`) 20.5/23.2/23.1;
// the scalar T_TILE = 4 form 39.5/38.9/38.6. WMMA wins EVERY width
// (1.40x/1.25x/1.28x vs the single), so routing takes it at every batched
// width (T >= 2).
//
// Geometry: grid (inter_dim / 128, ceil(t_total / 16), 1), block 256 =
// 8 waves x 16 rows = 128 mid rows per workgroup. Per 128-K group the
// tile stages 16 token rows (s_x[16 * 136], the proven bank-conflict-free
// pitch) + the 16 activation scales + the wave's gate/up bf16 weight
// scales; eight ferrite_w38_i8_step calls produce the EXACT int32 D tiles and
// ONE fmaf per group folds (wsc * xsc) — the Wave 38C affine-i8 contract.
// The f32 association differs from the scalar twin's per-lane 16-element
// chain, so the parity leg carries the family's fold tolerance (the
// out_i8 codes stayed 0-diff and the out_scales max rel 1.3e-2-1.5e-2 on
// the real planes); wave 0 still owns the full 128-value s_mid group for
// the FWHT-128.
extern "C" __global__ __launch_bounds__(256)
void ferrite_shexp_i8_gate_up_silu_had_batched(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const float* __restrict__ shexp_gate_scalar,  // [T]
    int8_t* __restrict__ out_i8,                  // [T, inter_dim] FWHT-128 rotated i8
    float* __restrict__ out_scales,               // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    ferrite_w43a_shexp_wmma_body(
        x_i8, x_scales, w_gate_up_i8, ws_gate_up_bf16, shexp_gate_scalar,
        out_i8, out_scales, k_dim, inter_dim, t_total);
}

// ---------------------------------------------------------------------------
// Wave 52A — FUSED shared-expert gate + gate_up (w52a_probe leg 3 A/B).
//
// The routed chain launches ferrite_shexp_gate_sigmoid_bf16 (grid (T,1,1),
// ~4.7 us/launch at T=8, 40 launches/step) right before the batched
// WMMA gate_up only to produce the [T] sigmoid scalar plane. This twin
// computes that scalar INSIDE the gate_up workgroup — the standalone
// gate kernel's fold ORDER verbatim (per-thread 8-element fmaf chain
// over k = tid*8 .. +8, wave32_reduce_sum, the ascending s_red[0..7]
// sum, 1/(1+expf(-total))) — writes it to the SAME shexp_gate_f32 plane
// (the trace/oracle keep reading it), then runs the w43a WMMA body
// verbatim (which reads the plane per lane). The scalar is BIT-EXACT vs
// the standalone gate kernel and the body values are unchanged; the win
// is the 40 eliminated launches/step.
//
// Geometry: identical to the batched twin — grid (inter_dim / 128,
// ceil(t_total / 16), 1), block 256 — plus the in-kernel gate phase
// (t_total sequential token dots, 2 barriers each) before the body.
// hidden_dim == k_dim == 2048 on every routed tape (the gate kernel's
// single-pass 8-element shape).
// ---------------------------------------------------------------------------
// Wave 61C promotion (w61c_probe 5-round A/B: B/A ~ 0.54-0.57 at T=6, 8,
// 0/0/0 diffs bit-exact): parallelizes Phase 1 gate dots across t_total <= 8
// tokens (1 barrier instead of 2*T), stages all 16 K-groups of x_i8 + x_scales +
// coalesced uint4 gate/up bf16 scales once before the K loop (zero barriers
// inside the 16-group WMMA loop, unroll-8 b64 weight loads), and caches the
// sigmoid gate scalar in LDS. General fallback reuses the same LDS buffers.
extern "C" __global__ __launch_bounds__(256)
void ferrite_shexp_i8_gate_up_silu_had_fused(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const uint16_t* __restrict__ x_bf16,          // [T, hidden] raw gate input
    const uint16_t* __restrict__ w_gate_bf16,     // [hidden] ffn_gate_shexp
    float* __restrict__ shexp_gate_scalar,        // [T] OUT (the gate plane)
    int8_t* __restrict__ out_i8,                  // [T, inter_dim] FWHT-128 rotated i8
    float* __restrict__ out_scales,               // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16u * 8u * 136u];
    __shared__ float s_xsc[8u * 16u];
    __shared__ __align__(16) uint16_t s_wsg[128u * 16u];
    __shared__ __align__(16) uint16_t s_wsu[128u * 16u];
    __shared__ float s_gred[8u * 8u];
    __shared__ float s_shexp[8u];
    __shared__ float s_mid[8u * 128u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    if (t_total <= 8u && k_dim == 2048u) {
        const uint32_t t_cnt = t_total;

        // ---- Phase 1: parallel gate dot across all t_cnt <= 8 tokens ----
        {
            const uint4 raw_w = *reinterpret_cast<const uint4*>(w_gate_bf16 + tid * 8u);
            float dot[8];
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                if (tt < t_cnt) {
                    const uint4 raw_x = *reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<uint64_t>(tt) * 2048u + tid * 8u);
                    float d = 0.0f;
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x & 0xFFFFu)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x & 0xFFFFu)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x >> 16)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x >> 16)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y & 0xFFFFu)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y & 0xFFFFu)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y >> 16)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y >> 16)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z & 0xFFFFu)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z & 0xFFFFu)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z >> 16)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z >> 16)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w & 0xFFFFu)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w & 0xFFFFu)), d);
                    d = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w >> 16)),
                             ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w >> 16)), d);
                    dot[tt] = d;
                }
            }
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                if (tt < t_cnt) {
                    const float r = wave32_reduce_sum(dot[tt]);
                    if (lane == 0u) s_gred[tt * 8u + wave] = r;
                }
            }
        }

        // ---- Stage ALL x_i8, x_scales, wsg, wsu before the single barrier ----
        {
            const uint32_t n_vec = t_cnt << 7u;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t srow = i >> 7u;
                const uint32_t g = (i >> 3u) & 15u;
                const uint32_t col = (i & 7u) * 16u;
                *reinterpret_cast<uint4*>(s_x + (g * 8u + srow) * 136u + col) =
                    *reinterpret_cast<const uint4*>(
                        x_i8 + static_cast<uint64_t>(srow) * 2048u + g * 128u + col);
            }
            const uint32_t n_sc = t_cnt << 4u;
            if (tid < n_sc) s_xsc[tid] = x_scales[tid];
            const uint32_t r_i = blockIdx.x * 128u + (tid >> 1u);
            const uint32_t g0_ws = (tid & 1u) * 8u;
            *reinterpret_cast<uint4*>(s_wsg + (tid >> 1u) * 16u + g0_ws) =
                *reinterpret_cast<const uint4*>(ws_gate_up_bf16 + static_cast<uint64_t>(r_i) * 16u + g0_ws);
            *reinterpret_cast<uint4*>(s_wsu + (tid >> 1u) * 16u + g0_ws) =
                *reinterpret_cast<const uint4*>(ws_gate_up_bf16 + static_cast<uint64_t>(r_i + inter_dim) * 16u + g0_ws);
        }
        __syncthreads();

        if (tid < t_cnt) {
            float total = s_gred[tid * 8u + 0u];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) total += s_gred[tid * 8u + w];
            const float g_val = 1.0f / (1.0f + expf(-total));
            shexp_gate_scalar[tid] = g_val;
            s_shexp[tid] = g_val;
        }

        // ---- Phase 2: ZERO barriers inside the 16-group K loop ----
        const uint32_t m0 = blockIdx.x * 128u + wave * 16u;
        const uint32_t r_g = m0 + c;
        const uint32_t r_u = r_g + inter_dim;
        const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r_g) * 2048u;
        const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r_u) * 2048u;

        float acc_g[8];
        float acc_u[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_g[j] = 0.0f;
            acc_u[j] = 0.0f;
        }

        const uint16_t* wsg_row = s_wsg + (wave * 16u) * 16u;
        const uint16_t* wsu_row = s_wsu + (wave * 16u) * 16u;
        const uint32_t c_clamped = min(c, t_cnt - 1u);

        #pragma unroll 1
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint32_t k0 = g * 128u;
            const int8_t* sx_g = s_x + (g * 8u + c_clamped) * 136u;
            ferrite_w38_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 8
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(
                    w_gate + k0 + ks * 16u + h * 8u);
                const ferrite_w38_i2v cf = *reinterpret_cast<const ferrite_w38_i2v*>(
                    w_up + k0 + ks * 16u + h * 8u);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                    sx_g + ks * 16u + h * 8u);
                raw_g = ferrite_w38_i8_step(af, bf, raw_g);
                raw_u = ferrite_w38_i8_step(cf, bf, raw_u);
            }
            const float xsc = s_xsc[c_clamped * 16u + g];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc_g[j] = fmaf(static_cast<float>(raw_g[j]),
                                ferrite_bf16_to_f32(wsg_row[row_j * 16u + g]) * xsc, acc_g[j]);
                acc_u[j] = fmaf(static_cast<float>(raw_u[j]),
                                ferrite_bf16_to_f32(wsu_row[row_j * 16u + g]) * xsc, acc_u[j]);
            }
        }

        __syncthreads();
        if (c < t_cnt) {
            const float shexp = s_shexp[c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = wave * 16u + h * 8u + j;
                const float g = acc_g[j];
                const float u_val = acc_u[j];
                s_mid[c * 128u + m] = (g / (1.0f + __expf(-g))) * u_val * shexp;
            }
        }
        __syncthreads();

        if (wave == 0u) {
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                if (tt < t_cnt) {
                    float v0 = s_mid[tt * 128u + lane * 4u + 0u];
                    float v1 = s_mid[tt * 128u + lane * 4u + 1u];
                    float v2 = s_mid[tt * 128u + lane * 4u + 2u];
                    float v3 = s_mid[tt * 128u + lane * 4u + 3u];
                    ferrite_fwht128_wave32(v0, v1, v2, v3);
                    const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    const float amax_safe = fmaxf(amax, 1e-12f);
                    const float inv_s = 127.0f / amax_safe;
                    const uint64_t dst = static_cast<uint64_t>(tt) * inter_dim + blockIdx.x * 128u + lane * 4u;
                    out_i8[dst + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
                    out_i8[dst + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
                    out_i8[dst + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
                    out_i8[dst + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
                    if (lane == 0u) {
                        out_scales[static_cast<uint64_t>(tt) * (inter_dim / 128u) + blockIdx.x] = amax_safe / 127.0f;
                    }
                }
            }
        }
        return;
    }

    // ---- General fallback (t_total > 8 or k_dim != 2048), reusing the same LDS ----
    for (uint32_t tt = 0u; tt < t_total; ++tt) {
        const uint4 raw_w = *reinterpret_cast<const uint4*>(w_gate_bf16 + tid * 8u);
        const uint4 raw_x = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<uint64_t>(tt) * k_dim + tid * 8u);
        float dot = 0.0f;
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.x >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.x >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.y >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.y >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.z >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.z >> 16)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w & 0xFFFFu)), dot);
        dot = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(raw_w.w >> 16)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(raw_x.w >> 16)), dot);
        dot = wave32_reduce_sum(dot);
        if (lane == 0u) s_gred[wave] = dot;
        __syncthreads();
        if (tid == 0u) {
            float total = s_gred[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) total += s_gred[w];
            shexp_gate_scalar[tt] = 1.0f / (1.0f + expf(-total));
        }
        __syncthreads();
    }

    const uint32_t groups = k_dim / 128u;
    const uint32_t t0_blk = ferrite_block_y() * 16u;
    const uint32_t t_end = min(16u, t_total - t0_blk);
    const uint32_t m0 = blockIdx.x * 128u + wave * 16u;
    const uint32_t r_g = m0 + c;
    const uint32_t r_u = r_g + inter_dim;
    const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r_g) * k_dim;
    const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r_u) * k_dim;

    for (uint32_t t_off = 0u; t_off < t_end; t_off += 8u) {
        const uint32_t t_cnt = min(8u, t_end - t_off);
        const uint32_t t0 = t0_blk + t_off;
        float acc_g[8];
        float acc_u[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_g[j] = 0.0f;
            acc_u[j] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t k0 = g * 128u;
            for (uint32_t i = tid; i < 128u; i += 256u) {
                const uint32_t srow = i >> 4u;
                const uint32_t sc = (i & 15u) * 8u;
                const uint32_t smk = min(srow, t_cnt - 1u);
                *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                    *reinterpret_cast<const uint2*>(
                        x_i8 + (static_cast<uint64_t>(t0) + smk) * k_dim + k0 + sc);
            }
            if (tid < 8u) {
                const uint32_t stok = min(tid, t_cnt - 1u);
                s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
            }
            for (uint32_t i = tid; i < 256u; i += 256u) {
                const uint32_t slot = (wave * 16u) + (i & 15u);
                s_wsg[slot] = ws_gate_up_bf16[static_cast<uint64_t>(m0 + (i & 15u)) * groups + g];
                s_wsu[slot] = ws_gate_up_bf16[static_cast<uint64_t>(m0 + (i & 15u) + inter_dim) * groups + g];
            }
            __syncthreads();
            ferrite_w38_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(w_gate + k0 + ks * 16u + h * 8u);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(s_x + min(c, t_cnt - 1u) * 136u + ks * 16u + h * 8u);
                raw_g = ferrite_w38_i8_step(af, bf, raw_g);
                const ferrite_w38_i2v cf = *reinterpret_cast<const ferrite_w38_i2v*>(w_up + k0 + ks * 16u + h * 8u);
                raw_u = ferrite_w38_i8_step(cf, bf, raw_u);
            }
            const float xsc = s_xsc[min(c, t_cnt - 1u)];
            const uint16_t* wsg = s_wsg + wave * 16u;
            const uint16_t* wsu = s_wsu + wave * 16u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                acc_g[j] = fmaf(static_cast<float>(raw_g[j]), ferrite_bf16_to_f32(wsg[row_j]) * xsc, acc_g[j]);
                acc_u[j] = fmaf(static_cast<float>(raw_u[j]), ferrite_bf16_to_f32(wsu[row_j]) * xsc, acc_u[j]);
            }
            __syncthreads();
        }
        if (c < t_cnt) {
            const float shexp = shexp_gate_scalar[t0 + c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = wave * 16u + h * 8u + j;
                const float g = acc_g[j];
                s_mid[c * 128u + m] = (g / (1.0f + __expf(-g))) * acc_u[j] * shexp;
            }
        }
        __syncthreads();
        if (wave == 0u) {
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                if (tt < t_cnt) {
                    float v0 = s_mid[tt * 128u + lane * 4u + 0u];
                    float v1 = s_mid[tt * 128u + lane * 4u + 1u];
                    float v2 = s_mid[tt * 128u + lane * 4u + 2u];
                    float v3 = s_mid[tt * 128u + lane * 4u + 3u];
                    ferrite_fwht128_wave32(v0, v1, v2, v3);
                    const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    const float amax_safe = fmaxf(amax, 1e-12f);
                    const float inv_s = 127.0f / amax_safe;
                    const uint64_t dst = (static_cast<uint64_t>(t0) + tt) * inter_dim + blockIdx.x * 128u + lane * 4u;
                    out_i8[dst + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
                    out_i8[dst + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
                    out_i8[dst + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
                    out_i8[dst + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
                    if (lane == 0u) {
                        out_scales[(static_cast<uint64_t>(t0) + tt) * (inter_dim / 128u) + blockIdx.x] = amax_safe / 127.0f;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Wave 43A — HIGH-PARALLELISM shexp gate_up probe twins (probe-only; NOT
// manifest entries; w43a_probe resolves them through load_from_paths on
// this bundle, and the winner re-bodies the manifest kernel in place).
//
// Why the Wave 30B/32B/40A batched twin lost: inter_dim = 512 gives only
// 4 FWHT-128 groups, so grid (4, ceil(T/8)) = 4 blocks at T=8 — 94% of
// the 64 CUs idle (latency-bound; the single kernel's grid (4, T) wins by
// CU count alone). Both twins keep the weight sharing AND raise the block
// count; the single twin's per-row fold order decides the parity contract.
//
//   ferrite_w43a_shexp_wmma16 — EXACT INT8 WMMA, T_TILE = 16, grid
//     (8, ceil(T/16)), block 256 (8 waves x 16 rows = 128 rows/block,
//     grid.x = 1024 / 128). The fold is the Wave 38C affine-i8 contract:
//     exact int32 per-128-K-group partials, one fmaf per group — the
//     f32 ASSOCIATION differs from the scalar twin's per-lane 16-element
//     chain, so this twin carries the projection family's fold-tolerance
//     parity leg, not the bit-exact leg.
//   ferrite_w43a_shexp_tt4 — scalar sudot4, T_TILE = 4, grid (4, ceil(T/4)),
//     block 512 (16 waves x 8 rows). Per-token row folds are the single
//     twin's verbatim -> 0.000e0 bit-exact (the Wave 30A companion's
//     contract, doubled blocks).
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(256)
void ferrite_w43a_shexp_wmma16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_gate_up_i8,
    const uint16_t* __restrict__ ws_gate_up_bf16,
    const float* __restrict__ shexp_gate_scalar,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    ferrite_w43a_shexp_wmma_body(
        x_i8, x_scales, w_gate_up_i8, ws_gate_up_bf16, shexp_gate_scalar,
        out_i8, out_scales, k_dim, inter_dim, t_total);
}

// One staged token row's cooperative dot: the ferrite_dense_row_i8_dot body
// with a POINTER base (the batched row stride — every step's lane 16 B
// stays inside ONE 128-weight scale group, as the single twin).
__device__ __forceinline__ float ferrite_w43a_row_i8_dot(
    const int8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    const int8_t* __restrict__ s_x_row,
    const float* __restrict__ s_xs_row,
    uint32_t k_dim,
    uint32_t groups,
    uint32_t lane
) {
    float acc = 0.0f;
    // unroll 1: one weight step live at a time (register budget).
    #pragma unroll 1
    for (uint32_t step = 0u; step * 512u < k_dim; ++step) {
        const uint32_t byte0 = step * 512u + lane * 16u;
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
        const uint4 xv = *reinterpret_cast<const uint4*>(s_x_row + byte0);
        const uint32_t g = step * 4u + (lane >> 3);
        const float comb = s_xs_row[g] * ferrite_bf16_to_f32(ws_row[g]);
        int32_t iacc = 0;
        // Signed int8 x int8: BOTH operand selects are always `true`.
        iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
        iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
        acc = fmaf(static_cast<float>(iacc), comb, acc);
    }
    return acc;
}

// Scalar sudot4 twin (T_TILE = 4): the single-token kernel's per-row fold
// verbatim, four tokens per workgroup (the Wave 30A companion's contract
// with doubled blocks). One weight row read per 4-token tile.
extern "C" __global__ __launch_bounds__(512)
void ferrite_w43a_shexp_tt4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_gate_up_i8,
    const uint16_t* __restrict__ ws_gate_up_bf16,
    const float* __restrict__ shexp_gate_scalar,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[4 * 2048]; // k_dim <= 2048 per token
    __shared__ float s_xs[4 * 16];
    __shared__ float s_mid[4 * 128];

    const uint32_t blk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 4u;
    const uint32_t t_cnt = min(4u, t_total - t0);

    ferrite_dense_stage_x_batched<4, 2048, 16>(s_x, s_xs, x_i8, x_scales, t0, t_cnt, k_dim, groups, tid);
    __syncthreads();

    // Each of the 16 waves streams its 8 gate/up row pairs of the tile ONCE
    // and folds every staged token against them (the single twin's row dot
    // verbatim per token; wave w owns s_mid[tt * 128 + w * 8 .. +8), disjoint).
    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t r = blk * 128u + wave * 8u + i;
        const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r) * k_dim;
        const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r + inter_dim) * k_dim;
        const uint16_t* ws_gate = ws_gate_up_bf16 + static_cast<uint64_t>(r) * groups;
        const uint16_t* ws_up = ws_gate_up_bf16 + static_cast<uint64_t>(r + inter_dim) * groups;
        #pragma unroll 1
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            const float g = wave32_reduce_sum(
                ferrite_w43a_row_i8_dot(w_gate, ws_gate, s_x + tt * 2048u, s_xs + tt * 16u, k_dim, groups, lane));
            const float u = wave32_reduce_sum(
                ferrite_w43a_row_i8_dot(w_up, ws_up, s_x + tt * 2048u, s_xs + tt * 16u, k_dim, groups, lane));
            const float shexp = ferrite_readfirstlane_f32(shexp_gate_scalar[t0 + tt]);
            // SiLU(gate) * up * shared-expert gate scalar (as the twin).
            s_mid[tt * 128u + wave * 8u + i] = (g / (1.0f + __expf(-g))) * u * shexp;
        }
    }
    __syncthreads();

    // Wave 0: per token, lane l owns s_mid[tt * 128 + l * 4 .. +3] ->
    // FWHT-128 -> symmetric i8 (the single-token epilogue, per token).
    if (wave == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 4u; ++tt) {
            if (tt < t_cnt) {
                float v0 = s_mid[tt * 128u + lane * 4u + 0u];
                float v1 = s_mid[tt * 128u + lane * 4u + 1u];
                float v2 = s_mid[tt * 128u + lane * 4u + 2u];
                float v3 = s_mid[tt * 128u + lane * 4u + 3u];
                ferrite_fwht128_wave32(v0, v1, v2, v3);
                const float amax = wave32_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float amax_safe = fmaxf(amax, 1e-12f);
                const float inv_s = 127.0f / amax_safe;
                const uint64_t dst = (static_cast<uint64_t>(t0) + tt) * inter_dim + blk * 128u + lane * 4u;
                out_i8[dst + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
                out_i8[dst + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
                out_i8[dst + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
                out_i8[dst + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
                if (lane == 0u) {
                    out_scales[(static_cast<uint64_t>(t0) + tt) * (inter_dim / 128u) + blk] = amax_safe / 127.0f;
                }
            }
        }
    }
}

// TrellisU5 dense projection (GDN `ssm_inz` / QSA `attn_qg`), batched twin
// of ferrite_dense_trellis_u5_proj_bf16 above: each column-chained weight is
// decoded ONCE per 128-K group and folded against every staged token row.
// The per-token accumulation is the single-token kernel's
// `fmaf(iacc, s_xs[g] * rs, acc)` chain verbatim (bit-exact); the
// tail-biting run geometry is unchanged.
//
// Wave 34A — TT-templated with K-CHUNKED staging: the tile stages
// TT token rows in 1024-column K-chunks (s_x[TT*1024] + s_xs[TT*8];
// TT = 8 -> 8.5 KiB, TT = 16 -> 16.5 KiB LDS — the one-pass 2048-column
// form measured 0.81x at TT = 16 because 33 KiB cut the per-CU
// workgroup occupancy). The chunk loop keeps the acc[tt] fold order of
// the one-pass form (g ascends across chunks) -> 0.000e0 bit-exact, and
// every trellis column still decodes ONCE per tile: the `_batched_t16`
// twin runs grid.y = 1 at T = 16 (the T_TILE = 8 twin runs grid.y = 2
// and re-decodes the whole code plane per tile — the trellis hash chain
// is ALU work, not cache traffic, so the second tile pays it again).
template <uint32_t TT>
__device__ __forceinline__ void ferrite_trellis_u5_proj_bf16_batched_body(
    const int8_t* __restrict__ x_i8,     // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,  // [T, k_dim / 128]
    const uint8_t* __restrict__ trellis_u5, // codes plane [out_dim, crow]
    const float* __restrict__ row_scales,   // [out_dim] f32
    uint16_t* __restrict__ out_bf16,     // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    // K-chunked staging: 1024 columns = 8 scale groups per chunk.
    __shared__ __align__(16) int8_t s_x[TT * 1024];
    __shared__ float s_xs[TT * 8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * TT;
    const uint32_t t_cnt = min(TT, t_total - t0);

    if (row >= out_dim) return; // tail block: waves past the last row idle
    const float rs = ferrite_readfirstlane_f32(row_scales[row]);

    // Tail-biting run geometry (identical to the single-token kernel).
    const uint32_t crow = k_dim * 5u / 8u;
    const uint32_t run_first = row & ~255u;
    const uint32_t run_rows = min(256u, out_dim - run_first);
    const uint32_t pos = row - run_first;
    const uint64_t row_base = static_cast<uint64_t>(row) * crow;
    const uint64_t up1_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 1u) % run_rows) * crow;
    const uint64_t up2_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 2u) % run_rows) * crow;
    const uint64_t up3_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 3u) % run_rows) * crow;
    const uint32_t bit0 = lane * 20u;
    const uint32_t word0 = bit0 >> 5u;
    const uint32_t sh = bit0 & 31u;

    float acc[TT];
    #pragma unroll
    for (uint32_t tt = 0u; tt < TT; ++tt) acc[tt] = 0.0f;
    // The k_dim = 2048 production geometry is exactly 2 chunks; the
    // loop form keeps the trailing-chunk clamp general (k_dim % 1024).
    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 1024u) {
        const uint32_t chunk = min(1024u, k_dim - k0);
        const uint32_t g0 = k0 / 128u;      // first global group of the chunk
        const uint32_t gc = chunk / 128u;   // groups in this chunk
        // Stage the chunk's t_cnt activation rows + per-128-K scales
        // (uint2 8 B loads, 2048 B per iteration — one pass per row).
        #pragma unroll 1
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            const uint64_t tok = static_cast<uint64_t>(t0) + tt;
            const int8_t* x_row = x_i8 + tok * k_dim + k0;
            int8_t* s_row = s_x + tt * 1024u;
            for (uint32_t b = tid * 8u; b < chunk; b += 2048u) {
                *reinterpret_cast<uint2*>(s_row + b) =
                    *reinterpret_cast<const uint2*>(x_row + b);
            }
            if (tid < gc) s_xs[tt * 8u + tid] = x_scales[tok * groups + g0 + tid];
        }
        __syncthreads();

        // Wave 36A: unroll 2 — paired group window loads share one L2 latency
        // exposure (the Wave 35A grouped-M16 pattern).
        #pragma unroll 2
        for (uint32_t g = 0u; g < gc; ++g) {
            const uint32_t gb = (g0 + g) * 80u + word0 * 4u; // 640 bits per group
            const uint32_t cur = ferrite_trellis_u5_window(trellis_u5 + row_base + gb, sh);
            const uint32_t p1 = ferrite_trellis_u5_window(trellis_u5 + up1_base + gb, sh);
            const uint32_t p2 = ferrite_trellis_u5_window(trellis_u5 + up2_base + gb, sh);
            const uint32_t p3 = ferrite_trellis_u5_window(trellis_u5 + up3_base + gb, sh);
            uint32_t packed = 0u;
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t s5 = 5u * m;
                const uint32_t code = (cur >> s5) & 31u;
                const uint32_t c1 = (p1 >> s5) & 31u;
                const uint32_t c2 = (p2 >> s5) & 31u;
                const uint32_t c3 = (p3 >> s5) & 1u;
                const uint32_t st = (c3 << 15u) | (c2 << 10u) | (c1 << 5u) | code;
                packed |= static_cast<uint32_t>(
                    ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B) & 0xFF) << (8u * m);
            }
            // Fold the ONCE-decoded weight dword against every staged
            // token row (fully unrolled; rows past t_cnt are garbage but
            // never stored).
            #pragma unroll
            for (uint32_t tt = 0u; tt < TT; ++tt) {
                const uint32_t xv = *reinterpret_cast<const uint32_t*>(
                    s_x + tt * 1024u + g * 128u + lane * 4u);
                int32_t iacc = 0;
                iacc = __builtin_amdgcn_sudot4(true, packed, true, xv, iacc, false);
                acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 8u + g] * rs, acc[tt]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t tt = 0u; tt < TT; ++tt) {
        if (tt < t_cnt) {
            const float r = wave32_reduce_sum(acc[tt]);
            if (lane == 0u) {
                out_bf16[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = ferrite_f32_to_bf16(r);
            }
        }
    }
}

// Grid (ceil(out_dim / 8), ceil(t_total / 8), 1), block 256.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_batched(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_trellis_u5_proj_bf16_batched_body<8>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// Wave 34A — the TT = 16 twin: grid (ceil(out_dim / 8), ceil(t_total / 16), 1),
// block 256. The tape routes here whenever batched && t_total > 8 (T = 16
// lockstep decode and any wider chain verify), so every trellis column
// decodes ONCE per launch.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_batched_t16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_trellis_u5_proj_bf16_batched_body<16>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ---------------------------------------------------------------------------
// Wave 38A — the ONE unified EXACT INT8 WMMA TrellisU5 projection for T = 2..16.
//
// Grid (ceil(out_dim / 128), ceil(t_total / 16), 1), block 256 = eight
// Wave32 warps. A wave owns 16 output rows; the M dimension is the 16-token
// tile (zero-padded past t_total), so T = 2..16 ALL run in ONE single pass
// over the codes plane (grid.y = 1 for every production width) — the
// scalar `_batched`/`_batched_t16` twins re-decoded the plane per 8-token
// tile instead.
//
// Wave 37A ran this tile in BF16 WMMA: it converted every decoded weight
// and activation to a 7-bit bf16 BEFORE multiplying (7.69e-3 error, which
// flipped the c=16 token-5 parity cell) at half the RDNA 4 INT8 WMMA
// rate. Wave 38A stages the RAW int8 operands instead: every decoded
// TrellisU5 weight is an exact signed int8 in [-126, 126] and every x_i8
// is an exact signed int8 in [-127, 127], so
// `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` accumulates EXACT int32
// partials (|sum| <= 128 * 126 * 127 = 2,048,256 << 2^31 — zero overflow,
// zero rounding) and the scales fold ONCE per 128-K group:
//   acc[j] = fmaf((float)raw[j], xsc[token] * rs[row], acc[j])
// — the scalar kernel's fold algebra, group order preserved. The only
// remaining difference vs the scalar twin is the f32 association inside
// the per-group sum (exact i32 vs 32 per-lane partials), ~1 f32 ulp: the
// BF16 outputs are equal or 1-ulp apart, never the 7.69e-3 of Wave 37A.
//
// Operand assignment (the ferrite_moe_trellis_grouped_exact.hip lane map,
// ROCm issue #6025: with lane l, c = l % 16, h = l / 16 —
//   A row-major A[m][k]: lane l holds A[c][h*8 + j], j = 0..7
//   B row-major B[k][n]: lane l holds B[h*8 + j][c], j = 0..7
//   accumulator slot j IS D[h*8 + j][c]):
//   A = the decoded TrellisU5 WEIGHTS (m = output row, k = K): lane (c, h)
//       decodes row (tile + c) at K h*8..h*8+7 of every 16-K step, packing
//       the 8 signed int8 hashes into the i8 A-fragment. The trellis
//       decode is the scalar kernel's verbatim: four tail-biting 5-bit
//       chains, state = (code(r-3)&1)<<15 | code(r-2)<<10 |
//       code(r-1)<<5 | code(r), zero-LUT MAD hash q in [-126, 126].
//   B = the raw x_i8 ACTIVATIONS staged as int8 (n = token): one
//       bank-conflict-free ds_read_b64 per lane from the 136-B-pitch LDS
//       plane.
//
// LDS: s_x[16][136] int8 (pitch 136 B = 34 words: 34*c % 32 = 2*c gives
// the sixteen distinct even banks of the grouped-M16 kernel's conflict
// analysis; every lane reads its token row's 8-B granule at byte 136c +
// 8*ks + 4*h) + s_xsc[16] f32 = ~2.2 KiB -> high occupancy, zero private
// segment.
// ---------------------------------------------------------------------------

// The lane's 40-bit code span of ONE tail-biting chain at 8 consecutive K:
// window A covers bits [sh, sh+32), window B the next 32; the 8 five-bit
// codes straddle the boundary at j = 6 (bits 30..34) and j = 7 (35..39).
__device__ __forceinline__ void ferrite_w37_u5_span8(
    const uint8_t* __restrict__ p, uint32_t word0, uint32_t sh,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t& c4, uint32_t& c5, uint32_t& c6, uint32_t& c7) {
    const uint32_t wa = ferrite_trellis_u5_window(p + word0 * 4u, sh);
    const uint32_t wb = ferrite_trellis_u5_window(p + (word0 + 1u) * 4u, sh);
    c0 = (wa >> 0) & 31u;
    c1 = (wa >> 5) & 31u;
    c2 = (wa >> 10) & 31u;
    c3 = (wa >> 15) & 31u;
    c4 = (wa >> 20) & 31u;
    c5 = (wa >> 25) & 31u;
    c6 = ((wa >> 30) | ((wb & 7u) << 2)) & 31u;
    c7 = (wb >> 3) & 31u;
}

// Wave 41A — minimal-load span8: the lane's 40-bit code span covers words
// w0..w1 with w0+1 loaded ONCE (the Wave 37A twin re-loaded w0+1 twice,
// one redundant word load per call). The body's bit0 arithmetic
// (gb*8 + ks*80 + h*40 with gb*8 == 0 mod 32, ks*80 == 16*(ks&1) mod 32,
// h*40 == 8*h mod 32) gives sh in {0, 8, 16, 24} for EVERY k_dim, so the
// span always fits the two words and the sh > 24 three-load arm is dead
// code — retired (the first live fault came from the compiler if-converting
// that arm's w[2] load 4 B past the codes plane end). The 40-bit span
// rides one 64-bit funnel shift; the c0..c7 extraction is identical to the
// Wave 37A twin, so the fold is bit-exact.
__device__ __forceinline__ void ferrite_w41_u5_span8_min(
    const uint8_t* __restrict__ p, uint32_t word0, uint32_t sh,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t& c4, uint32_t& c5, uint32_t& c6, uint32_t& c7) {
    const uint32_t* __restrict__ w =
        reinterpret_cast<const uint32_t*>(p + word0 * 4u);
    const uint32_t w0 = w[0];
    const uint32_t w1 = w[1];
    const uint64_t v = static_cast<uint64_t>(w1) << 32 | w0;
    const uint64_t span = v >> sh; // bits [sh, sh+64); codes occupy [0, 40)
    c0 = static_cast<uint32_t>(span) & 31u;
    c1 = (span >> 5) & 31u;
    c2 = (span >> 10) & 31u;
    c3 = (span >> 15) & 31u;
    c4 = (span >> 20) & 31u;
    c5 = (span >> 25) & 31u;
    c6 = (span >> 30) & 31u;
    c7 = (span >> 35) & 31u;
}
// Wave 39C: the g-loop fold re-reads row_scales[row_g] every group, but
// row_g is g-INVARIANT (the block's 128 output rows never change) — the
// HOIST_ROW_SCALES instantiation loads the lane's 8 row scales ONCE before
// the g loop (8 global loads instead of 8 x groups). The probe twin
// `ferrite_dense_trellis_u5_proj_bf16_wmma_nohs` keeps the pre-hoist body
// (NOT a manifest entry) so the adjacent in-binary A/B decides. Fold
// algebra is identical: same values, same fmaf order -> bit-exact.
// Wave 55A — the lane's eight decoded 5-bit codes -> the i8 A fragment.
// The pack algebra is verbatim from ferrite_w41_ks_step / ferrite_w46_ks_step_pf
// (extracted, not rewritten): the dual-M-tile twin decodes + packs ONE A
// fragment per ks step and runs TWO WMMA steps against the two staged
// token halves, so every ks-step form shares ONE pack source.
template <bool MADB>
__device__ __forceinline__ ferrite_w38_i2v ferrite_w55_pack_af(
    const uint32_t (&ca)[8], const uint32_t (&cb)[8],
    const uint32_t (&cd)[8], const uint32_t (&ce)[8]) {
    ferrite_w38_i2v af;
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t st = ((ce[j] & 1u) << 15u)
                          | (cd[j] << 10u) | (cb[j] << 5u) | ca[j];
        if constexpr (MADB) {
            const uint32_t hsh =
                (__umul24(st & 0xFFFFu, FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            const uint32_t sum = static_cast<uint32_t>(
                __builtin_amdgcn_sudot4(false, hsh, false, 0x01010101u, 0, false));
            lo |= ((sum + 130u) & 0xFFu) << (8u * j);
        } else {
            const int q = ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            lo |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * j);
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t st = ((ce[4u + j] & 1u) << 15u)
                          | (cd[4u + j] << 10u) | (cb[4u + j] << 5u) | ca[4u + j];
        if constexpr (MADB) {
            const uint32_t hsh =
                (__umul24(st & 0xFFFFu, FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
            const uint32_t sum = static_cast<uint32_t>(
                __builtin_amdgcn_sudot4(false, hsh, false, 0x01010101u, 0, false));
            hi |= ((sum + 130u) & 0xFFu) << (8u * j);
        } else {
            const int q = ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            hi |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * j);
        }
    }
    af[0] = static_cast<int>(lo);
    af[1] = static_cast<int>(hi);
    return af;
}

// Wave 41A — one exact i8 WMMA ks step (decode the lane's four tail-biting
// chains into the A fragment, read the staged B fragment, accumulate).
// MIN_SPAN selects the Wave 41A minimal-load span8; MADB folds the -126
// bias into the packed byte ((sum + 130) & 0xFF == (q & 0xFF) for every
// q in [-126, 126]). The default path is the Wave 37A/39C body verbatim,
// so every instantiation is bit-exact vs the manifest kernel.
template <bool MIN_SPAN, bool MADB>
__device__ __forceinline__ ferrite_w38_i8v ferrite_w41_ks_step(
    const uint8_t* __restrict__ trellis_u5,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint32_t bit0, uint32_t h, uint32_t ks,
    const int8_t* __restrict__ s_x, uint32_t c,
    ferrite_w38_i8v raw) {
    const uint32_t w0i = bit0 >> 5u;
    const uint32_t sh = bit0 & 31u;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
    if constexpr (MIN_SPAN) {
        ferrite_w41_u5_span8_min(trellis_u5 + p0, w0i, sh, a0, a1, a2, a3, a4, a5, a6, a7);
        ferrite_w41_u5_span8_min(trellis_u5 + p1, w0i, sh, b0, b1, b2, b3, b4, b5, b6, b7);
        ferrite_w41_u5_span8_min(trellis_u5 + p2, w0i, sh, d0, d1, d2, d3, d4, d5, d6, d7);
        ferrite_w41_u5_span8_min(trellis_u5 + p3, w0i, sh, e0, e1, e2, e3, e4, e5, e6, e7);
    } else {
        ferrite_w37_u5_span8(trellis_u5 + p0, w0i, sh, a0, a1, a2, a3, a4, a5, a6, a7);
        ferrite_w37_u5_span8(trellis_u5 + p1, w0i, sh, b0, b1, b2, b3, b4, b5, b6, b7);
        ferrite_w37_u5_span8(trellis_u5 + p2, w0i, sh, d0, d1, d2, d3, d4, d5, d6, d7);
        ferrite_w37_u5_span8(trellis_u5 + p3, w0i, sh, e0, e1, e2, e3, e4, e5, e6, e7);
    }
    const uint32_t ca[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const uint32_t cb[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const uint32_t cd[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const uint32_t ce[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    const ferrite_w38_i2v af = ferrite_w55_pack_af<MADB>(ca, cb, cd, ce);

    // B operand: token c's 8 activation int8 at staged K ks*16+h*8
    // — one bank-conflict-free ds_read_b64 at byte 136*c + 8*ks + 4*h.
    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + c * 136u + ks * 16u + h * 8u);

    return ferrite_w38_i8_step(af, bf, raw);
}

// Wave 46B — prefetch span8 decode: the four chains' window words are
// pre-loaded (the PF branch's lookahead) and decoded from registers. Same
// 64-bit funnel-shift extraction as ferrite_w41_u5_span8_min -> bit-exact.
__device__ __forceinline__ void ferrite_w46_span8_from_words(
    uint32_t w0, uint32_t w1, uint32_t sh,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t& c4, uint32_t& c5, uint32_t& c6, uint32_t& c7) {
    const uint64_t v = static_cast<uint64_t>(w1) << 32 | w0;
    const uint64_t span = v >> sh; // bits [sh, sh+64); codes occupy [0, 40)
    c0 = static_cast<uint32_t>(span) & 31u;
    c1 = (span >> 5) & 31u;
    c2 = (span >> 10) & 31u;
    c3 = (span >> 15) & 31u;
    c4 = (span >> 20) & 31u;
    c5 = (span >> 25) & 31u;
    c6 = (span >> 30) & 31u;
    c7 = (span >> 35) & 31u;
}

// Wave 46B — one ks step from PRE-FETCHED window words (the PF branch's
// lookahead registers). The pack + B read + WMMA step are
// ferrite_w41_ks_step<MIN_SPAN=false, MADB=false>'s verbatim, so the fold is
// bit-exact vs the manifest kernel.
template <bool MADB>
__device__ __forceinline__ ferrite_w38_i8v ferrite_w46_ks_step_pf(
    uint32_t a0w, uint32_t a1w, uint32_t b0w, uint32_t b1w,
    uint32_t d0w, uint32_t d1w, uint32_t e0w, uint32_t e1w,
    uint32_t sh, uint32_t h, uint32_t ks,
    const int8_t* __restrict__ s_x, uint32_t c,
    ferrite_w38_i8v raw) {
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
    ferrite_w46_span8_from_words(a0w, a1w, sh, a0, a1, a2, a3, a4, a5, a6, a7);
    ferrite_w46_span8_from_words(b0w, b1w, sh, b0, b1, b2, b3, b4, b5, b6, b7);
    ferrite_w46_span8_from_words(d0w, d1w, sh, d0, d1, d2, d3, d4, d5, d6, d7);
    ferrite_w46_span8_from_words(e0w, e1w, sh, e0, e1, e2, e3, e4, e5, e6, e7);
    const uint32_t ca[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const uint32_t cb[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const uint32_t cd[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const uint32_t ce[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    const ferrite_w38_i2v af = ferrite_w55_pack_af<MADB>(ca, cb, cd, ce);

    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + c * 136u + ks * 16u + h * 8u);

    return ferrite_w38_i8_step(af, bf, raw);
}

// Wave 55A — the DUAL-M-tile ks step: ONE decode + pack of the lane's A
// fragment, then TWO WMMA steps against the two staged token halves
// (tokens t0+c from s_x, tokens t0+16+c from s_x + 16*136). The decode is
// the ferrite_w46_ks_step_pf body verbatim (same pre-loaded window words,
// same funnel-shift extraction, same pack) and each B read + step is the
// same 8-B ds_read_b64 + wmma_i32_16x16x16_iu8 -> bit-exact vs the
// manifest kernel for BOTH token halves.
template <bool MADB>
__device__ __forceinline__ void ferrite_w55_ks_step_dual_pf(
    uint32_t a0w, uint32_t a1w, uint32_t b0w, uint32_t b1w,
    uint32_t d0w, uint32_t d1w, uint32_t e0w, uint32_t e1w,
    uint32_t sh, uint32_t h, uint32_t ks,
    const int8_t* __restrict__ s_x, uint32_t c,
    ferrite_w38_i8v& raw0, ferrite_w38_i8v& raw1) {
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
    ferrite_w46_span8_from_words(a0w, a1w, sh, a0, a1, a2, a3, a4, a5, a6, a7);
    ferrite_w46_span8_from_words(b0w, b1w, sh, b0, b1, b2, b3, b4, b5, b6, b7);
    ferrite_w46_span8_from_words(d0w, d1w, sh, d0, d1, d2, d3, d4, d5, d6, d7);
    ferrite_w46_span8_from_words(e0w, e1w, sh, e0, e1, e2, e3, e4, e5, e6, e7);
    const uint32_t ca[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const uint32_t cb[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const uint32_t cd[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const uint32_t ce[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    const ferrite_w38_i2v af = ferrite_w55_pack_af<MADB>(ca, cb, cd, ce);

    const ferrite_w38_i2v bf0 = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + c * 136u + ks * 16u + h * 8u);
    raw0 = ferrite_w38_i8_step(af, bf0, raw0);
    const ferrite_w38_i2v bf1 = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + (16u + c) * 136u + ks * 16u + h * 8u);
    raw1 = ferrite_w38_i8_step(af, bf1, raw1);
}

// Wave 55A — the DUAL-M-tile ks step from the GLOBAL code plane (the
// non-PF body): the same minimal-load span8 decode + shared pack as
// ferrite_w41_ks_step<MIN_SPAN=true, MADB>, then TWO B reads + TWO WMMA steps.
template <bool MADB>
__device__ __forceinline__ void ferrite_w55_ks_step_dual(
    const uint8_t* __restrict__ trellis_u5,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint32_t bit0, uint32_t h, uint32_t ks,
    const int8_t* __restrict__ s_x, uint32_t c,
    ferrite_w38_i8v& raw0, ferrite_w38_i8v& raw1) {
    const uint32_t w0i = bit0 >> 5u;
    const uint32_t sh = bit0 & 31u;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    uint32_t e0, e1, e2, e3, e4, e5, e6, e7;
    ferrite_w41_u5_span8_min(trellis_u5 + p0, w0i, sh, a0, a1, a2, a3, a4, a5, a6, a7);
    ferrite_w41_u5_span8_min(trellis_u5 + p1, w0i, sh, b0, b1, b2, b3, b4, b5, b6, b7);
    ferrite_w41_u5_span8_min(trellis_u5 + p2, w0i, sh, d0, d1, d2, d3, d4, d5, d6, d7);
    ferrite_w41_u5_span8_min(trellis_u5 + p3, w0i, sh, e0, e1, e2, e3, e4, e5, e6, e7);
    const uint32_t ca[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const uint32_t cb[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const uint32_t cd[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const uint32_t ce[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
    const ferrite_w38_i2v af = ferrite_w55_pack_af<MADB>(ca, cb, cd, ce);

    const ferrite_w38_i2v bf0 = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + c * 136u + ks * 16u + h * 8u);
    raw0 = ferrite_w38_i8_step(af, bf0, raw0);
    const ferrite_w38_i2v bf1 = *reinterpret_cast<const ferrite_w38_i2v*>(
        s_x + (16u + c) * 136u + ks * 16u + h * 8u);
    raw1 = ferrite_w38_i8_step(af, bf1, raw1);
}

template <bool HOIST_ROW_SCALES, bool MIN_SPAN = false, bool KS_UNROLL4 = false,
          bool WAVES4 = false, bool MADB = false, bool PF = false,
          bool PF_KS2 = false, bool KSPLIT2 = false, bool DUAL = false>
__device__ __forceinline__ void ferrite_w39_u5_wmma_body(
    const int8_t* __restrict__ x_i8,        // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,     // [T, k_dim / 128]
    const uint8_t* __restrict__ trellis_u5, // codes plane [out_dim, crow]
    const float* __restrict__ row_scales,   // [out_dim] f32
    uint16_t* __restrict__ out_bf16,        // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total,
    float* __restrict__ partial = nullptr   // [2][T][out_dim] f32 (KSPLIT2)
) {
    // Wave 55A — the DUAL instantiation tiles 32 tokens per workgroup
    // (grid.y = ceil(T / 32) = 1 at T = 32) and reads every trellis
    // weight span ONCE, feeding TWO WMMA accumulator sets (tokens
    // 0..15 / 16..31). Every other instantiation keeps NT = 16 and the
    // identical geometry.
    constexpr uint32_t NT = DUAL ? 32u : 16u;
    static_assert(!DUAL || (PF || (!PF_KS2 && !KS_UNROLL4 && !KSPLIT2)),
        "DUAL rides the PF or the plain ks branch only");
    __shared__ __align__(16) int8_t s_x[NT * 136];
    // Wave 54A D2 (PF_KS2 only): the second group of a pair stages here
    // so ONE barrier pair covers both groups' rows + scales.
    __shared__ __align__(16) int8_t s_x2[16 * 136];
    __shared__ float s_xsc[NT];
    __shared__ float s_xsc2[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;   // tile row (A operand) / token (B operand)
    const uint32_t h = lane >> 4;    // K half: 8 of the 16 K per WMMA step

    // Wave 41A: the 4-wave probe instantiation tiles 64 rows per workgroup
    // (128 threads); the 8-wave manifest body keeps 128 rows (256 threads).
    constexpr uint32_t NW = WAVES4 ? 4u : 8u;
    constexpr uint32_t ROW_TILE = NW * 16u;
    const uint32_t row = blockIdx.x * ROW_TILE + wave * 16u + c;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);

    // Staging geometry: 16 threads per token row, 8 int8 (one uint2) each.
    // At NW = 8 one iteration covers all 16 rows; at NW = 4 each thread
    // stages two rows (identical addresses, identical values).
    const uint32_t scol = (tid & 15u) * 8u;    // 0..120, K column within chunk

    // Tail-biting run geometry (identical to the scalar twins).
    const uint32_t crow = k_dim * 5u / 8u;
    const uint32_t run_first = row & ~255u;
    const uint32_t run_rows = min(256u, out_dim - run_first);
    const uint32_t pos = row - run_first;
    const uint64_t row_base = static_cast<uint64_t>(row) * crow;
    const uint64_t up1_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 1u) % run_rows) * crow;
    const uint64_t up2_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 2u) % run_rows) * crow;
    const uint64_t up3_base =
        static_cast<uint64_t>(run_first + (pos + run_rows - 3u) % run_rows) * crow;
    const uint64_t p0 = row_base;
    const uint64_t p1 = up1_base;
    const uint64_t p2 = up2_base;
    const uint64_t p3 = up3_base;

    ferrite_w38_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Wave 55A DUAL: the second token half's f32 accumulator (tokens
    // 16..31 of the block's tile); dead-code-eliminated when !DUAL.
    [[maybe_unused]] ferrite_w38_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Wave 39C: the lane's 8 row scales are g-invariant — load them once
    // (the HOIST instantiation); the probe twin re-reads them per group.
    float rs[8];
    if (HOIST_ROW_SCALES) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = blockIdx.x * ROW_TILE + wave * 16u + h * 8u + j;
            rs[j] = row_g < out_dim ? row_scales[row_g] : 0.0f;
        }
    }

    // Wave 54A D2 (KSPLIT2 only): grid.z = 2 K halves — each z folds
    // only its own 8 groups; ferrite_dense_trellis_u5_ksplit_combine sums
    // the two f32 partials into the bf16 output.
    const uint32_t g_lo = KSPLIT2 ? blockIdx.z * (groups / 2u) : 0u;
    const uint32_t g_hi = KSPLIT2 ? g_lo + groups / 2u : groups;
    #pragma unroll 1
    for (uint32_t g = g_lo; g < g_hi; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage the chunk's t_cnt activation rows as RAW int8 (zero
        // conversion: every x_i8 is an exact signed int8) + the 16
        // per-token activation scales. Rows past t_cnt clamp to the last
        // valid token (their accumulators are never stored).
        for (uint32_t sr = tid >> 4; sr < NT; sr += NW) {
            const uint32_t sm = min(sr, t_cnt - 1u);
            const int8_t* x_src = x_i8 + (static_cast<uint64_t>(t0) + sm) * k_dim + k0 + scol;
            *reinterpret_cast<uint2*>(s_x + sr * 136u + scol) =
                *reinterpret_cast<const uint2*>(x_src);
        }
        if (tid < NT) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        __syncthreads();

        // One 128-K group = 8 exact i8 WMMA steps into the exact int32
        // accumulator (|sum| <= 128 * 126 * 127 = 2,048,256 << 2^31).
        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        // Wave 55A DUAL: the second token half's exact int32 accumulator
        // (dead-code-eliminated when !DUAL).
        [[maybe_unused]] ferrite_w38_i8v raw2 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t gb = g * 80u;   // 640 bits = 80 B per group
        // Wave 41A A/B: the ks-loop unroll factor is the measured lever
        // (Wave 36A won with unroll 2 on the scalar trellis loops; the
        // KS_UNROLL4 probe twin tests unroll 4 on this WMMA body).
        if constexpr (PF) {
            // Wave 46B: one-step lookahead prefetch — issue the NEXT ks
            // step's eight window words (four chains x two words) before
            // the current step's decode + WMMA, so the code-plane loads
            // overlap the ALU work. Bit-exact (same words, same fold).
            uint32_t curw[4][2];
            {
                const uint32_t bit0 = gb * 8u + h * 40u; // ks = 0
                const uint32_t w0i = bit0 >> 5u;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint64_t p = (q == 0u) ? p0 : (q == 1u) ? p1 : (q == 2u) ? p2 : p3;
                    const uint32_t* __restrict__ w =
                        reinterpret_cast<const uint32_t*>(trellis_u5 + p + w0i * 4u);
                    curw[q][0] = w[0];
                    curw[q][1] = w[1];
                }
            }
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t nxtw[4][2];
                if (ks + 1u < 8u) {
                    const uint32_t bit0 = gb * 8u + (ks + 1u) * 80u + h * 40u;
                    const uint32_t w0i = bit0 >> 5u;
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint64_t p = (q == 0u) ? p0 : (q == 1u) ? p1 : (q == 2u) ? p2 : p3;
                        const uint32_t* __restrict__ w =
                            reinterpret_cast<const uint32_t*>(trellis_u5 + p + w0i * 4u);
                        nxtw[q][0] = w[0];
                        nxtw[q][1] = w[1];
                    }
                }
                const uint32_t bit0 = gb * 8u + ks * 80u + h * 40u;
                const uint32_t sh = bit0 & 31u;
                if constexpr (DUAL) {
                    // Wave 55A: ONE decode + pack feeds BOTH token halves.
                    ferrite_w55_ks_step_dual_pf<MADB>(
                        curw[0][0], curw[0][1], curw[1][0], curw[1][1],
                        curw[2][0], curw[2][1], curw[3][0], curw[3][1],
                        sh, h, ks, s_x, c, raw, raw2);
                } else {
                    raw = ferrite_w46_ks_step_pf<MADB>(
                        curw[0][0], curw[0][1], curw[1][0], curw[1][1],
                        curw[2][0], curw[2][1], curw[3][0], curw[3][1],
                        sh, h, ks, s_x, c, raw);
                }
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    curw[q][0] = nxtw[q][0];
                    curw[q][1] = nxtw[q][1];
                }
            }
        } else if constexpr (PF_KS2) {
            // Wave 54A D2 — the TWO-K-GROUP fold: ONE staging barrier
            // pair + TWO verbatim group folds per iteration, halving the
            // serial staging/fold chain (16 -> 8 rounds). Group ga's rows
            // ride s_x, group gb's ride s_x2 (one barrier covers both).
            // Each group's ks walk keeps the Wave 46B one-step lookahead
            // prefetch and each fold keeps the scalar fmaf chain verbatim
            // (group order preserved) -> BIT-EXACT vs the manifest kernel.
            const uint32_t pairs = groups / 2u;
            #pragma unroll 1
            for (uint32_t g2 = 0u; g2 < pairs; ++g2) {
                const uint32_t ga = 2u * g2;
                const uint32_t gb = ga + 1u;
                const uint32_t k0 = ga * 128u;
                for (uint32_t sr = tid >> 4; sr < 16u; sr += NW) {
                    const uint32_t sm = min(sr, t_cnt - 1u);
                    const int8_t* x_src =
                        x_i8 + (static_cast<uint64_t>(t0) + sm) * k_dim + k0 + (tid & 15u) * 8u;
                    *reinterpret_cast<uint2*>(s_x + sr * 136u + (tid & 15u) * 8u) =
                        *reinterpret_cast<const uint2*>(x_src);
                    *reinterpret_cast<uint2*>(s_x2 + sr * 136u + (tid & 15u) * 8u) =
                        *reinterpret_cast<const uint2*>(x_src + 128u);
                }
                if (tid < 16u) {
                    const uint32_t stok = min(tid, t_cnt - 1u);
                    s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + ga];
                    s_xsc2[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + gb];
                }
                __syncthreads();

                for (uint32_t gi = 0u; gi < 2u; ++gi) {
                    const int8_t* sx = (gi == 0u) ? s_x : s_x2;
                    const float xsc_g = (gi == 0u) ? s_xsc[c] : s_xsc2[c];
                    const uint32_t gcur = ga + gi;
                    ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    uint32_t curw[4][2];
                    {
                        const uint32_t bit0 = gcur * 640u + h * 40u;
                        const uint32_t w0i = bit0 >> 5u;
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            const uint64_t p =
                                (q == 0u) ? p0 : (q == 1u) ? p1 : (q == 2u) ? p2 : p3;
                            const uint32_t* __restrict__ w =
                                reinterpret_cast<const uint32_t*>(trellis_u5 + p + w0i * 4u);
                            curw[q][0] = w[0];
                            curw[q][1] = w[1];
                        }
                    }
                    #pragma unroll 2
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        uint32_t nxtw[4][2];
                        if (ks + 1u < 8u) {
                            const uint32_t bit0 = gcur * 640u + (ks + 1u) * 80u + h * 40u;
                            const uint32_t w0i = bit0 >> 5u;
                            #pragma unroll
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                const uint64_t p =
                                    (q == 0u) ? p0 : (q == 1u) ? p1 : (q == 2u) ? p2 : p3;
                                const uint32_t* __restrict__ w =
                                    reinterpret_cast<const uint32_t*>(trellis_u5 + p + w0i * 4u);
                                nxtw[q][0] = w[0];
                                nxtw[q][1] = w[1];
                            }
                        }
                        const uint32_t bit0 = gcur * 640u + ks * 80u + h * 40u;
                        const uint32_t sh = bit0 & 31u;
                        raw = ferrite_w46_ks_step_pf<MADB>(
                            curw[0][0], curw[0][1], curw[1][0], curw[1][1],
                            curw[2][0], curw[2][1], curw[3][0], curw[3][1],
                            sh, h, ks, sx, c, raw);
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            curw[q][0] = nxtw[q][0];
                            curw[q][1] = nxtw[q][1];
                        }
                    }
                    // The group fold, verbatim (the manifest kernel's
                    // 2045-2059 contract): slot j of lane (c, h) is
                    // D_true[row h*8+j][col c]; the token scale is this
                    // lane's OWN staged scale.
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t row_j = h * 8u + j;
                        const uint32_t row_g = blockIdx.x * ROW_TILE + wave * 16u + row_j;
                        const float rs_j = HOIST_ROW_SCALES
                            ? rs[j]
                            : (row_g < out_dim ? row_scales[row_g] : 0.0f);
                        acc[j] = fmaf(static_cast<float>(raw[j]), xsc_g * rs_j, acc[j]);
                    }
                }
                __syncthreads();   // s_x / s_x2 re-stage next pair
            }
        } else if constexpr (KS_UNROLL4) {
            #pragma unroll 4
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                // A operand: decode this lane's row at K ks*16 + h*8 .. +7.
                // Bit span start = (gb*8 + ks*80 + h*40); the four chains read
                // rows r, r-1, r-2, r-3 (tail-biting within the run).
                const uint32_t bit0 = gb * 8u + ks * 80u + h * 40u;
                raw = ferrite_w41_ks_step<MIN_SPAN, MADB>(
                    trellis_u5, p0, p1, p2, p3, bit0, h, ks, s_x, c, raw);
            }
        } else {
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t bit0 = gb * 8u + ks * 80u + h * 40u;
                if constexpr (DUAL) {
                    // Wave 55A: ONE decode + pack feeds BOTH token halves.
                    ferrite_w55_ks_step_dual<MADB>(
                        trellis_u5, p0, p1, p2, p3, bit0, h, ks, s_x, c, raw, raw2);
                } else {
                    raw = ferrite_w41_ks_step<MIN_SPAN, MADB>(
                        trellis_u5, p0, p1, p2, p3, bit0, h, ks, s_x, c, raw);
                }
            }
        }

        // One fold per 128-K group. The accumulator slot j of lane (c, h)
        // is D_true[row h*8+j][col c] (the grouped-M16 kernel's proven
        // contract): row = output row, col = token. So the row scale varies
        // with h*8+j (rs_j below) and the token scale is this lane's OWN
        // s_xsc[c] — the scalar kernel's fmaf chain, group order preserved.
        const float xsc = s_xsc[c];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            const uint32_t row_g = blockIdx.x * ROW_TILE + wave * 16u + row_j;
            const float rs_j = HOIST_ROW_SCALES
                ? rs[j]
                : (row_g < out_dim ? row_scales[row_g] : 0.0f);
            acc[j] = fmaf(static_cast<float>(raw[j]), xsc * rs_j, acc[j]);
        }
        if constexpr (DUAL) {
            // Wave 55A: the second token half's fold — the manifest
            // kernel's chain verbatim with the tile's OWN staged scale
            // (group order preserved -> bit-exact per token).
            const float xsc2 = s_xsc[16u + c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_j = h * 8u + j;
                const uint32_t row_g = blockIdx.x * ROW_TILE + wave * 16u + row_j;
                const float rs_j = HOIST_ROW_SCALES
                    ? rs[j]
                    : (row_g < out_dim ? row_scales[row_g] : 0.0f);
                acc2[j] = fmaf(static_cast<float>(raw2[j]), xsc2 * rs_j, acc2[j]);
            }
        }
        __syncthreads();   // s_x / s_xsc re-stage next group
    }

    // Store: slot j of lane (c, h) is out[token = t0 + c][row = tile base
    // + h*8 + j] — the lane's eight values are EIGHT CONSECUTIVE OUTPUT
    // ROWS of ONE token (D's column-distributed layout), so one
    // token-major uint4 store, mirroring the fp8 gemm's epilogue. Tokens
    // past t_total (zero-padding rows) never store.
    if (t0 + c < t_total) {
        const uint32_t row_base = blockIdx.x * ROW_TILE + wave * 16u + h * 8u;
        if constexpr (KSPLIT2) {
            // Wave 54A D2: the f32 partial for THIS K half — the combine
            // kernel sums z = 0 and z = 1 into the bf16 output.
            float* dst = partial + static_cast<uint64_t>(blockIdx.z) * t_total * out_dim
                + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
            if (row_base + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_f32v*>(dst) = acc;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = acc[j];
                }
            }
        } else {
            uint16_t packed[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                packed[j] = ferrite_f32_to_bf16(acc[j]);
            }
            uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
            if (row_base + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                    *reinterpret_cast<const ferrite_w38_u4v*>(packed);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = packed[j];
                }
            }
        }
    }
    // Wave 55A DUAL: the second token half's store (tokens 16..31 of the
    // block's tile) — the first half's store body verbatim with acc2 and
    // the +16-token row offset (DUAL never rides KSPLIT2, per the
    // static_assert above).
    if constexpr (DUAL) {
        if (t0 + 16u + c < t_total) {
            const uint32_t row_base = blockIdx.x * ROW_TILE + wave * 16u + h * 8u;
            uint16_t packed[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                packed[j] = ferrite_f32_to_bf16(acc2[j]);
            }
            uint16_t* dst =
                out_bf16 + (static_cast<uint64_t>(t0) + 16u + c) * out_dim + row_base;
            if (row_base + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                    *reinterpret_cast<const ferrite_w38_u4v*>(packed);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (row_base + j < out_dim) dst[j] = packed[j];
                }
            }
        }
    }
}

// Wave 60C promotion (w60c_probe 5-round A/B: attn_qg B/A = 0.90-0.92,
// ssm_inz B/A = 0.92-0.96, 0 diffs bit-exact, 75 VGPR vs 84, 0 spills):
// split lo/hi 4-code pack (reducing live unpack temporaries), u32 row byte
// offsets, explicit uint2 global_load_b64 PF, and trailing barrier elision.
__device__ __forceinline__ ferrite_w38_i2v ferrite_w60c_pack_af_split(
    uint32_t a0w, uint32_t a1w, uint32_t b0w, uint32_t b1w,
    uint32_t d0w, uint32_t d1w, uint32_t e0w, uint32_t e1w,
    uint32_t sh) {
    const uint64_t spa = ((static_cast<uint64_t>(a1w) << 32) | a0w) >> sh;
    const uint64_t spb = ((static_cast<uint64_t>(b1w) << 32) | b0w) >> sh;
    const uint64_t spd = ((static_cast<uint64_t>(d1w) << 32) | d0w) >> sh;
    const uint64_t spe = ((static_cast<uint64_t>(e1w) << 32) | e0w) >> sh;

    uint32_t lo = 0u, hi = 0u;
    {
        uint32_t la = static_cast<uint32_t>(spa);
        uint32_t lb = static_cast<uint32_t>(spb);
        uint32_t ld = static_cast<uint32_t>(spd);
        uint32_t le = static_cast<uint32_t>(spe);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t st = ((le & 1u) << 15u)
                              | ((ld & 31u) << 10u)
                              | ((lb & 31u) << 5u)
                              | (la & 31u);
            const int q = ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            lo |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * j);
            la >>= 5u; lb >>= 5u; ld >>= 5u; le >>= 5u;
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        uint32_t ha = static_cast<uint32_t>(spa >> 20u);
        uint32_t hb = static_cast<uint32_t>(spb >> 20u);
        uint32_t hd = static_cast<uint32_t>(spd >> 20u);
        uint32_t he = static_cast<uint32_t>(spe >> 20u);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t st = ((he & 1u) << 15u)
                              | ((hd & 31u) << 10u)
                              | ((hb & 31u) << 5u)
                              | (ha & 31u);
            const int q = ferrite_trellis_mad_q(st, FERRITE_TRELLIS_A, FERRITE_TRELLIS_B);
            hi |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * j);
            ha >>= 5u; hb >>= 5u; hd >>= 5u; he >>= 5u;
        }
    }
    ferrite_w38_i2v af;
    af[0] = static_cast<int>(lo);
    af[1] = static_cast<int>(hi);
    return af;
}

typedef uint32_t ferrite_w62c_u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));

// Wave 39C: the routed manifest kernel (hoisted row scales).
// Wave 41A: MIN_SPAN=true. Wave 46B: PF=true. Wave 60C: split-pack + u32 byte offsets.
// Wave 62C promotion (w62c_probe 5-round A/B: 0.770-0.809x vs pre-62C, 0 diffs):
// full-K LDS staging for t_cnt<=8 && k_dim==2048 (1 barrier total instead of 31),
// 4-group K-chunk staging for t_cnt>8 && k_dim==2048, and 16B u32x4_a4 trellis loads
// with 1-pair lookahead (16 b128 loads/group instead of 32 b64 loads/group).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[128u * 144u];
    __shared__ float s_xsc[16u * 16u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    float rs[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_g = blockIdx.x * 128u + wave * 16u + h * 8u + j;
        rs[j] = row_g < out_dim ? row_scales[row_g] : 0.0f;
    }

    const uint32_t row = min(blockIdx.x * 128u + wave * 16u + c, out_dim - 1u);
    const uint32_t crow = k_dim * 5u / 8u;
    const uint32_t run_first = row & ~255u;
    const uint32_t run_rows = min(256u, out_dim - run_first);
    const uint32_t pos = row - run_first;
    const uint32_t b0 = row * crow;
    const uint32_t b1 = (run_first + (pos + run_rows - 1u) % run_rows) * crow;
    const uint32_t b2 = (run_first + (pos + run_rows - 2u) % run_rows) * crow;
    const uint32_t b3 = (run_first + (pos + run_rows - 3u) % run_rows) * crow;

    ferrite_w38_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t c_clamped = min(c, t_cnt - 1u);

    if (k_dim == 2048u) {
        if (tid < (t_cnt << 4u)) {
            s_xsc[tid] = x_scales[static_cast<uint64_t>(t0) * 16u + tid];
        }
        if (t_cnt <= 8u) {
            const uint32_t n_vec = t_cnt << 7u;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t srow = i >> 7u;
                const uint32_t g = (i >> 3u) & 15u;
                const uint32_t col = (i & 7u) * 16u;
                *reinterpret_cast<uint4*>(s_x + (g * 8u + srow) * 144u + col) =
                    *reinterpret_cast<const uint4*>(
                        x_i8 + (static_cast<uint64_t>(t0) + srow) * 2048u + g * 128u + col);
            }
            __syncthreads();
        }

        const uint32_t n_vec4 = t_cnt << 5u;
        #pragma unroll 1
        for (uint32_t g = 0u; g < 16u; ++g) {
            if (t_cnt > 8u && (g & 3u) == 0u) {
                if (g > 0u) __syncthreads();
                for (uint32_t i = tid; i < n_vec4; i += 256u) {
                    const uint32_t srow = i >> 5u;
                    const uint32_t gl = (i >> 3u) & 3u;
                    const uint32_t col = (i & 7u) * 16u;
                    *reinterpret_cast<uint4*>(s_x + (gl * 16u + srow) * 144u + col) =
                        *reinterpret_cast<const uint4*>(
                            x_i8 + (static_cast<uint64_t>(t0) + srow) * 2048u
                            + (g + gl) * 128u + col);
                }
                __syncthreads();
            }

            const int8_t* sx_g = (t_cnt <= 8u)
                ? (s_x + (g * 8u + c_clamped) * 144u)
                : (s_x + ((g & 3u) * 16u + c_clamped) * 144u);

            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t gb = g * 80u;
            ferrite_w62c_u32x4_a4 cur0 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b0 + gb + h * 4u);
            ferrite_w62c_u32x4_a4 cur1 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b1 + gb + h * 4u);
            ferrite_w62c_u32x4_a4 cur2 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b2 + gb + h * 4u);
            ferrite_w62c_u32x4_a4 cur3 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b3 + gb + h * 4u);
            #pragma unroll 4
            for (uint32_t p = 0u; p < 4u; ++p) {
                ferrite_w62c_u32x4_a4 nxt0 = {0u,0u,0u,0u}, nxt1 = {0u,0u,0u,0u}, nxt2 = {0u,0u,0u,0u}, nxt3 = {0u,0u,0u,0u};
                if (p + 1u < 4u) {
                    const uint32_t off = gb + (p + 1u) * 20u + h * 4u;
                    nxt0 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b0 + off);
                    nxt1 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b1 + off);
                    nxt2 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b2 + off);
                    nxt3 = *reinterpret_cast<const ferrite_w62c_u32x4_a4*>(trellis_u5 + b3 + off);
                }
                {
                    const ferrite_w38_i2v af = ferrite_w60c_pack_af_split(
                        cur0[0], cur0[1], cur1[0], cur1[1], cur2[0], cur2[1], cur3[0], cur3[1], h << 3u);
                    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sx_g + (2u * p) * 16u + h * 8u);
                    raw = ferrite_w38_i8_step(af, bf, raw);
                }
                {
                    const ferrite_w38_i2v af = ferrite_w60c_pack_af_split(
                        cur0[2], cur0[3], cur1[2], cur1[3], cur2[2], cur2[3], cur3[2], cur3[3], (h << 3u) | 16u);
                    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sx_g + (2u * p + 1u) * 16u + h * 8u);
                    raw = ferrite_w38_i8_step(af, bf, raw);
                }
                cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
            }

            const float xsc = s_xsc[c_clamped * 16u + g];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(static_cast<float>(raw[j]), xsc * rs[j], acc[j]);
            }
        }
    } else {
        const uint32_t scol = (tid & 15u) * 8u;
        #pragma unroll 1
        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t k0 = g * 128u;
            {
                const uint32_t sr = tid >> 4;
                const uint32_t sm = min(sr, t_cnt - 1u);
                const int8_t* x_src = x_i8 + (static_cast<uint64_t>(t0) + sm) * k_dim + k0 + scol;
                *reinterpret_cast<uint2*>(s_x + sr * 144u + scol) =
                    *reinterpret_cast<const uint2*>(x_src);
            }
            if (tid < 16u) {
                const uint32_t stok = min(tid, t_cnt - 1u);
                s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
            }
            __syncthreads();
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t gb = g * 80u;
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t byte_off = gb + (((ks * 80u + h * 40u) >> 5u) << 2u);
                const uint2 u0 = *reinterpret_cast<const uint2*>(trellis_u5 + b0 + byte_off);
                const uint2 u1 = *reinterpret_cast<const uint2*>(trellis_u5 + b1 + byte_off);
                const uint2 u2 = *reinterpret_cast<const uint2*>(trellis_u5 + b2 + byte_off);
                const uint2 u3 = *reinterpret_cast<const uint2*>(trellis_u5 + b3 + byte_off);
                const uint32_t sh = (h << 3u) | ((ks & 1u) << 4u);
                const ferrite_w38_i2v af = ferrite_w60c_pack_af_split(
                    u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y, sh);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                    s_x + c_clamped * 144u + ks * 16u + h * 8u);
                raw = ferrite_w38_i8_step(af, bf, raw);
            }
            const float xsc = s_xsc[c_clamped];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc[j] = fmaf(static_cast<float>(raw[j]), xsc * rs[j], acc[j]);
            }
            if (g + 1u < groups) __syncthreads();
        }
    }

    if (t0 + c < t_total) {
        const uint32_t row_base = blockIdx.x * 128u + wave * 16u + h * 8u;
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            packed[j] = ferrite_f32_to_bf16(acc[j]);
        }
        uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
        if (row_base + 8u <= out_dim) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = packed[j];
            }
        }
    }
}

// Wave 55A — the DUAL-M-tile (T_TILE = 32) TrellisU5 WMMA twin: at
// T = 32 grid.y = ceil(T/32) = 1, so EVERY trellis code span is read
// ONCE per workgroup and fed to BOTH token halves (raw0 = tokens
// 0..15, raw1 = tokens 16..31) through ONE decode + pack per ks step.
// Same 8-argument ABI + trailing t_total and the same fold algebra as
// the manifest kernel -> bit-exact per token by construction. The
// routed T > 16 entry (the w55a_probe A/B decides).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_t32(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false, true, false, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// Wave 55A — the PROBE-ONLY non-PF dual twin (NOT a manifest entry):
// the VGPR-pressure fallback A/B (the PF body's lookahead window words
// are the pressure suspect; the non-PF span8 body measured 70 VGPR at
// T_TILE = 16, +16 accumulators ~ 86). Same ABI, same bit-exactness.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_t32_nopf(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false, false, false, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// Wave 39C: the PRE-hoist probe twin (NOT a manifest entry) — the adjacent
// in-binary A/B on ssm_inz / attn_qg decides whether the hoist stays.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_nohs(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w39_u5_wmma_body<false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 41A — probe-only TrellisU5 twins (NOT manifest entries; the w41a_probe
// adjacent in-binary A/B on the REAL ssm_inz / attn_qg planes decides each
// lever). Same ABI as the manifest kernel; `_w4` runs 128 threads (4 waves,
// 64 rows per block) so its grid.x is ceil(out_dim / 64). Every instantiation
// is bit-exact vs `ferrite_dense_trellis_u5_proj_bf16_wmma` by construction
// (same values, same fold order).
// ===========================================================================
#define FERRITE_W41_TRELLIS_PROBE_ARGS \
    const int8_t* __restrict__ x_i8, \
    const float* __restrict__ x_scales, \
    const uint8_t* __restrict__ trellis_u5, \
    const float* __restrict__ row_scales, \
    uint16_t* __restrict__ out_bf16, \
    uint32_t k_dim, \
    uint32_t out_dim, \
    uint32_t t_total

// Minimal aligned span loads (w0+1 read once; 2 loads at sh <= 24).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_min(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// `#pragma unroll 4` on the ks loop.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_u4(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, false, true, false, false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// 4 waves / 128 threads / 64 rows per block (grid.x doubles).
extern "C" __global__ __launch_bounds__(128)
void ferrite_dense_trellis_u5_proj_bf16_wmma_w4(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, false, false, true, false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// Minimal span + unroll 4.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_minu4(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, true, false, false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// Minimal span + unroll 4 + unsigned-bias MAD pack ((sum + 130) & 0xFF).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_minu4_madb(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, true, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 46B — probe-only TrellisU5 prefetch twin (NOT a manifest entry; the
// w46b_probe adjacent in-binary A/B decides). Same ABI as the manifest
// kernel; the ks loop carries a ONE-STEP LOOKAUGHT register prefetch of
// the four tail-biting chains' window words so the code-plane loads
// overlap the decode + WMMA ALU work. Bit-exact by construction (same
// words, same funnel-shift decode, same fold order).
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_pf(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}
// ===========================================================================
// Wave 47A — probe-only 4-wave + MIN_SPAN trellis twins (NOT manifest
// entries). The live T=8 profile shows ssm_inz 1.47x SLOWER than T=16 on
// the IDENTICAL (96, 1) grid; the 8-wave manifest block (88 VGPR after
// Wave 46B PF) admits only ONE block per CU, so 96 blocks run in 2
// serial rounds with a 32-block second round. These twins halve the
// block to 4 waves / 64 rows (grid.x = ceil(out_dim / 64) = 192, block
// 128) to raise co-residency and shrink the round quantization.
// `_w4min` = MIN_SPAN without PF; `_w4minpf` adds the Wave 46B one-step
// lookahead. Same ABI as the manifest kernel; every instantiation is
// bit-exact vs it by construction (same words, same fold order).
// ===========================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_dense_trellis_u5_proj_bf16_wmma_w4min(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, false, true, false, false>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_dense_trellis_u5_proj_bf16_wmma_w4minpf(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, false, true, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 54A — probe-only K-group-fold / K-split TrellisU5 twins (NOT
// manifest entries; the w54a_probe adjacent A/B on the REAL ssm_inz /
// attn_qg planes decides). Same ABI as the manifest kernel; the K-split
// twin adds the f32 partial plane.
//   _ks2          — PF_KS2: a TWO-K-group fold halving the serial
//     staging-barrier + fold chain (16 -> 8 rounds). Every group fold
//     keeps the manifest's verbatim fmaf chain in group order ->
//     BIT-EXACT vs the manifest kernel by construction.
//   _ksplit2      — grid.z = 2 K halves (8 groups each) + the f32
//     partial plane; the combine kernel sums the halves. Reassociates
//     the f32 partial sum (the w47a 8w fold's 2e-2 class).
//   _ksplit_combine — partial[0][i] + partial[1][i] -> bf16 out[i].
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_ks2(FERRITE_W41_TRELLIS_PROBE_ARGS) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false, true, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_proj_bf16_wmma_ksplit2(
    FERRITE_W41_TRELLIS_PROBE_ARGS,
    float* __restrict__ partial) {
    ferrite_w39_u5_wmma_body<true, true, false, false, false, true, false, true>(
        x_i8, x_scales, trellis_u5, row_scales, out_bf16, k_dim, out_dim, t_total,
        partial);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_dense_trellis_u5_ksplit_combine(
    const float* __restrict__ partial, // [2][t_total * out_dim] f32
    uint16_t* __restrict__ out_bf16,   // [t_total * out_dim]
    uint32_t n_el) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_el) {
        out_bf16[i] = ferrite_f32_to_bf16(partial[i] + partial[n_el + i]);
    }
}

// ---------------------------------------------------------------------------
// Wave 50A — PROBE-ONLY wide-grid shexp gate_up twin (w50a_probe leg D2b).
//
// The routed ferrite_shexp_i8_gate_up_silu_had_batched runs grid
// (inter_dim / 128, ceil(T / 16)) = FOUR 8-wave workgroups at T = 8 on 64
// CUs (94% idle, the Wave 43A diagnosis) with a 256-serial-step per-wave
// K walk (16 128-K groups x 8 ks x 2 planes). This twin keeps the EXACT
// same per-row arithmetic (the ferrite_w43a_shexp_wmma_body fold verbatim:
// exact int32 per-128-K-group partials, ONE fmaf per group, wave-0
// fwht128 + symmetric quantize) and re-slices the SAME 512 mid rows:
//
//   grid (inter_dim / 64, ceil(t_total / 16)), block 128 = FOUR waves x 16
//   rows = 64 mid rows per workgroup -> EIGHT workgroups at every T.
//
// 2x the workgroups on 2x the CUs, identical per-wave serial depth, and
// the same fold order per (row, token) — the out_i8 / out_scales planes
// are BIT-EXACT vs the manifest twin (the probe diffs them). LDS:
// s_x 2,176 + s_xsc 64 + s_wsg/s_wsu 128 + 128 + s_mid 4,096 = 6,592 B
// (vs the manifest body's ~13.4 KiB).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void ferrite_w50a_shexp_wg8(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const float* __restrict__ shexp_gate_scalar,  // [T]
    int8_t* __restrict__ out_i8,                  // [T, inter_dim]
    float* __restrict__ out_scales,               // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16 * 136];
    __shared__ float s_xsc[16];
    __shared__ uint16_t s_wsg[64];   // wave-local gate row scales (this group)
    __shared__ uint16_t s_wsu[64];   // wave-local up row scales
    __shared__ float s_mid[16 * 64]; // per-token SiLU(g)*u*shexp plane

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;          // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;           // tile row (A) / token (B)
    const uint32_t h = lane >> 4;            // K half
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    // This wave's 16 gate rows and their up partners (64-row tile).
    const uint32_t m0 = blockIdx.x * 64u + wave * 16u;
    const uint32_t r_g = m0 + c;
    const uint32_t r_u = r_g + inter_dim;
    const int8_t* w_gate = w_gate_up_i8 + static_cast<uint64_t>(r_g) * k_dim;
    const int8_t* w_up = w_gate_up_i8 + static_cast<uint64_t>(r_u) * k_dim;

    float acc_g[8];
    float acc_u[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc_g[j] = 0.0f;
        acc_u[j] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage this group's 16 token rows x 128 K + the activation scales
        // (two passes of 128 threads).
        for (uint32_t i = tid; i < 256u; i += 128u) {
            const uint32_t srow = i >> 4;
            const uint32_t sc = (i & 15u) * 8u;
            const uint32_t smk = min(srow, t_cnt - 1u);
            const int8_t* src = x_i8 + (static_cast<uint64_t>(t0) + smk) * k_dim + k0 + sc;
            *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                *reinterpret_cast<const uint2*>(src);
        }
        if (tid < 16u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        // Stage this group's 64 gate + 64 up row scales (one thread per
        // slot; slot = wave * 16 + inner row).
        for (uint32_t i = tid; i < 64u; i += 128u) {
            s_wsg[i] = ws_gate_up_bf16[static_cast<uint64_t>(blockIdx.x * 64u + i) * groups + g];
            s_wsu[i] = ws_gate_up_bf16[static_cast<uint64_t>(blockIdx.x * 64u + i + inter_dim) * groups + g];
        }
        __syncthreads();

        ferrite_w38_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_gate + k0 + ks * 16u + h * 8u);
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw_g = ferrite_w38_i8_step(af, bf, raw_g);
            const ferrite_w38_i2v cf = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_up + k0 + ks * 16u + h * 8u);
            raw_u = ferrite_w38_i8_step(cf, bf, raw_u);
        }

        const float xsc = s_xsc[c];
        const uint16_t* wsg = s_wsg + wave * 16u;
        const uint16_t* wsu = s_wsu + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_j = h * 8u + j;
            acc_g[j] = fmaf(static_cast<float>(raw_g[j]),
                            ferrite_bf16_to_f32(wsg[row_j]) * xsc, acc_g[j]);
            acc_u[j] = fmaf(static_cast<float>(raw_u[j]),
                            ferrite_bf16_to_f32(wsu[row_j]) * xsc, acc_u[j]);
        }
        __syncthreads();
    }

    // SiLU(gate) * up * shexp scalar into the per-token s_mid plane.
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t m = wave * 16u + h * 8u + j;
        if (t0 + c < t_total) {
            const float g = acc_g[j];
            const float u = acc_u[j];
            const float shexp = shexp_gate_scalar[t0 + c];
            s_mid[c * 64u + m] = (g / (1.0f + __expf(-g))) * u * shexp;
        }
    }
    __syncthreads();

    // Wave 0: per token, lanes 0..15 own s_mid[tt * 64 + lane * 4 .. +3]
    // (the block's 64 stored columns). The 128-column quant group spans
    // TWO workgroups, so the epilogue runs a HALF-WAVE 64-point FWHT
    // (ferrite_fwht64_wave32: the manifest butterfly's xor 1..8 steps, no
    // xor-16 step) + the half-wave amax. Bit-exact vs the manifest: the
    // manifest's 128-lane xor-16 step pairs lane l with lane l ^ 16, and
    // with the mirrored read BOTH halves of that pair hold the same 64
    // values, so the xor-16 combine is v + (+/-)v = 2v / 0 — the manifest's
    // lane l (l < 16) result IS 2 x the half-wave result, and its amax is
    // 2 x the half-wave amax; the factor cancels in q = rn(v * 127 / amax)
    // and in scale = (2 amax_h) / 127. The manifest's intra-lane 4-point
    // butterfly (distances 1 and 2) is inside ferrite_fwht128_wave32 and is
    // kept verbatim here; only the lane-xor distances 4..64 -> 1..8 differ.
    if (wave == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 16u; ++tt) {
            if (tt < t_cnt) {
                float v0 = s_mid[tt * 64u + lane * 4u + 0u];
                float v1 = s_mid[tt * 64u + lane * 4u + 1u];
                float v2 = s_mid[tt * 64u + lane * 4u + 2u];
                float v3 = s_mid[tt * 64u + lane * 4u + 3u];
                if (lane >= 16u) {
                    // Mirror: lanes 16..31 read the SAME 64 columns as
                    // lanes 0..15 (slot lane*4 - 64), so the xor-16 pair
                    // combine stays the manifest's 2v / 0.
                    v0 = s_mid[tt * 64u + (lane - 16u) * 4u + 0u];
                    v1 = s_mid[tt * 64u + (lane - 16u) * 4u + 1u];
                    v2 = s_mid[tt * 64u + (lane - 16u) * 4u + 2u];
                    v3 = s_mid[tt * 64u + (lane - 16u) * 4u + 3u];
                }
                // Intra-lane 4-point butterfly (distances 1 and 2), then
                // the half-wave cross-lane butterflies (distances 4..32 =
                // lane xor 1,2,4,8). The xor-16 step is a no-op on the
                // mirrored duplicate pair (2v on lanes 0..15, 0 on
                // 16..31) and is skipped.
                {
                    float a0 = v0 + v1, a1 = v0 - v1;
                    float a2 = v2 + v3, a3 = v2 - v3;
                    v0 = a0 + a2; v2 = a0 - a2;
                    v1 = a1 + a3; v3 = a1 - a3;
                }
                const int mlane = lane & 31;
                #pragma unroll
                for (int mask = 1; mask <= 8; mask <<= 1) {
                    const float s = (mlane & mask) ? -1.0f : 1.0f;
                    float p0 = __shfl_xor(v0, mask, 32);
                    float p1 = __shfl_xor(v1, mask, 32);
                    float p2 = __shfl_xor(v2, mask, 32);
                    float p3 = __shfl_xor(v3, mask, 32);
                    v0 = p0 + s * v0;
                    v1 = p1 + s * v1;
                    v2 = p2 + s * v2;
                    v3 = p3 + s * v3;
                }
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                amax = wave32_reduce_max(amax);   // xor 16 is a no-op on the mirror
                const float amax_safe = fmaxf(amax, 1e-12f);
                const float inv_s = 127.0f / amax_safe;
                if (lane < 16u) {
                    const uint64_t dst = (static_cast<uint64_t>(t0) + tt) * inter_dim + blockIdx.x * 64u + lane * 4u;
                    out_i8[dst + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
                    out_i8[dst + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
                    out_i8[dst + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
                    out_i8[dst + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
                    if (lane == 0u) {
                        out_scales[(static_cast<uint64_t>(t0) + tt) * (inter_dim / 128u) + blockIdx.x] = amax_safe / 127.0f;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Wave 62C — PROBE-ONLY TrellisU5 WMMA baseline & full-K LDS candidates.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w62c_trellis_u5_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ trellis_u5,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16 * 136];
    __shared__ float s_xsc[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t scol = (tid & 15u) * 8u;

    float rs[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_g = blockIdx.x * 128u + wave * 16u + h * 8u + j;
        rs[j] = row_g < out_dim ? row_scales[row_g] : 0.0f;
    }

    const uint32_t row = min(blockIdx.x * 128u + wave * 16u + c, out_dim - 1u);
    const uint32_t crow = k_dim * 5u / 8u;
    const uint32_t run_first = row & ~255u;
    const uint32_t run_rows = min(256u, out_dim - run_first);
    const uint32_t pos = row - run_first;
    const uint32_t b0 = row * crow;
    const uint32_t b1 = (run_first + (pos + run_rows - 1u) % run_rows) * crow;
    const uint32_t b2 = (run_first + (pos + run_rows - 2u) % run_rows) * crow;
    const uint32_t b3 = (run_first + (pos + run_rows - 3u) % run_rows) * crow;

    ferrite_w38_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        {
            const uint32_t sr = tid >> 4;
            const uint32_t sm = min(sr, t_cnt - 1u);
            const int8_t* x_src = x_i8 + (static_cast<uint64_t>(t0) + sm) * k_dim + k0 + scol;
            *reinterpret_cast<uint2*>(s_x + sr * 136u + scol) =
                *reinterpret_cast<const uint2*>(x_src);
        }
        if (tid < 16u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        __syncthreads();

        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t gb = g * 80u;
        uint2 cur0, cur1, cur2, cur3;
        {
            const uint32_t byte_off = gb + h * 4u;
            cur0 = *reinterpret_cast<const uint2*>(trellis_u5 + b0 + byte_off);
            cur1 = *reinterpret_cast<const uint2*>(trellis_u5 + b1 + byte_off);
            cur2 = *reinterpret_cast<const uint2*>(trellis_u5 + b2 + byte_off);
            cur3 = *reinterpret_cast<const uint2*>(trellis_u5 + b3 + byte_off);
        }
        #pragma unroll 2
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint2 nxt0 = {0u, 0u}, nxt1 = {0u, 0u}, nxt2 = {0u, 0u}, nxt3 = {0u, 0u};
            if (ks + 1u < 8u) {
                const uint32_t byte_off = gb + (((((ks + 1u) * 80u + h * 40u) >> 5u)) << 2u);
                nxt0 = *reinterpret_cast<const uint2*>(trellis_u5 + b0 + byte_off);
                nxt1 = *reinterpret_cast<const uint2*>(trellis_u5 + b1 + byte_off);
                nxt2 = *reinterpret_cast<const uint2*>(trellis_u5 + b2 + byte_off);
                nxt3 = *reinterpret_cast<const uint2*>(trellis_u5 + b3 + byte_off);
            }
            const uint32_t sh = (h << 3u) | ((ks & 1u) << 4u);
            const ferrite_w38_i2v af = ferrite_w60c_pack_af_split(
                cur0.x, cur0.y, cur1.x, cur1.y, cur2.x, cur2.y, cur3.x, cur3.y, sh);
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw = ferrite_w38_i8_step(af, bf, raw);
            cur0 = nxt0; cur1 = nxt1; cur2 = nxt2; cur3 = nxt3;
        }

        const float xsc = s_xsc[c];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc[j] = fmaf(static_cast<float>(raw[j]), xsc * rs[j], acc[j]);
        }
        if (g + 1u < groups) __syncthreads();
    }

    if (t0 + c < t_total) {
        const uint32_t row_base = blockIdx.x * 128u + wave * 16u + h * 8u;
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            packed[j] = ferrite_f32_to_bf16(acc[j]);
        }
        uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
        if (row_base + 8u <= out_dim) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = packed[j];
            }
        }
    }
}

// ===========================================================================
// Wave 66A — Unit-tiled 1280-B SWAR TrellisU5 repack & WMMA kernels.
//
// Unit-tiled 1280-byte layout (exact match to rad_gpu_iqr.h / rad_gpu_iqr_dec.h
// with B = 5, L = 16, run_tiles = 16):
//   [out_dim / 16][K / 128][32 lanes][10 dwords (40 B)]
//   Inside unit (rt, kb), lane l in 0..31 owns 4 consecutive K-columns
//   (kb*128 + 4*l + e, e = 0..3) across 16 rows (rt*16 + r, r = 0..15).
//   Column e occupies bits [80*e, 80*(e+1)) bottom-up (row 15 at q=0, row 0
//   at q=15), followed by its 11-bit continuation in unit rp above (row 15..13).
//   Total byte size = out_dim * (K * 5 / 8) — ZERO extra VRAM vs row-major.
// ===========================================================================

typedef uint32_t ferrite_w66_u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t ferrite_w66_u32x2_a4 __attribute__((ext_vector_type(2), aligned(4)));

__device__ __forceinline__ int ferrite_w66_trellis_mad_q(uint32_t st16) {
    const uint32_t h = (__umul24(st16, FERRITE_TRELLIS_A) + FERRITE_TRELLIS_B) & 0x3F3F3F3Fu;
    return __builtin_amdgcn_sudot4(false, static_cast<int>(h), false, 0x01010101, -126, false);
}

template <class T>
__device__ __forceinline__ T ferrite_w66_ldg(const T* p) {
    return *(const __attribute__((address_space(1))) T*)p;
}

template <class T>
__device__ __forceinline__ const T* ferrite_w66_uniform(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u)));
    const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    return reinterpret_cast<const T*>((hi << 32) | lo);
}

struct FerriteW66Raw {
    uint32_t d[10];
    uint32_t p[4];
};

__device__ __forceinline__ FerriteW66Raw ferrite_w66_fetch_unit(
    const uint8_t* __restrict__ w_units,
    uint32_t rt,
    uint32_t kb,
    uint32_t nkb,
    uint32_t run_first_tile,
    uint32_t run_tiles,
    uint32_t lane,
    bool live
) {
    FerriteW66Raw r{};
    if (!live) return r;
    const uint64_t lane_off = static_cast<uint64_t>(lane) * 40ull;
    const uint8_t* unit = w_units + (static_cast<uint64_t>(rt) * nkb + kb) * 1280ull + lane_off;
    const ferrite_w66_u32x4_a4 v0 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x4_a4*>(unit));
    const ferrite_w66_u32x4_a4 v1 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x4_a4*>(unit + 16ull));
    const ferrite_w66_u32x2_a4 v2 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x2_a4*>(unit + 32ull));
    r.d[0] = v0[0]; r.d[1] = v0[1]; r.d[2] = v0[2]; r.d[3] = v0[3];
    r.d[4] = v1[0]; r.d[5] = v1[1]; r.d[6] = v1[2]; r.d[7] = v1[3];
    r.d[8] = v2[0]; r.d[9] = v2[1];

    const uint32_t rp = (rt == run_first_tile) ? (rt + run_tiles - 1u) : (rt - 1u);
    const uint32_t* up = reinterpret_cast<const uint32_t*>(
        w_units + (static_cast<uint64_t>(rp) * nkb + kb) * 1280ull + lane_off);
    r.p[0] = ferrite_w66_ldg(up + 0u);
    r.p[1] = ferrite_w66_ldg(up + 2u);
    r.p[2] = ferrite_w66_ldg(up + 5u);
    r.p[3] = ferrite_w66_ldg(up + 7u);
    return r;
}

__device__ __forceinline__ FerriteW66Raw ferrite_w66_fetch_unit_nop(
    const uint8_t* __restrict__ w_units,
    uint32_t rt,
    uint32_t kb,
    uint32_t nkb,
    uint32_t lane,
    const FerriteW66Raw& prev
) {
    FerriteW66Raw r{};
    const uint64_t lane_off = static_cast<uint64_t>(lane) * 40ull;
    const uint8_t* unit = w_units + (static_cast<uint64_t>(rt) * nkb + kb) * 1280ull + lane_off;
    const ferrite_w66_u32x4_a4 v0 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x4_a4*>(unit));
    const ferrite_w66_u32x4_a4 v1 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x4_a4*>(unit + 16ull));
    const ferrite_w66_u32x2_a4 v2 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w66_u32x2_a4*>(unit + 32ull));
    r.d[0] = v0[0]; r.d[1] = v0[1]; r.d[2] = v0[2]; r.d[3] = v0[3];
    r.d[4] = v1[0]; r.d[5] = v1[1]; r.d[6] = v1[2]; r.d[7] = v1[3];
    r.d[8] = v2[0]; r.d[9] = v2[1];
    r.p[0] = prev.d[0];
    r.p[1] = prev.d[2];
    r.p[2] = prev.d[5];
    r.p[3] = prev.d[7];
    return r;
}

template <uint32_t Q>
__device__ __forceinline__ uint32_t ferrite_w66_u5_state(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t m0, uint32_t m1
) {
    constexpr uint32_t o = Q * 5u;
    constexpr uint32_t i = o >> 5;
    constexpr uint32_t s = o & 31u;
    if constexpr (s + 16u <= 32u) {
        const uint32_t w = (i == 0u) ? c0 : (i == 1u) ? c1 : c2;
        return (w >> s) & 0xFFFFu;
    } else {
        const uint32_t mw = (i == 0u) ? m0 : m1;
        return (mw >> (s - 16u)) & 0xFFFFu;
    }
}

template <uint32_t Q>
__device__ __forceinline__ void ferrite_w66_decode_q(
    uint32_t c00, uint32_t c01, uint32_t c02, uint32_t m00, uint32_t m01,
    uint32_t c10, uint32_t c11, uint32_t c12, uint32_t m10, uint32_t m11,
    uint32_t c20, uint32_t c21, uint32_t c22, uint32_t m20, uint32_t m21,
    uint32_t c30, uint32_t c31, uint32_t c32, uint32_t m30, uint32_t m31,
    uint32_t lane,
    uint8_t* trw
) {
    const int v0 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c00, c01, c02, m00, m01));
    const int v1 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c10, c11, c12, m10, m11));
    const int v2 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c20, c21, c22, m20, m21));
    const int v3 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c30, c31, c32, m30, m31));
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(v1), static_cast<uint32_t>(v0), 0x0c0c0400u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(v3), static_cast<uint32_t>(v2), 0x0c0c0400u);
    const uint32_t packed = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
    *reinterpret_cast<uint32_t*>(trw + (15u - Q) * 144u + 4u * lane) = packed;
}

__device__ __forceinline__ void ferrite_w66_decode_to_lds(
    const FerriteW66Raw& cur,
    uint32_t lane,
    uint8_t* trw
) {
    const uint32_t c00 = cur.d[0];
    const uint32_t c01 = cur.d[1];
    const uint32_t c02 = __builtin_amdgcn_perm(cur.p[0], cur.d[2], 0x05040100u);
    const uint32_t m00 = __builtin_amdgcn_alignbit(c01, c00, 16u);
    const uint32_t m01 = __builtin_amdgcn_alignbit(c02, c01, 16u);

    const uint32_t c10 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
    const uint32_t c11 = __builtin_amdgcn_alignbit(cur.d[4], cur.d[3], 16u);
    const uint32_t c12 = __builtin_amdgcn_perm(cur.p[1], cur.d[4], 0x07060302u);
    const uint32_t m10 = __builtin_amdgcn_alignbit(c11, c10, 16u);
    const uint32_t m11 = __builtin_amdgcn_alignbit(c12, c11, 16u);

    const uint32_t c20 = cur.d[5];
    const uint32_t c21 = cur.d[6];
    const uint32_t c22 = __builtin_amdgcn_perm(cur.p[2], cur.d[7], 0x05040100u);
    const uint32_t m20 = __builtin_amdgcn_alignbit(c21, c20, 16u);
    const uint32_t m21 = __builtin_amdgcn_alignbit(c22, c21, 16u);

    const uint32_t c30 = __builtin_amdgcn_alignbit(cur.d[8], cur.d[7], 16u);
    const uint32_t c31 = __builtin_amdgcn_alignbit(cur.d[9], cur.d[8], 16u);
    const uint32_t c32 = __builtin_amdgcn_perm(cur.p[3], cur.d[9], 0x07060302u);
    const uint32_t m30 = __builtin_amdgcn_alignbit(c31, c30, 16u);
    const uint32_t m31 = __builtin_amdgcn_alignbit(c32, c31, 16u);

    #define FERRITE_W66_DEC_Q(Q) \
        ferrite_w66_decode_q<Q>( \
            c00, c01, c02, m00, m01, \
            c10, c11, c12, m10, m11, \
            c20, c21, c22, m20, m21, \
            c30, c31, c32, m30, m31, \
            lane, trw)
    FERRITE_W66_DEC_Q(0);  FERRITE_W66_DEC_Q(1);  FERRITE_W66_DEC_Q(2);  FERRITE_W66_DEC_Q(3);
    FERRITE_W66_DEC_Q(4);  FERRITE_W66_DEC_Q(5);  FERRITE_W66_DEC_Q(6);  FERRITE_W66_DEC_Q(7);
    FERRITE_W66_DEC_Q(8);  FERRITE_W66_DEC_Q(9);  FERRITE_W66_DEC_Q(10); FERRITE_W66_DEC_Q(11);
    FERRITE_W66_DEC_Q(12); FERRITE_W66_DEC_Q(13); FERRITE_W66_DEC_Q(14); FERRITE_W66_DEC_Q(15);
    #undef FERRITE_W66_DEC_Q
}

// GPU repack kernel: converts row-major TrellisU5 [out_dim, k_dim * 5 / 8]
// into 1280-byte unit-tiled layout [out_dim/16, k_dim/128, 32 lanes, 10 dwords].
// Grid: (ceil((out_dim/16 * k_dim/128) / 4), 1, 1), Block: (128, 1, 1) (4 waves).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w66_repack_trellis_u5_unit(
    const uint8_t* __restrict__ src_codes,
    uint8_t* __restrict__ dst_units,
    uint32_t out_dim,
    uint32_t k_dim
) {
    const uint32_t n_rt = out_dim >> 4;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t unit_idx = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (unit_idx >= n_rt * nkb) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rt = unit_idx / nkb;
    const uint32_t kb = unit_idx - rt * nkb;

    const uint64_t row_bytes = static_cast<uint64_t>(k_dim) * 5ull / 8ull;
    const uint8_t* src_base = src_codes + static_cast<uint64_t>(rt * 16u) * row_bytes;
    const uint32_t bit0 = lane * 20u;
    const uint64_t col_byte_off = static_cast<uint64_t>(kb) * 80ull + ((bit0 >> 5u) << 2u);
    const uint32_t sh = bit0 & 31u;

    uint64_t c0_lo = 0ull, c1_lo = 0ull, c2_lo = 0ull, c3_lo = 0ull;
    uint32_t c0_hi = 0u,   c1_hi = 0u,   c2_hi = 0u,   c3_hi = 0u;

    #pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        const uint32_t r = 15u - q;
        const uint8_t* rp = src_base + static_cast<uint64_t>(r) * row_bytes + col_byte_off;
        const uint32_t w_lo = *reinterpret_cast<const uint32_t*>(rp);
        const uint32_t w20 = (sh <= 12u)
            ? (w_lo >> sh)
            : static_cast<uint32_t>(
                ((static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(rp + 4u)) << 32) | w_lo) >> sh);
        const uint32_t v0 = (w20 >> 0u) & 31u;
        const uint32_t v1 = (w20 >> 5u) & 31u;
        const uint32_t v2 = (w20 >> 10u) & 31u;
        const uint32_t v3 = (w20 >> 15u) & 31u;
        if (q < 12u) {
            const uint32_t b = q * 5u;
            c0_lo |= static_cast<uint64_t>(v0) << b;
            c1_lo |= static_cast<uint64_t>(v1) << b;
            c2_lo |= static_cast<uint64_t>(v2) << b;
            c3_lo |= static_cast<uint64_t>(v3) << b;
        } else if (q == 12u) {
            c0_lo |= static_cast<uint64_t>(v0) << 60u; c0_hi |= v0 >> 4u;
            c1_lo |= static_cast<uint64_t>(v1) << 60u; c1_hi |= v1 >> 4u;
            c2_lo |= static_cast<uint64_t>(v2) << 60u; c2_hi |= v2 >> 4u;
            c3_lo |= static_cast<uint64_t>(v3) << 60u; c3_hi |= v3 >> 4u;
        } else {
            const uint32_t b = q * 5u - 64u;
            c0_hi |= v0 << b;
            c1_hi |= v1 << b;
            c2_hi |= v2 << b;
            c3_hi |= v3 << b;
        }
    }

    const uint32_t d0 = static_cast<uint32_t>(c0_lo);
    const uint32_t d1 = static_cast<uint32_t>(c0_lo >> 32);
    const uint32_t d2 = c0_hi | (static_cast<uint32_t>(c1_lo) << 16);
    const uint32_t d3 = static_cast<uint32_t>(c1_lo >> 16);
    const uint32_t d4 = static_cast<uint32_t>(c1_lo >> 48) | (c1_hi << 16);
    const uint32_t d5 = static_cast<uint32_t>(c2_lo);
    const uint32_t d6 = static_cast<uint32_t>(c2_lo >> 32);
    const uint32_t d7 = c2_hi | (static_cast<uint32_t>(c3_lo) << 16);
    const uint32_t d8 = static_cast<uint32_t>(c3_lo >> 16);
    const uint32_t d9 = static_cast<uint32_t>(c3_lo >> 48) | (c3_hi << 16);

    uint8_t* dst_lane = dst_units
        + static_cast<uint64_t>(unit_idx) * 1280ull
        + static_cast<uint64_t>(lane) * 40ull;
    *reinterpret_cast<uint2*>(dst_lane + 0ull)  = make_uint2(d0, d1);
    *reinterpret_cast<uint2*>(dst_lane + 8ull)  = make_uint2(d2, d3);
    *reinterpret_cast<uint2*>(dst_lane + 16ull) = make_uint2(d4, d5);
    *reinterpret_cast<uint2*>(dst_lane + 24ull) = make_uint2(d6, d7);
    *reinterpret_cast<uint2*>(dst_lane + 32ull) = make_uint2(d8, d9);
}

// Unit-tiled SWAR TrellisU5 WMMA kernel body:
//   NW: waves per workgroup (4 or 8 -> 64 or 128 output rows/block)
//   ROT_MODE: 0 = no rotation, 1 = blockIdx.x % nkb
//   DUAL: true = NT=32 (handles T=6..16 in single-tile fast path and T=32 in dual-tile path);
//         false = NT=16
//   RS_EPI: true = defer row_scales multiply to epilogue (saves 8 VGPRs & 8 muls/kb)
template <uint32_t NW, uint32_t ROT_MODE, bool DUAL, bool RS_EPI = true>
__device__ __forceinline__ void ferrite_w66_u5_wmma_body(
    const int8_t* __restrict__ x_i8,        // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,     // [T, k_dim / 128]
    const uint8_t* __restrict__ w_units,    // unit-tiled [out_dim/16, k_dim/128, 1280]
    const float* __restrict__ row_scales,   // [out_dim] f32
    uint16_t* __restrict__ out_bf16,        // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    constexpr uint32_t NT = DUAL ? 32u : 16u;

    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t n_rt = out_dim >> 4;
    const uint32_t rt = blockIdx.x * NW + wave;
    const uint32_t row0 = rt * 16u;
    if (rt >= n_rt) return;

    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const bool dual_active = DUAL && (t_cnt > 16u);

    const uint8_t* w_base = ferrite_w66_uniform(w_units);
    uint8_t* const trw = s_tr + wave * kTrBytes;

    [[maybe_unused]] float rs[8];
    if constexpr (!RS_EPI) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = row0 + h * 8u + j;
            rs[j] = (row_g < out_dim) ? ferrite_w66_ldg(row_scales + row_g) : 0.0f;
        }
    }

    const uint32_t run_first_tile = rt & ~15u;
    const uint32_t run_tiles = min(16u, n_rt - run_first_tile);

    const uint32_t rot = (ROT_MODE == 1u) ? (blockIdx.x % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (ROT_MODE == 0u) return k;
        const uint32_t r = k + rot;
        return (r >= nkb) ? (r - nkb) : r;
    };

    const uint32_t c0_clamped = min(c, t_cnt - 1u);
    const int8_t* x_c0 = x_i8 + static_cast<uint64_t>(t0 + c0_clamped) * k_dim;
    const float* xs_c0 = x_scales + static_cast<uint64_t>(t0 + c0_clamped) * nkb;

    const uint32_t c1_clamped = min(16u + c, t_cnt - 1u);
    const int8_t* x_c1 = x_i8 + static_cast<uint64_t>(t0 + c1_clamped) * k_dim;
    const float* xs_c1 = x_scales + static_cast<uint64_t>(t0 + c1_clamped) * nkb;

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    FerriteW66Raw cur = ferrite_w66_fetch_unit(w_base, rt, kx(0u), nkb, run_first_tile, run_tiles, lane, true);
    FerriteW66Raw nxt{};

    #pragma unroll 1
    for (uint32_t kq = 0u; kq < nkb; ++kq) {
        const uint32_t kb = kx(kq);

        if (dual_active) {
            const float xsc0 = ferrite_w66_ldg(xs_c0 + kb);
            const float xsc1 = ferrite_w66_ldg(xs_c1 + kb);
            const int8_t* xk0 = x_c0 + kb * 128u + h * 8u;
            const int8_t* xk1 = x_c1 + kb * 128u + h * 8u;
            ferrite_w38_i2v b0[8], b1[8];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                b0[ks] = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk0 + ks * 16u));
                b1[ks] = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk1 + ks * 16u));
            }
            if (kq + 1u < nkb) {
                nxt = ferrite_w66_fetch_unit(w_base, rt, kx(kq + 1u), nkb, run_first_tile, run_tiles, lane, true);
            }
            ferrite_w66_decode_to_lds(cur, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    trw + c * kTrPitch + ks * 16u + h * 8u);
                raw0 = ferrite_w38_i8_step(a_frag, b0[ks], raw0);
                raw1 = ferrite_w38_i8_step(a_frag, b1[ks], raw1);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if constexpr (RS_EPI) {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0, acc0[j]);
                    acc1[j] = fmaf(static_cast<float>(raw1[j]), xsc1, acc1[j]);
                } else {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0 * rs[j], acc0[j]);
                    acc1[j] = fmaf(static_cast<float>(raw1[j]), xsc1 * rs[j], acc1[j]);
                }
            }
        } else {
            const float xsc0 = ferrite_w66_ldg(xs_c0 + kb);
            const int8_t* xk0 = x_c0 + kb * 128u + h * 8u;
            ferrite_w38_i2v b0[8];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                b0[ks] = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk0 + ks * 16u));
            }
            if (kq + 1u < nkb) {
                nxt = ferrite_w66_fetch_unit(w_base, rt, kx(kq + 1u), nkb, run_first_tile, run_tiles, lane, true);
            }
            ferrite_w66_decode_to_lds(cur, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    trw + c * kTrPitch + ks * 16u + h * 8u);
                raw0 = ferrite_w38_i8_step(a_frag, b0[ks], raw0);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if constexpr (RS_EPI) {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0, acc0[j]);
                } else {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0 * rs[j], acc0[j]);
                }
            }
        }

        if (kq + 1u < nkb) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            cur = nxt;
        }
    }

    const uint32_t row_base = row0 + h * 8u;
    if constexpr (RS_EPI) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = row_base + j;
            rs[j] = (row_g < out_dim) ? ferrite_w66_ldg(row_scales + row_g) : 0.0f;
        }
    }
    if (t0 + c < t_total) {
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float v = RS_EPI ? (acc0[j] * rs[j]) : acc0[j];
            packed[j] = ferrite_f32_to_bf16(v);
        }
        uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
        if (row_base + 8u <= out_dim) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = packed[j];
            }
        }
    }
    if (dual_active && (t0 + 16u + c < t_total)) {
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float v = RS_EPI ? (acc1[j] * rs[j]) : acc1[j];
            packed[j] = ferrite_f32_to_bf16(v);
        }
        uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + 16u + c) * out_dim + row_base;
        if (row_base + 8u <= out_dim) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = packed[j];
            }
        }
    }
}

// TPW=2 body: each wave handles 2 vertically adjacent tiles (rt0 = 2*..., rt1 = rt0+1).
// Shares x_i8 + x_scales across both tiles AND eliminates rt1's 4 rp global loads
// (reusing cur0.d[0,2,5,7] in registers).
template <uint32_t NW, uint32_t ROT_MODE>
__device__ __forceinline__ void ferrite_w66_u5_wmma_tpw2_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t n_rt = out_dim >> 4;
    const uint32_t rt0 = (blockIdx.x * NW + wave) * 2u;
    const uint32_t rt1 = rt0 + 1u;
    if (rt0 >= n_rt) return;
    const bool live1 = (rt1 < n_rt);

    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    const uint8_t* w_base = ferrite_w66_uniform(w_units);
    uint8_t* const trw = s_tr + wave * kTrBytes;

    const uint32_t run_first_tile = rt0 & ~15u;
    const uint32_t run_tiles = min(16u, n_rt - run_first_tile);

    const uint32_t rot = (ROT_MODE == 1u) ? (blockIdx.x % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (ROT_MODE == 0u) return k;
        const uint32_t r = k + rot;
        return (r >= nkb) ? (r - nkb) : r;
    };

    const uint32_t c_clamped = min(c, t_cnt - 1u);
    const int8_t* x_c = x_i8 + static_cast<uint64_t>(t0 + c_clamped) * k_dim;
    const float* xs_c = x_scales + static_cast<uint64_t>(t0 + c_clamped) * nkb;

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    FerriteW66Raw cur0 = ferrite_w66_fetch_unit(w_base, rt0, kx(0u), nkb, run_first_tile, run_tiles, lane, true);
    FerriteW66Raw nxt0{};

    #pragma unroll 1
    for (uint32_t kq = 0u; kq < nkb; ++kq) {
        const uint32_t kb = kx(kq);
        const float xsc = ferrite_w66_ldg(xs_c + kb);
        const int8_t* xk = x_c + kb * 128u + h * 8u;
        ferrite_w38_i2v b[8];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            b[ks] = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk + ks * 16u));
        }

        FerriteW66Raw cur1{};
        if (live1) {
            cur1 = ferrite_w66_fetch_unit_nop(w_base, rt1, kb, nkb, lane, cur0);
        }

        ferrite_w66_decode_to_lds(cur0, lane, trw);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

        ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                trw + c * kTrPitch + ks * 16u + h * 8u);
            raw0 = ferrite_w38_i8_step(a_frag, b[ks], raw0);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc, acc0[j]);
        }

        if (kq + 1u < nkb) {
            nxt0 = ferrite_w66_fetch_unit(w_base, rt0, kx(kq + 1u), nkb, run_first_tile, run_tiles, lane, true);
        }

        if (live1) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w66_decode_to_lds(cur1, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    trw + c * kTrPitch + ks * 16u + h * 8u);
                raw1 = ferrite_w38_i8_step(a_frag, b[ks], raw1);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc1[j] = fmaf(static_cast<float>(raw1[j]), xsc, acc1[j]);
            }
        }

        if (kq + 1u < nkb) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            cur0 = nxt0;
        }
    }

    if (t0 + c < t_total) {
        {
            const uint32_t rb0 = rt0 * 16u + h * 8u;
            uint16_t packed[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float rs_j = (rb0 + j < out_dim) ? ferrite_w66_ldg(row_scales + rb0 + j) : 0.0f;
                packed[j] = ferrite_f32_to_bf16(acc0[j] * rs_j);
            }
            uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + rb0;
            if (rb0 + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (rb0 + j < out_dim) dst[j] = packed[j];
                }
            }
        }
        if (live1) {
            const uint32_t rb1 = rt1 * 16u + h * 8u;
            uint16_t packed[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float rs_j = (rb1 + j < out_dim) ? ferrite_w66_ldg(row_scales + rb1 + j) : 0.0f;
                packed[j] = ferrite_f32_to_bf16(acc1[j] * rs_j);
            }
            uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + rb1;
            if (rb1 + 8u <= out_dim) {
                *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (rb1 + j < out_dim) dst[j] = packed[j];
                }
            }
        }
    }
}

// KW=2/4 body: RTB output tiles per block, KW K-waves per tile, 1-step cur/nxt prefetch.
template <uint32_t RTB, uint32_t KW, uint32_t ROT_MODE, bool DUAL = false, bool RS_EPI = true>
__device__ __forceinline__ void ferrite_w66_u5_wmma_kw_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    constexpr uint32_t NW = RTB * KW;
    constexpr uint32_t NT = DUAL ? 32u : 16u;
    union SharedMem {
        uint8_t tr[NW * kTrBytes];
        float red[RTB][KW][8u * 32u];
    };
    __shared__ __attribute__((aligned(16))) SharedMem smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t rtb = wave / KW;
    const uint32_t kph = wave % KW;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t nkb = k_dim >> 7;
    const uint32_t n_rt = out_dim >> 4;
    const uint32_t rt = blockIdx.x * RTB + rtb;
    const uint32_t row0 = rt * 16u;
    const bool live_tile = (rt < n_rt);

    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const bool dual_active = DUAL && (t_cnt > 16u);

    const uint8_t* w_base = ferrite_w66_uniform(w_units);
    uint8_t* const trw = smem.tr + wave * kTrBytes;

    [[maybe_unused]] float rs[8];
    if constexpr (!RS_EPI) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row_g = row0 + h * 8u + j;
            rs[j] = (live_tile && row_g < out_dim) ? ferrite_w66_ldg(row_scales + row_g) : 0.0f;
        }
    }

    const uint32_t run_first_tile = rt & ~15u;
    const uint32_t run_tiles = min(16u, n_rt - run_first_tile);

    const uint32_t rot = (ROT_MODE == 1u) ? (blockIdx.x % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (ROT_MODE == 0u) return k;
        const uint32_t r = k + rot;
        return (r >= nkb) ? (r - nkb) : r;
    };

    const uint32_t c0_clamped = min(c, t_cnt - 1u);
    const int8_t* x_c0 = x_i8 + static_cast<uint64_t>(t0 + c0_clamped) * k_dim;
    const float* xs_c0 = x_scales + static_cast<uint64_t>(t0 + c0_clamped) * nkb;

    const uint32_t c1_clamped = min(16u + c, t_cnt - 1u);
    const int8_t* x_c1 = x_i8 + static_cast<uint64_t>(t0 + c1_clamped) * k_dim;
    const float* xs_c1 = x_scales + static_cast<uint64_t>(t0 + c1_clamped) * nkb;

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    FerriteW66Raw cur = ferrite_w66_fetch_unit(w_base, rt, kx(kph), nkb, run_first_tile, run_tiles, lane, live_tile && (kph < nkb));
    FerriteW66Raw nxt{};

    #pragma unroll 1
    for (uint32_t kq = kph; kq < nkb; kq += KW) {
        if (!live_tile) break;
        const uint32_t kb = kx(kq);

        if (dual_active) {
            const float xsc0 = ferrite_w66_ldg(xs_c0 + kb);
            const float xsc1 = ferrite_w66_ldg(xs_c1 + kb);
            const int8_t* xk0 = x_c0 + kb * 128u + h * 8u;
            const int8_t* xk1 = x_c1 + kb * 128u + h * 8u;
            ferrite_w38_i2v bcur0 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk0));
            ferrite_w38_i2v bcur1 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk1));
            if (kq + KW < nkb) {
                nxt = ferrite_w66_fetch_unit(w_base, rt, kx(kq + KW), nkb, run_first_tile, run_tiles, lane, true);
            }
            ferrite_w66_decode_to_lds(cur, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                ferrite_w38_i2v bnxt0, bnxt1;
                if (ks + 1u < 8u) {
                    bnxt0 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk0 + (ks + 1u) * 16u));
                    bnxt1 = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk1 + (ks + 1u) * 16u));
                }
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    trw + c * kTrPitch + ks * 16u + h * 8u);
                raw0 = ferrite_w38_i8_step(a_frag, bcur0, raw0);
                raw1 = ferrite_w38_i8_step(a_frag, bcur1, raw1);
                if (ks + 1u < 8u) { bcur0 = bnxt0; bcur1 = bnxt1; }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if constexpr (RS_EPI) {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0, acc0[j]);
                    acc1[j] = fmaf(static_cast<float>(raw1[j]), xsc1, acc1[j]);
                } else {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0 * rs[j], acc0[j]);
                    acc1[j] = fmaf(static_cast<float>(raw1[j]), xsc1 * rs[j], acc1[j]);
                }
            }
        } else {
            const float xsc0 = ferrite_w66_ldg(xs_c0 + kb);
            const int8_t* xk0 = x_c0 + kb * 128u + h * 8u;
            ferrite_w38_i2v b0[8];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                b0[ks] = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xk0 + ks * 16u));
            }
            if (kq + KW < nkb) {
                nxt = ferrite_w66_fetch_unit(w_base, rt, kx(kq + KW), nkb, run_first_tile, run_tiles, lane, true);
            }
            ferrite_w66_decode_to_lds(cur, lane, trw);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(
                    trw + c * kTrPitch + ks * 16u + h * 8u);
                raw0 = ferrite_w38_i8_step(a_frag, b0[ks], raw0);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if constexpr (RS_EPI) {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0, acc0[j]);
                } else {
                    acc0[j] = fmaf(static_cast<float>(raw0[j]), xsc0 * rs[j], acc0[j]);
                }
            }
        }
        if (kq + KW < nkb) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            cur = nxt;
        }
    }

    __syncthreads();
    if (live_tile) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            smem.red[rtb][kph][j * 32u + lane] = acc0[j];
        }
    }
    __syncthreads();

    const uint32_t row_base = row0 + h * 8u;
    if constexpr (RS_EPI) {
        if (live_tile && kph == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t row_g = row_base + j;
                rs[j] = (row_g < out_dim) ? ferrite_w66_ldg(row_scales + row_g) : 0.0f;
            }
        }
    }
    if (live_tile && kph == 0u && (t0 + c < t_total)) {
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < KW; ++w) s += smem.red[rtb][w][j * 32u + lane];
            packed[j] = ferrite_f32_to_bf16(RS_EPI ? (s * rs[j]) : s);
        }
        uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + c) * out_dim + row_base;
        if (row_base + 8u <= out_dim) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = packed[j];
            }
        }
    }
    if constexpr (DUAL) {
        if (dual_active) {
            __syncthreads();
            if (live_tile) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    smem.red[rtb][kph][j * 32u + lane] = acc1[j];
                }
            }
            __syncthreads();
            if (live_tile && kph == 0u && (t0 + 16u + c < t_total)) {
                uint16_t packed[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float s = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < KW; ++w) s += smem.red[rtb][w][j * 32u + lane];
                    packed[j] = ferrite_f32_to_bf16(RS_EPI ? (s * rs[j]) : s);
                }
                uint16_t* dst = out_bf16 + (static_cast<uint64_t>(t0) + 16u + c) * out_dim + row_base;
                if (row_base + 8u <= out_dim) {
                    *reinterpret_cast<ferrite_w38_u4v*>(dst) = *reinterpret_cast<const ferrite_w38_u4v*>(packed);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (row_base + j < out_dim) dst[j] = packed[j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w66_trellis_u5_wmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w66_u5_wmma_kw_body<4u, 2u, 1u, false, true>(
        x_i8, x_scales, w_units, row_scales, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w66_trellis_u5_wmma_t32(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w66_u5_wmma_body<8u, 1u, true, true>(
        x_i8, x_scales, w_units, row_scales, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w66_trellis_u5_wmma_exact(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w66_u5_wmma_body<8u, 0u, false, false>(
        x_i8, x_scales, w_units, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 81 — Wide-prefill NT=64 unit-tiled SWAR TrellisU5 WMMA kernel
// (`ferrite_w81_trellis_u5_wmma_t64`).
//
// Same 8-arg ABI as `ferrite_w66_trellis_u5_wmma_t32`, doubling the token tile
// from 32 -> 64 (4 x 16 token tiles per block) with ZERO extra LDS (reuses
// `s_tr[8 * 16 * 144]` = 18,432 B) and ZERO VGPR spills:
//   - Decodes each 128-K TrellisU5 unit into `trw` ONCE per 64 tokens,
//     halving TrellisU5 VRAM bandwidth and SWAR decode ALU vs `t32`.
//   - Runs WMMA as two sequential 32-token halves (`0..31` -> `acc0, acc1`;
//     `32..63` -> `acc2, acc3`) streaming `b` with 1-step lookahead
//     (`bcur`/`bnxt`, 8 VGPRs vs `b0[8]/b1[8]`'s 32 VGPRs), keeping peak
//     live VGPRs LOWER than `t32` with 0 B private segment and 0 spills.
//   - Wave-uniform guards skip inactive token halves on partial tail tiles.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
// ===========================================================================
template <uint32_t NW, uint32_t ROT_MODE>
__device__ __forceinline__ void ferrite_w81_u5_wmma_t64_body(
    const int8_t* __restrict__ x_i8,        // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,     // [T, k_dim / 128]
    const uint8_t* __restrict__ w_units,    // unit-tiled [out_dim/16, k_dim/128, 1280]
    const float* __restrict__ row_scales,   // [out_dim] f32
    uint16_t* __restrict__ out_bf16,        // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kTrPitch = 144u;
    constexpr uint32_t kTrBytes = 16u * kTrPitch;
    constexpr uint32_t NT = 64u;

    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;
    const uint32_t nkb = k_dim >> 7u;
    const uint32_t n_rt = out_dim >> 4u;
    const uint32_t rt = blockIdx.x * NW + wave;
    const uint32_t t0 = ferrite_block_y() * NT;
    if (rt >= n_rt || t0 >= t_total || nkb == 0u) return;

    const uint32_t row0 = rt * 16u;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const bool has_t1 = (t_cnt > 16u);
    const bool has_t2 = (t_cnt > 32u);
    const bool has_t3 = (t_cnt > 48u);

    const uint8_t* w_base = ferrite_w66_uniform(w_units);
    const int8_t* x_base = ferrite_w66_uniform(x_i8);
    const float* xs_base = ferrite_w66_uniform(x_scales);
    uint8_t* const trw = s_tr + wave * kTrBytes;
    const uint8_t* const tr_c = trw + c * kTrPitch + h * 8u;

    const uint32_t run_first_tile = rt & ~15u;
    const uint32_t run_tiles = min(16u, n_rt - run_first_tile);

    const uint32_t rot = (ROT_MODE == 1u) ? (blockIdx.x % nkb) : 0u;
    auto kx = [&](uint32_t k) -> uint32_t {
        if constexpr (ROT_MODE == 0u) return k;
        const uint32_t r = k + rot;
        return (r >= nkb) ? (r - nkb) : r;
    };

    const uint32_t tok0 = t0 + min(c, t_cnt - 1u);
    const uint32_t tok1 = t0 + min(16u + c, t_cnt - 1u);
    const uint32_t tok2 = t0 + min(32u + c, t_cnt - 1u);
    const uint32_t tok3 = t0 + min(48u + c, t_cnt - 1u);

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto run_pair = [&](uint32_t kb, uint32_t ta, uint32_t tb,
                        ferrite_w38_f32v& aa, ferrite_w38_f32v& ab) {
        const uint64_t ra = static_cast<uint64_t>(ta);
        const uint64_t rb = static_cast<uint64_t>(tb);
        const float xsca = ferrite_w66_ldg(xs_base + ra * nkb + kb);
        const float xscb = ferrite_w66_ldg(xs_base + rb * nkb + kb);
        const int8_t* xka = x_base + ra * k_dim + kb * 128u + h * 8u;
        const int8_t* xkb = x_base + rb * k_dim + kb * 128u + h * 8u;
        ferrite_w38_i2v bcura = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xka));
        ferrite_w38_i2v bcurb = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xkb));
        ferrite_w38_i8v rawa = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v rawb = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            ferrite_w38_i2v bnxta = {0, 0};
            ferrite_w38_i2v bnxtb = {0, 0};
            if (ks + 1u < 8u) {
                bnxta = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xka + (ks + 1u) * 16u));
                bnxtb = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xkb + (ks + 1u) * 16u));
            }
            const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(tr_c + ks * 16u);
            rawa = ferrite_w38_i8_step(a_frag, bcura, rawa);
            rawb = ferrite_w38_i8_step(a_frag, bcurb, rawb);
            if (ks + 1u < 8u) {
                bcura = bnxta;
                bcurb = bnxtb;
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            aa[j] = fmaf(static_cast<float>(rawa[j]), xsca, aa[j]);
            ab[j] = fmaf(static_cast<float>(rawb[j]), xscb, ab[j]);
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    auto run_single = [&](uint32_t kb, uint32_t ta, ferrite_w38_f32v& aa) {
        const uint64_t ra = static_cast<uint64_t>(ta);
        const float xsca = ferrite_w66_ldg(xs_base + ra * nkb + kb);
        const int8_t* xka = x_base + ra * k_dim + kb * 128u + h * 8u;
        ferrite_w38_i2v bcura = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xka));
        ferrite_w38_i8v rawa = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            ferrite_w38_i2v bnxta = {0, 0};
            if (ks + 1u < 8u) {
                bnxta = ferrite_w66_ldg(reinterpret_cast<const ferrite_w38_i2v*>(xka + (ks + 1u) * 16u));
            }
            const ferrite_w38_i2v a_frag = *reinterpret_cast<const ferrite_w38_i2v*>(tr_c + ks * 16u);
            rawa = ferrite_w38_i8_step(a_frag, bcura, rawa);
            if (ks + 1u < 8u) {
                bcura = bnxta;
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            aa[j] = fmaf(static_cast<float>(rawa[j]), xsca, aa[j]);
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    FerriteW66Raw cur = ferrite_w66_fetch_unit(w_base, rt, kx(0u), nkb, run_first_tile, run_tiles, lane, true);
    FerriteW66Raw nxt{};

    #pragma unroll 1
    for (uint32_t kq = 0u; kq < nkb; ++kq) {
        const uint32_t kb = kx(kq);

        if (kq + 1u < nkb) {
            nxt = ferrite_w66_fetch_unit(w_base, rt, kx(kq + 1u), nkb, run_first_tile, run_tiles, lane, true);
        }
        ferrite_w66_decode_to_lds(cur, lane, trw);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

        if (has_t1) {
            run_pair(kb, tok0, tok1, acc0, acc1);
        } else {
            run_single(kb, tok0, acc0);
        }
        if (has_t2) {
            if (has_t3) {
                run_pair(kb, tok2, tok3, acc2, acc3);
            } else {
                run_single(kb, tok2, acc2);
            }
        }

        if (kq + 1u < nkb) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            cur = nxt;
        }
    }

    const uint32_t row_base = row0 + h * 8u;
    ferrite_w38_f32v rs;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row_g = row_base + j;
        rs[j] = (row_g < out_dim) ? ferrite_w66_ldg(row_scales + row_g) : 0.0f;
    }

    const bool vec_aligned = (row_base + 8u <= out_dim) && ((out_dim & 7u) == 0u);
    auto store_tile = [&](uint32_t mt, const ferrite_w38_f32v& acc) {
        const uint32_t tok = t0 + mt * 16u + c;
        if (tok >= t_total) return;
        uint16_t* dst = out_bf16 + static_cast<uint64_t>(tok) * out_dim + row_base;
        if (vec_aligned) {
            ferrite_w38_u4v p;
            p[0] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[0] * rs[0]))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[1] * rs[1])) << 16u);
            p[1] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[2] * rs[2]))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[3] * rs[3])) << 16u);
            p[2] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[4] * rs[4]))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[5] * rs[5])) << 16u);
            p[3] = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[6] * rs[6]))
                 | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[7] * rs[7])) << 16u);
            *reinterpret_cast<ferrite_w38_u4v*>(dst) = p;
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (row_base + j < out_dim) dst[j] = ferrite_f32_to_bf16(acc[j] * rs[j]);
            }
        }
    };

    store_tile(0u, acc0);
    if (has_t1) store_tile(1u, acc1);
    if (has_t2) store_tile(2u, acc2);
    if (has_t3) store_tile(3u, acc3);
}

// Wide-prefill NT=64 unit-tiled SWAR TrellisU5 WMMA kernel.
// Same 8-arg ABI as `ferrite_w66_trellis_u5_wmma_t32`.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_trellis_u5_wmma_t64(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_units,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w81_u5_wmma_t64_body<8u, 1u>(
        x_i8, x_scales, w_units, row_scales, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 68B — PROBE-ONLY dense-i8 scalar & f32 baselines and candidates.
// ===========================================================================

// Exact pre-68B baseline copy of ferrite_dense_i8_proj_bf16_batched_scalar.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w68b_i8_scalar_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    const bool row_valid = (row < out_dim);
    const int8_t* w_row = row_valid ? (w_i8 + static_cast<uint64_t>(row) * k_dim) : nullptr;
    const uint16_t* ws_row = row_valid ? (w_scales_bf16 + static_cast<uint64_t>(row) * groups) : nullptr;

    float acc[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;

    auto dot_step = [&](const uint4& wv, uint16_t ws_raw, uint32_t lbyte, uint32_t lg) {
        const float wsc = ferrite_bf16_to_f32(ws_raw);
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t tb = p * 4u;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(s_x + (tb + 0u) * 2048u + lbyte);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(s_x + (tb + 1u) * 2048u + lbyte);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(s_x + (tb + 2u) * 2048u + lbyte);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(s_x + (tb + 3u) * 2048u + lbyte);
            const float xs0 = s_xs[(tb + 0u) * 16u + lg];
            const float xs1 = s_xs[(tb + 1u) * 16u + lg];
            const float xs2 = s_xs[(tb + 2u) * 16u + lg];
            const float xs3 = s_xs[(tb + 3u) * 16u + lg];
            int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
            i0 = __builtin_amdgcn_sudot4(true, wv.x, true, xv0.x, i0, false);
            i0 = __builtin_amdgcn_sudot4(true, wv.y, true, xv0.y, i0, false);
            i0 = __builtin_amdgcn_sudot4(true, wv.z, true, xv0.z, i0, false);
            i0 = __builtin_amdgcn_sudot4(true, wv.w, true, xv0.w, i0, false);
            i1 = __builtin_amdgcn_sudot4(true, wv.x, true, xv1.x, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv.y, true, xv1.y, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv.z, true, xv1.z, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv.w, true, xv1.w, i1, false);
            i2 = __builtin_amdgcn_sudot4(true, wv.x, true, xv2.x, i2, false);
            i2 = __builtin_amdgcn_sudot4(true, wv.y, true, xv2.y, i2, false);
            i2 = __builtin_amdgcn_sudot4(true, wv.z, true, xv2.z, i2, false);
            i2 = __builtin_amdgcn_sudot4(true, wv.w, true, xv2.w, i2, false);
            i3 = __builtin_amdgcn_sudot4(true, wv.x, true, xv3.x, i3, false);
            i3 = __builtin_amdgcn_sudot4(true, wv.y, true, xv3.y, i3, false);
            i3 = __builtin_amdgcn_sudot4(true, wv.z, true, xv3.z, i3, false);
            i3 = __builtin_amdgcn_sudot4(true, wv.w, true, xv3.w, i3, false);
            acc[tb + 0u] = fmaf(static_cast<float>(i0), xs0 * wsc, acc[tb + 0u]);
            acc[tb + 1u] = fmaf(static_cast<float>(i1), xs1 * wsc, acc[tb + 1u]);
            acc[tb + 2u] = fmaf(static_cast<float>(i2), xs2 * wsc, acc[tb + 2u]);
            acc[tb + 3u] = fmaf(static_cast<float>(i3), xs3 * wsc, acc[tb + 3u]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 2048u) {
        const uint32_t chunk = min(2048u, k_dim - k0);
        if (chunk == 2048u) {
            const uint32_t n_vec = t_cnt << 7u;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t tt = i >> 7u;
                const uint32_t col = (i & 127u) << 4u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                *reinterpret_cast<uint4*>(s_x + tt * 2048u + col) =
                    *reinterpret_cast<const uint4*>(x_i8 + tok * k_dim + k0 + col);
            }
            const uint32_t n_sc = t_cnt << 4u;
            if (tid < n_sc) {
                const uint32_t tt = tid >> 4u;
                const uint32_t sg = tid & 15u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                s_xs[tid] = x_scales[tok * groups + (k0 >> 7u) + sg];
            }
        } else {
            const uint32_t vec_per_row = chunk >> 4u;
            const uint32_t n_vec = t_cnt * vec_per_row;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t tt = i / vec_per_row;
                const uint32_t col = (i - tt * vec_per_row) << 4u;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                *reinterpret_cast<uint4*>(s_x + tt * 2048u + col) =
                    *reinterpret_cast<const uint4*>(x_i8 + tok * k_dim + k0 + col);
            }
            const uint32_t sc_per_row = chunk >> 7u;
            const uint32_t n_sc = t_cnt * sc_per_row;
            for (uint32_t i = tid; i < n_sc; i += 256u) {
                const uint32_t tt = i / sc_per_row;
                const uint32_t sg = i - tt * sc_per_row;
                const uint64_t tok = static_cast<uint64_t>(t0) + tt;
                s_xs[tt * 16u + sg] = x_scales[tok * groups + (k0 >> 7u) + sg];
            }
        }

        const uint32_t n_steps = (chunk + 511u) >> 9u;
        uint4 cur_wv = {0u, 0u, 0u, 0u};
        uint16_t cur_ws = 0u;
        if (row_valid && n_steps > 0u) {
            cur_wv = *reinterpret_cast<const uint4*>(w_row + k0 + lane * 16u);
            cur_ws = ws_row[(k0 >> 7u) + (lane >> 3u)];
        }
        __syncthreads();

        if (row_valid && n_steps > 0u) {
            #pragma unroll 1
            for (uint32_t step = 0u; step < n_steps; ++step) {
                uint4 nxt_wv = {0u, 0u, 0u, 0u};
                uint16_t nxt_ws = 0u;
                if (step + 1u < n_steps) {
                    const uint32_t ngstep = (k0 >> 9u) + step + 1u;
                    nxt_wv = *reinterpret_cast<const uint4*>(w_row + ngstep * 512u + lane * 16u);
                    nxt_ws = ws_row[ngstep * 4u + (lane >> 3u)];
                }
                const uint32_t lg = step * 4u + (lane >> 3u);
                dot_step(cur_wv, cur_ws, step * 512u + lane * 16u, lg);
                cur_wv = nxt_wv;
                cur_ws = nxt_ws;
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            if (tt < t_cnt) {
                const float r = wave32_reduce_sum(acc[tt]);
                if (lane == 0u) {
                    out_bf16[(static_cast<uint64_t>(t0) + tt) * out_dim + row] = ferrite_f32_to_bf16(r);
                }
            }
        }
    }
}


// Probe-only pre-68B baseline copy of ferrite_dense_i8_proj_f32_batched (shexp_down).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w68b_i8_f32_pre(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    float* __restrict__ out_f32,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_dense_i8_proj_wmma_batched_body<true>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_f32, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 83 — Wide-prefill dense-trunk kernels (gfx1201, 0 spills):
//   1. ferrite_w83_trellis_u5_decode_i8        (one-shot unit-tiled TrellisU5 -> row-major i8)
//   2. ferrite_w83_dense_i8_proj_bf16_t128     (128x128 tile, kGroupM=8 L2 swizzle, ROWM)
//   3. ferrite_w83_dense_i8_proj_f32_t128      (128x128 tile, kGroupM=8 L2 swizzle, ROWM -> f32)
//   4. ferrite_w83_dense_i8_rowscale_bf16_t128 (128x128 tile, kGroupM=8 L2 swizzle, f32 row_scales)
//   5. ferrite_w83_dense_bf16_proj_wmma_t32    (BF16 WMMA T=32 split-K=4 -> f32)
//   6. ferrite_w83_shexp_i8_gate_up_silu_had_t64 (T=64 INT8 WMMA + DPP FWHT-128)
// ===========================================================================

// ---------------------------------------------------------------------------
// 1. One-shot cooperative decode of unit-tiled 1280-B TrellisU5 -> row-major
//    int8_t [out_dim, k_dim]. Bit-for-bit identical to ferrite_w66_decode_to_lds.
//    Grid: (ceil(out_dim / 128), k_dim / 128, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
template <uint32_t Q>
__device__ __forceinline__ void ferrite_w83_decode_q_store(
    uint32_t c00, uint32_t c01, uint32_t c02, uint32_t m00, uint32_t m01,
    uint32_t c10, uint32_t c11, uint32_t c12, uint32_t m10, uint32_t m11,
    uint32_t c20, uint32_t c21, uint32_t c22, uint32_t m20, uint32_t m21,
    uint32_t c30, uint32_t c31, uint32_t c32, uint32_t m30, uint32_t m31,
    int8_t* __restrict__ base_out,
    uint32_t k_dim
) {
    const int v0 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c00, c01, c02, m00, m01));
    const int v1 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c10, c11, c12, m10, m11));
    const int v2 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c20, c21, c22, m20, m21));
    const int v3 = ferrite_w66_trellis_mad_q(ferrite_w66_u5_state<Q>(c30, c31, c32, m30, m31));
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(v1), static_cast<uint32_t>(v0), 0x0c0c0400u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(v3), static_cast<uint32_t>(v2), 0x0c0c0400u);
    const uint32_t packed = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
    *reinterpret_cast<uint32_t*>(base_out + static_cast<uint64_t>(15u - Q) * k_dim) = packed;
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_trellis_u5_decode_i8(
    const uint8_t* __restrict__ codes_u5,   // unit-tiled 1280-B/unit TrellisU5 layout
    int8_t* __restrict__ out_i8,            // [out_dim, k_dim] row-major int8
    uint32_t k_dim,
    uint32_t out_dim
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t n_rt = out_dim >> 4u;
    const uint32_t nkb = k_dim >> 7u;
    const uint32_t rt = blockIdx.x * 8u + wave;
    const uint32_t kb = ferrite_block_y();
    if (rt >= n_rt || kb >= nkb) return;

    const uint32_t run_first_tile = rt & ~15u;
    const uint32_t run_tiles = min(16u, n_rt - run_first_tile);
    const uint8_t* w_base = ferrite_w66_uniform(codes_u5);
    const FerriteW66Raw cur = ferrite_w66_fetch_unit(
        w_base, rt, kb, nkb, run_first_tile, run_tiles, lane, true);

    const uint32_t c00 = cur.d[0];
    const uint32_t c01 = cur.d[1];
    const uint32_t c02 = __builtin_amdgcn_perm(cur.p[0], cur.d[2], 0x05040100u);
    const uint32_t m00 = __builtin_amdgcn_alignbit(c01, c00, 16u);
    const uint32_t m01 = __builtin_amdgcn_alignbit(c02, c01, 16u);

    const uint32_t c10 = __builtin_amdgcn_alignbit(cur.d[3], cur.d[2], 16u);
    const uint32_t c11 = __builtin_amdgcn_alignbit(cur.d[4], cur.d[3], 16u);
    const uint32_t c12 = __builtin_amdgcn_perm(cur.p[1], cur.d[4], 0x07060302u);
    const uint32_t m10 = __builtin_amdgcn_alignbit(c11, c10, 16u);
    const uint32_t m11 = __builtin_amdgcn_alignbit(c12, c11, 16u);

    const uint32_t c20 = cur.d[5];
    const uint32_t c21 = cur.d[6];
    const uint32_t c22 = __builtin_amdgcn_perm(cur.p[2], cur.d[7], 0x05040100u);
    const uint32_t m20 = __builtin_amdgcn_alignbit(c21, c20, 16u);
    const uint32_t m21 = __builtin_amdgcn_alignbit(c22, c21, 16u);

    const uint32_t c30 = __builtin_amdgcn_alignbit(cur.d[8], cur.d[7], 16u);
    const uint32_t c31 = __builtin_amdgcn_alignbit(cur.d[9], cur.d[8], 16u);
    const uint32_t c32 = __builtin_amdgcn_perm(cur.p[3], cur.d[9], 0x07060302u);
    const uint32_t m30 = __builtin_amdgcn_alignbit(c31, c30, 16u);
    const uint32_t m31 = __builtin_amdgcn_alignbit(c32, c31, 16u);

    int8_t* const base_out = out_i8
        + static_cast<uint64_t>(rt) * 16ull * k_dim
        + static_cast<uint64_t>(kb) * 128ull
        + 4ull * lane;

    #define FERRITE_W83_DEC_Q(Q) \
        ferrite_w83_decode_q_store<Q>( \
            c00, c01, c02, m00, m01, \
            c10, c11, c12, m10, m11, \
            c20, c21, c22, m20, m21, \
            c30, c31, c32, m30, m31, \
            base_out, k_dim)
    FERRITE_W83_DEC_Q(0);  FERRITE_W83_DEC_Q(1);  FERRITE_W83_DEC_Q(2);  FERRITE_W83_DEC_Q(3);
    FERRITE_W83_DEC_Q(4);  FERRITE_W83_DEC_Q(5);  FERRITE_W83_DEC_Q(6);  FERRITE_W83_DEC_Q(7);
    FERRITE_W83_DEC_Q(8);  FERRITE_W83_DEC_Q(9);  FERRITE_W83_DEC_Q(10); FERRITE_W83_DEC_Q(11);
    FERRITE_W83_DEC_Q(12); FERRITE_W83_DEC_Q(13); FERRITE_W83_DEC_Q(14); FERRITE_W83_DEC_Q(15);
    #undef FERRITE_W83_DEC_Q
}

// ---------------------------------------------------------------------------
// 2-4. Wide-prefill 128x128 INT8 WMMA dense projections (kGroupM=8 L2
//      swizzle, ROWM row-major w_i8, double-buffered s_x[2][128 * 72]).
//      Grid: (ceil(out_dim / 128), ceil(t_total / 128), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
struct FerriteW83Stage8 {
    uint4 v;
    uint4 w;
};

__device__ __forceinline__ ferrite_w38_i2v ferrite_w83_frag_of(const FerriteW83Stage8& s, uint32_t t) {
    ferrite_w38_i2v f;
    if (t == 0u)      { f[0] = static_cast<int>(s.v.x); f[1] = static_cast<int>(s.v.y); }
    else if (t == 1u) { f[0] = static_cast<int>(s.v.z); f[1] = static_cast<int>(s.v.w); }
    else if (t == 2u) { f[0] = static_cast<int>(s.w.x); f[1] = static_cast<int>(s.w.y); }
    else              { f[0] = static_cast<int>(s.w.z); f[1] = static_cast<int>(s.w.w); }
    return f;
}

template <bool F32_OUT, bool ROWSCALE>
__device__ __forceinline__ void ferrite_w83_dense_i8_proj_t128_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const void* __restrict__ w_scales_ptr,
    void* __restrict__ out_ptr,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPWW = 4u, kPWA = 2u, kPTW = 2u, kPTA = 4u;
    constexpr uint32_t kPBN = 128u, kPBM = 128u, kPFK = 64u;
    constexpr uint32_t kPitch = kPFK + 8u; // 72 B -> 0 bank conflicts on ds_read_b64
    constexpr uint32_t kGroupM = 8u;

    const uint32_t num_n = (out_dim + 127u) >> 7u;
    const uint32_t num_m = (t_total + 127u) >> 7u;
    const uint32_t groups = k_dim >> 7u;
    if (blockIdx.x >= num_n || ferrite_block_y() >= num_m || groups == 0u || out_dim == 0u || t_total == 0u) return;

    __shared__ __attribute__((aligned(16))) int8_t s_x[2u][kPBM * kPitch];
    __shared__ float s_xsc[2u][kPBM];
    __shared__ uint16_t s_ws[2u][kPBN];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t ww = wave & (kPWW - 1u);
    const uint32_t wa = wave >> 2u; // wave / kPWW

    uint32_t bm = ferrite_block_y();
    uint32_t bn = blockIdx.x;
    if (num_m > kGroupM) {
        const uint32_t per = kGroupM * num_n;
        const uint32_t lin = ferrite_block_y() * num_n + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM;
        const uint32_t r = lin % per;
        const uint32_t gm = min(num_m - first, kGroupM);
        bm = first + (r % gm);
        bn = r / gm;
    }

    const uint32_t m0 = bm * kPBM;
    const uint32_t n0 = bn * kPBN;
    const uint32_t arow = wa * kPTA * 16u;

    const uint32_t sr = tid >> 1u;          // 0..127
    const uint32_t sc = (tid & 1u) << 5u;   // 0 or 32
    const int8_t* const asrc = x_i8
        + static_cast<uint64_t>(min(m0 + sr, t_total - 1u)) * k_dim + sc;
    const float* const ssrc = x_scales
        + static_cast<uint64_t>(min(m0 + (tid & 127u), t_total - 1u)) * groups;
    const uint16_t* const wssrc = ROWSCALE ? nullptr
        : (static_cast<const uint16_t*>(w_scales_ptr)
           + static_cast<uint64_t>(min(n0 + (tid & 127u), out_dim - 1u)) * groups);

    const uint32_t wrow0 = min(n0 + (ww * kPTW + 0u) * 16u + c, out_dim - 1u);
    const uint32_t wrow1 = min(n0 + (ww * kPTW + 1u) * 16u + c, out_dim - 1u);
    const int8_t* const wsrc0 = w_i8 + static_cast<uint64_t>(wrow0) * k_dim + h * 8u;
    const int8_t* const wsrc1 = w_i8 + static_cast<uint64_t>(wrow1) * k_dim + h * 8u;

    auto load_a = [&](uint32_t k0) -> FerriteW83Stage8 {
        FerriteW83Stage8 s;
        s.v = *reinterpret_cast<const uint4*>(asrc + k0);
        s.w = *reinterpret_cast<const uint4*>(asrc + k0 + 16u);
        return s;
    };
    auto store_a = [&](uint32_t slot, const FerriteW83Stage8& s) {
        int8_t* const dst = s_x[slot] + sr * kPitch + sc;
        *reinterpret_cast<uint2*>(dst + 0u)  = make_uint2(s.v.x, s.v.y);
        *reinterpret_cast<uint2*>(dst + 8u)  = make_uint2(s.v.z, s.v.w);
        *reinterpret_cast<uint2*>(dst + 16u) = make_uint2(s.w.x, s.w.y);
        *reinterpret_cast<uint2*>(dst + 24u) = make_uint2(s.w.z, s.w.w);
    };
    auto load_w = [&](uint32_t i, uint32_t k0) -> FerriteW83Stage8 {
        const int8_t* const src = ((i == 0u) ? wsrc0 : wsrc1) + k0;
        const uint2 f0 = *reinterpret_cast<const uint2*>(src + 0u);
        const uint2 f1 = *reinterpret_cast<const uint2*>(src + 16u);
        const uint2 f2 = *reinterpret_cast<const uint2*>(src + 32u);
        const uint2 f3 = *reinterpret_cast<const uint2*>(src + 48u);
        FerriteW83Stage8 s;
        s.v = make_uint4(f0.x, f0.y, f1.x, f1.y);
        s.w = make_uint4(f2.x, f2.y, f3.x, f3.y);
        return s;
    };

    ferrite_w38_f32v out[kPTW][kPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kPTA; ++j) {
            out[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    FerriteW83Stage8 pa = load_a(0u);
    FerriteW83Stage8 w0[kPTW], w1[kPTW];
    w0[0] = load_w(0u, 0u);
    w0[1] = load_w(1u, 0u);
    float scn = 0.0f;
    uint16_t wscn = 0u;
    if (tid < 128u) {
        s_xsc[0][tid] = ssrc[0];
        scn = ssrc[min(1u, groups - 1u)];
        if constexpr (!ROWSCALE) {
            s_ws[0][tid] = wssrc[0];
            wscn = wssrc[min(1u, groups - 1u)];
        }
    }

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        ferrite_w38_i8v raw[kPTW][kPTA];
        #pragma unroll
        for (uint32_t i = 0u; i < kPTW; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < kPTA; ++j) {
                raw[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        auto run_half = [&](uint32_t half, FerriteW83Stage8 (&cur)[kPTW], FerriteW83Stage8 (&nxt)[kPTW]) {
            store_a(half, pa);
            if (half == 1u && tid < 128u) {
                const uint32_t nxt_g = (g + 1u) & 1u;
                s_xsc[nxt_g][tid] = scn;
                if constexpr (!ROWSCALE) s_ws[nxt_g][tid] = wscn;
            }
            ferrite_w81_lds_barrier();
            const uint32_t c1 = min(g * 128u + (half + 1u) * kPFK, k_dim - kPFK);
            pa = load_a(c1);
            nxt[0] = load_w(0u, c1);
            nxt[1] = load_w(1u, c1);
            if (half == 1u && tid < 128u) {
                const uint32_t g2 = min(g + 2u, groups - 1u);
                scn = ssrc[g2];
                if constexpr (!ROWSCALE) wscn = wssrc[g2];
            }
            const int8_t* const sx_base = s_x[half] + (arow + c) * kPitch + h * 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                ferrite_w38_i2v bf[kPTA];
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    bf[j] = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sx_base + j * 16u * kPitch + ks * 16u);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < kPTW; ++i) {
                    const ferrite_w38_i2v af = ferrite_w83_frag_of(cur[i], ks);
                    #pragma unroll
                    for (uint32_t j = 0u; j < kPTA; ++j) {
                        raw[i][j] = ferrite_w38_i8_step(af, bf[j], raw[i][j]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        };

        run_half(0u, w0, w1);
        run_half(1u, w1, w0);

        #pragma unroll
        for (uint32_t i = 0u; i < kPTW; ++i) {
            if constexpr (ROWSCALE) {
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    const float as = s_xsc[g & 1u][arow + j * 16u + c];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        out[i][j][t] = fmaf(static_cast<float>(raw[i][j][t]), as, out[i][j][t]);
                    }
                }
            } else {
                const uint16_t* const ws_ptr = s_ws[g & 1u] + (ww * kPTW + i) * 16u + h * 8u;
                ferrite_w38_f32v ws_f;
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    ws_f[t] = ferrite_bf16_to_f32(ws_ptr[t]);
                }
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    const float as = s_xsc[g & 1u][arow + j * 16u + c];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        out[i][j][t] = fmaf(static_cast<float>(raw[i][j][t]), ws_f[t] * as, out[i][j][t]);
                    }
                }
            }
        }
    }

    const bool out_aligned = F32_OUT ? ((out_dim & 3u) == 0u) : ((out_dim & 7u) == 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i) {
        const uint32_t n = n0 + (ww * kPTW + i) * 16u + h * 8u;
        ferrite_w38_f32v rs;
        if constexpr (ROWSCALE) {
            const float* const row_scales = static_cast<const float*>(w_scales_ptr);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                rs[t] = (n + t < out_dim) ? ferrite_w66_ldg(row_scales + n + t) : 0.0f;
            }
        }
        const bool vec_ok = out_aligned && (n + 8u <= out_dim);
        #pragma unroll
        for (uint32_t j = 0u; j < kPTA; ++j) {
            const uint32_t m = m0 + arow + j * 16u + c;
            if (m < t_total) {
                ferrite_w38_f32v v = out[i][j];
                if constexpr (ROWSCALE) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) v[t] *= rs[t];
                }
                if constexpr (F32_OUT) {
                    float* const dst = static_cast<float*>(out_ptr)
                        + static_cast<uint64_t>(m) * out_dim + n;
                    if (vec_ok) {
                        *reinterpret_cast<float4*>(dst + 0u) = make_float4(v[0], v[1], v[2], v[3]);
                        *reinterpret_cast<float4*>(dst + 4u) = make_float4(v[4], v[5], v[6], v[7]);
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (n + t < out_dim) dst[t] = v[t];
                        }
                    }
                } else {
                    uint16_t* const dst = static_cast<uint16_t*>(out_ptr)
                        + static_cast<uint64_t>(m) * out_dim + n;
                    if (vec_ok) {
                        ferrite_w38_u4v p;
                        p[0] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[0]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[1])) << 16u);
                        p[1] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[2]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[3])) << 16u);
                        p[2] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[4]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[5])) << 16u);
                        p[3] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[6]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[7])) << 16u);
                        *reinterpret_cast<ferrite_w38_u4v*>(dst) = p;
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (n + t < out_dim) dst[t] = ferrite_f32_to_bf16(v[t]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_dense_i8_proj_bf16_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w83_dense_i8_proj_t128_body<false, false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_dense_i8_proj_f32_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w83_dense_i8_proj_t128_body<true, false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_f32, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
void ferrite_w83_dense_i8_rowscale_bf16_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const float* __restrict__ row_scales_f32,   // [out_dim]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w83_dense_i8_proj_t128_body<false, true>(
        x_i8, x_scales, w_i8, row_scales_f32, out_bf16, k_dim, out_dim, t_total);
}

// ---------------------------------------------------------------------------
// 5. BF16 WMMA T=32 split-K=4 dense projection -> f32 (e.g., gdn_ab_proj).
//    Grid: (ceil(out_dim / 16), ceil(t_total / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------
typedef short ferrite_w83_bf16v __attribute__((ext_vector_type(8)));

extern "C" __global__ __launch_bounds__(128)
void ferrite_w83_dense_bf16_proj_wmma_t32(
    const uint16_t* __restrict__ x_bf16,        // [T, k_dim]
    const uint16_t* __restrict__ w_bf16,        // [out_dim, k_dim]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    const uint32_t n0 = blockIdx.x * 16u;
    const uint32_t t0 = ferrite_block_y() * 32u;
    const uint32_t k_steps = k_dim >> 4u;
    if (n0 >= out_dim || t0 >= t_total || k_steps == 0u) return;

    const uint32_t t_cnt = min(32u, t_total - t0);
    const bool has_t1 = (t_cnt > 16u);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u); // 0..3 (K-split)
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint16_t* const w_row = w_bf16 + static_cast<uint64_t>(min(n0 + c, out_dim - 1u)) * k_dim;
    const uint16_t* const x_row0 = x_bf16 + static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * k_dim;
    const uint16_t* const x_row1 = x_bf16 + static_cast<uint64_t>(t0 + min(16u + c, t_cnt - 1u)) * k_dim;

    const uint32_t k_per_wave = (k_steps + 3u) >> 2u;
    const uint32_t ks_lo = wave * k_per_wave;
    const uint32_t ks_hi = min(ks_lo + k_per_wave, k_steps);

    ferrite_w38_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (ks_lo < ks_hi) {
        uint32_t k0 = ks_lo * 16u + h * 8u;
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + k0);
        uint4 xv0 = *reinterpret_cast<const uint4*>(x_row0 + k0);
        uint4 xv1 = has_t1 ? *reinterpret_cast<const uint4*>(x_row1 + k0) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (uint32_t ks = ks_lo; ks < ks_hi; ++ks) {
            uint4 wv_nxt = {0u, 0u, 0u, 0u};
            uint4 xv0_nxt = {0u, 0u, 0u, 0u};
            uint4 xv1_nxt = {0u, 0u, 0u, 0u};
            if (ks + 1u < ks_hi) {
                const uint32_t k1 = (ks + 1u) * 16u + h * 8u;
                wv_nxt = *reinterpret_cast<const uint4*>(w_row + k1);
                xv0_nxt = *reinterpret_cast<const uint4*>(x_row0 + k1);
                if (has_t1) xv1_nxt = *reinterpret_cast<const uint4*>(x_row1 + k1);
            }
            const ferrite_w83_bf16v af = *reinterpret_cast<const ferrite_w83_bf16v*>(&wv);
            const ferrite_w83_bf16v bf0 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf0, acc0);
            if (has_t1) {
                const ferrite_w83_bf16v bf1 = *reinterpret_cast<const ferrite_w83_bf16v*>(&xv1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf1, acc1);
            }
            wv = wv_nxt;
            xv0 = xv0_nxt;
            xv1 = xv1_nxt;
        }
    }

    __shared__ float sPart[4u][32u][17u]; // 8,704 B
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sPart[wave][c][h * 8u + j] = acc0[j];
        if (has_t1) sPart[wave][16u + c][h * 8u + j] = acc1[j];
    }
    ferrite_w81_lds_barrier();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t idx = tid + pass * 128u; // 0..511
        const uint32_t ti = idx >> 4u;           // 0..31
        const uint32_t ri = idx & 15u;           // 0..15
        if (ti < t_cnt && n0 + ri < out_dim) {
            const float sum = sPart[0][ti][ri] + sPart[1][ti][ri]
                            + sPart[2][ti][ri] + sPart[3][ti][ri];
            out_f32[static_cast<uint64_t>(t0 + ti) * out_dim + (n0 + ri)] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Wide-prefill T=64 shared-expert gate_up + SiLU + FWHT-128 + symmetric i8.
//    Exact 10-arg ABI match with `ferrite_shexp_i8_gate_up_silu_had_batched`.
//    Grid: (inter_dim / 128, ceil(t_total / 64), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_shexp_i8_gate_up_silu_had_t64(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const float* __restrict__ shexp_gate_scalar,  // [T]
    int8_t* __restrict__ out_i8,                  // [T, inter_dim] FWHT-128 rotated i8
    float* __restrict__ out_scales,               // [T, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPitch = 136u;
    constexpr uint32_t kTileBytes = 16u * kPitch;
    union SharedMem {
        struct {
            __align__(16) int8_t s_x[2u][64u * kPitch]; // 17,408 B
            float s_xsc[2u][64u];                       // 512 B
            uint16_t s_wsg[2u][128u];                   // 512 B
            uint16_t s_wsu[2u][128u];                   // 512 B
        } k;
        __align__(16) float s_mid[32u * 128u];          // 16,384 B (<= 18,944 B)
    };
    __shared__ SharedMem smem;

    const uint32_t groups = k_dim >> 7u;
    const uint32_t t0 = ferrite_block_y() * 64u;
    const uint32_t blk_row = blockIdx.x * 128u;
    if (t0 >= t_total || blk_row >= inter_dim || groups == 0u || inter_dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;
    const uint32_t t_cnt = min(64u, t_total - t0);

    const uint32_t m0 = blk_row + wave * 16u;
    const uint32_t r_g = min(m0 + c, inter_dim - 1u);
    const uint32_t r_u = r_g + inter_dim;
    const int8_t* const w_gate = w_gate_up_i8 + static_cast<uint64_t>(r_g) * k_dim + h * 8u;
    const int8_t* const w_up = w_gate_up_i8 + static_cast<uint64_t>(r_u) * k_dim + h * 8u;

    const uint32_t srow0 = tid >> 3u;           // 0..31
    const uint32_t srow1 = srow0 + 32u;         // 32..63
    const uint32_t scol = (tid & 7u) << 4u;     // 0, 16, ..., 112
    const uint32_t smk0 = min(srow0, t_cnt - 1u);
    const uint32_t smk1 = min(srow1, t_cnt - 1u);

    auto stage_group = [&](uint32_t g, uint32_t slot) {
        const uint32_t k0 = g * 128u;
        const uint4 v0 = *reinterpret_cast<const uint4*>(
            x_i8 + (static_cast<uint64_t>(t0) + smk0) * k_dim + k0 + scol);
        const uint4 v1 = *reinterpret_cast<const uint4*>(
            x_i8 + (static_cast<uint64_t>(t0) + smk1) * k_dim + k0 + scol);
        uint2* dst0 = reinterpret_cast<uint2*>(smem.k.s_x[slot] + srow0 * kPitch + scol);
        uint2* dst1 = reinterpret_cast<uint2*>(smem.k.s_x[slot] + srow1 * kPitch + scol);
        dst0[0] = make_uint2(v0.x, v0.y);
        dst0[1] = make_uint2(v0.z, v0.w);
        dst1[0] = make_uint2(v1.x, v1.y);
        dst1[1] = make_uint2(v1.z, v1.w);
        if (tid < 64u) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            smem.k.s_xsc[slot][tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        if (tid < 128u) {
            const uint32_t rs_i = min(blk_row + tid, inter_dim - 1u);
            smem.k.s_wsg[slot][tid] = ws_gate_up_bf16[static_cast<uint64_t>(rs_i) * groups + g];
        } else {
            const uint32_t idx = tid - 128u;
            const uint32_t rs_i = min(blk_row + idx, inter_dim - 1u);
            smem.k.s_wsu[slot][idx] = ws_gate_up_bf16[static_cast<uint64_t>(rs_i + inter_dim) * groups + g];
        }
    };

    ferrite_w38_f32v acc_g0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_g1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_g2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_g3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_u0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_u1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_u2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_w38_f32v acc_u3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    stage_group(0u, 0u);
    ferrite_w81_lds_barrier();

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t nxt = buf ^ 1u;
        const uint32_t k0 = g * 128u;
        const int8_t* const sx_base = smem.k.s_x[buf] + c * kPitch + h * 8u;

        ferrite_w38_i8v rg0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v rg1 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v rg2 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v rg3 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v ru0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v ru1 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v ru2 = {0, 0, 0, 0, 0, 0, 0, 0};
        ferrite_w38_i8v ru3 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k_off = ks * 16u;
            const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(w_gate + k0 + k_off);
            const ferrite_w38_i2v cf = *reinterpret_cast<const ferrite_w38_i2v*>(w_up + k0 + k_off);
            const ferrite_w38_i2v bf0 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 0u * kTileBytes + k_off);
            const ferrite_w38_i2v bf1 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 1u * kTileBytes + k_off);
            const ferrite_w38_i2v bf2 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 2u * kTileBytes + k_off);
            const ferrite_w38_i2v bf3 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_base + 3u * kTileBytes + k_off);
            rg0 = ferrite_w38_i8_step(af, bf0, rg0);
            rg1 = ferrite_w38_i8_step(af, bf1, rg1);
            rg2 = ferrite_w38_i8_step(af, bf2, rg2);
            rg3 = ferrite_w38_i8_step(af, bf3, rg3);
            ru0 = ferrite_w38_i8_step(cf, bf0, ru0);
            ru1 = ferrite_w38_i8_step(cf, bf1, ru1);
            ru2 = ferrite_w38_i8_step(cf, bf2, ru2);
            ru3 = ferrite_w38_i8_step(cf, bf3, ru3);
            __builtin_amdgcn_sched_barrier(0);
        }

        const float xsc0 = smem.k.s_xsc[buf][0u * 16u + c];
        const float xsc1 = smem.k.s_xsc[buf][1u * 16u + c];
        const float xsc2 = smem.k.s_xsc[buf][2u * 16u + c];
        const float xsc3 = smem.k.s_xsc[buf][3u * 16u + c];
        const uint16_t* const wsg = smem.k.s_wsg[buf] + wave * 16u + h * 8u;
        const uint16_t* const wsu = smem.k.s_wsu[buf] + wave * 16u + h * 8u;

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float wg = ferrite_bf16_to_f32(wsg[j]);
            const float wu = ferrite_bf16_to_f32(wsu[j]);
            acc_g0[j] = fmaf(static_cast<float>(rg0[j]), wg * xsc0, acc_g0[j]);
            acc_g1[j] = fmaf(static_cast<float>(rg1[j]), wg * xsc1, acc_g1[j]);
            acc_g2[j] = fmaf(static_cast<float>(rg2[j]), wg * xsc2, acc_g2[j]);
            acc_g3[j] = fmaf(static_cast<float>(rg3[j]), wg * xsc3, acc_g3[j]);
            acc_u0[j] = fmaf(static_cast<float>(ru0[j]), wu * xsc0, acc_u0[j]);
            acc_u1[j] = fmaf(static_cast<float>(ru1[j]), wu * xsc1, acc_u1[j]);
            acc_u2[j] = fmaf(static_cast<float>(ru2[j]), wu * xsc2, acc_u2[j]);
            acc_u3[j] = fmaf(static_cast<float>(ru3[j]), wu * xsc3, acc_u3[j]);
        }

        if (g + 1u < groups) {
            stage_group(g + 1u, nxt);
            ferrite_w81_lds_barrier();
        }
    }

    ferrite_w81_lds_barrier();

    const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave);
    auto run_epilogue_half = [&](uint32_t base_tok_off, uint32_t half_cnt,
                                 const ferrite_w38_f32v& ag0, const ferrite_w38_f32v& au0,
                                 const ferrite_w38_f32v& ag1, const ferrite_w38_f32v& au1) {
        if (t0 + base_tok_off + c < t_total) {
            const float shexp0 = shexp_gate_scalar[t0 + base_tok_off + c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = wave * 16u + h * 8u + j;
                const float g = ag0[j];
                const float u = au0[j];
                smem.s_mid[c * 128u + m] = (g / (1.0f + __expf(-g))) * u * shexp0;
            }
        }
        if (t0 + base_tok_off + 16u + c < t_total) {
            const float shexp1 = shexp_gate_scalar[t0 + base_tok_off + 16u + c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = wave * 16u + h * 8u + j;
                const float g = ag1[j];
                const float u = au1[j];
                smem.s_mid[(16u + c) * 128u + m] = (g / (1.0f + __expf(-g))) * u * shexp1;
            }
        }
        ferrite_w81_lds_barrier();

        #pragma unroll 1
        for (uint32_t tt = wave_u; tt < half_cnt; tt += 8u) {
            const float4 mv = *reinterpret_cast<const float4*>(smem.s_mid + tt * 128u + lane * 4u);
            float v0 = mv.x;
            float v1 = mv.y;
            float v2 = mv.z;
            float v3 = mv.w;
            ferrite_w81_fwht128_dpp(v0, v1, v2, v3, lane);
            const float amax = ferrite_w81_dpp_reduce_max(
                fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const float amax_safe = fmaxf(amax, 1e-12f);
            const float inv_s = 127.0f / amax_safe;
            const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))));
            const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))));
            const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))));
            const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))));
            const uint32_t packed = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            const uint64_t tok_g = static_cast<uint64_t>(t0 + base_tok_off) + tt;
            const uint64_t dst = tok_g * inter_dim + blk_row + lane * 4u;
            *reinterpret_cast<uint32_t*>(out_i8 + dst) = packed;
            if (lane == 0u) {
                out_scales[tok_g * (inter_dim / 128u) + blockIdx.x] = amax_safe / 127.0f;
            }
        }
    };

    const uint32_t h0_cnt = min(32u, t_cnt);
    run_epilogue_half(0u, h0_cnt, acc_g0, acc_u0, acc_g1, acc_u1);
    if (t_cnt > 32u) {
        ferrite_w81_lds_barrier();
        run_epilogue_half(32u, t_cnt - 32u, acc_g2, acc_u2, acc_g3, acc_u3);
    }
}

// ===========================================================================
// Wave 88 — High-occupancy 64x128 INT8 WMMA dense projections (gfx1201,
// 0 spills, <= 16 KiB LDS, <= 120 VGPRs -> 2-4x occupancy vs Wave 83 t128).
//   1. ferrite_w88_dense_i8_proj_bf16_t128
//   2. ferrite_w88_dense_i8_proj_f32_t128
//   3. ferrite_w88_dense_i8_rowscale_bf16_t128
//
// Tile: 64 tokens (kPWA=2 waves x kPTA=2 tiles x 16) x 128 outputs
// (kPWW=4 waves x kPTW=2 tiles x 16), block=256 (8 Wave32s).
// Both x_i8 [64, 32] and w_i8 [128, 32] are staged via coalesced global loads
// into double-buffered bank-conflict-free LDS (kPitch=40 B, 16,384 B total),
// cutting per-wave WMMA accumulators in half vs w83 (2x2 vs 2x4) and
// eliminating strided uint2 weight gathers + 32 VGPRs of weight staging.
// Grid: (ceil(out_dim / 128), ceil(t_total / 64), 1), Block: (256, 1, 1).
// ===========================================================================
template <bool F32_OUT, bool ROWSCALE>
__device__ __forceinline__ void ferrite_w88_dense_i8_proj_t128_body(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const void* __restrict__ w_scales_ptr,
    void* __restrict__ out_ptr,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPWW = 4u, kPWA = 2u, kPTW = 2u, kPTA = 2u;
    constexpr uint32_t kPBM = kPWA * kPTA * 16u; // 64 tokens
    constexpr uint32_t kPBN = kPWW * kPTW * 16u; // 128 outputs
    constexpr uint32_t kPFK = 32u;
    constexpr uint32_t kPitch = kPFK + 8u;       // 40 B -> 10 dwords -> 0 bank conflicts on ds_read_b64
    constexpr uint32_t kGroupM = 8u;

    const uint32_t num_n = (out_dim + 127u) >> 7u;
    const uint32_t num_m = (t_total + 63u) >> 6u;
    const uint32_t groups = k_dim >> 7u;
    if (blockIdx.x >= num_n || ferrite_block_y() >= num_m || groups == 0u || out_dim == 0u || t_total == 0u) return;

    __shared__ __attribute__((aligned(16))) int8_t s_x[2u][kPBM * kPitch]; // 5,120 B
    __shared__ __attribute__((aligned(16))) int8_t s_w[2u][kPBN * kPitch]; // 10,240 B
    __shared__ float s_xsc[2u][kPBM];                                      // 512 B
    __shared__ __attribute__((aligned(16))) uint16_t s_ws[2u][kPBN];       // 512 B

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t ww = wave & (kPWW - 1u); // 0..3 along N
    const uint32_t wa = wave >> 2u;         // 0..1 along M

    uint32_t bm = ferrite_block_y();
    uint32_t bn = blockIdx.x;
    if (num_m > kGroupM) {
        const uint32_t per = kGroupM * num_n;
        const uint32_t lin = ferrite_block_y() * num_n + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM;
        const uint32_t r = lin % per;
        const uint32_t gm = min(num_m - first, kGroupM);
        bm = first + (r % gm);
        bn = r / gm;
    }
    bm = __builtin_amdgcn_readfirstlane(bm);
    bn = __builtin_amdgcn_readfirstlane(bn);

    const uint32_t m0 = bm * kPBM;
    const uint32_t n0 = bn * kPBN;
    const uint32_t arow = wa * kPTA * 16u;
    const uint32_t nrow = ww * kPTW * 16u;

    // Coalesced global staging coordinates:
    //   x_i8: 64 rows x 32 B = 256 threads x uint2 (8 B)
    //   w_i8: 128 rows x 32 B = 256 threads x uint4 (16 B)
    const uint32_t xr = tid >> 2u;        // 0..63
    const uint32_t xc = (tid & 3u) << 3u; // 0, 8, 16, 24
    const uint32_t wr = tid >> 1u;        // 0..127
    const uint32_t wc = (tid & 1u) << 4u; // 0, 16

    const int8_t* const xsrc = x_i8
        + static_cast<uint64_t>(min(m0 + xr, t_total - 1u)) * k_dim + xc;
    const int8_t* const wsrc = w_i8
        + static_cast<uint64_t>(min(n0 + wr, out_dim - 1u)) * k_dim + wc;
    const float* const ssrc = x_scales
        + static_cast<uint64_t>(min(m0 + (tid & 63u), t_total - 1u)) * groups;
    const uint16_t* const wssrc = ROWSCALE ? nullptr
        : (static_cast<const uint16_t*>(w_scales_ptr)
           + static_cast<uint64_t>(min(n0 + (tid & 127u), out_dim - 1u)) * groups);

    auto store_x_lds = [&](uint32_t slot, uint2 v) {
        *reinterpret_cast<uint2*>(s_x[slot] + xr * kPitch + xc) = v;
    };
    auto store_w_lds = [&](uint32_t slot, uint4 v) {
        uint2* const dst = reinterpret_cast<uint2*>(s_w[slot] + wr * kPitch + wc);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    ferrite_w38_f32v out[kPTW][kPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kPTA; ++j) {
            out[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Prologue: stage chunk 0 (k0 = 0) and group 0 scales into slot 0.
    {
        const uint2 px0 = *reinterpret_cast<const uint2*>(xsrc);
        const uint4 pw0 = *reinterpret_cast<const uint4*>(wsrc);
        store_x_lds(0u, px0);
        store_w_lds(0u, pw0);
        if (tid < 64u) {
            s_xsc[0][tid] = ssrc[0];
        }
        if constexpr (!ROWSCALE) {
            if (tid >= 128u) {
                s_ws[0][tid - 128u] = wssrc[0];
            }
        }
        ferrite_w81_lds_barrier();
    }

    const uint32_t n_chunks = groups * 4u;

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        ferrite_w38_i8v raw[kPTW][kPTA];
        #pragma unroll
        for (uint32_t i = 0u; i < kPTW; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < kPTA; ++j) {
                raw[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t cur = sub & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t next_c = g * 4u + sub + 1u;
            const bool has_next = (next_c < n_chunks);

            uint2 px_nxt = {0u, 0u};
            uint4 pw_nxt = {0u, 0u, 0u, 0u};
            float xsc_nxt = 0.0f;
            uint16_t wsc_nxt = 0u;
            if (has_next) {
                const uint32_t k_nxt = next_c * kPFK;
                px_nxt = *reinterpret_cast<const uint2*>(xsrc + k_nxt);
                pw_nxt = *reinterpret_cast<const uint4*>(wsrc + k_nxt);
                if (sub == 3u) {
                    if (tid < 64u) {
                        xsc_nxt = ssrc[g + 1u];
                    }
                    if constexpr (!ROWSCALE) {
                        if (tid >= 128u) {
                            wsc_nxt = wssrc[g + 1u];
                        }
                    }
                }
            }

            const int8_t* const sx_base = s_x[cur] + (arow + c) * kPitch + h * 8u;
            const int8_t* const sw_base = s_w[cur] + (nrow + c) * kPitch + h * 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                ferrite_w38_i2v bf[kPTA];
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    bf[j] = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sx_base + j * 16u * kPitch + ks * 16u);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < kPTW; ++i) {
                    const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sw_base + i * 16u * kPitch + ks * 16u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < kPTA; ++j) {
                        raw[i][j] = ferrite_w38_i8_step(af, bf[j], raw[i][j]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            if (has_next) {
                store_x_lds(nxt, px_nxt);
                store_w_lds(nxt, pw_nxt);
                if (sub == 3u) {
                    const uint32_t nxt_g = (g + 1u) & 1u;
                    if (tid < 64u) {
                        s_xsc[nxt_g][tid] = xsc_nxt;
                    }
                    if constexpr (!ROWSCALE) {
                        if (tid >= 128u) {
                            s_ws[nxt_g][tid - 128u] = wsc_nxt;
                        }
                    }
                }
                ferrite_w81_lds_barrier();
            }
        }

        #pragma unroll
        for (uint32_t i = 0u; i < kPTW; ++i) {
            if constexpr (ROWSCALE) {
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    const float as = s_xsc[g & 1u][arow + j * 16u + c];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        out[i][j][t] = fmaf(static_cast<float>(raw[i][j][t]), as, out[i][j][t]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                const uint4 ws_pk = *reinterpret_cast<const uint4*>(
                    s_ws[g & 1u] + nrow + i * 16u + h * 8u);
                const uint32_t wwords[4] = {ws_pk.x, ws_pk.y, ws_pk.z, ws_pk.w};
                #pragma unroll
                for (uint32_t j = 0u; j < kPTA; ++j) {
                    const float as = s_xsc[g & 1u][arow + j * 16u + c];
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const float wl = ferrite_bf16_to_f32(static_cast<uint16_t>(wwords[p] & 0xFFFFu));
                        const float wh = ferrite_bf16_to_f32(static_cast<uint16_t>(wwords[p] >> 16u));
                        out[i][j][p * 2u + 0u] = fmaf(static_cast<float>(raw[i][j][p * 2u + 0u]), wl * as, out[i][j][p * 2u + 0u]);
                        out[i][j][p * 2u + 1u] = fmaf(static_cast<float>(raw[i][j][p * 2u + 1u]), wh * as, out[i][j][p * 2u + 1u]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }

    const bool out_aligned = F32_OUT ? ((out_dim & 3u) == 0u) : ((out_dim & 7u) == 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < kPTW; ++i) {
        const uint32_t n = n0 + nrow + i * 16u + h * 8u;
        ferrite_w38_f32v rs;
        if constexpr (ROWSCALE) {
            const float* const row_scales = static_cast<const float*>(w_scales_ptr);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                rs[t] = (n + t < out_dim) ? ferrite_w66_ldg(row_scales + n + t) : 0.0f;
            }
        }
        const bool vec_ok = out_aligned && (n + 8u <= out_dim);
        #pragma unroll
        for (uint32_t j = 0u; j < kPTA; ++j) {
            const uint32_t m = m0 + arow + j * 16u + c;
            if (m < t_total) {
                ferrite_w38_f32v v = out[i][j];
                if constexpr (ROWSCALE) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) v[t] *= rs[t];
                }
                if constexpr (F32_OUT) {
                    float* const dst = static_cast<float*>(out_ptr)
                        + static_cast<uint64_t>(m) * out_dim + n;
                    if (vec_ok) {
                        *reinterpret_cast<float4*>(dst + 0u) = make_float4(v[0], v[1], v[2], v[3]);
                        *reinterpret_cast<float4*>(dst + 4u) = make_float4(v[4], v[5], v[6], v[7]);
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (n + t < out_dim) dst[t] = v[t];
                        }
                    }
                } else {
                    uint16_t* const dst = static_cast<uint16_t*>(out_ptr)
                        + static_cast<uint64_t>(m) * out_dim + n;
                    if (vec_ok) {
                        ferrite_w38_u4v p;
                        p[0] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[0]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[1])) << 16u);
                        p[1] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[2]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[3])) << 16u);
                        p[2] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[4]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[5])) << 16u);
                        p[3] = static_cast<uint32_t>(ferrite_f32_to_bf16(v[6]))
                             | (static_cast<uint32_t>(ferrite_f32_to_bf16(v[7])) << 16u);
                        *reinterpret_cast<ferrite_w38_u4v*>(dst) = p;
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (n + t < out_dim) dst[t] = ferrite_f32_to_bf16(v[t]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w88_dense_i8_proj_bf16_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w88_dense_i8_proj_t128_body<false, false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_bf16, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w88_dense_i8_proj_f32_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w88_dense_i8_proj_t128_body<true, false>(
        x_i8, x_scales, w_i8, w_scales_bf16, out_f32, k_dim, out_dim, t_total);
}

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w88_dense_i8_rowscale_bf16_t128(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const float* __restrict__ row_scales_f32,   // [out_dim]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    ferrite_w88_dense_i8_proj_t128_body<false, true>(
        x_i8, x_scales, w_i8, row_scales_f32, out_bf16, k_dim, out_dim, t_total);
}

// ===========================================================================
// Wave 90A — High-occupancy T=1..16 INT8 WMMA dense projections on gfx1201
//
// Targets the T=4..8 decode dense INT8 linears (ssm_out [2048, 4096],
// qsa_out [2048, 2048/4096], qsa_k_proj + qsa_v_proj [512, 2048]):
//   * 16 output rows/CTA x up to 16 tokens -> 128 CTAs for out_dim=2048
//     (2 CTAs/CU = 100% CU fill on 64-CU gfx1201), 64 CTAs for fused KV
//     (32 x 2 = 1 CTA/CU = 100% CU fill).
//   * 8 Wave32s/CTA (block = 256) split each 1024-K chunk into 8 full 128-K
//     scale groups (1 group/wave -> 8 exact 16x16x16 INT8 WMMA steps per
//     wave per chunk, folding w_scale_bf16 * x_scale once per 128-K group).
//   * Coalesced 32-threads/row uint4 global loads for w_i8 and x_i8 into
//     bank-conflict-free LDS (kPitch = 1032 B), overlapped with register
//     prefetch of the next 1024-K chunk; union LDS reduction (33,792 B).
// ===========================================================================
__device__ __forceinline__ void ferrite_w90_dense_i8_proj_bf16_wmma_t16_body(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total,
    uint32_t row_block_idx,
    uint32_t tok_block_idx,
    bool dual_t32
) {
    constexpr uint32_t kPitch = 1024u;   // 16 x 1024 B = 16 KiB; 8-B XOR swizzle -> zero ds_read_b64 conflicts, <= 32 KiB LDS (4 CTAs/WGP)
    constexpr uint32_t kPitch32 = 520u;  // 512 + 8 B -> single-weight-pass dual-M-tile (T=17..32)

    const uint32_t row_base = row_block_idx * 16u;
    const uint32_t t0 = dual_t32 ? 0u : (tok_block_idx * 16u);
    if (row_base >= out_dim || t0 >= t_total || k_dim == 0u) return;

    const uint32_t groups = k_dim >> 7u;
    if (groups == 0u) return;

    union W90Smem {
        struct {
            __align__(16) int8_t s_w[16u * kPitch];
            __align__(16) int8_t s_x[16u * kPitch];
        } st;
        struct {
            __align__(16) int8_t s_w[16u * kPitch32];
            __align__(16) int8_t s_x[32u * kPitch32];
            __align__(16) float s_xsc[4u][32u];
            __align__(16) uint16_t s_ws[4u][16u];
        } st32;
        float s_part[8u][16u][17u];
        float s_part32[2u][4u][16u][17u];
    };
    __shared__ W90Smem smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint32_t r0 = min(row_base + wave, out_dim - 1u);
    const uint32_t r1 = min(row_base + 8u + wave, out_dim - 1u);
    const int8_t* const w_ptr0 = w_i8 + static_cast<uint64_t>(r0) * k_dim + lane * 16u;
    const int8_t* const w_ptr1 = w_i8 + static_cast<uint64_t>(r1) * k_dim + lane * 16u;

    // Single-weight-pass dual-M-tile path for T = 17..32 (`gridDim == 1`):
    // 4 K-groups (512 K/chunk) x 2 M-halves (waves 0..3 -> toks 0..15,
    // waves 4..7 -> toks 16..31). Reads w_i8 ONCE with TH_LOAD_NT instead of
    // streaming 2x weight DRAM traffic across grid.y = 2.
    if (dual_t32) {
        const uint32_t k_grp = wave & 3u;
        const uint32_t m_half = wave >> 2u;
        const bool x2_live = (16u + wave < t_total);
        const bool x3_live = (24u + wave < t_total);
        const int8_t* const x_ptr0 = x_i8 + static_cast<uint64_t>(wave) * k_dim + lane * 16u;
        const int8_t* const x_ptr1 = x_i8 + static_cast<uint64_t>(8u + wave) * k_dim + lane * 16u;
        const int8_t* const x_ptr2 = x_i8 + static_cast<uint64_t>(min(16u + wave, t_total - 1u)) * k_dim + lane * 16u;
        const int8_t* const x_ptr3 = x_i8 + static_cast<uint64_t>(min(24u + wave, t_total - 1u)) * k_dim + lane * 16u;

        // Waves 0..1 load s_ws[4][16] (64 threads); waves 2..5 load s_xsc[4][32] (128 threads).
        const uint32_t ws_g = tid >> 4u;
        const uint32_t ws_r = tid & 15u;
        const uint16_t* const ws_ptr32 = w_scales_bf16 + static_cast<uint64_t>(min(row_base + ws_r, out_dim - 1u)) * groups;
        const uint32_t xs_idx = tid - 64u;
        const uint32_t xs_g = xs_idx >> 5u;
        const uint32_t xs_t = xs_idx & 31u;
        const float* const xs_ptr32 = x_scales + static_cast<uint64_t>(min(xs_t, t_total - 1u)) * groups;

        uint4 pw0, pw1;
        uint4 px0, px1;
        uint4 px2 = {0u, 0u, 0u, 0u}, px3 = {0u, 0u, 0u, 0u};
        uint32_t pws32 = 0u;
        float pxs32 = 0.0f;

        auto prefetch32 = [&](uint32_t k0) {
            const uint32_t g0 = k0 >> 7u;
            if (wave < 2u) {
                pws32 = (g0 + ws_g < groups)
                    ? static_cast<uint32_t>(ferrite_dense_load_nt_u16(ws_ptr32 + g0 + ws_g))
                    : 0u;
            } else if (wave < 6u) {
                pxs32 = (xs_t < t_total && g0 + xs_g < groups) ? xs_ptr32[g0 + xs_g] : 0.0f;
            }
            if (k0 + 512u <= k_dim) {
                pw0 = ferrite_dense_load_nt_u4(w_ptr0 + k0);
                pw1 = ferrite_dense_load_nt_u4(w_ptr1 + k0);
                px0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                if (x2_live) px2 = *reinterpret_cast<const uint4*>(x_ptr2 + k0);
                if (x3_live) px3 = *reinterpret_cast<const uint4*>(x_ptr3 + k0);
            } else {
                const uint32_t col = lane * 16u;
                pw0 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                pw1 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x2_live) px2 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr2 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x3_live) px3 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr3 + k0) : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        float acc32[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc32[j] = 0.0f;

        prefetch32(0u);
        const uint32_t k_grp_off32 = k_grp * 128u;
        const int8_t* const sw_read32 = smem.st32.s_w + c * kPitch32 + k_grp_off32 + h * 8u;
        const int8_t* const sx_read32 = smem.st32.s_x + (m_half * 16u + c) * kPitch32 + k_grp_off32 + h * 8u;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_dim; k0 += 512u) {
            uint2* const sw0 = reinterpret_cast<uint2*>(smem.st32.s_w + wave * kPitch32 + lane * 16u);
            uint2* const sw1 = reinterpret_cast<uint2*>(smem.st32.s_w + (8u + wave) * kPitch32 + lane * 16u);
            sw0[0] = make_uint2(pw0.x, pw0.y); sw0[1] = make_uint2(pw0.z, pw0.w);
            sw1[0] = make_uint2(pw1.x, pw1.y); sw1[1] = make_uint2(pw1.z, pw1.w);
            uint2* const sx0 = reinterpret_cast<uint2*>(smem.st32.s_x + wave * kPitch32 + lane * 16u);
            uint2* const sx1 = reinterpret_cast<uint2*>(smem.st32.s_x + (8u + wave) * kPitch32 + lane * 16u);
            sx0[0] = make_uint2(px0.x, px0.y); sx0[1] = make_uint2(px0.z, px0.w);
            sx1[0] = make_uint2(px1.x, px1.y); sx1[1] = make_uint2(px1.z, px1.w);
            if (x2_live) {
                uint2* const sx2 = reinterpret_cast<uint2*>(smem.st32.s_x + (16u + wave) * kPitch32 + lane * 16u);
                sx2[0] = make_uint2(px2.x, px2.y); sx2[1] = make_uint2(px2.z, px2.w);
            }
            if (x3_live) {
                uint2* const sx3 = reinterpret_cast<uint2*>(smem.st32.s_x + (24u + wave) * kPitch32 + lane * 16u);
                sx3[0] = make_uint2(px3.x, px3.y); sx3[1] = make_uint2(px3.z, px3.w);
            }
            if (wave < 2u) {
                smem.st32.s_ws[ws_g][ws_r] = static_cast<uint16_t>(pws32);
            } else if (wave < 6u) {
                smem.st32.s_xsc[xs_g][xs_t] = pxs32;
            }
            ferrite_w81_lds_barrier();

            if (k0 + 512u < k_dim) {
                prefetch32(k0 + 512u);
            }

            if (k0 + k_grp_off32 < k_dim) {
                ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read32 + ks * 16u);
                    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read32 + ks * 16u);
                    raw = ferrite_w38_i8_step(af, bf, raw);
                }
                const float xsc = smem.st32.s_xsc[k_grp][m_half * 16u + c];
                const uint4 ws_v = *reinterpret_cast<const uint4*>(&smem.st32.s_ws[k_grp][h * 8u]);
                const uint32_t ws_d[4] = {ws_v.x, ws_v.y, ws_v.z, ws_v.w};
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float wsc_lo = __uint_as_float((ws_d[p] & 0xFFFFu) << 16u);
                    const float wsc_hi = __uint_as_float(ws_d[p] & 0xFFFF0000u);
                    acc32[p * 2u + 0u] = fmaf(static_cast<float>(raw[p * 2u + 0u]), wsc_lo * xsc, acc32[p * 2u + 0u]);
                    acc32[p * 2u + 1u] = fmaf(static_cast<float>(raw[p * 2u + 1u]), wsc_hi * xsc, acc32[p * 2u + 1u]);
                }
            }
            ferrite_w81_lds_barrier();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            smem.s_part32[m_half][k_grp][c][h * 8u + j] = acc32[j];
        }
        ferrite_w81_lds_barrier();

        const uint32_t tok_l = tid >> 4u;
        const uint32_t row_l = tid & 15u;
        if (row_base + row_l < out_dim) {
            const float sum0 = smem.s_part32[0u][0u][tok_l][row_l]
                             + smem.s_part32[0u][1u][tok_l][row_l]
                             + smem.s_part32[0u][2u][tok_l][row_l]
                             + smem.s_part32[0u][3u][tok_l][row_l];
            out_bf16[static_cast<uint64_t>(tok_l) * out_dim + (row_base + row_l)] = ferrite_f32_to_bf16(sum0);
            if (16u + tok_l < t_total) {
                const float sum1 = smem.s_part32[1u][0u][tok_l][row_l]
                                 + smem.s_part32[1u][1u][tok_l][row_l]
                                 + smem.s_part32[1u][2u][tok_l][row_l]
                                 + smem.s_part32[1u][3u][tok_l][row_l];
                out_bf16[static_cast<uint64_t>(16u + tok_l) * out_dim + (row_base + row_l)] = ferrite_f32_to_bf16(sum1);
            }
        }
        return;
    }

    const uint32_t t_cnt = min(16u, t_total - t0);

    const bool x0_live = (wave < t_cnt);
    const bool x1_live = (8u + wave < t_cnt);
    const int8_t* const x_ptr0 = x_i8 + static_cast<uint64_t>(t0 + min(wave, t_cnt - 1u)) * k_dim + lane * 16u;
    const int8_t* const x_ptr1 = x_i8 + static_cast<uint64_t>(t0 + min(8u + wave, t_cnt - 1u)) * k_dim + lane * 16u;

    // Wave-local register scales (0 LDS): h==0 loads w_scales[row_base+c, g_mine],
    // h==1 loads x_scales[t0+c, g_mine]; broadcast via readlane / __shfl.
    const uint16_t* const ws_ptr = w_scales_bf16 + static_cast<uint64_t>(min(row_base + c, out_dim - 1u)) * groups;
    const float* const xs_ptr = x_scales + static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * groups;

    uint4 pw0a, pw0b, pw1a, pw1b;
    uint4 px0a = {0u, 0u, 0u, 0u}, px0b = {0u, 0u, 0u, 0u};
    uint4 px1a = {0u, 0u, 0u, 0u}, px1b = {0u, 0u, 0u, 0u};
    uint32_t pws = 0u;
    float pxs = 0.0f;

    auto prefetch_chunk = [&](uint32_t k0) {
        const uint32_t g = (k0 >> 7u) + wave;
        pws = (h == 0u && g < groups) ? static_cast<uint32_t>(ferrite_dense_load_nt_u16(ws_ptr + g)) : 0u;
        pxs = (h == 1u && c < t_cnt && g < groups) ? xs_ptr[g] : 0.0f;
        if (k0 + 1024u <= k_dim) {
            pw0a = ferrite_dense_load_nt_u4(w_ptr0 + k0);
            pw0b = ferrite_dense_load_nt_u4(w_ptr0 + k0 + 512u);
            pw1a = ferrite_dense_load_nt_u4(w_ptr1 + k0);
            pw1b = ferrite_dense_load_nt_u4(w_ptr1 + k0 + 512u);
            if (x0_live) {
                px0a = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px0b = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 512u);
            }
            if (x1_live) {
                px1a = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                px1b = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 512u);
            }
        } else {
            const uint32_t col = lane * 16u;
            pw0a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw0b = (k0 + 512u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            pw1a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw1b = (k0 + 512u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            if (x0_live) {
                px0a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0b = (k0 + 512u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (x1_live) {
                px1a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1b = (k0 + 512u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    prefetch_chunk(0u);

    const uint32_t k_grp_off = wave * 128u;
    const uint32_t wr0_base = wave * kPitch;
    const uint32_t wr1_base = (8u + wave) * kPitch;
    const uint32_t wr_col0 = (lane * 16u) ^ (wave << 3u);
    const int8_t* const sw_read_base = smem.st.s_w + c * kPitch + k_grp_off;
    const int8_t* const sx_read_base = smem.st.s_x + c * kPitch + k_grp_off;
    const uint32_t ch_swiz = (c ^ h) << 3u;

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 1024u) {
        const uint32_t c0_lo = wr_col0;
        const uint32_t c0_hi = wr_col0 ^ 8u;
        const uint32_t c1_lo = wr_col0 ^ 64u;
        const uint32_t c1_hi = wr_col0 ^ 72u;
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + c0_lo) = make_uint2(pw0a.x, pw0a.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + c0_hi) = make_uint2(pw0a.z, pw0a.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + 512u + c0_lo) = make_uint2(pw0b.x, pw0b.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + 512u + c0_hi) = make_uint2(pw0b.z, pw0b.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + c1_lo) = make_uint2(pw1a.x, pw1a.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + c1_hi) = make_uint2(pw1a.z, pw1a.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + 512u + c1_lo) = make_uint2(pw1b.x, pw1b.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + 512u + c1_hi) = make_uint2(pw1b.z, pw1b.w);
        if (x0_live) {
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + c0_lo) = make_uint2(px0a.x, px0a.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + c0_hi) = make_uint2(px0a.z, px0a.w);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + 512u + c0_lo) = make_uint2(px0b.x, px0b.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + 512u + c0_hi) = make_uint2(px0b.z, px0b.w);
        }
        if (x1_live) {
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + c1_lo) = make_uint2(px1a.x, px1a.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + c1_hi) = make_uint2(px1a.z, px1a.w);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + 512u + c1_lo) = make_uint2(px1b.x, px1b.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + 512u + c1_hi) = make_uint2(px1b.z, px1b.w);
        }
        const uint32_t cur_ws = pws;
        const float cur_xs = pxs;
        ferrite_w81_lds_barrier();

        if (k0 + 1024u < k_dim) {
            prefetch_chunk(k0 + 1024u);
        }

        if (k0 + k_grp_off < k_dim) {
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = (ks << 4u) ^ ch_swiz;
                const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read_base + off);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read_base + off);
                raw = ferrite_w38_i8_step(af, bf, raw);
            }
            const float xsc = __shfl(cur_xs, 16u + c, 32);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t w0 = __builtin_amdgcn_readlane(cur_ws, j);
                const uint32_t w1 = __builtin_amdgcn_readlane(cur_ws, 8u + j);
                const float wsc = __uint_as_float(((h == 0u) ? w0 : w1) << 16u);
                acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
            }
        }
        ferrite_w81_lds_barrier();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        smem.s_part[wave][c][h * 8u + j] = acc[j];
    }
    ferrite_w81_lds_barrier();

    const uint32_t tok_l = tid >> 4u;
    const uint32_t row_l = tid & 15u;
    if (tok_l < t_cnt && row_base + row_l < out_dim) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            sum += smem.s_part[w][tok_l][row_l];
        }
        out_bf16[static_cast<uint64_t>(t0 + tok_l) * out_dim + (row_base + row_l)] = ferrite_f32_to_bf16(sum);
    }
}

// Standalone T <= 16 INT8 WMMA dense projection (exact 8-arg ABI match with
// `ferrite_dense_i8_proj_bf16_batched_scalar`).
// Grid: (ceil(out_dim / 16), ceil(t_total / 16), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_dense_i8_proj_bf16_wmma_t16(
    const int8_t* __restrict__ x_i8,            // [T, k_dim]
    const float* __restrict__ x_scales,         // [T, k_dim / 128]
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    uint16_t* __restrict__ out_bf16,            // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    const bool dual_t32 = (gridDim.y == 1u && t_total > 16u && t_total <= 32u);
    ferrite_w90_dense_i8_proj_bf16_wmma_t16_body(
        x_i8, x_scales, w_i8, w_scales_bf16, out_bf16,
        k_dim, out_dim, t_total, blockIdx.x, ferrite_block_y(), dual_t32);
}

// Fused single-launch QSA K + V INT8 WMMA projection for T <= 32 (single-pass
// dual-M-tile when gridDim.z == 1 && t_tokens > 16).
// Grid: (ceil(out_dim_each / 16), 2, ceil(t_tokens / 32)) -> (32, 2, 1) = 64 CTAs.
// Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16(
    const int8_t* __restrict__ x_i8,            // [T, in_dim]
    const float* __restrict__ x_scales,         // [T, in_dim / 128]
    const int8_t* __restrict__ w_k_i8,          // [out_dim_each, in_dim]
    const uint16_t* __restrict__ ws_k,          // [out_dim_each, in_dim / 128]
    const int8_t* __restrict__ w_v_i8,          // [out_dim_each, in_dim]
    const uint16_t* __restrict__ ws_v,          // [out_dim_each, in_dim / 128]
    uint16_t* __restrict__ out_k_bf16,          // [T, out_dim_each]
    uint16_t* __restrict__ out_v_bf16,          // [T, out_dim_each]
    uint32_t in_dim,
    uint32_t out_dim_each,
    uint32_t t_tokens
) {
    const bool is_v = (ferrite_block_y() == 1u);
    const bool dual_t32 = (gridDim.z == 1u && t_tokens > 16u && t_tokens <= 32u);
    ferrite_w90_dense_i8_proj_bf16_wmma_t16_body(
        x_i8, x_scales,
        is_v ? w_v_i8 : w_k_i8,
        is_v ? ws_v : ws_k,
        is_v ? out_v_bf16 : out_k_bf16,
        in_dim, out_dim_each, t_tokens, blockIdx.x, blockIdx.z, dual_t32);
}

// ===========================================================================
// Wave 91A — High-occupancy T <= 16 decode kernels on gfx1201:
//   1. `ferrite_w91_shexp_gate_up_silu_wmma_t16`:
//      64-CU saturated [512+512, 2048] shared-expert gate+up+sigmoid+SiLU.
//      Each CTA owns 8 intermediate channels (j0 = blockIdx.x * 8): packs 8
//      w_gate rows (0..7) + 8 w_up rows (8..15) into ONE M=16 INT8 WMMA tile.
//      Grid: (ceil(inter_dim / 8), ceil(t_total / 16), 1) = (64, 1, 1),
//      Block: (256, 1, 1). Writes mid_f32 [T, inter_dim].
//   2. `ferrite_w91_shexp_fwht_down_f32_wmma_t16`:
//      Fuses in-register DPP FWHT-128 + symmetric i8 quantization of mid_f32
//      into [2048, 512] INT8 WMMA shexp_down -> out_f32 [T, out_dim].
//      Grid: (ceil(out_dim / 16), ceil(t_total / 16), 1) = (128, 1, 1),
//      Block: (128, 1, 1) (4 Wave32s, 1 wave per 128-K group).
//   3. `ferrite_w91_dense_bf16_proj_wmma_t16`:
//      T <= 16 BF16 WMMA dense projection -> out_f32 [T, out_dim] for
//      gdn_ab_proj [64, 2048] (and general BF16 -> f32 dense projections).
//      Grid: (ceil(out_dim / 16), ceil(t_total / 16), 1) = (4, 1, 1),
//      Block: (256, 1, 1) (8 Wave32s splitting K in 512-BF16 chunks).
// ===========================================================================

__device__ __forceinline__ float ferrite_w91_bf16x8_dot(uint4 a, uint4 b, float d) {
    d = fmaf(__uint_as_float((a.x & 0xFFFFu) << 16u), __uint_as_float((b.x & 0xFFFFu) << 16u), d);
    d = fmaf(__uint_as_float(a.x & 0xFFFF0000u),      __uint_as_float(b.x & 0xFFFF0000u),      d);
    d = fmaf(__uint_as_float((a.y & 0xFFFFu) << 16u), __uint_as_float((b.y & 0xFFFFu) << 16u), d);
    d = fmaf(__uint_as_float(a.y & 0xFFFF0000u),      __uint_as_float(b.y & 0xFFFF0000u),      d);
    d = fmaf(__uint_as_float((a.z & 0xFFFFu) << 16u), __uint_as_float((b.z & 0xFFFFu) << 16u), d);
    d = fmaf(__uint_as_float(a.z & 0xFFFF0000u),      __uint_as_float(b.z & 0xFFFF0000u),      d);
    d = fmaf(__uint_as_float((a.w & 0xFFFFu) << 16u), __uint_as_float((b.w & 0xFFFFu) << 16u), d);
    d = fmaf(__uint_as_float(a.w & 0xFFFF0000u),      __uint_as_float(b.w & 0xFFFF0000u),      d);
    return d;
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w91_shexp_gate_up_silu_wmma_t16(
    const int8_t* __restrict__ x_i8,              // [T, k_dim]
    const float* __restrict__ x_scales,           // [T, k_dim / 128]
    const int8_t* __restrict__ w_gate_up_i8,      // [2 * inter_dim, k_dim]
    const uint16_t* __restrict__ ws_gate_up_bf16, // [2 * inter_dim, k_dim / 128]
    const uint16_t* __restrict__ x_bf16,          // [T, k_dim] raw gate input
    const uint16_t* __restrict__ w_gate_bf16,     // [k_dim] ffn_gate_shexp
    float* __restrict__ shexp_gate_scalar,        // [T] OUT (optional; written if non-null)
    float* __restrict__ mid_f32,                  // [T, inter_dim] OUT
    uint32_t k_dim,
    uint32_t inter_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPitch = 1024u;   // 16 x 1024 B = 16 KiB; 8-B XOR swizzle -> <= 32 KiB total LDS (4 CTAs/WGP)
    constexpr uint32_t kPitch32 = 520u;  // 512 + 8 B -> single-weight-pass dual-M-tile (T=17..32)

    const uint32_t j0 = blockIdx.x * 8u;
    const bool dual_t32 = (gridDim.y == 1u) && (t_total > 16u) && (t_total <= 32u);
    const uint32_t t0 = dual_t32 ? 0u : (ferrite_block_y() * 16u);
    if (j0 >= inter_dim || t0 >= t_total || k_dim == 0u) return;

    const uint32_t t_cnt = dual_t32 ? t_total : min(16u, t_total - t0);
    const uint32_t groups = k_dim >> 7u;
    if (groups == 0u) return;

    union W91GateUpSmem {
        float s_gred[32u][8u]; // 1,024 B
        struct {
            __align__(16) int8_t s_w[16u * kPitch]; // 16,384 B
            __align__(16) int8_t s_x[16u * kPitch]; // 16,384 B
        } st; // 32,768 B EXACTLY
        struct {
            __align__(16) int8_t s_w[16u * kPitch32]; // 8,320 B
            __align__(16) int8_t s_x[32u * kPitch32]; // 16,640 B
            __align__(16) float s_xsc[4u][32u];       // 512 B
            __align__(16) uint16_t s_ws[4u][16u];     // 128 B
        } st32; // 25,600 B
        struct {
            float s_part[8u][16u][17u]; // 8,704 B
            float s_shexp[32u];         // 128 B
        } ep;
        struct {
            float s_part32[2u][4u][16u][17u]; // 8,704 B
            float s_shexp[32u];               // 128 B
        } ep32;
    };
    __shared__ W91GateUpSmem smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    // Phase 1: cooperative sigmoid(dot(x_bf16[t], w_gate_bf16)) across all t_cnt <= 32 tokens.
    if (k_dim == 2048u) {
        const uint4 raw_w = *reinterpret_cast<const uint4*>(w_gate_bf16 + tid * 8u);
        #pragma unroll 1
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            const uint4 raw_x = *reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<uint64_t>(t0 + tt) * 2048u + tid * 8u);
            const float d = ferrite_w91_bf16x8_dot(raw_w, raw_x, 0.0f);
            const float r = wave32_reduce_sum(d);
            if (lane == 0u) smem.s_gred[tt][wave] = r;
        }
    } else {
        #pragma unroll 1
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            float d = 0.0f;
            #pragma unroll 1
            for (uint32_t k = tid * 8u; k < k_dim; k += 2048u) {
                const uint4 raw_w = *reinterpret_cast<const uint4*>(w_gate_bf16 + k);
                const uint4 raw_x = *reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<uint64_t>(t0 + tt) * k_dim + k);
                d = ferrite_w91_bf16x8_dot(raw_w, raw_x, d);
            }
            const float r = wave32_reduce_sum(d);
            if (lane == 0u) smem.s_gred[tt][wave] = r;
        }
    }
    ferrite_w81_lds_barrier();

    float my_shexp = 0.0f;
    if (tid < t_cnt) {
        float total = smem.s_gred[tid][0u];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) total += smem.s_gred[tid][w];
        const float g_val = 1.0f / (1.0f + expf(-total));
        my_shexp = g_val;
        if (blockIdx.x == 0u && shexp_gate_scalar != nullptr) {
            shexp_gate_scalar[t0 + tid] = g_val;
        }
    }
    ferrite_w81_lds_barrier();

    // Phase 2: pack 8 gate rows (0..7) + 8 up rows (8..15) into ONE M=16 INT8 WMMA tile.
    const uint32_t r_ch = min(j0 + wave, inter_dim - 1u);
    const uint32_t r0 = r_ch;
    const uint32_t r1 = r_ch + inter_dim;
    const int8_t* const w_ptr0 = w_gate_up_i8 + static_cast<uint64_t>(r0) * k_dim + lane * 16u;
    const int8_t* const w_ptr1 = w_gate_up_i8 + static_cast<uint64_t>(r1) * k_dim + lane * 16u;

    if (dual_t32) {
        // Single-weight-pass dual-M-tile path (T=17..32): 4 K-groups x 2 M-halves.
        const uint32_t k_grp = wave & 3u;
        const uint32_t m_half = wave >> 2u;
        const bool x2_live = (16u + wave < t_total);
        const bool x3_live = (24u + wave < t_total);
        const int8_t* const x_ptr0 = x_i8 + static_cast<uint64_t>(wave) * k_dim + lane * 16u;
        const int8_t* const x_ptr1 = x_i8 + static_cast<uint64_t>(8u + wave) * k_dim + lane * 16u;
        const int8_t* const x_ptr2 = x_i8 + static_cast<uint64_t>(min(16u + wave, t_total - 1u)) * k_dim + lane * 16u;
        const int8_t* const x_ptr3 = x_i8 + static_cast<uint64_t>(min(24u + wave, t_total - 1u)) * k_dim + lane * 16u;

        const uint32_t ws_g = tid >> 4u;
        const uint32_t ws_r = tid & 15u;
        const uint32_t ws_row32 = (ws_r < 8u)
            ? min(j0 + ws_r, inter_dim - 1u)
            : (min(j0 + (ws_r - 8u), inter_dim - 1u) + inter_dim);
        const uint16_t* const ws_ptr32 = ws_gate_up_bf16 + static_cast<uint64_t>(ws_row32) * groups;
        const uint32_t xs_idx = tid - 64u;
        const uint32_t xs_g = xs_idx >> 5u;
        const uint32_t xs_t = xs_idx & 31u;
        const float* const xs_ptr32 = x_scales + static_cast<uint64_t>(min(xs_t, t_total - 1u)) * groups;

        uint4 pw0, pw1;
        uint4 px0, px1;
        uint4 px2 = {0u, 0u, 0u, 0u}, px3 = {0u, 0u, 0u, 0u};
        uint32_t pws32 = 0u;
        float pxs32 = 0.0f;

        auto prefetch32 = [&](uint32_t k0) {
            const uint32_t g0 = k0 >> 7u;
            if (wave < 2u) {
                pws32 = (g0 + ws_g < groups)
                    ? static_cast<uint32_t>(ferrite_dense_load_nt_u16(ws_ptr32 + g0 + ws_g))
                    : 0u;
            } else if (wave < 6u) {
                pxs32 = (xs_t < t_total && g0 + xs_g < groups) ? xs_ptr32[g0 + xs_g] : 0.0f;
            }
            if (k0 + 512u <= k_dim) {
                pw0 = ferrite_dense_load_nt_u4(w_ptr0 + k0);
                pw1 = ferrite_dense_load_nt_u4(w_ptr1 + k0);
                px0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                if (x2_live) px2 = *reinterpret_cast<const uint4*>(x_ptr2 + k0);
                if (x3_live) px3 = *reinterpret_cast<const uint4*>(x_ptr3 + k0);
            } else {
                const uint32_t col = lane * 16u;
                pw0 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                pw1 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x2_live) px2 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr2 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x3_live) px3 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr3 + k0) : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        float acc32[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc32[j] = 0.0f;

        prefetch32(0u);
        const uint32_t k_grp_off32 = k_grp * 128u;
        const int8_t* const sw_read32 = smem.st32.s_w + c * kPitch32 + k_grp_off32 + h * 8u;
        const int8_t* const sx_read32 = smem.st32.s_x + (m_half * 16u + c) * kPitch32 + k_grp_off32 + h * 8u;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_dim; k0 += 512u) {
            uint2* const sw0 = reinterpret_cast<uint2*>(smem.st32.s_w + wave * kPitch32 + lane * 16u);
            uint2* const sw1 = reinterpret_cast<uint2*>(smem.st32.s_w + (8u + wave) * kPitch32 + lane * 16u);
            sw0[0] = make_uint2(pw0.x, pw0.y); sw0[1] = make_uint2(pw0.z, pw0.w);
            sw1[0] = make_uint2(pw1.x, pw1.y); sw1[1] = make_uint2(pw1.z, pw1.w);
            uint2* const sx0 = reinterpret_cast<uint2*>(smem.st32.s_x + wave * kPitch32 + lane * 16u);
            uint2* const sx1 = reinterpret_cast<uint2*>(smem.st32.s_x + (8u + wave) * kPitch32 + lane * 16u);
            sx0[0] = make_uint2(px0.x, px0.y); sx0[1] = make_uint2(px0.z, px0.w);
            sx1[0] = make_uint2(px1.x, px1.y); sx1[1] = make_uint2(px1.z, px1.w);
            if (x2_live) {
                uint2* const sx2 = reinterpret_cast<uint2*>(smem.st32.s_x + (16u + wave) * kPitch32 + lane * 16u);
                sx2[0] = make_uint2(px2.x, px2.y); sx2[1] = make_uint2(px2.z, px2.w);
            }
            if (x3_live) {
                uint2* const sx3 = reinterpret_cast<uint2*>(smem.st32.s_x + (24u + wave) * kPitch32 + lane * 16u);
                sx3[0] = make_uint2(px3.x, px3.y); sx3[1] = make_uint2(px3.z, px3.w);
            }
            if (wave < 2u) {
                smem.st32.s_ws[ws_g][ws_r] = static_cast<uint16_t>(pws32);
            } else if (wave < 6u) {
                smem.st32.s_xsc[xs_g][xs_t] = pxs32;
            }
            ferrite_w81_lds_barrier();

            if (k0 + 512u < k_dim) {
                prefetch32(k0 + 512u);
            }

            if (k0 + k_grp_off32 < k_dim) {
                ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read32 + ks * 16u);
                    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read32 + ks * 16u);
                    raw = ferrite_w38_i8_step(af, bf, raw);
                }
                const float xsc = smem.st32.s_xsc[k_grp][m_half * 16u + c];
                const uint4 ws_v = *reinterpret_cast<const uint4*>(&smem.st32.s_ws[k_grp][h * 8u]);
                const uint32_t ws_d[4] = {ws_v.x, ws_v.y, ws_v.z, ws_v.w};
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float wsc_lo = __uint_as_float((ws_d[p] & 0xFFFFu) << 16u);
                    const float wsc_hi = __uint_as_float(ws_d[p] & 0xFFFF0000u);
                    acc32[p * 2u + 0u] = fmaf(static_cast<float>(raw[p * 2u + 0u]), wsc_lo * xsc, acc32[p * 2u + 0u]);
                    acc32[p * 2u + 1u] = fmaf(static_cast<float>(raw[p * 2u + 1u]), wsc_hi * xsc, acc32[p * 2u + 1u]);
                }
            }
            ferrite_w81_lds_barrier();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            smem.ep32.s_part32[m_half][k_grp][c][h * 8u + j] = acc32[j];
        }
        if (tid < t_total) {
            smem.ep32.s_shexp[tid] = my_shexp;
        }
        ferrite_w81_lds_barrier();

        const uint32_t tok_l = tid >> 3u; // 0..31 (256 threads cover all 32 tokens x 8 channels!)
        const uint32_t ch_l = tid & 7u;   // 0..7
        if (tok_l < t_total && j0 + ch_l < inter_dim) {
            const uint32_t mh = tok_l >> 4u;
            const uint32_t tl = tok_l & 15u;
            const float g_sum = smem.ep32.s_part32[mh][0u][tl][ch_l]
                              + smem.ep32.s_part32[mh][1u][tl][ch_l]
                              + smem.ep32.s_part32[mh][2u][tl][ch_l]
                              + smem.ep32.s_part32[mh][3u][tl][ch_l];
            const float u_sum = smem.ep32.s_part32[mh][0u][tl][8u + ch_l]
                              + smem.ep32.s_part32[mh][1u][tl][8u + ch_l]
                              + smem.ep32.s_part32[mh][2u][tl][8u + ch_l]
                              + smem.ep32.s_part32[mh][3u][tl][8u + ch_l];
            const float shexp = smem.ep32.s_shexp[tok_l];
            mid_f32[static_cast<uint64_t>(tok_l) * inter_dim + (j0 + ch_l)] =
                (g_sum / (1.0f + __expf(-g_sum))) * u_sum * shexp;
        }
        return;
    }

    const bool x0_live = (wave < t_cnt);
    const bool x1_live = (8u + wave < t_cnt);
    const int8_t* const x_ptr0 = x_i8 + static_cast<uint64_t>(t0 + min(wave, t_cnt - 1u)) * k_dim + lane * 16u;
    const int8_t* const x_ptr1 = x_i8 + static_cast<uint64_t>(t0 + min(8u + wave, t_cnt - 1u)) * k_dim + lane * 16u;

    const uint32_t ws_row_idx = (c < 8u)
        ? min(j0 + c, inter_dim - 1u)
        : (min(j0 + (c - 8u), inter_dim - 1u) + inter_dim);
    const uint16_t* const ws_ptr = ws_gate_up_bf16 + static_cast<uint64_t>(ws_row_idx) * groups;
    const float* const xs_ptr = x_scales + static_cast<uint64_t>(t0 + min(c, t_cnt - 1u)) * groups;

    uint4 pw0a, pw0b, pw1a, pw1b;
    uint4 px0a = {0u, 0u, 0u, 0u}, px0b = {0u, 0u, 0u, 0u};
    uint4 px1a = {0u, 0u, 0u, 0u}, px1b = {0u, 0u, 0u, 0u};
    uint32_t pws = 0u;
    float pxs = 0.0f;

    auto prefetch_chunk = [&](uint32_t k0) {
        const uint32_t g = (k0 >> 7u) + wave;
        pws = (h == 0u && g < groups) ? static_cast<uint32_t>(ferrite_dense_load_nt_u16(ws_ptr + g)) : 0u;
        pxs = (h == 1u && c < t_cnt && g < groups) ? xs_ptr[g] : 0.0f;
        if (k0 + 1024u <= k_dim) {
            pw0a = ferrite_dense_load_nt_u4(w_ptr0 + k0);
            pw0b = ferrite_dense_load_nt_u4(w_ptr0 + k0 + 512u);
            pw1a = ferrite_dense_load_nt_u4(w_ptr1 + k0);
            pw1b = ferrite_dense_load_nt_u4(w_ptr1 + k0 + 512u);
            if (x0_live) {
                px0a = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px0b = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 512u);
            }
            if (x1_live) {
                px1a = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                px1b = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 512u);
            }
        } else {
            const uint32_t col = lane * 16u;
            pw0a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw0b = (k0 + 512u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            pw1a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw1b = (k0 + 512u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            if (x0_live) {
                px0a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0b = (k0 + 512u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (x1_live) {
                px1a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1b = (k0 + 512u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 512u) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    prefetch_chunk(0u);

    const uint32_t k_grp_off = wave * 128u;
    const uint32_t wr0_base = wave * kPitch;
    const uint32_t wr1_base = (8u + wave) * kPitch;
    const uint32_t wr_col0 = (lane * 16u) ^ (wave << 3u);
    const int8_t* const sw_read_base = smem.st.s_w + c * kPitch + k_grp_off;
    const int8_t* const sx_read_base = smem.st.s_x + c * kPitch + k_grp_off;
    const uint32_t ch_swiz = (c ^ h) << 3u;

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 1024u) {
        const uint32_t c0_lo = wr_col0;
        const uint32_t c0_hi = wr_col0 ^ 8u;
        const uint32_t c1_lo = wr_col0 ^ 64u;
        const uint32_t c1_hi = wr_col0 ^ 72u;
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + c0_lo) = make_uint2(pw0a.x, pw0a.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + c0_hi) = make_uint2(pw0a.z, pw0a.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + 512u + c0_lo) = make_uint2(pw0b.x, pw0b.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr0_base + 512u + c0_hi) = make_uint2(pw0b.z, pw0b.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + c1_lo) = make_uint2(pw1a.x, pw1a.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + c1_hi) = make_uint2(pw1a.z, pw1a.w);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + 512u + c1_lo) = make_uint2(pw1b.x, pw1b.y);
        *reinterpret_cast<uint2*>(smem.st.s_w + wr1_base + 512u + c1_hi) = make_uint2(pw1b.z, pw1b.w);
        if (x0_live) {
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + c0_lo) = make_uint2(px0a.x, px0a.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + c0_hi) = make_uint2(px0a.z, px0a.w);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + 512u + c0_lo) = make_uint2(px0b.x, px0b.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr0_base + 512u + c0_hi) = make_uint2(px0b.z, px0b.w);
        }
        if (x1_live) {
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + c1_lo) = make_uint2(px1a.x, px1a.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + c1_hi) = make_uint2(px1a.z, px1a.w);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + 512u + c1_lo) = make_uint2(px1b.x, px1b.y);
            *reinterpret_cast<uint2*>(smem.st.s_x + wr1_base + 512u + c1_hi) = make_uint2(px1b.z, px1b.w);
        }
        const uint32_t cur_ws = pws;
        const float cur_xs = pxs;
        ferrite_w81_lds_barrier();

        if (k0 + 1024u < k_dim) {
            prefetch_chunk(k0 + 1024u);
        }

        if (k0 + k_grp_off < k_dim) {
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = (ks << 4u) ^ ch_swiz;
                const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read_base + off);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read_base + off);
                raw = ferrite_w38_i8_step(af, bf, raw);
            }
            const float xsc = __shfl(cur_xs, 16u + c, 32);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t w0 = __builtin_amdgcn_readlane(cur_ws, j);
                const uint32_t w1 = __builtin_amdgcn_readlane(cur_ws, 8u + j);
                const float wsc = __uint_as_float(((h == 0u) ? w0 : w1) << 16u);
                acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
            }
        }
        ferrite_w81_lds_barrier();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        smem.ep.s_part[wave][c][h * 8u + j] = acc[j];
    }
    if (tid < t_cnt) {
        smem.ep.s_shexp[tid] = my_shexp;
    }
    ferrite_w81_lds_barrier();

    if (tid < 128u) {
        const uint32_t tok_l = tid >> 3u; // 0..15
        const uint32_t ch_l = tid & 7u;   // 0..7
        if (tok_l < t_cnt && j0 + ch_l < inter_dim) {
            float g_sum = 0.0f;
            float u_sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                g_sum += smem.ep.s_part[w][tok_l][ch_l];
                u_sum += smem.ep.s_part[w][tok_l][8u + ch_l];
            }
            const float shexp = smem.ep.s_shexp[tok_l];
            const float mid = (g_sum / (1.0f + __expf(-g_sum))) * u_sum * shexp;
            mid_f32[static_cast<uint64_t>(t0 + tok_l) * inter_dim + (j0 + ch_l)] = mid;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w91_shexp_fwht_down_f32_wmma_t16(
    const float* __restrict__ mid_f32,          // [T, k_dim] (k_dim = 512)
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    const uint32_t row_base = blockIdx.x * 16u;
    const bool dual_t32 = (gridDim.y == 1u) && (t_total > 16u) && (t_total <= 32u);
    const uint32_t t0 = dual_t32 ? 0u : (ferrite_block_y() * 16u);
    if (row_base >= out_dim || t0 >= t_total || k_dim == 0u) return;

    const uint32_t t_cnt = dual_t32 ? t_total : min(16u, t_total - t0);
    const uint32_t groups = k_dim >> 7u;
    if (groups == 0u) return;

    union W91DownSmem {
        struct {
            __align__(16) int8_t s_w[16u * 520u];      // 8,320 B
            __align__(16) int8_t s_x[4u * 32u * 136u]; // 17,408 B (supports dual_t32!)
            __align__(16) float s_xsc[4u][32u];        // 512 B
            __align__(16) uint16_t s_ws[4u][16u];      // 128 B
        } st; // 26,368 B <= 32,768 B!
        float s_part[2u][4u][16u][17u]; // 8,704 B
    };
    __shared__ W91DownSmem smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    if (dual_t32) {
        float acc0[8], acc1[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_dim; k0 += 512u) {
            const uint32_t g_base = k0 >> 7u;
            const uint32_t g = g_base + wave;

            uint4 pw[4];
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t r_global = min(row_base + wave + p * 4u, out_dim - 1u);
                pw[p] = (k0 + lane * 16u < k_dim)
                    ? ferrite_dense_load_nt_u4(
                        w_i8 + static_cast<uint64_t>(r_global) * k_dim + k0 + lane * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < 64u) {
                const uint32_t r = tid >> 2u;
                const uint32_t sg = tid & 3u;
                smem.st.s_ws[sg][r] = (g_base + sg < groups)
                    ? ferrite_dense_load_nt_u16(w_scales_bf16 + static_cast<uint64_t>(min(row_base + r, out_dim - 1u)) * groups + (g_base + sg))
                    : 0u;
            }
            if (g < groups) {
                const float* const mid_ptr = mid_f32 + k0 + wave * 128u + lane * 4u;
                #pragma unroll 1
                for (uint32_t tt = 0u; tt < t_total; ++tt) {
                    const float4 mv = *reinterpret_cast<const float4*>(
                        mid_ptr + static_cast<uint64_t>(tt) * k_dim);
                    float v0 = mv.x, v1 = mv.y, v2 = mv.z, v3 = mv.w;
                    ferrite_w81_fwht128_dpp(v0, v1, v2, v3, lane);
                    const float amax = ferrite_w81_dpp_reduce_max(
                        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    const float amax_safe = fmaxf(amax, 1e-12f);
                    const float inv_s = 127.0f / amax_safe;
                    const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))));
                    const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))));
                    const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))));
                    const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))));
                    *reinterpret_cast<uint32_t*>(smem.st.s_x + (wave * 32u + tt) * 136u + lane * 4u) =
                        q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                    if (lane == 0u) {
                        smem.st.s_xsc[wave][tt] = amax_safe / 127.0f;
                    }
                }
            }
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t r_local = wave + p * 4u;
                uint2* const sw = reinterpret_cast<uint2*>(smem.st.s_w + r_local * 520u + lane * 16u);
                sw[0] = make_uint2(pw[p].x, pw[p].y);
                sw[1] = make_uint2(pw[p].z, pw[p].w);
            }
            ferrite_w81_lds_barrier();

            if (g < groups) {
                const int8_t* const sw_read = smem.st.s_w + c * 520u + wave * 128u + h * 8u;
                const uint32_t t1 = min(16u + c, t_total - 1u);
                const int8_t* const sx_read0 = smem.st.s_x + (wave * 32u + c) * 136u + h * 8u;
                const int8_t* const sx_read1 = smem.st.s_x + (wave * 32u + t1) * 136u + h * 8u;
                ferrite_w38_i8v raw0 = {0, 0, 0, 0, 0, 0, 0, 0};
                ferrite_w38_i8v raw1 = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read + ks * 16u);
                    const ferrite_w38_i2v bf0 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read0 + ks * 16u);
                    const ferrite_w38_i2v bf1 = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read1 + ks * 16u);
                    raw0 = ferrite_w38_i8_step(af, bf0, raw0);
                    raw1 = ferrite_w38_i8_step(af, bf1, raw1);
                }
                const float xsc0 = smem.st.s_xsc[wave][c];
                const float xsc1 = smem.st.s_xsc[wave][t1];
                const uint4 ws_v = *reinterpret_cast<const uint4*>(&smem.st.s_ws[wave][h * 8u]);
                const uint32_t ws_d[4] = {ws_v.x, ws_v.y, ws_v.z, ws_v.w};
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float wsc_lo = __uint_as_float((ws_d[p] & 0xFFFFu) << 16u);
                    const float wsc_hi = __uint_as_float(ws_d[p] & 0xFFFF0000u);
                    acc0[p * 2u + 0u] = fmaf(static_cast<float>(raw0[p * 2u + 0u]), wsc_lo * xsc0, acc0[p * 2u + 0u]);
                    acc0[p * 2u + 1u] = fmaf(static_cast<float>(raw0[p * 2u + 1u]), wsc_hi * xsc0, acc0[p * 2u + 1u]);
                    acc1[p * 2u + 0u] = fmaf(static_cast<float>(raw1[p * 2u + 0u]), wsc_lo * xsc1, acc1[p * 2u + 0u]);
                    acc1[p * 2u + 1u] = fmaf(static_cast<float>(raw1[p * 2u + 1u]), wsc_hi * xsc1, acc1[p * 2u + 1u]);
                }
            }
            ferrite_w81_lds_barrier();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            smem.s_part[0u][wave][c][h * 8u + j] = acc0[j];
            smem.s_part[1u][wave][c][h * 8u + j] = acc1[j];
        }
        ferrite_w81_lds_barrier();

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = tid + pass * 128u;
            const uint32_t ti = idx >> 4u;
            const uint32_t ri = idx & 15u;
            if (row_base + ri < out_dim) {
                out_f32[static_cast<uint64_t>(ti) * out_dim + (row_base + ri)] =
                    smem.s_part[0u][0u][ti][ri] + smem.s_part[0u][1u][ti][ri]
                    + smem.s_part[0u][2u][ti][ri] + smem.s_part[0u][3u][ti][ri];
                if (16u + ti < t_total) {
                    out_f32[static_cast<uint64_t>(16u + ti) * out_dim + (row_base + ri)] =
                        smem.s_part[1u][0u][ti][ri] + smem.s_part[1u][1u][ti][ri]
                        + smem.s_part[1u][2u][ti][ri] + smem.s_part[1u][3u][ti][ri];
                }
            }
        }
        return;
    }

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 512u) {
        const uint32_t g_base = k0 >> 7u;
        const uint32_t g = g_base + wave;

        uint4 pw[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t r_global = min(row_base + wave + p * 4u, out_dim - 1u);
            pw[p] = (k0 + lane * 16u < k_dim)
                ? ferrite_dense_load_nt_u4(
                    w_i8 + static_cast<uint64_t>(r_global) * k_dim + k0 + lane * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 64u) {
            const uint32_t r = tid >> 2u;
            const uint32_t sg = tid & 3u;
            smem.st.s_ws[sg][r] = (g_base + sg < groups)
                ? ferrite_dense_load_nt_u16(w_scales_bf16 + static_cast<uint64_t>(min(row_base + r, out_dim - 1u)) * groups + (g_base + sg))
                : 0u;
        }

        if (g < groups) {
            const float* const mid_ptr = mid_f32 + static_cast<uint64_t>(t0) * k_dim + k0 + wave * 128u + lane * 4u;
            #pragma unroll 1
            for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
                const float4 mv = *reinterpret_cast<const float4*>(
                    mid_ptr + static_cast<uint64_t>(tt) * k_dim);
                float v0 = mv.x, v1 = mv.y, v2 = mv.z, v3 = mv.w;
                ferrite_w81_fwht128_dpp(v0, v1, v2, v3, lane);
                const float amax = ferrite_w81_dpp_reduce_max(
                    fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float amax_safe = fmaxf(amax, 1e-12f);
                const float inv_s = 127.0f / amax_safe;
                const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))));
                const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))));
                const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))));
                const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))));
                *reinterpret_cast<uint32_t*>(smem.st.s_x + (wave * 16u + tt) * 136u + lane * 4u) =
                    q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                if (lane == 0u) {
                    smem.st.s_xsc[wave][tt] = amax_safe / 127.0f;
                }
            }
        }

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t r_local = wave + p * 4u;
            uint2* const sw = reinterpret_cast<uint2*>(smem.st.s_w + r_local * 520u + lane * 16u);
            sw[0] = make_uint2(pw[p].x, pw[p].y);
            sw[1] = make_uint2(pw[p].z, pw[p].w);
        }
        ferrite_w81_lds_barrier();

        if (g < groups) {
            const int8_t* const sw_read = smem.st.s_w + c * 520u + wave * 128u + h * 8u;
            const int8_t* const sx_read = smem.st.s_x + (wave * 16u + min(c, t_cnt - 1u)) * 136u + h * 8u;
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v af = *reinterpret_cast<const ferrite_w38_i2v*>(sw_read + ks * 16u);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(sx_read + ks * 16u);
                raw = ferrite_w38_i8_step(af, bf, raw);
            }
            const float xsc = smem.st.s_xsc[wave][min(c, t_cnt - 1u)];
            const uint4 ws_v = *reinterpret_cast<const uint4*>(&smem.st.s_ws[wave][h * 8u]);
            const uint32_t ws_d[4] = {ws_v.x, ws_v.y, ws_v.z, ws_v.w};
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const float wsc_lo = __uint_as_float((ws_d[p] & 0xFFFFu) << 16u);
                const float wsc_hi = __uint_as_float(ws_d[p] & 0xFFFF0000u);
                acc[p * 2u + 0u] = fmaf(static_cast<float>(raw[p * 2u + 0u]), wsc_lo * xsc, acc[p * 2u + 0u]);
                acc[p * 2u + 1u] = fmaf(static_cast<float>(raw[p * 2u + 1u]), wsc_hi * xsc, acc[p * 2u + 1u]);
            }
        }
        ferrite_w81_lds_barrier();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        smem.s_part[0u][wave][c][h * 8u + j] = acc[j];
    }
    ferrite_w81_lds_barrier();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t idx = tid + pass * 128u;
        const uint32_t ti = idx >> 4u;
        const uint32_t ri = idx & 15u;
        if (ti < t_cnt && row_base + ri < out_dim) {
            const float sum = smem.s_part[0u][0u][ti][ri] + smem.s_part[0u][1u][ti][ri]
                            + smem.s_part[0u][2u][ti][ri] + smem.s_part[0u][3u][ti][ri];
            out_f32[static_cast<uint64_t>(t0 + ti) * out_dim + (row_base + ri)] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w91_dense_bf16_proj_wmma_t16(
    const uint16_t* __restrict__ x_bf16,        // [T, k_dim]
    const uint16_t* __restrict__ w_bf16,        // [out_dim, k_dim]
    float* __restrict__ out_f32,                // [T, out_dim]
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t t_total
) {
    constexpr uint32_t kPitch = 512u;   // 16 x 512 u16 = 16 KiB; 16-B XOR swizzle -> <= 32 KiB total LDS (4 CTAs/WGP)
    constexpr uint32_t kPitch32 = 264u; // 256 + 8 u16 = 528 B -> 16-B aligned, single-weight-pass dual-M-tile (T=17..32)

    const uint32_t n0 = blockIdx.x * 16u;
    const bool dual_t32 = (gridDim.y == 1u) && (t_total > 16u) && (t_total <= 32u);
    const uint32_t t0 = dual_t32 ? 0u : (ferrite_block_y() * 16u);
    if (n0 >= out_dim || t0 >= t_total || k_dim == 0u) return;

    union W91Bf16Smem {
        struct {
            __align__(16) uint16_t s_w[16u * kPitch]; // 16,384 B
            __align__(16) uint16_t s_x[16u * kPitch]; // 16,384 B
        } st; // 32,768 B EXACTLY
        struct {
            __align__(16) uint16_t s_w[16u * kPitch32]; // 8,448 B
            __align__(16) uint16_t s_x[32u * kPitch32]; // 16,896 B
        } st32; // 25,344 B
        float s_part[8u][16u][17u];
        float s_part32[2u][4u][16u][17u];
    };
    __shared__ W91Bf16Smem smem;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint32_t r0 = min(n0 + wave, out_dim - 1u);
    const uint32_t r1 = min(n0 + 8u + wave, out_dim - 1u);
    const uint16_t* const w_ptr0 = w_bf16 + static_cast<uint64_t>(r0) * k_dim + lane * 8u;
    const uint16_t* const w_ptr1 = w_bf16 + static_cast<uint64_t>(r1) * k_dim + lane * 8u;

    if (dual_t32) {
        const uint32_t k_grp = wave & 3u;
        const uint32_t m_half = wave >> 2u;
        const bool x2_live = (16u + wave < t_total);
        const bool x3_live = (24u + wave < t_total);
        const uint16_t* const x_ptr0 = x_bf16 + static_cast<uint64_t>(wave) * k_dim + lane * 8u;
        const uint16_t* const x_ptr1 = x_bf16 + static_cast<uint64_t>(8u + wave) * k_dim + lane * 8u;
        const uint16_t* const x_ptr2 = x_bf16 + static_cast<uint64_t>(min(16u + wave, t_total - 1u)) * k_dim + lane * 8u;
        const uint16_t* const x_ptr3 = x_bf16 + static_cast<uint64_t>(min(24u + wave, t_total - 1u)) * k_dim + lane * 8u;

        uint4 pw0, pw1, px0, px1;
        uint4 px2 = {0u, 0u, 0u, 0u}, px3 = {0u, 0u, 0u, 0u};

        auto prefetch32 = [&](uint32_t k0) {
            if (k0 + 256u <= k_dim) {
                pw0 = ferrite_dense_load_nt_u4(w_ptr0 + k0);
                pw1 = ferrite_dense_load_nt_u4(w_ptr1 + k0);
                px0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                if (x2_live) px2 = *reinterpret_cast<const uint4*>(x_ptr2 + k0);
                if (x3_live) px3 = *reinterpret_cast<const uint4*>(x_ptr3 + k0);
            } else {
                const uint32_t col = lane * 8u;
                pw0 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                pw1 = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x2_live) px2 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr2 + k0) : make_uint4(0u, 0u, 0u, 0u);
                if (x3_live) px3 = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr3 + k0) : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        ferrite_w38_f32v acc32 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        prefetch32(0u);

        const uint32_t k_wave_off32 = k_grp * 64u;
        const uint16_t* const sw_read32 = smem.st32.s_w + c * kPitch32 + k_wave_off32 + h * 8u;
        const uint16_t* const sx_read32 = smem.st32.s_x + (m_half * 16u + c) * kPitch32 + k_wave_off32 + h * 8u;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_dim; k0 += 256u) {
            *reinterpret_cast<uint4*>(smem.st32.s_w + wave * kPitch32 + lane * 8u) = pw0;
            *reinterpret_cast<uint4*>(smem.st32.s_w + (8u + wave) * kPitch32 + lane * 8u) = pw1;
            *reinterpret_cast<uint4*>(smem.st32.s_x + wave * kPitch32 + lane * 8u) = px0;
            *reinterpret_cast<uint4*>(smem.st32.s_x + (8u + wave) * kPitch32 + lane * 8u) = px1;
            if (x2_live) *reinterpret_cast<uint4*>(smem.st32.s_x + (16u + wave) * kPitch32 + lane * 8u) = px2;
            if (x3_live) *reinterpret_cast<uint4*>(smem.st32.s_x + (24u + wave) * kPitch32 + lane * 8u) = px3;
            ferrite_w81_lds_barrier();

            if (k0 + 256u < k_dim) prefetch32(k0 + 256u);

            if (k0 + k_wave_off32 < k_dim) {
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    if (k0 + k_wave_off32 + ks * 16u < k_dim) {
                        const ferrite_w83_bf16v af = *reinterpret_cast<const ferrite_w83_bf16v*>(sw_read32 + ks * 16u);
                        const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(sx_read32 + ks * 16u);
                        acc32 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc32);
                    }
                }
            }
            ferrite_w81_lds_barrier();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            smem.s_part32[m_half][k_grp][c][h * 8u + j] = acc32[j];
        }
        ferrite_w81_lds_barrier();

        const uint32_t ti = tid >> 4u;
        const uint32_t ri = tid & 15u;
        if (n0 + ri < out_dim) {
            out_f32[static_cast<uint64_t>(ti) * out_dim + (n0 + ri)] =
                smem.s_part32[0u][0u][ti][ri] + smem.s_part32[0u][1u][ti][ri]
                + smem.s_part32[0u][2u][ti][ri] + smem.s_part32[0u][3u][ti][ri];
            if (16u + ti < t_total) {
                out_f32[static_cast<uint64_t>(16u + ti) * out_dim + (n0 + ri)] =
                    smem.s_part32[1u][0u][ti][ri] + smem.s_part32[1u][1u][ti][ri]
                    + smem.s_part32[1u][2u][ti][ri] + smem.s_part32[1u][3u][ti][ri];
            }
        }
        return;
    }

    const uint32_t t_cnt = min(16u, t_total - t0);
    const bool x0_live = (wave < t_cnt);
    const bool x1_live = (8u + wave < t_cnt);
    const uint16_t* const x_ptr0 = x_bf16 + static_cast<uint64_t>(t0 + min(wave, t_cnt - 1u)) * k_dim + lane * 8u;
    const uint16_t* const x_ptr1 = x_bf16 + static_cast<uint64_t>(t0 + min(8u + wave, t_cnt - 1u)) * k_dim + lane * 8u;

    uint4 pw0a, pw0b, pw1a, pw1b;
    uint4 px0a = {0u, 0u, 0u, 0u}, px0b = {0u, 0u, 0u, 0u};
    uint4 px1a = {0u, 0u, 0u, 0u}, px1b = {0u, 0u, 0u, 0u};

    auto prefetch_chunk = [&](uint32_t k0) {
        if (k0 + 512u <= k_dim) {
            pw0a = ferrite_dense_load_nt_u4(w_ptr0 + k0);
            pw0b = ferrite_dense_load_nt_u4(w_ptr0 + k0 + 256u);
            pw1a = ferrite_dense_load_nt_u4(w_ptr1 + k0);
            pw1b = ferrite_dense_load_nt_u4(w_ptr1 + k0 + 256u);
            if (x0_live) {
                px0a = *reinterpret_cast<const uint4*>(x_ptr0 + k0);
                px0b = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 256u);
            }
            if (x1_live) {
                px1a = *reinterpret_cast<const uint4*>(x_ptr1 + k0);
                px1b = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 256u);
            }
        } else {
            const uint32_t col = lane * 8u;
            pw0a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw0b = (k0 + 256u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr0 + k0 + 256u) : make_uint4(0u, 0u, 0u, 0u);
            pw1a = (k0 + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pw1b = (k0 + 256u + col < k_dim) ? ferrite_dense_load_nt_u4(w_ptr1 + k0 + 256u) : make_uint4(0u, 0u, 0u, 0u);
            if (x0_live) {
                px0a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px0b = (k0 + 256u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 256u) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (x1_live) {
                px1a = (k0 + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
                px1b = (k0 + 256u + col < k_dim) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 256u) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    ferrite_w38_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    prefetch_chunk(0u);

    const uint32_t k_wave_off = wave * 64u;
    const uint32_t swiz_w = wave << 3u;
    const uint32_t wr_col_a = (lane * 8u) ^ swiz_w;
    const uint32_t wr_col_b = (256u + lane * 8u) ^ swiz_w;
    const uint16_t* const sw_read_base = smem.st.s_w + c * kPitch + k_wave_off;
    const uint16_t* const sx_read_base = smem.st.s_x + c * kPitch + k_wave_off;
    const uint32_t ch_swiz = ((c & 7u) ^ h) << 3u;

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 512u) {
        *reinterpret_cast<uint4*>(smem.st.s_w + wave * kPitch + wr_col_a) = pw0a;
        *reinterpret_cast<uint4*>(smem.st.s_w + wave * kPitch + wr_col_b) = pw0b;
        *reinterpret_cast<uint4*>(smem.st.s_w + (8u + wave) * kPitch + wr_col_a) = pw1a;
        *reinterpret_cast<uint4*>(smem.st.s_w + (8u + wave) * kPitch + wr_col_b) = pw1b;
        if (x0_live) {
            *reinterpret_cast<uint4*>(smem.st.s_x + wave * kPitch + wr_col_a) = px0a;
            *reinterpret_cast<uint4*>(smem.st.s_x + wave * kPitch + wr_col_b) = px0b;
        }
        if (x1_live) {
            *reinterpret_cast<uint4*>(smem.st.s_x + (8u + wave) * kPitch + wr_col_a) = px1a;
            *reinterpret_cast<uint4*>(smem.st.s_x + (8u + wave) * kPitch + wr_col_b) = px1b;
        }
        ferrite_w81_lds_barrier();

        if (k0 + 512u < k_dim) {
            prefetch_chunk(k0 + 512u);
        }

        if (k0 + k_wave_off < k_dim) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                if (k0 + k_wave_off + ks * 16u < k_dim) {
                    const uint32_t off = (ks << 4u) ^ ch_swiz;
                    const ferrite_w83_bf16v af = *reinterpret_cast<const ferrite_w83_bf16v*>(sw_read_base + off);
                    const ferrite_w83_bf16v bf = *reinterpret_cast<const ferrite_w83_bf16v*>(sx_read_base + off);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc);
                }
            }
        }
        ferrite_w81_lds_barrier();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        smem.s_part[wave][c][h * 8u + j] = acc[j];
    }
    ferrite_w81_lds_barrier();

    const uint32_t ti = tid >> 4u;
    const uint32_t ri = tid & 15u;
    if (ti < t_cnt && n0 + ri < out_dim) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            sum += smem.s_part[w][ti][ri];
        }
        out_f32[static_cast<uint64_t>(t0 + ti) * out_dim + (n0 + ri)] = sum;
    }
}
