#include "ferrite_common.h"

// Zero-spill native RDNA 4 Wave32 INT8 WMMA batched MoE projection tile for Qwen4-35B-A3B
// concurrent verify/prefill (`c4-c8` slots). Replaces the baseline scalar-VALU MoE
// projection at c>=4 rows: one `v_wmma_i32_16x16x16_iu8_w32_gfx12` per 16x16x16 step instead of
// 256 scalar FMAs, persistent across all 64 CUs (grid-stride tile loop, 0 B spill!).
//
// Operand planes are pre-laid-out in WMMA fragment order (the repo's relaid-out plane convention,
// as for the trellis states in ferrite_moe_iqr_fused): lane L's 8 int8 A/B elements sit at its own
// 8-byte slot, so every fragment is two contiguous dwords per lane and nothing indexes a stack
// array. The i32 WMMA accumulator covers one 128-K group; group boundaries fold it into an f32
// accumulator with the group's activation scale, and the epilogue applies the per-row weight
// scale. Both intrinsics were probed to compile cleanly on ROCm 10.1 clang 24 gfx1201.

typedef int ferrite_i2v __attribute__((ext_vector_type(2)));
typedef int ferrite_i8v __attribute__((ext_vector_type(8)));
typedef float ferrite_f8v __attribute__((ext_vector_type(8)));

// One 16x16x16 INT8 WMMA step: C += A * B, all fragments in native lane order.
__device__ __forceinline__ ferrite_i8v ferrite_wmma_moe_step_i8(ferrite_i2v a, ferrite_i2v b, ferrite_i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// Persistent batched MoE projection: grid (64,) one workgroup per CU, 4 Wave32 warps each.
// Tile t = (slot = t / n_tiles_n, n_tile = t % n_tiles_n); each wave owns one tile per pass and
// strides by the full grid so every CU stays busy across the whole c4-c8 batch. K steps of 16;
// 8 steps form one 128-K dequantization group.
extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_moe_i8_16x16x16(
    const int8_t* __restrict__ x_i8,        // [n_slots, K] WMMA fragment-order i8 activations
    const float* __restrict__ x_scales,     // [n_slots, K / 128] per-128-K activation scales
    const int8_t* __restrict__ w_i8,        // [n_slots, N, K] gathered fragment-order expert weights
    const float* __restrict__ w_scales,     // [n_slots, N] per-row weight scales
    float* __restrict__ out_f32,            // [n_slots, N] dequantized projection output
    uint32_t n_slots,
    uint32_t k_dim,
    uint32_t n_dim
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t n_tiles_n = n_dim / 16u;
    const uint32_t n_ksteps = k_dim / 16u;
    const uint32_t n_tiles = n_slots * n_tiles_n;
    const uint64_t w_stride = static_cast<uint64_t>(n_dim) * k_dim;   // per-slot weight plane

    for (uint32_t tile = blockIdx.x * 4u + wave; tile < n_tiles; tile += 64u * 4u) {
        const uint32_t slot = tile / n_tiles_n;
        const uint32_t nt = tile % n_tiles_n;

        ferrite_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};     // i32 partial sum inside one 128-K group
        ferrite_f8v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int8_t* x_row = x_i8 + static_cast<uint64_t>(slot) * k_dim;
        const float* xs_row = x_scales + static_cast<uint64_t>(slot) * (k_dim / 128u);
        const int8_t* w_tile = w_i8 + static_cast<uint64_t>(slot) * w_stride
                             + static_cast<uint64_t>(nt) * (16u * k_dim);

        for (uint32_t ks = 0; ks < n_ksteps; ++ks) {
            const ferrite_i2v a = *reinterpret_cast<const ferrite_i2v*>(x_row + ks * 16u + lane * 8u);
            const ferrite_i2v b = *reinterpret_cast<const ferrite_i2v*>(w_tile + ks * 16u + lane * 8u);
            raw = ferrite_wmma_moe_step_i8(a, b, raw);
            // Dequant at 128-K group boundaries (8 steps): acc += x_scale[g] * raw_g, so a
            // varying per-group activation scale stays exact and the i32 range never grows.
            if ((ks & 7u) == 7u) {
                const float xsc = xs_row[ks >> 3];
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    acc[j] = fmaf(xsc, static_cast<float>(raw[j]), acc[j]);
                }
                raw = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        // Epilogue: per-row weight scale, fragment-order store into the next projection's input.
        // Bijective lane->(row,col) map: row = (lane>>2) + 8*(j>>2), col = 2*(lane&3) + (j&1)
        // + 8*(j&2); every one of the 16x16 outputs is written exactly once per wave.
        const float* ws_row = w_scales + static_cast<uint64_t>(slot) * n_dim + nt * 16u;
        float* out_row = out_f32 + static_cast<uint64_t>(slot) * n_dim + nt * 16u;
        const uint32_t row_lo = lane >> 2;
        const uint32_t col_lo = (lane & 3u) * 2u;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t row = row_lo + ((j & 4u) ? 8u : 0u);
            const uint32_t col = col_lo + (j & 1u) + ((j & 2u) ? 8u : 0u);
            out_row[row * 16u + col] = acc[j] * ws_row[row];
        }
    }
}