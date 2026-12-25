#include "ferrite_common.h"

// Wave 6 Slice A: two zero-spill native RDNA 4 (gfx1201) Wave32 WMMA kernels for the
// c8-c32 batched-throughput path (T = 16..64) and the 16-node DFlash2 tree verify.
//
// 1. ferrite_wmma_fp8_gemm_64cu — persistent 64-CU FP8 dense projection for the trunk and HC
//    planes. Grid (512,) x 128 threads: eight workgroups per CU (two per WGP), four
//    Wave32 warps each, grid-stride over 16x16 output tiles so every CU stays busy across
//    the whole batch. Both operands are E4M3 bytes read straight into WMMA fragments — no
//    in-loop v_cvt — so the loop issues __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12
//    at the RDNA 4 fp8 rate (330 TFLOPS class). The weight is the A operand from a
//    fragment-order plane (lane l's 8 bytes are one contiguous dwords-per-lane load); the
//    activation is the B operand staged through LDS at the bank-conflict-free pitch
//    FK + 8 (ferrite_fp8_wmma.h's lds_pitch: P/4 = 18 words, 18r % 32 over r = 0..15 gives
//    sixteen distinct even banks — one bank cycle per fragment read). One fold per 128-K
//    scale block: the raw f32 accumulator chain carries eight unscaled WMMA steps, then
//    folds w_scale * x_scale * raw into the output accumulator and resets, so a varying
//    per-group scale stays exact and the f32 range never grows.
//
// 2. ferrite_wmma_moe_trellis_u4_i8 — 64-CU tiled MoE gate_up at the int8 WMMA rate
//    (334 TFLOPS class), Wave 11 Slice A. Grid (inter_dim / 64, T): one workgroup
//    per (slot, 64-column tile) — at T = 1 with inter_dim = 512 that is
//    (8, 8, 1) = 64 workgroups = 100% of the R9700's 64 CUs (the pre-Wave-11
//    grid (1, T) left 56 CUs idle and cost ~2.1 ms over 40 layers). Block 128 =
//    four Wave32 warps; each wave owns 16 output columns
//    col = blockIdx.x * 64 + wave * 16 + (lane & 15) and decodes exactly those
//    16 weight rows from TRUE 4-bit packed trellis bitstreams (uint32 words, 8
//    codes per word, low nibble first) in registers with the same tail-biting
//    shift state. The A operand is the slot's activation broadcast across all 16
//    M rows (ferrite_wmma_moe_down.hip's row-broadcast trick), so acc[0] on lane
//    l < 16 IS the exact dot product for column col — one float accumulator per
//    lane per plane replaces the 8-slot vectors. The epilogue fuses SiLU * mul,
//    reduces the block's 64-column amax through LDS, quantizes to int8, and
//    writes one scale per 128-column half-group (the even block of each pair).
//
// Lane->element map (undocumented by AMD, ROCm issue #6025; the B-operand and
// accumulator rows hold for both kernels):
// with lane l, c = l % 16, h = l / 16:
//   A row-major A[m][k]: lane l holds A[c][h*8 + j], j = 0..7
//   B row-major B[k][n]: lane l holds B[h*8 + j][c], j = 0..7
//   accumulator slot j IS D[h*8 + j][c] (column-distributed: a lane owns one column and
//   eight consecutive rows). The fragment-order planes of this repo apply the same
//   permutation to both operands, so the product is exact.
// The Wave 11 trellis kernel broadcasts its A operand instead (lane l holds
// act[h*8 + j] for every m), so acc[0] on lane l < 16 is the exact dot product
// for that lane's output column — the ferrite_wmma_moe_down.hip row-broadcast trick.
//
// Zero-spill rules (ADR 0003): no stack-indexed local arrays — every fixed-size buffer is
// an ext_vector_type or named scalars; the gate/up decode passes carry
// `#pragma unroll 1` so the register allocator sees one live set at a time.

typedef int ferrite_f8_a __attribute__((ext_vector_type(2)));     // fp8 A/B operand: 2 VGPRs
typedef int ferrite_i2v __attribute__((ext_vector_type(2)));      // i8 A/B operand: 2 VGPRs
typedef float ferrite_f8v __attribute__((ext_vector_type(8)));    // f32 accumulator: 8 VGPRs
typedef int ferrite_i8v __attribute__((ext_vector_type(8)));      // i32 accumulator: 8 VGPRs

// Always the _gfx12-suffixed builtin; the unsuffixed RDNA3 form has different operand widths.
__device__ __forceinline__ ferrite_f8v ferrite_wmma_fp8_step(ferrite_f8_a a, ferrite_f8_a b, ferrite_f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// One 16x16x16 INT8 WMMA step, signed operands at the fp8 rate (334 TFLOPS class).
__device__ __forceinline__ ferrite_i8v ferrite_wmma_i8_step(ferrite_i2v a, ferrite_i2v b, ferrite_i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// Bank-conflict-free LDS row pitch: P = FK + 8 separates all sixteen fragment rows on
// gfx1201's 32 banks of 4 B. Staging 128 K bytes per token row (FK = 128) needs P = 136 B
// (34 words: 34*r % 32 = 2*r % 32 gives 16 distinct even banks — one bank cycle per
// ds_read_b64 — while keeping scol + 16 <= 128 strictly inside each row).
static constexpr uint32_t FERRITE_LDS_PITCH = 128u + 8u;

// ---- 1. persistent 64-CU FP8 dense projection (trunk & HC, T = 16..64) -----------------------
//
// Fragment-order planes, as the repo's relayout convention produces them:
//   w_fp8     [n_tiles, k_steps, 256 B]   A operand (weight rows), contiguous per lane
//   x_fp8     [T, k_dim]                  B operand (activations), row-major E4M3
//   x_scales  [T, k_steps / 8]            f32 per-128-K activation scales
//   w_scales  [n_tiles]                   f32 per-16-row weight-tile scales
//   out       [n_dim, T_pad] f32, feature-major (out[f * T_pad + t])
//
// D tiles the output as [n_dim/16][ceil(T/16)]: a tile's 16 m rows are 16 output features,
// its 16 n columns are 16 tokens. A wave owns one tile per pass and strides by the full
// grid (512 WGs x 4 waves), so tile ownership is static and the fold order is fixed. The
// activation tile (16 tokens x 128 K) is staged once per K block by all 128 threads
// cooperatively; __syncthreads publishes it.
extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_fp8_gemm_64cu(
    const uint8_t* __restrict__ w_fp8,      // [n_tiles, k_steps, 256 B] fragment-order A plane
    const uint8_t* __restrict__ x_fp8,      // [T, k_dim] E4M3 activations, row-major
    const float* __restrict__ x_scales,     // [T, k_steps / 8] per-128-K activation scales
    const float* __restrict__ w_scales,     // [n_tiles] per-16-row weight scales
    float* __restrict__ out,                // [n_dim, T_pad] f32, feature-major
    uint32_t n_tokens,
    uint32_t k_dim,
    uint32_t n_dim
) {
    // One 16-token x 128-K activation tile at pitch FK + 8: 16 rows x 72 B = 1152 B.
    __shared__ __attribute__((aligned(16))) uint8_t s_x[16 * FERRITE_LDS_PITCH];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;          // 0..3
    const uint32_t k_steps = k_dim >> 4;
    const uint32_t n_tiles = n_dim >> 4;
    const uint32_t t_tiles = (n_tokens + 15u) >> 4;
    const uint32_t n_tile_total = n_tiles * t_tiles;
    const uint32_t tpad = t_tiles * 16u;
    // Staging: 8 threads per token row, 16 B each; 128 threads cover 16 rows in one pass.
    const uint32_t srow = threadIdx.x >> 3;          // 0..15
    const uint32_t scol = (threadIdx.x & 7u) * 16u;  // 0..112

    for (uint32_t tile = blockIdx.x * 4u + wave; tile < n_tile_total; tile += 512u * 4u) {
        const uint32_t ft = tile % n_tiles;          // feature tile (fastest: weight reuse)
        const uint32_t tt = tile / n_tiles;          // token tile

        ferrite_f8v out_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float ws = w_scales[ft];
        const uint8_t* w_frag = w_fp8 + static_cast<uint64_t>(ft) * k_steps * 256u + lane * 8u;

        for (uint32_t kt = 0; kt < k_steps; kt += 8u) {
            // Stage 16 token rows x 128 K columns into LDS at pitch FK + 8. Tokens past
            // n_tokens re-read the last valid row (their accumulators are never stored).
            const uint32_t tok = min(tt * 16u + srow, n_tokens - 1u);
            const uint8_t* src = x_fp8 + static_cast<uint64_t>(tok) * k_dim + kt * 16u + scol;
            const uint4 v = *reinterpret_cast<const uint4*>(src);
            uint8_t* dst = s_x + srow * FERRITE_LDS_PITCH + scol;
            *reinterpret_cast<uint4*>(dst) = v;
            __syncthreads();

            // Eight unscaled WMMA steps into the raw accumulator, then one fold.
            ferrite_f8v raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                const ferrite_f8_a af = *reinterpret_cast<const ferrite_f8_a*>(w_frag + (kt + ks) * 256u);
                // B fragment: lane l holds B[h*8 + j][c], h = l>>4, c = l&15 — eight
                // consecutive K bytes of token c at staged column h*8, one ds_read_b64
                // per lane (8 B granule, aligned). Staged column h*8 + ks*16.
                const uint2 bv = *reinterpret_cast<const uint2*>(
                    s_x + (lane & 15u) * FERRITE_LDS_PITCH + (lane >> 4) * 8u + ks * 16u);
                ferrite_f8_a bf;
                bf[0] = static_cast<int>(bv.x);
                bf[1] = static_cast<int>(bv.y);
                raw = ferrite_wmma_fp8_step(af, bf, raw);
            }
            __syncthreads();

            // Fold this 128-K block: one x scale per token (the lane's own column), one w
            // scale per feature tile (wave-uniform). Resets raw for the next block.
            const float xsc = x_scales[(tt * 16u + (lane & 15u)) * (k_steps >> 3) + (kt >> 3)];
            const float s = ws * xsc;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                out_acc[j] = fmaf(raw[j], s, out_acc[j]);
            }
        }

        // Epilogue: lane l stores D[(lane>>4)*8 + j][lane&15] — eight consecutive feature
        // rows of one token. Feature-major plane: eight T_pad-strided f32 stores.
        float* out_base = out + static_cast<uint64_t>(ft) * 16u * tpad + tt * 16u + (lane & 15u);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            out_base[(static_cast<uint64_t>((lane >> 4) * 8u + j)) * tpad] = out_acc[j];
        }
    }
}

// ---- 2. 64-CU tiled MoE gate_up: 4-bit trellis decode -> i8 WMMA -> SiLU * mul -------------
//
// Operand planes:
//   x_i8       [T, k_dim]                 i8 activations (A operand, row-broadcast)
//   x_scales   [T, k_dim / 128]           per-128-K activation scales
//   trellis    per-expert device stream   Wave 18: one expert's stream is
//            [2 * inter * k/8 u32 words][2 * inter f32 row scales] back-to-back
//            (packed u4 words; gate rows first, then up rows; the inert
//            trailing trellis planes are dropped at upload). The kernel
//            strides exp_id * 2*inter*(k/8 + 1) words for BOTH planes.
//   row_scales expert-0 scale-table base  (ferrite-weights binds the family base's
//            scale table; per-expert scales ride the same placement stride)
//   slot_exp_ids [T], slot_tok_ids [T]    gathered per-slot expert / token indices
//   out_i8     [T, inter]                 SiLU(gate) * up quantized to int8
//   out_scales [T, inter / 128]           per-128-column output scales
//
// Requires k_dim >= 256, k_dim % 128 == 0 and inter_dim % 64 == 0. Each 128-code block
// seeds from the word BEFORE the block (the row's last word for block 0):
// seed = (P >> 16) & 0xFFF0, so feeding the block's first code completes the wrapping
// window == state_{e-3} (tail-biting, mod k_dim). Within a block the shift state carries
// across words and K steps; the gate and up decode passes carry `#pragma unroll 1` so
// only one live shift-register + WMMA set exists at a time (rocm-kernel-workflow's
// sequential-pass technique keeps the register live set minimal).
//
// Lane layout (Wave 11 Slice A — 64-CU tiling): grid (inter_dim / 64, T, 1), block 128 =
// four Wave32 warps. Each workgroup owns ONE (slot, 64-column) tile, so at T = 1 with
// inter_dim = 512 the grid is (8, 8, 1) = 64 workgroups = 100% of the R9700's 64 CUs.
// Each wave owns 16 of the tile's columns: col = blockIdx.x * 64 + wave * 16 + (lane & 15).
// Lane l decodes weight row col (gate rows sit first, up rows inter_dim later, so one row
// offset serves both planes) and K half h = l >> 4 owns the K window h*8 .. h*8+7 of every
// 16-code step: half 0 decodes word w0 (K 0..7, seeded from the preceding word, wrapping
// to the row's last word at ks = 0), half 1 decodes word w1 (always seeded from w0) — both
// lane halves stay bit-exact with the CPU decoder and no shift state lives across K steps.
//
// The A operand is the slot's activation broadcast across all 16 M rows, so every
// accumulator column holds the same dot product in all M rows: with the lane map
// (acc slot j = D[(l>>4)*8 + j][l&15]), acc[0] on lane l < 16 IS the exact dot product
// for column col. One float accumulator per plane per lane replaces the 8-slot vectors
// (the ferrite_wmma_moe_down.hip row-broadcast trick — it drops 14 live VGPRs). The i32 WMMA
// accumulator covers one 128-K group; group boundaries fold raw[0] into the f32
// accumulators with the group's activation scale. The epilogue applies the per-row weight
// scale, fuses SiLU * mul, reduces the block's 64-column amax through LDS, quantizes to
// int8, and writes one scale per 128-column half-group (the even block of each pair owns
// the scale slot — strictly in bounds for out_scales[n_slots, inter_dim / 128]).
extern "C" __global__ __launch_bounds__(128)
void ferrite_wmma_moe_trellis_u4_i8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ trellis,
    const float* __restrict__ row_scales,
    const int32_t* __restrict__ slot_exp_ids,
    const int32_t* __restrict__ slot_tok_ids,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t k_dim,
    uint32_t inter_dim
) {
    const uint32_t slot = ferrite_block_y();               // 0..T-1, one slot per block
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;         // 0..3
    const uint32_t h = lane >> 4;                   // K half: 8 of the 16 K per WMMA step

    // This wave's 16 output columns inside the block's 64-column tile.
    const uint32_t col = blockIdx.x * 64u + wave * 16u + (lane & 15u);
    if (col >= inter_dim) return;                   // inter_dim % 64 == 0: never trips

    // Wave 21 belt: clamp the expert id to 0..255 (1-cycle bitwise AND,
    // 0 extra VGPRs). A NaN router logit can otherwise leak -8/garbage into
    // the expert stride and fault the trellis read.
    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const uint32_t tok_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_tok_ids[slot]));

    const uint32_t words_per_row = k_dim >> 3;
    const uint32_t n_ksteps = k_dim >> 4;
    // Wave 18: one expert's device stream is [codes][row_scales] back-to-back
    // (the inert trailing trellis planes are dropped at upload), so expert E
    // sits at E * 2*inter*(words_per_row + 1) u32 words from the family base
    // for BOTH planes: the packed codes AND the f32 scale table share the
    // placement stride (the 2*inter scale floats are exactly 2*inter words).
    // The plan places each layer's 256 gate_up experts back-to-back with
    // exactly device_bytes stride (ferrite-weights Wave 18 Slice B); the old
    // codes-only stride misaddressed every expert except 0.
    const uint64_t exp_stride = static_cast<uint64_t>(2u * inter_dim) * (words_per_row + 1u);
    const uint32_t* w_base = trellis + exp_id * exp_stride;
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok_id) * k_dim;
    const float* xs_row = x_scales + static_cast<uint64_t>(tok_id) * (k_dim >> 7);

    // This lane's weight row: gate row col, up row inter_dim later.
    const uint32_t row_g = col * words_per_row;
    const uint32_t row_u = row_g + inter_dim * words_per_row;
    const float* rs_g = row_scales
        + static_cast<uint64_t>(exp_id) * (2u * inter_dim) * (words_per_row + 1u) + col;
    const float* rs_u = rs_g + inter_dim;

    // A is row-broadcast: every accumulator column holds the same dot product in all
    // 16 M rows, so acc[0] on lane l < 16 IS the exact dot for column col — one float
    // accumulator per plane per lane (the ferrite_wmma_moe_down.hip row-broadcast trick).
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    // Raw i32 WMMA accumulators, one per plane (8 steps = one 128-K group each).
    ferrite_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
    ferrite_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t ks = 0; ks < n_ksteps; ++ks) {
        // A operand: the slot's activation broadcast across all 16 M rows. Lane half h
        // loads K bytes h*8 .. h*8+7 of the 16-K step (half 0: bytes 0..7, half 1:
        // bytes 8..15); every wave and lane half loads the same 8 bytes.
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(x_row + ks * 16u + h * 8u);
        const uint32_t widx = ks << 1;

        // Sequential gate/up passes: one live shift-register + WMMA set at a time.
        #pragma unroll 1
        for (uint32_t plane = 0; plane < 2u; ++plane) {
            const uint32_t rowo = plane == 0u ? row_g : row_u;
            const uint32_t* wrow = w_base + rowo;

            // Tail-biting 64-bit sliding window: element k's 16-bit trellis state starts
            // at bit k * 4 (wrapping mod k_dim * 4). Loading w_curr = wrow[wi] and
            // w_next = wrow[(wi + 1) % words_per_row] yields state_{k+n} = (win >> (n*4))
            // & 0xFFFF, aligned 1:1 with x_row[ks*16 + h*8 + n] and xs_row[ks >> 3].
            const uint32_t wi = widx + h;
            const uint32_t w_curr = wrow[wi];
            const uint32_t w_next = wrow[(wi + 1u == words_per_row) ? 0u : (wi + 1u)];
            const uint64_t win = static_cast<uint64_t>(w_curr)
                               | (static_cast<uint64_t>(w_next) << 32);

            // Decode the lane's 8 codes into the B-fragment bytes: q in [-126, 126] fits
            // one signed byte; the ext_vector's two ints carry four bytes each,
            // little-endian (element j of B[k][n] = byte j of the fragment).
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

            // One WMMA step into the plane's raw i32 accumulator. |sum| over one group
            // <= 128 * 127 * 127 < 2^24, exact in the f32 fold below.
            if (plane == 0u) {
                raw_g = ferrite_wmma_i8_step(a_frag, b, raw_g);
            } else {
                raw_u = ferrite_wmma_i8_step(a_frag, b, raw_u);
            }

            // 128-K group boundary: fold raw[0] (the row-broadcast exact dot for column
            // col) into the f32 accumulator with this group's activation scale and the
            // row's weight scale, then reset.
            if ((ks & 7u) == 7u) {
                const float xsc = xs_row[ks >> 3];
                if (plane == 0u) {
                    acc_g = fmaf(static_cast<float>(raw_g[0]), xsc * rs_g[0], acc_g);
                    raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
                } else {
                    acc_u = fmaf(static_cast<float>(raw_u[0]), xsc * rs_u[0], acc_u);
                    raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
    }

    // Epilogue: SiLU(gate) * up for this lane's column, then int8 quantization. A is
    // row-broadcast, so acc_g / acc_u on lane l < 16 ARE the exact gate / up dot products
    // for column col (the l >= 16 half holds duplicates and never writes).
    __shared__ float s_amx[4];   // per-wave amax over the wave's 16 columns

    float amax = 0.0f;
    float v = 0.0f;
    if (lane < 16u) {
        v = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
        amax = fabsf(v);
        amax = wave32_reduce_max(amax);   // closes over the wave's 16 column lanes
    }
    if (lane == 0u) s_amx[wave] = amax;
    __syncthreads();

    // The block's 64 columns span one 128-column quantization group: the even block of
    // each pair owns the group scale (strictly in bounds for out_scales[n_slots,
    // inter_dim / 128]).
    const float denom = fmaxf(fmaxf(fmaxf(s_amx[0], s_amx[1]), fmaxf(s_amx[2], s_amx[3])), 1e-12f);
    const float scale = denom / 127.0f;
    const float inv_s = 127.0f / denom;

    if (lane < 16u) {
        out_i8[static_cast<uint64_t>(slot) * inter_dim + col] =
            static_cast<int8_t>(__float2int_rn(v * inv_s));
    }
    if (lane == 0u && wave == 0u && (blockIdx.x & 1u) == 0u) {
        out_scales[static_cast<uint64_t>(slot) * (inter_dim >> 7) + (blockIdx.x >> 1)] = scale;
    }
}

// ---- 3. Wave 23B: EXACT TrellisU4 MoE gate_up — grid_tcq_decode semantics ------------------
//
// Same grid/geometry/epilogue as ferrite_wmma_moe_trellis_u4_i8 (kept intact for the existing
// tests), but the 16-bit trellis state follows the REAL container contract verified against
// the reference `lq::grid_tcq_decode` (libquant/lq_grid.cpp): the state of weight element
// (row r, column j) chains CODES DOWN THE COLUMN across rows r-3..r inside a tail-biting run
// of kTcqRows = 128 rows (the .rad trellis plane's block[0]), NOT along the row's k stream
// (the old kernel's per-row chain). The seed of a run's first rows wraps to the run's last
// rows. The stored i8 LUT plane equals the zero-LUT MAD hash of every state (verified 0/65536
// mismatches on the live container), so the compile-time FERRITE_TRELLIS_A/B constants decode it.
//
// Device planes (the parity binary uploads the container's per-expert planes back-to-back):
//   codes      [n_exp][2*inter][k_dim/2] u4 nibbles, low nibble first, row-major
//   row_scales [n_exp][2*inter] f32 (one scale a row; the .rad scale plane block=[1,0])
//   colf       [n_exp][k_dim/128] f32 (the .rad scale.col plane; 1.0 on every live expert,
//              still folded per 128-K block so any container value stays exact)
//   All three share ONE exp_stride_bytes (bytes per expert in the upload), so any repacked
//   expert stride works without a hardcoded constant. exp_id is clamped & 255u.
//
// Fold (ferrite serving order): per 128-K group, raw i32 WMMA dots fold with
// colf[kb] * x_scale; the row's f32 scale meets the sum once in the epilogue, then
// SiLU(gate) * up and the old kernel's i8 quantization epilogue, unchanged.
//
// Requires k_dim % 128 == 0, inter_dim % 128 == 0, k_dim >= 256. Zero-spill rules (ADR 0003):
// named scalars only, `#pragma unroll 1` on the plane pass, sequential gate/up passes.
//
// Wave 25B geometry: grid (inter_dim / 128, n_slots, 1), block 256 = eight Wave32
// waves. ONE workgroup owns ONE 128-column FWHT/scale group: col = blockIdx.x * 128 +
// wave * 16 + (lane & 15). The epilogue rotates mid through ferrite_fwht128_wave32 before
// the i8 quantize, because ffn_down_exps carry transform="fwht128" with the 1/128 fold
// baked into their stored scale: dot(rotated mid, rotated weight) == 128 * the logical
// dot, and the weight scale's fold cancels it. The old 64-column workgroup split each
// group across TWO blocks and quantized with half the group's amax.
//
// Wave 28A: block 512 = sixteen Wave32 waves. Wave pair (w, w + 8) owns the SAME
// 16 columns and splits the 128 K steps in half (w: ks 0..63, w+8: ks 64..127; each
// half stays inside whole 128-K scale groups, so every group's i32 WMMA fold is
// unchanged and bit-exact). The two half-accumulators combine through a 2 KiB LDS
// plane (s_acc) before the epilogue: acc = half_lo + half_hi, a pairwise reassociation
// of the old sequential 16-group f32 fold (within the 2e-2 parity tolerance; the CPU
// oracle folds in f64). The epilogue, FWHT rotation and quantize stay on wave w < 8
// exactly as in Wave 25B. Sixteen waves per workgroup double the latency-hiding
// depth on the same 32-block grid.
extern "C" __global__ __launch_bounds__(512)
void ferrite_moe_trellis_u4_gate_up_exact_i8(
    const int8_t* __restrict__ x_i8,          // [n_slots, k_dim] i8 activations
    const float* __restrict__ x_scales,       // [n_slots, k_dim / 128] per-128-K scales
    const uint8_t* __restrict__ codes,        // expert-strided u4 nibble planes
    const float* __restrict__ row_scales,     // expert-strided per-row f32 scales
    const float* __restrict__ colf,           // expert-strided per-128-K f32 factors
    const int32_t* __restrict__ slot_exp_ids, // [n_slots]
    const int32_t* __restrict__ slot_tok_ids, // [n_slots]
    int8_t* __restrict__ out_i8,              // [n_slots, inter_dim]
    float* __restrict__ out_scales,           // [n_slots, inter_dim / 128]
    uint32_t k_dim,
    uint32_t inter_dim,
    uint64_t exp_stride_bytes
) {
    const uint32_t slot = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t h = lane >> 4;               // K half: 8 of the 16 K per WMMA step
    // Wave 28A: wave pair (w, w+8) shares the 16 columns; the pair half
    // picks the K half (ks 0..63 vs 64..127).
    const uint32_t colw = wave & 7u;
    const uint32_t khalf = wave >> 3;
    const uint32_t col = blockIdx.x * 128u + colw * 16u + (lane & 15u);
    if (col >= inter_dim) return;               // inter_dim % 128 == 0: never trips

    const uint32_t exp_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_exp_ids[slot])) & 255u;
    const uint32_t tok_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot_tok_ids[slot]));

    const uint32_t n_ksteps = k_dim >> 4;
    const uint32_t n_groups = k_dim >> 7;
    // Wave 28A K split: this wave's K half (ks_lo..ks_hi). n_ksteps is a
    // multiple of 8 (128-K scale groups), so the split never cuts a group.
    const uint32_t ks_per = n_ksteps >> 1;
    const uint32_t ks_lo = khalf * ks_per;
    const uint32_t ks_hi = ks_lo + ks_per;
    // codes row stride in bytes: k_dim nibbles = k_dim/2 bytes, every row byte-aligned.
    const uint64_t code_row_bytes = static_cast<uint64_t>(k_dim) >> 1;
    const uint64_t exp_bytes = exp_stride_bytes;
    const uint8_t* w_codes = codes + static_cast<uint64_t>(exp_id) * exp_bytes;
    const float* rs_exp = row_scales + static_cast<uint64_t>(exp_id) * (static_cast<uint64_t>(exp_bytes) >> 2);
    const float* cf_exp = colf + static_cast<uint64_t>(exp_id) * (static_cast<uint64_t>(exp_bytes) >> 2);
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok_id) * k_dim;
    const float* xs_row = x_scales + static_cast<uint64_t>(tok_id) * n_groups;

    // Gate rows sit first, up rows inter_dim later (the .rad fused gate_up part order).
    const uint32_t row_g = col;
    const uint32_t row_u = col + inter_dim;
    const float rs_g = rs_exp[row_g];
    const float rs_u = rs_exp[row_u];

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    ferrite_i8v raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
    ferrite_i8v raw_u = {0, 0, 0, 0, 0, 0, 0, 0};

    constexpr uint32_t kTcqRows = 128u;         // the live gate_up trellis run length

    for (uint32_t ks = ks_lo; ks < ks_hi; ++ks) {
        const ferrite_i2v a_frag = *reinterpret_cast<const ferrite_i2v*>(x_row + ks * 16u + h * 8u);
        const uint32_t j0 = ks * 16u + h * 8u;  // first K column of this lane's 8-code window
        const uint32_t woff = j0 >> 3;          // word index of the 8 codes (8 codes per u32)

        #pragma unroll 1
        for (uint32_t plane = 0u; plane < 2u; ++plane) {
            const uint32_t row = plane == 0u ? row_g : row_u;
            // Tail-biting: rows run0..run0+2 wrap their predecessor codes to the run's
            // last rows (row % 128 < d reads run's row 128 - d).
            const uint64_t wr = row;
            const uint64_t w1 = (row % kTcqRows) >= 1u ? (wr - 1u) : (wr - 1u + kTcqRows);
            const uint64_t w2 = (row % kTcqRows) >= 2u ? (wr - 2u) : (wr - 2u + kTcqRows);
            const uint64_t w3 = (row % kTcqRows) >= 3u ? (wr - 3u) : (wr - 3u + kTcqRows);
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_codes + wr * code_row_bytes) + woff;
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_codes + w1 * code_row_bytes) + woff;
            const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w_codes + w2 * code_row_bytes) + woff;
            const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w_codes + w3 * code_row_bytes) + woff;
            const uint32_t W0 = p0[0];
            const uint32_t W1 = p1[0];
            const uint32_t W2 = p2[0];
            const uint32_t W3 = p3[0];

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

            if (plane == 0u) {
                raw_g = ferrite_wmma_i8_step(a_frag, b, raw_g);
            } else {
                raw_u = ferrite_wmma_i8_step(a_frag, b, raw_u);
            }

            // 128-K group boundary: fold raw[0] with the group's colf * activation scale;
            // the row scale meets the sums once in the epilogue. colf == nullptr uses
            // 1.0f (the live container's scale.col is all-ones, so the runtime passes
            // nullptr and saves the 385.5 MiB stride-matched companion plane).
            if ((ks & 7u) == 7u) {
                const uint32_t kb = ks >> 3;
                const float factor = (colf != nullptr ? cf_exp[kb] : 1.0f) * xs_row[kb];
                if (plane == 0u) {
                    acc_g = fmaf(static_cast<float>(raw_g[0]), factor, acc_g);
                    raw_g = {0, 0, 0, 0, 0, 0, 0, 0};
                } else {
                    acc_u = fmaf(static_cast<float>(raw_u[0]), factor, acc_u);
                    raw_u = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
    }

    // Epilogue (Wave 28A): combine the two K-half accumulators through
    // s_acc (half_lo + half_hi, the pairwise reassociation documented
    // above), then the row's f32 scale, SiLU(gate) * up, and the EXACT
    // per-128-column i8 quantize on waves w < 8. The whole 128-column
    // group lives in THIS workgroup (sixteen waves -> eight column waves
    // x two K halves), so the amax and the recorded scale cover the full
    // FWHT/scale group: s_mid collects every column wave's v, wave 0
    // rotates it with ferrite_fwht128_wave32 (the fwht_128_inplace twin, same
    // stage order), and one scale per group is written. ffn_down_exps'
    // transform="fwht128" scale fold (1/128) cancels the rotated-basis
    // 128 factor, so the down projection reads the logical mid.
    __shared__ float s_acc[512];   // [2 K-halves][128 columns][2 planes]
    __shared__ float s_mid[128];
    if (lane < 16u) {
        const uint32_t cidx = colw * 16u + lane;   // column inside the 128-group
        s_acc[(khalf * 128u + cidx) * 2u + 0u] = acc_g;
        s_acc[(khalf * 128u + cidx) * 2u + 1u] = acc_u;
    }
    __syncthreads();

    if (wave < 8u && lane < 16u) {
        const uint32_t cidx = colw * 16u + lane;
        const float acc_g2 = s_acc[cidx * 2u] + s_acc[(128u + cidx) * 2u];
        const float acc_u2 = s_acc[cidx * 2u + 1u] + s_acc[(128u + cidx) * 2u + 1u];
        const float gate = acc_g2 * rs_g;
        const float up = acc_u2 * rs_u;
        s_mid[cidx] = (gate / (1.0f + __expf(-gate))) * up;
    }
    __syncthreads();

    if (wave == 0u) {
        float v0 = s_mid[lane * 4u + 0u];
        float v1 = s_mid[lane * 4u + 1u];
        float v2 = s_mid[lane * 4u + 2u];
        float v3 = s_mid[lane * 4u + 3u];
        ferrite_fwht128_wave32(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave32_reduce_max(amax);   // the group's exact 128-element amax
        const float denom = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / denom;
        int8_t* out_row =
            out_i8 + static_cast<uint64_t>(slot) * inter_dim + blockIdx.x * 128u + lane * 4u;
        out_row[0] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
        out_row[1] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
        out_row[2] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
        out_row[3] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(slot) * (inter_dim >> 7) + blockIdx.x] =
                denom / 127.0f;
        }
    }
}
