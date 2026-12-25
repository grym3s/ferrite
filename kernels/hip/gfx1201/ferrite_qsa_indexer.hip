#include "ferrite_common.h"

// ============================================================================
// Wave 80 — Real Qwen4-35B-A3B QSA Block Indexer (zero-spill, Wave32 gfx1201).
//
// Implements the exact QSA sparse-attention page selector (docs/QSA.md):
//   1. `ferrite_qsa_index_qnorm_rope_bf16`: RMSNorm (`wadd=1.0`, `eps=1e-6`) +
//      partial NeoX RoPE (`rot=64`, hybrid table/on-the-fly) on the 4 indexer
//      query heads (`[T, 4, 128]`) sliced from `qk_bf16 [T, 640]`.
//   2. `ferrite_qsa_index_bkey_update_bf16`: streams `raw_k` (`qk_bf16[:, 512:640]`)
//      into the 4-slot tail ring `tail_k_bf16[4, 128]`; whenever `pos % 4 == 3`
//      completes page `b = pos / 4`, computes `pooled = bf16(mean(4 raw_k))`,
//      RMSNorm (`k_norm + 1.0`, `eps=1e-6`) + partial NeoX RoPE at `b * 4`, and
//      stores `blk_k_bf16[b, 128]`.
//   3. `ferrite_qsa_score_pages_bf16`: for every query row `t` and complete block
//      `b < n_complete`, computes
//        `score[t, b] = (sum_{h=0..3} max(0, q[t, h] . blk_k[b])) / sqrt(128)`.
//   4. `ferrite_qsa_select_top512`: exact 4-pass 8-bit radix top-K selector over
//      `score[t, 0..n_complete]` (1 KiB LDS, 0 spills), keeping top-511 complete
//      blocks + the current incomplete page `pos / 4` (or top-512 when
//      `pos % 4 == 3`, or all `total_pages` when `total_pages <= 512`).
// ============================================================================

namespace {

constexpr uint32_t kQsaIdxRopeRows = 4096u;
constexpr uint32_t kQsaIdxHeadDim  = 128u;
constexpr uint32_t kQsaIdxHeads    = 4u;
constexpr uint32_t kQsaIdxQkWidth  = 640u; // (4 Q heads + 1 K head) * 128
constexpr uint32_t kQsaIdxBudget   = 512u;

__device__ __forceinline__ void qsa_idx_rope_cs(
    uint32_t pair_idx, // 0..31
    uint32_t pos,
    const float* __restrict__ cos_plane,
    const float* __restrict__ sin_plane,
    float rope_theta,
    float& c_out,
    float& s_out
) {
    if (pos < kQsaIdxRopeRows) {
        const uint32_t off = pos * 32u + pair_idx;
        c_out = cos_plane[off];
        s_out = sin_plane[off];
    } else {
        const float exp_f = -static_cast<float>(2u * pair_idx) * (1.0f / 64.0f);
        const float inv_freq = exp2f(exp_f * __log2f(rope_theta));
        const float angle = static_cast<float>(pos) * inv_freq;
        __sincosf(angle, &s_out, &c_out);
    }
}

__device__ __forceinline__ void ferrite_qsa_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

} // namespace

// ----------------------------------------------------------------------------
// Kernel 0: Plain BF16 QSA indexer QK projection: `qk_bf16 = hc_x_bf16 @ qsa_qk^T`.
// Grid: (out_dim / 8, T, 1) = (80, T, 1), Block: 256 (8 Wave32 warps, 1 row/warp).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_qsa_qk_proj_bf16(
    const uint16_t* __restrict__ x_bf16,    // [T, 2048]
    const uint16_t* __restrict__ w_bf16,    // [640, 2048]
    uint16_t* __restrict__ out_bf16,        // [T, 640]
    uint32_t in_dim,
    uint32_t out_dim
) {
    const uint32_t tok = ferrite_block_y();
    const uint32_t wave = threadIdx.x >> 5; // 0..7
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    if (row >= out_dim) return;

    const uint16_t* x_row = x_bf16 + static_cast<uint64_t>(tok) * in_dim;
    const uint16_t* w_row = w_bf16 + static_cast<uint64_t>(row) * in_dim;

    float acc = 0.0f;
    for (uint32_t k = lane * 4u; k < in_dim; k += 128u) {
        const uint2 xv = *reinterpret_cast<const uint2*>(x_row + k);
        const uint2 wv = *reinterpret_cast<const uint2*>(w_row + k);
        acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), acc);
        acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16u)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16u)), acc);
        acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), acc);
        acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16u)),
                   ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16u)), acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) {
        out_bf16[static_cast<uint64_t>(tok) * out_dim + row] = ferrite_f32_to_bf16(acc);
    }
}

// ----------------------------------------------------------------------------
// Kernel 0B (Wave 81): BF16 WMMA 16x16x16 split-K=4 QSA indexer QK projection.
// Reads `w_bf16` [640, 2048] ONCE per 16-token tile instead of once per token
// (8x less DRAM traffic at T=8 decode; 16x less + MALL-hot at T=128/256 prefill).
// Grid: (ceil(out_dim / 16), ceil(T / 16), 1), Block: 128 (4 Wave32s).
// ----------------------------------------------------------------------------
typedef float ferrite_qsa_f32v __attribute__((ext_vector_type(8)));
typedef short ferrite_qsa_bf16v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ferrite_qsa_f32v ferrite_qsa_bf16_wmma(
    ferrite_qsa_bf16v a, ferrite_qsa_bf16v b, ferrite_qsa_f32v c
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_qsa_qk_proj_bf16_wmma(
    const uint16_t* __restrict__ x_bf16,    // [t_total, in_dim]
    const uint16_t* __restrict__ w_bf16,    // [out_dim, in_dim]
    uint16_t* __restrict__ out_bf16,        // [t_total, out_dim]
    uint32_t in_dim,                        // 2048 (multiple of 16)
    uint32_t out_dim,                       // 640 (multiple of 16)
    uint32_t t_total
) {
    const uint32_t n0 = blockIdx.x * 16u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    if (n0 >= out_dim || t0 >= t_total) return;

    const uint32_t t_cnt = min(16u, t_total - t0);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;         // 0..3 (K-split quarters)
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;           // 0 or 1 (8 BF16s per half)

    const uint32_t w_row_idx = min(n0 + c, out_dim - 1u);
    const uint32_t tok_idx = t0 + min(c, t_cnt - 1u);
    const uint16_t* w_row = w_bf16 + static_cast<uint64_t>(w_row_idx) * in_dim;
    const uint16_t* x_row = x_bf16 + static_cast<uint64_t>(tok_idx) * in_dim;

    const uint32_t k_steps = in_dim >> 4;
    const uint32_t k_per_wave = (k_steps + 3u) >> 2;
    const uint32_t ks_lo = wave * k_per_wave;
    const uint32_t ks_hi = min(ks_lo + k_per_wave, k_steps);

    ferrite_qsa_f32v acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (uint32_t ks = ks_lo; ks < ks_hi; ++ks) {
        const uint32_t k0 = ks * 16u + h * 8u;
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k0);
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0);
        const ferrite_qsa_bf16v af = *reinterpret_cast<const ferrite_qsa_bf16v*>(&wv);
        const ferrite_qsa_bf16v bf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv);
        acc = ferrite_qsa_bf16_wmma(af, bf, acc);
    }

    // Pad inner dim to 17 to eliminate 16-way LDS bank conflicts (4,352 B).
    __shared__ float sPart[4][16][17];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sPart[wave][c][h * 8u + j] = acc[j];
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t idx = tid + pass * 128u; // 0..255
        const uint32_t ti = idx >> 4;           // token 0..15
        const uint32_t ri = idx & 15u;          // out_row 0..15
        if (ti < t_cnt && n0 + ri < out_dim) {
            const float sum = sPart[0][ti][ri] + sPart[1][ti][ri]
                            + sPart[2][ti][ri] + sPart[3][ti][ri];
            out_bf16[static_cast<uint64_t>(t0 + ti) * out_dim + (n0 + ri)] =
                ferrite_f32_to_bf16(sum);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 0C (Wave 84): Double-buffered LDS BF16 WMMA QSA indexer QK projection
// (`T_TILE=64`, `N_TILE=32`, `K_TILE=32`).
// 4 Wave32s cover 32 output cols (2 col-waves x 16 cols/wave) x 64 tokens
// (2 row-halves x 32 tokens/wave = 2 M-tiles/wave). `x_bf16` is staged ONCE
// per CTA through bank-conflict-free double-buffered LDS (`10 KiB`), while
// `w_bf16` and next-tile `x_bf16` loads overlap all 4 WMMAs per K-tile.
// Grid: (ceil(out_dim / 32), ceil(t_total / 64), 1), Block: 128.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void ferrite_w83_qsa_qk_proj_bf16_wmma_t64(
    const uint16_t* __restrict__ x_bf16,    // [t_total, in_dim]
    const uint16_t* __restrict__ w_bf16,    // [out_dim, in_dim]
    uint16_t* __restrict__ out_bf16,        // [t_total, out_dim]
    uint32_t in_dim,                        // 2048 (multiple of 16)
    uint32_t out_dim,                       // 640 (multiple of 16)
    uint32_t t_total
) {
    const uint32_t t0 = ferrite_block_y() * 64u;
    const uint32_t n_blk = blockIdx.x * 32u;
    if (t0 >= t_total || n_blk >= out_dim) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;         // 0..3
    const uint32_t wave_n = wave & 1u;      // 0..1 (16 output cols per wave)
    const uint32_t wave_m = wave >> 1;      // 0..1 (32 tokens = 2 M-tiles per wave)
    const uint32_t n0 = n_blk + wave_n * 16u;
    const uint32_t m_base = wave_m * 32u;

    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;           // 0 or 1 (8 BF16s per half)

    const uint32_t w_row_idx = min(n0 + c, out_dim - 1u);
    const uint16_t* w_row = w_bf16 + static_cast<uint64_t>(w_row_idx) * in_dim + h * 8u;

    // 128 threads load 64x32 BF16 (64x4 uint4s) in 2 coalesced passes of 32 rows.
    // LDS stride = 5 uint4s/row (40 BF16s) -> 0 bank conflicts on ds_load_b128.
    const uint32_t lx_col_u4 = tid & 3u;
    const uint32_t lx_k_off  = lx_col_u4 * 8u;
    const uint32_t lx_row0   = tid >> 2;    // 0..31
    const uint32_t lds_wr0   = lx_row0 * 5u + lx_col_u4;

    const uint16_t* x_ptr0 = x_bf16 + static_cast<uint64_t>(min(t0 +  0u + lx_row0, t_total - 1u)) * in_dim + lx_k_off;
    const uint16_t* x_ptr1 = x_bf16 + static_cast<uint64_t>(min(t0 + 32u + lx_row0, t_total - 1u)) * in_dim + lx_k_off;

    const uint32_t lds_rd_base = (m_base + c) * 5u + h;

    __shared__ uint4 s_x[2][320]; // 10 KiB BF16 (2 x 64 rows x 5 uint4s/row)

    ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t k_full = in_dim & ~31u;
    const uint32_t n_ktiles = k_full >> 5;

    if (n_ktiles > 0u) {
        uint4 lx0 = *reinterpret_cast<const uint4*>(x_ptr0);
        uint4 lx1 = *reinterpret_cast<const uint4*>(x_ptr1);
        uint4 w_cur0 = *reinterpret_cast<const uint4*>(w_row + 0u);
        uint4 w_cur1 = *reinterpret_cast<const uint4*>(w_row + 16u);

        s_x[0][lds_wr0 +   0u] = lx0;
        s_x[0][lds_wr0 + 160u] = lx1;
        __syncthreads();

        uint32_t buf = 0u;
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t k_nxt = (kt + 1u) << 5;
            const bool has_next = (kt + 1u < n_ktiles);

            uint4 w_nxt0, w_nxt1;
            if (has_next) {
                w_nxt0 = *reinterpret_cast<const uint4*>(w_row + k_nxt +  0u);
                w_nxt1 = *reinterpret_cast<const uint4*>(w_row + k_nxt + 16u);
                lx0 = *reinterpret_cast<const uint4*>(x_ptr0 + k_nxt);
                lx1 = *reinterpret_cast<const uint4*>(x_ptr1 + k_nxt);
            }

            {
                const uint4 xv0 = s_x[buf][lds_rd_base +  0u];
                const uint4 xv1 = s_x[buf][lds_rd_base + 80u];
                const ferrite_qsa_bf16v af = *reinterpret_cast<const ferrite_qsa_bf16v*>(&w_cur0);
                acc0 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv0), acc0);
                acc1 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv1), acc1);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const uint4 xv0 = s_x[buf][lds_rd_base +  2u];
                const uint4 xv1 = s_x[buf][lds_rd_base + 82u];
                const ferrite_qsa_bf16v af = *reinterpret_cast<const ferrite_qsa_bf16v*>(&w_cur1);
                acc0 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv0), acc0);
                acc1 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv1), acc1);
            }

            if (has_next) {
                const uint32_t nxt_buf = buf ^ 1u;
                s_x[nxt_buf][lds_wr0 +   0u] = lx0;
                s_x[nxt_buf][lds_wr0 + 160u] = lx1;
                w_cur0 = w_nxt0;
                w_cur1 = w_nxt1;
                __syncthreads();
                buf = nxt_buf;
            }
        }
    }

    if (k_full < in_dim) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k_full);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<uint64_t>(min(t0 + m_base +  0u + c, t_total - 1u)) * in_dim + k_full + h * 8u);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<uint64_t>(min(t0 + m_base + 16u + c, t_total - 1u)) * in_dim + k_full + h * 8u);
        const ferrite_qsa_bf16v af = *reinterpret_cast<const ferrite_qsa_bf16v*>(&wv);
        acc0 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv0), acc0);
        acc1 = ferrite_qsa_bf16_wmma(af, *reinterpret_cast<const ferrite_qsa_bf16v*>(&xv1), acc1);
    }

    if (n0 >= out_dim) return;

    auto store_tile = [&](uint32_t m_off, const ferrite_qsa_f32v& acc) {
        const uint32_t ti = t0 + m_off + c;
        if (ti >= t_total) return;
        uint16_t* op = out_bf16 + static_cast<uint64_t>(ti) * out_dim + n0 + h * 8u;
        if ((out_dim & 7u) == 0u && n0 + 16u <= out_dim) {
            const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[0]))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[1])) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[2]))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[3])) << 16u);
            const uint32_t p2 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[4]))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[5])) << 16u);
            const uint32_t p3 = static_cast<uint32_t>(ferrite_f32_to_bf16(acc[6]))
                              | (static_cast<uint32_t>(ferrite_f32_to_bf16(acc[7])) << 16u);
            *reinterpret_cast<uint4*>(op) = make_uint4(p0, p1, p2, p3);
        } else {
            #pragma unroll 1
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (n0 + h * 8u + j < out_dim) {
                    op[j] = ferrite_f32_to_bf16(acc[j]);
                }
            }
        }
    };

    store_tile(m_base, acc0);
    store_tile(m_base + 16u, acc1);
}

// ----------------------------------------------------------------------------
// Kernel 1A: Indexer Q RMSNorm + partial NeoX RoPE (rot=64).
// Grid: (T, 4, 1), Block: 32 (1 Wave32 per (tok, head); 4 dims per lane).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void ferrite_qsa_index_qnorm_rope_bf16(
    const uint16_t* __restrict__ qk_bf16,      // [T, 640]
    const uint16_t* __restrict__ q_norm_bf16,  // [128]
    const float* __restrict__ rope_cos,        // [4096, 32]
    const float* __restrict__ rope_sin,        // [4096, 32]
    const uint32_t* __restrict__ positions,    // [T]
    uint16_t* __restrict__ q_out_bf16,         // [T, 4, 128]
    float rope_theta,
    float eps
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t head = ferrite_block_y();
    const uint32_t lane = threadIdx.x; // 0..31, owns dims [lane*4 .. lane*4+3]
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);

    const uint64_t in_base = static_cast<uint64_t>(tok) * kQsaIdxQkWidth
                           + static_cast<uint64_t>(head) * kQsaIdxHeadDim
                           + lane * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(qk_bf16 + in_base);
    float x0 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    float x1 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
    float x2 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    float x3 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16u));

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss = wave32_reduce_sum(ss);
    const float scale = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const uint2 wn = *reinterpret_cast<const uint2*>(q_norm_bf16 + lane * 4u);
    const float w0 = 1.0f + ferrite_bf16_to_f32(static_cast<uint16_t>(wn.x & 0xFFFFu));
    const float w1 = 1.0f + ferrite_bf16_to_f32(static_cast<uint16_t>(wn.x >> 16u));
    const float w2 = 1.0f + ferrite_bf16_to_f32(static_cast<uint16_t>(wn.y & 0xFFFFu));
    const float w3 = 1.0f + ferrite_bf16_to_f32(static_cast<uint16_t>(wn.y >> 16u));

    // Exact bf16 round-trip after RMSNorm before RoPE (matches rad_qsa.h).
    x0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x0 * scale * w0));
    x1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x1 * scale * w1));
    x2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x2 * scale * w2));
    x3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(x3 * scale * w3));

    // Partial NeoX RoPE on dims 0..63: lanes 0..7 pair with lanes 8..15 (XOR 8).
    const float p0 = __shfl_xor(x0, 8, 32);
    const float p1 = __shfl_xor(x1, 8, 32);
    const float p2 = __shfl_xor(x2, 8, 32);
    const float p3 = __shfl_xor(x3, 8, 32);
    if (lane < 16u) {
        const uint32_t pair_base = (lane & 7u) * 4u;
        const bool is_hi = (lane >= 8u);
        float c0, s0, c1, s1, c2, s2, c3, s3;
        qsa_idx_rope_cs(pair_base + 0u, pos, rope_cos, rope_sin, rope_theta, c0, s0);
        qsa_idx_rope_cs(pair_base + 1u, pos, rope_cos, rope_sin, rope_theta, c1, s1);
        qsa_idx_rope_cs(pair_base + 2u, pos, rope_cos, rope_sin, rope_theta, c2, s2);
        qsa_idx_rope_cs(pair_base + 3u, pos, rope_cos, rope_sin, rope_theta, c3, s3);
        if (!is_hi) {
            x0 = x0 * c0 - p0 * s0;
            x1 = x1 * c1 - p1 * s1;
            x2 = x2 * c2 - p2 * s2;
            x3 = x3 * c3 - p3 * s3;
        } else {
            x0 = p0 * s0 + x0 * c0;
            x1 = p1 * s1 + x1 * c1;
            x2 = p2 * s2 + x2 * c2;
            x3 = p3 * s3 + x3 * c3;
        }
    }

    const uint64_t out_base = (static_cast<uint64_t>(tok) * kQsaIdxHeads + head) * kQsaIdxHeadDim
                            + lane * 4u;
    uint2 out_v;
    out_v.x = static_cast<uint32_t>(ferrite_f32_to_bf16(x0))
            | (static_cast<uint32_t>(ferrite_f32_to_bf16(x1)) << 16u);
    out_v.y = static_cast<uint32_t>(ferrite_f32_to_bf16(x2))
            | (static_cast<uint32_t>(ferrite_f32_to_bf16(x3)) << 16u);
    *reinterpret_cast<uint2*>(q_out_bf16 + out_base) = out_v;
}

// ----------------------------------------------------------------------------
// Kernel 1B: Stream raw_k into 16-slot tail ring + emit completed block keys.
// Grid: (1, 1, 1) (sequential) or (ceil(n_tokens / 4) + 1, 1, 1) (parallel),
// Block: 128 (1 thread per dim d = 0..127).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void qsa_emit_block_key(
    uint32_t d,
    uint32_t wave,
    uint32_t lane,
    uint32_t page,
    float k0,
    float k1,
    float k2,
    float k3,
    float w_gain,
    float eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    float rope_theta,
    float* s_wave_ss,
    float* s_norm,
    uint16_t* __restrict__ blk_k_bf16
) {
    // Mean in f32, rounded once to bf16 (docs/QSA.md).
    const float pooled = ferrite_bf16_to_f32(ferrite_f32_to_bf16(0.25f * (k0 + k1 + k2 + k3)));
    const float w_ss = wave32_reduce_sum(pooled * pooled);
    if (lane == 0u) s_wave_ss[wave] = w_ss;
    ferrite_qsa_lds_barrier();
    const float total_ss = s_wave_ss[0] + s_wave_ss[1] + s_wave_ss[2] + s_wave_ss[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
    const float normed = ferrite_bf16_to_f32(ferrite_f32_to_bf16(pooled * inv_rms * w_gain));
    s_norm[d] = normed;
    ferrite_qsa_lds_barrier();

    float out_val = normed;
    if (d < 64u) {
        const uint32_t pair = d & 31u;
        float c, s;
        qsa_idx_rope_cs(pair, page * 4u, rope_cos, rope_sin, rope_theta, c, s);
        if (d < 32u) {
            out_val = normed * c - s_norm[d + 32u] * s;
        } else {
            out_val = s_norm[d - 32u] * s + normed * c;
        }
    }
    blk_k_bf16[static_cast<uint64_t>(page) * kQsaIdxHeadDim + d] =
        ferrite_f32_to_bf16(out_val);
    ferrite_qsa_lds_barrier();
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_qsa_index_bkey_update_bf16(
    const uint16_t* __restrict__ qk_bf16,      // [T, 640] (raw_k at +512)
    const uint16_t* __restrict__ k_norm_bf16,  // [128]
    const float* __restrict__ rope_cos,        // [4096, 32]
    const float* __restrict__ rope_sin,        // [4096, 32]
    const uint32_t* __restrict__ positions,    // [T]
    uint16_t* __restrict__ tail_k_bf16,        // [16, 128]
    uint16_t* __restrict__ blk_k_bf16,         // [n_pages, 128]
    uint32_t n_tokens,
    uint32_t max_pages,
    float rope_theta,
    float eps
) {
    const uint32_t d = threadIdx.x; // 0..127
    const uint32_t wave = d >> 5;   // 0..3
    const uint32_t lane = d & 31u;
    const float w_gain = 1.0f + ferrite_bf16_to_f32(k_norm_bf16[d]);

    __shared__ float s_wave_ss[4];
    __shared__ float s_norm[128];

    if (gridDim.x == 1u) {
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[t]);
            const uint32_t ring_slot = pos & 15u;
            const uint16_t rk = qk_bf16[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d];
            tail_k_bf16[ring_slot * kQsaIdxHeadDim + d] = rk;

            if ((pos & 3u) == 3u) {
                const uint32_t page = pos >> 2;
                if (page < max_pages) {
                    const uint32_t s0 = (pos - 3u) & 15u;
                    const uint32_t s1 = (pos - 2u) & 15u;
                    const uint32_t s2 = (pos - 1u) & 15u;
                    const float k0 = ferrite_bf16_to_f32(tail_k_bf16[s0 * kQsaIdxHeadDim + d]);
                    const float k1 = ferrite_bf16_to_f32(tail_k_bf16[s1 * kQsaIdxHeadDim + d]);
                    const float k2 = ferrite_bf16_to_f32(tail_k_bf16[s2 * kQsaIdxHeadDim + d]);
                    const float k3 = ferrite_bf16_to_f32(rk);
                    qsa_emit_block_key(
                        d, wave, lane, page, k0, k1, k2, k3, w_gain, eps,
                        rope_cos, rope_sin, rope_theta, s_wave_ss, s_norm, blk_k_bf16);
                }
            }
        }
        return;
    }

    const uint32_t b = blockIdx.x;
    const uint32_t t_start = b * 4u;
    if (t_start < n_tokens) {
        const uint32_t t_end = min(t_start + 4u, n_tokens);
        auto load_prev_k = [&](uint32_t t, uint32_t pos, uint32_t j) -> float {
            const uint32_t target_pos = pos - j;
            uint16_t raw;
            if (t >= j && __builtin_amdgcn_readfirstlane(positions[t - j]) == target_pos) {
                raw = qk_bf16[static_cast<uint64_t>(t - j) * kQsaIdxQkWidth + 512u + d];
            } else {
                raw = tail_k_bf16[(target_pos & 15u) * kQsaIdxHeadDim + d];
            }
            return ferrite_bf16_to_f32(raw);
        };
        for (uint32_t t = t_start; t < t_end; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[t]);
            if ((pos & 3u) == 3u) {
                const uint32_t page = pos >> 2;
                if (page < max_pages) {
                    const float k0 = load_prev_k(t, pos, 3u);
                    const float k1 = load_prev_k(t, pos, 2u);
                    const float k2 = load_prev_k(t, pos, 1u);
                    const float k3 = ferrite_bf16_to_f32(
                        qk_bf16[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d]);
                    qsa_emit_block_key(
                        d, wave, lane, page, k0, k1, k2, k3, w_gain, eps,
                        rope_cos, rope_sin, rope_theta, s_wave_ss, s_norm, blk_k_bf16);
                }
            }
        }
    }

    if (b == 0u && n_tokens > 0u) {
        const uint32_t k_tail = min(n_tokens, 16u);
        const uint32_t t0_tail = n_tokens - k_tail;
        for (uint32_t t = t0_tail; t < n_tokens; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[t]);
            tail_k_bf16[(pos & 15u) * kQsaIdxHeadDim + d] =
                qk_bf16[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d];
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Score every complete block key for each query row.
// Grid: (ceil(max_complete / 32), T, 1), Block: 256 (8 waves x 4 blocks/wave).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_qsa_score_pages_bf16(
    const uint16_t* __restrict__ q_bf16,      // [T, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [max_pages, 128]
    const uint32_t* __restrict__ positions,   // [T]
    float* __restrict__ scores_f32,           // [T, max_pages]
    uint32_t max_pages
) {
    const uint32_t tok = ferrite_block_y();
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t n_complete = (pos + 1u) >> 2;
    const uint32_t b0 = blockIdx.x * 32u;
    if (b0 >= n_complete) return;

    const uint32_t wave = threadIdx.x >> 5; // 0..7
    const uint32_t lane = threadIdx.x & 31u;
    const float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)

    // Load all 4 query heads (4 dims/lane -> 16 VGPRs).
    const uint64_t qb = static_cast<uint64_t>(tok) * 512u + lane * 4u;
    const uint2 q0v = *reinterpret_cast<const uint2*>(q_bf16 + qb + 0u);
    const uint2 q1v = *reinterpret_cast<const uint2*>(q_bf16 + qb + 128u);
    const uint2 q2v = *reinterpret_cast<const uint2*>(q_bf16 + qb + 256u);
    const uint2 q3v = *reinterpret_cast<const uint2*>(q_bf16 + qb + 384u);

    const float q00 = ferrite_bf16_to_f32(static_cast<uint16_t>(q0v.x & 0xFFFFu));
    const float q01 = ferrite_bf16_to_f32(static_cast<uint16_t>(q0v.x >> 16u));
    const float q02 = ferrite_bf16_to_f32(static_cast<uint16_t>(q0v.y & 0xFFFFu));
    const float q03 = ferrite_bf16_to_f32(static_cast<uint16_t>(q0v.y >> 16u));

    const float q10 = ferrite_bf16_to_f32(static_cast<uint16_t>(q1v.x & 0xFFFFu));
    const float q11 = ferrite_bf16_to_f32(static_cast<uint16_t>(q1v.x >> 16u));
    const float q12 = ferrite_bf16_to_f32(static_cast<uint16_t>(q1v.y & 0xFFFFu));
    const float q13 = ferrite_bf16_to_f32(static_cast<uint16_t>(q1v.y >> 16u));

    const float q20 = ferrite_bf16_to_f32(static_cast<uint16_t>(q2v.x & 0xFFFFu));
    const float q21 = ferrite_bf16_to_f32(static_cast<uint16_t>(q2v.x >> 16u));
    const float q22 = ferrite_bf16_to_f32(static_cast<uint16_t>(q2v.y & 0xFFFFu));
    const float q23 = ferrite_bf16_to_f32(static_cast<uint16_t>(q2v.y >> 16u));

    const float q30 = ferrite_bf16_to_f32(static_cast<uint16_t>(q3v.x & 0xFFFFu));
    const float q31 = ferrite_bf16_to_f32(static_cast<uint16_t>(q3v.x >> 16u));
    const float q32 = ferrite_bf16_to_f32(static_cast<uint16_t>(q3v.y & 0xFFFFu));
    const float q33 = ferrite_bf16_to_f32(static_cast<uint16_t>(q3v.y >> 16u));

    float* out_row = scores_f32 + static_cast<uint64_t>(tok) * max_pages;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b = b0 + wave * 4u + i;
        if (b >= n_complete) break;
        const uint2 kv = *reinterpret_cast<const uint2*>(
            blk_k_bf16 + static_cast<uint64_t>(b) * kQsaIdxHeadDim + lane * 4u);
        const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
        const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16u));
        const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
        const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16u));

        const float d0 = wave32_reduce_sum(q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3);
        const float d1 = wave32_reduce_sum(q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3);
        const float d2 = wave32_reduce_sum(q20 * k0 + q21 * k1 + q22 * k2 + q23 * k3);
        const float d3 = wave32_reduce_sum(q30 * k0 + q31 * k1 + q32 * k2 + q33 * k3);
        if (lane == 0u) {
            const float s = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f))
                          * inv_sqrt_d;
            out_row[b] = s;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2B (Wave 81): BF16 WMMA 16x16x16 matrix block scorer.
// Each Wave32 owns 16 query rows (`qf[4][8]` in registers) and `tpw` 16-block
// tiles of `blk_k_bf16`, reading each block key ONCE per 16 queries with zero
// LDS, zero barriers, zero lane reductions, and coalesced `float4` stores.
// Grid: (gx, ceil(t_total / 16), 1), Block: 128 (4 Wave32s).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void ferrite_qsa_score_pages_bf16_wmma(
    const uint16_t* __restrict__ q_bf16,      // [t_total, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [max_pages, 128]
    const uint32_t* __restrict__ positions,   // [t_total]
    float* __restrict__ scores_f32,           // [t_total, max_pages]
    uint32_t max_pages,
    uint32_t t_total,
    uint32_t tpw
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;   // 0..3
    const uint32_t col = lane & 15u;          // query index in 16-row tile (B axis)
    const uint32_t half = lane >> 4;          // 0 or 1 (8 blocks / 8 K dims per half)
    const uint32_t m0 = ferrite_block_y() * 16u;
    if (m0 >= t_total) return;

    const uint32_t wb0 = (blockIdx.x * 4u + wave) * tpw * 16u;
    const uint32_t row = m0 + col;
    const bool live = (row < t_total);
    uint32_t my_nc = live ? ((positions[row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    // Uniform wave upper bound on complete blocks across this 16-query tile.
    uint32_t tile_nc = my_nc;
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 16, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 8, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 4, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 2, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 1, 32));
    tile_nc = __builtin_amdgcn_readfirstlane(tile_nc);
    if (wb0 >= tile_nc) return;

    const uint32_t bend = min(wb0 + tpw * 16u, tile_nc);

    // Load 4 heads x 8 K-steps of query row `col` into registers ONCE.
    ferrite_qsa_bf16v qf[4][8];
    const uint32_t qr = live ? row : (t_total - 1u);
    const uint16_t* qp = q_bf16 + static_cast<uint64_t>(qr) * 512u + half * 8u;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 qv = *reinterpret_cast<const uint4*>(qp + h * 128u + ks * 16u);
            qf[h][ks] = *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv);
        }
    }

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t b = (b0 + col < tile_nc) ? (b0 + col) : (tile_nc - 1u);
        const uint16_t* kp = blk_k_bf16 + static_cast<uint64_t>(b) * 128u + half * 8u;

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = *reinterpret_cast<const uint4*>(kp + ks * 16u);
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            acc0 = ferrite_qsa_bf16_wmma(kf, qf[0][ks], acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, qf[1][ks], acc1);
            acc2 = ferrite_qsa_bf16_wmma(kf, qf[2][ks], acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, qf[3][ks], acc3);
        }

        if (live && b0 < my_nc) {
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = s * inv_sqrt_d;
            }
            float* op = scores_f32 + static_cast<uint64_t>(row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }
    }
}

namespace {

__device__ __forceinline__ uint32_t qsa_score_to_key(float sc) {
    return (sc > 0.0f) ? __float_as_uint(sc) : 0u;
}

__device__ __forceinline__ void qsa_find_bucket_2048(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_coarse,
    uint32_t rem_in,
    uint32_t& s_chosen,
    uint32_t& s_rem_out,
    uint32_t& s_chosen_cnt
) {
    uint32_t csum = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        csum += s_hist[tid * 8u + j];
    }
    s_coarse[tid] = csum;
    ferrite_qsa_lds_barrier();
    if (tid == 0u) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0u;
        for (int cg = 255; cg >= 0; --cg) {
            const uint32_t cc = s_coarse[cg];
            if (cc >= rem) {
                for (int j = 7; j >= 0; --j) {
                    const uint32_t b = static_cast<uint32_t>(cg * 8 + j);
                    const uint32_t c = s_hist[b];
                    if (c >= rem) {
                        chosen = b;
                        break;
                    }
                    rem -= c;
                }
                break;
            }
            rem -= cc;
        }
        s_chosen = chosen;
        s_rem_out = rem;
        s_chosen_cnt = s_hist[chosen];
    }
    ferrite_qsa_lds_barrier();
}

__device__ __forceinline__ void qsa_find_bucket_1024(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_coarse,
    uint32_t rem_in,
    uint32_t& s_chosen,
    uint32_t& s_rem_out
) {
    if (tid < 128u) {
        uint32_t csum = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            csum += s_hist[tid * 8u + j];
        }
        s_coarse[tid] = csum;
    }
    ferrite_qsa_lds_barrier();
    if (tid == 0u) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0u;
        for (int cg = 127; cg >= 0; --cg) {
            const uint32_t cc = s_coarse[cg];
            if (cc >= rem) {
                for (int j = 7; j >= 0; --j) {
                    const uint32_t b = static_cast<uint32_t>(cg * 8 + j);
                    const uint32_t c = s_hist[b];
                    if (c >= rem) {
                        chosen = b;
                        break;
                    }
                    rem -= c;
                }
                break;
            }
            rem -= cc;
        }
        s_chosen = chosen;
        s_rem_out = rem;
    }
    ferrite_qsa_lds_barrier();
}

// 9-stage 256-thread LDS bitonic sort of 512 uint32 page IDs into ascending order.
__device__ __forceinline__ void qsa_bitonic_sort_512(
    uint32_t tid,
    uint32_t* s_out
) {
    #pragma unroll 1
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        #pragma unroll 1
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t low_mask = j - 1u;
            const uint32_t i = ((tid & ~low_mask) << 1u) | (tid & low_mask);
            const uint32_t ixj = i | j;
            const bool dir = ((i & k) == 0u);
            const uint32_t a = s_out[i];
            const uint32_t b = s_out[ixj];
            if (dir ? (a > b) : (a < b)) {
                s_out[i] = b;
                s_out[ixj] = a;
            }
            ferrite_qsa_lds_barrier();
        }
    }
}

// Deterministic ascending-page-ID scan collecting `need_eq` elements with
// `qsa_score_to_key(row[b]) == thresh` from `[lo, hi)` into `s_out[out_base..]`.
__device__ __forceinline__ void qsa_ordered_eq_scan(
    uint32_t tid,
    const float* __restrict__ row,
    uint32_t lo,
    uint32_t hi,
    uint32_t thresh,
    uint32_t need_eq,
    uint32_t* s_out,
    uint32_t out_base,
    uint32_t* s_wcnt
) {
    uint32_t eq_written = 0u;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t b0 = lo; b0 < hi && eq_written < need_eq; b0 += 256u) {
        const uint32_t b = b0 + tid;
        const bool match = (b < hi) && (qsa_score_to_key(row[b]) == thresh);
        const uint32_t wmask = __builtin_amdgcn_ballot_w32(match);
        if (lane == 0u) s_wcnt[wave] = __popc(wmask);
        ferrite_qsa_lds_barrier();

        uint32_t w_off = 0u;
        uint32_t total_hits = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t c = s_wcnt[w];
            if (w < wave) w_off += c;
            total_hits += c;
        }
        if (match) {
            const uint32_t lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
            const uint32_t my_rank = w_off + __popc(wmask & lane_mask);
            if (eq_written + my_rank < need_eq) {
                s_out[out_base + eq_written + my_rank] = b;
            }
        }
        eq_written += total_hits;
        ferrite_qsa_lds_barrier();
    }
}

// Exact 3-pass radix on `~page_id` in LDS when `use_lds_refine` has more ties
// at `thresh` than `need_eq`: selects the `need_eq` smallest original page IDs.
__device__ __forceinline__ void qsa_select_smallest_ids_lds(
    uint32_t tid,
    uint32_t n_cand,
    uint32_t thresh,
    uint32_t need_eq,
    const uint32_t* s_cand_key,
    const uint32_t* s_cand_idx,
    uint32_t* s_hist,
    uint32_t* s_coarse,
    uint32_t& s_b1,
    uint32_t& s_rem1,
    uint32_t& s_c1,
    uint32_t& s_b2,
    uint32_t& s_rem2,
    uint32_t& s_b3,
    uint32_t& s_rem3,
    uint32_t& s_c3,
    uint32_t* s_out,
    uint32_t out_base,
    uint32_t& s_eq_count
) {
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    ferrite_qsa_lds_barrier();
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        if (s_cand_key[i] == thresh) {
            const uint32_t inv = ~s_cand_idx[i];
            atomicAdd(&s_hist[inv >> 21], 1u);
        }
    }
    ferrite_qsa_lds_barrier();
    qsa_find_bucket_2048(tid, s_hist, s_coarse, need_eq, s_b1, s_rem1, s_c1);
    const uint32_t b1 = s_b1;

    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    ferrite_qsa_lds_barrier();
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        if (s_cand_key[i] == thresh) {
            const uint32_t inv = ~s_cand_idx[i];
            if ((inv >> 21) == b1) {
                atomicAdd(&s_hist[(inv >> 11) & 0x3FFu], 1u);
            }
        }
    }
    ferrite_qsa_lds_barrier();
    qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem1, s_b2, s_rem2);
    const uint32_t b2 = s_b2;

    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    ferrite_qsa_lds_barrier();
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        if (s_cand_key[i] == thresh) {
            const uint32_t inv = ~s_cand_idx[i];
            if ((inv >> 21) == b1 && ((inv >> 11) & 0x3FFu) == b2) {
                atomicAdd(&s_hist[inv & 0x7FFu], 1u);
            }
        }
    }
    ferrite_qsa_lds_barrier();
    qsa_find_bucket_2048(tid, s_hist, s_coarse, s_rem2, s_b3, s_rem3, s_c3);
    const uint32_t inv_thresh = (b1 << 21) | (b2 << 11) | s_b3;

    if (tid == 0u) s_eq_count = 0u;
    ferrite_qsa_lds_barrier();
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        if (s_cand_key[i] == thresh) {
            const uint32_t pg = s_cand_idx[i];
            if ((~pg) >= inv_thresh) {
                const uint32_t off = atomicAdd(&s_eq_count, 1u);
                if (off < need_eq) {
                    s_out[out_base + off] = pg;
                }
            }
        }
    }
    ferrite_qsa_lds_barrier();
}

// Shared 2-pass 11-bit MSB radix + LDS candidate refinement selector over `row[lo..hi)`
// writing the exact top-`keep` page IDs (tie-broken by smaller page ID) into `s_out[0..keep-1]`.
__device__ __forceinline__ void qsa_select_top_k_slice(
    uint32_t tid,
    const float* __restrict__ row,
    uint32_t lo,
    uint32_t hi,
    uint32_t keep,
    bool vec4_stride_ok,
    uint32_t* s_out
) {
    const bool vec4_ok = vec4_stride_ok && ((lo & 3u) == 0u);
    const uint32_t vi_lo = vec4_ok ? (lo >> 2) : 0u;
    const uint32_t vi_hi = vec4_ok ? (hi >> 2) : 0u;
    const uint32_t tail_start = vec4_ok ? (vi_hi << 2) : lo;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[2048];
    __shared__ uint32_t s_cand_idx[2048];
    __shared__ uint32_t s_coarse[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_chosen1;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_c1_count;
    __shared__ uint32_t s_exact_zeros;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_cand_count;
    __shared__ uint32_t s_chosen2;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_chosen3;
    __shared__ uint32_t s_rem3;

    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    if (tid == 0u) {
        s_exact_zeros = 0u;
        s_gt_count = 0u;
        s_eq_count = 0u;
        s_cand_count = 0u;
    }
    ferrite_qsa_lds_barrier();

    uint32_t local_zeros = 0u;
    for (uint32_t vi = vi_lo + tid; vi < vi_hi; vi += 256u) {
        const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
        const uint32_t k0 = qsa_score_to_key(v.x);
        const uint32_t k1 = qsa_score_to_key(v.y);
        const uint32_t k2 = qsa_score_to_key(v.z);
        const uint32_t k3 = qsa_score_to_key(v.w);
        if (k0 == 0u) ++local_zeros; else atomicAdd(&s_hist[k0 >> 20], 1u);
        if (k1 == 0u) ++local_zeros; else atomicAdd(&s_hist[k1 >> 20], 1u);
        if (k2 == 0u) ++local_zeros; else atomicAdd(&s_hist[k2 >> 20], 1u);
        if (k3 == 0u) ++local_zeros; else atomicAdd(&s_hist[k3 >> 20], 1u);
    }
    for (uint32_t b = tail_start + tid; b < hi; b += 256u) {
        const uint32_t k = qsa_score_to_key(row[b]);
        if (k == 0u) ++local_zeros; else atomicAdd(&s_hist[k >> 20], 1u);
    }
    uint32_t wz = local_zeros;
    wz += __shfl_xor(wz, 16, 32);
    wz += __shfl_xor(wz, 8, 32);
    wz += __shfl_xor(wz, 4, 32);
    wz += __shfl_xor(wz, 2, 32);
    wz += __shfl_xor(wz, 1, 32);
    if ((tid & 31u) == 0u && wz > 0u) {
        atomicAdd(&s_hist[0], wz);
        atomicAdd(&s_exact_zeros, wz);
    }
    ferrite_qsa_lds_barrier();

    qsa_find_bucket_2048(tid, s_hist, s_coarse, keep, s_chosen1, s_rem1, s_c1_count);

    const uint32_t chosen1 = s_chosen1;
    const uint32_t rem1 = s_rem1;
    const uint32_t c1_count = s_c1_count;
    const uint32_t gt_base = keep - rem1;
    const bool all_exact_zero_c1 = (chosen1 == 0u) && (c1_count == s_exact_zeros);
    const bool use_lds_refine = (!all_exact_zero_c1) && (c1_count <= 2048u);

    if (!(all_exact_zero_c1 && gt_base == 0u)) {
        auto pass2_elem = [&](uint32_t b, float sc) {
            const uint32_t key = qsa_score_to_key(sc);
            const uint32_t bk = key >> 20;
            if (bk > chosen1) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) {
                    s_out[idx] = b;
                }
            } else if (bk == chosen1 && use_lds_refine) {
                const uint32_t ci = atomicAdd(&s_cand_count, 1u);
                if (ci < 2048u) {
                    s_cand_key[ci] = key;
                    s_cand_idx[ci] = b;
                }
            }
        };

        for (uint32_t vi = vi_lo + tid; vi < vi_hi; vi += 256u) {
            const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
            const uint32_t b0 = vi * 4u;
            pass2_elem(b0 + 0u, v.x);
            pass2_elem(b0 + 1u, v.y);
            pass2_elem(b0 + 2u, v.z);
            pass2_elem(b0 + 3u, v.w);
        }
        for (uint32_t b = tail_start + tid; b < hi; b += 256u) {
            pass2_elem(b, row[b]);
        }
        ferrite_qsa_lds_barrier();
    }

    if (all_exact_zero_c1) {
        if (rem1 > 0u) {
            qsa_ordered_eq_scan(tid, row, lo, hi, 0u, rem1, s_out, gt_base, s_wcnt);
        }
    } else if (use_lds_refine) {
        const uint32_t n_cand = min(s_cand_count, 2048u);
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            atomicAdd(&s_hist[(s_cand_key[i] >> 10) & 0x3FFu], 1u);
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) {
                    s_out[idx] = s_cand_idx[i];
                }
            } else if (k == thresh) {
                atomicAdd(&s_eq_count, 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        const uint32_t eq_total = s_eq_count;
        if (need_eq > 0u) {
            if (eq_total <= need_eq) {
                if (tid == 0u) s_eq_count = 0u;
                ferrite_qsa_lds_barrier();
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    if (s_cand_key[i] == thresh) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < need_eq) {
                            s_out[gt + off] = s_cand_idx[i];
                        }
                    }
                }
                ferrite_qsa_lds_barrier();
            } else {
                qsa_select_smallest_ids_lds(
                    tid, n_cand, thresh, need_eq, s_cand_key, s_cand_idx,
                    s_hist, s_coarse, s_chosen2, s_rem2, s_c1_count,
                    s_chosen3, s_rem3, s_chosen1, s_rem1, s_cand_count,
                    s_out, gt, s_eq_count
                );
            }
        }
    } else {
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t b = lo + tid; b < hi; b += 256u) {
            const uint32_t k = qsa_score_to_key(row[b]);
            if ((k >> 20) == chosen1) {
                atomicAdd(&s_hist[(k >> 10) & 0x3FFu], 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t b = lo + tid; b < hi; b += 256u) {
            const uint32_t k = qsa_score_to_key(row[b]);
            if ((k >> 20) == chosen1 && ((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for (uint32_t b = lo + tid; b < hi; b += 256u) {
            const uint32_t k = qsa_score_to_key(row[b]);
            if ((k >> 20) == chosen1 && k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) {
                    s_out[idx] = b;
                }
            }
        }
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        if (need_eq > 0u) {
            qsa_ordered_eq_scan(tid, row, lo, hi, thresh, need_eq, s_out, gt, s_wcnt);
        }
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Kernel 3 (Wave 81 + Wave 83): Exact 2-pass vectorized 11-bit MSB radix + LDS
// candidate refinement top-512 page selector with 9-stage LDS bitonic sort
// so `selected_pages[0..num_sel)` is ALWAYS emitted in strictly ascending
// page-ID order (tie-broken by smaller original page ID).
// Grid: (T, 1, 1), Block: 256.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_qsa_select_top512(
    const float* __restrict__ scores_f32,     // [T, max_pages]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ selected_pages,     // [T, 512]
    uint32_t* __restrict__ num_sel_pages,     // [T]
    uint32_t max_pages
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    const uint32_t n_complete = (pos + 1u) >> 2;
    int32_t* dst = selected_pages + static_cast<uint64_t>(tok) * kQsaIdxBudget;

    // Below the exactness bound (<= 512 pages): keep every page verbatim (ascending).
    if (total_pages <= kQsaIdxBudget) {
        for (uint32_t p = tid; p < total_pages; p += 256u) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) num_sel_pages[tok] = total_pages;
        return;
    }

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kQsaIdxBudget - 1u) : kQsaIdxBudget;
    const float* row = scores_f32 + static_cast<uint64_t>(tok) * max_pages;
    const bool vec4_ok = ((max_pages & 3u) == 0u);

    __shared__ uint32_t s_out[kQsaIdxBudget];
    qsa_select_top_k_slice(tid, row, 0u, n_complete, keep, vec4_ok, s_out);

    if (has_tail && tid == 0u) {
        s_out[keep] = pos >> 2;
    }
    ferrite_qsa_lds_barrier();

    qsa_bitonic_sort_512(tid, s_out);

    dst[tid] = static_cast<int32_t>(s_out[tid]);
    dst[tid + 256u] = static_cast<int32_t>(s_out[tid + 256u]);
    if (tid == 0u) num_sel_pages[tok] = kQsaIdxBudget;
}

namespace {

constexpr uint32_t kW84SelThreads = 1024u;
constexpr uint32_t kW84DsCache    = 8192u;

__device__ __forceinline__ uint32_t qsa_w84_wave_prefix_u32(uint32_t x, uint32_t lane) {
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
    return (lane >= 16u) ? (x + lo) : x;
}

__device__ __forceinline__ uint32_t qsa_w84_block_excl_scan(
    uint32_t v,
    uint32_t* s_ws,
    uint32_t& total
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t inc = qsa_w84_wave_prefix_u32(v, lane);
    if (lane == 31u) s_ws[wave] = inc;
    __syncthreads();
    if (wave == 0u) {
        const uint32_t w = s_ws[lane];
        const uint32_t wi = qsa_w84_wave_prefix_u32(w, lane);
        s_ws[lane] = wi - w;
        if (lane == 31u) s_ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = s_ws[wave] + inc - v;
    total = s_ws[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void qsa_w84_find_digit_2048(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_ws,
    uint32_t& s_need,
    uint32_t& s_digit
) {
    const uint32_t need = s_need;
    const uint32_t b0 = 2047u - (2u * tid);
    const uint32_t b1 = b0 - 1u;
    const uint32_t c0 = s_hist[b0];
    const uint32_t c1 = s_hist[b1];
    uint32_t total;
    const uint32_t above = qsa_w84_block_excl_scan(c0 + c1, s_ws, total);
    if (c0 && above < need && need <= above + c0) {
        s_digit = b0;
        s_need = need - above;
    } else if (c1 && above + c0 < need && need <= above + c0 + c1) {
        s_digit = b1;
        s_need = need - above - c0;
    }
    __syncthreads();
}

__device__ __forceinline__ void qsa_w84_find_digit_1024(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_ws,
    uint32_t& s_need,
    uint32_t& s_digit
) {
    const uint32_t need = s_need;
    const uint32_t b = 1023u - tid;
    const uint32_t c = s_hist[b];
    uint32_t total;
    const uint32_t above = qsa_w84_block_excl_scan(c, s_ws, total);
    if (c && above < need && need <= above + c) {
        s_digit = b;
        s_need = need - above;
    }
    __syncthreads();
}

} // namespace

// ----------------------------------------------------------------------------
// Kernel 3C (Wave 84): 1024-thread zero-bitonic-sort exact top-512 selector.
// Uses 3-pass (11, 10, 10 bit) radix select with per-thread run-length folding
// on LDS atomics, 32 KiB LDS key cache (`kW84DsCache = 8192`), and an
// index-order `ds_emit` block scan (`gt | (eq << 16)`) across 32 Wave32s so
// `selected_pages[0..num_sel)` is emitted directly in strictly ascending
// page-ID order (bit-exact vs `ferrite_qsa_select_top512`).
// Grid: (T, 1, 1), Block: 1024.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024, 1)
void ferrite_w84_qsa_select_top512_1024(
    const float* __restrict__ scores_f32,     // [T, max_pages]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ selected_pages,     // [T, 512]
    uint32_t* __restrict__ num_sel_pages,     // [T]
    uint32_t max_pages
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x; // 0..1023
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    const uint32_t n_complete = (pos + 1u) >> 2;
    int32_t* dst = selected_pages + static_cast<uint64_t>(tok) * kQsaIdxBudget;

    if (total_pages <= kQsaIdxBudget) {
        for (uint32_t p = tid; p < total_pages; p += kW84SelThreads) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) num_sel_pages[tok] = total_pages;
        return;
    }

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kQsaIdxBudget - 1u) : kQsaIdxBudget;
    const float* row = scores_f32 + static_cast<uint64_t>(tok) * max_pages;
    const bool vec4_ok = ((max_pages & 3u) == 0u);
    const uint32_t cache_n = min(n_complete, kW84DsCache);

    __shared__ alignas(16) uint32_t s_cache[kW84DsCache]; // 32 KiB
    __shared__ uint32_t s_hist[2048];         //  8 KiB
    __shared__ uint32_t s_ws[33];
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_digit;

    // Pass 1: 11-bit MSB histogram (bits 30..20 of shifted positive key `qsa_score_to_key + 1`).
    s_hist[tid] = 0u;
    s_hist[tid + 1024u] = 0u;
    if (tid == 0u) s_need = keep;
    __syncthreads();

    {
        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        auto fold_p1 = [&](uint32_t key) {
            const uint32_t d = key >> 20;
            if (d == cur) {
                ++cnt;
            } else {
                if (cnt) atomicAdd(&s_hist[cur], cnt);
                cur = d;
                cnt = 1u;
            }
        };

        if (vec4_ok) {
            const uint32_t vi_cache = cache_n >> 2;
            for (uint32_t vi = tid; vi < vi_cache; vi += kW84SelThreads) {
                const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                const uint32_t k0 = qsa_score_to_key(v.x) + 1u;
                const uint32_t k1 = qsa_score_to_key(v.y) + 1u;
                const uint32_t k2 = qsa_score_to_key(v.z) + 1u;
                const uint32_t k3 = qsa_score_to_key(v.w) + 1u;
                *reinterpret_cast<uint4*>(s_cache + vi * 4u) = make_uint4(k0, k1, k2, k3);
                fold_p1(k0);
                fold_p1(k1);
                fold_p1(k2);
                fold_p1(k3);
            }
            for (uint32_t i = vi_cache * 4u + tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
            if (n_complete > kW84DsCache) {
                const uint32_t vi_end = n_complete >> 2;
                for (uint32_t vi = (kW84DsCache >> 2) + tid; vi < vi_end; vi += kW84SelThreads) {
                    const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                    fold_p1(qsa_score_to_key(v.x) + 1u);
                    fold_p1(qsa_score_to_key(v.y) + 1u);
                    fold_p1(qsa_score_to_key(v.z) + 1u);
                    fold_p1(qsa_score_to_key(v.w) + 1u);
                }
                for (uint32_t i = vi_end * 4u + tid; i < n_complete; i += kW84SelThreads) {
                    fold_p1(qsa_score_to_key(row[i]) + 1u);
                }
            }
        } else {
            for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
            for (uint32_t i = cache_n + tid; i < n_complete; i += kW84SelThreads) {
                fold_p1(qsa_score_to_key(row[i]) + 1u);
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
    }
    __syncthreads();
    qsa_w84_find_digit_2048(tid, s_hist, s_ws, s_need, s_digit);
    uint32_t prefix = s_digit;

    // Pass 2 & Pass 3: 10-bit radix refinements (bits 19..10, then 9..0).
    #pragma unroll
    for (uint32_t pass = 1u; pass < 3u; ++pass) {
        const uint32_t shift = (pass == 1u) ? 10u : 0u;
        const uint32_t hi = shift + 10u;
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        auto fold_px = [&](uint32_t key) {
            if ((key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & 0x3FFu;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt) atomicAdd(&s_hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        };

        for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
            fold_px(s_cache[i]);
        }
        if (n_complete > kW84DsCache) {
            if (vec4_ok) {
                const uint32_t vi_end = n_complete >> 2;
                for (uint32_t vi = (kW84DsCache >> 2) + tid; vi < vi_end; vi += kW84SelThreads) {
                    const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                    fold_px(qsa_score_to_key(v.x) + 1u);
                    fold_px(qsa_score_to_key(v.y) + 1u);
                    fold_px(qsa_score_to_key(v.z) + 1u);
                    fold_px(qsa_score_to_key(v.w) + 1u);
                }
                for (uint32_t i = vi_end * 4u + tid; i < n_complete; i += kW84SelThreads) {
                    fold_px(qsa_score_to_key(row[i]) + 1u);
                }
            } else {
                for (uint32_t i = cache_n + tid; i < n_complete; i += kW84SelThreads) {
                    fold_px(qsa_score_to_key(row[i]) + 1u);
                }
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
        __syncthreads();
        qsa_w84_find_digit_1024(tid, s_hist, s_ws, s_need, s_digit);
        prefix = (prefix << 10) | s_digit;
    }

    // Index-order ds_emit: emits `keep` pages directly to `dst` in ascending order.
    const uint32_t thresh = prefix; // >= 1u
    const uint32_t need = s_need;
    uint32_t base_gt = 0u;
    uint32_t base_eq = 0u;
    for (uint32_t i0 = 0u; i0 < n_complete; i0 += kW84SelThreads) {
        const uint32_t i = i0 + tid;
        uint32_t key = 0u;
        if (i < n_complete) {
            key = (i0 < kW84DsCache) ? s_cache[i] : (qsa_score_to_key(row[i]) + 1u);
        }
        const uint32_t gt = (key > thresh) ? 1u : 0u;
        const uint32_t eq = (key == thresh) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = qsa_w84_block_excl_scan(gt | (eq << 16u), s_ws, tot);
        const uint32_t eq_rank = base_eq + (ex >> 16u);
        const bool take = (gt != 0u) || ((eq != 0u) && (eq_rank < need));
        const uint32_t out = base_gt + (ex & 0xFFFFu) + min(eq_rank, need);
        if (take) {
            dst[out] = static_cast<int32_t>(i);
        }
        base_gt += (tot & 0xFFFFu);
        base_eq += (tot >> 16u);
        if (base_gt + min(base_eq, need) >= keep) break;
    }

    if (has_tail && tid == 0u) {
        dst[keep] = static_cast<int32_t>(pos >> 2);
    }
    if (tid == 0u) {
        num_sel_pages[tok] = kQsaIdxBudget;
    }
}

// ----------------------------------------------------------------------------
// Kernel 3A (Wave 83): Split-block local top-512 over `[lo, hi)` slice of
// `0..n_complete` for low-T decode (`T <= 16`) at long context.
// Grid: (n_chunks, T, 1), Block: 256.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_qsa_select_top512_local(
    const float* __restrict__ scores_f32,     // [T, score_stride]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ chunk_ids,        // [T, n_chunks, 512]
    float* __restrict__ chunk_scores,         // [T, n_chunks, 512]
    uint32_t* __restrict__ chunk_counts,      // [T, n_chunks]
    uint32_t score_stride,
    uint32_t n_chunks
) {
    if (n_chunks == 0u) return;
    const uint32_t chunk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    if (chunk >= n_chunks) return;

    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t n_complete = (pos + 1u) >> 2;
    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kQsaIdxBudget - 1u) : kQsaIdxBudget;

    // Align chunk size up to a multiple of 4 so vec4 loads stay 16-byte aligned.
    const uint32_t per_chunk = (((n_complete + n_chunks - 1u) / n_chunks) + 3u) & ~3u;
    const uint32_t lo = min(chunk * per_chunk, n_complete);
    const uint32_t hi = min(lo + per_chunk, n_complete);
    const uint32_t cnt = hi - lo;

    const uint64_t chunk_slot = static_cast<uint64_t>(tok) * n_chunks + chunk;
    int32_t* dst_ids = chunk_ids + chunk_slot * kQsaIdxBudget;
    float* dst_scores = chunk_scores + chunk_slot * kQsaIdxBudget;
    const float* row = scores_f32 + static_cast<uint64_t>(tok) * score_stride;

    if (cnt <= keep) {
        for (uint32_t i = tid; i < cnt; i += 256u) {
            const uint32_t p = lo + i;
            dst_ids[i] = static_cast<int32_t>(p);
            dst_scores[i] = row[p];
        }
        if (tid == 0u) chunk_counts[chunk_slot] = cnt;
        return;
    }

    __shared__ uint32_t s_out[kQsaIdxBudget];
    qsa_select_top_k_slice(tid, row, lo, hi, keep, ((score_stride & 3u) == 0u), s_out);

    for (uint32_t i = tid; i < keep; i += 256u) {
        const uint32_t p = s_out[i];
        dst_ids[i] = static_cast<int32_t>(p);
        dst_scores[i] = row[p];
    }
    if (tid == 0u) chunk_counts[chunk_slot] = keep;
}

// ----------------------------------------------------------------------------
// Kernel 3B (Wave 83): Split-block merge across `n_chunks` local top-512 lists.
// Bit-exact vs sorted `ferrite_qsa_select_top512`, emitting strictly ascending
// `selected_pages[tok, 0..num_sel)`.
// Grid: (T, 1, 1), Block: 256.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_qsa_select_top512_merge(
    const int32_t* __restrict__ chunk_ids,    // [T, n_chunks, 512]
    const float* __restrict__ chunk_scores,   // [T, n_chunks, 512]
    const uint32_t* __restrict__ chunk_counts,// [T, n_chunks]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ selected_pages,     // [T, 512] (sorted ascending)
    uint32_t* __restrict__ num_sel_pages,     // [T]
    uint32_t n_chunks
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    int32_t* dst = selected_pages + static_cast<uint64_t>(tok) * kQsaIdxBudget;

    if (total_pages <= kQsaIdxBudget) {
        for (uint32_t p = tid; p < total_pages; p += 256u) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) num_sel_pages[tok] = total_pages;
        return;
    }

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kQsaIdxBudget - 1u) : kQsaIdxBudget;
    const uint64_t tok_chunk_base = static_cast<uint64_t>(tok) * n_chunks;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[2048];
    __shared__ uint32_t s_cand_idx[2048];
    __shared__ uint32_t s_out[kQsaIdxBudget];
    __shared__ uint32_t s_coarse[256];
    __shared__ uint32_t s_chosen1;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_c1_count;
    __shared__ uint32_t s_exact_zeros;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_cand_count;
    __shared__ uint32_t s_chosen2;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_chosen3;
    __shared__ uint32_t s_rem3;

    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    if (tid == 0u) {
        s_exact_zeros = 0u;
        s_gt_count = 0u;
        s_eq_count = 0u;
        s_cand_count = 0u;
    }
    ferrite_qsa_lds_barrier();

    // Helper: visit all valid candidates across all chunks for this token.
    auto for_each_cand = [&](auto&& fn) {
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint64_t slot = tok_chunk_base + c;
            const uint32_t cnt = min(__builtin_amdgcn_readfirstlane(chunk_counts[slot]), kQsaIdxBudget);
            const float* cs = chunk_scores + slot * kQsaIdxBudget;
            const int32_t* ci = chunk_ids + slot * kQsaIdxBudget;
            for (uint32_t i = tid; i < cnt; i += 256u) {
                fn(qsa_score_to_key(cs[i]), static_cast<uint32_t>(ci[i]));
            }
        }
    };

    // Pass 1: 11-bit MSB histogram across <= n_chunks * 512 candidates.
    uint32_t local_zeros = 0u;
    for_each_cand([&](uint32_t key, uint32_t /*pg*/) {
        if (key == 0u) ++local_zeros;
        else atomicAdd(&s_hist[key >> 20], 1u);
    });
    uint32_t wz = local_zeros;
    wz += __shfl_xor(wz, 16, 32);
    wz += __shfl_xor(wz, 8, 32);
    wz += __shfl_xor(wz, 4, 32);
    wz += __shfl_xor(wz, 2, 32);
    wz += __shfl_xor(wz, 1, 32);
    if ((tid & 31u) == 0u && wz > 0u) {
        atomicAdd(&s_hist[0], wz);
        atomicAdd(&s_exact_zeros, wz);
    }
    ferrite_qsa_lds_barrier();

    qsa_find_bucket_2048(tid, s_hist, s_coarse, keep, s_chosen1, s_rem1, s_c1_count);

    const uint32_t chosen1 = s_chosen1;
    const uint32_t rem1 = s_rem1;
    const uint32_t c1_count = s_c1_count;
    const uint32_t gt_base = keep - rem1;
    const bool all_exact_zero_c1 = (chosen1 == 0u) && (c1_count == s_exact_zeros);
    const bool use_lds_refine = (!all_exact_zero_c1) && (c1_count <= 2048u);

    if (!(all_exact_zero_c1 && gt_base == 0u)) {
        for_each_cand([&](uint32_t key, uint32_t pg) {
            const uint32_t bk = key >> 20;
            if (bk > chosen1) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) s_out[idx] = pg;
            } else if (bk == chosen1 && use_lds_refine) {
                const uint32_t ci = atomicAdd(&s_cand_count, 1u);
                if (ci < 2048u) {
                    s_cand_key[ci] = key;
                    s_cand_idx[ci] = pg;
                }
            }
        });
        ferrite_qsa_lds_barrier();
    }

    auto select_smallest_ids_global = [&](uint32_t thresh, uint32_t need_eq, uint32_t out_base) {
        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t key, uint32_t pg) {
            if (key == thresh) atomicAdd(&s_hist[(~pg) >> 21], 1u);
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_2048(tid, s_hist, s_coarse, need_eq, s_chosen2, s_rem2, s_c1_count);
        const uint32_t b1 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t key, uint32_t pg) {
            if (key == thresh) {
                const uint32_t inv = ~pg;
                if ((inv >> 21) == b1) atomicAdd(&s_hist[(inv >> 11) & 0x3FFu], 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);
        const uint32_t b2 = s_chosen3;

        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t key, uint32_t pg) {
            if (key == thresh) {
                const uint32_t inv = ~pg;
                if ((inv >> 21) == b1 && ((inv >> 11) & 0x3FFu) == b2) {
                    atomicAdd(&s_hist[inv & 0x7FFu], 1u);
                }
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_2048(tid, s_hist, s_coarse, s_rem3, s_chosen1, s_rem1, s_cand_count);
        const uint32_t inv_thresh = (b1 << 21) | (b2 << 11) | s_chosen1;

        if (tid == 0u) s_eq_count = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t key, uint32_t pg) {
            if (key == thresh && (~pg) >= inv_thresh) {
                const uint32_t off = atomicAdd(&s_eq_count, 1u);
                if (off < need_eq) s_out[out_base + off] = pg;
            }
        });
        ferrite_qsa_lds_barrier();
    };

    if (all_exact_zero_c1) {
        if (rem1 > 0u) {
            if (s_exact_zeros <= rem1) {
                for_each_cand([&](uint32_t key, uint32_t pg) {
                    if (key == 0u) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < rem1) s_out[gt_base + off] = pg;
                    }
                });
                ferrite_qsa_lds_barrier();
            } else {
                select_smallest_ids_global(0u, rem1, gt_base);
            }
        }
    } else if (use_lds_refine) {
        const uint32_t n_cand = min(s_cand_count, 2048u);
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            atomicAdd(&s_hist[(s_cand_key[i] >> 10) & 0x3FFu], 1u);
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) s_out[idx] = s_cand_idx[i];
            } else if (k == thresh) {
                atomicAdd(&s_eq_count, 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        const uint32_t eq_total = s_eq_count;
        if (need_eq > 0u) {
            if (eq_total <= need_eq) {
                if (tid == 0u) s_eq_count = 0u;
                ferrite_qsa_lds_barrier();
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    if (s_cand_key[i] == thresh) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < need_eq) s_out[gt + off] = s_cand_idx[i];
                    }
                }
                ferrite_qsa_lds_barrier();
            } else {
                qsa_select_smallest_ids_lds(
                    tid, n_cand, thresh, need_eq, s_cand_key, s_cand_idx,
                    s_hist, s_coarse, s_chosen2, s_rem2, s_c1_count,
                    s_chosen3, s_rem3, s_chosen1, s_rem1, s_cand_count,
                    s_out, gt, s_eq_count
                );
            }
        }
    } else {
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t k, uint32_t /*pg*/) {
            if ((k >> 20) == chosen1) atomicAdd(&s_hist[(k >> 10) & 0x3FFu], 1u);
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_cand([&](uint32_t k, uint32_t /*pg*/) {
            if ((k >> 20) == chosen1 && ((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for_each_cand([&](uint32_t k, uint32_t pg) {
            if ((k >> 20) == chosen1 && k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) s_out[idx] = pg;
            } else if (k == thresh) {
                atomicAdd(&s_eq_count, 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        const uint32_t eq_total = s_eq_count;
        if (need_eq > 0u) {
            if (eq_total <= need_eq) {
                if (tid == 0u) s_eq_count = 0u;
                ferrite_qsa_lds_barrier();
                for_each_cand([&](uint32_t k, uint32_t pg) {
                    if (k == thresh) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < need_eq) s_out[gt + off] = pg;
                    }
                });
                ferrite_qsa_lds_barrier();
            } else {
                select_smallest_ids_global(thresh, need_eq, gt);
            }
        }
    }

    if (has_tail && tid == 0u) {
        s_out[keep] = pos >> 2;
    }
    ferrite_qsa_lds_barrier();

    qsa_bitonic_sort_512(tid, s_out);

    dst[tid] = static_cast<int32_t>(s_out[tid]);
    dst[tid + 256u] = static_cast<int32_t>(s_out[tid + 256u]);
    if (tid == 0u) num_sel_pages[tok] = kQsaIdxBudget;
}

// ============================================================================
// Wave 92 — 180K–640K QSA Indexer Scaling Kernels (zero-spill, Wave32 gfx1201).
// ============================================================================

namespace {

constexpr uint32_t kW92SampRun  = 32u;
constexpr uint32_t kW92SampRuns = 64u;
constexpr uint32_t kW92SampN    = kW92SampRun * kW92SampRuns; // 2048
constexpr uint32_t kW92SampCap  = 3072u;

__device__ __forceinline__ uint32_t qsa_w92_cand_key(float sc, int32_t id) {
    if (id < 0) return 0u;
    return qsa_score_to_key(sc) + 1u;
}

// Exact 3-pass (11/10/10-bit) radix select on `cnt` keys in LDS (`keys[0..cnt-1]`),
// returning the `want`-th largest key and remaining tie count `out_need`.
__device__ __forceinline__ uint32_t qsa_w92_lds_kth_1024(
    uint32_t tid,
    const uint32_t* s_keys,
    uint32_t cnt,
    uint32_t want,
    uint32_t* s_hist,
    uint32_t* s_ws,
    uint32_t& s_need,
    uint32_t& s_digit,
    uint32_t& out_need
) {
    // Pass 1: 11-bit MSB (bits 30..20)
    s_hist[tid] = 0u;
    s_hist[tid + 1024u] = 0u;
    if (tid == 0u) s_need = want;
    __syncthreads();

    {
        uint32_t cur = ~0u;
        uint32_t rcnt = 0u;
        for (uint32_t i = tid; i < cnt; i += kW84SelThreads) {
            const uint32_t d = s_keys[i] >> 20;
            if (d == cur) {
                ++rcnt;
            } else {
                if (rcnt) atomicAdd(&s_hist[cur], rcnt);
                cur = d;
                rcnt = 1u;
            }
        }
        if (rcnt) atomicAdd(&s_hist[cur], rcnt);
    }
    __syncthreads();
    qsa_w84_find_digit_2048(tid, s_hist, s_ws, s_need, s_digit);
    uint32_t prefix = s_digit;

    // Pass 2 & Pass 3: 10-bit refinements (bits 19..10, then 9..0)
    #pragma unroll
    for (uint32_t pass = 1u; pass < 3u; ++pass) {
        const uint32_t shift = (pass == 1u) ? 10u : 0u;
        const uint32_t hi = shift + 10u;
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t cur = ~0u;
        uint32_t rcnt = 0u;
        for (uint32_t i = tid; i < cnt; i += kW84SelThreads) {
            const uint32_t k = s_keys[i];
            if ((k >> hi) == prefix) {
                const uint32_t d = (k >> shift) & 0x3FFu;
                if (d == cur) {
                    ++rcnt;
                } else {
                    if (rcnt) atomicAdd(&s_hist[cur], rcnt);
                    cur = d;
                    rcnt = 1u;
                }
            }
        }
        if (rcnt) atomicAdd(&s_hist[cur], rcnt);
        __syncthreads();
        qsa_w84_find_digit_1024(tid, s_hist, s_ws, s_need, s_digit);
        prefix = (prefix << 10) | s_digit;
    }

    out_need = s_need;
    return prefix;
}

} // namespace

// ----------------------------------------------------------------------------
// Kernel 4A (Wave 92): Chunked 1024-thread 100%-LDS top-512 selector.
// Grid: (n_chunks, T, 1), Block: 1024, where `n_chunks = max(ceil(n_complete / 8192), 8)`
// so `chunk_n <= 8192` ALWAYS fits in `s_cache[8192]`.
// 1 coalesced `float4` global pass loads `chunk_n` keys into `s_cache[8192]`
// while building Pass 1 11-bit histogram; Passes 2, 3, and `ds_emit` run 100%
// in LDS with zero extra global reads, padding unused slots up to 512 with
// `id = -1`, `score = -INFINITY`.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024, 1)
void ferrite_w92_qsa_select_chunk_top512(
    const float* __restrict__ scores_f32,     // [T, score_stride]
    uint32_t score_stride,
    const uint32_t* __restrict__ positions,   // [T]
    uint32_t seq_t,
    int32_t* __restrict__ chunk_ids,          // [T, n_chunks, 512]
    float* __restrict__ chunk_scores,         // [T, n_chunks, 512]
    uint32_t n_chunks,
    uint32_t n_keep
) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    if (tok >= seq_t || n_chunks == 0u || chunk >= n_chunks || n_keep == 0u) return;

    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t n_complete = (pos + 1u) >> 2;
    const uint32_t k_keep = min(n_keep, kQsaIdxBudget);

    // Align chunk size up to a multiple of 4; for n_chunks >= ceil(n_complete / 8192),
    // per_chunk <= 8192 is preserved because 8192 is already a multiple of 4.
    const uint32_t per_chunk = (((n_complete + n_chunks - 1u) / n_chunks) + 3u) & ~3u;
    const uint32_t lo = min(chunk * per_chunk, n_complete);
    const uint32_t hi = min(lo + per_chunk, n_complete);
    const uint32_t chunk_n = hi - lo;

    const uint64_t chunk_slot = static_cast<uint64_t>(tok) * n_chunks + chunk;
    int32_t* dst_ids = chunk_ids + chunk_slot * kQsaIdxBudget;
    float* dst_scores = chunk_scores + chunk_slot * kQsaIdxBudget;
    const float* row = scores_f32 + static_cast<uint64_t>(tok) * score_stride;

    if (chunk_n <= k_keep) {
        for (uint32_t i = tid; i < kQsaIdxBudget; i += kW84SelThreads) {
            if (i < chunk_n) {
                const uint32_t p = lo + i;
                dst_ids[i] = static_cast<int32_t>(p);
                dst_scores[i] = row[p];
            } else {
                dst_ids[i] = -1;
                dst_scores[i] = -INFINITY;
            }
        }
        return;
    }

    const uint32_t cache_n = min(chunk_n, kW84DsCache);
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row + lo) & 15u) == 0u);

    __shared__ alignas(16) uint32_t s_cache[kW84DsCache]; // 32 KiB
    __shared__ uint32_t s_hist[2048];                     //  8 KiB
    __shared__ uint32_t s_ws[33];
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_digit;

    // Pass 1: 1 coalesced float4 global pass -> s_cache + 11-bit MSB histogram.
    s_hist[tid] = 0u;
    s_hist[tid + 1024u] = 0u;
    if (tid == 0u) s_need = k_keep;
    __syncthreads();

    {
        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        auto fold_p1 = [&](uint32_t key) {
            const uint32_t d = key >> 20;
            if (d == cur) {
                ++cnt;
            } else {
                if (cnt) atomicAdd(&s_hist[cur], cnt);
                cur = d;
                cnt = 1u;
            }
        };

        if (vec4_ok) {
            const uint32_t vi_cache = cache_n >> 2;
            for (uint32_t vi = tid; vi < vi_cache; vi += kW84SelThreads) {
                const float4 v = *reinterpret_cast<const float4*>(row + lo + vi * 4u);
                const uint32_t k0 = qsa_score_to_key(v.x) + 1u;
                const uint32_t k1 = qsa_score_to_key(v.y) + 1u;
                const uint32_t k2 = qsa_score_to_key(v.z) + 1u;
                const uint32_t k3 = qsa_score_to_key(v.w) + 1u;
                *reinterpret_cast<uint4*>(s_cache + vi * 4u) = make_uint4(k0, k1, k2, k3);
                fold_p1(k0);
                fold_p1(k1);
                fold_p1(k2);
                fold_p1(k3);
            }
            for (uint32_t i = vi_cache * 4u + tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[lo + i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
        } else {
            for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[lo + i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
    }
    __syncthreads();
    qsa_w84_find_digit_2048(tid, s_hist, s_ws, s_need, s_digit);
    uint32_t prefix = s_digit;

    // Pass 2 & Pass 3: 100% in LDS (zero extra global reads).
    #pragma unroll
    for (uint32_t pass = 1u; pass < 3u; ++pass) {
        const uint32_t shift = (pass == 1u) ? 10u : 0u;
        const uint32_t hi = shift + 10u;
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
            const uint32_t key = s_cache[i];
            if ((key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & 0x3FFu;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt) atomicAdd(&s_hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
        __syncthreads();
        qsa_w84_find_digit_1024(tid, s_hist, s_ws, s_need, s_digit);
        prefix = (prefix << 10) | s_digit;
    }

    // Index-order ds_emit 100% from s_cache (tie-break: smaller page_id).
    const uint32_t thresh = prefix;
    const uint32_t need = s_need;
    uint32_t base_gt = 0u;
    uint32_t base_eq = 0u;
    for (uint32_t i0 = 0u; i0 < cache_n; i0 += kW84SelThreads) {
        const uint32_t i = i0 + tid;
        const uint32_t key = (i < cache_n) ? s_cache[i] : 0u;
        const uint32_t gt = (key > thresh) ? 1u : 0u;
        const uint32_t eq = (key == thresh) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = qsa_w84_block_excl_scan(gt | (eq << 16u), s_ws, tot);
        const uint32_t eq_rank = base_eq + (ex >> 16u);
        const bool take = (gt != 0u) || ((eq != 0u) && (eq_rank < need));
        const uint32_t out = base_gt + (ex & 0xFFFFu) + min(eq_rank, need);
        if (take) {
            dst_ids[out] = static_cast<int32_t>(lo + i);
            dst_scores[out] = (key > 1u) ? __uint_as_float(key - 1u) : 0.0f;
        }
        base_gt += (tot & 0xFFFFu);
        base_eq += (tot >> 16u);
        if (base_gt + min(base_eq, need) >= k_keep) break;
    }

    if (k_keep < kQsaIdxBudget) {
        for (uint32_t i = k_keep + tid; i < kQsaIdxBudget; i += kW84SelThreads) {
            dst_ids[i] = -1;
            dst_scores[i] = -INFINITY;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4B (Wave 92): Chunked top-512 merge (no chunk_counts buffer required;
// skips `-1` sentinels) with vectorized int4/float4 passes, LDS refinement,
// deterministic smaller-page-ID tie-breaking, and bitonic-sorted ascending
// output matching `ferrite_w84_qsa_select_top512_1024` 100% bit-identically.
// Grid: (T, 1, 1), Block: 256.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w92_qsa_select_merge_top512(
    const int32_t* __restrict__ chunk_ids,    // [T, n_chunks, 512]
    const float* __restrict__ chunk_scores,   // [T, n_chunks, 512]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ selected_pages,     // [T, 512]
    uint32_t* __restrict__ num_sel_pages,     // [T]
    uint32_t n_chunks,
    uint32_t n_keep
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (n_keep == 0u) return;

    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    const uint32_t budget = min(n_keep, kQsaIdxBudget);
    int32_t* dst = selected_pages + static_cast<uint64_t>(tok) * kQsaIdxBudget;

    if (total_pages <= budget) {
        for (uint32_t p = tid; p < total_pages; p += 256u) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) num_sel_pages[tok] = total_pages;
        return;
    }
    if (n_chunks == 0u) return;

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (budget - 1u) : budget;
    const uint64_t tok_slot_base = static_cast<uint64_t>(tok) * n_chunks * kQsaIdxBudget;
    const int32_t* c_ids = chunk_ids + tok_slot_base;
    const float* c_scs = chunk_scores + tok_slot_base;
    const uint32_t total_slots = n_chunks * kQsaIdxBudget;
    const bool vec4_ok = (((reinterpret_cast<uintptr_t>(c_ids) |
                            reinterpret_cast<uintptr_t>(c_scs)) & 15u) == 0u);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[2048];
    __shared__ uint32_t s_cand_idx[2048];
    __shared__ uint32_t s_out[kQsaIdxBudget];
    __shared__ uint32_t s_coarse[256];
    __shared__ uint32_t s_chosen1;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_c1_count;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_cand_count;
    __shared__ uint32_t s_chosen2;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_chosen3;
    __shared__ uint32_t s_rem3;

    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    if (tid == 0u) {
        s_gt_count = 0u;
        s_eq_count = 0u;
        s_cand_count = 0u;
    }
    ferrite_qsa_lds_barrier();

    auto for_each_slot = [&](auto&& fn) {
        if (vec4_ok) {
            const uint32_t vi_end = total_slots >> 2;
            for (uint32_t vi = tid; vi < vi_end; vi += 256u) {
                const int4 iv = *reinterpret_cast<const int4*>(c_ids + vi * 4u);
                const float4 fv = *reinterpret_cast<const float4*>(c_scs + vi * 4u);
                fn(qsa_w92_cand_key(fv.x, iv.x), static_cast<uint32_t>(iv.x));
                fn(qsa_w92_cand_key(fv.y, iv.y), static_cast<uint32_t>(iv.y));
                fn(qsa_w92_cand_key(fv.z, iv.z), static_cast<uint32_t>(iv.z));
                fn(qsa_w92_cand_key(fv.w, iv.w), static_cast<uint32_t>(iv.w));
            }
        } else {
            for (uint32_t i = tid; i < total_slots; i += 256u) {
                const int32_t id = c_ids[i];
                fn(qsa_w92_cand_key(c_scs[i], id), static_cast<uint32_t>(id));
            }
        }
    };

    // Pass 1: 11-bit MSB histogram across live entries (`key >= 1u`).
    {
        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        for_each_slot([&](uint32_t key, uint32_t /*pg*/) {
            if (key > 0u) {
                const uint32_t d = key >> 20;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt) atomicAdd(&s_hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        });
        if (cnt) atomicAdd(&s_hist[cur], cnt);
    }
    ferrite_qsa_lds_barrier();

    qsa_find_bucket_2048(tid, s_hist, s_coarse, keep, s_chosen1, s_rem1, s_c1_count);
    const uint32_t chosen1 = s_chosen1;
    const uint32_t rem1 = s_rem1;
    const uint32_t c1_count = s_c1_count;
    const bool use_lds_refine = (c1_count <= 2048u);

    for_each_slot([&](uint32_t key, uint32_t pg) {
        if (key == 0u) return;
        const uint32_t bk = key >> 20;
        if (bk > chosen1) {
            const uint32_t idx = atomicAdd(&s_gt_count, 1u);
            if (idx < keep) s_out[idx] = pg;
        } else if (bk == chosen1 && use_lds_refine) {
            const uint32_t ci = atomicAdd(&s_cand_count, 1u);
            if (ci < 2048u) {
                s_cand_key[ci] = key;
                s_cand_idx[ci] = pg;
            }
        }
    });
    ferrite_qsa_lds_barrier();

    auto select_smallest_ids_global = [&](uint32_t thresh, uint32_t need_eq, uint32_t out_base) {
        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t key, uint32_t pg) {
            if (key == thresh) atomicAdd(&s_hist[(~pg) >> 21], 1u);
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_2048(tid, s_hist, s_coarse, need_eq, s_chosen2, s_rem2, s_c1_count);
        const uint32_t b1 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t key, uint32_t pg) {
            if (key == thresh) {
                const uint32_t inv = ~pg;
                if ((inv >> 21) == b1) atomicAdd(&s_hist[(inv >> 11) & 0x3FFu], 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);
        const uint32_t b2 = s_chosen3;

        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t key, uint32_t pg) {
            if (key == thresh) {
                const uint32_t inv = ~pg;
                if ((inv >> 21) == b1 && ((inv >> 11) & 0x3FFu) == b2) {
                    atomicAdd(&s_hist[inv & 0x7FFu], 1u);
                }
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_2048(tid, s_hist, s_coarse, s_rem3, s_chosen1, s_rem1, s_cand_count);
        const uint32_t inv_thresh = (b1 << 21) | (b2 << 11) | s_chosen1;

        if (tid == 0u) s_eq_count = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t key, uint32_t pg) {
            if (key == thresh && (~pg) >= inv_thresh) {
                const uint32_t off = atomicAdd(&s_eq_count, 1u);
                if (off < need_eq) s_out[out_base + off] = pg;
            }
        });
        ferrite_qsa_lds_barrier();
    };

    if (use_lds_refine) {
        const uint32_t n_cand = min(s_cand_count, 2048u);
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            atomicAdd(&s_hist[(s_cand_key[i] >> 10) & 0x3FFu], 1u);
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const uint32_t k = s_cand_key[i];
            if (k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) s_out[idx] = s_cand_idx[i];
            } else if (k == thresh) {
                atomicAdd(&s_eq_count, 1u);
            }
        }
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        const uint32_t eq_total = s_eq_count;
        if (need_eq > 0u) {
            if (eq_total <= need_eq) {
                if (tid == 0u) s_eq_count = 0u;
                ferrite_qsa_lds_barrier();
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    if (s_cand_key[i] == thresh) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < need_eq) s_out[gt + off] = s_cand_idx[i];
                    }
                }
                ferrite_qsa_lds_barrier();
            } else {
                qsa_select_smallest_ids_lds(
                    tid, n_cand, thresh, need_eq, s_cand_key, s_cand_idx,
                    s_hist, s_coarse, s_chosen2, s_rem2, s_c1_count,
                    s_chosen3, s_rem3, s_chosen1, s_rem1, s_cand_count,
                    s_out, gt, s_eq_count
                );
            }
        }
    } else {
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t k, uint32_t /*pg*/) {
            if (k > 0u && (k >> 20) == chosen1) atomicAdd(&s_hist[(k >> 10) & 0x3FFu], 1u);
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, rem1, s_chosen2, s_rem2);
        const uint32_t chosen2 = s_chosen2;

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        ferrite_qsa_lds_barrier();
        for_each_slot([&](uint32_t k, uint32_t /*pg*/) {
            if (k > 0u && (k >> 20) == chosen1 && ((k >> 10) & 0x3FFu) == chosen2) {
                atomicAdd(&s_hist[k & 0x3FFu], 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        qsa_find_bucket_1024(tid, s_hist, s_coarse, s_rem2, s_chosen3, s_rem3);

        const uint32_t thresh = (chosen1 << 20) | (chosen2 << 10) | s_chosen3;
        for_each_slot([&](uint32_t k, uint32_t pg) {
            if (k > 0u && (k >> 20) == chosen1 && k > thresh) {
                const uint32_t idx = atomicAdd(&s_gt_count, 1u);
                if (idx < keep) s_out[idx] = pg;
            } else if (k == thresh) {
                atomicAdd(&s_eq_count, 1u);
            }
        });
        ferrite_qsa_lds_barrier();
        const uint32_t gt = s_gt_count;
        const uint32_t need_eq = (gt < keep) ? (keep - gt) : 0u;
        const uint32_t eq_total = s_eq_count;
        if (need_eq > 0u) {
            if (eq_total <= need_eq) {
                if (tid == 0u) s_eq_count = 0u;
                ferrite_qsa_lds_barrier();
                for_each_slot([&](uint32_t k, uint32_t pg) {
                    if (k == thresh) {
                        const uint32_t off = atomicAdd(&s_eq_count, 1u);
                        if (off < need_eq) s_out[gt + off] = pg;
                    }
                });
                ferrite_qsa_lds_barrier();
            } else {
                select_smallest_ids_global(thresh, need_eq, gt);
            }
        }
    }

    if (has_tail && tid == 0u) {
        s_out[keep] = pos >> 2;
    }
    if (budget < kQsaIdxBudget) {
        for (uint32_t i = budget + tid; i < kQsaIdxBudget; i += 256u) {
            s_out[i] = 0xFFFFFFFFu;
        }
    }
    ferrite_qsa_lds_barrier();

    qsa_bitonic_sort_512(tid, s_out);

    if (budget == kQsaIdxBudget) {
        dst[tid] = static_cast<int32_t>(s_out[tid]);
        dst[tid + 256u] = static_cast<int32_t>(s_out[tid + 256u]);
    } else {
        for (uint32_t i = tid; i < budget; i += 256u) {
            dst[i] = static_cast<int32_t>(s_out[i]);
        }
    }
    if (tid == 0u) num_sel_pages[tok] = budget;
}

// ----------------------------------------------------------------------------
// Kernel 4C (Wave 92): Wide-T (`T >= 24`, prefill) 1-pass sampled exact top-512
// selector (`grid = [T, 1, 1]`, `block = 1024`).
// Samples 2048 entries (64 evenly spaced runs x 32) -> lower bound `lo` ->
// ONE coalesced `float4` pass filtering `key >= lo` into `lkey[3072]` /
// `lblk[3072]` in ascending `page_id` order. When `keep <= cnt <= 3072`,
// finds exact threshold and emits in ascending `page_id` order in LDS.
// Otherwise seamlessly falls back inside the kernel to exact 11/10/10 radix.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024, 1)
void ferrite_w92_qsa_select_wide_sampled(
    const float* __restrict__ scores_f32,     // [T, max_pages]
    const uint32_t* __restrict__ positions,   // [T]
    int32_t* __restrict__ selected_pages,     // [T, 512]
    uint32_t* __restrict__ num_sel_pages,     // [T]
    uint32_t max_pages
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    const uint32_t n_complete = (pos + 1u) >> 2;
    int32_t* dst = selected_pages + static_cast<uint64_t>(tok) * kQsaIdxBudget;

    if (total_pages <= kQsaIdxBudget) {
        for (uint32_t p = tid; p < total_pages; p += kW84SelThreads) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) num_sel_pages[tok] = total_pages;
        return;
    }

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kQsaIdxBudget - 1u) : kQsaIdxBudget;
    const float* row = scores_f32 + static_cast<uint64_t>(tok) * max_pages;
    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    __shared__ alignas(16) uint32_t s_cache[kW84DsCache]; // 32 KiB (aliased as samp / lkey+lblk)
    __shared__ uint32_t s_hist[2048];                     //  8 KiB
    __shared__ uint32_t s_ws[33];
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_digit;

    if (n_complete > kW84DsCache) {
        // Step 1: Sample 2048 entries (64 evenly spaced runs x 32) into s_cache[0..2047].
        for (uint32_t i = tid; i < kW92SampN; i += kW84SelThreads) {
            const uint32_t r = i >> 5;
            const uint32_t j = i & 31u;
            const uint32_t b = static_cast<uint32_t>(
                (static_cast<uint64_t>(r) * (n_complete - kW92SampRun)) / (kW92SampRuns - 1u)) + j;
            s_cache[i] = qsa_score_to_key(row[b]) + 1u;
        }
        __syncthreads();

        uint32_t ms = static_cast<uint32_t>(
            (static_cast<uint64_t>(keep) * 2u * kW92SampN + n_complete - 1u) / n_complete) + 8u;
        if (ms > kW92SampN) ms = kW92SampN;

        uint32_t dummy_need;
        const uint32_t lo = qsa_w92_lds_kth_1024(
            tid, s_cache, kW92SampN, ms, s_hist, s_ws, s_need, s_digit, dummy_need);

        // If lo <= 1u, every live key (>= 1u) passes so cnt == n_complete > kW92SampCap;
        // jump directly to exact radix fallback without an extra filter pass.
        if (lo > 1u) {
            uint32_t* const lkey = s_cache;
            uint32_t* const lblk = s_cache + kW92SampCap;
            uint32_t cnt = 0u;

            for (uint32_t b0 = 0u; b0 < n_complete; b0 += kW84SelThreads * 4u) {
                const uint32_t bb = b0 + tid * 4u;
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                if (vec4_ok && bb + 4u <= n_complete) {
                    const float4 v = *reinterpret_cast<const float4*>(row + bb);
                    k0 = qsa_score_to_key(v.x) + 1u;
                    k1 = qsa_score_to_key(v.y) + 1u;
                    k2 = qsa_score_to_key(v.z) + 1u;
                    k3 = qsa_score_to_key(v.w) + 1u;
                } else {
                    if (bb + 0u < n_complete) k0 = qsa_score_to_key(row[bb + 0u]) + 1u;
                    if (bb + 1u < n_complete) k1 = qsa_score_to_key(row[bb + 1u]) + 1u;
                    if (bb + 2u < n_complete) k2 = qsa_score_to_key(row[bb + 2u]) + 1u;
                    if (bb + 3u < n_complete) k3 = qsa_score_to_key(row[bb + 3u]) + 1u;
                }
                const uint32_t m0 = (k0 >= lo) ? 1u : 0u;
                const uint32_t m1 = (k1 >= lo) ? 1u : 0u;
                const uint32_t m2 = (k2 >= lo) ? 1u : 0u;
                const uint32_t m3 = (k3 >= lo) ? 1u : 0u;
                const uint32_t mine = m0 + m1 + m2 + m3;
                uint32_t tot;
                const uint32_t before = qsa_w84_block_excl_scan(mine, s_ws, tot);
                if (cnt + tot > kW92SampCap) {
                    cnt += tot;
                    break;
                }
                uint32_t j = cnt + before;
                if (m0) { lkey[j] = k0; lblk[j] = bb + 0u; ++j; }
                if (m1) { lkey[j] = k1; lblk[j] = bb + 1u; ++j; }
                if (m2) { lkey[j] = k2; lblk[j] = bb + 2u; ++j; }
                if (m3) { lkey[j] = k3; lblk[j] = bb + 3u; ++j; }
                cnt += tot;
                __syncthreads();
            }

            if (cnt >= keep && cnt <= kW92SampCap) {
                uint32_t need;
                const uint32_t thresh = qsa_w92_lds_kth_1024(
                    tid, lkey, cnt, keep, s_hist, s_ws, s_need, s_digit, need);

                uint32_t base_gt = 0u;
                uint32_t base_eq = 0u;
                for (uint32_t i0 = 0u; i0 < cnt; i0 += kW84SelThreads) {
                    const uint32_t i = i0 + tid;
                    const uint32_t key = (i < cnt) ? lkey[i] : 0u;
                    const uint32_t gt = (key > thresh) ? 1u : 0u;
                    const uint32_t eq = (key == thresh) ? 1u : 0u;
                    uint32_t tot;
                    const uint32_t ex = qsa_w84_block_excl_scan(gt | (eq << 16u), s_ws, tot);
                    const uint32_t eq_rank = base_eq + (ex >> 16u);
                    const bool take = (gt != 0u) || ((eq != 0u) && (eq_rank < need));
                    const uint32_t out = base_gt + (ex & 0xFFFFu) + min(eq_rank, need);
                    if (take) {
                        dst[out] = static_cast<int32_t>(lblk[i]);
                    }
                    base_gt += (tot & 0xFFFFu);
                    base_eq += (tot >> 16u);
                    if (base_gt + min(base_eq, need) >= keep) break;
                }

                if (has_tail && tid == 0u) {
                    dst[keep] = static_cast<int32_t>(pos >> 2);
                }
                if (tid == 0u) {
                    num_sel_pages[tok] = kQsaIdxBudget;
                }
                return;
            }
            __syncthreads();
        }
    }

    // Exact 11/10/10 radix fallback (also handles n_complete <= 8192 in 100% LDS).
    const uint32_t cache_n = min(n_complete, kW84DsCache);
    s_hist[tid] = 0u;
    s_hist[tid + 1024u] = 0u;
    if (tid == 0u) s_need = keep;
    __syncthreads();

    {
        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        auto fold_p1 = [&](uint32_t key) {
            const uint32_t d = key >> 20;
            if (d == cur) {
                ++cnt;
            } else {
                if (cnt) atomicAdd(&s_hist[cur], cnt);
                cur = d;
                cnt = 1u;
            }
        };

        if (vec4_ok) {
            const uint32_t vi_cache = cache_n >> 2;
            for (uint32_t vi = tid; vi < vi_cache; vi += kW84SelThreads) {
                const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                const uint32_t k0 = qsa_score_to_key(v.x) + 1u;
                const uint32_t k1 = qsa_score_to_key(v.y) + 1u;
                const uint32_t k2 = qsa_score_to_key(v.z) + 1u;
                const uint32_t k3 = qsa_score_to_key(v.w) + 1u;
                *reinterpret_cast<uint4*>(s_cache + vi * 4u) = make_uint4(k0, k1, k2, k3);
                fold_p1(k0);
                fold_p1(k1);
                fold_p1(k2);
                fold_p1(k3);
            }
            for (uint32_t i = vi_cache * 4u + tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
            if (n_complete > kW84DsCache) {
                const uint32_t vi_end = n_complete >> 2;
                for (uint32_t vi = (kW84DsCache >> 2) + tid; vi < vi_end; vi += kW84SelThreads) {
                    const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                    fold_p1(qsa_score_to_key(v.x) + 1u);
                    fold_p1(qsa_score_to_key(v.y) + 1u);
                    fold_p1(qsa_score_to_key(v.z) + 1u);
                    fold_p1(qsa_score_to_key(v.w) + 1u);
                }
                for (uint32_t i = vi_end * 4u + tid; i < n_complete; i += kW84SelThreads) {
                    fold_p1(qsa_score_to_key(row[i]) + 1u);
                }
            }
        } else {
            for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
                const uint32_t key = qsa_score_to_key(row[i]) + 1u;
                s_cache[i] = key;
                fold_p1(key);
            }
            for (uint32_t i = cache_n + tid; i < n_complete; i += kW84SelThreads) {
                fold_p1(qsa_score_to_key(row[i]) + 1u);
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
    }
    __syncthreads();
    qsa_w84_find_digit_2048(tid, s_hist, s_ws, s_need, s_digit);
    uint32_t prefix = s_digit;

    #pragma unroll
    for (uint32_t pass = 1u; pass < 3u; ++pass) {
        const uint32_t shift = (pass == 1u) ? 10u : 0u;
        const uint32_t hi = shift + 10u;
        s_hist[tid] = 0u;
        __syncthreads();

        uint32_t cur = ~0u;
        uint32_t cnt = 0u;
        auto fold_px = [&](uint32_t key) {
            if ((key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & 0x3FFu;
                if (d == cur) {
                    ++cnt;
                } else {
                    if (cnt) atomicAdd(&s_hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        };

        for (uint32_t i = tid; i < cache_n; i += kW84SelThreads) {
            fold_px(s_cache[i]);
        }
        if (n_complete > kW84DsCache) {
            if (vec4_ok) {
                const uint32_t vi_end = n_complete >> 2;
                for (uint32_t vi = (kW84DsCache >> 2) + tid; vi < vi_end; vi += kW84SelThreads) {
                    const float4 v = *reinterpret_cast<const float4*>(row + vi * 4u);
                    fold_px(qsa_score_to_key(v.x) + 1u);
                    fold_px(qsa_score_to_key(v.y) + 1u);
                    fold_px(qsa_score_to_key(v.z) + 1u);
                    fold_px(qsa_score_to_key(v.w) + 1u);
                }
                for (uint32_t i = vi_end * 4u + tid; i < n_complete; i += kW84SelThreads) {
                    fold_px(qsa_score_to_key(row[i]) + 1u);
                }
            } else {
                for (uint32_t i = cache_n + tid; i < n_complete; i += kW84SelThreads) {
                    fold_px(qsa_score_to_key(row[i]) + 1u);
                }
            }
        }
        if (cnt) atomicAdd(&s_hist[cur], cnt);
        __syncthreads();
        qsa_w84_find_digit_1024(tid, s_hist, s_ws, s_need, s_digit);
        prefix = (prefix << 10) | s_digit;
    }

    const uint32_t thresh = prefix;
    const uint32_t need = s_need;
    uint32_t base_gt = 0u;
    uint32_t base_eq = 0u;
    for (uint32_t i0 = 0u; i0 < n_complete; i0 += kW84SelThreads) {
        const uint32_t i = i0 + tid;
        uint32_t key = 0u;
        if (i < n_complete) {
            key = (i0 < kW84DsCache) ? s_cache[i] : (qsa_score_to_key(row[i]) + 1u);
        }
        const uint32_t gt = (key > thresh) ? 1u : 0u;
        const uint32_t eq = (key == thresh) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = qsa_w84_block_excl_scan(gt | (eq << 16u), s_ws, tot);
        const uint32_t eq_rank = base_eq + (ex >> 16u);
        const bool take = (gt != 0u) || ((eq != 0u) && (eq_rank < need));
        const uint32_t out = base_gt + (ex & 0xFFFFu) + min(eq_rank, need);
        if (take) {
            dst[out] = static_cast<int32_t>(i);
        }
        base_gt += (tot & 0xFFFFu);
        base_eq += (tot >> 16u);
        if (base_gt + min(base_eq, need) >= keep) break;
    }

    if (has_tail && tid == 0u) {
        dst[keep] = static_cast<int32_t>(pos >> 2);
    }
    if (tid == 0u) {
        num_sel_pages[tok] = kQsaIdxBudget;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2C (Wave 92): Decode (`T <= 16`) low-VGPR BF16 WMMA scorer.
// Cooperatively stages all 4 heads of the `16 x 128` BF16 `Q` tile ONCE into
// `16 KiB` XOR-swizzled LDS (`s_q[4][16][16]`), dropping VGPRs from 192 to
// `<= 96` (2–3x wave occupancy to hide cold `blk_k` DRAM latency at 180K–640K).
// Grid: (gx, ceil(t_total / 16), 1), Block: 128 (4 Wave32s).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w92_qsa_score_pages_bf16_wmma_lds_q(
    const uint16_t* __restrict__ q_bf16,      // [t_total, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [max_pages, 128]
    const uint32_t* __restrict__ positions,   // [t_total]
    float* __restrict__ scores_f32,           // [t_total, max_pages]
    uint32_t max_pages,
    uint32_t t_total,
    uint32_t tpw
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..3
    const uint32_t col = lane & 15u;          // 0..15
    const uint32_t half = lane >> 4;          // 0..1
    const uint32_t m0 = ferrite_block_y() * 16u;
    if (m0 >= t_total) return;

    const uint32_t row = m0 + col;
    const bool live = (row < t_total);
    uint32_t my_nc = live ? ((positions[row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    uint32_t tile_nc = my_nc;
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 16, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 8, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 4, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 2, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 1, 32));
    tile_nc = __builtin_amdgcn_readfirstlane(tile_nc);

    const uint32_t cta_wb0 = (blockIdx.x * 4u) * tpw * 16u;
    if (cta_wb0 >= tile_nc) return;

    // 16 KiB XOR-swizzled LDS: 4 heads x 16 rows x 16 uint4s (128 BF16s).
    __shared__ alignas(16) uint4 s_q[4][16][16];
    {
        const uint32_t r0 = tid >> 4;         // 0..7
        const uint32_t c_u4 = tid & 15u;      // 0..15
        const uint32_t qr0 = min(m0 + r0, t_total - 1u);
        const uint32_t qr1 = min(m0 + r0 + 8u, t_total - 1u);
        const uint32_t sw0 = c_u4 ^ (r0 & 7u);
        const uint32_t sw1 = c_u4 ^ ((r0 + 8u) & 7u);
        const uint16_t* qp0 = q_bf16 + static_cast<uint64_t>(qr0) * 512u + c_u4 * 8u;
        const uint16_t* qp1 = q_bf16 + static_cast<uint64_t>(qr1) * 512u + c_u4 * 8u;
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            s_q[h][r0][sw0]      = *reinterpret_cast<const uint4*>(qp0 + h * 128u);
            s_q[h][r0 + 8u][sw1] = *reinterpret_cast<const uint4*>(qp1 + h * 128u);
        }
    }
    __syncthreads();

    const uint32_t wb0 = (blockIdx.x * 4u + wave) * tpw * 16u;
    if (wb0 >= tile_nc) return;
    const uint32_t bend = min(wb0 + tpw * 16u, tile_nc);

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);
    const uint32_t sw_col = col & 7u;

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t b = (b0 + col < tile_nc) ? (b0 + col) : (tile_nc - 1u);
        const uint16_t* kp = blk_k_bf16 + static_cast<uint64_t>(b) * 128u + half * 8u;

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = *reinterpret_cast<const uint4*>(kp + ks * 16u);
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            const uint32_t sw_u4 = (ks * 2u + half) ^ sw_col;

            const uint4 qv0 = s_q[0][col][sw_u4];
            const uint4 qv1 = s_q[1][col][sw_u4];
            acc0 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv0), acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv1), acc1);

            const uint4 qv2 = s_q[2][col][sw_u4];
            const uint4 qv3 = s_q[3][col][sw_u4];
            acc2 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv2), acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv3), acc3);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (live && b0 < my_nc) {
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = s * inv_sqrt_d;
            }
            float* op = scores_f32 + static_cast<uint64_t>(row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2D (Wave 92): Prefill (`T >= 64`) M=64 BF16 WMMA scorer.
// Block = 128 (4 Wave32s = 4 M-tiles = 64 query rows/CTA) cooperatively
// stages ONE `16 x 128` BF16 `blk_k` tile (`4 KiB` double-buffered -> `8 KiB`
// XOR-swizzled LDS) per 16-page step and reuses it across all 4 waves (4x
// less `blk_k` DRAM traffic), keeping 1 head of `Q` in registers and streaming
// heads 1..3 from L1/L2-hot `q_bf16` so VGPRs <= 112 with 0 spills.
// Grid: (ceil(ceil(max_pages / 16) / tpw), ceil(t_total / 64), 1), Block: 128.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w92_qsa_score_pages_bf16_wmma_m64(
    const uint16_t* __restrict__ q_bf16,      // [t_total, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [max_pages, 128]
    const uint32_t* __restrict__ positions,   // [t_total]
    float* __restrict__ scores_f32,           // [t_total, max_pages]
    uint32_t max_pages,
    uint32_t t_total,
    uint32_t tpw
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..3 (M-tile 0..3 -> 64 query rows)
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t cta_m0 = ferrite_block_y() * 64u;
    if (cta_m0 >= t_total) return;

    const uint32_t row = cta_m0 + wave * 16u + col;
    const bool live = (row < t_total);
    uint32_t my_nc = live ? ((positions[row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    uint32_t wave_nc = my_nc;
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 16, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 8, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 4, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 2, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 1, 32));
    wave_nc = __builtin_amdgcn_readfirstlane(wave_nc);

    __shared__ uint32_t s_wave_nc[4];
    if (lane == 0u) s_wave_nc[wave] = wave_nc;
    __syncthreads();

    const uint32_t cta_nc = max(max(s_wave_nc[0], s_wave_nc[1]),
                                max(s_wave_nc[2], s_wave_nc[3]));
    const uint32_t wb0 = blockIdx.x * tpw * 16u;
    if (wb0 >= cta_nc) return;
    const uint32_t bend = min(wb0 + tpw * 16u, cta_nc);

    // Stage head 0 of this wave's 16 query rows in registers (32 VGPRs).
    const uint32_t qr = live ? row : (t_total - 1u);
    const uint16_t* qp = q_bf16 + static_cast<uint64_t>(qr) * 512u + half * 8u;
    ferrite_qsa_bf16v qf0[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint4 qv = *reinterpret_cast<const uint4*>(qp + ks * 16u);
        qf0[ks] = *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv);
    }

    // Double-buffered 16 x 128 BF16 `blk_k` tile (2 x 4 KiB = 8 KiB XOR-swizzled LDS).
    __shared__ alignas(16) uint4 s_k[2][16][16];
    const uint32_t lk_row = tid >> 4;         // 0..7
    const uint32_t lk_u4  = tid & 15u;        // 0..15
    const uint32_t sw_k0  = lk_u4 ^ (lk_row & 7u);
    const uint32_t sw_k1  = lk_u4 ^ ((lk_row + 8u) & 7u);
    const uint32_t sw_col = col & 7u;

    auto load_k_tile = [&](uint32_t b_base, uint4& k0_out, uint4& k1_out) {
        const uint32_t b0_idx = (b_base + lk_row < cta_nc) ? (b_base + lk_row) : (cta_nc - 1u);
        const uint32_t b1_idx = (b_base + 8u + lk_row < cta_nc) ? (b_base + 8u + lk_row) : (cta_nc - 1u);
        k0_out = *reinterpret_cast<const uint4*>(
            blk_k_bf16 + static_cast<uint64_t>(b0_idx) * 128u + lk_u4 * 8u);
        k1_out = *reinterpret_cast<const uint4*>(
            blk_k_bf16 + static_cast<uint64_t>(b1_idx) * 128u + lk_u4 * 8u);
    };

    uint4 k_cur0, k_cur1;
    load_k_tile(wb0, k_cur0, k_cur1);
    s_k[0][lk_row][sw_k0]      = k_cur0;
    s_k[0][lk_row + 8u][sw_k1] = k_cur1;
    __syncthreads();

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);
    uint32_t buf = 0u;

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t b_nxt = b0 + 16u;
        const bool has_next = (b_nxt < bend);
        uint4 k_nxt0, k_nxt1;
        if (has_next) {
            load_k_tile(b_nxt, k_nxt0, k_nxt1);
        }

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = s_k[buf][col][(ks * 2u + half) ^ sw_col];
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            const uint4 qv1 = *reinterpret_cast<const uint4*>(qp + 128u + ks * 16u);
            const uint4 qv2 = *reinterpret_cast<const uint4*>(qp + 256u + ks * 16u);
            const uint4 qv3 = *reinterpret_cast<const uint4*>(qp + 384u + ks * 16u);

            acc0 = ferrite_qsa_bf16_wmma(kf, qf0[ks], acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv1), acc1);
            acc2 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv2), acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv3), acc3);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (live && b0 < my_nc) {
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = s * inv_sqrt_d;
            }
            float* op = scores_f32 + static_cast<uint64_t>(row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }

        if (has_next) {
            const uint32_t nxt_buf = buf ^ 1u;
            s_k[nxt_buf][lk_row][sw_k0]      = k_nxt0;
            s_k[nxt_buf][lk_row + 8u][sw_k1] = k_nxt1;
            __syncthreads();
            buf = nxt_buf;
        }
    }
}

// ============================================================================
// Wave 97 — Dynamic Paged Shared-Pool QSA Block Indexer Kernels
//
// Maps per-slot logical block IDs through `page_table[slot, logical_blk]`
// into a shared physical `blk_k_bf16[pool_pages, 128]` pool while preserving
// logical RoPE positions and logical score columns.
// ============================================================================
namespace {

__device__ __forceinline__ void qsa_emit_block_key_paged(
    uint32_t d,
    uint32_t wave,
    uint32_t lane,
    uint32_t logical_page,
    uint32_t phys_page,
    float k0,
    float k1,
    float k2,
    float k3,
    float w_gain,
    float eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    float rope_theta,
    float* s_wave_ss,
    float* s_norm,
    uint16_t* __restrict__ blk_k_bf16
) {
    const float pooled = ferrite_bf16_to_f32(ferrite_f32_to_bf16(0.25f * (k0 + k1 + k2 + k3)));
    const float w_ss = wave32_reduce_sum(pooled * pooled);
    if (lane == 0u) s_wave_ss[wave] = w_ss;
    ferrite_qsa_lds_barrier();
    const float total_ss = s_wave_ss[0] + s_wave_ss[1] + s_wave_ss[2] + s_wave_ss[3];
    const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + eps);
    const float normed = ferrite_bf16_to_f32(ferrite_f32_to_bf16(pooled * inv_rms * w_gain));
    s_norm[d] = normed;
    ferrite_qsa_lds_barrier();

    float out_val = normed;
    if (d < 64u) {
        const uint32_t pair = d & 31u;
        float c, s;
        qsa_idx_rope_cs(pair, logical_page * 4u, rope_cos, rope_sin, rope_theta, c, s);
        if (d < 32u) {
            out_val = normed * c - s_norm[d + 32u] * s;
        } else {
            out_val = s_norm[d - 32u] * s + normed * c;
        }
    }
    blk_k_bf16[static_cast<uint64_t>(phys_page) * kQsaIdxHeadDim + d] =
        ferrite_f32_to_bf16(out_val);
    ferrite_qsa_lds_barrier();
}

} // namespace

// Paged block-key update supporting both single-block sequential C=1..=4
// (`grid = (1, C, 1)`) and multi-block wide prefill (`grid = (ceil(T/4)+1, C, 1)`).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w97_qsa_index_bkey_update_paged_bf16(
    const uint16_t* __restrict__ qk_bf16,      // [C * n_tokens_per_seq, 640]
    const uint16_t* __restrict__ k_norm_bf16,  // [128]
    const float* __restrict__ rope_cos,        // [4096, 32]
    const float* __restrict__ rope_sin,        // [4096, 32]
    const uint32_t* __restrict__ positions,    // [C * n_tokens_per_seq]
    uint16_t* __restrict__ tail_k_all,         // [carved_ns, 16, 128]
    uint16_t* __restrict__ blk_k_bf16,         // [pool_pages, 128] shared physical pool
    const uint32_t* __restrict__ page_table,   // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,  // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t n_tokens_per_seq,
    uint32_t max_pages,
    float rope_theta,
    float eps
) {
    const uint32_t d = threadIdx.x; // 0..127
    const uint32_t wave = d >> 5;   // 0..3
    const uint32_t lane = d & 31u;
    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint64_t tok_base = static_cast<uint64_t>(batch_idx) * n_tokens_per_seq;
    const uint16_t* __restrict__ qk_s = qk_bf16 + tok_base * kQsaIdxQkWidth;
    const uint32_t* __restrict__ pos_s = positions + tok_base;
    uint16_t* __restrict__ tail_k_bf16 = tail_k_all + static_cast<uint64_t>(slot) * (16u * kQsaIdxHeadDim);
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;
    const float w_gain = 1.0f + ferrite_bf16_to_f32(k_norm_bf16[d]);

    __shared__ float s_wave_ss[4];
    __shared__ float s_norm[128];

    if (gridDim.x == 1u) {
        for (uint32_t t = 0u; t < n_tokens_per_seq; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(pos_s[t]);
            const uint32_t ring_slot = pos & 15u;
            const uint16_t rk = qk_s[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d];
            tail_k_bf16[ring_slot * kQsaIdxHeadDim + d] = rk;

            if ((pos & 3u) == 3u) {
                const uint32_t blk = pos >> 2;
                const uint32_t phys_blk = (blk < pt_stride)
                    ? __builtin_amdgcn_readfirstlane(pt[blk])
                    : max_pages;
                if (phys_blk < max_pages) {
                    const uint32_t s0 = (pos - 3u) & 15u;
                    const uint32_t s1 = (pos - 2u) & 15u;
                    const uint32_t s2 = (pos - 1u) & 15u;
                    const float k0 = ferrite_bf16_to_f32(tail_k_bf16[s0 * kQsaIdxHeadDim + d]);
                    const float k1 = ferrite_bf16_to_f32(tail_k_bf16[s1 * kQsaIdxHeadDim + d]);
                    const float k2 = ferrite_bf16_to_f32(tail_k_bf16[s2 * kQsaIdxHeadDim + d]);
                    const float k3 = ferrite_bf16_to_f32(rk);
                    qsa_emit_block_key_paged(
                        d, wave, lane, blk, phys_blk, k0, k1, k2, k3, w_gain, eps,
                        rope_cos, rope_sin, rope_theta, s_wave_ss, s_norm, blk_k_bf16);
                }
            }
        }
        return;
    }

    const uint32_t b = blockIdx.x;
    const uint32_t t_start = b * 4u;
    if (t_start < n_tokens_per_seq) {
        const uint32_t t_end = min(t_start + 4u, n_tokens_per_seq);
        auto load_prev_k = [&](uint32_t t, uint32_t pos, uint32_t j) -> float {
            const uint32_t target_pos = pos - j;
            uint16_t raw;
            if (t >= j && __builtin_amdgcn_readfirstlane(pos_s[t - j]) == target_pos) {
                raw = qk_s[static_cast<uint64_t>(t - j) * kQsaIdxQkWidth + 512u + d];
            } else {
                raw = tail_k_bf16[(target_pos & 15u) * kQsaIdxHeadDim + d];
            }
            return ferrite_bf16_to_f32(raw);
        };
        for (uint32_t t = t_start; t < t_end; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(pos_s[t]);
            if ((pos & 3u) == 3u) {
                const uint32_t blk = pos >> 2;
                const uint32_t phys_blk = (blk < pt_stride)
                    ? __builtin_amdgcn_readfirstlane(pt[blk])
                    : max_pages;
                if (phys_blk < max_pages) {
                    const float k0 = load_prev_k(t, pos, 3u);
                    const float k1 = load_prev_k(t, pos, 2u);
                    const float k2 = load_prev_k(t, pos, 1u);
                    const float k3 = ferrite_bf16_to_f32(
                        qk_s[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d]);
                    qsa_emit_block_key_paged(
                        d, wave, lane, blk, phys_blk, k0, k1, k2, k3, w_gain, eps,
                        rope_cos, rope_sin, rope_theta, s_wave_ss, s_norm, blk_k_bf16);
                }
            }
        }
    }

    if (b == 0u && n_tokens_per_seq > 0u) {
        const uint32_t k_tail = min(n_tokens_per_seq, 16u);
        const uint32_t t0_tail = n_tokens_per_seq - k_tail;
        for (uint32_t t = t0_tail; t < n_tokens_per_seq; ++t) {
            const uint32_t pos = __builtin_amdgcn_readfirstlane(pos_s[t]);
            tail_k_bf16[(pos & 15u) * kQsaIdxHeadDim + d] =
                qk_s[static_cast<uint64_t>(t) * kQsaIdxQkWidth + 512u + d];
        }
    }
}

// Paged register-Q BF16 WMMA page scorer supporting C=1..=4 via grid.z = C.
// Grid: (gx, ceil(tok_per_seq / 16), C), Block: 128 (4 Wave32s).
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8)))
void ferrite_w97_qsa_score_pages_paged_bf16_wmma(
    const uint16_t* __restrict__ q_bf16,      // [C * tok_per_seq, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [pool_pages, 128]
    const uint32_t* __restrict__ positions,   // [C * tok_per_seq]
    float* __restrict__ scores_f32,           // [C * tok_per_seq, max_pages]
    const uint32_t* __restrict__ page_table,  // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl, // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t max_pages,
    uint32_t tok_per_seq,
    uint32_t tpw
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;   // 0..3
    const uint32_t col = lane & 15u;          // 0..15
    const uint32_t half = lane >> 4;          // 0..1
    const uint32_t m0 = ferrite_block_y() * 16u;
    if (tok_per_seq == 0u || m0 >= tok_per_seq) return;

    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;
    const uint64_t tok_base = static_cast<uint64_t>(batch_idx) * tok_per_seq;

    const uint32_t wb0 = (blockIdx.x * 4u + wave) * tpw * 16u;
    const uint32_t pos_hi = __builtin_amdgcn_readfirstlane(positions[tok_base + tok_per_seq - 1u]);
    const uint32_t seq_n_complete = min((pos_hi + 1u) >> 2, max_pages);
    if (wb0 >= seq_n_complete) return;

    const uint32_t row = m0 + col;
    const bool live = (row < tok_per_seq);
    uint32_t my_nc = live ? ((positions[tok_base + row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    uint32_t tile_nc = my_nc;
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 16, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 8, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 4, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 2, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 1, 32));
    tile_nc = __builtin_amdgcn_readfirstlane(tile_nc);
    if (wb0 >= tile_nc) return;

    const uint32_t bend = min(wb0 + tpw * 16u, tile_nc);

    ferrite_qsa_bf16v qf[4][8];
    const uint32_t qr = live ? row : (tok_per_seq - 1u);
    const uint16_t* qp = q_bf16 + (tok_base + qr) * 512u + half * 8u;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 qv = *reinterpret_cast<const uint4*>(qp + h * 128u + ks * 16u);
            qf[h][ks] = *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv);
        }
    }

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t blk = b0 + col;
        const uint32_t raw_phys = (blk < tile_nc && blk < pt_stride) ? pt[blk] : 0xFFFFFFFFu;
        const bool blk_valid = (raw_phys != 0xFFFFFFFFu);
        const uint32_t phys_blk = blk_valid ? raw_phys : 0u;
        const uint32_t valid_mask16 = __builtin_amdgcn_ballot_w32(blk_valid) & 0xFFFFu;
        const uint16_t* kp = blk_k_bf16 + static_cast<uint64_t>(phys_blk) * 128u + half * 8u;

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = *reinterpret_cast<const uint4*>(kp + ks * 16u);
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            acc0 = ferrite_qsa_bf16_wmma(kf, qf[0][ks], acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, qf[1][ks], acc1);
            acc2 = ferrite_qsa_bf16_wmma(kf, qf[2][ks], acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, qf[3][ks], acc3);
        }

        if (live && b0 < my_nc) {
            const uint32_t half_valid = (half == 0u) ? (valid_mask16 & 0xFFu) : (valid_mask16 >> 8u);
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = (((half_valid >> e) & 1u) != 0u) ? (s * inv_sqrt_d) : -1e30f;
            }
            float* op = scores_f32 + (tok_base + row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }
    }
}

// Paged LDS-Q BF16 WMMA page scorer supporting C=1..=4 via grid.z = C.
// Grid: (gx, ceil(tok_per_seq / 16), C), Block: 128 (4 Wave32s).
extern "C" __global__ __launch_bounds__(128)
void ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q(
    const uint16_t* __restrict__ q_bf16,      // [C * tok_per_seq, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [pool_pages, 128]
    const uint32_t* __restrict__ positions,   // [C * tok_per_seq]
    float* __restrict__ scores_f32,           // [C * tok_per_seq, max_pages]
    const uint32_t* __restrict__ page_table,  // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl, // slot map in ctrl->flags
    uint32_t pt_stride,
    uint32_t max_pages,
    uint32_t tok_per_seq,
    uint32_t tpw
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..3
    const uint32_t col = lane & 15u;          // 0..15
    const uint32_t half = lane >> 4;          // 0..1
    const uint32_t m0 = ferrite_block_y() * 16u;
    if (tok_per_seq == 0u || m0 >= tok_per_seq) return;

    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.z);
    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;
    const uint64_t tok_base = static_cast<uint64_t>(batch_idx) * tok_per_seq;

    const uint32_t pos_hi = __builtin_amdgcn_readfirstlane(positions[tok_base + tok_per_seq - 1u]);
    const uint32_t seq_n_complete = min((pos_hi + 1u) >> 2, max_pages);
    const uint32_t cta_wb0 = (blockIdx.x * 4u) * tpw * 16u;
    if (cta_wb0 >= seq_n_complete) return;

    const uint32_t row = m0 + col;
    const bool live = (row < tok_per_seq);
    uint32_t my_nc = live ? ((positions[tok_base + row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    uint32_t tile_nc = my_nc;
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 16, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 8, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 4, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 2, 32));
    tile_nc = max(tile_nc, __shfl_xor(tile_nc, 1, 32));
    tile_nc = __builtin_amdgcn_readfirstlane(tile_nc);
    if (cta_wb0 >= tile_nc) return;

    // 16 KiB XOR-swizzled LDS: 4 heads x 16 rows x 16 uint4s (128 BF16s).
    __shared__ alignas(16) uint4 s_q[4][16][16];
    {
        const uint32_t r0 = tid >> 4;         // 0..7
        const uint32_t c_u4 = tid & 15u;      // 0..15
        const uint32_t qr0 = min(m0 + r0, tok_per_seq - 1u);
        const uint32_t qr1 = min(m0 + r0 + 8u, tok_per_seq - 1u);
        const uint32_t sw0 = c_u4 ^ (r0 & 7u);
        const uint32_t sw1 = c_u4 ^ ((r0 + 8u) & 7u);
        const uint16_t* qp0 = q_bf16 + (tok_base + qr0) * 512u + c_u4 * 8u;
        const uint16_t* qp1 = q_bf16 + (tok_base + qr1) * 512u + c_u4 * 8u;
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            s_q[h][r0][sw0]      = *reinterpret_cast<const uint4*>(qp0 + h * 128u);
            s_q[h][r0 + 8u][sw1] = *reinterpret_cast<const uint4*>(qp1 + h * 128u);
        }
    }
    __syncthreads();

    const uint32_t wb0 = (blockIdx.x * 4u + wave) * tpw * 16u;
    if (wb0 >= seq_n_complete || wb0 >= tile_nc) return;
    const uint32_t bend = min(wb0 + tpw * 16u, tile_nc);

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);
    const uint32_t sw_col = col & 7u;

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t blk = b0 + col;
        const uint32_t raw_phys = (blk < tile_nc && blk < pt_stride) ? pt[blk] : 0xFFFFFFFFu;
        const bool blk_valid = (raw_phys != 0xFFFFFFFFu);
        const uint32_t phys_blk = blk_valid ? raw_phys : 0u;
        const uint32_t valid_mask16 = __builtin_amdgcn_ballot_w32(blk_valid) & 0xFFFFu;
        const uint16_t* kp = blk_k_bf16 + static_cast<uint64_t>(phys_blk) * 128u + half * 8u;

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = *reinterpret_cast<const uint4*>(kp + ks * 16u);
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            const uint32_t sw_u4 = (ks * 2u + half) ^ sw_col;

            const uint4 qv0 = s_q[0][col][sw_u4];
            const uint4 qv1 = s_q[1][col][sw_u4];
            acc0 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv0), acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv1), acc1);

            const uint4 qv2 = s_q[2][col][sw_u4];
            const uint4 qv3 = s_q[3][col][sw_u4];
            acc2 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv2), acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv3), acc3);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (live && b0 < my_nc) {
            const uint32_t half_valid = (half == 0u) ? (valid_mask16 & 0xFFu) : (valid_mask16 >> 8u);
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = (((half_valid >> e) & 1u) != 0u) ? (s * inv_sqrt_d) : -1e30f;
            }
            float* op = scores_f32 + (tok_base + row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }
    }
}

// Paged M=64 BF16 WMMA page scorer for C=1 wide prefill (T >= 64).
// Grid: (ceil(ceil(max_pages / 16) / tpw), ceil(t_total / 64), 1), Block: 128.
extern "C" __global__ __launch_bounds__(128, 2)
void ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64(
    const uint16_t* __restrict__ q_bf16,      // [t_total, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,  // [pool_pages, 128]
    const uint32_t* __restrict__ positions,   // [t_total]
    float* __restrict__ scores_f32,           // [t_total, max_pages]
    uint32_t max_pages,
    uint32_t t_total,
    uint32_t tpw,
    const uint32_t* __restrict__ page_table,  // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl, // slot map in ctrl->flags
    uint32_t pt_stride
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;           // 0..3
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t cta_m0 = ferrite_block_y() * 64u;
    if (cta_m0 >= t_total) return;

    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, 0u));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const uint32_t row = cta_m0 + wave * 16u + col;
    const bool live = (row < t_total);
    uint32_t my_nc = live ? ((positions[row] + 1u) >> 2) : 0u;
    if (my_nc > max_pages) my_nc = max_pages;

    uint32_t wave_nc = my_nc;
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 16, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 8, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 4, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 2, 32));
    wave_nc = max(wave_nc, __shfl_xor(wave_nc, 1, 32));
    wave_nc = __builtin_amdgcn_readfirstlane(wave_nc);

    __shared__ uint32_t s_wave_nc[4];
    if (lane == 0u) s_wave_nc[wave] = wave_nc;
    __syncthreads();

    const uint32_t cta_nc = max(max(s_wave_nc[0], s_wave_nc[1]),
                                max(s_wave_nc[2], s_wave_nc[3]));
    const uint32_t wb0 = blockIdx.x * tpw * 16u;
    if (wb0 >= cta_nc) return;
    const uint32_t bend = min(wb0 + tpw * 16u, cta_nc);

    const uint32_t qr = live ? row : (t_total - 1u);
    const uint16_t* qp = q_bf16 + static_cast<uint64_t>(qr) * 512u + half * 8u;
    ferrite_qsa_bf16v qf0[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint4 qv = *reinterpret_cast<const uint4*>(qp + ks * 16u);
        qf0[ks] = *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv);
    }

    __shared__ alignas(16) uint4 s_k[2][16][16];
    __shared__ uint8_t s_valid[2][16];
    const uint32_t lk_row = tid >> 4;         // 0..7
    const uint32_t lk_u4  = tid & 15u;        // 0..15
    const uint32_t sw_k0  = lk_u4 ^ (lk_row & 7u);
    const uint32_t sw_k1  = lk_u4 ^ ((lk_row + 8u) & 7u);
    const uint32_t sw_col = col & 7u;

    auto load_k_tile = [&](uint32_t b_base, uint4& k0_out, uint4& k1_out, uint8_t& ok0_out, uint8_t& ok1_out) {
        const uint32_t l0 = b_base + lk_row;
        const uint32_t l1 = b_base + 8u + lk_row;
        const uint32_t r0 = (l0 < cta_nc && l0 < pt_stride) ? pt[l0] : 0xFFFFFFFFu;
        const uint32_t r1 = (l1 < cta_nc && l1 < pt_stride) ? pt[l1] : 0xFFFFFFFFu;
        const bool ok0 = (r0 != 0xFFFFFFFFu);
        const bool ok1 = (r1 != 0xFFFFFFFFu);
        ok0_out = ok0 ? 1u : 0u;
        ok1_out = ok1 ? 1u : 0u;
        const uint32_t p0 = ok0 ? r0 : 0u;
        const uint32_t p1 = ok1 ? r1 : 0u;
        k0_out = *reinterpret_cast<const uint4*>(
            blk_k_bf16 + static_cast<uint64_t>(p0) * 128u + lk_u4 * 8u);
        k1_out = *reinterpret_cast<const uint4*>(
            blk_k_bf16 + static_cast<uint64_t>(p1) * 128u + lk_u4 * 8u);
    };

    uint4 k_cur0, k_cur1;
    uint8_t ok_cur0, ok_cur1;
    load_k_tile(wb0, k_cur0, k_cur1, ok_cur0, ok_cur1);
    s_k[0][lk_row][sw_k0]      = k_cur0;
    s_k[0][lk_row + 8u][sw_k1] = k_cur1;
    if (lk_u4 == 0u) {
        s_valid[0][lk_row]      = ok_cur0;
        s_valid[0][lk_row + 8u] = ok_cur1;
    }
    __syncthreads();

    constexpr float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)
    const bool vec4_aligned = ((max_pages & 3u) == 0u);
    uint32_t buf = 0u;

    #pragma unroll 1
    for (uint32_t b0 = wb0; b0 < bend; b0 += 16u) {
        const uint32_t b_nxt = b0 + 16u;
        const bool has_next = (b_nxt < bend);
        uint4 k_nxt0, k_nxt1;
        uint8_t ok_nxt0 = 0u, ok_nxt1 = 0u;
        if (has_next) {
            load_k_tile(b_nxt, k_nxt0, k_nxt1, ok_nxt0, ok_nxt1);
        }

        const uint32_t valid_mask16 = __builtin_amdgcn_ballot_w32(s_valid[buf][col] != 0u) & 0xFFFFu;

        ferrite_qsa_f32v acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_qsa_f32v acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 kv = s_k[buf][col][(ks * 2u + half) ^ sw_col];
            const ferrite_qsa_bf16v kf = *reinterpret_cast<const ferrite_qsa_bf16v*>(&kv);
            const uint4 qv1 = *reinterpret_cast<const uint4*>(qp + 128u + ks * 16u);
            const uint4 qv2 = *reinterpret_cast<const uint4*>(qp + 256u + ks * 16u);
            const uint4 qv3 = *reinterpret_cast<const uint4*>(qp + 384u + ks * 16u);

            acc0 = ferrite_qsa_bf16_wmma(kf, qf0[ks], acc0);
            acc1 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv1), acc1);
            acc2 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv2), acc2);
            acc3 = ferrite_qsa_bf16_wmma(kf, *reinterpret_cast<const ferrite_qsa_bf16v*>(&qv3), acc3);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (live && b0 < my_nc) {
            const uint32_t half_valid = (half == 0u) ? (valid_mask16 & 0xFFu) : (valid_mask16 >> 8u);
            float v[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float s = fmaxf(acc0[e], 0.0f) + fmaxf(acc1[e], 0.0f)
                              + fmaxf(acc2[e], 0.0f) + fmaxf(acc3[e], 0.0f);
                v[e] = (((half_valid >> e) & 1u) != 0u) ? (s * inv_sqrt_d) : -1e30f;
            }
            float* op = scores_f32 + static_cast<uint64_t>(row) * max_pages + b0 + half * 8u;
            if (vec4_aligned && (b0 + 16u <= my_nc)) {
                *reinterpret_cast<float4*>(op)      = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(op + 4u) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    if (b0 + half * 8u + e < my_nc) {
                        op[e] = v[e];
                    }
                }
            }
        }

        if (has_next) {
            const uint32_t nxt_buf = buf ^ 1u;
            s_k[nxt_buf][lk_row][sw_k0]      = k_nxt0;
            s_k[nxt_buf][lk_row + 8u][sw_k1] = k_nxt1;
            if (lk_u4 == 0u) {
                s_valid[nxt_buf][lk_row]      = ok_nxt0;
                s_valid[nxt_buf][lk_row + 8u] = ok_nxt1;
            }
            __syncthreads();
            buf = nxt_buf;
        }
    }
}
