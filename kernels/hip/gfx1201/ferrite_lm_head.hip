#include "ferrite_common.h"

// RDNA4 (gfx1201) non-temporal streaming loads (`th:TH_LOAD_NT`): the 508 MiB
// `output.weight` table has zero cross-step cache reuse, so streaming it with
// `TH_LOAD_NT` prevents LM-head scans from evicting hot DFlash2 weights, GDN
// states, and QSA KV pages out of R9700's 64 MiB MALL (Infinity Cache).
typedef uint32_t ferrite_lm_u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ferrite_lm_load_nt_u4(const void* ptr) {
    const ferrite_lm_u4v v = __builtin_nontemporal_load(
        reinterpret_cast<const ferrite_lm_u4v*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t ferrite_lm_make_wave_rsrc(
    const void* base, uint32_t size_bytes
) {
    const uint64_t addr_raw = reinterpret_cast<uint64_t>(base);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr_raw)));
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr_raw >> 32)));
    const uint32_t sz = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(size_bytes));
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>((hi << 32) | lo), 0, sz, 0x31004000u);
}

__device__ __forceinline__ ferrite_w38_i2v ferrite_lm_load_rt_nt_i2v(
    __amdgpu_buffer_rsrc_t rsrc, uint32_t voff
) {
    // RDNA4 (gfx1201) TH_LOAD_RT_NT (aux = 5): Regular Temporal in near L0/L1/L2
    // caches (100% cache-line reuse across ks = 0..7), Non-Temporal in the 64 MiB
    // MALL so the 508 MiB LM head never evicts hot DFlash2 weights or QSA KV.
    const auto v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, 0, 5);
    return {static_cast<int32_t>(v[0]), static_cast<int32_t>(v[1])};
}

__device__ __forceinline__ ferrite_w38_i2v ferrite_lm_load_nt_i2v(const void* ptr) {
    return *reinterpret_cast<const ferrite_w38_i2v*>(ptr);
}

__device__ __forceinline__ uint16_t ferrite_lm_load_nt_u16(const uint16_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

// Zero-spill LM head (248K vocab) for Qwen4-35B-A3B on gfx1201: unrotated i8 GEMV/GEMM with
// per-workgroup partial argmax. Instead of copying the full logit row to the host per step, the
// argmax runs on-card in two stages (per-workgroup partials, then a tiny host-side reduce), so
// zero logits ever cross OCuLink.
//
// Wave 7 Slice B geometry: grid (n_chunks = ceil(vocab / 32), T), block 256 (8 Wave32s). Each
// workgroup still covers exactly 32 vocab rows and writes one (partial_max_logit,
// partial_argmax_id) per (tok, chunk), so n_chunks is unchanged. Inside a block the token's i8
// activations are staged once in LDS; then each of the 8 waves scores 4 vocab rows
// (vocab_id = chunk * 32 + wave * 4 + r) with ALL 32 lanes cooperating on ONE row through
// 100% coalesced uint4 (16 B) loads. The token's i8 activations never sit in a strided
// per-lane register again — the old 1-row-per-lane layout read 1024 B / 2048 B strides across
// lanes and stalled at ~20 GB/s; the wave-cooperative layout streams contiguous 512 B
// transactions instead. Zero stack arrays -> 0 B private segment.

// Shared staging for both kernels: cooperative coalesced load of x_i8[tok, 0..hidden] into
// s_x (one uint2 = 8 B load per thread for hidden == 2048; tiled for other hidden sizes) and
// x_scales[tok, 0..groups] into s_xs, then one barrier. s_x is 16-byte aligned so every lane's
// uint4 LDS read stays inside the array.
__device__ __forceinline__ void ferrite_lm_head_stage_x(
    int8_t (&s_x)[2048], float (&s_xs)[32],
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,
    uint32_t tok, uint32_t hidden, uint32_t groups,
    uint32_t tid, uint32_t n_threads
) {
    const int8_t* x_row = x_i8 + static_cast<uint64_t>(tok) * hidden;
    const float* xs_row = x_scales + static_cast<uint64_t>(tok) * groups;
    for (uint32_t b = tid * 8u; b < hidden; b += n_threads * 8u) {
        *reinterpret_cast<uint2*>(s_x + b) = *reinterpret_cast<const uint2*>(x_row + b);
    }
    if (tid < groups) s_xs[tid] = xs_row[tid];
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax(
    const int8_t* __restrict__ x_i8,             // [T, hidden] FWHT-128 rotated i8 activations
    const float* __restrict__ x_scales,          // [T, hidden / 128] per-128-K f32 scales
    const int8_t* __restrict__ w_i8,             // [vocab, hidden] i8 LM head weights
    const uint16_t* __restrict__ w_scales_bf16,  // [vocab, hidden / 128] bf16 group scales
    float* __restrict__ partial_max_logit,       // [T, n_chunks] stage-1 max logit
    int32_t* __restrict__ partial_argmax_id,     // [T, n_chunks] stage-1 argmax vocab id
    uint32_t hidden,
    uint32_t vocab
) {
    __shared__ __align__(16) int8_t s_x[2048];
    __shared__ float s_xs[32];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_id[8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;

    ferrite_lm_head_stage_x(s_x, s_xs, x_i8, x_scales, tok, hidden, groups, tid, blockDim.x);

    // Each wave scores 4 rows; per row all 32 lanes stream w_i8[vocab_id, 0..hidden] in
    // coalesced uint4 (16 B = 16 int8s) loads. One step covers 4 contiguous 128-B scale
    // groups = 512 B = 32 lanes x 16 B (one single coalesced transaction per step): lane
    // l owns bytes [step*512 + l*16, +16), so group g = step*4 + (l >> 3) and the lane's
    // 16 B never cross a group boundary. Hardware __builtin_amdgcn_sudot4 does 4 int8 MACs
    // per instruction; each lane folds 4 words (4 sdot4s) against the staged activations,
    // then ONE wave32_reduce_sum publishes the row score to every lane.
    float best = -1e30f;
    int32_t best_id = -1;
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r: the tail of the chunk is contiguous
        const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
        const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0; step * 512u < hidden; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 wv = ferrite_lm_load_nt_u4(w_row + byte0);
            const uint4 xv = *reinterpret_cast<const uint4*>(s_x + byte0);
            const uint32_t g = step * 4u + (lane >> 3);
            const float comb = s_xs[g] * ferrite_bf16_to_f32(ferrite_lm_load_nt_u16(ws_row + g));
            int32_t iacc = 0;
            iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
            iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
            acc = fmaf(static_cast<float>(iacc), comb, acc);
        }
        acc = wave32_reduce_sum(acc);
        if (acc > best) { // strict >: the lowest vocab id wins ties
            best = acc;
            best_id = static_cast<int32_t>(vocab_id);
        }
    }

    // Block-wide argmax across the block's waves.
    if (lane == 0u) {
        s_best_val[wave] = best;
        s_best_id[wave] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmax = -1e30f;
        int32_t gid = -1;
        for (uint32_t w = 0; w < n_waves; ++w) {
            if (s_best_val[w] > gmax) { // ascending waves: ties keep the lowest vocab id
                gmax = s_best_val[w];
                gid = s_best_id[w];
            }
        }
        const uint64_t p = static_cast<uint64_t>(tok) * n_chunks + chunk;
        partial_max_logit[p] = gmax;
        partial_argmax_id[p] = gid;
    }
}

// ---------------------------------------------------------------------------
// Wave 30A — batched weight-sharing LM head (T_TILE = 8).
//
// Wave 39C: this scalar sudot4 body is kept COMPILED as
// `ferrite_lm_head_i8_argmax_batched_scalar` (NOT a manifest entry) for the
// adjacent in-binary A/B against the Wave 39C EXACT INT8 WMMA batched
// kernel that took over the `ferrite_lm_head_i8_argmax_batched` name below.
//
// The single-token kernel above maps `tok = blockIdx.y`, so a T-token launch
// re-reads the 508 MiB vocab plane T times. This companion stages up to 8
// token rows in LDS (s_x[8*2048] = 16 KiB + s_xs[8*32] = 1 KiB) and reads
// every vocab row ONCE for the tile (`grid = [n_chunks, ceil(t_total / 8),
// 1]`, block 256 = 8 waves x 4 vocab rows = 32 rows per chunk, unchanged).
// The per-token score chain is the single-token kernel's verbatim (same
// step order, same sudot4/fmaf folds, same wave32_reduce_sum, same strict
// `>` so the lowest vocab id wins ties), and the per-wave partials reduce
// across waves in the same ascending-wave order — so the partials are
// bit-exact (0.000e0) against `ferrite_lm_head_i8_argmax` for every token.
// T = 1 never reaches this kernel. `best[8]`/`best_id[8]` stay in VGPRs
// (fully unrolled token loops; 0 B private segment, 0 spills).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched_scalar(
    const int8_t* __restrict__ x_i8,             // [T, hidden] FWHT-128 rotated i8
    const float* __restrict__ x_scales,          // [T, hidden / 128] per-128-K f32 scales
    const int8_t* __restrict__ w_i8,             // [vocab, hidden] i8 LM head weights
    const uint16_t* __restrict__ w_scales_bf16,  // [vocab, hidden / 128] bf16 group scales
    float* __restrict__ partial_max_logit,       // [T, n_chunks] stage-1 max logit
    int32_t* __restrict__ partial_argmax_id,     // [T, n_chunks] stage-1 argmax vocab id
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 32];
    __shared__ float s_best_val[8 * 8]; // [wave][token]
    __shared__ int32_t s_best_id[8 * 8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    // Cooperative staging of the tile's t_cnt activation rows + scales.
    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const int8_t* x_row = x_i8 + tok * hidden;
        const float* xs_row = x_scales + tok * groups;
        int8_t* s_row = s_x + tt * 2048;
        for (uint32_t b = tid * 8u; b < hidden; b += 2048u) {
            *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
        }
        if (tid < groups) s_xs[tt * 32 + tid] = xs_row[tid];
    }
    __syncthreads();

    // Each wave scores its 4 vocab rows; per row all 32 lanes stream
    // w_i8[vocab_id, 0..hidden] ONCE via non-temporal uint4 loads (`TH_LOAD_NT`)
    // and fold the step's 4 sudot4 partials into the staged tokens' accumulators.
    // Specialize `t_cnt <= 2` (`T = 2` hard-token spec decode) and `t_cnt <= 4`
    // (`T = 3..4`) so we never waste 2-4x LDS reads, sudot4s, and wave reductions
    // on inactive tokens.
    if (t_cnt <= 2u) {
        float best[2] = {-1e30f, -1e30f};
        int32_t best_id[2] = {-1, -1};
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
            if (vocab_id >= vocab) break;
            const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
            const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll 1
            for (uint32_t step = 0; step * 512u < hidden; ++step) {
                const uint32_t byte0 = step * 512u + lane * 16u;
                const uint4 wv = ferrite_lm_load_nt_u4(w_row + byte0);
                const uint32_t g = step * 4u + (lane >> 3);
                const float wsc = ferrite_bf16_to_f32(ferrite_lm_load_nt_u16(ws_row + g));
                #pragma unroll
                for (uint32_t tt = 0u; tt < 2u; ++tt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                    int32_t iacc = 0;
                    iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                    acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 32 + g] * wsc, acc[tt]);
                }
            }
            #pragma unroll
            for (uint32_t tt = 0u; tt < 2u; ++tt) {
                const float score = wave32_reduce_sum(acc[tt]);
                if (score > best[tt]) {
                    best[tt] = score;
                    best_id[tt] = static_cast<int32_t>(vocab_id);
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t tt = 0u; tt < 2u; ++tt) {
                s_best_val[wave * 8u + tt] = best[tt];
                s_best_id[wave * 8u + tt] = best_id[tt];
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
                float gmax = -1e30f;
                int32_t gid = -1;
                for (uint32_t w = 0; w < n_waves; ++w) {
                    if (s_best_val[w * 8u + tt] > gmax) {
                        gmax = s_best_val[w * 8u + tt];
                        gid = s_best_id[w * 8u + tt];
                    }
                }
                const uint64_t p = (static_cast<uint64_t>(t0) + tt) * n_chunks + chunk;
                partial_max_logit[p] = gmax;
                partial_argmax_id[p] = gid;
            }
        }
        return;
    }

    if (t_cnt <= 4u) {
        float best[4];
        int32_t best_id[4];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 4u; ++tt) {
            best[tt] = -1e30f;
            best_id[tt] = -1;
        }
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
            if (vocab_id >= vocab) break;
            const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
            const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
            float acc[4];
            #pragma unroll
            for (uint32_t tt = 0u; tt < 4u; ++tt) acc[tt] = 0.0f;
            #pragma unroll 1
            for (uint32_t step = 0; step * 512u < hidden; ++step) {
                const uint32_t byte0 = step * 512u + lane * 16u;
                const uint4 wv = ferrite_lm_load_nt_u4(w_row + byte0);
                const uint32_t g = step * 4u + (lane >> 3);
                const float wsc = ferrite_bf16_to_f32(ferrite_lm_load_nt_u16(ws_row + g));
                #pragma unroll
                for (uint32_t tt = 0u; tt < 4u; ++tt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                    int32_t iacc = 0;
                    iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                    iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                    acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 32 + g] * wsc, acc[tt]);
                }
            }
            #pragma unroll
            for (uint32_t tt = 0u; tt < 4u; ++tt) {
                const float score = wave32_reduce_sum(acc[tt]);
                if (score > best[tt]) {
                    best[tt] = score;
                    best_id[tt] = static_cast<int32_t>(vocab_id);
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t tt = 0u; tt < 4u; ++tt) {
                s_best_val[wave * 8u + tt] = best[tt];
                s_best_id[wave * 8u + tt] = best_id[tt];
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
                float gmax = -1e30f;
                int32_t gid = -1;
                for (uint32_t w = 0; w < n_waves; ++w) {
                    if (s_best_val[w * 8u + tt] > gmax) {
                        gmax = s_best_val[w * 8u + tt];
                        gid = s_best_id[w * 8u + tt];
                    }
                }
                const uint64_t p = (static_cast<uint64_t>(t0) + tt) * n_chunks + chunk;
                partial_max_logit[p] = gmax;
                partial_argmax_id[p] = gid;
            }
        }
        return;
    }

    float best[8];
    int32_t best_id[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        best[tt] = -1e30f;
        best_id[tt] = -1;
    }
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r: the tail of the chunk is contiguous
        const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
        const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
        float acc[8];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;
        // unroll 1: one weight step live at a time (register budget).
        #pragma unroll 1
        for (uint32_t step = 0; step * 512u < hidden; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 wv = ferrite_lm_load_nt_u4(w_row + byte0);
            const uint32_t g = step * 4u + (lane >> 3);
            const float wsc = ferrite_bf16_to_f32(ferrite_lm_load_nt_u16(ws_row + g));
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                int32_t iacc = 0;
                iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 32 + g] * wsc, acc[tt]);
            }
        }
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            const float score = wave32_reduce_sum(acc[tt]);
            if (score > best[tt]) { // strict >: the lowest vocab id wins ties
                best[tt] = score;
                best_id[tt] = static_cast<int32_t>(vocab_id);
            }
        }
    }

    // Block-wide argmax across the block's waves, per token.
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            s_best_val[wave * 8u + tt] = best[tt];
            s_best_id[wave * 8u + tt] = best_id[tt];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            float gmax = -1e30f;
            int32_t gid = -1;
            for (uint32_t w = 0; w < n_waves; ++w) {
                if (s_best_val[w * 8u + tt] > gmax) { // ascending waves: ties keep the lowest vocab id
                    gmax = s_best_val[w * 8u + tt];
                    gid = s_best_id[w * 8u + tt];
                }
            }
            const uint64_t p = (static_cast<uint64_t>(t0) + tt) * n_chunks + chunk;
            partial_max_logit[p] = gmax;
            partial_argmax_id[p] = gid;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 39C — EXACT INT8 WMMA batched LM head (T_TILE = 16).
//
// Same 9-argument ABI and the same [T, vocab.div_ceil(32)] partial-plane
// contract as the scalar twin above (the plane stride stays 32-row chunks,
// so the host readback, the host reduce and the exact-layer-trace oracle
// are UNCHANGED), but one 8-wave block covers 128 vocab rows per launch
// (`grid = [ceil(vocab / 128), ceil(t_total / 16), 1]`, block 256). The
// 508 MiB output.weight plane is read ONCE per <= 16-token tile instead of
// once per 8-token tile: T = 8 and T = 16 run ONE full vocab pass
// (grid.y = 1); T = 32 runs two (the scalar twin runs four).
//
// Math: the Wave 38C affine-i8 WMMA contract verbatim — A operand = the
// i8 weight rows, B operand = the staged i8 activations (136-B pitch, the
// proven bank-conflict-free layout), exact int32 WMMA partials per 128-K
// group (|sum| <= 128 * 127 * 127 << 2^31), ONE f32 fmaf fold per group
// with the row's bf16 weight scale (staged cooperatively in s_ws) and the
// token's own activation scale (s_xsc). The only difference vs the scalar
// chain is the f32 association inside each row's dot (the exact 128-K int32
// sum vs 32 per-lane sudot4 partials) — ~1 f32 ulp per chunk logit.
//
// Argmax epilogue (32-row chunk semantics = the scalar kernel's):
// acc[j] of lane (c, h) is logit(row = block_base + wave*16 + h*8 + j,
// token t0 + c). Each lane takes its local best over j = 0..7 (strict >,
// ascending j = the lowest id wins ties; rows past vocab are masked out),
// ONE __shfl_xor(_, 16) merges h = 0 vs h = 1 (ties keep the lower id),
// the h = 0 lanes stage their wave best into s_wv/s_wi[8][16] (1 KiB), and
// threads 0..63 reduce each 32-row chunk (waves 2k, 2k+1; the lower wave
// holds the lower ids, so a tie keeps wave 2k) and write
// partial_max_logit / partial_argmax_id at
// [(t0 + token) * stride + blockIdx.x * 4 + k], stride = vocab / 32 —
// the plane layout the host reduce already consumes. Chunk ids past the
// stride never store; tokens past t_total never store.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Wave 45A — the manifest WMMA body, template-parameterized on (KSU,
// WSTAGE) so the probe twins stay tiny:
//   KSU     — the `#pragma unroll` factor on the 8-step ks loop (2 = the
//     manifest verbatim; 4 / 8 = deeper unroll twins).
//   WSTAGE  — stage the block's 128-row x 128-K weight tile into LDS
//     (s_w, pitch 144 = 16-B aligned, coalesced uint4 loads) and read
//     the WMMA A operand from LDS instead of per-lane 8-B strided
//     GLOBAL loads (the 292 GB/s suspect: 32 lanes x 8 B across 16
//     rows 2048 B apart).
// Wave 45A: the manifest kernel PROMOTED (8, false) in place — the
// w45a_probe leg L measured the ks-unroll-8 instantiation at 0.70x of
// the old (2, false) body at T = 8/16/32 on the real output.weight,
// 0 byte diffs; the probe twins stay bundled below.
// ---------------------------------------------------------------------------
template <uint32_t KSU, bool WSTAGE, bool DUAL = false>
__device__ __forceinline__ void ferrite_w45_lm_head_body(
    const int8_t* __restrict__ x_i8,             // [T, hidden] FWHT-128 rotated i8
    const float* __restrict__ x_scales,          // [T, hidden / 128] per-128-K f32 scales
    const int8_t* __restrict__ w_i8,             // [vocab, hidden] i8 LM head weights
    const uint16_t* __restrict__ w_scales_bf16,  // [vocab, hidden / 128] bf16 group scales
    float* __restrict__ partial_max_logit,       // [T, stride] stage-1 max logit
    int32_t* __restrict__ partial_argmax_id,     // [T, stride] stage-1 argmax vocab id
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_total
) {
    // Wave 55A — the DUAL instantiation tiles 32 tokens per workgroup
    // (grid.y = ceil(T / 32) = 1 at T = 32) and reads every weight row
    // ONCE, feeding TWO WMMA accumulator sets (tokens 0..15 / 16..31).
    constexpr uint32_t NT = DUAL ? 32u : 16u;
    __shared__ __align__(16) int8_t s_x[NT * 136];
    __shared__ float s_xsc[NT];
    __shared__ uint16_t s_ws[128];
    __shared__ float s_wv[8 * NT];   // [wave][token] wave-level best logit
    __shared__ int32_t s_wi[8 * NT]; // [wave][token] wave-level best vocab id
    __shared__ __align__(16) int8_t s_w[WSTAGE ? 128 * 144 : 1];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;   // token (B operand) / accumulator column
    const uint32_t h = lane >> 4;    // row half: 8 of the wave's 16 rows

    const uint32_t groups = hidden / 128u;
    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const uint32_t row_base = blockIdx.x * 128u + wave * 16u;
    const uint32_t row_block = blockIdx.x * 128u;
    // Tail rows clamp to the last valid vocab row (their logits are masked
    // out of the argmax); the partial-plane stride is the 32-row chunk
    // count the host reduce consumes.
    const uint32_t stride = (vocab + 31u) / 32u;

    // The lane's A-operand weight row (the dense WMMA body's proven lane
    // map: lane (c, h) reads row wave*16 + c at K ks*16 + h*8 .. +7; tail
    // rows clamp to the last valid vocab row — their logits lose the argmax).
    const uint32_t row_c = min(row_base + c, vocab - 1u);
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(row_c) * hidden;

    // acc[j] of lane (c, h) = logit(row = row_base + h*8 + j, token t0 + c).
    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;
    // Wave 55A DUAL: the second token half's accumulator (dead when !DUAL).
    [[maybe_unused]] float acc2[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc2[j] = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage this group's NT token rows x 128 K + the NT activation
        // scales (the dense WMMA body's proven staging geometry). Rows
        // past t_cnt clamp to the last valid token (never stored).
        for (uint32_t i = tid; i < NT * 16u; i += blockDim.x) {
            const uint32_t srow = i >> 4;
            const uint32_t sc = (i & 15u) * 8u;
            const uint32_t smk = min(srow, t_cnt - 1u);
            const int8_t* src = x_i8 + (static_cast<uint64_t>(t0) + smk) * hidden + k0 + sc;
            *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                *reinterpret_cast<const uint2*>(src);
        }
        if (tid < NT) {
            const uint32_t stok = min(tid, t_cnt - 1u);
            s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
        }
        // Stage the block tile's per-row bf16 weight scales (tail rows
        // clamp; their logits lose the argmax below).
        for (uint32_t i = tid; i < 128u; i += blockDim.x) {
            const uint32_t rs_i = min(row_block + i, vocab - 1u);
            s_ws[i] = ferrite_lm_load_nt_u16(w_scales_bf16 + static_cast<uint64_t>(rs_i) * groups + g);
        }
        // Wave 45A WSTAGE: the block's 128-row x 128-K weight tile into
        // LDS — 1024 coalesced uint4 tasks (row = task >> 3, quarter =
        // task & 7), pitch 144 (16-B aligned; tail rows clamp like s_ws).
        if (WSTAGE) {
            for (uint32_t task = tid; task < 1024u; task += blockDim.x) {
                const uint32_t r_i = task >> 3;
                const uint32_t q = task & 7u;
                const uint32_t rs_w = min(row_block + r_i, vocab - 1u);
                const int8_t* src = w_i8 + static_cast<uint64_t>(rs_w) * hidden + k0 + q * 16u;
                *reinterpret_cast<uint4*>(s_w + r_i * 144u + q * 16u) =
                    ferrite_lm_load_nt_u4(src);
            }
        }
        __syncthreads();

        // One 128-K group = 8 exact i8 WMMA steps into the exact int32
        // accumulator (|sum| <= 128 * 127 * 127 << 2^31).
        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        [[maybe_unused]] ferrite_w38_i8v raw2 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll KSU
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v af = WSTAGE
                ? *reinterpret_cast<const ferrite_w38_i2v*>(
                      s_w + (wave * 16u + c) * 144u + ks * 16u + h * 8u)
                : ferrite_lm_load_nt_i2v(w_row + k0 + ks * 16u + h * 8u);
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw = ferrite_w38_i8_step(af, bf, raw);
            if constexpr (DUAL) {
                // Wave 55A: the SAME weight-row A fragment feeds the
                // second token half's WMMA step (one weight pass).
                const ferrite_w38_i2v bf2 = *reinterpret_cast<const ferrite_w38_i2v*>(
                    s_x + (16u + c) * 136u + ks * 16u + h * 8u);
                raw2 = ferrite_w38_i8_step(af, bf2, raw2);
            }
        }
        // One fold per 128-K group: slot j of lane (c, h) is
        // D[row = row_base + h*8 + j][token c]; the row's bf16 scale is
        // s_ws[wave*16 + h*8 + j], the token scale is this lane's OWN
        // s_xsc[c] (the dense WMMA body's fold, group order preserved).
        const float xsc = s_xsc[c];
        const uint16_t* ws_row = s_ws + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float wsc = ferrite_bf16_to_f32(ws_row[h * 8u + j]);
            acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
        }
        if constexpr (DUAL) {
            // Wave 55A: the second token half's fold — the same chain with
            // the tile's OWN staged scale for tokens 16..31 (group order
            // preserved -> bit-exact per token).
            const float xsc2 = s_xsc[16u + c];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float wsc = ferrite_bf16_to_f32(ws_row[h * 8u + j]);
                acc2[j] = fmaf(static_cast<float>(raw2[j]), wsc * xsc2, acc2[j]);
            }
        }
        __syncthreads();   // s_x / s_xsc / s_ws re-stage next group
    }

    // ---- epilogue: per-lane best -> h merge -> wave staging -> chunk reduce.
    float bv = -1e30f;
    int32_t bi = -1;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row = row_base + h * 8u + j;
        if (row < vocab && acc[j] > bv) { // strict >: the lowest vocab id wins ties
            bv = acc[j];
            bi = static_cast<int32_t>(row);
        }
    }
    // ONE shfl_xor(16) merges h = 0 (rows 0..7) with h = 1 (rows 8..15);
    // the partner lane's id arrives bit-exact through the float register.
    // A tie keeps the lower id (the h = 0 half's ids are always lower).
    const float pv = __shfl_xor(bv, 16, 32);
    const float pf = __shfl_xor(static_cast<float>(bi), 16, 32);
    if (pv > bv || (pv == bv && pf < static_cast<float>(bi))) {
        bv = pv;
        bi = static_cast<int32_t>(pf);
    }
    if (h == 0u) {
        s_wv[wave * NT + c] = bv;
        s_wi[wave * NT + c] = bi;
    }
    if constexpr (DUAL) {
        // Wave 55A: the second token half's epilogue — the first half's
        // chain verbatim (per-lane best over the SAME 8 rows, one
        // shfl_xor(16) h merge, ties keep the lower id) against acc2.
        float bv2 = -1e30f;
        int32_t bi2 = -1;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t row = row_base + h * 8u + j;
            if (row < vocab && acc2[j] > bv2) { // strict >: the lowest vocab id wins ties
                bv2 = acc2[j];
                bi2 = static_cast<int32_t>(row);
            }
        }
        const float pv2 = __shfl_xor(bv2, 16, 32);
        const float pf2 = __shfl_xor(static_cast<float>(bi2), 16, 32);
        if (pv2 > bv2 || (pv2 == bv2 && pf2 < static_cast<float>(bi2))) {
            bv2 = pv2;
            bi2 = static_cast<int32_t>(pf2);
        }
        if (h == 0u) {
            s_wv[wave * NT + 16u + c] = bv2;
            s_wi[wave * NT + 16u + c] = bi2;
        }
    }
    __syncthreads();
    // Threads 0..(4 * NT - 1): k = 0..3 selects the 32-row chunk (waves
    // 2k, 2k+1), ct = 0..NT-1 the token. Ascending waves with strict >
    // keep the lowest id on ties (the scalar kernel's cross-wave
    // contract). NT = 16 -> 64 threads (the Wave 39C geometry); NT = 32
    // -> 128 threads (Wave 55A).
    constexpr uint32_t CT_SHIFT = DUAL ? 5u : 4u;
    if (tid < 4u * NT) {
        const uint32_t k = tid >> CT_SHIFT;
        const uint32_t ct = tid & (NT - 1u);
        float v0 = s_wv[(2u * k) * NT + ct];
        int32_t i0 = s_wi[(2u * k) * NT + ct];
        const float v1 = s_wv[(2u * k + 1u) * NT + ct];
        const int32_t i1 = s_wi[(2u * k + 1u) * NT + ct];
        if (v1 > v0) {
            v0 = v1;
            i0 = i1;
        }
        const uint32_t chunk_id = blockIdx.x * 4u + k;
        if (chunk_id < stride && t0 + ct < t_total) {
            const uint64_t p = (static_cast<uint64_t>(t0) + ct) * stride + chunk_id;
            partial_max_logit[p] = v0;
            partial_argmax_id[p] = i0;
        }
    }
}

#define FERRITE_W45_LM_HEAD_ARGS \
    const int8_t* __restrict__ x_i8, \
    const float* __restrict__ x_scales, \
    const int8_t* __restrict__ w_i8, \
    const uint16_t* __restrict__ w_scales_bf16, \
    float* __restrict__ partial_max_logit, \
    int32_t* __restrict__ partial_argmax_id, \
    uint32_t hidden, \
    uint32_t vocab, \
    uint32_t t_total

// Wave 61C — K-chunked + coalesced-scale LM head WMMA body:
// - Stages all 16 groups of x_scales (1 KiB) and w_scales_bf16 (4 KiB,
//   coalesced uint4) once before the K loop when hidden == 2048.
// - At t_cnt <= 8, stages all 16 groups (2048 K) of x_i8 into s_x once (1
//   barrier total, zero global_inv inside the K loop).
// - At t_cnt > 8, stages 4-group K-chunks (512 K) in the same 23.5 KiB LDS
//   footprint (4 chunks, 256-B cache-line aligned, 2 WGs/CU).
// - Preserves exact int32 WMMA partials and per-128-K group fmaf fold order ->
//   bit-exact (0 diffs) vs Wave 45A ferrite_w45_lm_head_body<8u, false>.
__device__ __forceinline__ void ferrite_w61c_lm_head_wmma_body(FERRITE_W45_LM_HEAD_ARGS) {
    constexpr uint32_t NT = 16u;
    constexpr uint32_t SLOTS = 128u;
    __shared__ __align__(16) int8_t s_x[SLOTS * 136u];
    __shared__ float s_xsc[NT * 16u];
    __shared__ __align__(16) uint16_t s_ws[128u * 16u];
    __shared__ float s_wv[8u * NT];
    __shared__ int32_t s_wi[8u * NT];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint32_t groups = hidden >> 7u;
    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const uint32_t row_block = blockIdx.x * 128u;
    const uint32_t row_base = row_block + wave * 16u;
    const uint32_t stride = (vocab + 31u) / 32u;

    const uint32_t row_base_clamped = min(row_base, vocab - 1u);
    const uint32_t n_wave_rows = (row_base < vocab) ? min(16u, vocab - row_base) : 1u;
    const uint32_t local_row = min(c, n_wave_rows - 1u);
    const int8_t* w_wave_base = w_i8 + static_cast<uint64_t>(row_base_clamped) * hidden;
    const __amdgpu_buffer_rsrc_t w_rsrc =
        ferrite_lm_make_wave_rsrc(w_wave_base, n_wave_rows * hidden);
    const uint32_t w_voff0 = local_row * hidden + h * 8u;

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    if (hidden == 2048u) {
        const uint32_t st = tid >> 4u;
        const uint32_t sg = tid & 15u;
        const uint32_t stok = min(st, t_cnt - 1u);
        s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * 16u + sg];
        const uint32_t r_i = tid >> 1u;
        const uint32_t g0_ws = (tid & 1u) * 8u;
        const uint32_t rs_i = min(row_block + r_i, vocab - 1u);
        *reinterpret_cast<uint4*>(s_ws + r_i * 16u + g0_ws) =
            ferrite_lm_load_nt_u4(w_scales_bf16 + static_cast<uint64_t>(rs_i) * 16u + g0_ws);

        if (t_cnt <= 8u) {
            const uint32_t n_vec = t_cnt << 7u;
            for (uint32_t i = tid; i < n_vec; i += 256u) {
                const uint32_t srow = i >> 7u;
                const uint32_t g = (i >> 3u) & 15u;
                const uint32_t col = (i & 7u) * 16u;
                *reinterpret_cast<uint4*>(s_x + (g * 8u + srow) * 136u + col) =
                    *reinterpret_cast<const uint4*>(
                        x_i8 + (static_cast<uint64_t>(t0) + srow) * 2048u + g * 128u + col);
            }
            __syncthreads();
            const uint32_t c_clamped = min(c, t_cnt - 1u);
            #pragma unroll 1
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint32_t k0 = g * 128u;
                const int8_t* sx_g = s_x + (g * 8u + c_clamped) * 136u;
                ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll 8
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const ferrite_w38_i2v af = ferrite_lm_load_rt_nt_i2v(
                        w_rsrc, w_voff0 + k0 + ks * 16u);
                    const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                        sx_g + ks * 16u + h * 8u);
                    raw = ferrite_w38_i8_step(af, bf, raw);
                }
                const float xsc = s_xsc[c_clamped * 16u + g];
                const uint16_t* ws_row = s_ws + (wave * 16u) * 16u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float wsc = ferrite_bf16_to_f32(ws_row[(h * 8u + j) * 16u + g]);
                    acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
                }
            }
        } else {
            #pragma unroll 1
            for (uint32_t g_base = 0u; g_base < 16u; g_base += 4u) {
                for (uint32_t i = tid; i < NT * 32u; i += 256u) {
                    const uint32_t srow = i >> 5u;
                    const uint32_t gl = (i >> 3u) & 3u;
                    const uint32_t col = (i & 7u) * 16u;
                    const uint32_t smk = min(srow, t_cnt - 1u);
                    *reinterpret_cast<uint4*>(s_x + (gl * NT + srow) * 136u + col) =
                        *reinterpret_cast<const uint4*>(
                            x_i8 + (static_cast<uint64_t>(t0) + smk) * 2048u
                            + (g_base + gl) * 128u + col);
                }
                __syncthreads();
                #pragma unroll 1
                for (uint32_t gl = 0u; gl < 4u; ++gl) {
                    const uint32_t g = g_base + gl;
                    const uint32_t k0 = g * 128u;
                    const int8_t* sx_g = s_x + (gl * NT + c) * 136u;
                    ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll 8
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const ferrite_w38_i2v af = ferrite_lm_load_rt_nt_i2v(
                            w_rsrc, w_voff0 + k0 + ks * 16u);
                        const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                            sx_g + ks * 16u + h * 8u);
                        raw = ferrite_w38_i8_step(af, bf, raw);
                    }
                    const float xsc = s_xsc[c * 16u + g];
                    const uint16_t* ws_row = s_ws + (wave * 16u) * 16u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float wsc = ferrite_bf16_to_f32(ws_row[(h * 8u + j) * 16u + g]);
                        acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
                    }
                }
                __syncthreads();
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t k0 = g * 128u;
            for (uint32_t i = tid; i < NT * 16u; i += 256u) {
                const uint32_t srow = i >> 4u;
                const uint32_t sc = (i & 15u) * 8u;
                const uint32_t smk = min(srow, t_cnt - 1u);
                *reinterpret_cast<uint2*>(s_x + srow * 136u + sc) =
                    *reinterpret_cast<const uint2*>(
                        x_i8 + (static_cast<uint64_t>(t0) + smk) * hidden + k0 + sc);
            }
            if (tid < NT) {
                const uint32_t stok = min(tid, t_cnt - 1u);
                s_xsc[tid] = x_scales[(static_cast<uint64_t>(t0) + stok) * groups + g];
            }
            for (uint32_t i = tid; i < 128u; i += 256u) {
                const uint32_t rs_i = min(row_block + i, vocab - 1u);
                s_ws[i] = ferrite_lm_load_nt_u16(w_scales_bf16 + static_cast<uint64_t>(rs_i) * groups + g);
            }
            __syncthreads();
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 8
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v af = ferrite_lm_load_rt_nt_i2v(
                    w_rsrc, w_voff0 + k0 + ks * 16u);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                    s_x + c * 136u + ks * 16u + h * 8u);
                raw = ferrite_w38_i8_step(af, bf, raw);
            }
            const float xsc = s_xsc[c];
            const uint16_t* ws_row = s_ws + wave * 16u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float wsc = ferrite_bf16_to_f32(ws_row[h * 8u + j]);
                acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
            }
            __syncthreads();
        }
    }

    float bv = -1e30f;
    int32_t bi = -1;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row = row_base + h * 8u + j;
        if (row < vocab && acc[j] > bv) {
            bv = acc[j];
            bi = static_cast<int32_t>(row);
        }
    }
    const float pv = __shfl_xor(bv, 16, 32);
    const float pf = __shfl_xor(static_cast<float>(bi), 16, 32);
    if (pv > bv || (pv == bv && pf < static_cast<float>(bi))) {
        bv = pv;
        bi = static_cast<int32_t>(pf);
    }
    if (h == 0u) {
        s_wv[wave * NT + c] = bv;
        s_wi[wave * NT + c] = bi;
    }
    __syncthreads();
    if (tid < 4u * NT) {
        const uint32_t k = tid >> 4u;
        const uint32_t ct = tid & (NT - 1u);
        float v0 = s_wv[(2u * k) * NT + ct];
        int32_t i0 = s_wi[(2u * k) * NT + ct];
        const float v1 = s_wv[(2u * k + 1u) * NT + ct];
        const int32_t i1 = s_wi[(2u * k + 1u) * NT + ct];
        if (v1 > v0) {
            v0 = v1;
            i0 = i1;
        }
        const uint32_t chunk_id = blockIdx.x * 4u + k;
        if (chunk_id < stride && t0 + ct < t_total) {
            const uint64_t p = (static_cast<uint64_t>(t0) + ct) * stride + chunk_id;
            partial_max_logit[p] = v0;
            partial_argmax_id[p] = i0;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched(FERRITE_W45_LM_HEAD_ARGS) {
    // Wave 61C promotion: K-chunked + coalesced-scale WMMA body (0.74x-0.77x vs pre-61C, 0 diffs).
    ferrite_w61c_lm_head_wmma_body(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

// Wave 55A — the DUAL-M-tile (T_TILE = 32) LM head twin: at T = 32
// grid.y = ceil(T/32) = 1, so the 508 MB output.weight plane is read
// ONCE and EVERY weight-row A fragment feeds BOTH token halves (tokens
// 0..15 / 16..31) through two WMMA accumulator sets. Same 9-argument
// ABI and the same [T, vocab/32] partial-plane contract -> the partial
// logits and ids are bit-exact vs the manifest kernel per token. The
// routed T > 16 entry (the w55a_probe A/B decides).
// Wave 61C Dual-M-Tile (T_TILE = 32) LM head body for hidden == 2048:
// Combines Wave 55A's single weight pass across two 16-token WMMA M-tiles with
// Wave 61C's 4-group K-chunking (8 barriers instead of 32), coalesced uint4
// w_scales pre-staging, and RDNA4 TH_LOAD_RT_NT (aux = 5) MALL bypass.
__device__ __forceinline__ void ferrite_w61c_lm_head_wmma_t32_body(FERRITE_W45_LM_HEAD_ARGS) {
    if (hidden != 2048u) {
        ferrite_w45_lm_head_body<8u, false, true>(x_i8, x_scales, w_i8, w_scales_bf16,
            partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
        return;
    }

    constexpr uint32_t NT = 32u;
    constexpr uint32_t SLOTS = 128u; // 4 groups * 32 tokens = 128 rows (exact 17,408 B)
    __shared__ __align__(16) int8_t s_x[SLOTS * 136u];
    __shared__ float s_xsc[NT * 16u];
    __shared__ __align__(16) uint16_t s_ws[128u * 16u];
    __shared__ float s_wv[8u * NT];
    __shared__ int32_t s_wi[8u * NT];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;

    const uint32_t t0 = ferrite_block_y() * NT;
    const uint32_t t_cnt = min(NT, t_total - t0);
    const uint32_t row_block = blockIdx.x * 128u;
    const uint32_t row_base = row_block + wave * 16u;
    const uint32_t stride = (vocab + 31u) / 32u;

    const uint32_t row_base_clamped = min(row_base, vocab - 1u);
    const uint32_t n_wave_rows = (row_base < vocab) ? min(16u, vocab - row_base) : 1u;
    const uint32_t local_row = min(c, n_wave_rows - 1u);
    const int8_t* w_wave_base = w_i8 + static_cast<uint64_t>(row_base_clamped) * 2048u;
    const __amdgpu_buffer_rsrc_t w_rsrc =
        ferrite_lm_make_wave_rsrc(w_wave_base, n_wave_rows * 2048u);
    const uint32_t w_voff0 = local_row * 2048u + h * 8u;

    float acc[8];
    float acc2[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc[j] = 0.0f;
        acc2[j] = 0.0f;
    }

    // Pre-stage all 32 x 16 activation scales + all 128 x 16 bf16 weight scales once.
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t idx = tid + pass * 256u;
        const uint32_t st = idx >> 4u;
        const uint32_t sg = idx & 15u;
        const uint32_t stok = min(st, t_cnt - 1u);
        s_xsc[idx] = x_scales[(static_cast<uint64_t>(t0) + stok) * 16u + sg];
    }
    const uint32_t r_i = tid >> 1u;
    const uint32_t g0_ws = (tid & 1u) * 8u;
    const uint32_t rs_i = min(row_block + r_i, vocab - 1u);
    *reinterpret_cast<uint4*>(s_ws + r_i * 16u + g0_ws) =
        ferrite_lm_load_nt_u4(w_scales_bf16 + static_cast<uint64_t>(rs_i) * 16u + g0_ws);

    // 4 K-chunk rounds (g_base = 0, 4, 8, 12): 8 barriers total instead of 32.
    #pragma unroll 1
    for (uint32_t g_base = 0u; g_base < 16u; g_base += 4u) {
        for (uint32_t i = tid; i < NT * 32u; i += 256u) {
            const uint32_t srow = i >> 5u;
            const uint32_t gl = (i >> 3u) & 3u;
            const uint32_t col = (i & 7u) * 16u;
            const uint32_t smk = min(srow, t_cnt - 1u);
            *reinterpret_cast<uint4*>(s_x + (gl * NT + srow) * 136u + col) =
                *reinterpret_cast<const uint4*>(
                    x_i8 + (static_cast<uint64_t>(t0) + smk) * 2048u
                    + (g_base + gl) * 128u + col);
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t gl = 0u; gl < 4u; ++gl) {
            const uint32_t g = g_base + gl;
            const uint32_t k0 = g * 128u;
            const int8_t* sx_g0 = s_x + (gl * NT + c) * 136u;
            const int8_t* sx_g1 = s_x + (gl * NT + 16u + c) * 136u;
            ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
            ferrite_w38_i8v raw2 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 8
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const ferrite_w38_i2v af = ferrite_lm_load_rt_nt_i2v(
                    w_rsrc, w_voff0 + k0 + ks * 16u);
                const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                    sx_g0 + ks * 16u + h * 8u);
                const ferrite_w38_i2v bf2 = *reinterpret_cast<const ferrite_w38_i2v*>(
                    sx_g1 + ks * 16u + h * 8u);
                raw = ferrite_w38_i8_step(af, bf, raw);
                raw2 = ferrite_w38_i8_step(af, bf2, raw2);
            }
            const float xsc = s_xsc[c * 16u + g];
            const float xsc2 = s_xsc[(16u + c) * 16u + g];
            const uint16_t* ws_row = s_ws + (wave * 16u) * 16u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float wsc = ferrite_bf16_to_f32(ws_row[(h * 8u + j) * 16u + g]);
                acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
                acc2[j] = fmaf(static_cast<float>(raw2[j]), wsc * xsc2, acc2[j]);
            }
        }
        __syncthreads();
    }

    float bv = -1e30f;
    int32_t bi = -1;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row = row_base + h * 8u + j;
        if (row < vocab && acc[j] > bv) {
            bv = acc[j];
            bi = static_cast<int32_t>(row);
        }
    }
    const float pv = __shfl_xor(bv, 16, 32);
    const float pf = __shfl_xor(static_cast<float>(bi), 16, 32);
    if (pv > bv || (pv == bv && pf < static_cast<float>(bi))) {
        bv = pv;
        bi = static_cast<int32_t>(pf);
    }
    if (h == 0u) {
        s_wv[wave * NT + c] = bv;
        s_wi[wave * NT + c] = bi;
    }

    float bv2 = -1e30f;
    int32_t bi2 = -1;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t row = row_base + h * 8u + j;
        if (row < vocab && acc2[j] > bv2) {
            bv2 = acc2[j];
            bi2 = static_cast<int32_t>(row);
        }
    }
    const float pv2 = __shfl_xor(bv2, 16, 32);
    const float pf2 = __shfl_xor(static_cast<float>(bi2), 16, 32);
    if (pv2 > bv2 || (pv2 == bv2 && pf2 < static_cast<float>(bi2))) {
        bv2 = pv2;
        bi2 = static_cast<int32_t>(pf2);
    }
    if (h == 0u) {
        s_wv[wave * NT + 16u + c] = bv2;
        s_wi[wave * NT + 16u + c] = bi2;
    }
    __syncthreads();

    if (tid < 4u * NT) {
        const uint32_t k = tid >> 5u;
        const uint32_t ct = tid & (NT - 1u);
        float v0 = s_wv[(2u * k) * NT + ct];
        int32_t i0 = s_wi[(2u * k) * NT + ct];
        const float v1 = s_wv[(2u * k + 1u) * NT + ct];
        int32_t i1 = s_wi[(2u * k + 1u) * NT + ct];
        if (v1 > v0) {
            v0 = v1;
            i0 = i1;
        }
        const uint32_t chunk_id = blockIdx.x * 4u + k;
        if (chunk_id < stride && t0 + ct < t_total) {
            const uint64_t p = (static_cast<uint64_t>(t0) + ct) * stride + chunk_id;
            partial_max_logit[p] = v0;
            partial_argmax_id[p] = i0;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched_t32(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w61c_lm_head_wmma_t32_body(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}
// the weight rows are packed u4 nibbles + fp8_e4m3 group scales (one per 64 K). Halves the
// lm_head weight traffic per step (~508 MB i8 -> ~262 MB w4nl for 248K x 2048).
//
// Same 8-wave structure and LDS activation staging as ferrite_lm_head_i8_argmax. Per row each lane
// loads ONE uint4 (16 B = 32 nibbles = 32 weights) per step: 32 lanes x 16 B = 512 B contiguous
// coalesced, and a lane's 16 B stays strictly inside ONE 64-weight scale group
// (g64 = step*16 + (l >> 1)) and therefore inside ONE 128-weight x-scale group (g128 = g64 >> 1).
// hidden = 2048 needs exactly 2 steps. Nibbles decode through the 16-entry LDS codebook
// s_w4lut (zero private-segment spills, no per-nibble branch selects); the g64 scale folds once
// per 32 weights, then ONE wave32_reduce_sum publishes the row score.
extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_w4_vocab(
    const int8_t* __restrict__ x_i8,             // [T, hidden] FWHT-128 rotated i8 activations
    const float* __restrict__ x_scales,          // [T, hidden / 128] per-128-K f32 scales
    const uint8_t* __restrict__ w4_codes,        // [vocab, hidden / 2] packed u4 nibbles
    const uint8_t* __restrict__ w4_e4m3_sc,      // [vocab, hidden / 64] fp8_e4m3 group scales
    float* __restrict__ partial_max_logit,       // [T, n_chunks] stage-1 max logit
    int32_t* __restrict__ partial_argmax_id,     // [T, n_chunks] stage-1 argmax vocab id
    uint32_t hidden,
    uint32_t vocab
) {
    __shared__ __align__(16) int8_t s_x[2048];
    __shared__ float s_xs[32];
    __shared__ float s_w4lut[16];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_id[8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t groups64 = hidden / 64u;

    // w4nl16 codebook: lanes 0..15 decode code `lane` once into LDS (register-only decode
    // without stack arrays; zero private-segment spills).
    if (lane < 16u && wave == 0u) s_w4lut[lane] = ferrite_w4nl_code_to_f32(lane);

    ferrite_lm_head_stage_x(s_x, s_xs, x_i8, x_scales, tok, hidden, groups, tid, blockDim.x);

    float best = -1e30f;
    int32_t best_id = -1;
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r: the tail of the chunk is contiguous
        const uint8_t* wc_row = w4_codes + static_cast<uint64_t>(vocab_id) * (hidden / 2u);
        const uint8_t* ws_row = w4_e4m3_sc + static_cast<uint64_t>(vocab_id) * groups64;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0; step * 1024u < hidden; ++step) {
            // One step = 512 B of packed codes = 1024 weights = 16 x 64-weight groups;
            // 32 lanes x 16 B = 512 B contiguous coalesced (2 iterations for hidden = 2048).
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 wv = *reinterpret_cast<const uint4*>(wc_row + byte0);
            const uint32_t g64 = step * 16u + (lane >> 1);
            const uint32_t g128 = g64 >> 1;
            // The lane's 32 weights start at k0 = g64 * 64 + (lane & 1) * 32 (even lanes own
            // the group's first half, odd lanes the second half), so the lane's 16 B never
            // cross a 64-weight scale group nor a 128-weight x-scale group.
            const uint32_t k0 = g64 * 64u + (lane & 1u) * 32u;
            const float wsc = __builtin_amdgcn_cvt_f32_fp8(static_cast<uint32_t>(ws_row[g64]), 0)
                              * FERRITE_W4NL_SCALE2;
            const float comb = wsc * s_xs[g128];
            // Unpack the 4 words (8 nibbles = 8 weights each) in registers against the LDS
            // activations; each lane reads distinct s_x bytes (no LDS broadcast contention).
            float psum = 0.0f;
            #pragma unroll
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t w32 = (word == 0u) ? wv.x : (word == 1u) ? wv.y
                                 : (word == 2u) ? wv.z : wv.w;
                const uint32_t kbase = k0 + word * 8u;
                #pragma unroll
                for (uint32_t n = 0u; n < 8u; ++n) {
                    const uint32_t code = (w32 >> (n * 4u)) & 0x0Fu;
                    const float wv_f = s_w4lut[code];
                    const uint32_t k = kbase + n;
                    psum = fmaf(wv_f, static_cast<float>(s_x[k]), psum);
                }
            }
            acc = fmaf(psum, comb, acc);
        }
        acc = wave32_reduce_sum(acc);
        if (acc > best) { // strict >: the lowest vocab id wins ties
            best = acc;
            best_id = static_cast<int32_t>(vocab_id);
        }
    }

    // Block-wide argmax across the block's waves.
    if (lane == 0u) {
        s_best_val[wave] = best;
        s_best_id[wave] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmax = -1e30f;
        int32_t gid = -1;
        for (uint32_t w = 0; w < n_waves; ++w) {
            if (s_best_val[w] > gmax) { // ascending waves: ties keep the lowest vocab id
                gmax = s_best_val[w];
                gid = s_best_id[w];
            }
        }
        const uint64_t p = static_cast<uint64_t>(tok) * n_chunks + chunk;
        partial_max_logit[p] = gmax;
        partial_argmax_id[p] = gid;
    }
}

// ============================================================================
// Wave 45A — PROBE-ONLY lm_head WMMA twins (adjacent A/B in w45a_probe
// leg L on the real output.weight [248077, 2048]). Same 9-arg ABI, same
// [T, vocab/32] partial-plane contract, same epilogue -> the partial
// logits and ids are bit-exact vs the manifest WMMA kernel by
// construction (the probe still diffs both planes).
//
//   _ksu4 / _ksu8 — the ks loop at `#pragma unroll 4` / `8` (deeper
//     unroll of the per-lane 8-B strided global A-operand loads).
//   _wstage       — the block's 128-row x 128-K weight tile staged into
//     LDS (coalesced uint4 loads, pitch 144) and the WMMA A operand
//     read from LDS: the fix candidate for the manifest's 292 GB/s
//     (half the scalar twin's ~583 GB/s coalesced stream).
// ============================================================================

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched_ksu4(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w45_lm_head_body<4u, false>(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched_ksu8(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w45_lm_head_body<8u, false>(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8_argmax_batched_wstage(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w45_lm_head_body<2u, true>(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

// ============================================================================
// Wave 61C — PROBE-ONLY pre-61C LM head baseline for w61c_probe A/B.
// ============================================================================

extern "C" __global__ __launch_bounds__(256)
void ferrite_w61c_lm_head_pre(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w45_lm_head_body<8u, false>(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

// ============================================================================
// Wave 68B — PROBE-ONLY LM head baselines and candidates.
// ============================================================================

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68b_lm_head_pre(FERRITE_W45_LM_HEAD_ARGS) {
    ferrite_w61c_lm_head_wmma_body(x_i8, x_scales, w_i8, w_scales_bf16,
        partial_max_logit, partial_argmax_id, hidden, vocab, t_total);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w68b_lm_head_scalar_pre(FERRITE_W45_LM_HEAD_ARGS) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 32];
    __shared__ float s_best_val[8 * 8];
    __shared__ int32_t s_best_id[8 * 8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const int8_t* x_row = x_i8 + tok * hidden;
        const float* xs_row = x_scales + tok * groups;
        int8_t* s_row = s_x + tt * 2048;
        for (uint32_t b = tid * 8u; b < hidden; b += 2048u) {
            *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
        }
        if (tid < groups) s_xs[tt * 32 + tid] = xs_row[tid];
    }
    __syncthreads();

    float best[8];
    int32_t best_id[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        best[tt] = -1e30f;
        best_id[tt] = -1;
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break;
        const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
        const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
        float acc[8];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0u; step * 512u < hidden; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
            const uint32_t g = step * 4u + (lane >> 3);
            const float wsc = ferrite_bf16_to_f32(ws_row[g]);
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                int32_t iacc = 0;
                iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 32 + g] * wsc, acc[tt]);
            }
        }
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            const float score = wave32_reduce_sum(acc[tt]);
            if (score > best[tt]) {
                best[tt] = score;
                best_id[tt] = static_cast<int32_t>(vocab_id);
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            s_best_val[wave * 8u + tt] = best[tt];
            s_best_id[wave * 8u + tt] = best_id[tt];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            float gmax = -1e30f;
            int32_t gid = -1;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                if (s_best_val[w * 8u + tt] > gmax) {
                    gmax = s_best_val[w * 8u + tt];
                    gid = s_best_id[w * 8u + tt];
                }
            }
            const uint64_t p = (static_cast<uint64_t>(t0) + tt) * n_chunks + chunk;
            partial_max_logit[p] = gmax;
            partial_argmax_id[p] = gid;
        }
    }
}

// ============================================================================
// Wave 76A — Two-Stage Screened 4+4 Nibble (sudot4) LM Head (gfx1201).
//
// Replaces the Wave 75B 6+2 bit-straddling unpack (ferrite_i8p_get6: 6-bit
// codes crossing 32-bit word boundaries needed scalar bit-shifts). The
// output.weight (AffineI8Bf16: [248077, 2048] i8 codes + per-128-K bf16
// scales, 508 MiB) is repacked at LOAD time by ferrite_repack_i8_to_bitplanes
// into TWO 4-bit nibble planes over u = q + 128 in [0, 255]:
//   hi plane: H = u >> 4 in [0, 15] — 1024 B/row, 254 MiB total (50% of
//     the 508 MiB i8 plane). The screen reads ONLY this plane.
//   lo plane: L = u & 15 in [0, 15] — 1024 B/row, 254 MiB (kept for
//     symmetry; the exact pass scores survivors from the ORIGINAL i8
//     plane, so neither screen nor exact reads the lo plane).
// Each plane packs 8 consecutive codes per uint32 (the brief's option-B
// layout): byte j holds code j in its LOW nibble and code j+4 in its HIGH
// nibble, so one word unpacks into two contiguous sudot4 operands with
// TWO instructions — zero scalar shifts, zero bit-straddling, full
// 4-codes/instruction speed:
//   w0 = w & 0x0F0F0F0F         // codes k0..k3, one per byte
//   w1 = (w >> 4) & 0x0F0F0F0F  // codes k4..k7, one per byte
// and both operands pair byte-wise with the lane's contiguous uint4 x
// loads (xv.x = x0..x3 pairs w0, xv.y = x4..x7 pairs w1).
//
// Stage 1 — ferrite_lm_head_i8p_screen reads ONLY the hi plane (+ scales).
// Per 128-K group the interval is exact integer math:
//   sum_{k in g} q[k] x[k] = 16 * c_hi + sum_{k in g} L[k] x[k] - 128 sum_g x,
//   c_hi = sum H x is an exact int32 (|c_hi| <= 15*127*128 << 2^20; the
//   8 in-group lanes reduce with the exact in-group butterfly), and L in
//   [0, 15] puts sum L x in [15 sum_{x<0} x, 15 sum_{x>0} x] — the same
//   bounded-term trick the 6+2 screen used for its 2-bit low plane (the
//   interval is 5x wider than 6+2's, the trade the brief accepts).
// The kernel folds the per-group endpoints into the per-token logit
// interval with the SAME per-group f32 chain shape the exact kernel uses,
// widened by one f32 ulp (floor the lower, ceil the upper) so the exact
// kernel's fold always lands inside [lower, upper]. It writes each row's
// f32 UPPER bound to lm_head_i8p_upper [T, vocab], each chunk's per-token
// max UPPER to lm_head_i8p_chunk_upper [T, ceil(vocab/32)] (248 KiB at
// T = 8, vs the 8 MiB per-row plane — the exact kernel's 1-load chunk
// skip), and folds each token's max f32 LOWER bound into lm_head_i8p_state
// [T] with one u32 atomicMax of the mapped float-ordered bits (the
// zero-filled startup plane maps below every finite value, so it needs no
// explicit init).
//
// Stage 2 — ferrite_lm_head_i8p_exact (second launch, same grid): every block
// first reads the per-token thresholds and the chunk's per-token max upper
// (<= 8 + 8 scalar loads); when NO token survives the chunk the block
// returns before staging activations or touching any weight (~95% of
// chunks at the realistic survivor rate). Otherwise it scores each
// surviving row of its 32-row chunk with
// ferrite_lm_head_i8_argmax_batched_scalar's chain VERBATIM (same step order,
// sudot4/fmaf folds, wave32_reduce_sum, strict > so the lowest vocab id
// wins ties) and writes the same [T, vocab/32] partial planes. The true
// argmax row always survives (upper >= exact logit >= max_lower), so the
// global argmax is bit-exact; a chunk whose scalar max row was screened
// out keeps its surviving rows' max (the host reduce and the w75b probe
// compare the argmax and the winner chunk, not the full plane). The last
// reader per token resets state[t] and the done counter for the next step
// (stream order: screen -> exact -> next screen; the zero-filled startup
// value doubles as the reset value).
// ============================================================================

// Wave 76A nibble unpack: one uint32 holds 8 consecutive u4 codes of a
// plane (byte j = code j in its LOW nibble, code j+4 in its HIGH nibble).
// Two mask instructions give the two contiguous sudot4 operand words (4
// codes each, one byte per code; the operands are UNSIGNED —
// sudot4(false, w, true, x, ...)). Operand order pairs with the lane's
// uint4 x load: op[0] <-> xv.x, op[1] <-> xv.y, op[2] <-> xv.z,
// op[3] <-> xv.w.
__device__ __forceinline__ void ferrite_i8p_unpack16(uint32_t w0, uint32_t w1, uint32_t (&op)[4]) {
    op[0] = w0 & 0x0F0F0F0Fu;
    op[1] = (w0 >> 4) & 0x0F0F0F0Fu;
    op[2] = w1 & 0x0F0F0F0Fu;
    op[3] = (w1 >> 4) & 0x0F0F0F0Fu;
}

// Mapped-float u32 ordering for the state atomicMax (monotone over ALL
// f32: positives keep their bits with the sign set, negatives are
// complemented). The zero-filled startup plane (and the zero reset) maps
// below every finite value, so neither needs an explicit init.
__device__ __forceinline__ uint32_t ferrite_i8p_map_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// f32 endpoints widened by one ulp in the conservative direction (the
// lower floors, the upper ceils; +-inf / NaN pass through).
__device__ __forceinline__ float ferrite_i8p_floor_f32(float v) {
    const uint32_t b = __float_as_uint(v);
    if ((b & 0x7F800000u) == 0x7F800000u || b == 0u) return v;
    return __uint_as_float((b & 0x80000000u) ? (b + 1u) : (b - 1u));
}
__device__ __forceinline__ float ferrite_i8p_ceil_f32(float v) {
    const uint32_t b = __float_as_uint(v);
    if ((b & 0x7F800000u) == 0x7F800000u || b == 0u) return v;
    return __uint_as_float((b & 0x80000000u) ? (b - 1u) : (b + 1u));
}

// ---------------------------------------------------------------------------
// Load-time repack: one wave per vocab row. The lane reads its 16 codes per
// step (4 steps cover hidden = 2048, coalesced 512-B runs like the scalar
// head), rebuilds u = q + 128, and writes the option-B nibble words: for
// codes k0..k7 of a group, byte j = (H(k_{j+4}) << 4) | H(k_j) with
// H = u >> 4 (hi plane) / L = u & 15 (lo plane). A lane's 8 output bytes
// are one uint2 store; the wave's 32 lanes cover 256 contiguous bytes per
// step (coalesced). Grid: (ceil(vocab / 8), 1, 1), block 256 (8 waves).
// The original i8 plane is never written.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_repack_i8_to_bitplanes(
    const int8_t* __restrict__ w_i8,        // [vocab, hidden] i8 codes
    uint8_t* __restrict__ planes,           // [vocab][hidden] hi plane || lo plane
    uint32_t hidden,
    uint32_t vocab
) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    if (row >= vocab) return;
    const uint32_t plane_row_bytes = hidden / 2u;  // 1024 at hidden = 2048
    const int8_t* src = w_i8 + static_cast<uint64_t>(row) * hidden;
    uint8_t* dst_hi = planes + static_cast<uint64_t>(row) * plane_row_bytes;
    uint8_t* dst_lo = planes + static_cast<uint64_t>(vocab) * plane_row_bytes
                     + static_cast<uint64_t>(row) * plane_row_bytes;
    const uint32_t n_steps = hidden / 512u;            // 4 at hidden = 2048
    #pragma unroll 1
    for (uint32_t step = 0u; step < n_steps; ++step) {
        const uint32_t byte0 = step * 512u + lane * 16u;
        const uint4 wv = *reinterpret_cast<const uint4*>(src + byte0);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        // u = q + 128 per byte (XOR 0x80 on the two's-complement byte).
        uint32_t u[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            u[i] = ((words[i >> 2] >> (8u * (i & 3u))) & 0xFFu) ^ 0x80u;
        }
        // Option-B nibble words: byte j = (code_{j+4} << 4) | code_j over
        // the 8-code group; 2 words per plane per lane.
        uint32_t hi[2] = {0u, 0u};
        uint32_t lo[2] = {0u, 0u};
        #pragma unroll
        for (uint32_t grp = 0u; grp < 2u; ++grp) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c0 = u[grp * 8u + j];
                const uint32_t c1 = u[grp * 8u + j + 4u];
                hi[grp] |= ((c0 >> 4u) | ((c1 >> 4u) << 4u)) << (8u * j);
                lo[grp] |= ((c0 & 15u) | ((c1 & 15u) << 4u)) << (8u * j);
            }
        }
        const uint32_t ob = byte0 / 2u;                // 8-B window offset
        uint32_t* dh = reinterpret_cast<uint32_t*>(dst_hi + ob);
        dh[0] = hi[0];
        dh[1] = hi[1];
        uint32_t* dl = reinterpret_cast<uint32_t*>(dst_lo + ob);
        dl[0] = lo[0];
        dl[1] = lo[1];
    }
}

// ---------------------------------------------------------------------------
// Stage 1 — the screen. Grid (ceil(vocab / 32), ceil(T / 8), 1), block 256
// (8 waves; one wave per 4 vocab rows of the chunk, T_TILE = 8 like the
// scalar batched twin). Reads ONLY the hi nibble plane: per (row, group,
// token) it folds the exact int32 c_hi = sum H x with two unsigned sudot4
// operand streams (one uint32 -> two operand words, zero scalar shifts),
// reduces the 8 lanes of each group with the in-group float butterfly
// (exact: |c_hi| <= 15 * 127 * 128 << 2^20), converts the per-group
// endpoints (16 c_hi - 128 sum x +- the 15-bounded lo term) with the
// one-ulp margin, folds them into the per-token logit interval, writes the
// row's UPPER bound to upper[t][vocab] and the chunk's per-token max
// UPPER to chunk_upper[t][chunk], and folds the mapped LOWER bound into
// state[t] with one u32 atomicMax per (row, token).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8p_screen(
    const int8_t* __restrict__ x_i8,             // [T, hidden] i8 activations
    const float* __restrict__ x_scales,          // [T, hidden / 128] f32
    const uint8_t* __restrict__ w_hi,            // [vocab, hidden/2] hi nibbles
    const uint16_t* __restrict__ w_scales_bf16,  // [vocab, hidden / 128] bf16
    float* __restrict__ upper,                   // [T, vocab] f32 upper bounds
    float* __restrict__ chunk_upper,             // [T, ceil(vocab/32)] chunk max
    uint32_t* __restrict__ state,                // [T] mapped max_lower bits
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 32];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;
    const uint32_t groups = hidden / 128u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);
    const uint32_t hi_row_bytes = hidden / 2u;

    // Cooperative staging of the tile's activation rows + scales (the
    // scalar batched twin's staging, verbatim geometry).
    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint64_t tok = static_cast<uint64_t>(t0) + tt;
        const int8_t* x_row = x_i8 + tok * hidden;
        const float* xs_row = x_scales + tok * groups;
        int8_t* s_row = s_x + tt * 2048;
        for (uint32_t b = tid * 8u; b < hidden; b += 2048u) {
            *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
        }
        if (tid < groups) s_xs[tt * 32 + tid] = xs_row[tid];
    }
    __syncthreads();

    // Per-(token, group) interval offsets, computed ONCE per block (they
    // depend only on x): wave w reduces token w's 16 groups; each group's
    // 128 x codes split over 8 lanes x 16 contiguous codes. The lo term
    // is bounded by L in [0, 15]:
    // sum_{x<0} x = (sum - sumabs) / 2, sum_{x>0} x = (sum + sumabs) / 2.
    __shared__ int s_off[8 * 16 * 2];  // [tt][g] -> (off_lo, off_hi)
    if (wave < t_cnt) {
        const uint32_t tt = wave;
        #pragma unroll
        for (uint32_t g = 0u; g < 16u; ++g) {
            int sumx = 0, sumabsx = 0;
            const int8_t* s_g = s_x + tt * 2048 + g * 128 + (lane & 7u) * 16;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const int v = static_cast<int>(s_g[i]);
                sumx += v;
                sumabsx += v < 0 ? -v : v;
            }
            // 8-lane in-group reduce (xor 1/2/4 stays inside the octet).
            #pragma unroll
            for (uint32_t o = 1u; o <= 4u; o <<= 1u) {
                sumx += __shfl_xor(sumx, o, 32);
                sumabsx += __shfl_xor(sumabsx, o, 32);
            }
            if ((lane & 7u) == 0u) {
                s_off[(tt * 16u + g) * 2u] = -128 * sumx + 15 * ((sumx - sumabsx) / 2);
                s_off[(tt * 16u + g) * 2u + 1u] = -128 * sumx + 15 * ((sumx + sumabsx) / 2);
            }
        }
    }
    __syncthreads();

    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r: the tail is contiguous
        const uint8_t* hi_row = w_hi + static_cast<uint64_t>(vocab_id) * hi_row_bytes;
        const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;

        // The row's exact int32 group dots: each lane loads its 16 codes
        // (8 B = 2 uint32 = one uint2) of group g8 + 4*step, unpacks them
        // into four unsigned sudot4 operand words (two masks per word,
        // zero scalar shifts) and folds each staged token's dot with the
        // same operand words; the group's 8 h-lanes then reduce with the
        // in-group butterfly.
        float lo_acc[8];
        float hi_acc[8];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            lo_acc[tt] = 0.0f;
            hi_acc[tt] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step * 512u < hidden; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint2 wv = *reinterpret_cast<const uint2*>(hi_row + byte0 / 2u);
            uint32_t op[4];
            ferrite_i8p_unpack16(wv.x, wv.y, op);
            const uint32_t g = step * 4u + (lane >> 3u);   // the lane's 128-K group
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                int iacc = 0;
                iacc = __builtin_amdgcn_sudot4(false, op[0], true, xv.x, iacc, false);
                iacc = __builtin_amdgcn_sudot4(false, op[1], true, xv.y, iacc, false);
                iacc = __builtin_amdgcn_sudot4(false, op[2], true, xv.z, iacc, false);
                iacc = __builtin_amdgcn_sudot4(false, op[3], true, xv.w, iacc, false);
                // In-group (8-lane) butterfly: exact for |c_hi| <= 2^20.
                #pragma unroll
                for (uint32_t o = 1u; o <= 4u; o <<= 1u) {
                    iacc += __shfl_xor(iacc, static_cast<int>(o), 32);
                }
                const float comb = s_xs[tt * 32 + g] * ferrite_bf16_to_f32(ws_row[g]);
                const int off_lo = s_off[(tt * 16u + g) * 2u];
                const int off_hi = s_off[(tt * 16u + g) * 2u + 1u];
                const float lo_f = ferrite_i8p_floor_f32(
                    static_cast<float>(16 * iacc + off_lo) * comb);
                const float hi_f = ferrite_i8p_ceil_f32(
                    static_cast<float>(16 * iacc + off_hi) * comb);
                lo_acc[tt] += lo_f;
                hi_acc[tt] += hi_f;
            }
        }
        // Cross-quarter fold: each lane's lo_acc/hi_acc holds its quarter's
        // 4-group endpoint sum (g = step*4 + lane>>3); xor 8/16 sums the
        // four quarters (the octet's lanes agree bit-for-bit, so every lane
        // ends with the row's full per-token interval). The one-ulp margins
        // were applied per group above; a final margin widens the folded
        // endpoints so the exact kernel's fmaf fold chain always lands
        // inside [lower, upper].
        #pragma unroll
        for (uint32_t o = 8u; o <= 16u; o <<= 1u) {
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                lo_acc[tt] += __shfl_xor(lo_acc[tt], static_cast<int>(o), 32);
                hi_acc[tt] += __shfl_xor(hi_acc[tt], static_cast<int>(o), 32);
            }
        }
        // Lane tt (< t_cnt) writes token t0+tt's row upper bound and folds
        // the mapped lower into state[t] with one u32 atomicMax (the
        // mapped ordering is monotone over all f32; the zero-filled
        // startup plane maps below every finite value).
        if (lane < 8u && lane < t_cnt) {
            const uint32_t tt = lane;
            const float lo_v = ferrite_i8p_floor_f32(lo_acc[tt]);
            const float hi_v = ferrite_i8p_ceil_f32(hi_acc[tt]);
            upper[(static_cast<uint64_t>(t0) + tt) * vocab + vocab_id] = hi_v;
            atomicMax(state + t0 + tt, ferrite_i8p_map_f32(lo_v));
        }
    }

    // Per-(token, chunk) max UPPER: the exact kernel's 1-load chunk skip.
    // Threads 0..t_cnt-1 each reduce their token's 32 row uppers (written
    // by THIS block's r loop above; the barrier makes them visible). Tail
    // rows past vocab were never stored — mask them to -1e30.
    __syncthreads();
    if (tid < t_cnt) {
        const uint32_t tt = tid;
        float m = -1e30f;
        #pragma unroll
        for (uint32_t rr = 0u; rr < 32u; ++rr) {
            const uint32_t vid = chunk * 32u + rr;
            const float v = (vid < vocab)
                ? upper[(static_cast<uint64_t>(t0) + tt) * vocab + vid]
                : -1e30f;
            if (v > m) m = v;
        }
        chunk_upper[(static_cast<uint64_t>(t0) + tt) * n_chunks + chunk] = m;
    }
}

// ---------------------------------------------------------------------------
// Stage 2 — the exact pass. Grid (ceil(vocab / 32), ceil(T / 8), 1), block
// 256 (8 waves; one wave per 4 vocab rows, T_TILE = 8). Wave 76A: the
// block FIRST reads the per-token thresholds and the screen's per-(token,
// chunk) max upper (<= 8 + 8 scalar loads); when no token survives the
// chunk the block skips staging and every weight read, publishing its
// -1e30 / -1 partials like the all-screened-out path. Otherwise it reads
// the token's threshold from the state plane and scores every surviving
// row of its chunk with ferrite_lm_head_i8_argmax_batched_scalar's chain
// VERBATIM (the original i8 plane — zero decode cost, bit-exact by
// construction), writing the same [T, vocab/32] partial planes. The last
// reader per token resets the state plane and the done counter for the
// next step (stream order: screen -> exact -> next screen; the zero-filled
// startup value doubles as the reset value).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_lm_head_i8p_exact(
    const int8_t* __restrict__ x_i8,             // [T, hidden] i8 activations
    const float* __restrict__ x_scales,          // [T, hidden / 128] f32
    const int8_t* __restrict__ w_i8,             // [vocab, hidden] ORIGINAL i8 codes
    const uint16_t* __restrict__ w_scales_bf16,  // [vocab, hidden / 128] bf16
    const float* __restrict__ upper,             // [T, vocab] stage-1 upper bounds
    const float* __restrict__ chunk_upper,       // [T, vocab/32] chunk max uppers
    const uint32_t* __restrict__ state,          // [T] mapped max_lower bits
    uint32_t* __restrict__ done,                 // [T] reader count (reset by last)
    float* __restrict__ partial_max_logit,       // [T, vocab/32] stage-2 partials
    int32_t* __restrict__ partial_argmax_id,     // [T, vocab/32] stage-2 ids
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[8 * 2048];
    __shared__ float s_xs[8 * 32];
    __shared__ float s_thr[8];      // [token] max_lower (unmapped)
    __shared__ float s_best_val[8 * 8]; // [wave][token]
    __shared__ int32_t s_best_id[8 * 8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = blockDim.x >> 5u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t t0 = ferrite_block_y() * 8u;
    const uint32_t t_cnt = min(8u, t_total - t0);

    // Wave 76A chunk skip: the chunk is alive when SOME token's max upper
    // reaches that token's threshold (the screen's per-(token, chunk)
    // max upper is exact for this test: a row survives iff
    // upper[t][row] >= thr[t], so the chunk max decides the whole chunk
    // with one scalar load per token). Uniform across the block (every
    // thread loads the same words), so the barrier below never diverges.
    bool chunk_alive = false;
    for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
        const uint32_t m = state[t0 + tt];
        // Inverse of ferrite_i8p_map_f32: sign set -> positive, else ~m.
        const float thr = (m & 0x80000000u)
            ? __uint_as_float(m & 0x7FFFFFFFu)
            : __uint_as_float(~m);
        if (chunk_upper[(static_cast<uint64_t>(t0) + tt) * n_chunks + chunk] >= thr) {
            chunk_alive = true;
        }
    }

    float best[8];
    int32_t best_id[8];
    #pragma unroll
    for (uint32_t tt = 0u; tt < 8u; ++tt) {
        best[tt] = -1e30f;
        best_id[tt] = -1;
    }

    if (chunk_alive) {
        // Stage the tile's activations + scales (verbatim scalar-twin
        // geometry) and read the per-token thresholds.
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            const uint64_t tok = static_cast<uint64_t>(t0) + tt;
            const int8_t* x_row = x_i8 + tok * hidden;
            const float* xs_row = x_scales + tok * groups;
            int8_t* s_row = s_x + tt * 2048;
            for (uint32_t b = tid * 8u; b < hidden; b += 2048u) {
                *reinterpret_cast<uint2*>(s_row + b) = *reinterpret_cast<const uint2*>(x_row + b);
            }
            if (tid < groups) s_xs[tt * 32 + tid] = xs_row[tid];
            if (tid < t_cnt) {
                const uint32_t m = state[t0 + tid];
                s_thr[tid] = (m & 0x80000000u)
                    ? __uint_as_float(m & 0x7FFFFFFFu)
                    : __uint_as_float(~m);
            }
        }
        __syncthreads();
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break;
        // Survivor filter: the row enters the exact score when its upper
        // bound reaches the token's max lower (the argmax row always does).
        uint32_t surv = 0u;
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            if (tt < t_cnt
                && upper[(static_cast<uint64_t>(t0) + tt) * vocab + vocab_id] >= s_thr[tt]) {
                surv |= 1u << tt;
            }
        }
        if (surv == 0u) continue;
        const int8_t* w_row = w_i8 + static_cast<uint64_t>(vocab_id) * hidden;
        const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(vocab_id) * groups;
        float acc[8];
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) acc[tt] = 0.0f;
        // The scalar twin's step chain verbatim (coalesced uint4 weight
        // loads, per-group sudot4 x4, one fmaf fold per group).
        #pragma unroll 1
        for (uint32_t step = 0u; step * 512u < hidden; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
            const uint32_t g = step * 4u + (lane >> 3);
            const float wsc = ferrite_bf16_to_f32(ws_row[g]);
            #pragma unroll
            for (uint32_t tt = 0u; tt < 8u; ++tt) {
                if ((surv & (1u << tt)) == 0u) continue;
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + tt * 2048 + byte0);
                int32_t iacc = 0;
                iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                acc[tt] = fmaf(static_cast<float>(iacc), s_xs[tt * 32 + g] * wsc, acc[tt]);
            }
        }
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            if ((surv & (1u << tt)) == 0u) continue;
            const float score = wave32_reduce_sum(acc[tt]);
            if (score > best[tt]) { // strict >: the lowest vocab id wins ties
                best[tt] = score;
                best_id[tt] = static_cast<int32_t>(vocab_id);
            }
        }
    }
    } // end if (chunk_alive) — skipped chunks publish their -1e30 / -1
      // partials through the epilogue below (the w75b all-screened-out
      // contract: the host reduce compares argmax, not the full plane).

    // Block-wide argmax across the block's waves, per token (verbatim).
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < 8u; ++tt) {
            s_best_val[wave * 8u + tt] = best[tt];
            s_best_id[wave * 8u + tt] = best_id[tt];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t tt = 0u; tt < t_cnt; ++tt) {
            float gmax = -1e30f;
            int32_t gid = -1;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                if (s_best_val[w * 8u + tt] > gmax) {
                    gmax = s_best_val[w * 8u + tt];
                    gid = s_best_id[w * 8u + tt];
                }
            }
            const uint64_t p = (static_cast<uint64_t>(t0) + tt) * n_chunks + chunk;
            partial_max_logit[p] = gmax;
            partial_argmax_id[p] = gid;
        }
    }
    // Last-reader reset: every chunk block adds 1 per token of its tile;
    // the adder that sees gridDim.x - 1 is the last reader (all others
    // read the state plane before their add), so it resets both words for
    // the next step.
    if (tid < t_cnt) {
        __threadfence();
        const uint32_t old = atomicAdd(&done[t0 + tid], 1u);
        if (old == gridDim.x - 1u) {
            done[t0 + tid] = 0u;
            // The state word is the screen's atomicMax target; reset it to
            // the zero-filled startup value (maps below every finite logit).
            *const_cast<uint32_t*>(state + t0 + tid) = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 87 — Stage-2 on-GPU greedy argmax reduction across stage-1 chunk
// partials ([t_total, n_chunks] -> [t_total]), matching `reduce_lm_head_partials`:
// skips NaN logits and negative ids, resolves exact ties in favor of the
// lowest vocab id, and emits (-INFINITY, -1) when no valid candidate exists.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ferrite_w87_argmax_update(
    float& best_v,
    int32_t& best_id,
    float cand_v,
    int32_t cand_id
) {
    if (!isnan(cand_v) && cand_id >= 0) {
        if (best_id < 0 || cand_v > best_v || (cand_v == best_v && cand_id < best_id)) {
            best_v = cand_v;
            best_id = cand_id;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w87_lm_head_reduce_argmax(
    const float* __restrict__ partial_logits,   // [t_total, n_chunks]
    const int32_t* __restrict__ partial_ids,    // [t_total, n_chunks]
    float* __restrict__ out_logits,             // [t_total]
    int32_t* __restrict__ out_ids,              // [t_total]
    uint32_t n_chunks,                          // 7753
    uint32_t t_total                            // 1..=8 (or any T)
) {
    const uint32_t t = blockIdx.x;
    if (t >= t_total) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;

    const uint64_t row_off = static_cast<uint64_t>(t) * n_chunks;
    const float* __restrict__ row_logits = partial_logits + row_off;
    const int32_t* __restrict__ row_ids = partial_ids + row_off;

    float best_v = -INFINITY;
    int32_t best_id = -1;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        ferrite_w87_argmax_update(best_v, best_id, row_logits[c], row_ids[c]);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oid = __shfl_xor(best_id, off, 32);
        ferrite_w87_argmax_update(best_v, best_id, ov, oid);
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0u) {
        s_v[wave] = best_v;
        s_id[wave] = best_id;
    }
    __syncthreads();

    if (wave == 0u) {
        float wv = (lane < 8u) ? s_v[lane] : -INFINITY;
        int32_t wid = (lane < 8u) ? s_id[lane] : -1;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 32);
            const int32_t oid = __shfl_xor(wid, off, 32);
            ferrite_w87_argmax_update(wv, wid, ov, oid);
        }
        if (lane == 0u) {
            out_logits[t] = wv;
            out_ids[t] = wid;
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 88 — Stage-2 on-GPU Top-64 reduction across stage-1 chunk partials
// ([batch_t, n_chunks] -> [batch_t, 64] sorted descending + optional slot-0
// argmax [batch_t]), matching `lm_head_topk_from_last_step` and
// `ferrite_w87_lm_head_reduce_argmax`: skips NaN logits and negative ids, resolves
// exact logit ties in favor of the lowest vocab id, and pads unused tail slots
// with (-INFINITY, -1).
// ---------------------------------------------------------------------------
template <uint32_t D>
__device__ __forceinline__ float ferrite_w88_xor_f(float v) {
    if constexpr (D == 1u) {
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
    } else if constexpr (D == 2u) {
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
    } else if constexpr (D == 4u) {
        return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
    } else if constexpr (D == 8u) {
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
    } else if constexpr (D == 16u) {
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __shfl_xor(v, static_cast<int>(D), 32);
    }
}

template <uint32_t D>
__device__ __forceinline__ int32_t ferrite_w88_xor_i32(int32_t v) {
    if constexpr (D == 1u) {
        return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xFu, 0xFu, false);
    } else if constexpr (D == 2u) {
        return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xFu, 0xFu, false);
    } else if constexpr (D == 4u) {
        return __builtin_amdgcn_permlane16(0, v, 0x32107654u, 0xBA98FEDCu, false, false);
    } else if constexpr (D == 8u) {
        return __builtin_amdgcn_mov_dpp(v, 0x128, 0xFu, 0xFu, false);
    } else if constexpr (D == 16u) {
        return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xFEDCBA98u, false, false);
    } else {
        return __shfl_xor(v, static_cast<int>(D), 32);
    }
}

// Strict descending total order on sanitized (logit, id) pairs:
// sentinels always have id < 0 and lose to every valid entry (id >= 0).
__device__ __forceinline__ bool ferrite_w88_beats(
    float av, int32_t aid, float bv, int32_t bid
) {
    if (aid < 0) return false;
    if (bid < 0) return true;
    return (av > bv) || (av == bv && aid < bid);
}

template <uint32_t K, uint32_t J>
__device__ __forceinline__ void ferrite_w88_bm_step32(
    float& v, int32_t& id, uint32_t lane
) {
    const float pv = ferrite_w88_xor_f<J>(v);
    const int32_t pi = ferrite_w88_xor_i32<J>(id);
    const bool want_better = (((lane & K) == 0u) == ((lane & J) == 0u));
    const bool take_p = want_better
        ? ferrite_w88_beats(pv, pi, v, id)
        : ferrite_w88_beats(v, id, pv, pi);
    if (take_p) {
        v = pv;
        id = pi;
    }
}

__device__ __forceinline__ void ferrite_w88_sort32_desc(
    float& v, int32_t& id, uint32_t lane
) {
    ferrite_w88_bm_step32<2u, 1u>(v, id, lane);
    ferrite_w88_bm_step32<4u, 2u>(v, id, lane);
    ferrite_w88_bm_step32<4u, 1u>(v, id, lane);
    ferrite_w88_bm_step32<8u, 4u>(v, id, lane);
    ferrite_w88_bm_step32<8u, 2u>(v, id, lane);
    ferrite_w88_bm_step32<8u, 1u>(v, id, lane);
    ferrite_w88_bm_step32<16u, 8u>(v, id, lane);
    ferrite_w88_bm_step32<16u, 4u>(v, id, lane);
    ferrite_w88_bm_step32<16u, 2u>(v, id, lane);
    ferrite_w88_bm_step32<16u, 1u>(v, id, lane);
    ferrite_w88_bm_step32<32u, 16u>(v, id, lane);
    ferrite_w88_bm_step32<32u, 8u>(v, id, lane);
    ferrite_w88_bm_step32<32u, 4u>(v, id, lane);
    ferrite_w88_bm_step32<32u, 2u>(v, id, lane);
    ferrite_w88_bm_step32<32u, 1u>(v, id, lane);
}

template <uint32_t J>
__device__ __forceinline__ void ferrite_w88_merge_step_desc(
    float& v, int32_t& id, uint32_t lane
) {
    const float pv = ferrite_w88_xor_f<J>(v);
    const int32_t pi = ferrite_w88_xor_i32<J>(id);
    const bool take_p = ((lane & J) == 0u)
        ? ferrite_w88_beats(pv, pi, v, id)
        : ferrite_w88_beats(v, id, pv, pi);
    if (take_p) {
        v = pv;
        id = pi;
    }
}

__device__ __forceinline__ void ferrite_w88_bitonic_merge64_desc(
    float& v0, int32_t& id0, float& v1, int32_t& id1, uint32_t lane
) {
    if (ferrite_w88_beats(v1, id1, v0, id0)) {
        const float tv = v0; v0 = v1; v1 = tv;
        const int32_t ti = id0; id0 = id1; id1 = ti;
    }
    ferrite_w88_merge_step_desc<16u>(v0, id0, lane);
    ferrite_w88_merge_step_desc<16u>(v1, id1, lane);
    ferrite_w88_merge_step_desc<8u>(v0, id0, lane);
    ferrite_w88_merge_step_desc<8u>(v1, id1, lane);
    ferrite_w88_merge_step_desc<4u>(v0, id0, lane);
    ferrite_w88_merge_step_desc<4u>(v1, id1, lane);
    ferrite_w88_merge_step_desc<2u>(v0, id0, lane);
    ferrite_w88_merge_step_desc<2u>(v1, id1, lane);
    ferrite_w88_merge_step_desc<1u>(v0, id0, lane);
    ferrite_w88_merge_step_desc<1u>(v1, id1, lane);
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w88_lm_head_reduce_topk64(
    const float* __restrict__ partial_logits,   // [T, n_chunks]
    const int32_t* __restrict__ partial_ids,    // [T, n_chunks]
    float* __restrict__ out_topk_logits,        // [T, 64] (sorted descending; unused slots = -INFINITY)
    int32_t* __restrict__ out_topk_ids,         // [T, 64] (sorted descending; unused slots = -1)
    float* __restrict__ out_argmax_logits,      // [T] (nullable; if non-null writes slot 0 = exact argmax!)
    int32_t* __restrict__ out_argmax_ids,       // [T] (nullable; if non-null writes slot 0 = exact argmax id!)
    uint32_t n_chunks,
    uint32_t batch_t
) {
    const uint32_t t = blockIdx.x;
    if (t >= batch_t) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5u));
    const uint32_t lane = tid & 31u;

    const uint64_t row_off = static_cast<uint64_t>(t) * n_chunks;
    const float* __restrict__ row_logits = partial_logits + row_off;
    const int32_t* __restrict__ row_ids = partial_ids + row_off;

    // Each wave maintains its exact sorted top-64 in 2 register pairs:
    // (v0, id0) = ranks 0..31 descending, (v1, id1) = ranks 32..63 descending.
    float v0 = -INFINITY;
    int32_t id0 = -1;
    float v1 = -INFINITY;
    int32_t id1 = -1;

    for (uint32_t c_base = wave * 32u; c_base < n_chunks; c_base += 256u) {
        const uint32_t c = c_base + lane;
        float cv = -INFINITY;
        int32_t cid = -1;
        if (c < n_chunks) {
            cv = row_logits[c];
            cid = row_ids[c];
            if (isnan(cv) || cid < 0) {
                cv = -INFINITY;
                cid = -1;
            }
        }

        const float thresh_v = __shfl(v1, 31, 32);
        const int32_t thresh_id = __shfl(id1, 31, 32);
        const uint32_t mask = static_cast<uint32_t>(
            __ballot(ferrite_w88_beats(cv, cid, thresh_v, thresh_id)));
        if (mask != 0u) {
            ferrite_w88_sort32_desc(cv, cid, lane);
            // Reverse sorted 32-elem candidate array via lane ^ 31 and merge
            // into the lower half (v1, id1); v0 already beats implicit sentinels.
            const float rcv = __shfl_xor(cv, 31, 32);
            const int32_t rcid = __shfl_xor(cid, 31, 32);
            if (ferrite_w88_beats(rcv, rcid, v1, id1)) {
                v1 = rcv;
                id1 = rcid;
            }
            ferrite_w88_bitonic_merge64_desc(v0, id0, v1, id1, lane);
        }
    }

    // 3-step LDS tree merge across the 8 waves (8 -> 4 -> 2 -> 1), 3584 B LDS.
    __shared__ float s_v[448];
    __shared__ int32_t s_id[448];
    #pragma unroll
    for (uint32_t round = 0u; round < 3u; ++round) {
        const uint32_t stride = 4u >> round;
        const uint32_t off = (round == 0u) ? 0u : ((round == 1u) ? 256u : 384u);
        if (wave >= stride && wave < 2u * stride) {
            const uint32_t base = off + (wave - stride) * 64u;
            s_v[base + lane] = v0;
            s_id[base + lane] = id0;
            s_v[base + 32u + lane] = v1;
            s_id[base + 32u + lane] = id1;
        }
        __syncthreads();
        if (wave < stride) {
            const uint32_t base = off + wave * 64u;
            const uint32_t rev_lane = 31u - lane;
            const float rb1_v = s_v[base + 32u + rev_lane];
            const int32_t rb1_id = s_id[base + 32u + rev_lane];
            const float rb0_v = s_v[base + rev_lane];
            const int32_t rb0_id = s_id[base + rev_lane];
            if (ferrite_w88_beats(rb1_v, rb1_id, v0, id0)) {
                v0 = rb1_v;
                id0 = rb1_id;
            }
            if (ferrite_w88_beats(rb0_v, rb0_id, v1, id1)) {
                v1 = rb0_v;
                id1 = rb0_id;
            }
            ferrite_w88_bitonic_merge64_desc(v0, id0, v1, id1, lane);
        }
    }

    if (wave == 0u) {
        const uint64_t out_off = static_cast<uint64_t>(t) * 64u;
        out_topk_logits[out_off + lane] = v0;
        out_topk_ids[out_off + lane] = id0;
        out_topk_logits[out_off + 32u + lane] = v1;
        out_topk_ids[out_off + 32u + lane] = id1;
        if (lane == 0u) {
            if (out_argmax_logits != nullptr) out_argmax_logits[t] = v0;
            if (out_argmax_ids != nullptr) out_argmax_ids[t] = id0;
        }
    }
}


