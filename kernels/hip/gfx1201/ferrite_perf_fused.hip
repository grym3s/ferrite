#include "ferrite_common.h"

// Wave 27B: three zero-spill performance kernels for the exact-parity engine.
//
// 1. ferrite_moe_build_groups_m16 — on-GPU MoE token-to-expert group builder.
//    One workgroup (grid (1,1,1), block 256 = 8 Wave32 warps, one thread per
//    expert) turns router_ids [T,8] / router_weights [T,8] into the exact
//    descriptor arrays consumed by
//    ferrite_moe_trellis_u4_gate_up_grouped_m16_exact /
//    ferrite_moe_trellis_u4_down_grouped_m16_exact:
//      grp_exp_ids   [max_groups]        u32 expert id (0..255)
//      grp_counts    [max_groups]        u32 valid slots (1..16; trailing
//                                        groups >= total get 0 so the fixed
//                                        grid.y = max_groups launch returns
//                                        immediately with ZERO host sync)
//      grp_tok_ids   [max_groups,16]     u32 token index
//      grp_out_slots [max_groups,16]     u32 slot index == slot id (t*8+s)
//      grp_weights   [max_groups,16]     f32 router weight
//    Deterministic: slots are assigned to expert tiles in strict slot-index
//    order; group indices come from a block prefix sum of the per-expert tile
//    counts. No atomics anywhere.
//
// 2/3. ferrite_hc_write_and_grouped_rmsnorm (bf16 y source) and
//      ferrite_hc_write_f32_and_grouped_rmsnorm (f32 ya+yb source, y_b nullable):
//      exact fusion of ferrite_hc_write_residual_tok / _f32_tok + the immediately
//      following ferrite_hc_grouped_rmsnorm_f32. One workgroup per (branch b,
//      token) updates res_bf16[tok,b,:] in place with the same single BF16
//      rounding, then reduces the sum of squares of the UPDATED bf16 values
//      and writes out_norm — bit-exact against the two separate launches.
//      Grid (4, T), block 256 = 8 waves, 8 elements per thread, 32 B LDS.
//
// 4/5. Wave 32B — the slot-plane f32 residual writers. The exact MoE down
//      kernels now plain-store one f32 row per routed slot into
//      `moe_slot_f32 [T * top_k, hidden]` (zero atomicAdd, zero zeroing
//      launch). These twins fold the token's `top_k` slot rows in STRICT
//      ASCENDING slot order (k = 0..top_k-1, one shared device helper so
//      both twins fold bit-identically) inline and then run the SAME write
//      + optional RMSNorm bodies as their single-source twins:
//      - ferrite_hc_write_residual_f32_tok_slots  (standalone, grid (hidden/128, T), block 32)
//      - ferrite_hc_write_f32_and_grouped_rmsnorm_slots (fused, grid (4, T), block 256)
//      The fold replaces the deleted `ferrite_zero_f32_buf` + atomicAdd
//      accumulator round trip: -1 launch per layer per step, -1 moe_accum
//      HBM write/read pair, and 100% deterministic output on every run.

// ---------------------------------------------------------------------------
// 1. On-GPU MoE group builder (single workgroup, 256 threads, 1 per expert)
// ---------------------------------------------------------------------------
#define FERRITE_MAX_SLOTS 512u

// Wave 55A D3: the 8-slot chunk width of the builder's two scans. The T=32
// profile row (19.7 us/call vs 7.2 at T=8) is the per-expert thread's
// serial 8-chunk scan of all n_slots; the _t32 twin widens the chunk to
// 16 (half the loop iterations, same slot order, same stores -> the
// descriptor arrays stay bit-exact). The manifest body keeps its 8-chunk
// verbatim form for the T <= 16 fused-builder route.
#ifndef FERRITE_BUILDER_CHUNK
#define FERRITE_BUILDER_CHUNK 8u
#endif

template <uint32_t CH>
__device__ __forceinline__ void ferrite_w55_build_groups_body(
    const int32_t* __restrict__ router_ids,      // [T, 8] expert ids 0..255
    const float* __restrict__ router_weights,    // [T, 8] f32 router weights
    uint32_t* __restrict__ grp_exp_ids,          // [max_groups]
    uint32_t* __restrict__ grp_counts,           // [max_groups]
    uint32_t* __restrict__ grp_tok_ids,          // [max_groups, 16]
    uint32_t* __restrict__ grp_out_slots,        // [max_groups, 16]
    float* __restrict__ grp_weights,             // [max_groups, 16]
    uint32_t n_tokens,                           // T <= 64
    uint32_t max_groups                          // <= T * 8
) {
    const uint32_t tid = threadIdx.x;             // 0..255: the expert this thread owns
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;               // 0..7
    const uint32_t n_slots = n_tokens * 8u;       // <= 512

    __shared__ int32_t s_ids[FERRITE_MAX_SLOTS];      // 2 KiB
    __shared__ float s_w[FERRITE_MAX_SLOTS];          // 2 KiB
    for (uint32_t s = tid; s < n_slots; s += 256u) {
        s_ids[s] = router_ids[s];
        s_w[s] = router_weights[s];
    }
    __syncthreads();

    // Per-expert hit count and tile count (scan order = slot index order).
    // CH-way chunking pipelines the LDS loads (a raw serial scan is
    // LDS-latency-bound at ~30 cycles/slot on the R9700).
    uint32_t cnt = 0u;
    uint32_t s = 0u;
    for (; s + CH <= n_slots; s += CH) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t u = 0u; u < CH; ++u) {
            tot += (static_cast<uint32_t>(s_ids[s + u]) == tid) ? 1u : 0u;
        }
        cnt += tot;
    }
    for (; s < n_slots; ++s) {
        cnt += (static_cast<uint32_t>(s_ids[s]) == tid) ? 1u : 0u;
    }
    const uint32_t ntiles = (cnt + 15u) >> 4;

    // Exclusive block prefix sum of ntiles over the 256 threads:
    // wave scan -> 8 partials in LDS (constant index) -> scan 8 -> add.
    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    __shared__ float s_part[8];                   // 32 B (u32 storage)
    if (lane == 31u) {
        reinterpret_cast<uint32_t*>(s_part)[wave] = incl;
    }
    __syncthreads();
    uint32_t wbase = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t v = reinterpret_cast<uint32_t*>(s_part)[k];
        if (k < wave) wbase += v;
        total_groups += v;
    }
    const uint32_t g_base = wbase + incl - ntiles;

    // Zero the counts of every trailing group (all threads; expert ranges and
    // the tail range are disjoint, so no location is written twice).
    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_counts[g] = 0u;
    }

    // Write this expert's tiles in strict slot order, CH slots per chunk
    // with INDEPENDENT store addresses (intra-chunk rank via prefix adds):
    // the naive per-match `++within` chain is loop-carried and costs ~175
    // cycles per slot on the critical expert thread. A chunk that crosses
    // a 16-tile boundary takes the slow serial path for that chunk only.
    uint32_t within = 0u;
    uint32_t g = g_base;
    s = 0u;
    for (; s + CH <= n_slots; s += CH) {
        uint32_t m[CH];
        #pragma unroll
        for (uint32_t u = 0u; u < CH; ++u) {
            m[u] = (static_cast<uint32_t>(s_ids[s + u]) == tid) ? 1u : 0u;
        }
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t u = 0u; u < CH; ++u) tot += m[u];
        if (within + tot <= 16u) {
            // Fast path: whole chunk lands inside tile g.
            uint32_t p = within;
            const uint32_t row = g * 16u;
            #pragma unroll
            for (uint32_t u = 0u; u < CH; ++u) {
                if (m[u]) {
                    grp_tok_ids[row + p] = (s + u) >> 3;
                    grp_out_slots[row + p] = s + u;
                    grp_weights[row + p] = s_w[s + u];
                }
                p += m[u];
            }
            within += tot;
            if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = 16u; within = 0u; ++g; }
        } else {
            // Slow path: chunk crosses a tile boundary, write slot by slot.
            for (uint32_t u = 0u; u < CH; ++u) {
                if (!m[u]) continue;
                grp_tok_ids[g * 16u + within] = (s + u) >> 3;
                grp_out_slots[g * 16u + within] = s + u;
                grp_weights[g * 16u + within] = s_w[s + u];
                ++within;
                if (within == 16u) { grp_exp_ids[g] = tid; grp_counts[g] = within; within = 0u; ++g; }
            }
        }
    }
    for (; s < n_slots; ++s) {
        if (static_cast<uint32_t>(s_ids[s]) != tid) continue;
        grp_tok_ids[g * 16u + within] = s >> 3;
        grp_out_slots[g * 16u + within] = s;
        grp_weights[g * 16u + within] = s_w[s];
        ++within;
        if (within == 16u) {
            grp_exp_ids[g] = tid;
            grp_counts[g] = within;
            within = 0u;
            ++g;
        }
    }
    if (within != 0u) {
        grp_exp_ids[g] = tid;
        grp_counts[g] = within;
    }
}

// Wave 27B: the routed manifest builder (8-slot chunks, verbatim form).
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_build_groups_m16(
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
    ferrite_w55_build_groups_body<8u>(router_ids, router_weights, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, grp_weights, n_tokens, max_groups);
}

// Wave 55A D3 — the 16-slot-chunk builder twin for the T > 16 route (the
// T=32 profile row is 19.7 us/call vs 7.2 at T=8: the per-expert thread's
// serial scan of all n_slots). Same slot order, same stores, same prefix
// sum -> the descriptor arrays are BIT-EXACT vs the manifest builder; the
// probe A/B decides the route (target 19.7 -> <= 10 us).
extern "C" __global__ __launch_bounds__(256)
void ferrite_moe_build_groups_m16_t32(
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
    ferrite_w55_build_groups_body<16u>(router_ids, router_weights, grp_exp_ids,
        grp_counts, grp_tok_ids, grp_out_slots, grp_weights, n_tokens, max_groups);
}

// Wave 81: O(n_slots / 256) wave-segmented exact counting-sort group builder:
// 8 waves each scan [wave*n_tokens, (wave+1)*n_tokens), atomicAdd into
// s_wcnt[wave][exp], exclusive prefix sum over waves per expert, pure-register
// Wave32 readfirstlane + ballot rank assignment (zero s_min_lane LDS, zero
// cross-lane LDS atomics, exact deterministic increasing slot order).
__device__ __forceinline__ void ferrite_w82_wg_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_moe_build_groups_m16_fast(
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
    ferrite_w82_wg_lds_barrier();

    const uint32_t w_base = wave * n_tokens;
    for (uint32_t s = lane; s < n_tokens; s += 32u) {
        const uint32_t exp_id = static_cast<uint32_t>(router_ids[w_base + s]);
        if (exp_id < 256u) {
            atomicAdd(&s_wcnt[wave * 256u + exp_id], 1u);
        }
    }
    ferrite_w82_wg_lds_barrier();

    uint32_t total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t c = s_wcnt[w * 256u + tid];
        s_wcnt[w * 256u + tid] = total;
        total += c;
    }
    const uint32_t ntiles = (total + 15u) >> 4;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31u) {
        s_part[wave] = incl;
    }
    ferrite_w82_wg_lds_barrier();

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

    uint32_t rem = total;
    for (uint32_t t = 0u; t < ntiles; ++t) {
        const uint32_t g = g_base + t;
        grp_exp_ids[g] = tid;
        grp_counts[g] = (rem > 16u) ? 16u : rem;
        rem -= 16u;
    }
    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_exp_ids[g] = 0u;
        grp_counts[g] = 0u;
    }
    ferrite_w82_wg_lds_barrier();

    for (uint32_t base = 0u; base < n_tokens; base += 32u) {
        const uint32_t s = base + lane;
        const uint32_t slot = w_base + s;
        const uint32_t exp_id = (s < n_tokens) ? static_cast<uint32_t>(router_ids[slot]) : 256u;
        const bool valid = (exp_id < 256u);
        bool active = valid;
        uint32_t rank = 0u;
        while (active) {
            const uint32_t cur_exp = __builtin_amdgcn_readfirstlane(exp_id);
            const bool match = (exp_id == cur_exp);
            const uint32_t mask = __builtin_amdgcn_ballot_w32(match);
            if (match) {
                const uint32_t lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                const uint32_t local_rank = __popc(mask & lane_mask);
                const uint32_t count = __popc(mask);
                const uint32_t first_lane = static_cast<uint32_t>(__builtin_ctz(mask));
                uint32_t base_rank = 0u;
                if (local_rank == 0u) {
                    const uint32_t idx = wave * 256u + cur_exp;
                    base_rank = s_wcnt[idx];
                    s_wcnt[idx] = base_rank + count;
                }
                base_rank = __builtin_amdgcn_readlane(base_rank, first_lane);
                rank = base_rank + local_rank;
                active = false;
            }
        }
#if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
        if (valid) {
            const uint32_t dst = s_gbase[exp_id] * 16u + rank;
            grp_tok_ids[dst] = slot >> 3;
            grp_out_slots[dst] = slot;
            grp_weights[dst] = router_weights[slot];
        }
    }
}

// Wave 82: O(n_slots / 256) wave-segmented exact counting-sort group builder
// for M=64 wide-prefill MoE groups (up to 64 slots per group, NT=4 x 16-row
// WMMA tiles per TrellisU4 weight decode). Same 9-arg ABI and exact increasing
// slot order per expert as ferrite_w81_moe_build_groups_m16_fast, using LDS-only
// workgroup barriers and pure-register Wave32 ballot rank assignment (0 flat_*
// instructions, 0 B private segment, 0 spills).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w82_moe_build_groups_m64_fast(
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
    ferrite_w82_wg_lds_barrier();

    const uint32_t w_base = wave * n_tokens;
    for (uint32_t s = lane; s < n_tokens; s += 32u) {
        const uint32_t exp_id = static_cast<uint32_t>(router_ids[w_base + s]);
        if (exp_id < 256u) {
            atomicAdd(&s_wcnt[wave * 256u + exp_id], 1u);
        }
    }
    ferrite_w82_wg_lds_barrier();

    uint32_t total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t c = s_wcnt[w * 256u + tid];
        s_wcnt[w * 256u + tid] = total;
        total += c;
    }
    const uint32_t ntiles = (total + 63u) >> 6;

    uint32_t incl = ntiles;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t o = __shfl_up(incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31u) {
        s_part[wave] = incl;
    }
    ferrite_w82_wg_lds_barrier();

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

    uint32_t rem = total;
    for (uint32_t t = 0u; t < ntiles; ++t) {
        const uint32_t g = g_base + t;
        grp_exp_ids[g] = tid;
        grp_counts[g] = (rem > 64u) ? 64u : rem;
        rem -= 64u;
    }
    for (uint32_t g = total_groups + tid; g < max_groups; g += 256u) {
        grp_exp_ids[g] = 0u;
        grp_counts[g] = 0u;
    }
    ferrite_w82_wg_lds_barrier();

    for (uint32_t base = 0u; base < n_tokens; base += 32u) {
        const uint32_t s = base + lane;
        const uint32_t slot = w_base + s;
        const uint32_t exp_id = (s < n_tokens) ? static_cast<uint32_t>(router_ids[slot]) : 256u;
        const bool valid = (exp_id < 256u);
        bool active = valid;
        uint32_t rank = 0u;
        while (active) {
            const uint32_t cur_exp = __builtin_amdgcn_readfirstlane(exp_id);
            const bool match = (exp_id == cur_exp);
            const uint32_t mask = __builtin_amdgcn_ballot_w32(match);
            if (match) {
                const uint32_t lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                const uint32_t local_rank = __popc(mask & lane_mask);
                const uint32_t count = __popc(mask);
                const uint32_t first_lane = static_cast<uint32_t>(__builtin_ctz(mask));
                uint32_t base_rank = 0u;
                if (local_rank == 0u) {
                    const uint32_t idx = wave * 256u + cur_exp;
                    base_rank = s_wcnt[idx];
                    s_wcnt[idx] = base_rank + count;
                }
                base_rank = __builtin_amdgcn_readlane(base_rank, first_lane);
                rank = base_rank + local_rank;
                active = false;
            }
        }
#if defined(__GFX12__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
        if (valid) {
            const uint32_t dst = s_gbase[exp_id] * 64u + rank;
            grp_tok_ids[dst] = slot >> 3;
            grp_out_slots[dst] = slot;
            grp_weights[dst] = router_weights[slot];
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 46B — the shared VECTORIZED epilogue for the three fused write +
// grouped-RMSNorm kernels (w46b_probe A/B, live R9700, best of 3x20: the
// scalar-strided baseline vs this uint4 path measured 0.63-0.77x across
// T = 1/8/16/32 — every width wins). Each kernel keeps its ABI, grid
// (4, T), block 256 and its scalar y-source front end; the thread now
// owns 8 CONSECUTIVE elements (i0 = tid * 8): one uint4 res read + one
// uint4 res write-back, one uint4 norm_w read, one uint4 out_norm store.
//
// BIT-EXACTNESS rule (the exact-layer trace's 2e-2 ABSOLUTE tolerance
// fails a 1-ulp bf16 flip at a large cell): the updated values stage
// through a 4 KiB LDS plane (s_u[2048] u16), and the sum-of-squares
// reduction re-reads the BASELINE's strided ownership (element
// tid + 256k, per-thread fmaf chain, wave reduce, 8 constant-index LDS
// partials) — the same partitioning AND fold order as the scalar
// baseline, so every output is bit-exact (0.000e0), not merely <= 1e-4.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ferrite_w46_write_norm_vec_epilogue(
    uint16_t* __restrict__ res_bf16,      // [T, 4, hn] updated in place
    uint64_t row,                         // res element base = tok*hn + b*n
    const float (&yv)[8],                 // this thread's 8 summed y values
    float gb,                             // this branch's write gain
    uint32_t i0,                          // thread element base = tid * 8
    uint16_t* __restrict__ out_norm,      // [T, hn]
    uint64_t orow,                        // out_norm element base = tok*hn
    const uint16_t* __restrict__ norm_w,  // [hn] full-width gain
    uint32_t b,
    uint32_t n,
    uint32_t hn,
    float eps,
    float wadd,
    uint32_t tid,
    uint32_t warp,
    uint32_t lane
) {
    // 16-B res read; u[k] = bf16(res + gb * y).
    const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
    const uint32_t words[4] = { rv.x, rv.y, rv.z, rv.w };
    uint16_t u[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint16_t resb = static_cast<uint16_t>(words[k >> 1u] >> (16u * (k & 1u)));
        u[k] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(resb) + gb * yv[k]);
    }
    const uint16_t nw[4] = { u[0], u[1], u[2], u[3] };
    const uint16_t nw2[4] = { u[4], u[5], u[6], u[7] };
    const uint32_t ow[4] = { static_cast<uint32_t>(nw[0]) | (static_cast<uint32_t>(nw[1]) << 16),
                             static_cast<uint32_t>(nw[2]) | (static_cast<uint32_t>(nw[3]) << 16),
                             static_cast<uint32_t>(nw2[0]) | (static_cast<uint32_t>(nw2[1]) << 16),
                             static_cast<uint32_t>(nw2[2]) | (static_cast<uint32_t>(nw2[3]) << 16) };
    *reinterpret_cast<uint4*>(res_bf16 + row + i0) =
        uint4{ ow[0], ow[1], ow[2], ow[3] };

    // Stage the updated values for the baseline's STRIDED reduction.
    __shared__ __align__(16) uint16_t s_u[2048];   // 4 KiB
    *reinterpret_cast<uint4*>(s_u + i0) =
        uint4{ ow[0], ow[1], ow[2], ow[3] };
    __syncthreads();

    // Sum of squares with the baseline's EXACT strided ownership:
    // per-thread fmaf chain over elements tid + 256k, wave reduce,
    // 8 constant-index LDS partials -> bit-exact vs the scalar baseline.
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = ferrite_bf16_to_f32(s_u[tid + 256u * k]);
        acc = fmaf(v, v, acc);
    }
    acc = wave32_reduce_sum(acc);
    __shared__ float s_part[8];            // 32 B
    if (lane == 0u) s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    // 16-B norm_w read + 16-B out_norm store. The tail is ELEMENTWISE
    // (u[e] * sc * g[e] per element, the baseline's left-associated fold),
    // so the blocked ownership is bit-exact here too — only the
    // sum-of-squares reduction above needed the strided partitioning.
    const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
    const uint32_t gw[4] = { gv.x, gv.y, gv.z, gv.w };
    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[0] & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[0] >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[1] & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[1] >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[2] & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[2] >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[3] & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[3] >> 16)) + wadd;
    const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[0]) * sc * g0);
    const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[1]) * sc * g1);
    const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[2]) * sc * g2);
    const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[3]) * sc * g3);
    const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[4]) * sc * g4);
    const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[5]) * sc * g5);
    const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[6]) * sc * g6);
    const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[7]) * sc * g7);
    const uint32_t ow2[4] = {
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16) };
    *reinterpret_cast<uint4*>(out_norm + orow + b * n + i0) =
        uint4{ ow2[0], ow2[1], ow2[2], ow2[3] };
}

// ---------------------------------------------------------------------------
// 8. Wave 46B — probe-only SCALAR baseline twin (the pre-Wave-46B kernel 3
//    body verbatim from git HEAD; NOT a manifest entry). The w46b_probe
//    leg 1b A/B resolves THIS as the baseline and the re-bodied manifest
//    kernel as the candidate, so the recorded ratio measures the shipped
//    helper-vec body (s_u staged strided reduction), not the earlier
//    inline twin.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w46b_write_f32_norm_scalar(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place (branch b)
    const float* __restrict__ y_a_f32,    // [T, 2048] primary f32 output
    const float* __restrict__ y_b_f32,    // [T, 2048] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn                           // 8192
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;

    uint16_t u[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t i = tid + 256u * k;
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i;
        float y = y_a_f32[y_off];
        if (y_b_f32 != nullptr) y += y_b_f32[y_off];
        const uint16_t nu = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[row + i]) + gb * y);
        res_bf16[row + i] = nu;
        u[k] = nu;
    }

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = ferrite_bf16_to_f32(u[k]);
        acc = fmaf(v, v, acc);
    }
    acc = wave32_reduce_sum(acc);
    __shared__ float s_part[8];            // 32 B
    if (lane == 0u) s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    const uint64_t orow = static_cast<uint64_t>(tok) * hn;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t i = tid + 256u * k;
        const uint32_t j = b * n + i;
        const float g = ferrite_bf16_to_f32(norm_w[j]) + wadd;
        out_norm[orow + j] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[k]) * sc * g);
    }
}

// ---------------------------------------------------------------------------
// 2/3. Wave 64C/71A shared DPP write+grouped-rmsnorm epilogue
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ferrite_w64c_dpp_reduce_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(
        0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlane16(
        0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, false));
    return v;
}

__device__ __forceinline__ void ferrite_w71_write_norm_dpp_epilogue(
    uint16_t* __restrict__ res_bf16,
    uint64_t row,
    uint4 rv,
    uint4 gv,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float gb,
    uint32_t i0,
    uint16_t* __restrict__ out_norm,
    uint64_t orow,
    uint32_t b,
    uint32_t n,
    float eps,
    float wadd,
    uint32_t tid,
    uint32_t warp,
    uint32_t lane
) {
    const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)) + gb * y0);
    const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16)) + gb * y1);
    const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)) + gb * y2);
    const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16)) + gb * y3);
    const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)) + gb * y4);
    const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z >> 16)) + gb * y5);
    const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)) + gb * y6);
    const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w >> 16)) + gb * y7);

    const uint4 ow = {
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
        static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
        static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
        static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
    };
    *reinterpret_cast<uint4*>(res_bf16 + row + i0) = ow;

    __shared__ __align__(16) uint16_t s_u[2048];
    *reinterpret_cast<uint4*>(s_u + i0) = ow;
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = ferrite_bf16_to_f32(s_u[tid + 256u * k]);
        acc = fmaf(v, v, acc);
    }
    acc = ferrite_w64c_dpp_reduce_sum(acc);
    __shared__ float s_part[8];
    if (lane == 0u) s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w >> 16)) + wadd;

    const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u0) * sc * g0);
    const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u1) * sc * g1);
    const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u2) * sc * g2);
    const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u3) * sc * g3);
    const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u4) * sc * g4);
    const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u5) * sc * g5);
    const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u6) * sc * g6);
    const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u7) * sc * g7);

    *reinterpret_cast<uint4*>(out_norm + orow + b * n + i0) = uint4{
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
    };
}

// ---------------------------------------------------------------------------
// 2. Fused hc_write_residual_tok + hc_grouped_rmsnorm_f32 (bf16 y source)
//    Wave 71A: vectorized uint4 y_bf16 load, prefetched uint4 norm_w load,
//    DPP wave32_reduce_sum, bit-exact s_u strided reduction.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_write_and_grouped_rmsnorm(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place (branch b)
    const uint16_t* __restrict__ y_bf16,  // [T, 2048] block output
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn                           // 8192
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
    const uint32_t i0 = tid * 8u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

    const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
    const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
    const uint4 yv = *reinterpret_cast<const uint4*>(y_bf16 + y_off);

    const float y0 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x & 0xFFFFu));
    const float y1 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x >> 16));
    const float y2 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y & 0xFFFFu));
    const float y3 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y >> 16));
    const float y4 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z & 0xFFFFu));
    const float y5 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z >> 16));
    const float y6 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w & 0xFFFFu));
    const float y7 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w >> 16));

    ferrite_w71_write_norm_dpp_epilogue(
        res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
        out_norm, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, warp, lane);
}

// ---------------------------------------------------------------------------
// 3. Fused hc_write_residual_f32_tok + hc_grouped_rmsnorm_f32 (f32 sources)
//    Wave 64C: in-place float4 y_a/y_b loads (hoisted null check), prefetched
//    uint4 norm_w load before barriers, DPP wave32_reduce_sum, bit-exact s_u.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_write_f32_and_grouped_rmsnorm(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place (branch b)
    const float* __restrict__ y_a_f32,    // [T, 2048] primary f32 output
    const float* __restrict__ y_b_f32,    // [T, 2048] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn                           // 8192
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
    const uint32_t i0 = tid * 8u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

    const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
    const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
    const float4 ya0 = *reinterpret_cast<const float4*>(y_a_f32 + y_off);
    const float4 ya1 = *reinterpret_cast<const float4*>(y_a_f32 + y_off + 4u);
    float y0 = ya0.x, y1 = ya0.y, y2 = ya0.z, y3 = ya0.w;
    float y4 = ya1.x, y5 = ya1.y, y6 = ya1.z, y7 = ya1.w;
    if (y_b_f32 != nullptr) {
        const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
        const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
        y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
        y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
    }

    ferrite_w71_write_norm_dpp_epilogue(
        res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
        out_norm, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, warp, lane);
}

// ---------------------------------------------------------------------------
// 7. Wave 46B — probe-only vectorized twin of kernel 3 (NOT a manifest
//    entry; the w46b_probe adjacent A/B decides). Same ABI + geometry
//    (grid (4, T), block 256); the ONLY change is the data path: each
//    thread owns 8 CONSECUTIVE elements (uint4 16-B loads for the bf16
//    planes, two uint4 for each f32 plane, one uint4 store) instead of
//    the baseline's 8 strided scalar u16 accesses. The per-thread
//    fmaf/v*v chains are unchanged; only the element->thread assignment
//    (and therefore the wave-reduce partitioning) moves, so parity is
//    <= 1e-4 f32, not bit-exact.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w46b_write_f32_norm_vec(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place (branch b)
    const float* __restrict__ y_a_f32,    // [T, 2048] primary f32 output
    const float* __restrict__ y_b_f32,    // [T, 2048] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn                           // 8192
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
    const uint32_t i0 = tid * 8u;                       // 8 consecutive elements
    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;

    // 16-B res read + 2x16-B y_a (+ y_b) reads; 16-B res write-back.
    const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
    const float* ya = y_a_f32 + y_off;
    const float y0 = ya[0], y1 = ya[1], y2 = ya[2], y3 = ya[3];
    const float y4 = ya[4], y5 = ya[5], y6 = ya[6], y7 = ya[7];
    float yv[8] = { y0, y1, y2, y3, y4, y5, y6, y7 };
    if (y_b_f32 != nullptr) {
        const float* yb = y_b_f32 + y_off;
        yv[0] += yb[0]; yv[1] += yb[1]; yv[2] += yb[2]; yv[3] += yb[3];
        yv[4] += yb[4]; yv[5] += yb[5]; yv[6] += yb[6]; yv[7] += yb[7];
    }
    // Extract the eight bf16 halves of rv; u[k] = bf16(res + gb * y).
    const uint32_t words[4] = { rv.x, rv.y, rv.z, rv.w };
    uint16_t u[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint16_t resb = static_cast<uint16_t>(words[k >> 1u] >> (16u * (k & 1u)));
        u[k] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(resb) + gb * yv[k]);
    }
    const uint16_t nw[4] = { u[0], u[1], u[2], u[3] };
    const uint16_t nw2[4] = { u[4], u[5], u[6], u[7] };
    const uint32_t ow[4] = { static_cast<uint32_t>(nw[0]) | (static_cast<uint32_t>(nw[1]) << 16),
                             static_cast<uint32_t>(nw[2]) | (static_cast<uint32_t>(nw[3]) << 16),
                             static_cast<uint32_t>(nw2[0]) | (static_cast<uint32_t>(nw2[1]) << 16),
                             static_cast<uint32_t>(nw2[2]) | (static_cast<uint32_t>(nw2[3]) << 16) };
    *reinterpret_cast<uint4*>(res_bf16 + row + i0) =
        uint4{ ow[0], ow[1], ow[2], ow[3] };

    // Sum of squares of the UPDATED values (the baseline's per-thread chain).
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float v = ferrite_bf16_to_f32(u[k]);
        acc = fmaf(v, v, acc);
    }
    acc = wave32_reduce_sum(acc);
    __shared__ float s_part[8];            // 32 B
    if (lane == 0u) s_part[warp] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[k];
    const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

    // 16-B norm_w read + 16-B out_norm store.
    const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
    const uint32_t gw[4] = { gv.x, gv.y, gv.z, gv.w };
    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[0] & 0xFFFFu)) + wadd;
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[0] >> 16)) + wadd;
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[1] & 0xFFFFu)) + wadd;
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[1] >> 16)) + wadd;
    const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[2] & 0xFFFFu)) + wadd;
    const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[2] >> 16)) + wadd;
    const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[3] & 0xFFFFu)) + wadd;
    const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gw[3] >> 16)) + wadd;
    const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[0]) * sc * g0);
    const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[1]) * sc * g1);
    const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[2]) * sc * g2);
    const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[3]) * sc * g3);
    const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[4]) * sc * g4);
    const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[5]) * sc * g5);
    const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[6]) * sc * g6);
    const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u[7]) * sc * g7);
    const uint32_t ow2[4] = {
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16) };
    *reinterpret_cast<uint4*>(out_norm + static_cast<uint64_t>(tok) * hn + b * n + i0) =
        uint4{ ow2[0], ow2[1], ow2[2], ow2[3] };
}

// ---------------------------------------------------------------------------
// 4. Wave 32B — the deterministic slot-fold helper (shared by kernels 4/5 so
//    both twins fold bit-identically): y = sum_{k < top_k} moe_slot_f32 rows
//    (tok * top_k + k), STRICT ASCENDING k, plain f32 adds (no fast-math
//    reassociation). Four scalar accumulators — zero private segment.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ferrite_fold_moe_slots_4(
    const float* __restrict__ moe_slot_f32,
    uint64_t tok,
    uint32_t e,
    uint32_t hidden,
    uint32_t top_k,
    float& y0, float& y1, float& y2, float& y3
) {
    y0 = 0.0f; y1 = 0.0f; y2 = 0.0f; y3 = 0.0f;
    #pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint64_t off = (tok * static_cast<uint64_t>(top_k) + k) * hidden + e;
        y0 += moe_slot_f32[off];
        y1 += moe_slot_f32[off + 1u];
        y2 += moe_slot_f32[off + 2u];
        y3 += moe_slot_f32[off + 3u];
    }
}

// ---------------------------------------------------------------------------
// 5. Wave 32B — per-token HC write-back from the per-slot MoE plane with
//    per-token inject: res[tok, b, e] += inj[tok, b] * (fold(moe_slot) +
//    yb). `y_b_f32` may be nullptr (single-f32 source). The slot-plane twin
//    of ferrite_hc_write_residual_f32_tok: identical grid (hidden/128, T), block
//    32 and identical write body; only the y_a source changes (ascending
//    k = 0..top_k-1 fold of the token's top_k slot rows).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void ferrite_hc_write_residual_f32_tok_slots(
    uint16_t* __restrict__ res_bf16,      // [T, 4, hidden] residual, in place
    const float* __restrict__ moe_slot_f32, // [T * top_k, hidden] per-slot down rows
    const float* __restrict__ y_b_f32,    // [T, hidden] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    uint32_t hidden_dim,
    uint32_t top_k
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const float g0 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 0u]);
    const float g1 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 1u]);
    const float g2 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 2u]);
    const float g3 = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + 3u]);

    const uint32_t e = blk * 128u + lane * 4u;
    float ya0 = 0.0f, ya1 = 0.0f, ya2 = 0.0f, ya3 = 0.0f;
    ferrite_fold_moe_slots_4(moe_slot_f32, tok, e, hidden_dim, top_k, ya0, ya1, ya2, ya3);
    float yb0 = 0.0f, yb1 = 0.0f, yb2 = 0.0f, yb3 = 0.0f;
    if (y_b_f32 != nullptr) {
        const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
        yb0 = y_b_f32[y_off + 0u];
        yb1 = y_b_f32[y_off + 1u];
        yb2 = y_b_f32[y_off + 2u];
        yb3 = y_b_f32[y_off + 3u];
    }

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : g3;
        const uint64_t off = br_base + b * hidden_dim + e;
        res_bf16[off + 0u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 0u]) + gb * (ya0 + yb0));
        res_bf16[off + 1u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 1u]) + gb * (ya1 + yb1));
        res_bf16[off + 2u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 2u]) + gb * (ya2 + yb2));
        res_bf16[off + 3u] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(res_bf16[off + 3u]) + gb * (ya3 + yb3));
    }
}

// ---------------------------------------------------------------------------
// 6. Wave 32B — fused slot-fold f32 write + grouped RMSNorm: the slot-plane
//    twin of ferrite_hc_write_f32_and_grouped_rmsnorm above. Identical grid
//    (4, T), block 256, 8 elements per thread, 32 B LDS and identical
//    write/RMSNorm bodies; only the y_a source changes (the ascending
//    k = 0..top_k-1 fold of the token's top_k slot rows via the shared
//    ferrite_fold_moe_slots_4 helper — bit-exact vs the standalone slots twin).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_hc_write_f32_and_grouped_rmsnorm_slots(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place (branch b)
    const float* __restrict__ moe_slot_f32, // [T * top_k, hidden] per-slot down rows
    const float* __restrict__ y_b_f32,    // [T, 2048] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn,                          // 8192
    uint32_t top_k
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
    // Wave 46B: VECTORIZED in-place re-body — the slot fold is the shared
    // helper's verbatim (two 4-element calls cover the thread's 8
    // CONSECUTIVE elements; each element's ascending-k fold order is
    // unchanged), and the res/norm_w/out_norm path is the w46b_probe
    // winner (uint4 16-B accesses, 0.63-0.77x across T = 1..32).
    const uint32_t i0 = tid * 8u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;
    const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
    const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b * n + i0);
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    #pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint64_t off = (static_cast<uint64_t>(tok) * top_k + k) * n + i0;
        const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
        const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
        y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
        y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
    }
    if (y_b_f32 != nullptr) {
        const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
        const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
        y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
        y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
    }
    ferrite_w71_write_norm_dpp_epilogue(
        res_bf16, row, rv, gv, y0, y1, y2, y3, y4, y5, y6, y7, gb, i0,
        out_norm, static_cast<uint64_t>(tok) * hn, b, n, eps, wadd, tid, warp, lane);
}

// ---------------------------------------------------------------------------
// 6b. Wave 83 — 1-CTA-per-token fused slot-fold f32 write + grouped RMSNorm.
//     Same exact 11-arg ABI as `ferrite_hc_write_f32_and_grouped_rmsnorm_slots`,
//     collapsed from grid (4, T, 1) to grid (T, 1, 1), block = 256.
//
//     Reads `moe_slot_f32` (and `y_b_f32`) ONCE per token in strictly ascending
//     k = 0..top_k-1 into 8 scalar registers, then loops b = 0..3 using LDS-only
//     barriers (`ferrite_w82_wg_lds_barrier`) and DPP wave32 sum reduction.
//     4x less `moe_slot_f32` DRAM traffic and bit-exact vs
//     `ferrite_hc_write_f32_and_grouped_rmsnorm_slots`.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta(
    uint16_t* __restrict__ res_bf16,      // [T, 4, 2048] updated in place
    const float* __restrict__ moe_slot_f32, // [T * top_k, hidden] per-slot down rows
    const float* __restrict__ y_b_f32,    // [T, 2048] optional (nullable)
    const float* __restrict__ inj_f32,    // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,  // [8192] bf16 full-width gain
    uint16_t* __restrict__ out_norm,      // [T, 8192]
    float eps,
    float wadd,
    uint32_t n,                           // 2048
    uint32_t hn,                          // 8192
    uint32_t top_k
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t i0 = tid * 8u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g_b0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g_b1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g_b2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g_b3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    #pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint64_t off = (static_cast<uint64_t>(tok) * top_k + k) * n + i0;
        const float4 m0 = *reinterpret_cast<const float4*>(moe_slot_f32 + off);
        const float4 m1 = *reinterpret_cast<const float4*>(moe_slot_f32 + off + 4u);
        y0 += m0.x; y1 += m0.y; y2 += m0.z; y3 += m0.w;
        y4 += m1.x; y5 += m1.y; y6 += m1.z; y7 += m1.w;
    }
    if (y_b_f32 != nullptr) {
        const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;
        const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
        const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
        y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
        y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
    }

    __shared__ __align__(16) uint16_t s_u[2048];
    __shared__ float s_part[8];

    const uint64_t tok_hn = static_cast<uint64_t>(tok) * hn;

    #pragma unroll 1
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g_b0 : (b == 1u) ? g_b1 : (b == 2u) ? g_b2 : g_b3;
        const uint64_t b_off = static_cast<uint64_t>(b) * n;
        const uint64_t row = tok_hn + b_off;

        const uint4 rv = *reinterpret_cast<const uint4*>(res_bf16 + row + i0);
        const uint4 gv = *reinterpret_cast<const uint4*>(norm_w + b_off + i0);

        const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)) + gb * y0);
        const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16)) + gb * y1);
        const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)) + gb * y2);
        const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16)) + gb * y3);
        const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)) + gb * y4);
        const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z >> 16)) + gb * y5);
        const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)) + gb * y6);
        const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w >> 16)) + gb * y7);

        const uint4 ow = {
            static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
            static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
            static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
            static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
        };
        *reinterpret_cast<uint4*>(res_bf16 + row + i0) = ow;
        *reinterpret_cast<uint4*>(s_u + i0) = ow;
        ferrite_w82_wg_lds_barrier();

        float acc = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const float v = ferrite_bf16_to_f32(s_u[tid + 256u * k]);
            acc = fmaf(v, v, acc);
        }
        acc = ferrite_w64c_dpp_reduce_sum(acc);
        if (lane == 0u) s_part[warp] = acc;
        ferrite_w82_wg_lds_barrier();

        float tot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[k];
        const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16)) + wadd;
        const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu)) + wadd;
        const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16)) + wadd;
        const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z & 0xFFFFu)) + wadd;
        const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.z >> 16)) + wadd;
        const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w & 0xFFFFu)) + wadd;
        const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.w >> 16)) + wadd;

        const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u0) * sc * g0);
        const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u1) * sc * g1);
        const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u2) * sc * g2);
        const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u3) * sc * g3);
        const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u4) * sc * g4);
        const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u5) * sc * g5);
        const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u6) * sc * g6);
        const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(u7) * sc * g7);

        *reinterpret_cast<uint4*>(out_norm + row + i0) = uint4{
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
            static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
            static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
        };
    }
}


// ===========================================================================
// Wave 64C — DPP helpers + probe-only baseline (`ferrite_w64c_hc_write_pre`,
// verbatim pre-Wave-64C `ferrite_hc_write_f32_and_grouped_rmsnorm`) + candidates.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w64c_hc_write_pre(
    uint16_t* __restrict__ res_bf16,
    const float* __restrict__ y_a_f32,
    const float* __restrict__ y_b_f32,
    const float* __restrict__ inj_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out_norm,
    float eps,
    float wadd,
    uint32_t n,
    uint32_t hn
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float gb = ferrite_readfirstlane_f32(inj_f32[static_cast<uint64_t>(tok) * 4u + b]);

    const uint64_t row = static_cast<uint64_t>(tok) * hn + static_cast<uint64_t>(b) * n;
    const uint32_t i0 = tid * 8u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;
    float yv[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        float y = y_a_f32[y_off + k];
        if (y_b_f32 != nullptr) y += y_b_f32[y_off + k];
        yv[k] = y;
    }
    ferrite_w46_write_norm_vec_epilogue(
        res_bf16, row, yv, gb, i0, out_norm, static_cast<uint64_t>(tok) * hn,
        norm_w, b, n, hn, eps, wadd, tid, warp, lane);
}

// ===========================================================================
// Wave 84 — Combined-buffer 1-CTA HC write + grouped RMSNorm (`y_combined_f32`
// [T, N] produced by shexp_down_gated + moe_down_atomic, 9x smaller than
// moe_slot_f32 + y_b_f32) and its standalone residual writer for Layer 0 / 39.
//
// `ferrite_w84_hc_write_f32_combined_rmsnorm_1cta`:
//   - Grid (n_tokens, 1, 1), block 256 (8 waves, 8 consecutive elems/thread).
//   - Reads `y_combined_f32[tok, i0..i0+7]` ONCE into 8 VGPRs across all 4
//     branches b = 0..3.
//   - No `s_u[2048]` LDS staging: sums squares directly from register `u[0..7]`
//     with DPP wave32 reduction + ping-pong `s_part[2][8]` (64 B LDS total,
//     1 LDS-only barrier per branch = 4 barriers total).
//   - Prefetches `res_bf16` and `norm_w` for branch b+1 before the branch-b
//     barrier so global latency overlaps with the wave reduction + barrier.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w84_hc_write_f32_combined_rmsnorm_1cta(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_n] updated in place
    const float* __restrict__ y_combined_f32,  // [T, hidden_n] combined MoE + shexp f32
    const float* __restrict__ inj_f32,         // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,       // [hc_m * hidden_n] bf16 full-width gain
    uint16_t* __restrict__ out_norm_bf16,      // [T, hc_m * hidden_n]
    float eps,
    float wadd,
    uint32_t n,                                // 2048
    uint32_t hn                                // 8192 (4 * n)
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t i0 = tid * 8u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g_b0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g_b1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g_b2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g_b3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;
    const float4 yv0 = *reinterpret_cast<const float4*>(y_combined_f32 + y_off);
    const float4 yv1 = *reinterpret_cast<const float4*>(y_combined_f32 + y_off + 4u);
    const float y0 = yv0.x, y1 = yv0.y, y2 = yv0.z, y3 = yv0.w;
    const float y4 = yv1.x, y5 = yv1.y, y6 = yv1.z, y7 = yv1.w;

    __shared__ float s_part[2][8]; // 64 B ping-pong across b = 0..3 -> zero WAR hazard

    const uint64_t tok_hn = static_cast<uint64_t>(tok) * hn;
    uint4 rv_cur = *reinterpret_cast<const uint4*>(res_bf16 + tok_hn + i0);
    uint4 gv_cur = *reinterpret_cast<const uint4*>(norm_w + i0);

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g_b0 : (b == 1u) ? g_b1 : (b == 2u) ? g_b2 : g_b3;
        const uint64_t b_off = static_cast<uint64_t>(b) * n;
        const uint64_t row = tok_hn + b_off;

        const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x & 0xFFFFu)) + gb * y0);
        const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x >> 16)) + gb * y1);
        const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y & 0xFFFFu)) + gb * y2);
        const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y >> 16)) + gb * y3);
        const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z & 0xFFFFu)) + gb * y4);
        const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z >> 16)) + gb * y5);
        const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w & 0xFFFFu)) + gb * y6);
        const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w >> 16)) + gb * y7);

        *reinterpret_cast<uint4*>(res_bf16 + row + i0) = uint4{
            static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
            static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
            static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
            static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
        };

        // Prefetch branch b+1 res_bf16 + norm_w before the barrier.
        uint4 rv_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 gv_next = make_uint4(0u, 0u, 0u, 0u);
        if (b < 3u) {
            const uint64_t next_b_off = static_cast<uint64_t>(b + 1u) * n;
            rv_next = *reinterpret_cast<const uint4*>(res_bf16 + tok_hn + next_b_off + i0);
            gv_next = *reinterpret_cast<const uint4*>(norm_w + next_b_off + i0);
        }

        const float f0 = ferrite_bf16_to_f32(u0);
        const float f1 = ferrite_bf16_to_f32(u1);
        const float f2 = ferrite_bf16_to_f32(u2);
        const float f3 = ferrite_bf16_to_f32(u3);
        const float f4 = ferrite_bf16_to_f32(u4);
        const float f5 = ferrite_bf16_to_f32(u5);
        const float f6 = ferrite_bf16_to_f32(u6);
        const float f7 = ferrite_bf16_to_f32(u7);

        float acc = 0.0f;
        acc = fmaf(f0, f0, acc);
        acc = fmaf(f1, f1, acc);
        acc = fmaf(f2, f2, acc);
        acc = fmaf(f3, f3, acc);
        acc = fmaf(f4, f4, acc);
        acc = fmaf(f5, f5, acc);
        acc = fmaf(f6, f6, acc);
        acc = fmaf(f7, f7, acc);
        acc = ferrite_w64c_dpp_reduce_sum(acc);
        if (lane == 0u) s_part[b & 1u][warp] = acc;
        ferrite_w82_wg_lds_barrier();

        float tot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[b & 1u][k];
        const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.x & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.x >> 16)) + wadd;
        const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.y & 0xFFFFu)) + wadd;
        const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.y >> 16)) + wadd;
        const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.z & 0xFFFFu)) + wadd;
        const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.z >> 16)) + wadd;
        const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.w & 0xFFFFu)) + wadd;
        const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.w >> 16)) + wadd;

        const uint16_t o0 = ferrite_f32_to_bf16(f0 * sc * g0);
        const uint16_t o1 = ferrite_f32_to_bf16(f1 * sc * g1);
        const uint16_t o2 = ferrite_f32_to_bf16(f2 * sc * g2);
        const uint16_t o3 = ferrite_f32_to_bf16(f3 * sc * g3);
        const uint16_t o4 = ferrite_f32_to_bf16(f4 * sc * g4);
        const uint16_t o5 = ferrite_f32_to_bf16(f5 * sc * g5);
        const uint16_t o6 = ferrite_f32_to_bf16(f6 * sc * g6);
        const uint16_t o7 = ferrite_f32_to_bf16(f7 * sc * g7);

        *reinterpret_cast<uint4*>(out_norm_bf16 + row + i0) = uint4{
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
            static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
            static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
        };

        rv_cur = rv_next;
        gv_cur = gv_next;
    }
}

// Standalone combined residual update for Layer 0 and Layer 39 (matching
// `ferrite_hc_write_residual_f32_tok_slots` semantics, grid (hidden_dim/128, T, 1), block 32).
extern "C" __global__ __launch_bounds__(32)
void ferrite_w84_hc_write_residual_f32_combined(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_dim] residual, in place
    const float* __restrict__ y_combined_f32,  // [T, hidden_dim] combined MoE + shexp f32
    const float* __restrict__ inj_f32,         // [T, 4] per-token write gains
    uint32_t hidden_dim
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    const uint32_t e = blk * 128u + lane * 4u;
    const uint64_t y_off = static_cast<uint64_t>(tok) * hidden_dim + e;
    const float4 yv = *reinterpret_cast<const float4*>(y_combined_f32 + y_off);

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim);
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : g3;
        const uint64_t off = br_base + static_cast<uint64_t>(b) * hidden_dim + e;
        const uint2 rv = *reinterpret_cast<const uint2*>(res_bf16 + off);
        const uint16_t r0 = static_cast<uint16_t>(rv.x & 0xFFFFu);
        const uint16_t r1 = static_cast<uint16_t>(rv.x >> 16);
        const uint16_t r2 = static_cast<uint16_t>(rv.y & 0xFFFFu);
        const uint16_t r3 = static_cast<uint16_t>(rv.y >> 16);
        const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(r0) + gb * yv.x);
        const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(r1) + gb * yv.y);
        const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(r2) + gb * yv.z);
        const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(r3) + gb * yv.w);
        *reinterpret_cast<uint2*>(res_bf16 + off) = uint2{
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16)
        };
    }
}

// ===========================================================================
// Wave 85 — Nontemporal BF16-slot HC writers (`moe_slot_bf16` [T * top_k, N]
// produced by `ferrite_w85_moe_dotrun_dn_m{64,128}_bf16`).
//
// - `ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta`:
//   Grid (n_tokens, 1, 1), block 256 (8 waves, 8 contiguous elems/thread).
//   Issues all `top_k == 8` uint4 slot loads in parallel, folds into 8 f32
//   registers + optional `y_b_f32` (`float4` pair), then runs the pure-register
//   b = 0..3 RMSNorm loop (64 B ping-pong `s_part[2][8]`, 4 LDS-only barriers,
//   branch b+1 prefetch). `res_bf16` uses nontemporal uint4 load/store so
//   streaming 32 MiB does not thrash L2; `out_norm_bf16` uses regular cached
//   uint4 stores so it stays warm for the next op.
//
// - `ferrite_w85_hc_write_residual_bf16_slots`:
//   Grid (hidden_dim / 256, n_tokens, 1), block 32 (1 wave, 8 contiguous
//   elems/thread = 256 elems/CTA). Parallel `moe_slot_bf16` uint4 loads +
//   nontemporal `res_bf16` uint4 load/store across b = 0..3.
// ===========================================================================
__device__ __forceinline__ uint4 ferrite_w85_nt_load_u4(const uint16_t* p) {
    const ferrite_w38_u4v v = __builtin_nontemporal_load(reinterpret_cast<const ferrite_w38_u4v*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ void ferrite_w85_nt_store_u4(uint16_t* p, uint4 val) {
    const ferrite_w38_u4v v = { val.x, val.y, val.z, val.w };
    __builtin_nontemporal_store(v, reinterpret_cast<ferrite_w38_u4v*>(p));
}

__device__ __forceinline__ void ferrite_w85_add_bf16x8(
    uint4 v,
    float& y0, float& y1, float& y2, float& y3,
    float& y4, float& y5, float& y6, float& y7
) {
    y0 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    y1 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    y2 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    y3 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    y4 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    y5 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    y6 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    y7 += ferrite_bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

template <bool NONTEMPORAL_SLOTS = false>
__device__ __forceinline__ void ferrite_w85_fold_bf16_slots_8(
    const uint16_t* __restrict__ moe_slot_bf16,
    const float* __restrict__ y_b_f32,
    uint64_t tok,
    uint32_t e,
    uint32_t hidden_dim,
    uint32_t top_k,
    float& y0, float& y1, float& y2, float& y3,
    float& y4, float& y5, float& y6, float& y7
) {
    const uint64_t slot_base = tok * static_cast<uint64_t>(top_k);
    auto load_slot_u4 = [&](uint32_t k) -> uint4 {
        const uint16_t* ptr = moe_slot_bf16 + (slot_base + k) * hidden_dim + e;
        if constexpr (NONTEMPORAL_SLOTS) {
            return ferrite_w85_nt_load_u4(ptr);
        } else {
            return *reinterpret_cast<const uint4*>(ptr);
        }
    };
    if (top_k == 8u) {
        const uint4 s0 = load_slot_u4(0u);
        const uint4 s1 = load_slot_u4(1u);
        const uint4 s2 = load_slot_u4(2u);
        const uint4 s3 = load_slot_u4(3u);
        const uint4 s4 = load_slot_u4(4u);
        const uint4 s5 = load_slot_u4(5u);
        const uint4 s6 = load_slot_u4(6u);
        const uint4 s7 = load_slot_u4(7u);

        y0 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.x & 0xFFFFu));
        y1 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.x >> 16));
        y2 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.y & 0xFFFFu));
        y3 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.y >> 16));
        y4 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.z & 0xFFFFu));
        y5 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.z >> 16));
        y6 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.w & 0xFFFFu));
        y7 = ferrite_bf16_to_f32(static_cast<uint16_t>(s0.w >> 16));

        ferrite_w85_add_bf16x8(s1, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s2, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s3, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s4, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s5, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s6, y0, y1, y2, y3, y4, y5, y6, y7);
        ferrite_w85_add_bf16x8(s7, y0, y1, y2, y3, y4, y5, y6, y7);
    } else {
        y0 = 0.0f; y1 = 0.0f; y2 = 0.0f; y3 = 0.0f;
        y4 = 0.0f; y5 = 0.0f; y6 = 0.0f; y7 = 0.0f;
        #pragma unroll 1
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint4 sk = load_slot_u4(k);
            ferrite_w85_add_bf16x8(sk, y0, y1, y2, y3, y4, y5, y6, y7);
        }
    }

    if (y_b_f32 != nullptr) {
        const uint64_t y_off = tok * static_cast<uint64_t>(hidden_dim) + e;
        const float4 yb0 = *reinterpret_cast<const float4*>(y_b_f32 + y_off);
        const float4 yb1 = *reinterpret_cast<const float4*>(y_b_f32 + y_off + 4u);
        y0 += yb0.x; y1 += yb0.y; y2 += yb0.z; y3 += yb0.w;
        y4 += yb1.x; y5 += yb1.y; y6 += yb1.z; y7 += yb1.w;
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_n] updated in place
    const uint16_t* __restrict__ moe_slot_bf16,// [T * top_k, hidden_n] bf16
    const float* __restrict__ y_b_f32,         // [T, hidden_n] shexp_down_f32 (nullable)
    const float* __restrict__ inj_f32,         // [T, 4] per-token write gains
    const uint16_t* __restrict__ norm_w,       // [hc_m * hidden_n] bf16 full-width gain
    uint16_t* __restrict__ out_norm_bf16,      // [T, hc_m * hidden_n]
    float eps,
    float wadd,
    uint32_t n,                                // 2048
    uint32_t hn,                               // 8192 (4 * n)
    uint32_t top_k                             // 8
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t i0 = tid * 8u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g_b0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g_b1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g_b2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g_b3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    float y0, y1, y2, y3, y4, y5, y6, y7;
    ferrite_w85_fold_bf16_slots_8(
        moe_slot_bf16, y_b_f32, static_cast<uint64_t>(tok), i0, n, top_k,
        y0, y1, y2, y3, y4, y5, y6, y7);

    __shared__ float s_part[2][8]; // 64 B ping-pong across b = 0..3 -> zero WAR hazard

    const uint64_t tok_hn = static_cast<uint64_t>(tok) * hn;
    uint4 rv_cur = ferrite_w85_nt_load_u4(res_bf16 + tok_hn + i0);
    uint4 gv_cur = *reinterpret_cast<const uint4*>(norm_w + i0);

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g_b0 : (b == 1u) ? g_b1 : (b == 2u) ? g_b2 : g_b3;
        const uint64_t b_off = static_cast<uint64_t>(b) * n;
        const uint64_t row = tok_hn + b_off;

        const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x & 0xFFFFu)) + gb * y0);
        const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x >> 16)) + gb * y1);
        const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y & 0xFFFFu)) + gb * y2);
        const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y >> 16)) + gb * y3);
        const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z & 0xFFFFu)) + gb * y4);
        const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z >> 16)) + gb * y5);
        const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w & 0xFFFFu)) + gb * y6);
        const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w >> 16)) + gb * y7);

        ferrite_w85_nt_store_u4(res_bf16 + row + i0, uint4{
            static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
            static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
            static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
            static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
        });

        // Prefetch branch b+1 res_bf16 (nontemporal) + norm_w (cached) before the barrier.
        uint4 rv_next = make_uint4(0u, 0u, 0u, 0u);
        uint4 gv_next = make_uint4(0u, 0u, 0u, 0u);
        if (b < 3u) {
            const uint64_t next_b_off = static_cast<uint64_t>(b + 1u) * n;
            rv_next = ferrite_w85_nt_load_u4(res_bf16 + tok_hn + next_b_off + i0);
            gv_next = *reinterpret_cast<const uint4*>(norm_w + next_b_off + i0);
        }

        const float f0 = ferrite_bf16_to_f32(u0);
        const float f1 = ferrite_bf16_to_f32(u1);
        const float f2 = ferrite_bf16_to_f32(u2);
        const float f3 = ferrite_bf16_to_f32(u3);
        const float f4 = ferrite_bf16_to_f32(u4);
        const float f5 = ferrite_bf16_to_f32(u5);
        const float f6 = ferrite_bf16_to_f32(u6);
        const float f7 = ferrite_bf16_to_f32(u7);

        float acc = 0.0f;
        acc = fmaf(f0, f0, acc);
        acc = fmaf(f1, f1, acc);
        acc = fmaf(f2, f2, acc);
        acc = fmaf(f3, f3, acc);
        acc = fmaf(f4, f4, acc);
        acc = fmaf(f5, f5, acc);
        acc = fmaf(f6, f6, acc);
        acc = fmaf(f7, f7, acc);
        acc = ferrite_w64c_dpp_reduce_sum(acc);
        if (lane == 0u) s_part[b & 1u][warp] = acc;
        ferrite_w82_wg_lds_barrier();

        float tot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[b & 1u][k];
        const float sc = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);

        const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.x & 0xFFFFu)) + wadd;
        const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.x >> 16)) + wadd;
        const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.y & 0xFFFFu)) + wadd;
        const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.y >> 16)) + wadd;
        const float g4 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.z & 0xFFFFu)) + wadd;
        const float g5 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.z >> 16)) + wadd;
        const float g6 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.w & 0xFFFFu)) + wadd;
        const float g7 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv_cur.w >> 16)) + wadd;

        const uint16_t o0 = ferrite_f32_to_bf16(f0 * sc * g0);
        const uint16_t o1 = ferrite_f32_to_bf16(f1 * sc * g1);
        const uint16_t o2 = ferrite_f32_to_bf16(f2 * sc * g2);
        const uint16_t o3 = ferrite_f32_to_bf16(f3 * sc * g3);
        const uint16_t o4 = ferrite_f32_to_bf16(f4 * sc * g4);
        const uint16_t o5 = ferrite_f32_to_bf16(f5 * sc * g5);
        const uint16_t o6 = ferrite_f32_to_bf16(f6 * sc * g6);
        const uint16_t o7 = ferrite_f32_to_bf16(f7 * sc * g7);

        *reinterpret_cast<uint4*>(out_norm_bf16 + row + i0) = uint4{
            static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
            static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
            static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
            static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
        };

        rv_cur = rv_next;
        gv_cur = gv_next;
    }
}

extern "C" __global__ __launch_bounds__(32, 8)
void ferrite_w85_hc_write_residual_bf16_slots(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_dim] in place
    const uint16_t* __restrict__ moe_slot_bf16,// [T * top_k, hidden_dim] bf16
    const float* __restrict__ y_b_f32,         // [T, hidden_dim] nullable
    const float* __restrict__ inj_f32,         // [T, 4]
    uint32_t hidden_dim,
    uint32_t top_k
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    const uint32_t e = blk * 256u + lane * 8u;
    float y0, y1, y2, y3, y4, y5, y6, y7;
    ferrite_w85_fold_bf16_slots_8(
        moe_slot_bf16, y_b_f32, static_cast<uint64_t>(tok), e, hidden_dim, top_k,
        y0, y1, y2, y3, y4, y5, y6, y7);

    const uint64_t br_base = static_cast<uint64_t>(tok) * (4u * hidden_dim) + e;
    const uint4 rv0 = ferrite_w85_nt_load_u4(res_bf16 + br_base + 0u * static_cast<uint64_t>(hidden_dim));
    const uint4 rv1 = ferrite_w85_nt_load_u4(res_bf16 + br_base + 1u * static_cast<uint64_t>(hidden_dim));
    const uint4 rv2 = ferrite_w85_nt_load_u4(res_bf16 + br_base + 2u * static_cast<uint64_t>(hidden_dim));
    const uint4 rv3 = ferrite_w85_nt_load_u4(res_bf16 + br_base + 3u * static_cast<uint64_t>(hidden_dim));

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : g3;
        const uint4 rv = (b == 0u) ? rv0 : (b == 1u) ? rv1 : (b == 2u) ? rv2 : rv3;
        const uint16_t o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu)) + gb * y0);
        const uint16_t o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16)) + gb * y1);
        const uint16_t o2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu)) + gb * y2);
        const uint16_t o3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16)) + gb * y3);
        const uint16_t o4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z & 0xFFFFu)) + gb * y4);
        const uint16_t o5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.z >> 16)) + gb * y5);
        const uint16_t o6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w & 0xFFFFu)) + gb * y6);
        const uint16_t o7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv.w >> 16)) + gb * y7);
        ferrite_w85_nt_store_u4(
            res_bf16 + br_base + static_cast<uint64_t>(b) * hidden_dim,
            uint4{
                static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
                static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
                static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
                static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16)
            });
    }
}

// ---------------------------------------------------------------------------
// Wave 86: broadcast [n_tokens, hidden_dim] bf16 -> [n_tokens, hc_m, hidden_dim]
// Grid: (hidden_dim / 256, n_tokens, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void ferrite_w86_hc_enter_broadcast_bf16(
    const uint16_t* __restrict__ src_bf16,   // [n_tokens, hidden_dim]
    uint16_t* __restrict__ dst_hc_stream,    // [n_tokens, hc_m, hidden_dim]
    uint32_t hidden_dim,                     // 2048 (multiple of 256)
    uint32_t hc_m,                           // 4
    uint32_t n_tokens
) {
    const uint32_t t = ferrite_block_y();
    if (t >= n_tokens) return;
    const uint32_t e = blockIdx.x * 256u + threadIdx.x * 8u;
    if (e + 7u >= hidden_dim) return;

    const uint4 v = *reinterpret_cast<const uint4*>(
        src_bf16 + static_cast<size_t>(t) * hidden_dim + e);

    if (hc_m == 4u) {
        uint16_t* const dst_base =
            dst_hc_stream + static_cast<size_t>(t) * 4u * hidden_dim + e;
        *reinterpret_cast<uint4*>(dst_base + 0u * static_cast<size_t>(hidden_dim)) = v;
        *reinterpret_cast<uint4*>(dst_base + 1u * static_cast<size_t>(hidden_dim)) = v;
        *reinterpret_cast<uint4*>(dst_base + 2u * static_cast<size_t>(hidden_dim)) = v;
        *reinterpret_cast<uint4*>(dst_base + 3u * static_cast<size_t>(hidden_dim)) = v;
    } else {
        uint16_t* const dst_base =
            dst_hc_stream + static_cast<size_t>(t) * hc_m * hidden_dim + e;
        for (uint32_t b = 0u; b < hc_m; ++b) {
            *reinterpret_cast<uint4*>(
                dst_base + static_cast<size_t>(b) * hidden_dim) = v;
        }
    }
}

// ===========================================================================
// Wave 87 — Cached scale-only 1-CTA HC writers (paired with downstream
// nonorm consumers `hc_down_inj_pf2_bal_nonorm` / `hc_up_mix_pf4_quant_i8_nonorm`
// that immediately read `res_bf16` out of MALL).
//
// CRITICAL CACHE RULE: BOTH kernels use regular cached `uint4` loads & stores
// on `res_bf16` (NEVER nontemporal) so the 32 MiB residual stays hot in MALL.
// Zero `out_norm_bf16` writes, zero `norm_w` reads; writes `[T, 4]` `float4`
// RMSNorm scales `1 / sqrt(tot / n + eps)` via `tid == 0`.
// ===========================================================================
__device__ __forceinline__ void ferrite_w87_hc_write_cached_scale_1cta_body(
    uint16_t* __restrict__ res_bf16,
    const float* __restrict__ inj_f32,
    float* __restrict__ out_scales_f32,
    float eps,
    uint32_t n,
    uint32_t hn,
    uint32_t tok,
    uint32_t tid,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7
) {
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t i0 = tid * 8u;

    const uint64_t inj_base = static_cast<uint64_t>(tok) * 4u;
    const float g_b0 = ferrite_readfirstlane_f32(inj_f32[inj_base + 0u]);
    const float g_b1 = ferrite_readfirstlane_f32(inj_f32[inj_base + 1u]);
    const float g_b2 = ferrite_readfirstlane_f32(inj_f32[inj_base + 2u]);
    const float g_b3 = ferrite_readfirstlane_f32(inj_f32[inj_base + 3u]);

    __shared__ float s_part[2][8]; // 64 B ping-pong across b = 0..3 -> zero WAR hazard

    const uint64_t tok_hn = static_cast<uint64_t>(tok) * hn;
    uint4 rv_cur = *reinterpret_cast<const uint4*>(res_bf16 + tok_hn + i0);

    float sc_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float gb = (b == 0u) ? g_b0 : (b == 1u) ? g_b1 : (b == 2u) ? g_b2 : g_b3;
        const uint64_t b_off = static_cast<uint64_t>(b) * n;
        const uint64_t row = tok_hn + b_off;

        const uint16_t u0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x & 0xFFFFu)) + gb * y0);
        const uint16_t u1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.x >> 16)) + gb * y1);
        const uint16_t u2 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y & 0xFFFFu)) + gb * y2);
        const uint16_t u3 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.y >> 16)) + gb * y3);
        const uint16_t u4 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z & 0xFFFFu)) + gb * y4);
        const uint16_t u5 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.z >> 16)) + gb * y5);
        const uint16_t u6 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w & 0xFFFFu)) + gb * y6);
        const uint16_t u7 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(static_cast<uint16_t>(rv_cur.w >> 16)) + gb * y7);

        *reinterpret_cast<uint4*>(res_bf16 + row + i0) = uint4{
            static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
            static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
            static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
            static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)
        };

        // Prefetch branch b+1 res_bf16 (regular cached) before the barrier.
        uint4 rv_next = make_uint4(0u, 0u, 0u, 0u);
        if (b < 3u) {
            const uint64_t next_b_off = static_cast<uint64_t>(b + 1u) * n;
            rv_next = *reinterpret_cast<const uint4*>(res_bf16 + tok_hn + next_b_off + i0);
        }

        const float f0 = ferrite_bf16_to_f32(u0);
        const float f1 = ferrite_bf16_to_f32(u1);
        const float f2 = ferrite_bf16_to_f32(u2);
        const float f3 = ferrite_bf16_to_f32(u3);
        const float f4 = ferrite_bf16_to_f32(u4);
        const float f5 = ferrite_bf16_to_f32(u5);
        const float f6 = ferrite_bf16_to_f32(u6);
        const float f7 = ferrite_bf16_to_f32(u7);

        float acc = 0.0f;
        acc = fmaf(f0, f0, acc);
        acc = fmaf(f1, f1, acc);
        acc = fmaf(f2, f2, acc);
        acc = fmaf(f3, f3, acc);
        acc = fmaf(f4, f4, acc);
        acc = fmaf(f5, f5, acc);
        acc = fmaf(f6, f6, acc);
        acc = fmaf(f7, f7, acc);
        acc = ferrite_w64c_dpp_reduce_sum(acc);
        if (lane == 0u) s_part[b & 1u][warp] = acc;
        ferrite_w82_wg_lds_barrier();

        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) tot += s_part[b & 1u][k];
            sc_arr[b] = 1.0f / sqrtf(tot / static_cast<float>(n) + eps);
        }

        rv_cur = rv_next;
    }

    if (tid == 0u) {
        *reinterpret_cast<float4*>(out_scales_f32 + static_cast<size_t>(tok) * 4u) =
            make_float4(sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]);
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w87_hc_write_bf16_slots_scale_1cta(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_n] cached R+W in place
    const uint16_t* __restrict__ moe_slot_bf16,// [T * top_k, hidden_n] bf16
    const float* __restrict__ y_b_f32,         // [T, hidden_n] shexp_down_f32 (nullable)
    const float* __restrict__ inj_f32,         // [T, 4] per-token write gains
    float* __restrict__ out_scales_f32,        // [T, 4] RMSNorm rsqrt scales
    float eps,
    uint32_t n,                                // 2048
    uint32_t hn,                               // 8192
    uint32_t top_k                             // 8
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t i0 = tid * 8u;

    float y0, y1, y2, y3, y4, y5, y6, y7;
    ferrite_w85_fold_bf16_slots_8(
        moe_slot_bf16, y_b_f32, static_cast<uint64_t>(tok), i0, n, top_k,
        y0, y1, y2, y3, y4, y5, y6, y7);

    ferrite_w87_hc_write_cached_scale_1cta_body(
        res_bf16, inj_f32, out_scales_f32, eps, n, hn, tok, tid,
        y0, y1, y2, y3, y4, y5, y6, y7);
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w87_hc_write_attn_scale_1cta(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_n] cached R+W in place
    const uint16_t* __restrict__ y_bf16,       // [T, hidden_n] attn/GDN output (read ONCE!)
    const float* __restrict__ inj_f32,         // [T, 4]
    float* __restrict__ out_scales_f32,        // [T, 4]
    float eps,
    uint32_t n,                                // 2048
    uint32_t hn                                // 8192
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t i0 = tid * 8u;

    const uint64_t y_off = static_cast<uint64_t>(tok) * n + i0;
    const uint4 yv = *reinterpret_cast<const uint4*>(y_bf16 + y_off);

    const float y0 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x & 0xFFFFu));
    const float y1 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.x >> 16));
    const float y2 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y & 0xFFFFu));
    const float y3 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.y >> 16));
    const float y4 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z & 0xFFFFu));
    const float y5 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.z >> 16));
    const float y6 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w & 0xFFFFu));
    const float y7 = ferrite_bf16_to_f32(static_cast<uint16_t>(yv.w >> 16));

    ferrite_w87_hc_write_cached_scale_1cta_body(
        res_bf16, inj_f32, out_scales_f32, eps, n, hn, tok, tid,
        y0, y1, y2, y3, y4, y5, y6, y7);
}

// ===========================================================================
// Wave 88 — Non-temporal `moe_slot_bf16` HC scale-only 1-CTA writer
//
// Identical signature & math to `ferrite_w87_hc_write_bf16_slots_scale_1cta`,
// EXCEPT reads `moe_slot_bf16` via `__builtin_nontemporal_load` on `uint4`
// (`TH_LOAD_NT`) so 64 MiB `moe_slot_bf16` at T=2048 never pollutes MALL,
// while `res_bf16` and `y_b_f32` (`shexp_down_f32`) remain CACHED in MALL.
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w88_hc_write_bf16_slots_scale_1cta_nt(
    uint16_t* __restrict__ res_bf16,           // [T, 4, hidden_n] cached R+W in place
    const uint16_t* __restrict__ moe_slot_bf16,// [T * top_k, hidden_n] bf16 (NT read)
    const float* __restrict__ y_b_f32,         // [T, hidden_n] shexp_down_f32 (nullable, cached)
    const float* __restrict__ inj_f32,         // [T, 4] per-token write gains
    float* __restrict__ out_scales_f32,        // [T, 4] RMSNorm rsqrt scales
    float eps,
    uint32_t n,                                // 2048
    uint32_t hn,                               // 8192
    uint32_t top_k                             // 8
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t i0 = tid * 8u;

    float y0, y1, y2, y3, y4, y5, y6, y7;
    ferrite_w85_fold_bf16_slots_8<true>(
        moe_slot_bf16, y_b_f32, static_cast<uint64_t>(tok), i0, n, top_k,
        y0, y1, y2, y3, y4, y5, y6, y7);

    ferrite_w87_hc_write_cached_scale_1cta_body(
        res_bf16, inj_f32, out_scales_f32, eps, n, hn, tok, tid,
        y0, y1, y2, y3, y4, y5, y6, y7);
}
