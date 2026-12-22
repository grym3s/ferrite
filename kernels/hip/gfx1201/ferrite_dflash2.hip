#include "ferrite_common.h"

// Zero-spill DFlash2 coupled block verification & rejection sampler
// (replaces `spechub.so`'s 17,888 B/lane spilling `couple_verify_wide` and 256 B spilling `propose`).
extern "C" __global__ __launch_bounds__(32)
void ferrite_dflash2_couple_verify(
    const uint32_t* __restrict__ draft_ids,    // [n_draft]
    const float* __restrict__ draft_probs,     // [n_draft]
    const uint32_t* __restrict__ target_argmax,// [n_draft + 1]
    const float* __restrict__ target_probs,    // [n_draft] target p(draft_id)
    const float* __restrict__ rng_uniform,     // [n_draft] Philox U(0,1)
    uint32_t* __restrict__ out_tokens,         // [n_draft + 1]
    uint32_t* __restrict__ out_accepted_count, // [1]
    uint32_t n_draft,
    uint32_t greedy_mode
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t reject = 0u;
    if (lane < n_draft) {
        if (greedy_mode != 0u) {
            reject = (draft_ids[lane] != target_argmax[lane]) ? 1u : 0u;
        } else {
            const float p = target_probs[lane];
            const float q = fmaxf(draft_probs[lane], 1e-12f);
            const float accept_ratio = fminf(1.0f, p / q);
            reject = (rng_uniform[lane] >= accept_ratio) ? 1u : 0u;
        }
    }
    const uint32_t rmask = static_cast<uint32_t>(__ballot(reject != 0u));
    const uint32_t n_match = (rmask == 0u) ? n_draft : static_cast<uint32_t>(__ffs(rmask) - 1);
    const uint32_t total_commit = n_match + 1u;

    if (lane < n_match) {
        out_tokens[lane] = draft_ids[lane];
    } else if (lane == n_match) {
        out_tokens[lane] = target_argmax[n_match];
    }
    if (lane == 0u) {
        out_accepted_count[0] = total_commit;
    }
}

// Zero-spill multi-layer hidden-state tap gather into DFlash2 `b_dfsrc [T, n_taps * hidden]`.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash2_tap_gather(
    const uint16_t* __restrict__ src_layer_bf16, // [T, hidden]
    uint16_t* __restrict__ dst_dfsrc_bf16,       // [T, n_taps, hidden]
    uint32_t tap_idx,
    uint32_t n_taps,
    uint32_t hidden_size,
    uint32_t n_tokens
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_tokens * hidden_size;
    if (idx >= total) return;
    const uint32_t tok = idx / hidden_size;
    const uint32_t col = idx - tok * hidden_size;
    const uint64_t dst_off = (static_cast<uint64_t>(tok) * n_taps + tap_idx) * hidden_size + col;
    dst_dfsrc_bf16[dst_off] = src_layer_bf16[idx];
}

// Wave 32A — lossless rollback of the PLE conv history after a
// speculative T-token verify step commits `n_commit < t_count` tokens.
//
// The PLE history is a pure function of the token stream, so the exact
// post-commit state is a gather of this step's own `ple_gvn_bf16` rows
// plus the pre-step snapshot — no replay, bit-exact by construction:
// hist row i holds concat[n + i] of the sequence (pre[0..9] ++ gvn[..]),
// i.e. pre[n+i] while n+i < 9, else gvn[n+i-9]. The GDN recurrent state
// and the GDN conv histories are restored by ONE contiguous D2D copy of
// their per-token snapshot slots in `restore_spec_state` (the snapshot
// twins `ferrite_gdn_recurrent_exact_spec` / `ferrite_gdn_conv1d_silu_exact_spec`
// store them after every token).
// Every row width (PLE_HN = 8192) is a multiple of 8, so one uint4
// (8 bf16) per thread per pass keeps every vector inside one row.
extern "C" __global__ __launch_bounds__(256)
void ferrite_spec_state_restore(
    const uint16_t* __restrict__ ple_pre,       // [9][ple_ch] bf16
    const uint16_t* __restrict__ ple_gvn,       // [t_count][ple_ch] bf16
    uint16_t* __restrict__ ple_hist,            // [9][ple_ch] bf16 out
    uint64_t ple_row_el,                        // 8192
    uint32_t n_commit                           // 1..t_count-1
) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t v = tid; v < 9u * ple_row_el / 8u; v += 256u) {
        const uint32_t el = v * 8u;
        const uint32_t row = static_cast<uint32_t>(el / ple_row_el);
        const uint64_t col = el - static_cast<uint64_t>(row) * ple_row_el;
        const uint32_t k = n_commit + row;
        const uint16_t* src = (k < 9u)
            ? ple_pre + static_cast<uint64_t>(k) * ple_row_el + col
            : ple_gvn + static_cast<uint64_t>(k - 9u) * ple_row_el + col;
        *reinterpret_cast<uint4*>(ple_hist + el) =
            *reinterpret_cast<const uint4*>(src);
    }
}

// ============================================================================
// Wave 38B — multi-sequence speculative rollback of the GDN planes.
//
// The multi-seq spec verify snapshots per-sequence regions
// `gdn_snaps [seq][t][layer][state]` f32 + `conv_snaps [seq][t][layer][hist]`
// bf16 (C contiguous copies of the chain layouts). Restoring sequence `s`
// to its post-token-`(n[s]-1)` state means a STRIDED gather into the live
// planes (`state_all [layer][seq][state]` repeats the seq slot per layer),
// so one contiguous D2D copy (the c=1 restore) cannot do it. This kernel
// runs grid (n_gdn, 2, C): `blockIdx.z` = sequence, `blockIdx.y` selects
// the plane (0 = GDN recurrent state f32, 1 = GDN conv history bf16),
// `blockIdx.x` = GDN layer; each block copies its ONE contiguous
// `[state_el]` / `[hist_el]` block with uint4/float4 vector loads.
// Sequences with `n[s] == 0` or `n[s] >= block_len` committed everything
// (or nothing to roll back to) and exit. The PLE conv history restore
// stays the per-seq `ferrite_spec_state_restore` gather (its destination slot
// IS contiguous per sequence).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_spec_state_restore_seqs(
    const uint16_t* __restrict__ conv_snaps,    // [C][block-1][n_gdn][hist_el] bf16
    uint16_t* __restrict__ conv_all,            // [n_gdn][carved_ns][hist_el] bf16
    uint64_t hist_el,                           // bf16 elements per layer history
    uint64_t carved_ns,                         // seq slots in the live planes
    uint64_t conv_region_el,                    // bf16 elements per seq snapshot region
    uint32_t n_gdn,                             // GDN layers
    uint32_t block_len,                         // verify block length (DF_BLOCK)
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3 // per-seq n_commit
) {
    // Wave 40A: the GDN recurrent state no longer rides a snapshot plane
    // — `ferrite_gdn_recurrent_exact_commit` replays the committed tokens from
    // the anchor and writes S_n in place, so this gather is CONV-ONLY
    // (grid (n_gdn, 1, C); the per-seq n_commit guard is unchanged).
    const uint32_t seq = blockIdx.z;
    const uint32_t n = (seq == 0u) ? n0 : (seq == 1u) ? n1 : (seq == 2u) ? n2 : n3;
    if (n == 0u || n >= block_len) return;
    const uint64_t slot = (uint64_t)(n - 1u) * n_gdn + blockIdx.x;
    const uint16_t* src = conv_snaps + (uint64_t)seq * conv_region_el + slot * hist_el;
    uint16_t* dst = conv_all + ((uint64_t)blockIdx.x * carved_ns + seq) * hist_el;
    for (uint64_t v = threadIdx.x; v < hist_el / 8u; v += 256u) {
        *reinterpret_cast<uint4*>(dst + v * 8u) =
            *reinterpret_cast<const uint4*>(src + v * 8u);
    }
}
