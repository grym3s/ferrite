#include "ferrite_common.h"

// Zero-spill on-card step advance (replaces the 1,088 B spilling `chain_step_advance`).
// Computes speculative acceptance count, flips zero-copy GDN ping-pong parity, advances seq_pos,
// and writes the committed anchor token ID for the next DFlash2 query pass.
extern "C" __global__ __launch_bounds__(32)
void ferrite_step_advance_v1(
    StepControlSlot* __restrict__ ctrl,
    const uint32_t* __restrict__ draft_tokens,
    const uint32_t* __restrict__ target_tokens,
    uint32_t* __restrict__ committed_tokens,
    uint32_t seq_idx
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_draft = ctrl->draft_window;

    // Each lane checks one draft position up to 31; lane 0 always commits at least 1 token.
    uint32_t mismatch = 0u;
    if (lane < n_draft) {
        const uint32_t d_tok = draft_tokens[lane];
        const uint32_t t_tok = target_tokens[lane];
        mismatch = (d_tok != t_tok) ? 1u : 0u;
    }
    // Find first mismatch across Wave32 using single-instruction ballot + ctz (0 spills!).
    const uint32_t mask = static_cast<uint32_t>(__ballot(mismatch != 0u));
    const uint32_t first_miss = (mask == 0u) ? n_draft : static_cast<uint32_t>(__ffs(mask) - 1);
    const uint32_t n_accept = first_miss + 1u; // accepted draft prefix + bonus target token

    if (lane < n_accept) {
        committed_tokens[lane] = target_tokens[lane];
    }
    if (lane == 0u) {
        ctrl->accepted_tokens = n_accept;
        ctrl->step_index += n_accept;
        ctrl->gdn_ping_pong = (ctrl->gdn_ping_pong + n_accept) & 1u;
        if (seq_idx < 4u) {
            ctrl->seq_pos[seq_idx] += n_accept;
        }
    }
}
