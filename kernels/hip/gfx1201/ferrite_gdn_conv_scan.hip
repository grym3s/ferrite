#include "ferrite_common.h"

// Zero-spill causal depthwise conv1d (width 4) with fused SiLU for the GDN short-conv path of
// Qwen4-35B-A3B on gfx1201, plus a speculative rollback ring so DFlash2 drafts never corrupt
// committed history.
//
// Geometry: grid (ceil(n_channels / 32), T), block 32 (Wave32). Each lane owns ONE channel and
// walks the commit window serially, keeping the conv's 3-row causal history in 3 scalar VGPR
// windows (h0/h1/h2) -- zero stack arrays, zero LDS, 0 B private segment.
//
// Rollback ring: the input plane holds `ring = 3 + max_spec` rows per channel; the caller writes
// input row tau at slot tau % ring. Each output step t reads only its newest row at slot
// t % ring and rolls the 3-row causal window in registers. Because ring >= 3 + max_spec, the
// 3-row committed window and every draft row land in distinct slots, and a rejected draft is
// overwritten by the next accepted step -- rejected drafts never corrupt committed history.

extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_conv1d_silu(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x_ring,     // [ring, n_channels] conv input ring (bf16), ring = 3 + max_spec
    const uint16_t* __restrict__ w_bf16,     // [4, n_channels] causal depthwise weights (tap 0 = oldest)
    const float* __restrict__ bias,          // [n_channels]
    uint16_t* __restrict__ out_bf16,         // [T, n_channels] SiLU(conv) output
    uint32_t n_channels,
    uint32_t max_spec                        // draft window upper bound (ring = 3 + max_spec)
) {
    const uint32_t t_out = ferrite_block_y();       // output row within the commit window
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ch = blockIdx.x * 32u + lane;
    const uint32_t ring = 3u + max_spec;
    const uint32_t t_count = ctrl->batch_tokens;

    if (ch >= n_channels || t_out >= t_count) return;

    const float w0 = ferrite_bf16_to_f32(w_bf16[0u * n_channels + ch]);
    const float w1 = ferrite_bf16_to_f32(w_bf16[1u * n_channels + ch]);
    const float w2 = ferrite_bf16_to_f32(w_bf16[2u * n_channels + ch]);
    const float w3 = ferrite_bf16_to_f32(w_bf16[3u * n_channels + ch]);
    const float bv = bias[ch];

    // Roll the causal history forward one row per output step. The 3-tap window lives entirely
    // in scalar VGPRs; slot indices are the ring's (t + row) % ring reads.
    float h2 = 0.0f;   // x[t-3]
    float h1 = 0.0f;   // x[t-2]
    float h0 = 0.0f;   // x[t-1]
    #pragma unroll 1
    for (uint32_t t = 0; t <= t_out; ++t) {
        const uint64_t slot = t % ring;   // input row t sits at slot (t + row) % ring, row = 0
        const float xt = ferrite_bf16_to_f32(x_ring[slot * n_channels + ch]);

        // Causal width-4 conv: y = w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t] + bias.
        const float acc = fmaf(w0, h2, fmaf(w1, h1, fmaf(w2, h0, fmaf(w3, xt, bv))));

        // Fused SiLU: y * sigmoid(y) = y / (1 + exp(-y)).
        const float silu = acc / (1.0f + __expf(-acc));
        out_bf16[static_cast<uint64_t>(t) * n_channels + ch] = ferrite_f32_to_bf16(silu);

        h2 = h1;
        h1 = h0;
        h0 = xt;
    }
}

// Wave 23A — EXACT causal depthwise conv1d (width 4) + SiLU over the GDN
// conv channels (q|k|v), verified against libref/ref_gdn.cpp `conv_channel`
// (chain path) on the live .rad blk.0.ssm_conv1d.weight.
//
// Differences from `ferrite_gdn_conv1d_silu` above (which keeps the speculative
// rollback ring): the weight plane is container-native [conv_ch, 4] bf16
// (channel-major, tap 0 = oldest, exactly the reference's `at2(wv, c, j)`),
// and the 3-row causal history lives in a [3, conv_ch] bf16 STATE plane the
// caller re-uploads between steps — raw conv INPUT history (the reference's
// phase 4 rewrites the state from the sequence's last width-1 raw inputs),
// not post-SiLU outputs. No ring, no rollback: one launch walks t = 0..T-1
// sequentially per channel.
//
// Geometry: grid (ceil(conv_ch / 32)), block 32 (Wave32). Each lane owns ONE
// channel and keeps its 3-tap window in scalar VGPRs: 0 B private segment.
extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_conv1d_silu_exact(
    const uint16_t* __restrict__ x,        // [T, conv_ch] conv input (bf16)
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32 (zero plane on this container)
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling raw-input history (in/out)
    uint16_t* __restrict__ qkv_out,        // [T, conv_ch] bf16 SiLU(conv) output
    uint32_t n_channels,
    uint32_t t_count
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ch = blockIdx.x * 32u + lane;
    if (ch >= n_channels) return;

    // Channel-major weights: w[c * 4 + j], tap j = 0 reads x[t - 3].
    const float w0 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 0u]);
    const float w1 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 1u]);
    const float w2 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 2u]);
    const float w3 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 3u]);
    const float bv = bias[ch];

    // Rolling 3-tap causal window of raw conv inputs, seeded from the state.
    float h2 = ferrite_bf16_to_f32(conv_hist[2u * n_channels + ch]);   // x[t-3]
    float h1 = ferrite_bf16_to_f32(conv_hist[1u * n_channels + ch]);   // x[t-2]
    float h0 = ferrite_bf16_to_f32(conv_hist[0u * n_channels + ch]);   // x[t-1]

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const float xt = ferrite_bf16_to_f32(x[static_cast<uint64_t>(t) * n_channels + ch]);

        // Causal width-4 conv: y = w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t] + bias.
        const float acc = fmaf(w0, h2, fmaf(w1, h1, fmaf(w2, h0, fmaf(w3, xt, bv))));

        // Fused SiLU, rounded to bf16: the reference's conv output store, and
        // the L2 norm reads this rounded value back.
        const float silu = acc / (1.0f + __expf(-acc));
        qkv_out[static_cast<uint64_t>(t) * n_channels + ch] = ferrite_f32_to_bf16(silu);

        h2 = h1;
        h1 = h0;
        h0 = xt;
    }

    // Rewrite the state from this sequence's last 3 raw inputs (ref phase 4);
    // a shorter sequence keeps the older entries in front of its tokens.
    conv_hist[0u * n_channels + ch] = ferrite_f32_to_bf16(h0);
    conv_hist[1u * n_channels + ch] = ferrite_f32_to_bf16(h1);
    conv_hist[2u * n_channels + ch] = ferrite_f32_to_bf16(h2);
}

// ============================================================================
// Wave 32A — speculative snapshot twin of ferrite_gdn_conv1d_silu_exact.
//
// Wave 34A — SINGLE-LAUNCH form: ONE launch covers the whole verify block
// (`t_count` tokens). The conv input rides the qkv_bf16 plane with its
// `qkv_width` row pitch (`x_row_stride`), and the per-token post-history
// snapshots (slots 0..t_count-2) are stored INSIDE the token loop, so the
// spec tape's t per-token conv launches (8 per GDN layer at T=8) collapse
// into ONE launch per layer (240 -> 30 per verify step). A null `snap_out`
// skips the snapshot stores. The per-token arithmetic chain is verbatim the
// old per-token body (same fmaf folds, same bf16 rounding, same roll order)
// -> 0.000e0 bit-exact, and the slot addressing matches the old
// `snap_out + snap_slot * snap_stride_el` writes exactly.
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_conv1d_silu_exact_spec(
    const uint16_t* __restrict__ x,        // [T, x_row_stride] qkv rows (bf16)
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint16_t* __restrict__ qkv_out,        // [T, conv_ch] bf16 SiLU(conv) output
    uint32_t n_channels,                   // conv_ch
    uint32_t t_count,                      // verify-block tokens (8)
    uint64_t x_row_stride,                 // qkv_width elements per qkv row
    uint16_t* __restrict__ snap_out,       // [slots][n_gdn][3][conv_ch] or nullptr
    uint64_t snap_stride_el,               // n_gdn * 3 * conv_ch elements per slot
    uint64_t x_seq_stride,                 // qkv rows per seq (t_block * qkv_width)
    uint64_t hist_seq_stride,              // elements per per-seq history slot
    uint64_t snap_seq_stride,              // elements per seq snapshot region
    uint64_t qkv_out_seq_stride            // Wave 40A: conv-out rows per seq (t_count * n_channels)
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ch = blockIdx.x * 32u + lane;
    if (ch >= n_channels) return;

    // Wave 40A: blockIdx.z = seq (ONE launch covers the C sequences'
    // verify blocks; grid.z == 1 keeps seq == 0 and every stride term
    // multiplies to zero — the Wave 34A chain body verbatim).
    const uint32_t seq = blockIdx.z;
    x += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(seq) * hist_seq_stride;
    qkv_out += static_cast<uint64_t>(seq) * qkv_out_seq_stride;
    if (snap_out != nullptr) {
        snap_out += static_cast<uint64_t>(seq) * snap_seq_stride;
    }

    const float w0 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 0u]);
    const float w1 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 1u]);
    const float w2 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 2u]);
    const float w3 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 3u]);
    const float bv = bias[ch];

    float h2 = ferrite_bf16_to_f32(conv_hist[2u * n_channels + ch]);   // x[t-3]
    float h1 = ferrite_bf16_to_f32(conv_hist[1u * n_channels + ch]);   // x[t-2]
    float h0 = ferrite_bf16_to_f32(conv_hist[0u * n_channels + ch]);   // x[t-1]

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const float xt = ferrite_bf16_to_f32(
            x[static_cast<uint64_t>(t) * x_row_stride + ch]);
        const float acc = fmaf(w0, h2, fmaf(w1, h1, fmaf(w2, h0, fmaf(w3, xt, bv))));
        const float silu = acc / (1.0f + __expf(-acc));
        qkv_out[static_cast<uint64_t>(t) * n_channels + ch] = ferrite_f32_to_bf16(silu);
        h2 = h1;
        h1 = h0;
        h0 = xt;
        // Post-token-t history snapshot (only slots 0..t_count-2 are needed;
        // the final token's state IS the committed no-rollback state).
        if (snap_out != nullptr && t + 1u < t_count) {
            const uint64_t base = static_cast<uint64_t>(t) * snap_stride_el;
            snap_out[base + 0u * n_channels + ch] = ferrite_f32_to_bf16(h0);
            snap_out[base + 1u * n_channels + ch] = ferrite_f32_to_bf16(h1);
            snap_out[base + 2u * n_channels + ch] = ferrite_f32_to_bf16(h2);
        }
    }

    conv_hist[0u * n_channels + ch] = ferrite_f32_to_bf16(h0);
    conv_hist[1u * n_channels + ch] = ferrite_f32_to_bf16(h1);
    conv_hist[2u * n_channels + ch] = ferrite_f32_to_bf16(h2);
}

// ============================================================================
// Wave 30B — grid.z multiseq companion for LOCKSTEP BATCHED DECODE.
//
// The batched tape carries C per-token conv steps (token_idx = sequence);
// this companion folds them into ONE parallel launch: `seq = blockIdx.z`,
// grid (ceil(conv_ch / 32), 1, n_seqs), block 32 (Wave32). ONE token per
// sequence (t_count = 1): the lane reads its channel's conv input at
// `x[seq * x_row_stride + ch]` (the qkv_bf16 row pitch is qkv_width, not
// conv_ch — the parameter carries it), runs the single kernel's t = 0 body
// VERBATIM (bit-exact 0.000e0 vs the replicated per-token launches), and
// rolls the per-seq 3-tap history slot `conv_hist + seq * hist_row_stride`
// (the host passes the LAYER base, gdn_idx * carved_ns * hist_row_stride).
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_conv1d_silu_exact_multiseq(
    const uint16_t* __restrict__ x,          // qkv_bf16 base [n_seqs, qkv_width]
    const uint16_t* __restrict__ w_bf16,     // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,          // [conv_ch] f32 (zero plane on this container)
    uint16_t* __restrict__ conv_hist,        // LAYER base; slot = + seq * hist_row_stride
    uint16_t* __restrict__ qkv_out,          // gdn_conv_out base [n_seqs, conv_ch]
    uint32_t n_channels,
    uint64_t x_row_stride,                   // qkv_width elements per seq row of x
    uint64_t hist_row_stride                 // 3 * n_channels elements per seq slot
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ch = blockIdx.x * 32u + lane;
    const uint32_t seq = blockIdx.z;
    if (ch >= n_channels) return;

    // Channel-major weights: w[c * 4 + j], tap j = 0 reads x[t - 3].
    const float w0 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 0u]);
    const float w1 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 1u]);
    const float w2 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 2u]);
    const float w3 = ferrite_bf16_to_f32(w_bf16[ch * 4u + 3u]);
    const float bv = bias[ch];

    // Rolling 3-tap causal window of raw conv inputs, seeded from the
    // sequence's OWN history slot.
    const uint64_t hist_off = seq * hist_row_stride;
    float h2 = ferrite_bf16_to_f32(conv_hist[hist_off + 2u * n_channels + ch]);   // x[t-3]
    float h1 = ferrite_bf16_to_f32(conv_hist[hist_off + 1u * n_channels + ch]);   // x[t-2]
    float h0 = ferrite_bf16_to_f32(conv_hist[hist_off + 0u * n_channels + ch]);   // x[t-1]

    // The ONE decode token (t_count = 1): the single kernel's t = 0 body.
    const float xt = ferrite_bf16_to_f32(x[static_cast<uint64_t>(seq) * x_row_stride + ch]);

    // Causal width-4 conv: y = w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t] + bias.
    const float acc = fmaf(w0, h2, fmaf(w1, h1, fmaf(w2, h0, fmaf(w3, xt, bv))));

    // Fused SiLU, rounded to bf16 (the single kernel's store seam).
    const float silu = acc / (1.0f + __expf(-acc));
    qkv_out[static_cast<uint64_t>(seq) * n_channels + ch] = ferrite_f32_to_bf16(silu);

    // Rewrite the state from this sequence's raw inputs (ref phase 4).
    conv_hist[hist_off + 0u * n_channels + ch] = ferrite_f32_to_bf16(xt);
    conv_hist[hist_off + 1u * n_channels + ch] = ferrite_f32_to_bf16(h0);
    conv_hist[hist_off + 2u * n_channels + ch] = ferrite_f32_to_bf16(h1);
}
