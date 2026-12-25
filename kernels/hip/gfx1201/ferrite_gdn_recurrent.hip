#include "ferrite_common.h"
#include <hip/hip_fp16.h>

// Zero-spill Gated DeltaNet (GDN) recurrent update for K=128, V=128 on gfx1201
// (replaces the 256-VGPR / 144 B-spilling `ferrite_gdn_recurrent_update_kernel`).
//
// Incorporates hard-won Strix Engine correctness invariants:
// 1. Tiled-V head pairing: k_head = v_head % n_k_heads (fixes 44/48 head mispairing).
// 2. Numerically stable `log1p(__expf(x))` softplus so negative tails never underflow to 0.
// 3. Zero-copy ping-pong state buffers indexed by `(step + row) & 1` for lossless rollback.
// 4. 1 Wave32 warp per (v_head, v_row): 32 lanes x 4 K-elems = 128 K -> ~40 VGPRs, 0 B spill!
extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_recurrent_k128_v128(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ q_bf16,      // [T, n_k_heads, 128]
    const uint16_t* __restrict__ k_bf16,      // [T, n_k_heads, 128]
    const uint16_t* __restrict__ v_bf16,      // [T, n_v_heads, 128]
    const float* __restrict__ alpha_raw,      // [T, n_v_heads]
    const float* __restrict__ beta_raw,       // [T, n_v_heads]
    const float* __restrict__ ssm_a,          // [n_v_heads]
    float* __restrict__ state_ping,           // [n_v_heads, 128, 128] FP32 state plane 0
    float* __restrict__ state_pong,           // [n_v_heads, 128, 128] FP32 state plane 1
    uint16_t* __restrict__ out_bf16,          // [T, n_v_heads, 128]
    uint32_t n_k_heads,
    uint32_t n_v_heads
) {
    const uint32_t v_row = blockIdx.x;        // 0..127
    const uint32_t v_head = ferrite_block_y();       // 0..n_v_heads-1
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k_head = v_head % n_k_heads;
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t base_parity = ctrl->gdn_ping_pong & 1u;

    const uint64_t state_off = (static_cast<uint64_t>(v_head) * 128u + v_row) * 128u + lane * 4u;
    const float* src_plane = (base_parity == 0u) ? state_ping : state_pong;
    float* dst_plane = (base_parity == 0u) ? state_pong : state_ping;

    // Load 4 K-elements of recurrent state into 4 VGPRs (non-temporal load avoids MALL thrash).
    float s0 = __builtin_nontemporal_load(src_plane + state_off + 0u);
    float s1 = __builtin_nontemporal_load(src_plane + state_off + 1u);
    float s2 = __builtin_nontemporal_load(src_plane + state_off + 2u);
    float s3 = __builtin_nontemporal_load(src_plane + state_off + 3u);

    const float a_coeff = ssm_a[v_head];

    for (uint32_t row = 0; row < t_count; ++row) {
        const uint64_t qk_off = (static_cast<uint64_t>(row) * n_k_heads + k_head) * 128u + lane * 4u;
        const uint64_t v_off = (static_cast<uint64_t>(row) * n_v_heads + v_head) * 128u + v_row;

        const float q0 = ferrite_bf16_to_f32(q_bf16[qk_off + 0u]);
        const float q1 = ferrite_bf16_to_f32(q_bf16[qk_off + 1u]);
        const float q2 = ferrite_bf16_to_f32(q_bf16[qk_off + 2u]);
        const float q3 = ferrite_bf16_to_f32(q_bf16[qk_off + 3u]);

        const float k0 = ferrite_bf16_to_f32(k_bf16[qk_off + 0u]);
        const float k1 = ferrite_bf16_to_f32(k_bf16[qk_off + 1u]);
        const float k2 = ferrite_bf16_to_f32(k_bf16[qk_off + 2u]);
        const float k3 = ferrite_bf16_to_f32(k_bf16[qk_off + 3u]);

        // Numerically stable softplus (log1pf) + decay gate g = exp(a * softplus(alpha)).
        const float a_in = alpha_raw[row * n_v_heads + v_head];
        const float sp = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
        const float decay = __expf(a_coeff * sp);
        const float beta = 1.0f / (1.0f + __expf(-beta_raw[row * n_v_heads + v_head]));

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

        // Delta rule: delta = beta * (v - <s, k>), s += delta * k, y = <s, q>.
        const float sk = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
        const float v_val = ferrite_bf16_to_f32(v_bf16[v_off]);
        const float delta = beta * (v_val - sk);

        s0 = fmaf(delta, k0, s0);
        s1 = fmaf(delta, k1, s1);
        s2 = fmaf(delta, k2, s2);
        s3 = fmaf(delta, k3, s3);

        const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
        if (lane == 0u) {
            out_bf16[v_off] = ferrite_f32_to_bf16(y);
        }
    }

    __builtin_nontemporal_store(s0, dst_plane + state_off + 0u);
    __builtin_nontemporal_store(s1, dst_plane + state_off + 1u);
    __builtin_nontemporal_store(s2, dst_plane + state_off + 2u);
    __builtin_nontemporal_store(s3, dst_plane + state_off + 3u);
}

// ============================================================================
// Wave 23A — EXACT GDN recurrence + gated-norm epilogue for Qwen4-35B-A3B.
//
// Ground truth: libref/ref_gdn.cpp `recurrent_update_impl` (the decode form
// the parity harness runs for BOTH the T=5 prefill and the T=1 decode, so
// state persistence across steps is verified by construction).
//
// Exact-math deltas vs `ferrite_gdn_recurrent_k128_v128` above:
//   1. Head mapping: k_head = v_head / (n_v_heads / n_k_heads) — the
//      reference's `hk = h / grp` (grouped), NOT `v_head % n_k_heads`.
//   2. Per-token in-kernel L2 norm of q and k: qs = 1/sqrt(sum q^2 + l2_eps)
//      * q_scale (q_scale = 1/sqrt(head_k), the reference's required query
//      scale), ks = 1/sqrt(sum k^2 + l2_eps); l2_eps = 1e-6.
//   3. Decay from the container's A_log: g = -exp(a_log[hv]) *
//      softplus(a[hv] + dt_bias[hv]); softplus is the reference's two-sided
//      stable form with the FLA cutoff (x > 20 -> x).
//   4. beta = sigmoid(b[hv]) from the fused a|b plane.
//   5. The intermediate o is stored BF16 (the reference's act-dtype store)
//      and the epilogue quantises the STORED value, read back from memory.
//
// Split for zero spills (modular beats spilling): this kernel owns the
// recurrence and writes `orow` bf16 [T, n_v_heads, 128]; the companion
// `ferrite_gdn_norm_gate_had_i8` below owns the gated RMS norm * act(z), the
// FWHT-128 rotation and the symmetric per-128 i8 quantize. Both keep every
// live set in scalar VGPRs: 0 B private segment, 0 spills.
//
// Geometry (Wave 34A): grid (4, n_v_heads), block 128 (four Wave32 waves).
// Each wave owns EIGHT consecutive value channels (E_PER_WAVE = 8), so one
// workgroup covers 32 channels of head hv = blockIdx.y and grid.x drops
// 8 -> 4. The per-(t, hv) work that is identical across all 128 e
// channels now runs ONCE instead of 128 times:
//   - the f64 gate chain (a_coeff, softplus, decay, beta) computes in
//     thread 0 and broadcasts through __shared__ (thread 0 keeps `double`,
//     so decay/beta stay bit-exact vs the old all-thread chain);
//   - the q/k slice load + L2 norm runs in wave 0 and broadcasts through
//     __shared__ (every wave of every block loaded the SAME q/k row 32x).
// The 32 lanes still hold the 128 K-dims (d = lane*4..lane*4+3) and walk
// t = 0..T-1; each (t, e) state row loads/stores through ONE float4 per
// lane (16 B, 512 B coalesced per wave) and the per-element arithmetic
// keeps the old order verbatim -> bit-exact. Workgroups: 4 * n_v = 128 at
// T=1 and 4 * n_v * C = 2048 at C=16.
//
// Wave 34A A/B (live R9700, E_PER_WAVE 4 -> 8): every wave now streams
// EIGHT state rows, so the unrolled body keeps 8 independent float4 loads
// in flight and the per-block gate/qk-norm prologue runs half as often.
// Measured: gdn_recurrent C=16 multiseq 0.336 -> 0.191 ms (fixture) and
// 271 -> 165 us/call in situ; the T=8 spec recurrence 138 -> 85 us/call;
// T=1 22.5 -> 16.0 us/call. 93 VGPRs, 0 spills (hsaco gate).
// ============================================================================
#define FERRITE_GDN_E_PER_WAVE 8u

// Wave 45A: the chain body is template-parameterized on E_PER_WAVE (the
// Wave 41A spec-body precedent) so the probe twin
// `ferrite_gdn_recurrent_exact_e16` (E = 16, grid.x = 2) can run the adjacent
// in-binary A/B; the manifest kernel keeps the E = 8 instantiation.
template <uint32_t E>
__device__ __forceinline__ void ferrite_w45_gdn_chain_body(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,   // [T, conv_ch] bf16 conv+SiLU output (q|k|v)
    const uint16_t* __restrict__ z_bf16,     // [T, v_dim] bf16 output gate (ssm_inz right)
    const float* __restrict__ ab,            // [T, 2*n_v_heads] f32: a[t*64+hv] | b[t*64+32+hv]
    const float* __restrict__ a_log,         // [n_v_heads] f32 (A_log decoded from bf16)
    const float* __restrict__ dt_bias,       // [n_v_heads] f32
    float* __restrict__ state,               // [n_v_heads, 128, 128] f32, S[vh][e][d], in place
    uint16_t* __restrict__ orow,             // [T, n_v_heads, 128] bf16 recurrence output
    uint32_t n_k_heads,                      // 16
    uint32_t conv_ch,                        // 8192 = 2*k_dim + v_dim
    float q_scale,                           // 1/sqrt(head_k)
    float l2_eps,                            // 1e-6
    float sp_thr                             // softplus cutoff (20)
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();          // v_head 0..n_v_heads-1
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;    // v heads per k head (2)
    const uint32_t kh = hv / grp;            // reference: hk = h / grp

    // Wave 31A broadcasts: the gate chain (thread 0, f64 -> bit-exact),
    // the L2-normed q/k slice (wave 0), and the f64 a_coeff it feeds.
    __shared__ double s_acoeff;               // -exp((double)a_log[hv])
    __shared__ float s_decay;                 // (float)exp(a_coeff * softplus)
    __shared__ float s_beta;                  // (float)sigmoid(b_in)
    __shared__ float s_q[128];                // normed q slice (wave 0)
    __shared__ float s_k[128];                // normed k slice (wave 0)

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    // q|k|v column layout: q = [0, k_dim), k = [k_dim, 2 k_dim), v = [2 k_dim, conv_ch),
    // with k_dim = n_k_heads * 128. Lane-invariant per-head bases.
    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        // a and b: fused [T, 64] projection rows, a = [0, n_v), b = [n_v, 2n_v).
        // ONE thread per block runs the f64 chain (128x fewer FP64
        // transcendentals); thread 0 reads its own s_acoeff write, so no
        // second barrier is needed before it.
        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            // Two-sided stable softplus with the FLA cutoff (ref act_softplus).
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        // Wave 0 loads this token's q and k slice (4 dims per lane) and
        // L2-norms it ONCE for the whole block (all waves share kh).
        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        // This wave's E value channels: the state row lives in 4
        // VGPRs across the whole e iteration (zero extra VGPRs, no spill),
        // and the per-(t, e) arithmetic below is the old chain verbatim.
        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = blockIdx.x * (4u * E)
                + wave * E + ei;
            const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
            const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
            float s0 = s4.x, s1 = s4.y, s2 = s4.z, s3 = s4.w;

            // Decay, then the delta rule: S *= e^g; sk2 = S k; S += beta (v - sk2) k^T.
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);

            // o[e] = S q (the updated state), stored bf16 for the epilogue.
            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }

            *reinterpret_cast<float4*>(state + st_off) = make_float4(s0, s1, s2, s3);
        }
    }
}

#define FERRITE_W45_GDN_CHAIN_ARGS \
    const StepControlSlot* __restrict__ ctrl, \
    const uint16_t* __restrict__ qkv_conv, \
    const uint16_t* __restrict__ z_bf16, \
    const float* __restrict__ ab, \
    const float* __restrict__ a_log, \
    const float* __restrict__ dt_bias, \
    float* __restrict__ state, \
    uint16_t* __restrict__ orow, \
    uint32_t n_k_heads, \
    uint32_t conv_ch, \
    float q_scale, \
    float l2_eps, \
    float sp_thr

// Wave 45A: the manifest chain kernel keeps the E = 8 instantiation of the
// templated body verbatim (the probe twin `ferrite_gdn_recurrent_exact_e16`
// sits with the other Wave 45A probe twins at the bottom of this file).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact(FERRITE_W45_GDN_CHAIN_ARGS) {
    ferrite_w45_gdn_chain_body<FERRITE_GDN_E_PER_WAVE>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr);
}

// Wave 32A — speculative-decoding companion of `ferrite_gdn_recurrent_exact`:
// the IDENTICAL chain-mode body (bit-exact per cell) plus per-token state
// snapshots for lossless rollback. After updating s0..s3 for token `t`
// (t < t_count - 1), each wave stores its E_PER_WAVE state elements into
// `state_snaps[t]`, so a T = 8 verify step that commits n_commit < 8 tokens
// restores the EXACT post-token-(n_commit-1) state with ONE D2D copy of
// slot n_commit - 1. `state_snaps == nullptr` (every non-speculative step,
// including all prefill and T = 1 decode) skips the stores entirely.
// Layout: `state_snaps[t * snap_t_stride_el + <same offset as state>]`;
// the host sizes the plane [t_count - 1][n_gdn][n_v * 128 * 128] so one
// contiguous copy restores every layer at once.
//
// Geometry (Wave 34A): the EXACT Wave 31A shape — grid (4, n_v_heads),
// block 128, E_PER_WAVE = 8 channels per wave, the f64 gate chain on
// thread 0 broadcast through __shared__, and the L2-normed q/k slice
// loaded once by wave 0 (the pre-merge companion still ran the old
// grid (32, n_v_heads) per-thread shape: 4x the FP64 transcendentals
// and 4x the q/k row loads, ~17 ms vs ~2.5 ms at T=8). The arithmetic
// order per (t, e) is verbatim `ferrite_gdn_recurrent_exact` -> 0.000e0
// bit-exact with it.
//
// Wave 38C: grid.z = n_seqs. The four trailing stride arguments give
// every plane its per-sequence element offset; `seq = blockIdx.z` is
// added to each plane base once at kernel entry. ONE launch then
// replaces the C serial per-seq launches of the Wave 38B multi-seq
// spec dispatch (c=4: 4 x grid (4, n_v) serial -> 1 x grid
// (4, n_v, 4)). `grid.z == 1` (chain spec, c=1) keeps `seq == 0`, so
// every stride term multiplies to zero and the body is the Wave 34A
// kernel's arithmetic verbatim — bit-exact either way.
//
// Wave 40A — ANCHOR REPLAY: the kernel writes ZERO state. `state` is
// the PRE-STEP ANCHOR S_0 (read-only): the 8 tokens replay 100% in
// registers (the per-(t, e) chain is the Wave 34A body verbatim, so
// `orow` stays bit-exact), and only `orow` reaches VRAM. The old
// per-token state snapshots (420 MiB/seq of write-only traffic) are
// gone: the commit kernel `ferrite_gdn_recurrent_exact_commit` below
// replays t = 0..n_commit-1 from the SAME anchor and writes S_n in
// place, so the spec buffer carries 15.25 MiB of per-layer replay
// planes at C=4 instead of 1.85 GiB of snapshots. The three snapshot
// arguments (state_snaps, snap_t_stride_el, seq_snap_stride) leave the
// ABI; `qkv_conv` / `ab` now ride the gdn_conv_replay / gdn_ab_replay
// planes with the SAME row layout the old gdn_conv_out / gdn_ab_f32
// planes had (per-(gdn, seq) regions of t_count rows).
// Wave 41A: the spec body is template-parameterized on E_PER_WAVE so the
// probe twin `ferrite_gdn_recurrent_exact_spec_e4` (E = 4, grid.x = 8, ~half
// the state VGPRs) can run the adjacent in-binary A/B; the manifest kernel
// keeps the E = 8 instantiation verbatim.
template <uint32_t E>
__device__ __forceinline__ void ferrite_w41_gdn_spec_body(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    uint64_t seq_qkv_stride,           // bf16 elements per seq (t_block * conv_ch)
    uint64_t seq_ab_stride,            // f32 elements per seq (t_block * 2*n_v)
    uint64_t seq_y_stride,             // bf16 elements per seq (t_block * n_v * 128)
    uint64_t seq_state_stride          // f32 elements per state slot (n_v*128*128)
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();          // v_head 0..n_v_heads-1
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;    // v heads per k head (2)
    const uint32_t kh = hv / grp;            // reference: hk = h / grp

    // Wave 38C: seq = blockIdx.z — every plane base takes the sequence's
    // element offset once; grid.z == 1 leaves seq == 0 (zero overhead).
    const uint32_t seq = blockIdx.z;
    qkv_conv += static_cast<uint64_t>(seq) * seq_qkv_stride;
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;

    // Wave 31A broadcasts: the gate chain (thread 0, f64 -> bit-exact),
    // the L2-normed q/k slice (wave 0), and the f64 a_coeff it feeds.
    __shared__ double s_acoeff;               // -exp((double)a_log[hv])
    __shared__ float s_decay;                 // (float)exp(a_coeff * softplus)
    __shared__ float s_beta;                  // (float)sigmoid(b_in)
    __shared__ float s_q[128];                // normed q slice (wave 0)
    __shared__ float s_k[128];                // normed k slice (wave 0)

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    // q|k|v column layout: q = [0, k_dim), k = [k_dim, 2 k_dim), v = [2 k_dim, conv_ch),
    // with k_dim = n_k_heads * 128. Lane-invariant per-head bases.
    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    // Wave 40A: the anchor state S_0 loads into registers ONCE (4 floats
    // per lane x E_PER_WAVE channels = 32 VGPRs; the `#pragma unroll`
    // constant indices scalarize the arrays away — the gate asserts
    // 0 B private segment). Every token then replays in registers and
    // the kernel never writes `state` back.
    float st0[E], st1[E],
          st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        // a and b: ONE thread per block runs the f64 chain (128x fewer
        // FP64 transcendentals); thread 0 reads its own s_acoeff write,
        // so no second barrier is needed before it.
        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            // Two-sided stable softplus with the FLA cutoff (ref act_softplus).
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        // Wave 0 loads this token's q and k slice (4 dims per lane) and
        // L2-norms it ONCE for the whole block (all waves share kh).
        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        // This wave's E value channels: the anchor rows live in
        // the hoisted st0..st3 registers (Wave 40A anchor replay), and the
        // per-(t, e) arithmetic below is the exact kernel's chain verbatim.
        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = blockIdx.x * (4u * E)
                + wave * E + ei;
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            // Decay, then the delta rule: S *= e^g; sk2 = S k; S += beta (v - sk2) k^T.
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            // o[e] = S q (the updated state), stored bf16 for the epilogue.
            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }
        }
    }
}

#define FERRITE_W41_GDN_SPEC_ARGS \
    const StepControlSlot* __restrict__ ctrl, \
    const uint16_t* __restrict__ qkv_conv, \
    const uint16_t* __restrict__ z_bf16, \
    const float* __restrict__ ab, \
    const float* __restrict__ a_log, \
    const float* __restrict__ dt_bias, \
    float* __restrict__ state, \
    uint16_t* __restrict__ orow, \
    uint32_t n_k_heads, \
    uint32_t conv_ch, \
    float q_scale, \
    float l2_eps, \
    float sp_thr, \
    uint64_t seq_qkv_stride, \
    uint64_t seq_ab_stride, \
    uint64_t seq_y_stride, \
    uint64_t seq_state_stride

// Wave 41A: the E = 4 anchor twin (probe-only, the w41a/w41b A/B record)
// and the Wave 42C probe-only E = 8 anchor instantiation (w42a_probe's
// A side: the pre-promotion manifest body). BOTH keep the Wave 40A
// anchor-replay template body — the manifest slots now hold the
// Wave 42A snap7 winners (defined at the bottom of this file):
//   ferrite_gdn_recurrent_exact_spec    = snap7 one-pass spec (20-arg ABI),
//   ferrite_gdn_recurrent_exact_commit  = zero-replay gather (11-arg ABI).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e4(FERRITE_W41_GDN_SPEC_ARGS) {
    ferrite_w41_gdn_spec_body<4u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias, state,
        orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        seq_qkv_stride, seq_ab_stride, seq_y_stride, seq_state_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_anchor(FERRITE_W41_GDN_SPEC_ARGS) {
    ferrite_w41_gdn_spec_body<8u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias, state,
        orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        seq_qkv_stride, seq_ab_stride, seq_y_stride, seq_state_stride);
}

// ============================================================================
// Wave 40A — anchor-replay COMMIT kernel: the post-verify state write of
// the DFlash2 spec rollback. The spec verify leaves `gdn_state_all` at the
// pre-step anchor S_0; this kernel replays t = 0..n[seq]-1 from the SAME
// anchor with the EXACT same E_PER_WAVE=8 FP32 chain (the spec kernel's
// per-(t, e) arithmetic verbatim — decay, sk2, uu, s += uu k) and writes
// S_n in place. ONE launch covers ALL (n_v_heads, n_gdn, C) triples.
//
// Geometry: grid (4, n_v_heads, n_gdn * C), block 128 (four Wave32 waves,
// E_PER_WAVE = 8 channels each; blockIdx.x is the e-block EXACTLY like the
// spec kernel). `blockIdx.z = gdn * C + seq`: the (gdn, seq) decomposition
// keeps every plane index host-stride-derived. The y = S q reduction is
// SKIPPED — commit consumes no output row and the state chain is
// elementwise in y, so the kernel does half the spec kernel's reductions.
//
// The per-seq n_commit counts arrive as the four trailing u32 args (the
// Wave 38B `ferrite_spec_state_restore_seqs` contract): n == 0 or n >= the
// replay bound exits (n >= block_len replays the full chain; n == 0 means
// the anchor is already correct).
// ============================================================================
template <uint32_t E>
__device__ __forceinline__ void ferrite_w41_gdn_commit_body(
    const uint16_t* __restrict__ qkv_conv,   // gdn_conv_replay LAYER-0 base
    const float* __restrict__ ab,            // gdn_ab_replay LAYER-0 base
    const float* __restrict__ a_log,         // gdn_a_log_f32 LAYER-0 base
    const float* __restrict__ dt_bias,       // gdn_dt_bias_f32 LAYER-0 base
    float* __restrict__ state,               // gdn_state_all base
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    uint64_t conv_layer_stride,              // bf16 elements per gdn layer (C * 8 * conv_ch)
    uint64_t ab_layer_stride,                // f32 elements per gdn layer (C * 8 * 2*n_v)
    uint64_t conv_seq_stride,                // bf16 elements per seq region (8 * conv_ch)
    uint64_t ab_seq_stride,                  // f32 elements per seq region (8 * 2*n_v)
    uint64_t a_log_stride,                   // BYTES per gdn layer (n_v * 4)
    uint64_t dtb_stride,                     // BYTES per gdn layer (n_v * 4)
    uint64_t state_stride,                   // f32 elements per state slot (n_v*128*128)
    uint64_t carved_ns,                      // seq slots per layer in gdn_state_all
    uint32_t n_gdn,
    uint32_t c_seqs,
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();             // v_head 0..n_v_heads-1
    const uint32_t z = blockIdx.z;
    const uint32_t gdn = z / c_seqs;
    const uint32_t seq = z - gdn * c_seqs;
    const uint32_t n = (seq == 0u) ? n0 : (seq == 1u) ? n1 : (seq == 2u) ? n2 : n3;
    if (gdn >= n_gdn || n == 0u) return;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;

    __shared__ double s_acoeff;
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    // Per-(gdn, seq) plane bases: the replay rows + the state slot.
    qkv_conv += static_cast<uint64_t>(gdn) * conv_layer_stride
        + static_cast<uint64_t>(seq) * conv_seq_stride;
    ab += static_cast<uint64_t>(gdn) * ab_layer_stride
        + static_cast<uint64_t>(seq) * ab_seq_stride;
    a_log += static_cast<uint64_t>(gdn) * a_log_stride / 4u;
    dt_bias += static_cast<uint64_t>(gdn) * dtb_stride / 4u;
    state += (static_cast<uint64_t>(gdn) * carved_ns + seq) * state_stride;

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    // The anchor S_0 loads into registers ONCE (same hoist as the spec
    // kernel; unrolled constant indices scalarize the arrays).
    float st0[E], st1[E],
          st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < n; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = blockIdx.x * (4u * E)
                + wave * E + ei;
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;
        }
    }

    // Write the committed state S_n in place (ONE float4 per lane per
    // channel — the anchor slot is consumed by this write).
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(state + st_off) =
            make_float4(st0[ei], st1[ei], st2[ei], st3[ei]);
    }
}

#define FERRITE_W41_GDN_COMMIT_ARGS \
    const uint16_t* __restrict__ qkv_conv, \
    const float* __restrict__ ab, \
    const float* __restrict__ a_log, \
    const float* __restrict__ dt_bias, \
    float* __restrict__ state, \
    uint32_t n_k_heads, \
    uint32_t conv_ch, \
    float q_scale, \
    float l2_eps, \
    float sp_thr, \
    uint64_t conv_layer_stride, \
    uint64_t ab_layer_stride, \
    uint64_t conv_seq_stride, \
    uint64_t ab_seq_stride, \
    uint64_t a_log_stride, \
    uint64_t dtb_stride, \
    uint64_t state_stride, \
    uint64_t carved_ns, \
    uint32_t n_gdn, \
    uint32_t c_seqs, \
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3

// Wave 41A: the E = 4 commit twin (probe-only, the w41b discriminator)
// and the Wave 42C probe-only E = 8 replay instantiation (w42a_probe's
// A-side commit). BOTH keep the Wave 40A anchor-replay commit template
// body; the manifest commit slot now holds the Wave 42A zero-replay
// gather winner `ferrite_gdn_state_snap_restore` re-body (defined at the
// bottom of this file under the manifest name).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_commit_e4(FERRITE_W41_GDN_COMMIT_ARGS) {
    ferrite_w41_gdn_commit_body<4u>(qkv_conv, ab, a_log, dt_bias, state,
        n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        conv_layer_stride, ab_layer_stride, conv_seq_stride, ab_seq_stride,
        a_log_stride, dtb_stride, state_stride, carved_ns,
        n_gdn, c_seqs, n0, n1, n2, n3);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_commit_replay(FERRITE_W41_GDN_COMMIT_ARGS) {
    ferrite_w41_gdn_commit_body<8u>(qkv_conv, ab, a_log, dt_bias, state,
        n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        conv_layer_stride, ab_layer_stride, conv_seq_stride, ab_seq_stride,
        a_log_stride, dtb_stride, state_stride, carved_ns,
        n_gdn, c_seqs, n0, n1, n2, n3);
}

// Wave 23A companion epilogue: per-(token, v_head) gated RMS norm, output
// gate, FWHT-128 rotation and symmetric per-128 i8 quantize of the stored
// bf16 recurrence output. Ground truth: ref_gdn.cpp's folded epilogue
// (`stt(o, r)` then `q8_group` reading the STORED o back) + the container's
// `ssm_out.weight` transform (`fwht128` -> rotate before quantize).
//
// Exact math: sc = rsqrt(mean(orow^2) + eps); r = orow * sc * w[e] * act(z);
// act = sigmoid (the container's output_gate_type) or silu; r is rounded
// through bf16 (the reference stores o, then quantises the stored value),
// FWHT-128 per 128-channel head, symmetric i8 with scale = amax/127
// (amax > 0, else 1.0 — the reference q8_group).
//
// Geometry: grid (T, n_v_heads), block 32 (Wave32). One wave owns one
// (t, v_head) 128-dim row: 4 channels per lane, register-only FWHT via
// ferrite_fwht128_wave32. 0 B private segment, 0 spills.
// Wave 31A — FP32 hardware activation: the f64 `exp(-z)` ran 4x per thread
// on the 1/32-rate RDNA 4 FP64 unit right before the product rounded to
// 7-bit BF16. `expf` keeps the chain FP32 (no FP64 instruction in the ISA,
// cleaner VGPR codegen); the bf16 store-read-back rounding below still
// quantises the gated product, and the 120/120 layer trace plus the
// single-vs-batched parity gates decide keep/drop.
__device__ __forceinline__ float ferrite_act_f32(float z, uint32_t sigmoid_sel) {
    const float s = 1.0f / (1.0f + expf(-z));
    return sigmoid_sel ? s : z * s;
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_norm_gate_had_i8(
    const uint16_t* __restrict__ orow,     // [T, n_v_heads, 128] bf16 recurrence output
    const uint16_t* __restrict__ z_bf16,   // [T, v_dim] bf16 output gate
    const float* __restrict__ norm_w,      // [128] f32 PLAIN weight (wadd = 0, ssm_norm)
    int8_t* __restrict__ out_i8,           // [T, v_dim] i8 codes (FWHT-rotated basis)
    float* __restrict__ out_scales,        // [T, n_v_heads] f32 one scale per 128 block
    uint32_t n_v_heads,
    float n_eps,                           // gated-RMS-norm eps (1e-6)
    uint32_t act_sigmoid                   // 1 = sigmoid (container), 0 = silu
) {
    const uint32_t t = blockIdx.x;
    const uint32_t hv = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row_base = (static_cast<uint64_t>(t) * n_v_heads + hv) * 128u + lane * 4u;

    // Load the stored bf16 o (read-back semantics) and the gate z.
    float r0 = ferrite_bf16_to_f32(orow[row_base + 0u]);
    float r1 = ferrite_bf16_to_f32(orow[row_base + 1u]);
    float r2 = ferrite_bf16_to_f32(orow[row_base + 2u]);
    float r3 = ferrite_bf16_to_f32(orow[row_base + 3u]);
    const uint64_t z_base = static_cast<uint64_t>(t) * (n_v_heads * 128u) + hv * 128u + lane * 4u;
    float z0 = ferrite_bf16_to_f32(z_bf16[z_base + 0u]);
    float z1 = ferrite_bf16_to_f32(z_bf16[z_base + 1u]);
    float z2 = ferrite_bf16_to_f32(z_bf16[z_base + 2u]);
    float z3 = ferrite_bf16_to_f32(z_bf16[z_base + 3u]);

    // Gated RMS norm over the head's 128 channels: mean-square + eps.
    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    ss = wave32_reduce_sum(ss);
    const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);
    const float w0 = norm_w[lane * 4u + 0u];
    const float w1 = norm_w[lane * 4u + 1u];
    const float w2 = norm_w[lane * 4u + 2u];
    const float w3 = norm_w[lane * 4u + 3u];
    r0 = r0 * sc * w0 * ferrite_act_f32(z0, act_sigmoid);
    r1 = r1 * sc * w1 * ferrite_act_f32(z1, act_sigmoid);
    r2 = r2 * sc * w2 * ferrite_act_f32(z2, act_sigmoid);
    r3 = r3 * sc * w3 * ferrite_act_f32(z3, act_sigmoid);

    // Round through bf16: the reference stores o, then quantises the stored
    // value read back from memory.
    r0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r0));
    r1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r1));
    r2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r2));
    r3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r3));

    // FWHT-128 (unnormalised Sylvester, the fwht_128_inplace twin), then
    // symmetric i8 quantize with one scale per 128-channel head.
    ferrite_fwht128_wave32(r0, r1, r2, r3);
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;   // ref q8_group
    const float inv = 1.0f / scale;
    out_i8[row_base + 0u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f)));
    out_i8[row_base + 1u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f)));
    out_i8[row_base + 2u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f)));
    out_i8[row_base + 3u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f)));
    if (lane == 0u) out_scales[static_cast<uint64_t>(t) * n_v_heads + hv] = scale;
}

// ============================================================================
// Wave 30B — grid.z multiseq companions for LOCKSTEP BATCHED DECODE.
//
// At `--batch-seqs C` the batched runner walks C sequences at ONE token
// each (`ctrl->batch_tokens == 1`). The Wave 29A dispatch replicated the
// per-seq phases C times serially (16 recurrent launches x 30 GDN layers =
// 480 serial launches at C = 16). Each companion below folds the C
// serial launches into ONE parallel launch: `seq = blockIdx.z`, grid
// z = n_seqs, every per-seq plane base passed UNOFFSET by the host and
// indexed by `seq * <stride>` inside the kernel. The per-seq arithmetic is
// the single-seq kernel's chain VERBATIM (same t = 0 body, same folds), so
// the outputs are bit-exact (0.000e0) vs the replicated single-seq loop.
// `n_seqs == 1` (chain prefill / T=1 decode) never reaches these kernels.
// ============================================================================
// Wave 31A: same E_PER_WAVE geometry as `ferrite_gdn_recurrent_exact` above
// (Wave 34A: E_PER_WAVE = 8, grid (4, n_v_heads, n_seqs)); `seq = blockIdx.z`
// keeps the Wave 30B lockstep folding (grid.z = n_seqs, ONE launch).
// In batched decode `t_count == 1`, so the per-t gate chain and the q/k
// norm run ONCE per (seq, hv) and the E_PER_WAVE state rows stream
// float4 through the wave's 4 VGPRs — the per-element arithmetic is the
// single kernel's chain verbatim (bit-exact).
template <uint32_t E>
__device__ __forceinline__ void ferrite_w41_gdn_multiseq_body(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,   // [n_seqs, conv_ch] bf16 conv output (q|k|v)
    const uint16_t* __restrict__ z_bf16,     // unused (ABI symmetry with the single twin)
    const float* __restrict__ ab,            // [n_seqs, 2*n_v] f32 a|b rows
    const float* __restrict__ a_log,         // [n_v] f32 (per-layer, shared)
    const float* __restrict__ dt_bias,       // [n_v] f32 (per-layer, shared)
    float* __restrict__ state,               // LAYER base; slot = state + seq * state_stride
    uint16_t* __restrict__ orow,             // [n_seqs, n_v*128] bf16 recurrence output
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    uint64_t ab_stride,                      // f32 elements per seq row of ab (2*n_v)
    uint64_t y_stride,                       // elements per seq row of orow (n_v*128)
    uint64_t state_stride                    // f32 elements per seq slot of state (n_v*128*128)
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();          // v_head 0..n_v-1
    const uint32_t seq = blockIdx.z;         // lockstep sequence 0..n_seqs-1
    const uint32_t t_count = ctrl->batch_tokens;   // 1 in batched decode
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;

    __shared__ double s_acoeff;               // -exp((double)a_log[hv])
    __shared__ float s_decay;                 // (float)exp(a_coeff * softplus)
    __shared__ float s_beta;                  // (float)sigmoid(b_in)
    __shared__ float s_q[128];                // normed q slice (wave 0)
    __shared__ float s_k[128];                // normed k slice (wave 0)

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    const uint32_t k_dim = n_k_heads * 128u;
    // Per-seq conv row base: q|k|v rows live at seq * conv_ch inside the
    // gdn_conv_out plane (row pitch = conv_ch).
    const uint64_t seq_base = static_cast<uint64_t>(seq) * conv_ch;
    const uint64_t q_off = seq_base + static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = q_off + k_dim;
    const uint64_t v_base = seq_base + 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;
    const uint64_t st_seq = seq * state_stride;

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[seq * ab_stride
                + static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[seq * ab_stride
                + static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = blockIdx.x * (4u * E)
                + wave * E + ei;
            const uint64_t st_off = st_seq
                + (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
            // Wave 34A A/B (live R9700): the non-temporal scalar load/store
            // variant of this state stream measured NEUTRAL in situ (272.0
            // vs 271.0 us/call at C = 16) and in the 512 MiB fixture (0.336
            // vs 0.335 ms) — the 32 MiB state already fits the Infinity
            // Cache beside the weights, so the cached float4 form stays
            // (2 vector instructions per e, not 8 scalars).
            const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
            float s0 = s4.x, s1 = s4.y, s2 = s4.z, s3 = s4.w;

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);

            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[seq * y_stride
                    + (static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }

            *reinterpret_cast<float4*>(state + st_off) = make_float4(s0, s1, s2, s3);
        }
    }
}

#define FERRITE_W41_GDN_MULTI_ARGS \
    const StepControlSlot* __restrict__ ctrl, \
    const uint16_t* __restrict__ qkv_conv, \
    const uint16_t* __restrict__ z_bf16, \
    const float* __restrict__ ab, \
    const float* __restrict__ a_log, \
    const float* __restrict__ dt_bias, \
    float* __restrict__ state, \
    uint16_t* __restrict__ orow, \
    uint32_t n_k_heads, \
    uint32_t conv_ch, \
    float q_scale, \
    float l2_eps, \
    float sp_thr, \
    uint64_t ab_stride, \
    uint64_t y_stride, \
    uint64_t state_stride

// Wave 41A: the probe-only E = 4 twin (grid (8, n_v, C)) and the E = 16
// instantiation (grid (2, n_v, C)) for the C = 16 batched-decode adjacent
// A/B. Same template body -> bit-exact by construction.
// Wave 44A: the MANIFEST multiseq re-bodies at E_PER_WAVE = 16 — the
// w44a_probe leg G measured 75.5 vs 122.9 us/launch (0.62x) at C = 16
// (half the per-block gate/qk-norm prologue + barriers, twice the state
// rows in flight per wave); the e16 twin and the e4 record twin stay
// probe-only. Grid.x = 128 / (4 * 16) = 2.
// Wave 45A: the MANIFEST multiseq re-bodies AGAIN at E_PER_WAVE = 32 —
// the w45a_probe leg M measured 59.5 vs 76.4 us/launch (0.78x) at
// C = 16 with 0 byte diffs (grid.x = 128 / (4 * 32) = 1). The e16 and
// e4 twins stay bundled probe-only.
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_multiseq(FERRITE_W41_GDN_MULTI_ARGS) {
    ferrite_w41_gdn_multiseq_body<32u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias,
        state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        ab_stride, y_stride, state_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_multiseq_e4(FERRITE_W41_GDN_MULTI_ARGS) {
    ferrite_w41_gdn_multiseq_body<4u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias,
        state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        ab_stride, y_stride, state_stride);
}

// Wave 30B — batched twin of ferrite_gdn_norm_gate_had_i8 above: ONE launch
// covers every token row instead of T serial per-token launches. The tape
// routes ExactGdnNormGate here whenever T >= 2 (prefill chunks, DFlash2 and
// lockstep batched decode alike); T = 1 keeps the single-token kernel.
// Geometry: grid (n_v_heads, T, 1), block 32 (Wave32): hv = blockIdx.x,
// tok = blockIdx.y. The per-row body is the single kernel's chain VERBATIM
// (bit-exact); only the plane row pitches become kernel parameters:
//   orow       [T, n_v*128]  contiguous (row pitch n_v*128, in-kernel)
//   z_bf16     qkv z segment; row pitch = z_row_stride (qkv_width)
//   out_i8     [T, norm_width]; row pitch = out_i8_row_stride
//   out_scales [T, norm_width/128]; row pitch = out_scales_row_stride
__device__ __forceinline__ float ferrite_w63c_gdn_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_gdn_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_gdn_xor4(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ferrite_w63c_gdn_xor8(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, false));
}
__device__ __forceinline__ float ferrite_w63c_gdn_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ float ferrite_w63c_gdn_reduce_sum(float v) {
    v += ferrite_w63c_gdn_xor16(v);
    v += ferrite_w63c_gdn_xor8(v);
    v += ferrite_w63c_gdn_xor4(v);
    v += ferrite_w63c_gdn_xor2(v);
    v += ferrite_w63c_gdn_xor1(v);
    return v;
}

__device__ __forceinline__ float ferrite_w63c_gdn_reduce_max(float v) {
    v = fmaxf(v, ferrite_w63c_gdn_xor16(v));
    v = fmaxf(v, ferrite_w63c_gdn_xor8(v));
    v = fmaxf(v, ferrite_w63c_gdn_xor4(v));
    v = fmaxf(v, ferrite_w63c_gdn_xor2(v));
    v = fmaxf(v, ferrite_w63c_gdn_xor1(v));
    return v;
}

__device__ __forceinline__ void ferrite_w63c_gdn_fwht128(float &v0, float &v1, float &v2, float &v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    {
        const float s = (lane & 1) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_gdn_xor1(v0), p1 = ferrite_w63c_gdn_xor1(v1);
        float p2 = ferrite_w63c_gdn_xor1(v2), p3 = ferrite_w63c_gdn_xor1(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_gdn_xor2(v0), p1 = ferrite_w63c_gdn_xor2(v1);
        float p2 = ferrite_w63c_gdn_xor2(v2), p3 = ferrite_w63c_gdn_xor2(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_gdn_xor4(v0), p1 = ferrite_w63c_gdn_xor4(v1);
        float p2 = ferrite_w63c_gdn_xor4(v2), p3 = ferrite_w63c_gdn_xor4(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_gdn_xor8(v0), p1 = ferrite_w63c_gdn_xor8(v1);
        float p2 = ferrite_w63c_gdn_xor8(v2), p3 = ferrite_w63c_gdn_xor8(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16) ? -1.0f : 1.0f;
        float p0 = ferrite_w63c_gdn_xor16(v0), p1 = ferrite_w63c_gdn_xor16(v1);
        float p2 = ferrite_w63c_gdn_xor16(v2), p3 = ferrite_w63c_gdn_xor16(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

__device__ __forceinline__ float ferrite_w63c_bf16_round_f32(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return __uint_as_float((bits + rounding) & 0xFFFF0000u);
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_gdn_norm_gate_had_i8_batched(
    const uint16_t* __restrict__ orow,        // [T, n_v_heads*128] bf16 recurrence output
    const uint16_t* __restrict__ z_bf16,      // qkv z segment base (row 0); pitch z_row_stride
    const float* __restrict__ norm_w,         // [128] f32 PLAIN weight (wadd = 0, ssm_norm)
    int8_t* __restrict__ out_i8,              // [T, norm_width] i8 codes (FWHT-rotated basis)
    float* __restrict__ out_scales,           // [T, norm_width/128] f32 one scale per 128 block
    uint32_t n_v_heads,
    float n_eps,
    uint32_t act_sigmoid,
    uint64_t z_row_stride,
    uint64_t out_i8_row_stride,
    uint64_t out_scales_row_stride
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row_base = (static_cast<uint64_t>(tok) * n_v_heads + hv) * 128u + lane * 4u;
    const uint64_t z_base = static_cast<uint64_t>(tok) * z_row_stride + hv * 128u + lane * 4u;

    const uint2 rv = *reinterpret_cast<const uint2*>(orow + row_base);
    const uint2 zv = *reinterpret_cast<const uint2*>(z_bf16 + z_base);
    const float4 wv = *reinterpret_cast<const float4*>(norm_w + lane * 4u);

    float r0 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu));
    float r1 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16));
    float r2 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu));
    float r3 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16));

    const float z0 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x & 0xFFFFu));
    const float z1 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x >> 16));
    const float z2 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y & 0xFFFFu));
    const float z3 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y >> 16));

    float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
    ss = ferrite_w63c_gdn_reduce_sum(ss);
    const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);

    r0 = r0 * sc * wv.x * ferrite_act_f32(z0, act_sigmoid);
    r1 = r1 * sc * wv.y * ferrite_act_f32(z1, act_sigmoid);
    r2 = r2 * sc * wv.z * ferrite_act_f32(z2, act_sigmoid);
    r3 = r3 * sc * wv.w * ferrite_act_f32(z3, act_sigmoid);

    r0 = ferrite_w63c_bf16_round_f32(r0);
    r1 = ferrite_w63c_bf16_round_f32(r1);
    r2 = ferrite_w63c_bf16_round_f32(r2);
    r3 = ferrite_w63c_bf16_round_f32(r3);

    ferrite_w63c_gdn_fwht128(r0, r1, r2, r3);
    const float amax = ferrite_w63c_gdn_reduce_max(
        fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    const int32_t q0 = __float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f));
    const int32_t q1 = __float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f));
    const int32_t q2 = __float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f));
    const int32_t q3 = __float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f));
    const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                          | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                          | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                          | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    const uint64_t oi8 = static_cast<uint64_t>(tok) * out_i8_row_stride + hv * 128u + lane * 4u;
    *reinterpret_cast<uint32_t*>(out_i8 + oi8) = packed;
    if (lane == 0u) {
        out_scales[static_cast<uint64_t>(tok) * out_scales_row_stride + hv] = scale;
    }
}

// ============================================================================
// Wave 40A — PROBE-ONLY twin of the Wave 38C snapshot spec kernel (the
// w39c_probe `_nohs` precedent: registered in NO bundle, loaded by
// w40a_probe through `LoadedKernelTable::load_from_paths` for the
// adjacent anchor-vs-snapshot A/B). Verbatim the 819d6de body: per-token
// state snapshots (NT stores) + the per-token state write.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_snap(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,   // [t_count-1][...] f32, or nullptr
    uint64_t snap_t_stride_el,         // element stride between token slots
    uint64_t seq_qkv_stride,           // bf16 elements per seq (t_block * conv_ch)
    uint64_t seq_ab_stride,            // f32 elements per seq (t_block * 2*n_v)
    uint64_t seq_y_stride,             // bf16 elements per seq (t_block * n_v * 128)
    uint64_t seq_state_stride,         // f32 elements per state slot (n_v*128*128)
    uint64_t seq_snap_stride           // f32 elements per snapshot region (or 0)
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();          // v_head 0..n_v_heads-1
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;    // v heads per k head (2)
    const uint32_t kh = hv / grp;            // reference: hk = h / grp

    // Wave 38C: seq = blockIdx.z — every plane base takes the sequence's
    // element offset once; grid.z == 1 leaves seq == 0 (zero overhead).
    const uint32_t seq = blockIdx.z;
    qkv_conv += static_cast<uint64_t>(seq) * seq_qkv_stride;
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    if (state_snaps != nullptr) {
        state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;
    }

    // Wave 31A broadcasts: the gate chain (thread 0, f64 -> bit-exact),
    // the L2-normed q/k slice (wave 0), and the f64 a_coeff it feeds.
    __shared__ double s_acoeff;               // -exp((double)a_log[hv])
    __shared__ float s_decay;                 // (float)exp(a_coeff * softplus)
    __shared__ float s_beta;                  // (float)sigmoid(b_in)
    __shared__ float s_q[128];                // normed q slice (wave 0)
    __shared__ float s_k[128];                // normed k slice (wave 0)

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    // q|k|v column layout: q = [0, k_dim), k = [k_dim, 2 k_dim), v = [2 k_dim, conv_ch),
    // with k_dim = n_k_heads * 128. Lane-invariant per-head bases.
    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        // a and b: ONE thread per block runs the f64 chain (128x fewer
        // FP64 transcendentals); thread 0 reads its own s_acoeff write,
        // so no second barrier is needed before it.
        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            // Two-sided stable softplus with the FLA cutoff (ref act_softplus).
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        // Wave 0 loads this token's q and k slice (4 dims per lane) and
        // L2-norms it ONCE for the whole block (all waves share kh).
        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        // This wave's E_PER_WAVE value channels: the state row lives in 4
        // VGPRs across the whole e iteration (zero extra VGPRs, no spill),
        // and the per-(t, e) arithmetic below is the exact kernel's chain
        // verbatim.
        #pragma unroll
        for (uint32_t ei = 0u; ei < FERRITE_GDN_E_PER_WAVE; ++ei) {
            const uint32_t e = blockIdx.x * (4u * FERRITE_GDN_E_PER_WAVE)
                + wave * FERRITE_GDN_E_PER_WAVE + ei;
            const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
            const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
            float s0 = s4.x, s1 = s4.y, s2 = s4.z, s3 = s4.w;

            // Decay, then the delta rule: S *= e^g; sk2 = S k; S += beta (v - sk2) k^T.
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);

            // o[e] = S q (the updated state), stored bf16 for the epilogue.
            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }
            // Post-token-t state snapshot (only slots 0..t_count-2 are
            // needed; the final state rides `state` itself). Wave 34A:
            // the snapshot plane is 420 MiB of WRITE-ONLY traffic per
            // verify step — a cached fill would evict the weights/qkv
            // planes from the 64 MiB Infinity Cache mid-layer, so the
            // stores are non-temporal (streaming, no cache fill). The
            // clang HIP NT builtin takes scalars on gfx1201 (no float4
            // overload), same pattern as ferrite_gdn_recurrent_k128_v128.
            if (state_snaps != nullptr && t + 1u < t_count) {
                float* snap_ptr = state_snaps
                    + static_cast<uint64_t>(t) * snap_t_stride_el + st_off;
                __builtin_nontemporal_store(s0, snap_ptr + 0u);
                __builtin_nontemporal_store(s1, snap_ptr + 1u);
                __builtin_nontemporal_store(s2, snap_ptr + 2u);
                __builtin_nontemporal_store(s3, snap_ptr + 3u);
            }
            *reinterpret_cast<float4*>(state + st_off) = make_float4(s0, s1, s2, s3);
        }
    }
}

// ============================================================================
// Wave 42C — the MANIFEST spec kernel: the Wave 42A "snap7" one-pass
// speculative winner, promoted verbatim from the w42a_probe A/B (the
// probe-only `ferrite_gdn_recurrent_exact_spec_snap7` twin, deleted here).
//
// The Wave 40A anchor spec + `ferrite_gdn_recurrent_exact_commit` pair pays
// the GDN recurrence TWICE (8 tokens in the verify, then n_commit tokens
// again in the commit). This kernel runs the 8-token recurrence ONCE with
// the anchor-replay register chain (the `ferrite_w41_gdn_spec_body`
// arithmetic verbatim, so `orow` stays bit-exact) and:
//   * stores post-token snapshots for t = 0..t_count-2 into
//     `state_snaps` with non-temporal stores (7 slots at t_count = 8;
//     write-only traffic, no Infinity-Cache fill — the Wave 34A rule);
//   * writes the FINAL state (t = t_count-1) straight into `state`
//     (the gdn_state_all slot), so an n_commit == t_count sequence
//     needs ZERO restore work.
// The restore is then ONE gather of slot n_commit-1 per sequence with
// n_commit < t_count (`ferrite_gdn_recurrent_exact_commit` below);
// n_commit == 0 marks a dead slot (the engine's n_commits = min(k+1,
// budget) is >= 1 while a sequence lives), and n_commit >= t_count
// skips (the direct write IS the committed state).
//
// Wave 42A measurement (5 runs): B/A = 0.316-0.812 (1.23x-3.16x faster)
// at every n_commit >= 4, ties at n = 1, 0.000e0 finite diffs.
// 81 VGPR, 1040 B LDS, 0 priv/spills (hsaco gate).
//
// ABI: the Wave 38C `ferrite_gdn_recurrent_exact_spec_snap` argument list
// (20 args) verbatim — the same per-seq strides and the same snapshot
// layout [seq][t][n_gdn][state_el] (snap_t_stride_el = n_gdn * state_el,
// seq_snap_stride = (t_count-1) * n_gdn * state_el).
// ============================================================================
#define FERRITE_W45_GDN_SNAP7_ARGS \
    const StepControlSlot* __restrict__ ctrl, \
    const uint16_t* __restrict__ qkv_conv, \
    const uint16_t* __restrict__ z_bf16, \
    const float* __restrict__ ab, \
    const float* __restrict__ a_log, \
    const float* __restrict__ dt_bias, \
    float* __restrict__ state, \
    uint16_t* __restrict__ orow, \
    uint32_t n_k_heads, \
    uint32_t conv_ch, \
    float q_scale, \
    float l2_eps, \
    float sp_thr, \
    float* __restrict__ state_snaps, \
    uint64_t snap_t_stride_el, \
    uint64_t seq_qkv_stride, \
    uint64_t seq_ab_stride, \
    uint64_t seq_y_stride, \
    uint64_t seq_state_stride, \
    uint64_t seq_snap_stride

// Wave 45A: the snap7 body is template-parameterized on E_PER_WAVE (the
// Wave 41A spec-body precedent) so the probe twin
// `ferrite_gdn_recurrent_exact_spec_e16` (E = 16, grid.x = 2, st0..st3[16] =
// 64 anchor VGPRs) can run the adjacent in-binary A/B; the manifest
// kernel keeps the E = 8 instantiation verbatim.
// Wave 48A: the second template flag VEC_SNAP writes the post-token
// snapshot with ONE float4 non-temporal store instead of four scalar NT
// stores (the wave's 32 lanes x 16 B are contiguous; 4x fewer store
// instructions per (t, e), same memory traffic). Default false keeps
// every existing instantiation bit-identical.
template <uint32_t E, bool VEC_SNAP = false, bool PRECOMP = false, bool SNAP_BF16 = false>
__device__ __forceinline__ void ferrite_w45_gdn_snap7_body(FERRITE_W45_GDN_SNAP7_ARGS) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;

    const uint32_t seq = blockIdx.z;
    qkv_conv += static_cast<uint64_t>(seq) * seq_qkv_stride;
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    __shared__ double s_acoeff;
    __shared__ float s_decay;
    __shared__ float s_beta;
    // Wave 54A D3 (PRECOMP only): the per-token decay/beta arrays the
    // parallel pre-pass fills. The snap7 tape's t_count is the verify
    // BLOCK length (<= DF_BLOCK = 8); 32 slots cover every routing.
    __shared__ float s_decay_a[32];
    __shared__ float s_beta_a[32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }
    if constexpr (PRECOMP) {
        // Wave 54A D3: hoist the per-token tid0 double-precision chain
        // (softplus + exp + sigmoid) into a PARALLEL pre-pass — thread t
        // computes token t's decay/beta with the same double math and
        // the same values, so the t loop's critical path only reads two
        // LDS scalars instead of running the scalar double chain.
        __syncthreads(); // s_acoeff visible to every thread
        if (threadIdx.x < t_count) {
            const uint32_t t = threadIdx.x;
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay_a[t] = (float)exp(g);
            s_beta_a[t] = (float)(1.0 / (1.0 + exp(-b_in)));
        }
        __syncthreads();
    }

    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    // The anchor state S_0 loads into registers ONCE (the anchor-replay
    // hoist; `#pragma unroll` constant indices scalarize the arrays).
    float st0[E], st1[E],
          st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        if constexpr (!PRECOMP) {
            if (threadIdx.x == 0u) {
                const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
                const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
                const double x = a_in + (double)dtb;
                const double sp = (x > (double)sp_thr) ? x
                                : (x > 0.0) ? x + log1p(exp(-x))
                                            : log1p(exp(x));
                const double g = s_acoeff * sp;
                s_decay = (float)exp(g);
                s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
            }
        }

        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        float decay, beta;
        if constexpr (PRECOMP) {
            // Wave 54A D3: the pre-pass arrays (same double math, same
            // values — bit-exact vs the manifest instantiation).
            decay = s_decay_a[t];
            beta = s_beta_a[t];
        } else {
            decay = s_decay;
            beta = s_beta;
        }
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = blockIdx.x * (4u * E)
                + wave * E + ei;
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }
            // Post-token-t snapshot (slots 0..t_count-2; the final state
            // rides `state` itself). Non-temporal: write-only traffic,
            // no cache fill (the Wave 34A rule; clang HIP NT takes
            // scalars on gfx1201). Wave 48A: VEC_SNAP folds the four
            // scalar NT stores into ONE float4 NT store (the wave's 32
            // lanes' 16-B segments are contiguous).
            // Wave 56A leg G: SNAP_BF16 stores the snapshot as FOUR bf16
            // (one uint2 NT store, half the bytes) — the rollback's
            // accepted-boundary state is re-read at f32 precision from
            // the bf16 plane (the 5e-4-class rounding the conv-state
            // band absorbs; the w51A band retune precedent).
            if (t + 1u < t_count) {
                const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
                if constexpr (SNAP_BF16) {
                    uint16_t* snap16 = reinterpret_cast<uint16_t*>(state_snaps)
                        + static_cast<uint64_t>(t) * snap_t_stride_el + st_off;
                    const uint32_t p0 = static_cast<uint32_t>(ferrite_f32_to_bf16(s0))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(s1)) << 16);
                    const uint32_t p1 = static_cast<uint32_t>(ferrite_f32_to_bf16(s2))
                        | (static_cast<uint32_t>(ferrite_f32_to_bf16(s3)) << 16);
                    typedef unsigned ferrite_u2v __attribute__((ext_vector_type(2)));
                    const ferrite_u2v sv = {p0, p1};
                    __builtin_nontemporal_store(sv, reinterpret_cast<ferrite_u2v*>(snap16));
                } else if (VEC_SNAP) {
                    // clang HIP NT rejects HIP_vector_type<float,4>* as the
                    // address type; the ext_vector_type form is the
                    // accepted "vector of such types" (ferrite_i2v precedent).
                    float* snap_ptr = state_snaps
                        + static_cast<uint64_t>(t) * snap_t_stride_el + st_off;
                    typedef float ferrite_f4v __attribute__((ext_vector_type(4)));
                    const ferrite_f4v sv = {s0, s1, s2, s3};
                    __builtin_nontemporal_store(sv, reinterpret_cast<ferrite_f4v*>(snap_ptr));
                } else {
                    float* snap_ptr = state_snaps
                        + static_cast<uint64_t>(t) * snap_t_stride_el + st_off;
                    __builtin_nontemporal_store(s0, snap_ptr + 0u);
                    __builtin_nontemporal_store(s1, snap_ptr + 1u);
                    __builtin_nontemporal_store(s2, snap_ptr + 2u);
                    __builtin_nontemporal_store(s3, snap_ptr + 3u);
                }
            }
        }
    }

    // The FINAL state: ONE float4 per lane per channel into the seq's
    // gdn_state_all slot (an n_commit == t_count sequence needs no
    // restore; the shorter sequences' gather overwrites this slot).
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(state + st_off) =
            make_float4(st0[ei], st1[ei], st2[ei], st3[ei]);
    }
}

// Wave 45A: the manifest snap7 spec kernel PROMOTED the E = 16
// instantiation in place (the w45a_probe leg S measured 0.98x at
// C = 1 and 0.40x at C = 4 with 0 byte diffs; the host routes
// grid.x = 2 = 128 / (4 * 16)). The probe twin
// `ferrite_gdn_recurrent_exact_spec_e16` stays bundled at the bottom of
// this file (the Wave 44A keep-the-twins precedent).
// Wave 54A D3: the manifest instantiation PROMOTED the PRECOMP body
// in place (the w54a_probe runs 1+2 measured 0.803/0.800 at C=1 T=8
// and 0.912/0.910 on the C=4 e32 route, 0 byte diffs both runs;
// 113 -> 99 VGPR, 82 -> 60 SGPR, 0 spills). The per-token tid0
// double-precision chain rides the parallel pre-pass now; the probe
// twin `_spec_precomp` stays bundled (keep-the-twins precedent).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<16u, false, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

// ============================================================================
// Wave 42C — the MANIFEST commit kernel: the Wave 42A zero-replay
// gather winner, promoted verbatim from the w42a_probe A/B (the
// probe-only `ferrite_gdn_state_snap_restore` twin, deleted here). The
// f32 strided gather of the snap7 snapshot plane: the Wave 40A
// anchor-replay commit (t = 0..n-1 from the anchor, grid (4, n_v,
// n_gdn * C), block 128) is replaced by ONE copy of slot n_commit-1.
// Grid (n_gdn, 1, C), block 256: `blockIdx.z` = sequence,
// `blockIdx.x` = GDN layer; each block copies its ONE contiguous
// `[state_el]` block with float4 vector loads. 10 VGPR, 0 priv/spills.
// n == 0 (dead slot) and n >= block_len (the snap7 direct write IS
// the committed state — gdn_state_all already holds S_8) exit with
// ZERO work; the host skips the launch entirely when every sequence
// commits the full block.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_gdn_recurrent_exact_commit(
    const float* __restrict__ state_snaps,   // [C][block_len-1][n_gdn][state_el] f32
    float* __restrict__ state_all,           // [n_gdn][carved_ns][state_el] f32
    uint64_t state_el,                       // f32 elements per state slot (n_v*128*128)
    uint64_t seq_region_el,                  // f32 elements per seq snapshot region
    uint64_t carved_ns,                      // seq slots per layer in state_all
    uint32_t n_gdn,
    uint32_t block_len,                      // verify block length (DF_BLOCK)
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3
) {
    const uint32_t seq = blockIdx.z;
    const uint32_t n = (seq == 0u) ? n0 : (seq == 1u) ? n1 : (seq == 2u) ? n2 : n3;
    if (n == 0u || n >= block_len) return;
    const uint64_t slot = (uint64_t)(n - 1u) * n_gdn + blockIdx.x;
    const float* src = state_snaps
        + static_cast<uint64_t>(seq) * seq_region_el + slot * state_el;
    float* dst = state_all
        + (static_cast<uint64_t>(blockIdx.x) * carved_ns + seq) * state_el;
    for (uint64_t v = threadIdx.x; v < state_el / 4u; v += 256u) {
        *reinterpret_cast<float4*>(dst + v * 4u) =
            *reinterpret_cast<const float4*>(src + v * 4u);
    }
}
// ============================================================================
// Wave 44A — PROBE-ONLY GDN twins (adjacent A/B in w44a_probe leg G).
//
// Target 3: the manifest state loads/stores are ALREADY float4 (the
// Wave 34A note records the NT scalar variant measured NEUTRAL — 2
// vector instructions per e, not 8 scalars), and the E_PER_WAVE = 8
// inner loop is already fully unrolled. The remaining lever is the
// per-token chain STRUCTURE:
//
//   spec_mlp4 — the snap7 spec body at E_PER_WAVE = 4 (grid.x = 8, the
//     ferrite_gdn_recurrent_exact_spec_e4 geometry) with the per-token e
//     loop restructured into TWO-CHANNEL INTERLEAVED pairs: each step
//     runs two independent decay/sk2/uu/y chains, so the two 5-shuffle
//     reduce latencies overlap instead of serializing per channel.
//   multiseq_e16 — the manifest multiseq template body instantiated at
//     E_PER_WAVE = 16 (grid.x = 2): half the per-block gate/qk-norm
//     prologue + barrier count, twice the state rows in flight per
//     wave. The existing probe-only multiseq_e4 covers the E = 4
//     direction (w41a/w41b record).
//
// Both keep the per-(t, e) arithmetic verbatim -> bit-exact vs the
// manifest kernels. Gate budget: 0 B private segment, 0 VGPR/SGPR
// spills (manifest spec 81 VGPR / 1040 B LDS; multiseq 93 / 1040 B).
// ============================================================================

// spec_mlp4: E = 4 anchor-replay spec with 2-channel interleaved pairs.
// The 20-arg ABI is the manifest snap7 spec's verbatim (the probe feeds
// the same argument pack at grid [8, n_v, C]).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_mlp4(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_qkv_stride,
    uint64_t seq_ab_stride,
    uint64_t seq_y_stride,
    uint64_t seq_state_stride,
    uint64_t seq_snap_stride
) {
    constexpr uint32_t E = 4u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;

    const uint32_t seq = blockIdx.z;
    qkv_conv += static_cast<uint64_t>(seq) * seq_qkv_stride;
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    __shared__ double s_acoeff;
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    // Anchor hoist (the manifest's, at E = 4).
    float st0[E], st1[E],
          st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        // TWO-CHANNEL INTERLEAVED pairs: channels (p, p+1) run two
        // independent decay/sk2/uu/y chains per step so the reduce
        // latencies overlap. Per-chain arithmetic is the manifest's
        // verbatim (bit-exact); `#pragma unroll` scalarizes st*[p].
        #pragma unroll
        for (uint32_t p = 0u; p < E; p += 2u) {
            const uint32_t e_a = blockIdx.x * (4u * E) + wave * E + p;
            const uint32_t e_b = e_a + 1u;

            float a0 = st0[p], a1 = st1[p], a2 = st2[p], a3 = st3[p];
            float b0 = st0[p + 1u], b1 = st1[p + 1u], b2 = st2[p + 1u], b3 = st3[p + 1u];

            a0 *= decay; a1 *= decay; a2 *= decay; a3 *= decay;
            b0 *= decay; b1 *= decay; b2 *= decay; b3 *= decay;

            const float ska = wave32_reduce_sum(fmaf(a0, k0, fmaf(a1, k1, fmaf(a2, k2, a3 * k3))));
            const float skb = wave32_reduce_sum(fmaf(b0, k0, fmaf(b1, k1, fmaf(b2, k2, b3 * k3))));

            const float va = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e_a]);
            const float vb = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e_b]);
            const float ua = beta * (va - ska);
            const float ub = beta * (vb - skb);

            a0 = fmaf(ua, k0, a0); a1 = fmaf(ua, k1, a1);
            a2 = fmaf(ua, k2, a2); a3 = fmaf(ua, k3, a3);
            b0 = fmaf(ub, k0, b0); b1 = fmaf(ub, k1, b1);
            b2 = fmaf(ub, k2, b2); b3 = fmaf(ub, k3, b3);

            st0[p] = a0; st1[p] = a1; st2[p] = a2; st3[p] = a3;
            st0[p + 1u] = b0; st1[p + 1u] = b1; st2[p + 1u] = b2; st3[p + 1u] = b3;

            const float ya = wave32_reduce_sum(fmaf(a0, q0, fmaf(a1, q1, fmaf(a2, q2, a3 * q3))));
            const float yb = wave32_reduce_sum(fmaf(b0, q0, fmaf(b1, q1, fmaf(b2, q2, b3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e_a] = ferrite_f32_to_bf16(ya);
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e_b] = ferrite_f32_to_bf16(yb);
            }
            if (t + 1u < t_count) {
                const uint64_t off_a = (static_cast<uint64_t>(hv) * 128u + e_a) * 128u + lane * 4u;
                const uint64_t off_b = (static_cast<uint64_t>(hv) * 128u + e_b) * 128u + lane * 4u;
                float* snap_a = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + off_a;
                float* snap_b = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + off_b;
                __builtin_nontemporal_store(a0, snap_a + 0u);
                __builtin_nontemporal_store(a1, snap_a + 1u);
                __builtin_nontemporal_store(a2, snap_a + 2u);
                __builtin_nontemporal_store(a3, snap_a + 3u);
                __builtin_nontemporal_store(b0, snap_b + 0u);
                __builtin_nontemporal_store(b1, snap_b + 1u);
                __builtin_nontemporal_store(b2, snap_b + 2u);
                __builtin_nontemporal_store(b3, snap_b + 3u);
            }
        }
    }

    // FINAL state: ONE float4 per lane per channel (the manifest's tail).
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(state + st_off) =
            make_float4(st0[ei], st1[ei], st2[ei], st3[ei]);
    }
}

// multiseq_e16: the manifest multiseq template body at E_PER_WAVE = 16
// (probe launches grid [2, n_v_heads, n_seqs]).
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_multiseq_e16(FERRITE_W41_GDN_MULTI_ARGS) {
    ferrite_w41_gdn_multiseq_body<16u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias,
        state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        ab_stride, y_stride, state_stride);
}

// ============================================================================
// Wave 45A — PROBE-ONLY GDN twins (adjacent A/B in w45a_probe).
//
//   spec_e16  — the manifest snap7 body at E_PER_WAVE = 16 (grid.x = 2):
//     st0..st3[16] = 64 anchor VGPRs per lane; the keep rule demands
//     0 B private / 0 spills (the Wave 44A multiseq E = 16 instantiation
//     hit 77 VGPR / 0 spills with the same hoist shape).
//   e16 (chain) — the manifest chain body at E_PER_WAVE = 16 (grid.x = 2).
//   multiseq_e32 — the manifest multiseq body at E_PER_WAVE = 32
//     (grid.x = 1); keep only at 0 B private / 0 spills.
//
// All three instantiate the SAME template bodies -> bit-exact vs the
// manifest kernels by construction (the probe still diffs the planes).
// ============================================================================

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e16(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<16u>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_e16(FERRITE_W45_GDN_CHAIN_ARGS) {
    ferrite_w45_gdn_chain_body<16u>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_multiseq_e32(FERRITE_W41_GDN_MULTI_ARGS) {
    ferrite_w41_gdn_multiseq_body<32u>(ctrl, qkv_conv, z_bf16, ab, a_log, dt_bias,
        state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        ab_stride, y_stride, state_stride);
}
// ============================================================================
// Wave 48A — PROBE-ONLY snap7 spec twins (w48a_probe leg G, C = 1 / C = 4).
//
//   spec_e32 — E = 32, grid.x = 1: the per-token q/k-norm + gate-chain
//     prologue runs ONCE per (seq, hv) instead of twice (the w45a
//     multiseq E32 / grid.x = 1 win lever); st0..st3[32] = 128 anchor
//     VGPRs — the measured count + occupancy decide.
//   spec_e8  — E = 8, grid.x = 4: 2x the grid parallelism across the 64
//     CUs, 32 anchor VGPRs (the w45a record measured E16 0.40x over E8
//     at C = 4 — this re-measures it against the promoted manifest).
//   spec_vec — E = 16 with VEC_SNAP: the post-token snapshot rides ONE
//     float4 NT store instead of four scalar NT stores (4x fewer store
//     instructions per (t, e), identical memory traffic and values).
//
// All three instantiate the SAME template bodies as the manifest kernel
// (E = 16 scalar snaps) -> bit-exact by construction; the probe still
// diffs state + snaps + orow.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e32(FERRITE_W45_GDN_SNAP7_ARGS) {
    // Wave 54A D3: PRECOMP promoted in place on the shipped C=4 route
    // (w54a_probe runs 1+2: 0.912/0.910, 0 byte diffs; 177 -> 163
    // VGPR, 82 -> 60 SGPR, 0 spills). The probe twin
    // `_spec_e32_precomp` stays bundled.
    ferrite_w45_gdn_snap7_body<32u, false, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e8(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<8u>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_vec(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<16u, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

// Wave 54A D3 — PROBE-ONLY PRECOMP twin (w54a_probe leg D3, C = 1 / C = 4).
// The manifest E = 16 instantiation with the per-token tid0 double-precision
// decay/beta chain hoisted into a parallel pre-pass (s_decay_a / s_beta_a):
// same double math, same values -> BIT-EXACT vs the manifest kernel by
// construction. The t loop's critical path reads two LDS scalars instead of
// running the scalar double chain per token.
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_precomp(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<16u, false, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

// Wave 54A D3 — PROBE-ONLY: the PRECOMP lever on the SHIPPED C=4 route's
// E = 32 instantiation (grid.x = 1). Bit-exact vs `..._spec_e32`.
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e32_precomp(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<32u, false, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

// ============================================================================
// Wave 52A — PROBE-ONLY snap7 spec twins (w52a_probe leg 1, C = 1 / C = 4).
//
//   spec_e8_vec   — E = 8, grid.x = 4 WITH the VEC_SNAP float4 NT snapshot
//     store: the two w48a/w51a levers combined (2x the grid parallelism
//     across the 64 CUs + ONE float4 NT store per (t, e) instead of four
//     scalar NT stores). The snapshot layout is already contiguous per
//     (t, hv) — 32 lanes x 16 B per e, e-stride 512 B — so the float4
//     store changes instruction count only, never values.
//   spec_mlp8     — the Wave 44A two-channel interleaved body at
//     E_PER_WAVE = 8 (grid.x = 4): the mlp4 lever (overlapping the two
//     5-shuffle reduce latencies per step) at the w51a-recorded E = 8
//     geometry. Per-chain arithmetic is the manifest's verbatim ->
//     bit-exact vs the manifest kernel.
//
// Both instantiate the same template bodies / fold orders as the manifest
// kernel -> bit-exact by construction; the probe still diffs state +
// snaps + orow. Gate budget: 0 B private segment, 0 VGPR/SGPR spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_e8_vec(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<8u, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_mlp8(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    uint32_t conv_ch,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_qkv_stride,
    uint64_t seq_ab_stride,
    uint64_t seq_y_stride,
    uint64_t seq_state_stride,
    uint64_t seq_snap_stride
) {
    constexpr uint32_t E = 8u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hv = ferrite_block_y();
    const uint32_t t_count = ctrl->batch_tokens;
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;

    const uint32_t seq = blockIdx.z;
    qkv_conv += static_cast<uint64_t>(seq) * seq_qkv_stride;
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    __shared__ double s_acoeff;
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const float dtb = dt_bias[hv];
    if (threadIdx.x == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }

    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t q_off = static_cast<uint64_t>(kh) * 128u + lane * 4u;
    const uint64_t k_off = k_dim + q_off;
    const uint64_t v_base = 2ull * k_dim + static_cast<uint64_t>(hv) * 128u;

    // Anchor hoist (the manifest's, at E = 8).
    float st0[E], st1[E],
          st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * conv_ch;

        if (threadIdx.x == 0u) {
            const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
            const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
            const double x = a_in + (double)dtb;
            const double sp = (x > (double)sp_thr) ? x
                            : (x > 0.0) ? x + log1p(exp(-x))
                                        : log1p(exp(x));
            const double g = s_acoeff * sp;
            s_decay = (float)exp(g);
            s_beta = (float)(1.0 / (1.0 + exp(-b_in)));
        }

        if (wave == 0u) {
            const uint16_t* qrow = qkv_conv + tbase + q_off;
            const uint16_t* krow = qkv_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        // TWO-CHANNEL INTERLEAVED pairs (the mlp4 body verbatim at E = 8):
        // channels (p, p+1) run two independent decay/sk2/uu/y chains per
        // step so the reduce latencies overlap. Per-chain arithmetic is
        // the manifest's verbatim (bit-exact); `#pragma unroll`
        // scalarizes st*[p].
        #pragma unroll
        for (uint32_t p = 0u; p < E; p += 2u) {
            const uint32_t e_a = blockIdx.x * (4u * E) + wave * E + p;
            const uint32_t e_b = e_a + 1u;

            float a0 = st0[p], a1 = st1[p], a2 = st2[p], a3 = st3[p];
            float b0 = st0[p + 1u], b1 = st1[p + 1u], b2 = st2[p + 1u], b3 = st3[p + 1u];

            a0 *= decay; a1 *= decay; a2 *= decay; a3 *= decay;
            b0 *= decay; b1 *= decay; b2 *= decay; b3 *= decay;

            const float ska = wave32_reduce_sum(fmaf(a0, k0, fmaf(a1, k1, fmaf(a2, k2, a3 * k3))));
            const float skb = wave32_reduce_sum(fmaf(b0, k0, fmaf(b1, k1, fmaf(b2, k2, b3 * k3))));

            const float va = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e_a]);
            const float vb = ferrite_bf16_to_f32(qkv_conv[tbase + v_base + e_b]);
            const float ua = beta * (va - ska);
            const float ub = beta * (vb - skb);

            a0 = fmaf(ua, k0, a0); a1 = fmaf(ua, k1, a1);
            a2 = fmaf(ua, k2, a2); a3 = fmaf(ua, k3, a3);
            b0 = fmaf(ub, k0, b0); b1 = fmaf(ub, k1, b1);
            b2 = fmaf(ub, k2, b2); b3 = fmaf(ub, k3, b3);

            st0[p] = a0; st1[p] = a1; st2[p] = a2; st3[p] = a3;
            st0[p + 1u] = b0; st1[p + 1u] = b1; st2[p + 1u] = b2; st3[p + 1u] = b3;

            const float ya = wave32_reduce_sum(fmaf(a0, q0, fmaf(a1, q1, fmaf(a2, q2, a3 * q3))));
            const float yb = wave32_reduce_sum(fmaf(b0, q0, fmaf(b1, q1, fmaf(b2, q2, b3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e_a] = ferrite_f32_to_bf16(ya);
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e_b] = ferrite_f32_to_bf16(yb);
            }
            if (t + 1u < t_count) {
                const uint64_t off_a = (static_cast<uint64_t>(hv) * 128u + e_a) * 128u + lane * 4u;
                const uint64_t off_b = (static_cast<uint64_t>(hv) * 128u + e_b) * 128u + lane * 4u;
                float* snap_a = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + off_a;
                float* snap_b = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + off_b;
                __builtin_nontemporal_store(a0, snap_a + 0u);
                __builtin_nontemporal_store(a1, snap_a + 1u);
                __builtin_nontemporal_store(a2, snap_a + 2u);
                __builtin_nontemporal_store(a3, snap_a + 3u);
                __builtin_nontemporal_store(b0, snap_b + 0u);
                __builtin_nontemporal_store(b1, snap_b + 1u);
                __builtin_nontemporal_store(b2, snap_b + 2u);
                __builtin_nontemporal_store(b3, snap_b + 3u);
            }
        }
    }

    // FINAL state: ONE float4 per lane per channel (the manifest's tail).
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = blockIdx.x * (4u * E)
            + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(state + st_off) =
            make_float4(st0[ei], st1[ei], st2[ei], st3[ei]);
    }
}

// ---- Wave 56A leg G — the bf16-snapshot spec twin --------------------------
//
// The snap7 body with SNAP_BF16: the 7 post-token snapshots store FOUR bf16
// values per (lane, e) (one uint2 NT store) instead of four f32 NT stores —
// half the snapshot-plane bytes (22 -> 11 MB a layer at T=8, the kernel's
// dominant traffic: 27.9 MB of the 50.2 us/call is state+snapshot BW). The
// final state + orow + the whole compute chain are UNCHANGED, so the twin
// is value-identical to the manifest at the snapshot plane's bf16 rounding.
// Probe-only (NOT a manifest entry) until the rollback band decides.
extern "C" __global__ __launch_bounds__(128)
void ferrite_gdn_recurrent_exact_spec_snapbf(FERRITE_W45_GDN_SNAP7_ARGS) {
    ferrite_w45_gdn_snap7_body<16u, false, true, true>(ctrl, qkv_conv, z_bf16, ab, a_log,
        dt_bias, state, orow, n_k_heads, conv_ch, q_scale, l2_eps, sp_thr,
        state_snaps, snap_t_stride_el, seq_qkv_stride, seq_ab_stride,
        seq_y_stride, seq_state_stride, seq_snap_stride);
}

// ============================================================================
// Wave 58A D1 — the ctrl-slot restore twins: the speculative rollback's
// three gathers read n_commit[seq] from a DEVICE ctrl slot (one pinned
// H2D outside the graph) instead of four baked scalar arguments, so ONE
// fixed graph structure serves every n_commit[0..C] combination (the
// Wave 53A whole-trunk graph contract). All three self-skip at
// n == 0 / n >= block_len. Bodies are the manifest gathers verbatim
// (ferrite_gdn_recurrent_exact_commit / ferrite_spec_state_restore_seqs /
// ferrite_spec_state_restore) with the per-seq n read replaced by ctrl_n[seq];
// the chain-mode d2d copy folds into the conv twin (seq 0 strides
// multiply to zero and carved_ns == 1 in the chain carve).
// ============================================================================
typedef float ferrite_w68a_f4v __attribute__((ext_vector_type(4)));
typedef uint32_t ferrite_w68a_u4v __attribute__((ext_vector_type(4)));

extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_spec_restore_state(
    const float* __restrict__ state_snaps,   // [C][block_len-1][n_gdn][state_el] f32
    float* __restrict__ state_all,           // [n_gdn][carved_ns][state_el] f32
    const uint32_t* __restrict__ ctrl_n,     // n_commits[seq] (device ctrl slot)
    uint64_t state_el,                       // f32 elements per state slot
    uint64_t seq_region_el,                  // f32 elements per seq snapshot region
    uint64_t carved_ns,                      // seq slots per layer in state_all
    uint32_t n_gdn,
    uint32_t block_len                       // verify block length (DF_BLOCK)
) {
    const uint32_t seq = blockIdx.z;
    const uint32_t n = ctrl_n[seq];
    if (n == 0u || n >= block_len) return;
    const uint64_t slot = static_cast<uint64_t>(n - 1u) * n_gdn + blockIdx.x;
    const ferrite_w68a_f4v* __restrict__ src = reinterpret_cast<const ferrite_w68a_f4v*>(
        state_snaps + static_cast<uint64_t>(seq) * seq_region_el + slot * state_el);
    ferrite_w68a_f4v* __restrict__ dst = reinterpret_cast<ferrite_w68a_f4v*>(
        state_all + (static_cast<uint64_t>(blockIdx.x) * carved_ns + seq) * state_el);
    const uint64_t total_vec = state_el >> 2;
    const uint64_t chunk = (total_vec + gridDim.y - 1u) / gridDim.y;
    const uint64_t v_beg = static_cast<uint64_t>(ferrite_block_y()) * chunk;
    const uint64_t v_end = (v_beg + chunk < total_vec) ? (v_beg + chunk) : total_vec;
    uint64_t v = v_beg + threadIdx.x;
    for (; v + 3u * 256u < v_end; v += 4u * 256u) {
        const ferrite_w68a_f4v a0 = src[v];
        const ferrite_w68a_f4v a1 = src[v + 256u];
        const ferrite_w68a_f4v a2 = src[v + 512u];
        const ferrite_w68a_f4v a3 = src[v + 768u];
        dst[v] = a0;
        dst[v + 256u] = a1;
        dst[v + 512u] = a2;
        dst[v + 768u] = a3;
    }
    for (; v < v_end; v += 256u) {
        dst[v] = src[v];
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_spec_restore_conv(
    const uint16_t* __restrict__ conv_snaps, // [C][block_len-1][n_gdn][hist_el] bf16
    uint16_t* __restrict__ conv_all,         // [n_gdn][carved_ns][hist_el] bf16
    const uint32_t* __restrict__ ctrl_n,     // n_commits[seq] (device ctrl slot)
    uint64_t hist_el,                        // bf16 elements per layer history
    uint64_t carved_ns,                      // seq slots in the live planes
    uint64_t conv_region_el,                 // bf16 elements per seq snapshot region
    uint32_t n_gdn,
    uint32_t block_len
) {
    const uint32_t seq = blockIdx.z;
    const uint32_t n = ctrl_n[seq];
    if (n == 0u || n >= block_len) return;
    const uint64_t slot = static_cast<uint64_t>(n - 1u) * n_gdn + blockIdx.x;
    const ferrite_w68a_u4v* __restrict__ src = reinterpret_cast<const ferrite_w68a_u4v*>(
        conv_snaps + static_cast<uint64_t>(seq) * conv_region_el + slot * hist_el);
    ferrite_w68a_u4v* __restrict__ dst = reinterpret_cast<ferrite_w68a_u4v*>(
        conv_all + (static_cast<uint64_t>(blockIdx.x) * carved_ns + seq) * hist_el);
    const uint64_t total_vec = hist_el >> 3;
    const uint64_t chunk = (total_vec + gridDim.y - 1u) / gridDim.y;
    const uint64_t v_beg = static_cast<uint64_t>(ferrite_block_y()) * chunk;
    const uint64_t v_end = (v_beg + chunk < total_vec) ? (v_beg + chunk) : total_vec;
    uint64_t v = v_beg + threadIdx.x;
    for (; v + 3u * 256u < v_end; v += 4u * 256u) {
        const ferrite_w68a_u4v a0 = src[v];
        const ferrite_w68a_u4v a1 = src[v + 256u];
        const ferrite_w68a_u4v a2 = src[v + 512u];
        const ferrite_w68a_u4v a3 = src[v + 768u];
        dst[v] = a0;
        dst[v + 256u] = a1;
        dst[v + 512u] = a2;
        dst[v + 768u] = a3;
    }
    for (; v < v_end; v += 256u) {
        dst[v] = src[v];
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_spec_restore_ple(
    const uint16_t* __restrict__ ple_pre,    // [C][9][ple_ch] bf16 base
    const uint16_t* __restrict__ ple_gvn,    // [C][t_count][ple_ch] bf16 base
    uint16_t* __restrict__ ple_hist,         // [C][9][ple_ch] bf16 base
    const uint32_t* __restrict__ ctrl_n,     // n_commits[seq] (device ctrl slot)
    uint64_t ple_row_el,                     // 8192
    uint64_t ple_region_el,                  // bf16 elements per seq history region
    uint64_t gvn_seq_stride_el,              // t_count * ple_row_el elements
    uint32_t block_len
) {
    const uint32_t seq = blockIdx.z;
    const uint32_t n = ctrl_n[seq];
    if (n == 0u || n >= block_len) return;
    ple_pre += static_cast<uint64_t>(seq) * ple_region_el;
    ple_gvn += static_cast<uint64_t>(seq) * gvn_seq_stride_el;
    ple_hist += static_cast<uint64_t>(seq) * ple_region_el;
    const uint64_t row_vec = ple_row_el >> 3;
    for (uint32_t row = blockIdx.x; row < 9u; row += gridDim.x) {
        const uint32_t k = n + row;
        const ferrite_w68a_u4v* __restrict__ src = reinterpret_cast<const ferrite_w68a_u4v*>(
            (k < 9u)
                ? ple_pre + static_cast<uint64_t>(k) * ple_row_el
                : ple_gvn + static_cast<uint64_t>(k - 9u) * ple_row_el);
        ferrite_w68a_u4v* __restrict__ dst = reinterpret_cast<ferrite_w68a_u4v*>(
            ple_hist + static_cast<uint64_t>(row) * ple_row_el);
        uint64_t v = threadIdx.x;
        for (; v + 3u * 256u < row_vec; v += 4u * 256u) {
            const ferrite_w68a_u4v a0 = src[v];
            const ferrite_w68a_u4v a1 = src[v + 256u];
            const ferrite_w68a_u4v a2 = src[v + 512u];
            const ferrite_w68a_u4v a3 = src[v + 768u];
            dst[v] = a0;
            dst[v + 256u] = a1;
            dst[v + 512u] = a2;
            dst[v + 768u] = a3;
        }
        for (; v < row_vec; v += 256u) {
            dst[v] = src[v];
        }
    }
}

// ============================================================================
// Wave 58A D3 — the conv+recurrent SPEC fold (PROBE-ONLY until leg F
// wins): the snap7 spec body VERBATIM (E = 16, PRECOMP, grid (2, n_v, C)
// block 128) with the conv kernel's phase folded inline. The conv kernel
// (ferrite_gdn_conv1d_silu_exact_spec) runs the exact fmaf/SiLU chain with the
// bf16 round-trip; here the conv outputs land in an LDS staging plane
// (s_conv[t][320] bf16: q segment [0,128), k segment [128,256), v segment
// [256,320)) instead of the gdn_conv_out plane, so the plane round-trip
// disappears and the recurrent reads the SAME bf16 values bit-exactly.
// Per-token conv-history snapshots + the final conv_hist roll stay (the
// restore inputs). The grid.x = 2 q/k conv writes are same-value benign
// (the v segment splits across grid.x; the conv_hist rolls are idempotent
// same-value stores).
//
// Conv geometry per block: 128 threads cover the block's q segment
// [kh*128, kh*128+128) and k segment [k_dim+kh*128, +128) (one channel
// per thread, tid < 128) plus the v segment [2*k_dim + hv*128 + gx*64,
// +64) (tid < 64) — one serial t-walk per channel, the conv kernel's
// 1-thread-per-channel form with its fmaf fold, SiLU and bf16 rounding
// verbatim. The PRECOMP per-token decay/beta pre-pass and the whole
// recurrent chain are the manifest snap7 body verbatim.
// ============================================================================
// ============================================================================
// Wave 64C — In-place DPP + barrier-free Q/K norm + coalesced orow + 4x
// reduced q/k conv_snap stores for `ferrite_w58_gdn_conv_recurrent_spec`.
// ============================================================================
typedef float ferrite_w64c_f4v __attribute__((ext_vector_type(4)));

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

extern "C" __global__ __launch_bounds__(128)
void ferrite_w58_gdn_conv_recurrent_spec(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint16_t* __restrict__ conv_snap,      // [slots][n_gdn][3][conv_ch] or nullptr
    uint64_t conv_snap_stride_el,          // n_gdn * 3 * conv_ch elements per slot
    uint64_t x_row_stride,                 // qkv_width elements per qkv row
    uint64_t x_seq_stride,                 // qkv rows per seq (0 = chain)
    uint64_t hist_seq_stride,              // elements per per-seq history slot (0 chain)
    uint64_t conv_snap_seq_stride,         // elements per seq snapshot region (0 chain)
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,   // z segment (unused by the body; ABI parity)
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_ab_stride,
    uint64_t seq_y_stride,
    uint64_t seq_state_stride,
    uint64_t seq_snap_stride
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hv = ferrite_block_y();
    const uint32_t gx = blockIdx.x;             // 0..1: the v segment split
    const uint32_t t_count = min(ctrl->batch_tokens, 8u);
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const uint32_t seq = blockIdx.z;
    const bool write_qk = (gx == 0u) && (hv == kh * grp);

    x += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(seq) * hist_seq_stride;
    if (conv_snap != nullptr) {
        conv_snap += static_cast<uint64_t>(seq) * conv_snap_seq_stride;
    }
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    // ---- conv phase: this block's q/k/v channel segments --------------
    __shared__ __attribute__((aligned(16))) uint16_t s_conv[8 * 320u];
    __shared__ __attribute__((aligned(16))) float s_q[8 * 128u];
    __shared__ __attribute__((aligned(16))) float s_k[8 * 128u];
    __shared__ float s_decay_a[32];
    __shared__ float s_beta_a[32];

    const uint32_t k_dim = n_k_heads * 128u;
    const uint32_t ch_q = kh * 128u + tid;
    const uint32_t ch_k = k_dim + kh * 128u + tid;
    const uint32_t ch_v = 2u * k_dim + hv * 128u + gx * 64u + tid;

    const uint2 wq_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_q * 4u);
    const float wq0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x & 0xFFFFu));
    const float wq1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x >> 16));
    const float wq2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y & 0xFFFFu));
    const float wq3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y >> 16));
    const float bq = bias[ch_q];

    const uint2 wk_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_k * 4u);
    const float wk0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x & 0xFFFFu));
    const float wk1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x >> 16));
    const float wk2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y & 0xFFFFu));
    const float wk3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y >> 16));
    const float bk = bias[ch_k];

    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f, bv = 0.0f;
    if (tid < 64u) {
        const uint2 wv_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_v * 4u);
        wv0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x & 0xFFFFu));
        wv1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x >> 16));
        wv2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y & 0xFFFFu));
        wv3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y >> 16));
        bv = bias[ch_v];
    }

    uint16_t qh2_r = conv_hist[2u * conv_ch + ch_q];
    uint16_t qh1_r = conv_hist[1u * conv_ch + ch_q];
    uint16_t qh0_r = conv_hist[0u * conv_ch + ch_q];
    uint16_t kh2_r = conv_hist[2u * conv_ch + ch_k];
    uint16_t kh1_r = conv_hist[1u * conv_ch + ch_k];
    uint16_t kh0_r = conv_hist[0u * conv_ch + ch_k];
    uint16_t vh2_r = 0u, vh1_r = 0u, vh0_r = 0u;
    if (tid < 64u) {
        vh2_r = conv_hist[2u * conv_ch + ch_v];
        vh1_r = conv_hist[1u * conv_ch + ch_v];
        vh0_r = conv_hist[0u * conv_ch + ch_v];
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
        const uint16_t xq_r = x[xb + ch_q];
        const uint16_t xk_r = x[xb + ch_k];
        uint16_t xv_r = 0u;
        if (tid < 64u) xv_r = x[xb + ch_v];

        const float aq = fmaf(wq0, ferrite_bf16_to_f32(qh2_r),
                         fmaf(wq1, ferrite_bf16_to_f32(qh1_r),
                         fmaf(wq2, ferrite_bf16_to_f32(qh0_r),
                         fmaf(wq3, ferrite_bf16_to_f32(xq_r), bq))));
        const float ak = fmaf(wk0, ferrite_bf16_to_f32(kh2_r),
                         fmaf(wk1, ferrite_bf16_to_f32(kh1_r),
                         fmaf(wk2, ferrite_bf16_to_f32(kh0_r),
                         fmaf(wk3, ferrite_bf16_to_f32(xk_r), bk))));
        s_conv[t * 320u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
        s_conv[t * 320u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));
        if (tid < 64u) {
            const float av = fmaf(wv0, ferrite_bf16_to_f32(vh2_r),
                             fmaf(wv1, ferrite_bf16_to_f32(vh1_r),
                             fmaf(wv2, ferrite_bf16_to_f32(vh0_r),
                             fmaf(wv3, ferrite_bf16_to_f32(xv_r), bv))));
            s_conv[t * 320u + 256u + tid] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));
        }

        qh2_r = qh1_r; qh1_r = qh0_r; qh0_r = xq_r;
        kh2_r = kh1_r; kh1_r = kh0_r; kh0_r = xk_r;
        if (tid < 64u) { vh2_r = vh1_r; vh1_r = vh0_r; vh0_r = xv_r; }

        if (conv_snap != nullptr && t + 1u < t_count) {
            const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
            if (write_qk) {
                conv_snap[base + 0u * conv_ch + ch_q] = qh0_r;
                conv_snap[base + 1u * conv_ch + ch_q] = qh1_r;
                conv_snap[base + 2u * conv_ch + ch_q] = qh2_r;
                conv_snap[base + 0u * conv_ch + ch_k] = kh0_r;
                conv_snap[base + 1u * conv_ch + ch_k] = kh1_r;
                conv_snap[base + 2u * conv_ch + ch_k] = kh2_r;
            }
            if (tid < 64u) {
                conv_snap[base + 0u * conv_ch + ch_v] = vh0_r;
                conv_snap[base + 1u * conv_ch + ch_v] = vh1_r;
                conv_snap[base + 2u * conv_ch + ch_v] = vh2_r;
            }
        }
    }

    conv_hist[0u * conv_ch + ch_q] = qh0_r;
    conv_hist[1u * conv_ch + ch_q] = qh1_r;
    conv_hist[2u * conv_ch + ch_q] = qh2_r;
    conv_hist[0u * conv_ch + ch_k] = kh0_r;
    conv_hist[1u * conv_ch + ch_k] = kh1_r;
    conv_hist[2u * conv_ch + ch_k] = kh2_r;
    if (tid < 64u) {
        conv_hist[0u * conv_ch + ch_v] = vh0_r;
        conv_hist[1u * conv_ch + ch_v] = vh1_r;
        conv_hist[2u * conv_ch + ch_v] = vh2_r;
    }

    // ---- recurrent phase: PRECOMP + parallel wave Q/K norm + DPP -------
    if (tid < t_count) {
        const double acoeff = -exp((double)a_log[hv]);
        const double dtb = (double)dt_bias[hv];
        const double a_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + hv];
        const double b_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + n_v + hv];
        const double xg = a_in + dtb;
        const double sp = (xg > (double)sp_thr) ? xg
                        : (xg > 0.0) ? xg + log1p(exp(-xg))
                                     : log1p(exp(xg));
        const double g = acoeff * sp;
        s_decay_a[tid] = (float)exp(g);
        s_beta_a[tid] = (float)(1.0 / (1.0 + exp(-b_in)));
    }
    __syncthreads();

    for (uint32_t tt = wave; tt < t_count; tt += 4u) {
        const uint32_t tbase = tt * 320u;
        const uint2 qv = *reinterpret_cast<const uint2*>(s_conv + tbase + lane * 4u);
        const uint2 kv = *reinterpret_cast<const uint2*>(s_conv + tbase + 128u + lane * 4u);
        const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu));
        const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
        const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu));
        const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
        const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
        const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
        const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
        const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));

        const float sq = ferrite_w64c_dpp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float sk = ferrite_w64c_dpp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float qs = q_scale / sqrtf(sq + l2_eps);
        const float ks = 1.0f / sqrtf(sk + l2_eps);
        const uint32_t d4 = tt * 128u + lane * 4u;
        *reinterpret_cast<float4*>(s_q + d4) = make_float4(q0 * qs, q1 * qs, q2 * qs, q3 * qs);
        *reinterpret_cast<float4*>(s_k + d4) = make_float4(k0 * ks, k1 * ks, k2 * ks, k3 * ks);
    }
    __syncthreads();

    constexpr uint32_t E = 16u;
    const uint32_t e_wave = gx * (4u * E) + wave * E;
    const uint64_t state_wave_off = (static_cast<uint64_t>(hv) * 128u + e_wave) * 128u + lane * 4u;
    float* state_wave_ptr = state + state_wave_off;
    // Wave 70A: zero-copy GDN snapshot source selection. ctrl->reserved[seq]
    // carries (slot + 1) when reading directly from state_snaps[seq][slot]
    // (0 = read from live gdn_state_all). All E float4s load into VGPRs
    // before the t-loop overwrites state_snaps, and every thread owns a
    // disjoint (hv, e_wave + ei, lane * 4) slice — zero race, zero extra VRAM.
    const uint32_t src_slot_plus_1 = (seq < 4u) ? ctrl->reserved[seq] : 0u;
    const float* src_wave_ptr =
        (src_slot_plus_1 > 0u && state_snaps != nullptr)
            ? (state_snaps + static_cast<uint64_t>(src_slot_plus_1 - 1u) * snap_t_stride_el + state_wave_off)
            : state_wave_ptr;

    float st0[E], st1[E], st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const float4 s4 = *reinterpret_cast<const float4*>(src_wave_ptr + ei * 128u);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint32_t tbase = t * 320u;
        const float decay = s_decay_a[t];
        const float beta = s_beta_a[t];
        const float4 qv4 = *reinterpret_cast<const float4*>(s_q + t * 128u + lane * 4u);
        const float4 kv4 = *reinterpret_cast<const float4*>(s_k + t * 128u + lane * 4u);
        const float q0 = qv4.x, q1 = qv4.y, q2 = qv4.z, q3 = qv4.w;
        const float k0 = kv4.x, k1 = kv4.y, k2 = kv4.z, k3 = kv4.w;

        float* snap_wave_ptr = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + state_wave_off;
        uint16_t* orow_wave_ptr = orow + (static_cast<uint64_t>(t) * n_v + hv) * 128u + e_wave;
        uint16_t my_y = 0u;

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = ferrite_w64c_dpp_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(s_conv[tbase + 256u + wave * E + ei]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            const float y = ferrite_w64c_dpp_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == ei) {
                my_y = ferrite_f32_to_bf16(y);
            }
            if (t + 1u < t_count) {
                const ferrite_w64c_f4v sv = { s0, s1, s2, s3 };
                __builtin_nontemporal_store(sv, reinterpret_cast<ferrite_w64c_f4v*>(snap_wave_ptr + ei * 128u));
            }
        }
        if (lane < 16u) {
            orow_wave_ptr[lane] = my_y;
        }
    }

    // The FINAL state: ONE float4 per lane per channel into the seq's
    // gdn_state_all slot (verbatim manifest tail).
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const ferrite_w68a_f4v s4 = {st0[ei], st1[ei], st2[ei], st3[ei]};
        __builtin_nontemporal_store(
            s4, reinterpret_cast<ferrite_w68a_f4v*>(state_wave_ptr + ei * 128u));
    }
}

// ============================================================================
// Wave 59A D2 — the 2-EXCHANGE recurrent shape (PROBE-ONLY twin): the w58
// conv+recurrent fold with the recurrent phase re-bodied to the reference
// 1-thread-1-row-half compute shape. The manifest body closes each of the
// 32 per-token wave-butterfly reduces (16 channels x s.k + s.q) with a
// full 5-step wave32_reduce_sum; this twin maps lane pair (2r, 2r+1) to
// ONE state row half (lane 2r owns k[0,64), lane 2r+1 owns k[64,128) of
// row wave*16+r) and closes each dot with ONE lane^1 exchange — 2 warp
// exchanges per token instead of 32 butterfly reduces.
//
// Bit-exactness: the dot closes as partial_local + partner_partial (the
// same two 64-element fmaf chains the manifest's lanes own; every lane
// computes the SAME sum in the SAME order), uu = beta*(v - sk2) is
// identical on both lanes, and the per-element update chain is unchanged
// — so the state/orow/snapshot planes stay bit-identical to the manifest
// fold (the probe diffs all five planes). The conv phase + the PRECOMP
// per-token decay/beta pre-pass are the w58 body verbatim.
//
// Same ABI + geometry as ferrite_w58_gdn_conv_recurrent_spec: grid
// (2, n_v, C), block 128, 25 args. Promotion rule (the brief): in-place
// only on multi-run B/A <= 0.96 + 0 spills + 156/156 trace incl. LEG C.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w59_gdn_conv_recurrent_spec_2ex(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint16_t* __restrict__ conv_snap,      // [slots][n_gdn][3][conv_ch] or nullptr
    uint64_t conv_snap_stride_el,          // n_gdn * 3 * conv_ch elements per slot
    uint64_t x_row_stride,                 // qkv_width elements per qkv row
    uint64_t x_seq_stride,                 // qkv rows per seq (0 = chain)
    uint64_t hist_seq_stride,              // elements per per-seq history slot (0 chain)
    uint64_t conv_snap_seq_stride,         // elements per seq snapshot region (0 chain)
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,   // z segment (unused by the body; ABI parity)
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_ab_stride,
    uint64_t seq_y_stride,
    uint64_t seq_state_stride,
    uint64_t seq_snap_stride
) {
    const uint32_t wave = threadIdx.x >> 5;     // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hv = ferrite_block_y();
    const uint32_t gx = blockIdx.x;             // 0..1: the v segment split
    const uint32_t t_count = min(ctrl->batch_tokens, 8u);
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const uint32_t seq = blockIdx.z;

    x += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(seq) * hist_seq_stride;
    if (conv_snap != nullptr) {
        conv_snap += static_cast<uint64_t>(seq) * conv_snap_seq_stride;
    }
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    // ---- conv phase: the w58 body verbatim -----------------------------
    __shared__ __attribute__((aligned(16))) uint16_t s_conv[8 * 320u];

    const uint32_t k_dim = n_k_heads * 128u;
    const uint32_t ch_q = kh * 128u + tid;
    const uint32_t ch_k = k_dim + kh * 128u + tid;
    const uint32_t ch_v = 2u * k_dim + hv * 128u + gx * 64u + tid;

    const float wq0 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 0u]);
    const float wq1 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 1u]);
    const float wq2 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 2u]);
    const float wq3 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 3u]);
    const float bq = bias[ch_q];
    const float wk0 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 0u]);
    const float wk1 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 1u]);
    const float wk2 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 2u]);
    const float wk3 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 3u]);
    const float bk = bias[ch_k];
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f, bv = 0.0f;
    if (tid < 64u) {
        wv0 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 0u]);
        wv1 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 1u]);
        wv2 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 2u]);
        wv3 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 3u]);
        bv = bias[ch_v];
    }

    float qh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_q]);
    float qh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_q]);
    float qh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_q]);
    float kh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_k]);
    float kh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_k]);
    float kh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_k]);
    float vh2 = 0.0f, vh1 = 0.0f, vh0 = 0.0f;
    if (tid < 64u) {
        vh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_v]);
        vh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_v]);
        vh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_v]);
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
        const float xq = ferrite_bf16_to_f32(x[xb + ch_q]);
        const float xk = ferrite_bf16_to_f32(x[xb + ch_k]);
        float xv = 0.0f;
        if (tid < 64u) xv = ferrite_bf16_to_f32(x[xb + ch_v]);

        const float aq = fmaf(wq0, qh2, fmaf(wq1, qh1, fmaf(wq2, qh0, fmaf(wq3, xq, bq))));
        const float ak = fmaf(wk0, kh2, fmaf(wk1, kh1, fmaf(wk2, kh0, fmaf(wk3, xk, bk))));
        s_conv[t * 320u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
        s_conv[t * 320u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));
        if (tid < 64u) {
            const float av = fmaf(wv0, vh2, fmaf(wv1, vh1, fmaf(wv2, vh0, fmaf(wv3, xv, bv))));
            s_conv[t * 320u + 256u + tid] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));
        }

        qh2 = qh1; qh1 = qh0; qh0 = xq;
        kh2 = kh1; kh1 = kh0; kh0 = xk;
        if (tid < 64u) { vh2 = vh1; vh1 = vh0; vh0 = xv; }

        if (conv_snap != nullptr && t + 1u < t_count) {
            const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
            conv_snap[base + 0u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh0);
            conv_snap[base + 1u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh1);
            conv_snap[base + 2u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh2);
            conv_snap[base + 0u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh0);
            conv_snap[base + 1u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh1);
            conv_snap[base + 2u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh2);
            if (tid < 64u) {
                conv_snap[base + 0u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh0);
                conv_snap[base + 1u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh1);
                conv_snap[base + 2u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh2);
            }
        }
    }

    conv_hist[0u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh0);
    conv_hist[1u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh1);
    conv_hist[2u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh2);
    conv_hist[0u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh0);
    conv_hist[1u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh1);
    conv_hist[2u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh2);
    if (tid < 64u) {
        conv_hist[0u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh0);
        conv_hist[1u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh1);
        conv_hist[2u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh2);
    }

    // ---- recurrent phase: the PRECOMP pre-pass verbatim ------------------
    __shared__ double s_acoeff;
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_decay_a[32];
    __shared__ float s_beta_a[32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const float dtb = dt_bias[hv];
    if (tid == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }
    __syncthreads(); // s_acoeff visible to every thread
    if (tid < t_count) {
        const uint32_t t = tid;
        const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
        const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
        const double xg = a_in + (double)dtb;
        const double sp = (xg > (double)sp_thr) ? xg
                        : (xg > 0.0) ? xg + log1p(exp(-xg))
                                     : log1p(exp(xg));
        const double g = s_acoeff * sp;
        s_decay_a[t] = (float)exp(g);
        s_beta_a[t] = (float)(1.0 / (1.0 + exp(-b_in)));
    }
    __syncthreads();

    // ---- the 2-exchange recurrent body -----------------------------------
    // Lane pair (2r, 2r+1) owns ONE state row: lane 2r owns k[0,64), lane
    // 2r+1 owns k[64,128) of row e = gx*64 + wave*16 + r. The per-row
    // state rides 64 f32 registers per lane (its half); each dot streams
    // the lane's 64-element q/k half from LDS as 16 float4 broadcast loads
    // (the 16 lanes sharing a half read the SAME address — broadcast, no
    // bank conflict) and closes with ONE lane^1 exchange: partial_local +
    // partner_partial. Every lane computes the same 64-term f32 chain in
    // the same order, so the closed dot, uu and the update chain are
    // identical on both lanes and bit-identical to the manifest fold.
    const uint32_t r = lane >> 1;               // row-in-wave 0..15
    const uint32_t h = lane & 1u;               // K half: 0 = [0,64), 1 = [64,128)
    const uint32_t e = gx * (4u * 16u) + wave * 16u + r;
    const uint64_t row_base =
        (static_cast<uint64_t>(hv) * 128u + e) * 128u + h * 64u;

    float st[64];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float4 s4 = *reinterpret_cast<const float4*>(state + row_base + i * 4u);
        st[i * 4u + 0u] = s4.x; st[i * 4u + 1u] = s4.y;
        st[i * 4u + 2u] = s4.z; st[i * 4u + 3u] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * 320u;

        if (wave == 0u) {
            const uint16_t* qrow = s_conv + tbase + lane * 4u;
            const uint16_t* krow = s_conv + tbase + 128u + lane * 4u;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay_a[t];
        const float beta = s_beta_a[t];
        const float* khalf = s_k + h * 64u;
        const float* qhalf = s_q + h * 64u;

        // The decay step first (the manifest's per-element `s *= decay`
        // before the dot — same order, same rounding).
        #pragma unroll
        for (uint32_t i = 0u; i < 64u; ++i) st[i] *= decay;

        // The s.k dot: the lane's 64-element partial, then ONE lane^1
        // exchange closes the row's 128-element dot.
        float part = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(khalf + i * 4u);
            part = fmaf(st[i * 4u + 0u], k4.x,
                   fmaf(st[i * 4u + 1u], k4.y,
                   fmaf(st[i * 4u + 2u], k4.z,
                        fmaf(st[i * 4u + 3u], k4.w, part))));
        }
        const float sk2 = part + __shfl_xor(part, 1, 32);
        const float v_val =
            ferrite_bf16_to_f32(s_conv[tbase + 256u + wave * 16u + r]);
        const float uu = beta * (v_val - sk2);

        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(khalf + i * 4u);
            st[i * 4u + 0u] = fmaf(uu, k4.x, st[i * 4u + 0u]);
            st[i * 4u + 1u] = fmaf(uu, k4.y, st[i * 4u + 1u]);
            st[i * 4u + 2u] = fmaf(uu, k4.z, st[i * 4u + 2u]);
            st[i * 4u + 3u] = fmaf(uu, k4.w, st[i * 4u + 3u]);
        }

        // The s.q dot: the same one-exchange close on the UPDATED state.
        float part2 = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float4 q4 = *reinterpret_cast<const float4*>(qhalf + i * 4u);
            part2 = fmaf(st[i * 4u + 0u], q4.x,
                     fmaf(st[i * 4u + 1u], q4.y,
                     fmaf(st[i * 4u + 2u], q4.z,
                          fmaf(st[i * 4u + 3u], q4.w, part2))));
        }
        const float y = part2 + __shfl_xor(part2, 1, 32);
        if (h == 0u) {
            orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] =
                ferrite_f32_to_bf16(y);
        }
        if (t + 1u < t_count) {
            float* snap_ptr =
                state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + row_base;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                __builtin_nontemporal_store(st[i * 4u + 0u], snap_ptr + i * 4u + 0u);
                __builtin_nontemporal_store(st[i * 4u + 1u], snap_ptr + i * 4u + 1u);
                __builtin_nontemporal_store(st[i * 4u + 2u], snap_ptr + i * 4u + 2u);
                __builtin_nontemporal_store(st[i * 4u + 3u], snap_ptr + i * 4u + 3u);
            }
        }
    }

    // The FINAL state: 16 float4 stores per lane (its half of the row).
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        *reinterpret_cast<float4*>(state + row_base + i * 4u) =
            make_float4(st[i * 4u + 0u], st[i * 4u + 1u],
                        st[i * 4u + 2u], st[i * 4u + 3u]);
    }
}

// ============================================================================
// Wave 63C — Probe-only baseline (`ferrite_w63c_gdn_norm_pre`, verbatim pre-w63c
// `ferrite_gdn_norm_gate_had_i8_batched`) + DPP/permlane candidates (`_c1`, `_c2`).
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void ferrite_w63c_gdn_norm_pre(
    const uint16_t* __restrict__ orow,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ norm_w,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    uint32_t n_v_heads,
    float n_eps,
    uint32_t act_sigmoid,
    uint64_t z_row_stride,
    uint64_t out_i8_row_stride,
    uint64_t out_scales_row_stride
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t tok = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row_base = (static_cast<uint64_t>(tok) * n_v_heads + hv) * 128u + lane * 4u;

    float r0 = ferrite_bf16_to_f32(orow[row_base + 0u]);
    float r1 = ferrite_bf16_to_f32(orow[row_base + 1u]);
    float r2 = ferrite_bf16_to_f32(orow[row_base + 2u]);
    float r3 = ferrite_bf16_to_f32(orow[row_base + 3u]);
    const uint64_t z_base = static_cast<uint64_t>(tok) * z_row_stride
        + hv * 128u + lane * 4u;
    float z0 = ferrite_bf16_to_f32(z_bf16[z_base + 0u]);
    float z1 = ferrite_bf16_to_f32(z_bf16[z_base + 1u]);
    float z2 = ferrite_bf16_to_f32(z_bf16[z_base + 2u]);
    float z3 = ferrite_bf16_to_f32(z_bf16[z_base + 3u]);

    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    ss = wave32_reduce_sum(ss);
    const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);
    const float w0 = norm_w[lane * 4u + 0u];
    const float w1 = norm_w[lane * 4u + 1u];
    const float w2 = norm_w[lane * 4u + 2u];
    const float w3 = norm_w[lane * 4u + 3u];
    r0 = r0 * sc * w0 * ferrite_act_f32(z0, act_sigmoid);
    r1 = r1 * sc * w1 * ferrite_act_f32(z1, act_sigmoid);
    r2 = r2 * sc * w2 * ferrite_act_f32(z2, act_sigmoid);
    r3 = r3 * sc * w3 * ferrite_act_f32(z3, act_sigmoid);

    r0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r0));
    r1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r1));
    r2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r2));
    r3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16(r3));

    ferrite_fwht128_wave32(r0, r1, r2, r3);
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    const uint64_t oi8 = static_cast<uint64_t>(tok) * out_i8_row_stride
        + hv * 128u + lane * 4u;
    out_i8[oi8 + 0u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f)));
    out_i8[oi8 + 1u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f)));
    out_i8[oi8 + 2u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f)));
    out_i8[oi8 + 3u] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f)));
    if (lane == 0u) {
        out_scales[static_cast<uint64_t>(tok) * out_scales_row_stride + hv] = scale;
    }
}


// ============================================================================
// Wave 64C — DPP helpers + probe-only baseline (`ferrite_w64c_gdn_spec_pre`,
// verbatim pre-Wave-64C `ferrite_w58_gdn_conv_recurrent_spec`) + candidates.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void ferrite_w64c_gdn_spec_pre(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    uint16_t* __restrict__ conv_hist,
    uint16_t* __restrict__ conv_snap,
    uint64_t conv_snap_stride_el,
    uint64_t x_row_stride,
    uint64_t x_seq_stride,
    uint64_t hist_seq_stride,
    uint64_t conv_snap_seq_stride,
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    uint16_t* __restrict__ orow,
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_ab_stride,
    uint64_t seq_y_stride,
    uint64_t seq_state_stride,
    uint64_t seq_snap_stride
) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid = threadIdx.x;
    const uint32_t hv = ferrite_block_y();
    const uint32_t gx = blockIdx.x;
    const uint32_t t_count = min(ctrl->batch_tokens, 8u);
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const uint32_t seq = blockIdx.z;

    x += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(seq) * hist_seq_stride;
    if (conv_snap != nullptr) {
        conv_snap += static_cast<uint64_t>(seq) * conv_snap_seq_stride;
    }
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(seq) * seq_state_stride;
    orow += static_cast<uint64_t>(seq) * seq_y_stride;
    state_snaps += static_cast<uint64_t>(seq) * seq_snap_stride;

    __shared__ __attribute__((aligned(16))) uint16_t s_conv[8 * 320u];

    const uint32_t k_dim = n_k_heads * 128u;
    const uint32_t ch_q = kh * 128u + tid;
    const uint32_t ch_k = k_dim + kh * 128u + tid;
    const uint32_t ch_v = 2u * k_dim + hv * 128u + gx * 64u + tid;

    const float wq0 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 0u]);
    const float wq1 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 1u]);
    const float wq2 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 2u]);
    const float wq3 = ferrite_bf16_to_f32(w_bf16[ch_q * 4u + 3u]);
    const float bq = bias[ch_q];
    const float wk0 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 0u]);
    const float wk1 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 1u]);
    const float wk2 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 2u]);
    const float wk3 = ferrite_bf16_to_f32(w_bf16[ch_k * 4u + 3u]);
    const float bk = bias[ch_k];
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f, bv = 0.0f;
    if (tid < 64u) {
        wv0 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 0u]);
        wv1 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 1u]);
        wv2 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 2u]);
        wv3 = ferrite_bf16_to_f32(w_bf16[ch_v * 4u + 3u]);
        bv = bias[ch_v];
    }

    float qh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_q]);
    float qh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_q]);
    float qh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_q]);
    float kh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_k]);
    float kh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_k]);
    float kh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_k]);
    float vh2 = 0.0f, vh1 = 0.0f, vh0 = 0.0f;
    if (tid < 64u) {
        vh2 = ferrite_bf16_to_f32(conv_hist[2u * conv_ch + ch_v]);
        vh1 = ferrite_bf16_to_f32(conv_hist[1u * conv_ch + ch_v]);
        vh0 = ferrite_bf16_to_f32(conv_hist[0u * conv_ch + ch_v]);
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
        const float xq = ferrite_bf16_to_f32(x[xb + ch_q]);
        const float xk = ferrite_bf16_to_f32(x[xb + ch_k]);
        float xv = 0.0f;
        if (tid < 64u) xv = ferrite_bf16_to_f32(x[xb + ch_v]);

        const float aq = fmaf(wq0, qh2, fmaf(wq1, qh1, fmaf(wq2, qh0, fmaf(wq3, xq, bq))));
        const float ak = fmaf(wk0, kh2, fmaf(wk1, kh1, fmaf(wk2, kh0, fmaf(wk3, xk, bk))));
        s_conv[t * 320u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
        s_conv[t * 320u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));
        if (tid < 64u) {
            const float av = fmaf(wv0, vh2, fmaf(wv1, vh1, fmaf(wv2, vh0, fmaf(wv3, xv, bv))));
            s_conv[t * 320u + 256u + tid] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));
        }

        qh2 = qh1; qh1 = qh0; qh0 = xq;
        kh2 = kh1; kh1 = kh0; kh0 = xk;
        if (tid < 64u) { vh2 = vh1; vh1 = vh0; vh0 = xv; }

        if (conv_snap != nullptr && t + 1u < t_count) {
            const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
            conv_snap[base + 0u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh0);
            conv_snap[base + 1u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh1);
            conv_snap[base + 2u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh2);
            conv_snap[base + 0u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh0);
            conv_snap[base + 1u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh1);
            conv_snap[base + 2u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh2);
            if (tid < 64u) {
                conv_snap[base + 0u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh0);
                conv_snap[base + 1u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh1);
                conv_snap[base + 2u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh2);
            }
        }
    }

    conv_hist[0u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh0);
    conv_hist[1u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh1);
    conv_hist[2u * conv_ch + ch_q] = ferrite_f32_to_bf16(qh2);
    conv_hist[0u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh0);
    conv_hist[1u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh1);
    conv_hist[2u * conv_ch + ch_k] = ferrite_f32_to_bf16(kh2);
    if (tid < 64u) {
        conv_hist[0u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh0);
        conv_hist[1u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh1);
        conv_hist[2u * conv_ch + ch_v] = ferrite_f32_to_bf16(vh2);
    }

    __shared__ double s_acoeff;
    __shared__ float s_decay_a[32];
    __shared__ float s_beta_a[32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const float dtb = dt_bias[hv];
    if (tid == 0u) {
        s_acoeff = -exp((double)a_log[hv]);
    }
    __syncthreads();
    if (tid < t_count) {
        const uint32_t t = tid;
        const double a_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + hv];
        const double b_in = (double)ab[static_cast<uint64_t>(t) * (2u * n_v) + n_v + hv];
        const double xg = a_in + (double)dtb;
        const double sp = (xg > (double)sp_thr) ? xg
                        : (xg > 0.0) ? xg + log1p(exp(-xg))
                                     : log1p(exp(xg));
        const double g = s_acoeff * sp;
        s_decay_a[t] = (float)exp(g);
        s_beta_a[t] = (float)(1.0 / (1.0 + exp(-b_in)));
    }
    __syncthreads();

    constexpr uint32_t E = 16u;
    const uint64_t q_off = lane * 4u;
    const uint64_t k_off = 128u + lane * 4u;
    const uint64_t v_base = 256u;

    float st0[E], st1[E], st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = gx * (4u * E) + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        const float4 s4 = *reinterpret_cast<const float4*>(state + st_off);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint64_t tbase = static_cast<uint64_t>(t) * 320u;

        if (wave == 0u) {
            const uint16_t* qrow = s_conv + tbase + q_off;
            const uint16_t* krow = s_conv + tbase + k_off;
            float q0 = ferrite_bf16_to_f32(qrow[0u]), q1 = ferrite_bf16_to_f32(qrow[1u]);
            float q2 = ferrite_bf16_to_f32(qrow[2u]), q3 = ferrite_bf16_to_f32(qrow[3u]);
            float k0 = ferrite_bf16_to_f32(krow[0u]), k1 = ferrite_bf16_to_f32(krow[1u]);
            float k2 = ferrite_bf16_to_f32(krow[2u]), k3 = ferrite_bf16_to_f32(krow[3u]);

            float sq = wave32_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sk = wave32_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = lane * 4u;
            s_q[d4 + 0u] = q0 * qs; s_q[d4 + 1u] = q1 * qs;
            s_q[d4 + 2u] = q2 * qs; s_q[d4 + 3u] = q3 * qs;
            s_k[d4 + 0u] = k0 * ks; s_k[d4 + 1u] = k1 * ks;
            s_k[d4 + 2u] = k2 * ks; s_k[d4 + 3u] = k3 * ks;
        }
        __syncthreads();

        const float decay = s_decay_a[t];
        const float beta = s_beta_a[t];
        const float q0 = s_q[lane * 4u + 0u], q1 = s_q[lane * 4u + 1u];
        const float q2 = s_q[lane * 4u + 2u], q3 = s_q[lane * 4u + 3u];
        const float k0 = s_k[lane * 4u + 0u], k1 = s_k[lane * 4u + 1u];
        const float k2 = s_k[lane * 4u + 2u], k3 = s_k[lane * 4u + 3u];

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const uint32_t e = gx * (4u * E) + wave * E + ei;
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = wave32_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(s_conv[tbase + v_base + wave * E + ei]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            const float y = wave32_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == 0u) {
                orow[(static_cast<uint64_t>(t) * n_v + hv) * 128u + e] = ferrite_f32_to_bf16(y);
            }
            if (t + 1u < t_count) {
                const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
                float* snap_ptr = state_snaps
                    + static_cast<uint64_t>(t) * snap_t_stride_el + st_off;
                __builtin_nontemporal_store(s0, snap_ptr + 0u);
                __builtin_nontemporal_store(s1, snap_ptr + 1u);
                __builtin_nontemporal_store(s2, snap_ptr + 2u);
                __builtin_nontemporal_store(s3, snap_ptr + 3u);
            }
        }
    }

    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const uint32_t e = gx * (4u * E) + wave * E + ei;
        const uint64_t st_off = (static_cast<uint64_t>(hv) * 128u + e) * 128u + lane * 4u;
        *reinterpret_cast<float4*>(state + st_off) =
            make_float4(st0[ei], st1[ei], st2[ei], st3[ei]);
    }
}

// ============================================================================
// Wave 71B — Fused conv + recurrent + gated RMSNorm + FWHT-128 + quant_i8
// spec kernel (`ferrite_w58_gdn_conv_recurrent_spec` + `ferrite_gdn_norm_gate_had_i8_batched`).
//
// Geometry: grid (n_v, 1, C), block 256 (eight Wave32 waves x 16 v-rows =
// all 128 v-rows of head hv = blockIdx.x in ONE block). The recurrent t-loop
// stages BF16 y[t][0..127] in LDS (`s_y[8][128]`), writes final state, runs
// ONE `__syncthreads()`, then wave `t` executes the exact DPP RMSNorm +
// act(z) + BF16 round + FWHT-128 + symmetric i8 quantize in registers and
// writes `out_i8` and `out_scales` directly — zero `gdn_y_bf16` DRAM
// round-trip and zero second launch.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint16_t* __restrict__ conv_snap,      // [slots][n_gdn][3][conv_ch] or nullptr
    uint64_t conv_snap_stride_el,          // n_gdn * 3 * conv_ch elements per slot
    uint64_t x_row_stride,                 // qkv_width elements per qkv row (also z pitch)
    uint64_t x_seq_stride,                 // qkv elements per seq (0 = chain)
    uint64_t conv_snap_seq_stride,         // elements per seq snapshot region (0 chain)
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,   // qkv z segment base (row 0); pitch x_row_stride
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    const float* __restrict__ norm_w,      // [128] f32 ssm_norm weight
    int8_t* __restrict__ out_i8,           // [T, n_v * 128]
    float* __restrict__ out_scales,        // [T, n_v]
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float n_eps,
    uint32_t act_sigmoid,
    float* __restrict__ state_snaps,
    uint64_t snap_t_stride_el,
    uint64_t seq_snap_stride,
    uint64_t seq_tok_stride                // tokens per seq (t_block)
) {
    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t wave = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t hv = blockIdx.x;          // 0..n_v-1
    const uint32_t n_v = gridDim.x;
    const uint32_t seq = blockIdx.z;         // 0..C-1
    const uint32_t slot = ferrite_ctrl_slot_id(ctrl, seq);
    const uint32_t t_count = min(ctrl->batch_tokens, 8u);
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const bool write_qk = (hv == kh * grp);
    const uint64_t hist_seq_stride = static_cast<uint64_t>(3u) * conv_ch;
    const uint64_t seq_ab_stride = seq_tok_stride * (2u * n_v);
    const uint64_t seq_state_stride = static_cast<uint64_t>(n_v) * 128u * 128u;
    const uint64_t out_i8_row_stride = static_cast<uint64_t>(n_v) * 128u;
    const uint64_t out_scales_row_stride = static_cast<uint64_t>(n_v);

    x += static_cast<uint64_t>(seq) * x_seq_stride;
    z_bf16 += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(slot) * hist_seq_stride;
    if (conv_snap != nullptr) {
        conv_snap += static_cast<uint64_t>(slot) * conv_snap_seq_stride;
    }
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(slot) * seq_state_stride;
    if (state_snaps != nullptr) {
        state_snaps += static_cast<uint64_t>(slot) * seq_snap_stride;
    }

    __shared__ __attribute__((aligned(16))) uint16_t s_conv[8 * 384u];
    __shared__ __attribute__((aligned(16))) float s_q[8 * 128u];
    __shared__ __attribute__((aligned(16))) float s_k[8 * 128u];
    __shared__ __attribute__((aligned(16))) uint16_t s_y[8][128u];
    __shared__ float s_decay_a[32];
    __shared__ float s_beta_a[32];

    // ---- conv phase: waves 0..3 handle q+k (128+128), waves 4..7 handle v (128) ----
    const uint32_t k_dim = n_k_heads * 128u;
    if (tid < 128u) {
        const uint32_t ch_q = kh * 128u + tid;
        const uint32_t ch_k = k_dim + kh * 128u + tid;

        const uint2 wq_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_q * 4u);
        const float wq0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x & 0xFFFFu));
        const float wq1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x >> 16));
        const float wq2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y & 0xFFFFu));
        const float wq3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y >> 16));
        const float bq = bias[ch_q];

        const uint2 wk_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_k * 4u);
        const float wk0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x & 0xFFFFu));
        const float wk1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x >> 16));
        const float wk2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y & 0xFFFFu));
        const float wk3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y >> 16));
        const float bk = bias[ch_k];

        uint16_t qh2_r = conv_hist[2u * conv_ch + ch_q];
        uint16_t qh1_r = conv_hist[1u * conv_ch + ch_q];
        uint16_t qh0_r = conv_hist[0u * conv_ch + ch_q];
        uint16_t kh2_r = conv_hist[2u * conv_ch + ch_k];
        uint16_t kh1_r = conv_hist[1u * conv_ch + ch_k];
        uint16_t kh0_r = conv_hist[0u * conv_ch + ch_k];

        #pragma unroll 1
        for (uint32_t t = 0u; t < t_count; ++t) {
            const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
            const uint16_t xq_r = x[xb + ch_q];
            const uint16_t xk_r = x[xb + ch_k];

            const float aq = fmaf(wq0, ferrite_bf16_to_f32(qh2_r),
                             fmaf(wq1, ferrite_bf16_to_f32(qh1_r),
                             fmaf(wq2, ferrite_bf16_to_f32(qh0_r),
                             fmaf(wq3, ferrite_bf16_to_f32(xq_r), bq))));
            const float ak = fmaf(wk0, ferrite_bf16_to_f32(kh2_r),
                             fmaf(wk1, ferrite_bf16_to_f32(kh1_r),
                             fmaf(wk2, ferrite_bf16_to_f32(kh0_r),
                             fmaf(wk3, ferrite_bf16_to_f32(xk_r), bk))));
            s_conv[t * 384u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
            s_conv[t * 384u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));

            qh2_r = qh1_r; qh1_r = qh0_r; qh0_r = xq_r;
            kh2_r = kh1_r; kh1_r = kh0_r; kh0_r = xk_r;

            if (conv_snap != nullptr && t + 1u < t_count && write_qk) {
                const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
                conv_snap[base + 0u * conv_ch + ch_q] = qh0_r;
                conv_snap[base + 1u * conv_ch + ch_q] = qh1_r;
                conv_snap[base + 2u * conv_ch + ch_q] = qh2_r;
                conv_snap[base + 0u * conv_ch + ch_k] = kh0_r;
                conv_snap[base + 1u * conv_ch + ch_k] = kh1_r;
                conv_snap[base + 2u * conv_ch + ch_k] = kh2_r;
            }
        }

        if (write_qk) {
            conv_hist[0u * conv_ch + ch_q] = qh0_r;
            conv_hist[1u * conv_ch + ch_q] = qh1_r;
            conv_hist[2u * conv_ch + ch_q] = qh2_r;
            conv_hist[0u * conv_ch + ch_k] = kh0_r;
            conv_hist[1u * conv_ch + ch_k] = kh1_r;
            conv_hist[2u * conv_ch + ch_k] = kh2_r;
        }
    } else {
        const uint32_t tv = tid - 128u;
        const uint32_t ch_v = 2u * k_dim + hv * 128u + tv;

        const uint2 wv_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_v * 4u);
        const float wv0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x & 0xFFFFu));
        const float wv1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x >> 16));
        const float wv2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y & 0xFFFFu));
        const float wv3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y >> 16));
        const float bv = bias[ch_v];

        uint16_t vh2_r = conv_hist[2u * conv_ch + ch_v];
        uint16_t vh1_r = conv_hist[1u * conv_ch + ch_v];
        uint16_t vh0_r = conv_hist[0u * conv_ch + ch_v];

        #pragma unroll 1
        for (uint32_t t = 0u; t < t_count; ++t) {
            const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
            const uint16_t xv_r = x[xb + ch_v];
            const float av = fmaf(wv0, ferrite_bf16_to_f32(vh2_r),
                             fmaf(wv1, ferrite_bf16_to_f32(vh1_r),
                             fmaf(wv2, ferrite_bf16_to_f32(vh0_r),
                             fmaf(wv3, ferrite_bf16_to_f32(xv_r), bv))));
            s_conv[t * 384u + 256u + tv] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));

            vh2_r = vh1_r; vh1_r = vh0_r; vh0_r = xv_r;

            if (conv_snap != nullptr && t + 1u < t_count) {
                const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
                conv_snap[base + 0u * conv_ch + ch_v] = vh0_r;
                conv_snap[base + 1u * conv_ch + ch_v] = vh1_r;
                conv_snap[base + 2u * conv_ch + ch_v] = vh2_r;
            }
        }

        conv_hist[0u * conv_ch + ch_v] = vh0_r;
        conv_hist[1u * conv_ch + ch_v] = vh1_r;
        conv_hist[2u * conv_ch + ch_v] = vh2_r;
    }

    // ---- recurrent phase: PRECOMP + parallel wave Q/K norm + DPP -------
    if (tid < t_count) {
        const double acoeff = -exp((double)a_log[hv]);
        const double dtb = (double)dt_bias[hv];
        const double a_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + hv];
        const double b_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + n_v + hv];
        const double xg = a_in + dtb;
        const double sp = (xg > (double)sp_thr) ? xg
                        : (xg > 0.0) ? xg + log1p(exp(-xg))
                                     : log1p(exp(xg));
        const double g = acoeff * sp;
        s_decay_a[tid] = (float)exp(g);
        s_beta_a[tid] = (float)(1.0 / (1.0 + exp(-b_in)));
    }
    __syncthreads();

    for (uint32_t tt = wave; tt < t_count; tt += 8u) {
        const uint32_t tbase = tt * 384u;
        const uint2 qv = *reinterpret_cast<const uint2*>(s_conv + tbase + lane * 4u);
        const uint2 kv = *reinterpret_cast<const uint2*>(s_conv + tbase + 128u + lane * 4u);
        const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu));
        const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
        const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu));
        const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
        const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
        const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
        const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
        const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));

        const float sq = ferrite_w64c_dpp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float sk = ferrite_w64c_dpp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float qs = q_scale / sqrtf(sq + l2_eps);
        const float ks = 1.0f / sqrtf(sk + l2_eps);
        const uint32_t d4 = tt * 128u + lane * 4u;
        *reinterpret_cast<float4*>(s_q + d4) = make_float4(q0 * qs, q1 * qs, q2 * qs, q3 * qs);
        *reinterpret_cast<float4*>(s_k + d4) = make_float4(k0 * ks, k1 * ks, k2 * ks, k3 * ks);
    }
    __syncthreads();

    constexpr uint32_t E = 16u;
    const uint32_t e_wave = wave * E;
    const uint64_t state_wave_off = (static_cast<uint64_t>(hv) * 128u + e_wave) * 128u + lane * 4u;
    float* state_wave_ptr = state + state_wave_off;
    const uint32_t src_slot_plus_1 = (slot < 4u) ? ctrl->reserved[slot] : 0u;
    const float* src_wave_ptr =
        (src_slot_plus_1 > 0u && state_snaps != nullptr)
            ? (state_snaps + static_cast<uint64_t>(src_slot_plus_1 - 1u) * snap_t_stride_el + state_wave_off)
            : state_wave_ptr;

    float st0[E], st1[E], st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const float4 s4 = *reinterpret_cast<const float4*>(src_wave_ptr + ei * 128u);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint32_t tbase = t * 384u;
        const float decay = s_decay_a[t];
        const float beta = s_beta_a[t];
        const float4 qv4 = *reinterpret_cast<const float4*>(s_q + t * 128u + lane * 4u);
        const float4 kv4 = *reinterpret_cast<const float4*>(s_k + t * 128u + lane * 4u);
        const float q0 = qv4.x, q1 = qv4.y, q2 = qv4.z, q3 = qv4.w;
        const float k0 = kv4.x, k1 = kv4.y, k2 = kv4.z, k3 = kv4.w;

        float* snap_wave_ptr = state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + state_wave_off;
        uint16_t my_y = 0u;

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = ferrite_w64c_dpp_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(s_conv[tbase + 256u + e_wave + ei]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            const float y = ferrite_w64c_dpp_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == ei) {
                my_y = ferrite_f32_to_bf16(y);
            }
            if (state_snaps != nullptr && t + 1u < t_count) {
                const ferrite_w64c_f4v sv = { s0, s1, s2, s3 };
                __builtin_nontemporal_store(sv, reinterpret_cast<ferrite_w64c_f4v*>(snap_wave_ptr + ei * 128u));
            }
        }
        if (lane < 16u) {
            s_y[t][e_wave + lane] = my_y;
        }
    }

    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const ferrite_w68a_f4v s4 = {st0[ei], st1[ei], st2[ei], st3[ei]};
        __builtin_nontemporal_store(
            s4, reinterpret_cast<ferrite_w68a_f4v*>(state_wave_ptr + ei * 128u));
    }
    __syncthreads();

    // ---- fused norm + SiLU(z) gate + FWHT-128 + quant_i8 epilogue --------
    for (uint32_t t = wave; t < t_count; t += 8u) {
        const uint2 rv = *reinterpret_cast<const uint2*>(&s_y[t][lane * 4u]);
        const uint64_t z_base = static_cast<uint64_t>(t) * x_row_stride + hv * 128u + lane * 4u;
        const uint2 zv = *reinterpret_cast<const uint2*>(z_bf16 + z_base);
        const float4 wv = *reinterpret_cast<const float4*>(norm_w + lane * 4u);

        float r0 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu));
        float r1 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16));
        float r2 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu));
        float r3 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16));

        const float z0 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x & 0xFFFFu));
        const float z1 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x >> 16));
        const float z2 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y & 0xFFFFu));
        const float z3 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y >> 16));

        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        ss = ferrite_w63c_gdn_reduce_sum(ss);
        const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);

        r0 = r0 * sc * wv.x * ferrite_act_f32(z0, act_sigmoid);
        r1 = r1 * sc * wv.y * ferrite_act_f32(z1, act_sigmoid);
        r2 = r2 * sc * wv.z * ferrite_act_f32(z2, act_sigmoid);
        r3 = r3 * sc * wv.w * ferrite_act_f32(z3, act_sigmoid);

        r0 = ferrite_w63c_bf16_round_f32(r0);
        r1 = ferrite_w63c_bf16_round_f32(r1);
        r2 = ferrite_w63c_bf16_round_f32(r2);
        r3 = ferrite_w63c_bf16_round_f32(r3);

        ferrite_w63c_gdn_fwht128(r0, r1, r2, r3);
        const float amax = ferrite_w63c_gdn_reduce_max(
            fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
        const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / scale;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t tok = static_cast<uint64_t>(seq) * seq_tok_stride + t;
        const uint64_t oi8 = tok * out_i8_row_stride + hv * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + oi8) = packed;
        if (lane == 0u) {
            out_scales[tok * out_scales_row_stride + hv] = scale;
        }
    }
}

// ============================================================================
// Wave 81 — Register-resident fused GDN prefill kernel for arbitrary T >= 1:
//   conv1d+SiLU + L2-norm + DeltaNet state update + gated RMSNorm + FWHT-128 +
//   int8 quantize in ONE launch per GDN layer.
//
// Keeps the entire [128, 128] per-head state resident in VGPRs (`st0..st3[16]`,
// 64 VGPRs/lane) across ALL `t_count` tokens (tiling tokens in 8-token LDS
// windows so LDS stays ~18.3 KiB), reading and writing `state` (2 MiB/layer)
// ONCE per chunk instead of `T` times. Eliminates `T` per-token conv launches,
// `gdn_conv_out` DRAM traffic, `gdn_y_bf16` DRAM traffic, and 99.6% of GDN
// state DRAM traffic during wide prefill (`T=128/256`).
//
// Bit-exact (0.000e0) vs `ferrite_gdn_conv1d_silu_exact` + `ferrite_gdn_recurrent_exact`
// + `ferrite_gdn_norm_gate_had_i8_batched`.
// Grid: (n_v, 1, 1) = (32, 1, 1), Block: 256 (8 Wave32s).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w81_gdn_prefill_fused(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint64_t x_row_stride,                 // qkv_width elements per qkv row (also z pitch)
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,   // qkv z segment base (row 0); pitch x_row_stride
    const float* __restrict__ ab,          // [T, 2 * n_v] f32
    const float* __restrict__ a_log,       // [n_v] f32
    const float* __restrict__ dt_bias,     // [n_v] f32
    float* __restrict__ state,             // [n_v, 128, 128] f32 (in/out)
    const float* __restrict__ norm_w,      // [128] f32 ssm_norm weight
    int8_t* __restrict__ out_i8,           // [T, n_v * 128]
    float* __restrict__ out_scales,        // [T, n_v]
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float n_eps,
    uint32_t act_sigmoid
) {
    const uint32_t t_count = ctrl->batch_tokens;
    if (t_count == 0u) return;

    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t wave = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t hv = blockIdx.x;          // 0..n_v-1
    const uint32_t n_v = gridDim.x;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const bool write_qk = (hv == kh * grp);
    const uint32_t k_dim = n_k_heads * 128u;
    const uint64_t out_i8_row_stride = static_cast<uint64_t>(n_v) * 128u;
    const uint64_t out_scales_row_stride = static_cast<uint64_t>(n_v);

    __shared__ __attribute__((aligned(16))) uint16_t s_conv[8 * 384u];
    __shared__ __attribute__((aligned(16))) uint16_t s_chist[3][384u];
    __shared__ __attribute__((aligned(16))) float s_q[8 * 128u];
    __shared__ __attribute__((aligned(16))) float s_k[8 * 128u];
    __shared__ __attribute__((aligned(16))) uint16_t s_y[8][128u];
    __shared__ float s_decay_a[8];
    __shared__ float s_beta_a[8];

    // Stage initial conv history into LDS ONCE before the chunk loop.
    if (tid < 128u) {
        const uint32_t ch_q = kh * 128u + tid;
        const uint32_t ch_k = k_dim + kh * 128u + tid;
        s_chist[0][tid] = conv_hist[0u * conv_ch + ch_q];
        s_chist[1][tid] = conv_hist[1u * conv_ch + ch_q];
        s_chist[2][tid] = conv_hist[2u * conv_ch + ch_q];
        s_chist[0][128u + tid] = conv_hist[0u * conv_ch + ch_k];
        s_chist[1][128u + tid] = conv_hist[1u * conv_ch + ch_k];
        s_chist[2][128u + tid] = conv_hist[2u * conv_ch + ch_k];
    } else {
        const uint32_t tv = tid - 128u;
        const uint32_t ch_v = 2u * k_dim + hv * 128u + tv;
        s_chist[0][256u + tv] = conv_hist[0u * conv_ch + ch_v];
        s_chist[1][256u + tv] = conv_hist[1u * conv_ch + ch_v];
        s_chist[2][256u + tv] = conv_hist[2u * conv_ch + ch_v];
    }

    // Load per-head recurrent state into VGPRs ONCE for the entire chunk.
    constexpr uint32_t E = 16u;
    const uint32_t e_wave = wave * E;
    const uint64_t state_wave_off = (static_cast<uint64_t>(hv) * 128u + e_wave) * 128u + lane * 4u;
    float* state_wave_ptr = state + state_wave_off;

    float st0[E], st1[E], st2[E], st3[E];
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const float4 s4 = *reinterpret_cast<const float4*>(state_wave_ptr + ei * 128u);
        st0[ei] = s4.x; st1[ei] = s4.y; st2[ei] = s4.z; st3[ei] = s4.w;
    }

    const double acoeff = -exp(static_cast<double>(a_log[hv]));
    const double dtb = static_cast<double>(dt_bias[hv]);
    __syncthreads();

    // Tile across all `t_count` tokens in 8-token windows while holding `st0..st3`
    // permanently in registers.
    #pragma unroll 1
    for (uint32_t t_base = 0u; t_base < t_count; t_base += 8u) {
        const uint32_t t_tile = min(8u, t_count - t_base);

        // ---- conv phase for this 8-token tile ----
        if (tid < 128u) {
            const uint32_t ch_q = kh * 128u + tid;
            const uint32_t ch_k = k_dim + kh * 128u + tid;

            const uint2 wq_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_q * 4u);
            const float wq0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x & 0xFFFFu));
            const float wq1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x >> 16));
            const float wq2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y & 0xFFFFu));
            const float wq3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y >> 16));
            const float bq = bias[ch_q];

            const uint2 wk_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_k * 4u);
            const float wk0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x & 0xFFFFu));
            const float wk1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x >> 16));
            const float wk2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y & 0xFFFFu));
            const float wk3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y >> 16));
            const float bk = bias[ch_k];

            uint16_t qh2_r = s_chist[2][tid];
            uint16_t qh1_r = s_chist[1][tid];
            uint16_t qh0_r = s_chist[0][tid];
            uint16_t kh2_r = s_chist[2][128u + tid];
            uint16_t kh1_r = s_chist[1][128u + tid];
            uint16_t kh0_r = s_chist[0][128u + tid];

            #pragma unroll 1
            for (uint32_t ti = 0u; ti < t_tile; ++ti) {
                const uint64_t xb = static_cast<uint64_t>(t_base + ti) * x_row_stride;
                const uint16_t xq_r = x[xb + ch_q];
                const uint16_t xk_r = x[xb + ch_k];

                const float aq = fmaf(wq0, ferrite_bf16_to_f32(qh2_r),
                                 fmaf(wq1, ferrite_bf16_to_f32(qh1_r),
                                 fmaf(wq2, ferrite_bf16_to_f32(qh0_r),
                                 fmaf(wq3, ferrite_bf16_to_f32(xq_r), bq))));
                const float ak = fmaf(wk0, ferrite_bf16_to_f32(kh2_r),
                                 fmaf(wk1, ferrite_bf16_to_f32(kh1_r),
                                 fmaf(wk2, ferrite_bf16_to_f32(kh0_r),
                                 fmaf(wk3, ferrite_bf16_to_f32(xk_r), bk))));
                s_conv[ti * 384u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
                s_conv[ti * 384u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));

                qh2_r = qh1_r; qh1_r = qh0_r; qh0_r = xq_r;
                kh2_r = kh1_r; kh1_r = kh0_r; kh0_r = xk_r;
            }
            s_chist[0][tid] = qh0_r;
            s_chist[1][tid] = qh1_r;
            s_chist[2][tid] = qh2_r;
            s_chist[0][128u + tid] = kh0_r;
            s_chist[1][128u + tid] = kh1_r;
            s_chist[2][128u + tid] = kh2_r;
        } else {
            const uint32_t tv = tid - 128u;
            const uint32_t ch_v = 2u * k_dim + hv * 128u + tv;

            const uint2 wv_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_v * 4u);
            const float wv0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x & 0xFFFFu));
            const float wv1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x >> 16));
            const float wv2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y & 0xFFFFu));
            const float wv3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y >> 16));
            const float bv = bias[ch_v];

            uint16_t vh2_r = s_chist[2][256u + tv];
            uint16_t vh1_r = s_chist[1][256u + tv];
            uint16_t vh0_r = s_chist[0][256u + tv];

            #pragma unroll 1
            for (uint32_t ti = 0u; ti < t_tile; ++ti) {
                const uint64_t xb = static_cast<uint64_t>(t_base + ti) * x_row_stride;
                const uint16_t xv_r = x[xb + ch_v];
                const float av = fmaf(wv0, ferrite_bf16_to_f32(vh2_r),
                                 fmaf(wv1, ferrite_bf16_to_f32(vh1_r),
                                 fmaf(wv2, ferrite_bf16_to_f32(vh0_r),
                                 fmaf(wv3, ferrite_bf16_to_f32(xv_r), bv))));
                s_conv[ti * 384u + 256u + tv] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));

                vh2_r = vh1_r; vh1_r = vh0_r; vh0_r = xv_r;
            }
            s_chist[0][256u + tv] = vh0_r;
            s_chist[1][256u + tv] = vh1_r;
            s_chist[2][256u + tv] = vh2_r;
        }

        // ---- decay / beta precomp for this tile ----
        if (tid < t_tile) {
            const uint64_t tok = static_cast<uint64_t>(t_base + tid);
            const double a_in = static_cast<double>(ab[tok * (2u * n_v) + hv]);
            const double b_in = static_cast<double>(ab[tok * (2u * n_v) + n_v + hv]);
            const double xg = a_in + dtb;
            const double sp = (xg > static_cast<double>(sp_thr)) ? xg
                            : (xg > 0.0) ? xg + log1p(exp(-xg))
                                         : log1p(exp(xg));
            const double g = acoeff * sp;
            s_decay_a[tid] = static_cast<float>(exp(g));
            s_beta_a[tid] = static_cast<float>(1.0 / (1.0 + exp(-b_in)));
        }
        __syncthreads();

        // ---- parallel wave Q/K L2 normalization ----
        if (wave < t_tile) {
            const uint32_t tbase = wave * 384u;
            const uint2 qv = *reinterpret_cast<const uint2*>(s_conv + tbase + lane * 4u);
            const uint2 kv = *reinterpret_cast<const uint2*>(s_conv + tbase + 128u + lane * 4u);
            const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu));
            const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
            const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu));
            const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
            const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
            const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
            const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
            const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));

            const float sq = ferrite_w64c_dpp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            const float sk = ferrite_w64c_dpp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            const uint32_t d4 = wave * 128u + lane * 4u;
            *reinterpret_cast<float4*>(s_q + d4) = make_float4(q0 * qs, q1 * qs, q2 * qs, q3 * qs);
            *reinterpret_cast<float4*>(s_k + d4) = make_float4(k0 * ks, k1 * ks, k2 * ks, k3 * ks);
        }
        __syncthreads();

        // ---- recurrent state update in registers ----
        #pragma unroll 1
        for (uint32_t ti = 0u; ti < t_tile; ++ti) {
            const uint32_t tbase = ti * 384u;
            const float decay = s_decay_a[ti];
            const float beta = s_beta_a[ti];
            const float4 qv4 = *reinterpret_cast<const float4*>(s_q + ti * 128u + lane * 4u);
            const float4 kv4 = *reinterpret_cast<const float4*>(s_k + ti * 128u + lane * 4u);
            const float q0 = qv4.x, q1 = qv4.y, q2 = qv4.z, q3 = qv4.w;
            const float k0 = kv4.x, k1 = kv4.y, k2 = kv4.z, k3 = kv4.w;

            uint16_t my_y = 0u;
            #pragma unroll
            for (uint32_t ei = 0u; ei < E; ++ei) {
                float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

                s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
                const float sk2 = ferrite_w64c_dpp_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
                const float v_val = ferrite_bf16_to_f32(s_conv[tbase + 256u + e_wave + ei]);
                const float uu = beta * (v_val - sk2);
                s0 = fmaf(uu, k0, s0);
                s1 = fmaf(uu, k1, s1);
                s2 = fmaf(uu, k2, s2);
                s3 = fmaf(uu, k3, s3);
                st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

                const float y = ferrite_w64c_dpp_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
                if (lane == ei) {
                    my_y = ferrite_f32_to_bf16(y);
                }
            }
            if (lane < 16u) {
                s_y[ti][e_wave + lane] = my_y;
            }
        }
        __syncthreads();

        // ---- fused gated RMSNorm + FWHT-128 + quant_i8 epilogue ----
        if (wave < t_tile) {
            const uint64_t tok = static_cast<uint64_t>(t_base + wave);
            const uint2 rv = *reinterpret_cast<const uint2*>(&s_y[wave][lane * 4u]);
            const uint64_t z_base = tok * x_row_stride + hv * 128u + lane * 4u;
            const uint2 zv = *reinterpret_cast<const uint2*>(z_bf16 + z_base);
            const float4 wv = *reinterpret_cast<const float4*>(norm_w + lane * 4u);

            float r0 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu));
            float r1 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16));
            float r2 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu));
            float r3 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16));

            const float z0 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x & 0xFFFFu));
            const float z1 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x >> 16));
            const float z2 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y & 0xFFFFu));
            const float z3 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y >> 16));

            float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
            ss = ferrite_w63c_gdn_reduce_sum(ss);
            const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);

            r0 = ferrite_w63c_bf16_round_f32(r0 * sc * wv.x * ferrite_act_f32(z0, act_sigmoid));
            r1 = ferrite_w63c_bf16_round_f32(r1 * sc * wv.y * ferrite_act_f32(z1, act_sigmoid));
            r2 = ferrite_w63c_bf16_round_f32(r2 * sc * wv.z * ferrite_act_f32(z2, act_sigmoid));
            r3 = ferrite_w63c_bf16_round_f32(r3 * sc * wv.w * ferrite_act_f32(z3, act_sigmoid));

            ferrite_w63c_gdn_fwht128(r0, r1, r2, r3);
            const float amax = ferrite_w63c_gdn_reduce_max(
                fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
            const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
            const float inv = 1.0f / scale;
            const int32_t q0 = __float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f));
            const int32_t q1 = __float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f));
            const int32_t q2 = __float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f));
            const int32_t q3 = __float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f));
            const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                                  | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                                  | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                                  | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            const uint64_t oi8 = tok * out_i8_row_stride + hv * 128u + lane * 4u;
            *reinterpret_cast<uint32_t*>(out_i8 + oi8) = packed;
            if (lane == 0u) {
                out_scales[tok * out_scales_row_stride + hv] = scale;
            }
        }
        __syncthreads();
    }

    // Store final recurrent state and final conv history ONCE.
    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const ferrite_w68a_f4v s4 = {st0[ei], st1[ei], st2[ei], st3[ei]};
        __builtin_nontemporal_store(
            s4, reinterpret_cast<ferrite_w68a_f4v*>(state_wave_ptr + ei * 128u));
    }
    if (tid < 128u) {
        if (write_qk) {
            const uint32_t ch_q = kh * 128u + tid;
            const uint32_t ch_k = k_dim + kh * 128u + tid;
            conv_hist[0u * conv_ch + ch_q] = s_chist[0][tid];
            conv_hist[1u * conv_ch + ch_q] = s_chist[1][tid];
            conv_hist[2u * conv_ch + ch_q] = s_chist[2][tid];
            conv_hist[0u * conv_ch + ch_k] = s_chist[0][128u + tid];
            conv_hist[1u * conv_ch + ch_k] = s_chist[1][128u + tid];
            conv_hist[2u * conv_ch + ch_k] = s_chist[2][128u + tid];
        }
    } else {
        const uint32_t tv = tid - 128u;
        const uint32_t ch_v = 2u * k_dim + hv * 128u + tv;
        conv_hist[0u * conv_ch + ch_v] = s_chist[0][256u + tv];
        conv_hist[1u * conv_ch + ch_v] = s_chist[1][256u + tv];
        conv_hist[2u * conv_ch + ch_v] = s_chist[2][256u + tv];
    }
}

// ============================================================================
// Wave 81 — 64-CU split-V-row register-resident GDN prefill kernel for
// arbitrary T >= 1 (conv1d+SiLU + L2-norm + DeltaNet state update -> `orow`
// bf16, followed by `ferrite_gdn_norm_gate_had_i8_batched`).
//
// Why split-V beats `ferrite_w81_gdn_prefill_fused`:
//   - Grid: (4, n_v_heads, 1) = (4, 32, 1) = 128 CTAs (2 CTAs/CU across ALL
//     64 CUs on R9700, vs 32 CTAs leaving 32 CUs dark).
//   - Block: (128, 1, 1) = 4 Wave32 warps. Each CTA owns 32 V-rows
//     `e_base = blockIdx.x * 32`; each wave owns 8 V-rows (`e0 = e_base +
//     wave * 8`); 4 lanes per V-row (`r = lane >> 2`, `h = lane & 3u`) own
//     32 K-elements each (`st0..st7`, 32 VGPRs -> ~76-84 VGPRs total, 0 spills).
//   - Strided-float4 K layout (`k = i * 16 + h * 4 + {0..3}` for `i = 0..7`):
//       1. ZERO LDS bank conflicts on `ds_read_b128` from `s_k` / `s_q`
//          (the 4 distinct `h` values hit 16 disjoint banks; the 8 rows
//          sharing `h` broadcast from the same address).
//       2. Coalesced 64-byte global memory transactions on `state` R/W.
//       3. EXACT binary-tree reduction equivalence with `ferrite_w64c_dpp_reduce_sum`
//          (`((d0+d4)+(d2+d6))+((d1+d5)+(d3+d7))` locally, closed by ONLY 2
//          single-cycle DPP quad_perm ops `0x4E` (^2) and `0xB1` (^1)) ->
//          BIT-EXACT (0.000e0) vs `ferrite_gdn_conv1d_silu_exact` +
//          `ferrite_gdn_recurrent_exact` + `ferrite_w81_gdn_prefill_fused`!
//   - 16-token LDS window (~20.3 KiB LDS -> up to 3 CTAs/CU, 2 CTAs/CU live):
//     conv1d+SiLU (Q/K across all 4 waves, V on wave 0 overlapped with FP64
//     decay/beta precomp on wave 1) + parallel in-place wave Q/K L2 norm ->
//     ZERO `__syncthreads()` inside the 16-token recurrence loop!
// ============================================================================
__device__ __forceinline__ float ferrite_w81_dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float ferrite_w81_dpp_quad_reduce_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, false));
    return v;
}

extern "C" __global__ __launch_bounds__(128)
void ferrite_w81_gdn_prefill_splitv(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32 (nullable -> 0.0f)
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint64_t x_row_stride,                 // qkv_width elements per qkv row (12288)
    uint32_t conv_ch,                      // 8192 = 2 * k_dim + v_dim
    const float* __restrict__ ab,          // [T, 2 * n_v] f32
    const float* __restrict__ a_log,       // [n_v] f32
    const float* __restrict__ dt_bias,     // [n_v] f32
    float* __restrict__ state,             // [n_v, 128, 128] f32 (in/out)
    uint16_t* __restrict__ orow,           // [T, n_v * 128] bf16 (gdn_y_bf16)
    uint32_t n_k_heads,                    // 16
    float q_scale,                         // 1 / sqrt(128)
    float l2_eps,                          // 1e-6
    float sp_thr                           // 20.0
) {
    const uint32_t t_count = ctrl->batch_tokens;
    if (t_count == 0u) return;

    const uint32_t tid = threadIdx.x;      // 0..127
    const uint32_t wave = tid >> 5;        // 0..3
    const uint32_t lane = tid & 31u;       // 0..31
    const uint32_t v_chunk = blockIdx.x;   // 0..3 (32 V-rows per CTA)
    const uint32_t hv = ferrite_block_y();        // 0..n_v-1
    const uint32_t n_v = gridDim.y;
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const uint32_t e_base = v_chunk * 32u;
    const uint32_t k_dim = n_k_heads * 128u;
    const bool write_qk = (v_chunk == 0u) && (hv == kh * grp);

    // 16-token LDS staging (~20.3 KiB total):
    //   s_chist[3][288]: 0..127 = q[kh], 128..255 = k[kh], 256..287 = v[hv, e_base..+31]
    //   s_q / s_k: conv+SiLU output (bf16-rounded f32), normalized in-place per window
    //   s_v: conv+SiLU output (bf16-rounded f32) for this chunk's 32 V-rows
    __shared__ __attribute__((aligned(16))) uint16_t s_chist[3][288u];
    __shared__ __attribute__((aligned(16))) float s_q[16u * 128u];
    __shared__ __attribute__((aligned(16))) float s_k[16u * 128u];
    __shared__ __attribute__((aligned(16))) float s_v[16u][32u];
    __shared__ float s_decay[16u];
    __shared__ float s_beta[16u];
    __shared__ double s_acoeff;

    const uint32_t ch_q = kh * 128u + tid;
    const uint32_t ch_k = k_dim + ch_q;
    const uint32_t ch_v = 2u * k_dim + hv * 128u + e_base + lane;

    // Stage initial 3-token conv history into LDS ONCE.
    s_chist[0][tid] = conv_hist[0u * conv_ch + ch_q];
    s_chist[1][tid] = conv_hist[1u * conv_ch + ch_q];
    s_chist[2][tid] = conv_hist[2u * conv_ch + ch_q];
    s_chist[0][128u + tid] = conv_hist[0u * conv_ch + ch_k];
    s_chist[1][128u + tid] = conv_hist[1u * conv_ch + ch_k];
    s_chist[2][128u + tid] = conv_hist[2u * conv_ch + ch_k];
    if (wave == 0u) {
        s_chist[0][256u + lane] = conv_hist[0u * conv_ch + ch_v];
        s_chist[1][256u + lane] = conv_hist[1u * conv_ch + ch_v];
        s_chist[2][256u + lane] = conv_hist[2u * conv_ch + ch_v];
    }
    if (tid == 0u) {
        s_acoeff = -exp(static_cast<double>(a_log[hv]));
    }

    // Load this lane's 32 state elements (1 V-row x 8 strided float4s) into VGPRs ONCE.
    const uint32_t r = lane >> 2;          // 0..7 (V-row within wave)
    const uint32_t h = lane & 3u;          // 0..3 (K-quadrant, stride 16 floats)
    const uint32_t e = e_base + wave * 8u + r;
    const uint64_t row_base =
        (static_cast<uint64_t>(hv) * 128u + e) * 128u + static_cast<uint64_t>(h) * 4u;

    float4 st0 = *reinterpret_cast<const float4*>(state + row_base + 0u * 16u);
    float4 st1 = *reinterpret_cast<const float4*>(state + row_base + 1u * 16u);
    float4 st2 = *reinterpret_cast<const float4*>(state + row_base + 2u * 16u);
    float4 st3 = *reinterpret_cast<const float4*>(state + row_base + 3u * 16u);
    float4 st4 = *reinterpret_cast<const float4*>(state + row_base + 4u * 16u);
    float4 st5 = *reinterpret_cast<const float4*>(state + row_base + 5u * 16u);
    float4 st6 = *reinterpret_cast<const float4*>(state + row_base + 6u * 16u);
    float4 st7 = *reinterpret_cast<const float4*>(state + row_base + 7u * 16u);
    __syncthreads();

    const uint64_t orow_step = static_cast<uint64_t>(n_v) * 128u;

    // Tile across all `t_count` tokens in 16-token windows while keeping `st0..st7`
    // permanently resident in VGPRs.
    #pragma unroll 1
    for (uint32_t t_base = 0u; t_base < t_count; t_base += 16u) {
        const uint32_t t_tile = min(16u, t_count - t_base);

        // ---- Phase 1a: Q and K conv1d+SiLU across all 128 threads ----
        {
            const uint2 wq_pk = *reinterpret_cast<const uint2*>(
                w_bf16 + static_cast<uint64_t>(ch_q) * 4u);
            const float wq0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x & 0xFFFFu));
            const float wq1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x >> 16));
            const float wq2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y & 0xFFFFu));
            const float wq3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y >> 16));
            const float bq = (bias != nullptr) ? bias[ch_q] : 0.0f;

            const uint2 wk_pk = *reinterpret_cast<const uint2*>(
                w_bf16 + static_cast<uint64_t>(ch_k) * 4u);
            const float wk0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x & 0xFFFFu));
            const float wk1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x >> 16));
            const float wk2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y & 0xFFFFu));
            const float wk3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y >> 16));
            const float bk = (bias != nullptr) ? bias[ch_k] : 0.0f;

            uint16_t qh2_r = s_chist[2][tid];
            uint16_t qh1_r = s_chist[1][tid];
            uint16_t qh0_r = s_chist[0][tid];
            uint16_t kh2_r = s_chist[2][128u + tid];
            uint16_t kh1_r = s_chist[1][128u + tid];
            uint16_t kh0_r = s_chist[0][128u + tid];

            #pragma unroll 1
            for (uint32_t ti = 0u; ti < t_tile; ++ti) {
                const uint64_t xb = static_cast<uint64_t>(t_base + ti) * x_row_stride;
                const uint16_t xq_r = x[xb + ch_q];
                const uint16_t xk_r = x[xb + ch_k];

                const float aq = fmaf(wq0, ferrite_bf16_to_f32(qh2_r),
                                 fmaf(wq1, ferrite_bf16_to_f32(qh1_r),
                                 fmaf(wq2, ferrite_bf16_to_f32(qh0_r),
                                 fmaf(wq3, ferrite_bf16_to_f32(xq_r), bq))));
                const float ak = fmaf(wk0, ferrite_bf16_to_f32(kh2_r),
                                 fmaf(wk1, ferrite_bf16_to_f32(kh1_r),
                                 fmaf(wk2, ferrite_bf16_to_f32(kh0_r),
                                 fmaf(wk3, ferrite_bf16_to_f32(xk_r), bk))));
                s_q[ti * 128u + tid] =
                    ferrite_bf16_to_f32(ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq))));
                s_k[ti * 128u + tid] =
                    ferrite_bf16_to_f32(ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak))));

                qh2_r = qh1_r; qh1_r = qh0_r; qh0_r = xq_r;
                kh2_r = kh1_r; kh1_r = kh0_r; kh0_r = xk_r;
            }
            s_chist[0][tid] = qh0_r;
            s_chist[1][tid] = qh1_r;
            s_chist[2][tid] = qh2_r;
            s_chist[0][128u + tid] = kh0_r;
            s_chist[1][128u + tid] = kh1_r;
            s_chist[2][128u + tid] = kh2_r;
        }

        // ---- Phase 1b: V conv1d+SiLU (wave 0) overlapped with FP64 decay/beta (wave 1) ----
        if (wave == 0u) {
            const uint2 wv_pk = *reinterpret_cast<const uint2*>(
                w_bf16 + static_cast<uint64_t>(ch_v) * 4u);
            const float wv0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x & 0xFFFFu));
            const float wv1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x >> 16));
            const float wv2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y & 0xFFFFu));
            const float wv3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y >> 16));
            const float bv = (bias != nullptr) ? bias[ch_v] : 0.0f;

            uint16_t vh2_r = s_chist[2][256u + lane];
            uint16_t vh1_r = s_chist[1][256u + lane];
            uint16_t vh0_r = s_chist[0][256u + lane];

            #pragma unroll 1
            for (uint32_t ti = 0u; ti < t_tile; ++ti) {
                const uint64_t xb = static_cast<uint64_t>(t_base + ti) * x_row_stride;
                const uint16_t xv_r = x[xb + ch_v];
                const float av = fmaf(wv0, ferrite_bf16_to_f32(vh2_r),
                                 fmaf(wv1, ferrite_bf16_to_f32(vh1_r),
                                 fmaf(wv2, ferrite_bf16_to_f32(vh0_r),
                                 fmaf(wv3, ferrite_bf16_to_f32(xv_r), bv))));
                s_v[ti][lane] =
                    ferrite_bf16_to_f32(ferrite_f32_to_bf16(av / (1.0f + __expf(-av))));

                vh2_r = vh1_r; vh1_r = vh0_r; vh0_r = xv_r;
            }
            s_chist[0][256u + lane] = vh0_r;
            s_chist[1][256u + lane] = vh1_r;
            s_chist[2][256u + lane] = vh2_r;
        } else if (wave == 1u && lane < t_tile) {
            const uint64_t tok = static_cast<uint64_t>(t_base + lane);
            const double a_in = static_cast<double>(ab[tok * (2u * n_v) + hv]);
            const double b_in = static_cast<double>(ab[tok * (2u * n_v) + n_v + hv]);
            const double xg = a_in + static_cast<double>(dt_bias[hv]);
            const double sp = (xg > static_cast<double>(sp_thr)) ? xg
                            : (xg > 0.0) ? xg + log1p(exp(-xg))
                                         : log1p(exp(xg));
            const double g = s_acoeff * sp;
            s_decay[lane] = static_cast<float>(exp(g));
            s_beta[lane] = static_cast<float>(1.0 / (1.0 + exp(-b_in)));
        }
        __syncthreads();

        // ---- Phase 2: parallel in-place wave Q/K L2 normalization ----
        #pragma unroll 1
        for (uint32_t tt = wave; tt < t_tile; tt += 4u) {
            const uint32_t d4 = tt * 128u + lane * 4u;
            const float4 qv = *reinterpret_cast<const float4*>(s_q + d4);
            const float4 kv = *reinterpret_cast<const float4*>(s_k + d4);
            const float sq = ferrite_w64c_dpp_reduce_sum(
                qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float sk = ferrite_w64c_dpp_reduce_sum(
                kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float qs = q_scale / sqrtf(sq + l2_eps);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            *reinterpret_cast<float4*>(s_q + d4) =
                make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs);
            *reinterpret_cast<float4*>(s_k + d4) =
                make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks);
        }
        __syncthreads();

        // ---- Phase 3: register-resident recurrence (ZERO barriers across 16 tokens!) ----
        uint16_t* orow_ptr =
            orow + (static_cast<uint64_t>(t_base) * n_v + hv) * 128u + e;
        const uint32_t v_idx = wave * 8u + r;

        #pragma unroll 1
        for (uint32_t ti = 0u; ti < t_tile; ++ti) {
            const float decay = ferrite_readfirstlane_f32(s_decay[ti]);
            const float beta = ferrite_readfirstlane_f32(s_beta[ti]);
            const float* k_ptr = s_k + ti * 128u + h * 4u;
            const float* q_ptr = s_q + ti * 128u + h * 4u;

            // Load all 8 strided float4s of k from LDS (conflict-free broadcast)
            // ahead of the 32 decay multiplies to completely hide LDS latency.
            const float4 k0 = *reinterpret_cast<const float4*>(k_ptr + 0u * 16u);
            const float4 k1 = *reinterpret_cast<const float4*>(k_ptr + 1u * 16u);
            const float4 k2 = *reinterpret_cast<const float4*>(k_ptr + 2u * 16u);
            const float4 k3 = *reinterpret_cast<const float4*>(k_ptr + 3u * 16u);
            const float4 k4 = *reinterpret_cast<const float4*>(k_ptr + 4u * 16u);
            const float4 k5 = *reinterpret_cast<const float4*>(k_ptr + 5u * 16u);
            const float4 k6 = *reinterpret_cast<const float4*>(k_ptr + 6u * 16u);
            const float4 k7 = *reinterpret_cast<const float4*>(k_ptr + 7u * 16u);

            st0.x *= decay; st0.y *= decay; st0.z *= decay; st0.w *= decay;
            st1.x *= decay; st1.y *= decay; st1.z *= decay; st1.w *= decay;
            st2.x *= decay; st2.y *= decay; st2.z *= decay; st2.w *= decay;
            st3.x *= decay; st3.y *= decay; st3.z *= decay; st3.w *= decay;
            st4.x *= decay; st4.y *= decay; st4.z *= decay; st4.w *= decay;
            st5.x *= decay; st5.y *= decay; st5.z *= decay; st5.w *= decay;
            st6.x *= decay; st6.y *= decay; st6.z *= decay; st6.w *= decay;
            st7.x *= decay; st7.y *= decay; st7.z *= decay; st7.w *= decay;

            // Exact binary-tree reduction matching `ferrite_w64c_dpp_reduce_sum`:
            // local `^16 -> ^8 -> ^4`, then 2 DPP quad_perm ops `^2 -> ^1`.
            const float sk04 = ferrite_w81_dot4(st0, k0) + ferrite_w81_dot4(st4, k4);
            const float sk26 = ferrite_w81_dot4(st2, k2) + ferrite_w81_dot4(st6, k6);
            const float sk15 = ferrite_w81_dot4(st1, k1) + ferrite_w81_dot4(st5, k5);
            const float sk37 = ferrite_w81_dot4(st3, k3) + ferrite_w81_dot4(st7, k7);
            const float sk2 = ferrite_w81_dpp_quad_reduce_sum((sk04 + sk26) + (sk15 + sk37));

            const float v_val = s_v[ti][v_idx];
            const float uu = beta * (v_val - sk2);

            // Fused state update `st += uu * k` + `y = dot(st, q)` in exact tree order;
            // streams `q` in pairs so `k` registers die as `q` pairs arrive.
            const float4 q0 = *reinterpret_cast<const float4*>(q_ptr + 0u * 16u);
            const float4 q4 = *reinterpret_cast<const float4*>(q_ptr + 4u * 16u);
            st0.x = fmaf(uu, k0.x, st0.x); st0.y = fmaf(uu, k0.y, st0.y);
            st0.z = fmaf(uu, k0.z, st0.z); st0.w = fmaf(uu, k0.w, st0.w);
            st4.x = fmaf(uu, k4.x, st4.x); st4.y = fmaf(uu, k4.y, st4.y);
            st4.z = fmaf(uu, k4.z, st4.z); st4.w = fmaf(uu, k4.w, st4.w);
            const float y04 = ferrite_w81_dot4(st0, q0) + ferrite_w81_dot4(st4, q4);

            const float4 q2 = *reinterpret_cast<const float4*>(q_ptr + 2u * 16u);
            const float4 q6 = *reinterpret_cast<const float4*>(q_ptr + 6u * 16u);
            st2.x = fmaf(uu, k2.x, st2.x); st2.y = fmaf(uu, k2.y, st2.y);
            st2.z = fmaf(uu, k2.z, st2.z); st2.w = fmaf(uu, k2.w, st2.w);
            st6.x = fmaf(uu, k6.x, st6.x); st6.y = fmaf(uu, k6.y, st6.y);
            st6.z = fmaf(uu, k6.z, st6.z); st6.w = fmaf(uu, k6.w, st6.w);
            const float y0246 = y04 + (ferrite_w81_dot4(st2, q2) + ferrite_w81_dot4(st6, q6));

            const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 1u * 16u);
            const float4 q5 = *reinterpret_cast<const float4*>(q_ptr + 5u * 16u);
            st1.x = fmaf(uu, k1.x, st1.x); st1.y = fmaf(uu, k1.y, st1.y);
            st1.z = fmaf(uu, k1.z, st1.z); st1.w = fmaf(uu, k1.w, st1.w);
            st5.x = fmaf(uu, k5.x, st5.x); st5.y = fmaf(uu, k5.y, st5.y);
            st5.z = fmaf(uu, k5.z, st5.z); st5.w = fmaf(uu, k5.w, st5.w);
            const float y15 = ferrite_w81_dot4(st1, q1) + ferrite_w81_dot4(st5, q5);

            const float4 q3 = *reinterpret_cast<const float4*>(q_ptr + 3u * 16u);
            const float4 q7 = *reinterpret_cast<const float4*>(q_ptr + 7u * 16u);
            st3.x = fmaf(uu, k3.x, st3.x); st3.y = fmaf(uu, k3.y, st3.y);
            st3.z = fmaf(uu, k3.z, st3.z); st3.w = fmaf(uu, k3.w, st3.w);
            st7.x = fmaf(uu, k7.x, st7.x); st7.y = fmaf(uu, k7.y, st7.y);
            st7.z = fmaf(uu, k7.z, st7.z); st7.w = fmaf(uu, k7.w, st7.w);
            const float y1357 = y15 + (ferrite_w81_dot4(st3, q3) + ferrite_w81_dot4(st7, q7));

            const float y = ferrite_w81_dpp_quad_reduce_sum(y0246 + y1357);
            if (h == 0u) {
                *orow_ptr = ferrite_f32_to_bf16(y);
            }
            orow_ptr += orow_step;
        }

        if (t_base + 16u < t_count) {
            __syncthreads();
        }
    }

    // Store final recurrent state ONCE (coalesced 64 B per quad).
    *reinterpret_cast<float4*>(state + row_base + 0u * 16u) = st0;
    *reinterpret_cast<float4*>(state + row_base + 1u * 16u) = st1;
    *reinterpret_cast<float4*>(state + row_base + 2u * 16u) = st2;
    *reinterpret_cast<float4*>(state + row_base + 3u * 16u) = st3;
    *reinterpret_cast<float4*>(state + row_base + 4u * 16u) = st4;
    *reinterpret_cast<float4*>(state + row_base + 5u * 16u) = st5;
    *reinterpret_cast<float4*>(state + row_base + 6u * 16u) = st6;
    *reinterpret_cast<float4*>(state + row_base + 7u * 16u) = st7;

    // Race-free final conv_hist writeback:
    //   - Q/K written ONLY by (v_chunk == 0, hv == kh * grp)
    //   - V written by every (v_chunk, hv) for its disjoint 32-row slice
    if (write_qk) {
        conv_hist[0u * conv_ch + ch_q] = s_chist[0][tid];
        conv_hist[1u * conv_ch + ch_q] = s_chist[1][tid];
        conv_hist[2u * conv_ch + ch_q] = s_chist[2][tid];
        conv_hist[0u * conv_ch + ch_k] = s_chist[0][128u + tid];
        conv_hist[1u * conv_ch + ch_k] = s_chist[1][128u + tid];
        conv_hist[2u * conv_ch + ch_k] = s_chist[2][128u + tid];
    }
    if (wave == 0u) {
        conv_hist[0u * conv_ch + ch_v] = s_chist[0][256u + lane];
        conv_hist[1u * conv_ch + ch_v] = s_chist[1][256u + lane];
        conv_hist[2u * conv_ch + ch_v] = s_chist[2][256u + lane];
    }
}

// ============================================================================
// Wave 90A — FP16 (__half) speculative state snapshot twins for Wave 71B and
// Wave 58A: cuts GDN rollback snapshot bandwidth 2x (420 -> 210 MiB/step) and
// eliminates 64 MiB MALL eviction via non-temporal __half2 stores/loads while
// keeping all recurrent arithmetic and committed `state` in FP32.
// ============================================================================
typedef uint32_t ferrite_w90_u2v __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t ferrite_w90_f32x2_to_fp16x2_clamped(float a, float b) {
    // Clamp finite FP32 to [-65504, 65504] so FP16 conversion never overflows to +-inf.
    const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h2 = __float22half2_rn(make_float2(ca, cb));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ ferrite_w68a_f4v ferrite_w90_fp16x4_to_f32x4(ferrite_w90_u2v pk) {
    const uint32_t w0 = pk[0];
    const uint32_t w1 = pk[1];
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&w0));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&w1));
    return ferrite_w68a_f4v{f01.x, f01.y, f23.x, f23.y};
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12)))
void ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap(
    const StepControlSlot* __restrict__ ctrl,
    const uint16_t* __restrict__ x,        // qkv_bf16 conv input rows [T, x_row_stride]
    const uint16_t* __restrict__ w_bf16,   // [conv_ch, 4] channel-major bf16 weights
    const float* __restrict__ bias,        // [conv_ch] f32
    uint16_t* __restrict__ conv_hist,      // [3, conv_ch] bf16 rolling history (in/out)
    uint16_t* __restrict__ conv_snap,      // [slots][n_gdn][3][conv_ch] or nullptr
    uint64_t conv_snap_stride_el,          // n_gdn * 3 * conv_ch elements per slot
    uint64_t x_row_stride,                 // qkv_width elements per qkv row (also z pitch)
    uint64_t x_seq_stride,                 // qkv elements per seq (0 = chain)
    uint64_t conv_snap_seq_stride,         // elements per seq snapshot region (0 chain)
    uint32_t conv_ch,
    const uint16_t* __restrict__ z_bf16,   // qkv z segment base (row 0); pitch x_row_stride
    const float* __restrict__ ab,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,             // committed FP32 state [n_v, 128, 128]
    const float* __restrict__ norm_w,      // [128] f32 ssm_norm weight
    int8_t* __restrict__ out_i8,           // [T, n_v * 128]
    float* __restrict__ out_scales,        // [T, n_v]
    uint32_t n_k_heads,
    float q_scale,
    float l2_eps,
    float sp_thr,
    float n_eps,
    uint32_t act_sigmoid,
    uint16_t* __restrict__ state_snaps,    // FP16 (__half) snapshots [slots][n_gdn][state_el]
    uint64_t snap_t_stride_el,             // uint16 elements per t-slot (n_gdn * state_el)
    uint64_t seq_snap_stride,              // uint16 elements per seq snapshot region
    uint64_t seq_tok_stride                // tokens per seq (t_block)
) {
    const uint32_t tid = threadIdx.x;        // 0..255
    const uint32_t wave = tid >> 5;          // 0..7
    const uint32_t lane = tid & 31u;         // 0..31
    const uint32_t hv = blockIdx.x;          // 0..n_v-1
    const uint32_t n_v = gridDim.x;
    const uint32_t seq = blockIdx.z;         // 0..C-1
    const uint32_t slot = ferrite_ctrl_slot_id(ctrl, seq);
    const uint32_t t_count = min(ctrl->batch_tokens, 8u);
    const uint32_t grp = n_v / n_k_heads;
    const uint32_t kh = hv / grp;
    const bool write_qk = (hv == kh * grp);
    const uint64_t hist_seq_stride = static_cast<uint64_t>(3u) * conv_ch;
    const uint64_t seq_ab_stride = seq_tok_stride * (2u * n_v);
    const uint64_t seq_state_stride = static_cast<uint64_t>(n_v) * 128u * 128u;
    const uint64_t out_i8_row_stride = static_cast<uint64_t>(n_v) * 128u;
    const uint64_t out_scales_row_stride = static_cast<uint64_t>(n_v);

    x += static_cast<uint64_t>(seq) * x_seq_stride;
    z_bf16 += static_cast<uint64_t>(seq) * x_seq_stride;
    conv_hist += static_cast<uint64_t>(slot) * hist_seq_stride;
    if (conv_snap != nullptr) {
        conv_snap += static_cast<uint64_t>(slot) * conv_snap_seq_stride;
    }
    ab += static_cast<uint64_t>(seq) * seq_ab_stride;
    state += static_cast<uint64_t>(slot) * seq_state_stride;
    if (state_snaps != nullptr) {
        state_snaps += static_cast<uint64_t>(slot) * seq_snap_stride;
    }

    union W90GdnSmem {
        struct {
            __align__(16) uint16_t qk[8u * 256u];
        } conv;
        struct {
            __align__(16) uint16_t y[8u][128u];
        } out;
    };
    __shared__ W90GdnSmem s_io;
    __shared__ __attribute__((aligned(16))) uint16_t s_conv_v[8u * 128u];
    __shared__ __attribute__((aligned(16))) float s_q[8u * 128u];
    __shared__ __attribute__((aligned(16))) float s_k[8u * 128u];
    __shared__ float s_decay_a[8];
    __shared__ float s_beta_a[8];

    // ---- conv phase: waves 0..3 handle q+k (128+128), waves 4..7 handle v (128) ----
    const uint32_t k_dim = n_k_heads * 128u;
    if (tid < 128u) {
        const uint32_t ch_q = kh * 128u + tid;
        const uint32_t ch_k = k_dim + kh * 128u + tid;

        const uint2 wq_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_q * 4u);
        const float wq0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x & 0xFFFFu));
        const float wq1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.x >> 16));
        const float wq2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y & 0xFFFFu));
        const float wq3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wq_pk.y >> 16));
        const float bq = bias[ch_q];

        const uint2 wk_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_k * 4u);
        const float wk0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x & 0xFFFFu));
        const float wk1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.x >> 16));
        const float wk2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y & 0xFFFFu));
        const float wk3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wk_pk.y >> 16));
        const float bk = bias[ch_k];

        uint16_t qh2_r = conv_hist[2u * conv_ch + ch_q];
        uint16_t qh1_r = conv_hist[1u * conv_ch + ch_q];
        uint16_t qh0_r = conv_hist[0u * conv_ch + ch_q];
        uint16_t kh2_r = conv_hist[2u * conv_ch + ch_k];
        uint16_t kh1_r = conv_hist[1u * conv_ch + ch_k];
        uint16_t kh0_r = conv_hist[0u * conv_ch + ch_k];

        #pragma unroll 1
        for (uint32_t t = 0u; t < t_count; ++t) {
            const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
            const uint16_t xq_r = x[xb + ch_q];
            const uint16_t xk_r = x[xb + ch_k];

            const float aq = fmaf(wq0, ferrite_bf16_to_f32(qh2_r),
                             fmaf(wq1, ferrite_bf16_to_f32(qh1_r),
                             fmaf(wq2, ferrite_bf16_to_f32(qh0_r),
                             fmaf(wq3, ferrite_bf16_to_f32(xq_r), bq))));
            const float ak = fmaf(wk0, ferrite_bf16_to_f32(kh2_r),
                             fmaf(wk1, ferrite_bf16_to_f32(kh1_r),
                             fmaf(wk2, ferrite_bf16_to_f32(kh0_r),
                             fmaf(wk3, ferrite_bf16_to_f32(xk_r), bk))));
            s_io.conv.qk[t * 256u + tid] = ferrite_f32_to_bf16(aq / (1.0f + __expf(-aq)));
            s_io.conv.qk[t * 256u + 128u + tid] = ferrite_f32_to_bf16(ak / (1.0f + __expf(-ak)));

            qh2_r = qh1_r; qh1_r = qh0_r; qh0_r = xq_r;
            kh2_r = kh1_r; kh1_r = kh0_r; kh0_r = xk_r;

            if (conv_snap != nullptr && t + 1u < t_count && write_qk) {
                const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
                conv_snap[base + 0u * conv_ch + ch_q] = qh0_r;
                conv_snap[base + 1u * conv_ch + ch_q] = qh1_r;
                conv_snap[base + 2u * conv_ch + ch_q] = qh2_r;
                conv_snap[base + 0u * conv_ch + ch_k] = kh0_r;
                conv_snap[base + 1u * conv_ch + ch_k] = kh1_r;
                conv_snap[base + 2u * conv_ch + ch_k] = kh2_r;
            }
        }

        if (write_qk) {
            conv_hist[0u * conv_ch + ch_q] = qh0_r;
            conv_hist[1u * conv_ch + ch_q] = qh1_r;
            conv_hist[2u * conv_ch + ch_q] = qh2_r;
            conv_hist[0u * conv_ch + ch_k] = kh0_r;
            conv_hist[1u * conv_ch + ch_k] = kh1_r;
            conv_hist[2u * conv_ch + ch_k] = kh2_r;
        }
    } else {
        const uint32_t tv = tid - 128u;
        const uint32_t ch_v = 2u * k_dim + hv * 128u + tv;

        const uint2 wv_pk = *reinterpret_cast<const uint2*>(w_bf16 + ch_v * 4u);
        const float wv0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x & 0xFFFFu));
        const float wv1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.x >> 16));
        const float wv2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y & 0xFFFFu));
        const float wv3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv_pk.y >> 16));
        const float bv = bias[ch_v];

        uint16_t vh2_r = conv_hist[2u * conv_ch + ch_v];
        uint16_t vh1_r = conv_hist[1u * conv_ch + ch_v];
        uint16_t vh0_r = conv_hist[0u * conv_ch + ch_v];

        #pragma unroll 1
        for (uint32_t t = 0u; t < t_count; ++t) {
            const uint64_t xb = static_cast<uint64_t>(t) * x_row_stride;
            const uint16_t xv_r = x[xb + ch_v];
            const float av = fmaf(wv0, ferrite_bf16_to_f32(vh2_r),
                             fmaf(wv1, ferrite_bf16_to_f32(vh1_r),
                             fmaf(wv2, ferrite_bf16_to_f32(vh0_r),
                             fmaf(wv3, ferrite_bf16_to_f32(xv_r), bv))));
            s_conv_v[t * 128u + tv] = ferrite_f32_to_bf16(av / (1.0f + __expf(-av)));

            vh2_r = vh1_r; vh1_r = vh0_r; vh0_r = xv_r;

            if (conv_snap != nullptr && t + 1u < t_count) {
                const uint64_t base = static_cast<uint64_t>(t) * conv_snap_stride_el;
                conv_snap[base + 0u * conv_ch + ch_v] = vh0_r;
                conv_snap[base + 1u * conv_ch + ch_v] = vh1_r;
                conv_snap[base + 2u * conv_ch + ch_v] = vh2_r;
            }
        }

        conv_hist[0u * conv_ch + ch_v] = vh0_r;
        conv_hist[1u * conv_ch + ch_v] = vh1_r;
        conv_hist[2u * conv_ch + ch_v] = vh2_r;
    }

    // ---- recurrent phase: PRECOMP + parallel wave Q/K norm + DPP -------
    if (tid < t_count) {
        const double acoeff = -exp((double)a_log[hv]);
        const double dtb = (double)dt_bias[hv];
        const double a_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + hv];
        const double b_in = (double)ab[static_cast<uint64_t>(tid) * (2u * n_v) + n_v + hv];
        const double xg = a_in + dtb;
        const double sp = (xg > (double)sp_thr) ? xg
                        : (xg > 0.0) ? xg + log1p(exp(-xg))
                                     : log1p(exp(xg));
        const double g = acoeff * sp;
        s_decay_a[tid] = (float)exp(g);
        s_beta_a[tid] = (float)(1.0 / (1.0 + exp(-b_in)));
    }
    __syncthreads();

    for (uint32_t tt = wave; tt < t_count; tt += 8u) {
        const uint32_t tbase = tt * 256u;
        const uint2 qv = *reinterpret_cast<const uint2*>(s_io.conv.qk + tbase + lane * 4u);
        const uint2 kv = *reinterpret_cast<const uint2*>(s_io.conv.qk + tbase + 128u + lane * 4u);
        const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu));
        const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16));
        const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu));
        const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16));
        const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
        const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16));
        const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
        const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16));

        const float sq = ferrite_w64c_dpp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float sk = ferrite_w64c_dpp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float qs = q_scale / sqrtf(sq + l2_eps);
        const float ks = 1.0f / sqrtf(sk + l2_eps);
        const uint32_t d4 = tt * 128u + lane * 4u;
        *reinterpret_cast<float4*>(s_q + d4) = make_float4(q0 * qs, q1 * qs, q2 * qs, q3 * qs);
        *reinterpret_cast<float4*>(s_k + d4) = make_float4(k0 * ks, k1 * ks, k2 * ks, k3 * ks);
    }
    __syncthreads();

    constexpr uint32_t E = 16u;
    const uint32_t e_wave = wave * E;
    const uint64_t state_wave_off = (static_cast<uint64_t>(hv) * 128u + e_wave) * 128u + lane * 4u;
    float* state_wave_ptr = state + state_wave_off;
    const uint32_t src_slot_plus_1 = (slot < 4u) ? ctrl->reserved[slot] : 0u;

    float st0[E], st1[E], st2[E], st3[E];
    if (src_slot_plus_1 > 0u && state_snaps != nullptr) {
        const uint16_t* snap_src_ptr = state_snaps
            + static_cast<uint64_t>(src_slot_plus_1 - 1u) * snap_t_stride_el + state_wave_off;
        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const ferrite_w90_u2v pk = __builtin_nontemporal_load(
                reinterpret_cast<const ferrite_w90_u2v*>(snap_src_ptr + ei * 128u));
            const ferrite_w68a_f4v f4 = ferrite_w90_fp16x4_to_f32x4(pk);
            st0[ei] = f4[0]; st1[ei] = f4[1]; st2[ei] = f4[2]; st3[ei] = f4[3];
        }
    } else {
        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            const ferrite_w68a_f4v s4 = __builtin_nontemporal_load(
                reinterpret_cast<const ferrite_w68a_f4v*>(state_wave_ptr + ei * 128u));
            st0[ei] = s4[0]; st1[ei] = s4[1]; st2[ei] = s4[2]; st3[ei] = s4[3];
        }
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < t_count; ++t) {
        const uint32_t tbase_v = t * 128u;
        const float decay = s_decay_a[t];
        const float beta = s_beta_a[t];
        const float4 qv4 = *reinterpret_cast<const float4*>(s_q + t * 128u + lane * 4u);
        const float4 kv4 = *reinterpret_cast<const float4*>(s_k + t * 128u + lane * 4u);
        const float q0 = qv4.x, q1 = qv4.y, q2 = qv4.z, q3 = qv4.w;
        const float k0 = kv4.x, k1 = kv4.y, k2 = kv4.z, k3 = kv4.w;

        uint16_t* snap_wave_ptr = (state_snaps != nullptr)
            ? (state_snaps + static_cast<uint64_t>(t) * snap_t_stride_el + state_wave_off)
            : nullptr;
        uint16_t my_y = 0u;

        #pragma unroll
        for (uint32_t ei = 0u; ei < E; ++ei) {
            float s0 = st0[ei], s1 = st1[ei], s2 = st2[ei], s3 = st3[ei];

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            const float sk2 = ferrite_w64c_dpp_reduce_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float v_val = ferrite_bf16_to_f32(s_conv_v[tbase_v + e_wave + ei]);
            const float uu = beta * (v_val - sk2);
            s0 = fmaf(uu, k0, s0);
            s1 = fmaf(uu, k1, s1);
            s2 = fmaf(uu, k2, s2);
            s3 = fmaf(uu, k3, s3);
            st0[ei] = s0; st1[ei] = s1; st2[ei] = s2; st3[ei] = s3;

            const float y = ferrite_w64c_dpp_reduce_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
            if (lane == ei) {
                my_y = ferrite_f32_to_bf16(y);
            }
            if (snap_wave_ptr != nullptr && t + 1u < t_count) {
                const uint32_t p0 = ferrite_w90_f32x2_to_fp16x2_clamped(s0, s1);
                const uint32_t p1 = ferrite_w90_f32x2_to_fp16x2_clamped(s2, s3);
                const ferrite_w90_u2v sv = {p0, p1};
                __builtin_nontemporal_store(sv, reinterpret_cast<ferrite_w90_u2v*>(snap_wave_ptr + ei * 128u));
            }
        }
        if (lane < 16u) {
            s_io.out.y[t][e_wave + lane] = my_y;
        }
    }

    #pragma unroll
    for (uint32_t ei = 0u; ei < E; ++ei) {
        const ferrite_w68a_f4v s4 = {st0[ei], st1[ei], st2[ei], st3[ei]};
        __builtin_nontemporal_store(
            s4, reinterpret_cast<ferrite_w68a_f4v*>(state_wave_ptr + ei * 128u));
    }
    __syncthreads();

    // ---- fused norm + SiLU(z) gate + FWHT-128 + quant_i8 epilogue --------
    for (uint32_t t = wave; t < t_count; t += 8u) {
        const uint2 rv = *reinterpret_cast<const uint2*>(&s_io.out.y[t][lane * 4u]);
        const uint64_t z_base = static_cast<uint64_t>(t) * x_row_stride + hv * 128u + lane * 4u;
        const uint2 zv = *reinterpret_cast<const uint2*>(z_bf16 + z_base);
        const float4 wv = *reinterpret_cast<const float4*>(norm_w + lane * 4u);

        float r0 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x & 0xFFFFu));
        float r1 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.x >> 16));
        float r2 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y & 0xFFFFu));
        float r3 = ferrite_bf16_to_f32(static_cast<uint16_t>(rv.y >> 16));

        const float z0 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x & 0xFFFFu));
        const float z1 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.x >> 16));
        const float z2 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y & 0xFFFFu));
        const float z3 = ferrite_bf16_to_f32(static_cast<uint16_t>(zv.y >> 16));

        float ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
        ss = ferrite_w63c_gdn_reduce_sum(ss);
        const float sc = 1.0f / sqrtf(ss / 128.0f + n_eps);

        r0 = r0 * sc * wv.x * ferrite_act_f32(z0, act_sigmoid);
        r1 = r1 * sc * wv.y * ferrite_act_f32(z1, act_sigmoid);
        r2 = r2 * sc * wv.z * ferrite_act_f32(z2, act_sigmoid);
        r3 = r3 * sc * wv.w * ferrite_act_f32(z3, act_sigmoid);

        r0 = ferrite_w63c_bf16_round_f32(r0);
        r1 = ferrite_w63c_bf16_round_f32(r1);
        r2 = ferrite_w63c_bf16_round_f32(r2);
        r3 = ferrite_w63c_bf16_round_f32(r3);

        ferrite_w63c_gdn_fwht128(r0, r1, r2, r3);
        const float amax = ferrite_w63c_gdn_reduce_max(
            fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
        const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / scale;
        const int32_t q0 = __float2int_rn(fminf(fmaxf(r0 * inv, -127.0f), 127.0f));
        const int32_t q1 = __float2int_rn(fminf(fmaxf(r1 * inv, -127.0f), 127.0f));
        const int32_t q2 = __float2int_rn(fminf(fmaxf(r2 * inv, -127.0f), 127.0f));
        const int32_t q3 = __float2int_rn(fminf(fmaxf(r3 * inv, -127.0f), 127.0f));
        const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        const uint64_t tok = static_cast<uint64_t>(seq) * seq_tok_stride + t;
        const uint64_t oi8 = tok * out_i8_row_stride + hv * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(out_i8 + oi8) = packed;
        if (lane == 0u) {
            out_scales[tok * out_scales_row_stride + hv] = scale;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_gdn_spec_restore_state_fp16snap(
    const uint16_t* __restrict__ state_snaps, // [C][block_len-1][n_gdn][state_el] fp16 (__half)
    float* __restrict__ state_all,            // [n_gdn][carved_ns][state_el] f32
    const uint32_t* __restrict__ ctrl_n,      // n_commits[seq] (device ctrl slot)
    uint64_t state_el,                        // elements per state slot
    uint64_t seq_region_el,                   // elements per seq snapshot region
    uint64_t carved_ns,                       // seq slots per layer in state_all
    uint32_t n_gdn,
    uint32_t block_len                        // verify block length (DF_BLOCK)
) {
    const uint32_t seq = blockIdx.z;
    const uint32_t n = ctrl_n[seq];
    if (n == 0u || n >= block_len) return;
    const uint64_t slot = static_cast<uint64_t>(n - 1u) * n_gdn + blockIdx.x;
    const ferrite_w90_u2v* __restrict__ src = reinterpret_cast<const ferrite_w90_u2v*>(
        state_snaps + static_cast<uint64_t>(seq) * seq_region_el + slot * state_el);
    ferrite_w68a_f4v* __restrict__ dst = reinterpret_cast<ferrite_w68a_f4v*>(
        state_all + (static_cast<uint64_t>(blockIdx.x) * carved_ns + seq) * state_el);
    const uint64_t total_vec = state_el >> 2;
    const uint64_t chunk = (total_vec + gridDim.y - 1u) / gridDim.y;
    const uint64_t v_beg = static_cast<uint64_t>(ferrite_block_y()) * chunk;
    const uint64_t v_end = (v_beg + chunk < total_vec) ? (v_beg + chunk) : total_vec;
    uint64_t v = v_beg + threadIdx.x;
    for (; v + 3u * 256u < v_end; v += 4u * 256u) {
        const ferrite_w90_u2v p0 = __builtin_nontemporal_load(src + v);
        const ferrite_w90_u2v p1 = __builtin_nontemporal_load(src + v + 256u);
        const ferrite_w90_u2v p2 = __builtin_nontemporal_load(src + v + 512u);
        const ferrite_w90_u2v p3 = __builtin_nontemporal_load(src + v + 768u);
        __builtin_nontemporal_store(ferrite_w90_fp16x4_to_f32x4(p0), dst + v);
        __builtin_nontemporal_store(ferrite_w90_fp16x4_to_f32x4(p1), dst + v + 256u);
        __builtin_nontemporal_store(ferrite_w90_fp16x4_to_f32x4(p2), dst + v + 512u);
        __builtin_nontemporal_store(ferrite_w90_fp16x4_to_f32x4(p3), dst + v + 768u);
    }
    for (; v < v_end; v += 256u) {
        __builtin_nontemporal_store(
            ferrite_w90_fp16x4_to_f32x4(__builtin_nontemporal_load(src + v)), dst + v);
    }
}

// ============================================================================
// Wave 97 — Slot-mapped PLE speculative rollback restore.
// Grid: (1, 32, C) (or any (gx, gy, C)), Block: 256.
// Maps active batch_idx = blockIdx.z -> physical persistent slot via
// ctrl->flags (`FERRITE_CTRL_FLAG_SLOT_MAP`), then reconstructs the 9-row
// live PLE history `ple_hist[slot]` from `ple_pre[slot]` and packed
// `ple_gvn[batch_idx]` using the exact formula of `ferrite_w58_spec_restore_ple`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_w97_spec_restore_ple_slots(
    const uint16_t* __restrict__ ple_pre,      // [carved_ns, 9, PLE_HN] pre-step history
    const uint16_t* __restrict__ ple_gvn,      // [C, block_len, PLE_HN] packed active activations
    uint16_t* __restrict__ ple_hist,           // [carved_ns, 9, PLE_HN] live history
    const uint32_t* __restrict__ ctrl_n,       // [carved_ns] n_commits indexed by physical slot
    const StepControlSlot* __restrict__ ctrl,  // slot map in ctrl->flags
    uint64_t ple_hn,                           // 8192
    uint64_t pre_seq_el,                       // 9 * PLE_HN
    uint64_t gvn_seq_el,                       // block_len * PLE_HN
    uint32_t block_len
) {
    const uint32_t batch_idx = blockIdx.z;
    const uint32_t slot = ferrite_ctrl_slot_id(ctrl, batch_idx);
    const uint32_t n = ctrl_n[slot];
    if (n == 0u || n >= block_len) return;

    const uint16_t* __restrict__ pre_s  = ple_pre  + static_cast<uint64_t>(slot)      * pre_seq_el;
    const uint16_t* __restrict__ gvn_s  = ple_gvn  + static_cast<uint64_t>(batch_idx) * gvn_seq_el;
    uint16_t* __restrict__       hist_s = ple_hist + static_cast<uint64_t>(slot)      * pre_seq_el;

    const uint64_t ch_stride = static_cast<uint64_t>(gridDim.y) * 256u;
    for (uint64_t ch = static_cast<uint64_t>(ferrite_block_y()) * 256u + threadIdx.x;
         ch < ple_hn;
         ch += ch_stride)
    {
        for (uint32_t row = blockIdx.x; row < 9u; row += gridDim.x) {
            const uint32_t k = n + row;
            const uint16_t val = (k < 9u)
                ? pre_s[static_cast<uint64_t>(k) * ple_hn + ch]
                : gvn_s[static_cast<uint64_t>(k - 9u) * ple_hn + ch];
            hist_s[static_cast<uint64_t>(row) * ple_hn + ch] = val;
        }
    }
}
