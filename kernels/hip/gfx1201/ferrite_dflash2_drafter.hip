#include "ferrite_common.h"
#include <hip/hip_fp16.h>

// Wave 78A — hybrid drafter RoPE: positions below kDfRopePos read the
// runner-built [DF_ROPE_POS, 64] f32 table (bit-exact); positions at or
// above it compute cosf/sinf on the fly from the container's
// draft.rope_theta, so absolute drafter positions reach the full
// 655,360-token context instead of failing `PositionOutOfRange`. The
// constants mirror dflash2_runner.rs (DF_ROPE_POS / DF_ROPE_THETA /
// DF_HEAD = 128) and its table builder verbatim.
constexpr uint32_t kDfRopePos = 16384;
constexpr float kDfRopeTheta = 1.0e7f; // draft.rope_theta
// Wave 79C — FAST on-the-fly frequency: theta^(-2i/128) == exp2f(i * step)
// with step = -log2(kDfRopeTheta)/64 precomputed as an f32 constant (theta is
// a compile-time constant here). powf costs ~30-50 cycles on RDNA4; exp2f is
// one VOP instruction. The exp2f form differs from the powf form by <= 1 ulp
// relative (CPU gate `rope_exp2_freq_matches_powf_within_1e6` asserts <= 1e-6);
// the on-the-fly branch is only reached above the table bound, and every value
// passes the bf16 store seam downstream.
constexpr float kDfRopeFreqStep = -0.36333587765693665f; // -log2(1e7)/64, f32
__device__ __forceinline__ float ferrite_df_rope_freq(uint32_t i) {
    return exp2f(static_cast<float>(i) * kDfRopeFreqStep);
}

// Wave 74B: register-only gfx1201 DPP butterfly helpers (zero LDS ds_bpermute).
__device__ __forceinline__ float ferrite_df_xor1_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_df_xor2_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_df_xor4_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654u, 0xBA98FEDCu, false, false));
}
__device__ __forceinline__ float ferrite_df_xor8_f(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xFu, 0xFu, false));
}
__device__ __forceinline__ float ferrite_df_xor16_f(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}
__device__ __forceinline__ uint32_t ferrite_df_xor16_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(0, static_cast<int>(v), 0x76543210u, 0xFEDCBA98u, false, false));
}
template <uint32_t D>
__device__ __forceinline__ float ferrite_df_xor_f(float v) {
    if constexpr (D == 1u) return ferrite_df_xor1_f(v);
    else if constexpr (D == 2u) return ferrite_df_xor2_f(v);
    else if constexpr (D == 4u) return ferrite_df_xor4_f(v);
    else if constexpr (D == 8u) return ferrite_df_xor8_f(v);
    else if constexpr (D == 16u) return ferrite_df_xor16_f(v);
    else return __shfl_xor(v, static_cast<int>(D), 32);
}
template <uint32_t D>
__device__ __forceinline__ int32_t ferrite_df_xor_i32(int32_t v) {
    if constexpr (D == 1u) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xFu, 0xFu, false);
    else if constexpr (D == 2u) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xFu, 0xFu, false);
    else if constexpr (D == 4u) return __builtin_amdgcn_permlane16(0, v, 0x32107654u, 0xBA98FEDCu, false, false);
    else if constexpr (D == 8u) return __builtin_amdgcn_mov_dpp(v, 0x128, 0xFu, 0xFu, false);
    else if constexpr (D == 16u) return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xFEDCBA98u, false, false);
    else return __shfl_xor(v, static_cast<int>(D), 32);
}
__device__ __forceinline__ float ferrite_df_reduce_sum_dpp(float v) {
    v += ferrite_df_xor16_f(v);
    v += ferrite_df_xor8_f(v);
    v += ferrite_df_xor4_f(v);
    v += ferrite_df_xor2_f(v);
    v += ferrite_df_xor1_f(v);
    return v;
}
__device__ __forceinline__ float ferrite_df_reduce_max_dpp(float v) {
    v = fmaxf(v, ferrite_df_xor16_f(v));
    v = fmaxf(v, ferrite_df_xor8_f(v));
    v = fmaxf(v, ferrite_df_xor4_f(v));
    v = fmaxf(v, ferrite_df_xor2_f(v));
    v = fmaxf(v, ferrite_df_xor1_f(v));
    return v;
}
__device__ __forceinline__ void ferrite_df_fwht128_dpp(float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    {
        const float s = (lane & 1u) ? -1.0f : 1.0f;
        float p0 = ferrite_df_xor1_f(v0), p1 = ferrite_df_xor1_f(v1);
        float p2 = ferrite_df_xor1_f(v2), p3 = ferrite_df_xor1_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 2u) ? -1.0f : 1.0f;
        float p0 = ferrite_df_xor2_f(v0), p1 = ferrite_df_xor2_f(v1);
        float p2 = ferrite_df_xor2_f(v2), p3 = ferrite_df_xor2_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 4u) ? -1.0f : 1.0f;
        float p0 = ferrite_df_xor4_f(v0), p1 = ferrite_df_xor4_f(v1);
        float p2 = ferrite_df_xor4_f(v2), p3 = ferrite_df_xor4_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 8u) ? -1.0f : 1.0f;
        float p0 = ferrite_df_xor8_f(v0), p1 = ferrite_df_xor8_f(v1);
        float p2 = ferrite_df_xor8_f(v2), p3 = ferrite_df_xor8_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
    {
        const float s = (lane & 16u) ? -1.0f : 1.0f;
        float p0 = ferrite_df_xor16_f(v0), p1 = ferrite_df_xor16_f(v1);
        float p2 = ferrite_df_xor16_f(v2), p3 = ferrite_df_xor16_f(v3);
        v0 = p0 + s * v0; v1 = p1 + s * v1; v2 = p2 + s * v2; v3 = p3 + s * v3;
    }
}

// Wave 25A — zero-spill DFlash2 5-layer block-drafter primitives for gfx1201.
//
// Live container census (qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad, read-only
// audit 2026-12-16): the DFlash2 drafter is 5 layers (dflash.blk.0..4,
// container layers 40..44), hidden 2048, 16 query heads / 2 KV heads (GQA 8),
// head_dim 128, FFN width 6144, query block 8 (1 anchor + 7 drafted
// positions), sliding window 2048, causal (draft.is_causal = 1), NeoX RoPE
// theta 1e7, rms eps 1e-6, taps from trunk layers 19/23/27/31/35, and the
// draft head is AffineU2F16: 2-bit codes (4 per byte, lowest-first), one f16
// scale and one u8 zero per (row, 128-column group), decoding as
//     w[row, k] = (code_u2[row, k] - zero_u8[row, k/128]) * scale_f16[row, k/128]
// (abi/rad_plugin.h rad_load_bits bit order; libquant/lq_grid.cpp asym grid
// "(code - zero) * scale"; ferrite_gemm_w2a8_nt.hip "w ~= sc*(q - zp)").
//
// These five kernels cover the DFlash2-specific primitives the existing
// gfx1201 set does not provide (the trunk qknorm kernel is head_dim 256 with
// partial NeoX RoPE and paged i8 KV; the LM head kernels read i8/w4nl codes,
// not AffineU2F16 u2). The dense projections (fc, attn_q/k/v/output, FFN)
// reuse the existing affine-i8 trunk GEMMs; the coupled verify + rejection
// sampler live in ferrite_dflash2.hip.
//
// Every kernel: 0 B private segment, 0 VGPR/SGPR spills (ferrite-hsaco-gate),
// <= 64 VGPRs, bf16 in/out rows with f32 math, exact reference semantics from
// reference libref (rmsnorm `(w + wadd)` gain, NeoX rope, online-softmax
// attention, silu_mul, per-workgroup partial argmax).

// ---------------------------------------------------------------- rmsnorm
// y[r, i] = bf16( x[r, i] * (1 / sqrt(mean(x[r]^2) + eps)) * (w[i] + wadd) )
// over [n_rows, hidden] bf16 rows — ref_elementwise.cpp rms_rows with dtype
// bf16. One block per row, 256 threads, 8 contiguous elements per thread;
// the row is streamed twice (sum pass, then scale+store pass) so no row
// values need to live across the barrier.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_rmsnorm_bf16(
    const uint16_t* __restrict__ x,   // [n_rows, hidden] bf16
    const uint16_t* __restrict__ w,   // [hidden] bf16 gain
    uint16_t* __restrict__ out,       // [n_rows, hidden] bf16
    float eps,
    float wadd,
    uint32_t hidden
) {
    __shared__ float s_ss[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t n_waves = blockDim.x >> 5;
    const uint32_t stride = blockDim.x * 8u;
    const uint32_t k_skip = hidden >> 16u;
    hidden &= 0xFFFFu;
    const uint32_t out_row = blockIdx.x;
    const uint32_t in_row = (k_skip != 0u)
        ? ((out_row / k_skip) * (k_skip + 1u) + 1u + (out_row % k_skip))
        : out_row;
    const uint64_t row_in = static_cast<uint64_t>(in_row) * hidden;
    const uint64_t row_out = static_cast<uint64_t>(out_row) * hidden;

    float ss = 0.0f;
    for (uint32_t base = tid * 8u; base < hidden; base += stride) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + row_in + base);
        float f0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float f1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float f2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float f3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        float f4 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
        float f5 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
        float f6 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
        float f7 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));
        // Ascending left-to-right squares (the reference order within a thread).
        ss += f0 * f0; ss += f1 * f1; ss += f2 * f2; ss += f3 * f3;
        ss += f4 * f4; ss += f5 * f5; ss += f6 * f6; ss += f7 * f7;
    }
    ss = ferrite_df_reduce_sum_dpp(ss);
    if (lane == 0u) s_ss[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0; i < n_waves; ++i) tot += s_ss[i];
    const float inv = 1.0f / sqrtf(tot / static_cast<float>(hidden) + eps);

    for (uint32_t base = tid * 8u; base < hidden; base += stride) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + row_in + base);
        const uint4 wv = *reinterpret_cast<const uint4*>(w + base);
        uint4 o;
        float f, g;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) + wadd;
        o.x = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) + wadd;
        o.x |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) + wadd;
        o.y = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) + wadd;
        o.y |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) + wadd;
        o.z = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)) + wadd;
        o.z |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) + wadd;
        o.w = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)) + wadd;
        o.w |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        *reinterpret_cast<uint4*>(out + row_out + base) = o;
    }
}

// ------------------------------------------------- q/k norm + NeoX rope + window store
// Per (token row, head): RMSNorm over head_dim 128 with the (w + wadd) gain,
// bf16 round (the reference norm seam), full NeoX RoPE over 64 pairs from the
// host-built cos/sin table at the token's position, bf16 round, then:
//   blockIdx.y <  n_q          -> q_out[tok, head]
//   n_q <= y < n_q + n_kv      -> win_k[slot % window, head - n_q]
//   y >= n_q + n_kv            -> win_v[slot % window, head - n_q - n_kv]
// (v is stored raw: the reference qkv_norm_rope_kv_store runs with v_norm 0.)
// One Wave32 per head row: lane l owns dims [4l, 4l+4); NeoX partner dim
// d +/- 64 lives in lane l ^ 16 at the same element slot.
extern "C" __global__ __launch_bounds__(32)
void ferrite_dflash_qknorm_rope_h128(
    const uint16_t* __restrict__ q,      // [T, n_q * 128] bf16
    const uint16_t* __restrict__ k,      // [T, n_kv * 128] bf16
    const uint16_t* __restrict__ v,      // [T, n_kv * 128] bf16
    const uint16_t* __restrict__ qn_w,   // [128] bf16
    const uint16_t* __restrict__ kn_w,   // [128] bf16
    const float* __restrict__ cos_tab,   // [n_pos, 64] f32
    const float* __restrict__ sin_tab,   // [n_pos, 64] f32
    const uint32_t* __restrict__ pos,    // [T] rope positions
    const uint32_t* __restrict__ slot,   // [T] window slots
    uint16_t* __restrict__ q_out,        // [T, n_q * 128] bf16
    uint16_t* __restrict__ win_k,        // [window, n_kv * 128] bf16
    uint16_t* __restrict__ win_v,        // [window, n_kv * 128] bf16
    float eps,
    float wadd,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t window,
    // Wave 54B: row strides of the k / v input planes IN 128-ELEMENT HEAD
    // UNITS (the addressing scales by 128 after the row offset); 0 selects
    // the historical n_kv row layout. The batched context ingest passes
    // DF_LAYERS * n_kv after its packed attn_k/attn_v GEMM (one launch per
    // plane instead of 2 * DF_LAYERS), where layer l's columns sit at row
    // offset l * n_kv * 128 (base pointer pre-offset by the caller).
    // Bit-exact: only the row addressing changes.
    uint32_t k_row,
    uint32_t v_row
) {
    const uint32_t tok = blockIdx.x;
    uint32_t h = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0 = lane * 4u;
    if (k_row == 0xFFFFFFFFu) {
        // Wave 70C: 5-layer packed context ingest (win_k carries ing_desc).
        const uint32_t per_layer = n_q + 2u * n_kv;
        const uint32_t l = h / per_layer;
        h = h - l * per_layer;
        const uint64_t* ld = reinterpret_cast<const uint64_t*>(win_k) + l * 8u;
        k = reinterpret_cast<const uint16_t*>(ld[7]);
        v = k + 2048u;
        kn_w = reinterpret_cast<const uint16_t*>(ld[4]);
        win_k = reinterpret_cast<uint16_t*>(ld[5]);
        win_v = reinterpret_cast<uint16_t*>(ld[6]);
        k_row = 0u;
    } else if (k_row == 0xFFFFFFFEu) {
        // Batched C=2..4 single-launch across blockIdx.z (win_k carries bs.slot_desc,
        // v_row carries (layer_idx << 16) | slot_key_4bit_nibbles).
        const uint32_t bi = blockIdx.z;
        const uint32_t block_len = gridDim.x;
        const uint32_t s = (v_row >> (bi * 4u)) & 0xFu;
        const uint32_t lay = (v_row >> 16u) & 0xFu;
        const uint64_t* sd = reinterpret_cast<const uint64_t*>(win_k) + static_cast<uint64_t>(s) * 16u;
        const uint64_t q_off = static_cast<uint64_t>(bi) * block_len * n_q * 128u;
        const uint64_t kv_off = static_cast<uint64_t>(bi) * block_len * n_kv * 128u;
        q += q_off;
        q_out += q_off;
        k += kv_off;
        v += kv_off;
        pos = reinterpret_cast<const uint32_t*>(sd[0]);
        slot = reinterpret_cast<const uint32_t*>(sd[1]);
        win_k = reinterpret_cast<uint16_t*>(sd[5u + lay]);
        win_v = reinterpret_cast<uint16_t*>(sd[10u + lay]);
        k_row = 0u;
        v_row = 0u;
    }
    const uint32_t kstride = k_row ? k_row : n_kv;
    const uint32_t vstride = v_row ? v_row : n_kv;

    if (h >= n_q + n_kv) {
        // v copy row (no norm, no rope).
        const uint32_t vh = h - n_q - n_kv;
        const uint64_t src = (static_cast<uint64_t>(tok) * vstride + vh) * 128u + d0;
        const uint64_t dst = (static_cast<uint64_t>(slot[tok] % window) * n_kv + vh) * 128u + d0;
        *reinterpret_cast<uint2*>(win_v + dst) = *reinterpret_cast<const uint2*>(v + src);
        return;
    }

    const bool is_q = h < n_q;
    const uint32_t head = is_q ? h : h - n_q;
    const uint16_t* src = is_q
        ? q + (static_cast<uint64_t>(tok) * n_q + head) * 128u
        : k + (static_cast<uint64_t>(tok) * kstride + head) * 128u;
    const uint16_t* w = is_q ? qn_w : kn_w;

    // RMSNorm over the 128-dim head row.
    const uint2 xv = *reinterpret_cast<const uint2*>(src + d0);
    float x0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
    float x1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
    float x2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
    float x3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss = ferrite_df_reduce_sum_dpp(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + eps);
    const uint2 wv = *reinterpret_cast<const uint2*>(w + d0);
    // Normed rows round through bf16 before the rope (the reference seam).
    const uint16_t r0 = ferrite_f32_to_bf16(x0 * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) + wadd));
    const uint16_t r1 = ferrite_f32_to_bf16(x1 * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) + wadd));
    const uint16_t r2 = ferrite_f32_to_bf16(x2 * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) + wadd));
    const uint16_t r3 = ferrite_f32_to_bf16(x3 * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) + wadd));
    const float n0 = ferrite_bf16_to_f32(r0);
    const float n1 = ferrite_bf16_to_f32(r1);
    const float n2 = ferrite_bf16_to_f32(r2);
    const float n3 = ferrite_bf16_to_f32(r3);

    // Full NeoX rope: partner dim d +/- 64 sits in lane l ^ 16, same slot.
    // Wave 78A hybrid: table row below the bound, on-the-fly above it.
    const uint32_t p = pos[tok];
    const uint32_t ci = (lane < 16u) ? d0 : d0 - 64u;
    float4 cv, sv;
    if (p < kDfRopePos) {
        cv = *reinterpret_cast<const float4*>(&cos_tab[static_cast<uint64_t>(p) * 64u + ci]);
        sv = *reinterpret_cast<const float4*>(&sin_tab[static_cast<uint64_t>(p) * 64u + ci]);
    } else {
        // Wave 79C: exp2f frequency form + sincosf (one range reduction per
        // angle instead of two).
        const float pf = static_cast<float>(p);
        sincosf(pf * ferrite_df_rope_freq(ci + 0u), &sv.x, &cv.x);
        sincosf(pf * ferrite_df_rope_freq(ci + 1u), &sv.y, &cv.y);
        sincosf(pf * ferrite_df_rope_freq(ci + 2u), &sv.z, &cv.z);
        sincosf(pf * ferrite_df_rope_freq(ci + 3u), &sv.w, &cv.w);
    }
    const float q0 = ferrite_df_xor16_f(n0);
    const float q1 = ferrite_df_xor16_f(n1);
    const float q2 = ferrite_df_xor16_f(n2);
    const float q3 = ferrite_df_xor16_f(n3);
    float o0, o1, o2, o3;
    if (lane < 16u) {
        o0 = n0 * cv.x - q0 * sv.x;
        o1 = n1 * cv.y - q1 * sv.y;
        o2 = n2 * cv.z - q2 * sv.z;
        o3 = n3 * cv.w - q3 * sv.w;
    } else {
        o0 = n0 * cv.x + q0 * sv.x;
        o1 = n1 * cv.y + q1 * sv.y;
        o2 = n2 * cv.z + q2 * sv.z;
        o3 = n3 * cv.w + q3 * sv.w;
    }
    uint2 outv;
    outv.x = static_cast<uint32_t>(ferrite_f32_to_bf16(o0))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o1)) << 16);
    outv.y = static_cast<uint32_t>(ferrite_f32_to_bf16(o2))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o3)) << 16);
    if (is_q) {
        *reinterpret_cast<uint2*>(q_out + (static_cast<uint64_t>(tok) * n_q + head) * 128u + d0) = outv;
    } else {
        const uint64_t dst = (static_cast<uint64_t>(slot[tok] % window) * n_kv + head) * 128u + d0;
        *reinterpret_cast<uint2*>(win_k + dst) = outv;
    }
}

// ------------------------------------------------- draft-block attention
// Query row i of the draft block attends causally over the concatenated key
// space [context keys 0..n_ctx) ++ [draft keys n_ctx..n_ctx + i] (windowed
// context K/V and the block's own K/V are one contiguous bf16 plane, exactly
// what ferrite_dflash_qknorm_rope_h128 leaves in win_k / win_v plus the appended
// draft rows). GQA: query head h reads KV head h / (n_q / n_kv). Online
// softmax in f32; one Wave32 per (query head, block row); output bf16.
extern "C" __global__ __launch_bounds__(32)
void ferrite_dflash_cross_self_attn_h128(
    const uint16_t* __restrict__ q,     // [n_block, n_q, 128] bf16 (normed + roped)
    const uint16_t* __restrict__ kc,    // [n_ctx + n_block, n_kv, 128] bf16 (roped)
    const uint16_t* __restrict__ vc,    // [n_ctx + n_block, n_kv, 128] bf16
    uint16_t* __restrict__ out,         // [n_block, n_q, 128] bf16
    float scale,
    const uint32_t* n_ctx_p,            // Wave 42B: device-read live context rows
                                        // (hipGraph replay reads the updated
                                        // value; the ABI was a baked scalar)
    uint32_t n_block,
    uint32_t n_q,
    uint32_t n_kv
) {
    const uint32_t n_ctx = *n_ctx_p;
    const uint32_t h = blockIdx.x;
    const uint32_t i = ferrite_block_y();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0 = lane * 4u;
    const uint32_t gqa = n_q / n_kv;
    const uint32_t kh = h / gqa;
    const bool ring_mode = (n_block & 0x40000000u) != 0u;
    const uint32_t ring_start = ring_mode ? n_ctx_p[2] : 0u;
    auto phys_kv_row = [&](uint32_t row) -> uint32_t {
        if (!ring_mode) return row;
        return (row < n_ctx) ? ((ring_start + row) & 2047u) : (2048u + (row - n_ctx));
    };

    const uint2 qv = *reinterpret_cast<const uint2*>(
        q + (static_cast<uint64_t>(i) * n_q + h) * 128u + d0);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)) * scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)) * scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)) * scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)) * scale;

    float m = -1e30f;
    float lsum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t n_keys = n_ctx + i + 1u;
    const uint64_t kstride = static_cast<uint64_t>(n_kv) * 128u;
    const uint64_t kbase0 = static_cast<uint64_t>(kh) * 128u + d0;

    // Wave 69C PROMOTED: 4-key preloaded MLP loop (k0..3 + v0..3 batched, exact
    // 1-key sequential online-softmax update -> 100% bit-identical to 1-key).
    uint32_t j = 0u;
    for (; j + 3u < n_keys; j += 4u) {
        const uint64_t kb0 = static_cast<uint64_t>(phys_kv_row(j + 0u)) * kstride + kbase0;
        const uint64_t kb1 = static_cast<uint64_t>(phys_kv_row(j + 1u)) * kstride + kbase0;
        const uint64_t kb2 = static_cast<uint64_t>(phys_kv_row(j + 2u)) * kstride + kbase0;
        const uint64_t kb3 = static_cast<uint64_t>(phys_kv_row(j + 3u)) * kstride + kbase0;
        const uint2 k0 = *reinterpret_cast<const uint2*>(kc + kb0);
        const uint2 k1 = *reinterpret_cast<const uint2*>(kc + kb1);
        const uint2 k2 = *reinterpret_cast<const uint2*>(kc + kb2);
        const uint2 k3 = *reinterpret_cast<const uint2*>(kc + kb3);
        auto dot4 = [&](uint2 kv_) -> float {
            float dot = q0 * ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x & 0xFFFFu));
            dot = fmaf(q1, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x >> 16)), dot);
            dot = fmaf(q2, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y & 0xFFFFu)), dot);
            dot = fmaf(q3, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y >> 16)), dot);
            return ferrite_df_reduce_sum_dpp(dot);
        };
        const float d_0 = dot4(k0);
        const float d_1 = dot4(k1);
        const float d_2 = dot4(k2);
        const float d_3 = dot4(k3);
        const uint2 v0 = *reinterpret_cast<const uint2*>(vc + kb0);
        const uint2 v1 = *reinterpret_cast<const uint2*>(vc + kb1);
        const uint2 v2 = *reinterpret_cast<const uint2*>(vc + kb2);
        const uint2 v3 = *reinterpret_cast<const uint2*>(vc + kb3);
        auto step_v = [&](float dot, uint2 vv) {
            const float m_new = fmaxf(m, dot);
            const float alpha = expf(m - m_new);
            const float prob = expf(dot - m_new);
            lsum = lsum * alpha + prob;
            o0 = o0 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x & 0xFFFFu));
            o1 = o1 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
            o2 = o2 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y & 0xFFFFu));
            o3 = o3 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
            m = m_new;
        };
        step_v(d_0, v0);
        step_v(d_1, v1);
        step_v(d_2, v2);
        step_v(d_3, v3);
    }
    for (; j < n_keys; ++j) {
        const uint64_t kb = static_cast<uint64_t>(phys_kv_row(j)) * kstride + kbase0;
        const uint2 kv_ = *reinterpret_cast<const uint2*>(kc + kb);
        float dot = q0 * ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x & 0xFFFFu));
        dot = fmaf(q1, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x >> 16)), dot);
        dot = fmaf(q2, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y & 0xFFFFu)), dot);
        dot = fmaf(q3, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y >> 16)), dot);
        dot = ferrite_df_reduce_sum_dpp(dot);

        const float m_new = fmaxf(m, dot);
        const float alpha = expf(m - m_new);
        const float prob = expf(dot - m_new);
        lsum = lsum * alpha + prob;

        const uint2 vv = *reinterpret_cast<const uint2*>(vc + kb);
        o0 = o0 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x & 0xFFFFu));
        o1 = o1 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
        o2 = o2 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y & 0xFFFFu));
        o3 = o3 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
        m = m_new;
    }
    const float inv_l = 1.0f / lsum;
    uint2 outv;
    outv.x = static_cast<uint32_t>(ferrite_f32_to_bf16(o0 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o1 * inv_l)) << 16);
    outv.y = static_cast<uint32_t>(ferrite_f32_to_bf16(o2 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o3 * inv_l)) << 16);
    if ((n_block & 0x80000000u) != 0u) {
        // Wave 70C: fused FWHT-128 + symmetric i8 quant (bit-identical to
        // ferrite_dflash_fwht_quant_i8; out carries [ai8, as_]).
        const uint64_t* qd = reinterpret_cast<const uint64_t*>(out);
        int8_t* qi8 = reinterpret_cast<int8_t*>(qd[0]);
        float* qs = reinterpret_cast<float*>(qd[1]);
        float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x & 0xFFFFu));
        float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x >> 16));
        float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y & 0xFFFFu));
        float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y >> 16));
        ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
        const float amax = ferrite_df_reduce_max_dpp(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint64_t qoff = (static_cast<uint64_t>(i) * n_q + h) * 128u + d0;
        const uint32_t q0 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
        const uint32_t q1 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
        const uint32_t q2 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
        const uint32_t q3 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
        *reinterpret_cast<uint32_t*>(qi8 + qoff) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        if (lane == 0u) qs[static_cast<uint64_t>(i) * n_q + h] = amax_safe / 127.0f;
        return;
    }
    *reinterpret_cast<uint2*>(out + (static_cast<uint64_t>(i) * n_q + h) * 128u + d0) = outv;
}

// Wave 87 — GQA-8 shared-KV double-buffered LDS cross+self attention.
// Grid: (n_kv, n_block_rows, 1) — for DFlash2 (2, 8, 1) = 16 CTAs.
// Block: 256 (8 Wave32 warps = 8 Q heads per KV head `kh = blockIdx.x`, token `i = blockIdx.y`).
// Loads each K/V tile (TILE_KV = 16 rows) ONCE cooperatively via coalesced 128-bit
// loads (1 uint4 per thread) into double-buffered LDS (16 KiB total), eliminating
// 8x redundant KV reads across the 8 Q heads sharing each KV head.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w87_dflash_cross_self_attn_gqa8_h128(
    const uint16_t* __restrict__ q,     // [n_block, n_q, 128] bf16 (normed + roped)
    const uint16_t* __restrict__ kc,    // [n_ctx + n_block, n_kv, 128] bf16 (roped)
    const uint16_t* __restrict__ vc,    // [n_ctx + n_block, n_kv, 128] bf16
    uint16_t* __restrict__ out,         // [n_block, n_q, 128] bf16 (or [ai8, as_] desc if bit31)
    float scale,
    const uint32_t* n_ctx_p,            // device-read live context rows
    uint32_t n_block,
    uint32_t n_q,
    uint32_t n_kv
) {
    constexpr uint32_t TILE_KV = 16u;
    __shared__ __align__(16) uint16_t sK[2][TILE_KV][128];
    __shared__ __align__(16) uint16_t sV[2][TILE_KV][128];

    const uint32_t n_ctx = *n_ctx_p;
    const uint32_t kh = blockIdx.x;
    const uint32_t i = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;
    const uint32_t gqa = n_q / n_kv;
    const uint32_t h = kh * gqa + wave;
    const bool active_q = (wave < gqa) && (h < n_q);
    const bool ring_mode = (n_block & 0x40000000u) != 0u;
    const uint32_t ring_start = ring_mode ? n_ctx_p[2] : 0u;
    auto phys_kv_row = [&](uint32_t row) -> uint32_t {
        if (!ring_mode) return row;
        return (row < n_ctx) ? ((ring_start + row) & 2047u) : (2048u + (row - n_ctx));
    };

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_q) {
        const uint2 qv = *reinterpret_cast<const uint2*>(
            q + (static_cast<uint64_t>(i) * n_q + h) * 128u + d0);
        q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)) * scale;
        q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)) * scale;
        q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)) * scale;
        q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)) * scale;
    }

    float m = -1e30f;
    float lsum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t n_keys = n_ctx + i + 1u;
    const uint64_t kstride = static_cast<uint64_t>(n_kv) * 128u;
    const uint64_t kh_off = static_cast<uint64_t>(kh) * 128u;
    const uint32_t load_r = tid >> 4u;
    const uint32_t load_c = (tid & 15u) * 8u;

    uint32_t buf = 0u;
    if (load_r < n_keys) {
        const uint64_t g_off = static_cast<uint64_t>(phys_kv_row(load_r)) * kstride + kh_off + load_c;
        *reinterpret_cast<uint4*>(&sK[0][load_r][load_c]) = *reinterpret_cast<const uint4*>(kc + g_off);
        *reinterpret_cast<uint4*>(&sV[0][load_r][load_c]) = *reinterpret_cast<const uint4*>(vc + g_off);
    }
    __syncthreads();

    auto dot4 = [&](uint2 kv_) -> float {
        float dot = q0 * ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x & 0xFFFFu));
        dot = fmaf(q1, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x >> 16)), dot);
        dot = fmaf(q2, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y & 0xFFFFu)), dot);
        dot = fmaf(q3, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y >> 16)), dot);
        return ferrite_df_reduce_sum_dpp(dot);
    };
    auto step_v = [&](float dot, uint2 vv) {
        const float m_new = fmaxf(m, dot);
        const float alpha = __expf(m - m_new);
        const float prob = __expf(dot - m_new);
        lsum = lsum * alpha + prob;
        o0 = o0 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x & 0xFFFFu));
        o1 = o1 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
        o2 = o2 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y & 0xFFFFu));
        o3 = o3 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
        m = m_new;
    };

    #pragma unroll 1
    for (uint32_t j0 = 0u; j0 < n_keys; j0 += TILE_KV) {
        const uint32_t next_j0 = j0 + TILE_KV;
        const uint32_t next_buf = buf ^ 1u;
        uint4 nk = make_uint4(0u, 0u, 0u, 0u);
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        const bool has_next_row = (next_j0 + load_r) < n_keys;
        if (has_next_row) {
            const uint64_t g_off = static_cast<uint64_t>(phys_kv_row(next_j0 + load_r)) * kstride + kh_off + load_c;
            nk = *reinterpret_cast<const uint4*>(kc + g_off);
            nv = *reinterpret_cast<const uint4*>(vc + g_off);
        }

        const uint32_t rem = n_keys - j0;
        const uint32_t tile_len = (rem < TILE_KV) ? rem : TILE_KV;
        if (active_q) {
            if (tile_len == TILE_KV) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < TILE_KV; r += 2u) {
                    const uint2 k0 = *reinterpret_cast<const uint2*>(&sK[buf][r + 0u][d0]);
                    const uint2 k1 = *reinterpret_cast<const uint2*>(&sK[buf][r + 1u][d0]);
                    const float d_0 = dot4(k0);
                    const float d_1 = dot4(k1);
                    const uint2 v0 = *reinterpret_cast<const uint2*>(&sV[buf][r + 0u][d0]);
                    const uint2 v1 = *reinterpret_cast<const uint2*>(&sV[buf][r + 1u][d0]);
                    step_v(d_0, v0);
                    step_v(d_1, v1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t r = 0u; r < tile_len; ++r) {
                    const uint2 kv_ = *reinterpret_cast<const uint2*>(&sK[buf][r][d0]);
                    const float dot = dot4(kv_);
                    const uint2 vv = *reinterpret_cast<const uint2*>(&sV[buf][r][d0]);
                    step_v(dot, vv);
                }
            }
        }

        if (next_j0 < n_keys) {
            if (has_next_row) {
                *reinterpret_cast<uint4*>(&sK[next_buf][load_r][load_c]) = nk;
                *reinterpret_cast<uint4*>(&sV[next_buf][load_r][load_c]) = nv;
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    if (!active_q) return;

    const float inv_l = 1.0f / lsum;
    uint2 outv;
    outv.x = static_cast<uint32_t>(ferrite_f32_to_bf16(o0 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o1 * inv_l)) << 16);
    outv.y = static_cast<uint32_t>(ferrite_f32_to_bf16(o2 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o3 * inv_l)) << 16);
    if ((n_block & 0x80000000u) != 0u) {
        const uint64_t* qd = reinterpret_cast<const uint64_t*>(out);
        int8_t* qi8 = reinterpret_cast<int8_t*>(qd[0]);
        float* qs = reinterpret_cast<float*>(qd[1]);
        float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x & 0xFFFFu));
        float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x >> 16));
        float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y & 0xFFFFu));
        float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y >> 16));
        ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
        const float amax = ferrite_df_reduce_max_dpp(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint64_t qoff = (static_cast<uint64_t>(i) * n_q + h) * 128u + d0;
        const uint32_t q0_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
        const uint32_t q1_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
        const uint32_t q2_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
        const uint32_t q3_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
        *reinterpret_cast<uint32_t*>(qi8 + qoff) = q0_i | (q1_i << 8u) | (q2_i << 16u) | (q3_i << 24u);
        if (lane == 0u) qs[static_cast<uint64_t>(i) * n_q + h] = amax_safe / 127.0f;
        return;
    }
    *reinterpret_cast<uint2*>(out + (static_cast<uint64_t>(i) * n_q + h) * 128u + d0) = outv;
}

// ---------------------------------------------------------------- swiglu
// out[r, i] = bf16( silu(gate) * up ), gate = gu[r, i], up = gu[r, n_ff + i]
// over [n_rows, 2 * n_ff] bf16 (the fused ffn_gate_up GEMM output).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_swiglu_bf16(
    const uint16_t* __restrict__ gu,   // [n_rows, 2 * n_ff] bf16
    uint16_t* __restrict__ out,        // [n_rows, n_ff] bf16
    uint32_t n_ff,
    uint32_t n_rows
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_rows * n_ff;
    if (idx >= total) return;
    const uint32_t row = idx / n_ff;
    const uint32_t col = idx - row * n_ff;
    const uint64_t gbase = static_cast<uint64_t>(row) * (2u * n_ff) + col;
    const float g = ferrite_bf16_to_f32(gu[gbase]);
    const float u = ferrite_bf16_to_f32(gu[gbase + n_ff]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = ferrite_f32_to_bf16(silu * u);
}

// ------------------------------------------------- AffineU2F16 draft head + partial argmax
// logits[tok, vocab_id] = sum_k x[tok,k] * (code_u2[vocab_id,k] - zero_u8[vocab_id,k/128]) * scale_f16[vocab_id,k/128]
// with 4 codes per byte lowest-first (rad_load_bits), one (f16 scale, u8
// zero) pair per (row, 128-column group). Same two-stage per-workgroup
// partial-argmax contract as ferrite_lm_head_i8_argmax: grid (ceil(vocab/32), T),
// block 256, each wave scores 4 vocab rows with all 32 lanes on one row;
// lane l owns codes [step*2048 + l*64, +64) (16 B, one uint4) which never
// crosses a 128-column scale group (g = step*16 + (l >> 1)). Zero logits
// cross OCuLink: only (max, id) partials per (tok, chunk) are written.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_draft_head_u2_argmax(
    const uint16_t* __restrict__ x,        // [T, hidden] bf16 activations
    const uint8_t* __restrict__ codes,     // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,   // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,     // [vocab, hidden / 128] u8
    float* __restrict__ partial_max_logit, // [T, n_chunks]
    int32_t* __restrict__ partial_argmax_id,// [T, n_chunks]
    uint32_t hidden,
    uint32_t vocab
) {
    __shared__ __align__(16) float s_x[2048];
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
    const uint32_t steps = hidden / 2048u; // 64 codes per lane per step

    // Stage the token's bf16 activations as f32 once per block.
    for (uint32_t b = tid * 8u; b < hidden; b += blockDim.x * 8u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<uint64_t>(tok) * hidden + b);
        s_x[b + 0u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        s_x[b + 1u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        s_x[b + 2u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        s_x[b + 3u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        s_x[b + 4u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
        s_x[b + 5u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
        s_x[b + 6u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
        s_x[b + 7u] = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));
    }
    __syncthreads();

    float best = -1e30f;
    int32_t best_id = -1;
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r
        const uint8_t* crow = codes + static_cast<uint64_t>(vocab_id) * (hidden / 4u);
        const uint16_t* srow = scales + static_cast<uint64_t>(vocab_id) * groups;
        const uint8_t* zrow = zeros + static_cast<uint64_t>(vocab_id) * groups;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 cv = *reinterpret_cast<const uint4*>(crow + byte0);
            const uint32_t g = step * 16u + (lane >> 1);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&srow[g]));
            const float z = static_cast<float>(zrow[g]);
            const uint32_t k0 = step * 2048u + lane * 64u;
            float psum = 0.0f;
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw = (word == 0u) ? cv.x : (word == 1u) ? cv.y
                              : (word == 2u) ? cv.z : cv.w;
                #pragma unroll 1
                for (uint32_t n = 0u; n < 16u; ++n) {
                    const float code = static_cast<float>((cw >> (2u * n)) & 3u);
                    psum = fmaf(code - z, s_x[k0 + word * 16u + n], psum);
                }
            }
            acc = fmaf(sc, psum, acc);
        }
        acc = wave32_reduce_sum(acc);
        if (acc > best) { // strict >: the lowest vocab id wins ties
            best = acc;
            best_id = static_cast<int32_t>(vocab_id);
        }
    }

    if (lane == 0u) {
        s_best_val[wave] = best;
        s_best_id[wave] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmax = -1e30f;
        int32_t gid = -1;
        for (uint32_t w = 0; w < n_waves; ++w) { // ascending waves: ties keep the lowest id
            if (s_best_val[w] > gmax) {
                gmax = s_best_val[w];
                gid = s_best_id[w];
            }
        }
        const uint64_t p = static_cast<uint64_t>(tok) * n_chunks + chunk;
        partial_max_logit[p] = gmax;
        partial_argmax_id[p] = gid;
    }
}
// ===========================================================================
// Wave 28B — the four helper primitives the end-to-end DFlash2 runner needs
// on top of the five Wave 25A kernels: the fwht128 activation quantizer for
// the affine/fwht128 `dflash.*` projections (fc k=10240, ffn_down k=6144
// exceed the trunk dense kernel's 4096-K single-pass LDS), an affine-i8 GEMM
// covering those K widths, the bf16 residual add, and the disjoint bf16 copy
// used by sliding-window compaction. Same gates as above:
// 0 B private segment, 0 spills, bf16 in/out with f32 math.
// ===========================================================================

// ------------------------------------------------------------------ fwht quant
// Per 128-column group: register-only FWHT-128 + symmetric int8 quantize
// (identical math to ferrite_ple_fwht_quant_i8 / the trunk ferrite_shexp_i8_gate_up
// _silu_had epilogue: scale = max(amax, 1e-12)/127, RN codes). One wave per
// group; grid (T, ceil(groups / 16)), block 512 = 16 waves.
extern "C" __global__ __launch_bounds__(512)
void ferrite_dflash_fwht_quant_i8(
    const uint16_t* __restrict__ x_bf16, // [T, cols] bf16
    int8_t* __restrict__ out_i8,         // [T, cols] rotated i8
    float* __restrict__ out_scales,      // [T, cols / 128] f32
    uint32_t cols
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t groups = cols / 128u;
    const uint32_t g = ferrite_block_y() * 16u + (threadIdx.x >> 5);
    if (g >= groups) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t off = static_cast<uint64_t>(tok) * cols + g * 128u + lane * 4u;
    const uint4 raw = *reinterpret_cast<const uint4*>(x_bf16 + off);
    float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    ferrite_fwht128_wave32(v0, v1, v2, v3);
    const float amax = wave32_reduce_max(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    out_i8[off + 0u] = static_cast<int8_t>(__float2int_rn(v0 * inv_s));
    out_i8[off + 1u] = static_cast<int8_t>(__float2int_rn(v1 * inv_s));
    out_i8[off + 2u] = static_cast<int8_t>(__float2int_rn(v2 * inv_s));
    out_i8[off + 3u] = static_cast<int8_t>(__float2int_rn(v3 * inv_s));
    if (lane == 0u) out_scales[static_cast<uint64_t>(tok) * groups + g] = amax_safe / 127.0f;
}

// Cooperative dot over ONE weight row shared by all 32 lanes of a wave
// (Wave 28B twin of ferrite_dense_trunk.hip's ferrite_dense_row_i8_dot, widened to
// the 10240-column fc staging; every step reads 512 B of w_row + the
// matching 512 B of staged s_x, so a lane's 16 B never crosses a 128-weight
// scale group: g = step*4 + lane>>3).
template <uint32_t K_MAX, uint32_t XS_MAX>
__device__ __forceinline__ float ferrite_dflash_row_i8_dot(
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
    (void)groups;
    return acc;
}

// ------------------------------------------------------------------ affine-i8 GEMM
// out[tok, row] = sum_g (x_scale[tok,g] * w_scale_bf16[row,g]) * dot128(x_i8, w_i8)
// over k_dim a multiple of 512, k_dim <= 10240 (fc 10240, ffn_down 6144, the
// rest 2048). Same one-wave-per-output-row cooperative dot as
// ferrite_dense_i8_proj_bf16 (lane reads 16 B per 512 B step, group
// g = step*4 + lane>>3 never crossed), with the wider s_x staging.
// Grid (ceil(out_dim / 8), T), block 256.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_affine_i8_gemm(
    const int8_t* __restrict__ x_i8,            // [T, k_dim] rotated i8
    const float* __restrict__ x_scales,         // [T, k_dim / 128] f32
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128] bf16
    uint16_t* __restrict__ out_bf16,            // [T, out_dim] bf16
    uint32_t k_dim,
    uint32_t out_dim
) {
    __shared__ __align__(16) int8_t s_x[10240]; // k_dim <= 10240 in one pass
    __shared__ float s_xs[80];                  // k_dim / 128 <= 80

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
    float acc = ferrite_dflash_row_i8_dot<10240, 80>(w_row, ws_row, s_x, s_xs, k_dim, groups, lane);
    acc = wave32_reduce_sum(acc);
    if (lane == 0u) {
        out_bf16[static_cast<uint64_t>(tok) * out_dim + row] = ferrite_f32_to_bf16(acc);
    }
}

// ------------------------------------------------------------------ residual add
// out[i] = bf16( f32(a[i]) + f32(b[i]) ) — the x += h residual seam (the
// reference bf16 add). Flat grid, 256 threads.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_add_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    uint32_t n
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const float x = ferrite_bf16_to_f32(a[i]);
    const float y = ferrite_bf16_to_f32(b[i]);
    out[i] = ferrite_f32_to_bf16(x + y);
}

// ------------------------------------------------------------------ window compaction copy
// Flat bf16 element copy dst[0..n) = src[0..n) for DISJOINT regions (the
// runner's compaction keeps src and dst halves disjoint by construction:
// the last WINDOW/2 window rows move to the front). Flat grid, 256 threads,
// vectorized uint4 (n a multiple of 8).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_copy_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t n
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i * 8u >= n) return;
    *reinterpret_cast<uint4*>(dst + i * 8u) = *reinterpret_cast<const uint4*>(src + i * 8u);
}

// ------------------------------------------- batched draft head (Wave 28B)
// Same AffineU2F16 per-row dot and the same two-stage partial-argmax
// contract as ferrite_dflash_draft_head_u2_argmax, but ONE weight-table pass
// scores all t_count (1..=7) token rows: grid (ceil(vocab/32), 1) instead of
// (ceil(vocab/32), T), so the 139 MiB codes+scales+zeros stream is read once
// per draft instead of T times. Per (row, 16-code word) the u2 codes are
// unpacked ONCE into (code - zero) floats and reused across all t_count
// token accumulators (psum[TMAX] registers); the staged bf16 activations
// live in 28 KiB LDS with a 16 B XOR swizzle (unit ^= unit & 7) that keeps
// every uint4 access bank-conflict-free. The original kernel stays
// byte-identical for the Wave 25A parity bench.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_draft_head_u2_argmax_t7(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ partial_max_logit,  // [t_count, n_chunks]
    int32_t* __restrict__ partial_argmax_id,// [t_count, n_chunks]
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ __align__(16) uint16_t s_x[TMAX][2048]; // 28 KiB bf16 staging
    __shared__ float s_best_val[TMAX][8];
    __shared__ int32_t s_best_id[TMAX][8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u; // 64 codes per lane per step

    // Stage the t_count bf16 rows once per block (uint4 = 8 bf16), XOR-
    // swizzled per 16 B unit; zero-fill past t_count.
    const uint32_t vecs = t_count * (hidden / 8u);
    for (uint32_t v = tid; v < TMAX * (hidden / 8u); v += 256u) {
        const uint32_t t = v / (hidden / 8u);
        const uint32_t off = (v - t * (hidden / 8u)) * 8u;
        const uint4 xv = (v < vecs)
            ? *reinterpret_cast<const uint4*>(
                  x + static_cast<uint64_t>(t) * hidden + off)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_x[t][off ^ (((v >> 3u) & 7u) * 8u)]) = xv;
    }
    __syncthreads();

    float best[TMAX];
    int32_t best_id[TMAX];
    for (uint32_t t = 0u; t < TMAX; ++t) {
        best[t] = -1e30f;
        best_id[t] = -1;
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t vocab_id = chunk * 32u + wave * 4u + r;
        if (vocab_id >= vocab) break; // rows ascend with r
        const uint8_t* crow = codes + static_cast<uint64_t>(vocab_id) * (hidden / 4u);
        const uint16_t* srow = scales + static_cast<uint64_t>(vocab_id) * groups;
        const uint8_t* zrow = zeros + static_cast<uint64_t>(vocab_id) * groups;
        float acc[TMAX];
        #pragma unroll
        for (uint32_t t = 0u; t < TMAX; ++t) acc[t] = 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint4 cv = *reinterpret_cast<const uint4*>(crow + byte0);
            const uint32_t g = step * 16u + (lane >> 1);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&srow[g]));
            const float z = static_cast<float>(zrow[g]);
            const uint32_t k0 = step * 2048u + lane * 64u;
            float psum[TMAX];
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) psum[t] = 0.0f;
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw = (word == 0u) ? cv.x : (word == 1u) ? cv.y
                              : (word == 2u) ? cv.z : cv.w;
                // unpack this 16-code word ONCE, with the zero-point folded in
                const float c0 = static_cast<float>((cw >>  0u) & 3u) - z;
                const float c1 = static_cast<float>((cw >>  2u) & 3u) - z;
                const float c2 = static_cast<float>((cw >>  4u) & 3u) - z;
                const float c3 = static_cast<float>((cw >>  6u) & 3u) - z;
                const float c4 = static_cast<float>((cw >>  8u) & 3u) - z;
                const float c5 = static_cast<float>((cw >> 10u) & 3u) - z;
                const float c6 = static_cast<float>((cw >> 12u) & 3u) - z;
                const float c7 = static_cast<float>((cw >> 14u) & 3u) - z;
                const float c8 = static_cast<float>((cw >> 16u) & 3u) - z;
                const float c9 = static_cast<float>((cw >> 18u) & 3u) - z;
                const float c10 = static_cast<float>((cw >> 20u) & 3u) - z;
                const float c11 = static_cast<float>((cw >> 22u) & 3u) - z;
                const float c12 = static_cast<float>((cw >> 24u) & 3u) - z;
                const float c13 = static_cast<float>((cw >> 26u) & 3u) - z;
                const float c14 = static_cast<float>((cw >> 28u) & 3u) - z;
                const float c15 = static_cast<float>((cw >> 30u) & 3u) - z;
                const uint32_t kw = (k0 + word * 16u) ^ ((lane & 7u) * 8u);
                // the swizzle moves each 16 B unit independently; the second
                // unit of a 16-element read is swizzled from its own unit
                // index, so recompute it instead of kw + 8.
                const uint32_t kwb = (k0 + word * 16u + 8u) ^ ((lane & 7u) * 8u);
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&s_x[t][kw]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&s_x[t][kwb]);
                    float p = psum[t];
                    p = fmaf(c0,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                    p = fmaf(c1,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                    p = fmaf(c2,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                    p = fmaf(c3,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                    p = fmaf(c4,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                    p = fmaf(c5,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                    p = fmaf(c6,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                    p = fmaf(c7,  ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                    p = fmaf(c8,  ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                    p = fmaf(c9,  ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                    p = fmaf(c10, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                    p = fmaf(c11, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                    p = fmaf(c12, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                    p = fmaf(c13, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                    p = fmaf(c14, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                    p = fmaf(c15, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                    psum[t] = p;
                }
            }
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                if (t < t_count) acc[t] = fmaf(sc, psum[t], acc[t]);
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < TMAX; ++t) {
            if (t >= t_count) continue;
            acc[t] = wave32_reduce_sum(acc[t]);
            if (acc[t] > best[t]) { // strict >: the lowest vocab id wins ties
                best[t] = acc[t];
                best_id[t] = static_cast<int32_t>(vocab_id);
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t t = 0u; t < TMAX; ++t) {
            s_best_val[t][wave] = best[t];
            s_best_id[t][wave] = best_id[t];
        }
    }
    __syncthreads();
    if (tid < t_count) {
        const uint32_t t = tid;
        float gmax = -1e30f;
        int32_t gid = -1;
        for (uint32_t w = 0u; w < 8u; ++w) { // ascending waves: ties keep the lowest id
            if (s_best_val[t][w] > gmax) {
                gmax = s_best_val[t][w];
                gid = s_best_id[t][w];
            }
        }
        const uint64_t p = static_cast<uint64_t>(t) * n_chunks + chunk;
        partial_max_logit[p] = gmax;
        partial_argmax_id[p] = gid;
    }
}

// ------------------------------------------------- batched-T affine-i8 GEMM
// out[tok, row] = sum_g (x_scale[tok,g] * w_scale_bf16[row,g]) * dot128(x_i8, w_i8)
// for a block of tokn tokens in ONE weight pass: grid (ceil(out_dim / 8),
// 8 / tokn, 1), block 256, one wave per output row, tokn activation rows
// staged in DYNAMIC LDS (Wave 58B: k-tiling caps it at tokn * 2048 i8 =
// 16 KiB for k_dim > 2048 -> 4 blocks/CU; launchers pass
// 8 * min(k_dim, 2048)). Same per-step sudot4
// order, same wave32_reduce_sum and bf16 rounding as
// ferrite_dflash_affine_i8_gemm, so outputs are BIT-identical to the per-token
// kernel; the weight row is read once for the whole token block instead of
// once per token.
// Wave 74B: 4-token/2-token batched LDS or direct-L1 + sudot4 + fmaf helper with
// sched_barrier for 2-rows-per-wave affine i8 GEMMs (bit-exact vs per-token loop).
template <uint32_t TB, uint32_t CNT>
__device__ __forceinline__ void ferrite_df_aff2_dot_sub(
    const int8_t* __restrict__ x_base,
    const float* __restrict__ xs_base,
    const uint4& wv0,
    const uint4& wv1,
    float ws0,
    float ws1,
    bool a1,
    uint32_t xstride,
    uint32_t xs_stride,
    uint32_t xoff,
    uint32_t g,
    float* acc0,
    float* acc1
) {
    uint4 xv[CNT];
    float xs[CNT];
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        xv[t] = *reinterpret_cast<const uint4*>(x_base + (TB + t) * xstride + xoff);
        xs[t] = xs_base[(TB + t) * xs_stride + g];
    }
    int32_t iv0[CNT], iv1[CNT];
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        int32_t i0 = 0;
        i0 = __builtin_amdgcn_sudot4(true, wv0.x, true, xv[t].x, i0, false);
        i0 = __builtin_amdgcn_sudot4(true, wv0.y, true, xv[t].y, i0, false);
        i0 = __builtin_amdgcn_sudot4(true, wv0.z, true, xv[t].z, i0, false);
        i0 = __builtin_amdgcn_sudot4(true, wv0.w, true, xv[t].w, i0, false);
        iv0[t] = i0;
        if (a1) {
            int32_t i1 = 0;
            i1 = __builtin_amdgcn_sudot4(true, wv1.x, true, xv[t].x, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv1.y, true, xv[t].y, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv1.z, true, xv[t].z, i1, false);
            i1 = __builtin_amdgcn_sudot4(true, wv1.w, true, xv[t].w, i1, false);
            iv1[t] = i1;
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < CNT; ++t) {
        acc0[TB + t] = fmaf(static_cast<float>(iv0[t]), xs[t] * ws0, acc0[TB + t]);
        if (a1) acc1[TB + t] = fmaf(static_cast<float>(iv1[t]), xs[t] * ws1, acc1[TB + t]);
    }
    __builtin_amdgcn_sched_barrier(0);
}

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_dflash_affine_i8_gemm_t8(
    const int8_t* __restrict__ x_i8,            // [tok0..tok0+tokn, k_dim] rotated i8
    const float* __restrict__ x_scales,         // [tok0.., k_dim / 128] f32
    const int8_t* __restrict__ w_i8,            // [out_dim, k_dim]
    const uint16_t* __restrict__ w_scales_bf16, // [out_dim, k_dim / 128] bf16
    uint16_t* __restrict__ out_bf16,            // [8, out_dim] bf16
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn,
    const uint16_t* __restrict__ res, // [8, out_dim] bf16 residual or null (Wave 28B fusion)
    const int8_t* __restrict__ w_b,   // Wave 28B: second weight plane for rows >= split_row (null = off)
    const uint16_t* __restrict__ ws_b,
    uint16_t* __restrict__ out_b,     // second output buffer ([8, out_dim - split_row])
    uint32_t split_row,
    uint32_t t_chunks                 // Wave 40B: 8-row token chunks over x/res/out (1 = per-sequence)
) {
    extern __shared__ __align__(16) uint8_t s_raw[];
    int8_t* s_x = reinterpret_cast<int8_t*>(s_raw);
    __shared__ float s_xs[8 * 80];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rpb = blockDim.x >> 5;
    uint32_t row = blockIdx.x * rpb + wave;
    if (split_row == 0xFFFFFFFFu) {
        // Wave 70C: 5-layer packed context ingest K+V (w_i8 carries ing_desc).
        const uint32_t blks_per_layer = (out_dim + rpb - 1u) / rpb;
        const uint32_t l = blockIdx.x / blks_per_layer;
        const uint32_t blk = blockIdx.x - l * blks_per_layer;
        row = blk * rpb + wave;
        const uint64_t* ld = reinterpret_cast<const uint64_t*>(w_i8) + l * 8u;
        w_i8 = reinterpret_cast<const int8_t*>(ld[0]);
        w_scales_bf16 = reinterpret_cast<const uint16_t*>(ld[1]);
        w_b = reinterpret_cast<const int8_t*>(ld[2]);
        ws_b = reinterpret_cast<const uint16_t*>(ld[3]);
        out_bf16 = reinterpret_cast<uint16_t*>(ld[7]);
        out_b = out_bf16 + 2048u;
        split_row = out_dim >> 1;
    }
    const uint32_t groups = k_dim / 128u;
    const uint32_t tok0 = ferrite_block_y() * (tokn * t_chunks);
    const uint32_t tile = 2048u;

    // Wave 70C: single-launch packed Q+K+V (w_i8 carries [w_q, ws_q, w_k, ws_k,
    // w_v, ws_v, out_q, out_k, out_v], 2 rows/wave, 100% bit-exact).
    // Wave 74B: zero-LDS direct L0/L1 x_i8 reads when k_dim == 2048 && tokn == 8.
    if (split_row == 0xFFFFFFFEu) {
        const uint64_t* qd = reinterpret_cast<const uint64_t*>(w_i8);
        const uint32_t q_dim = k_dim;
        const uint32_t kv_dim = (out_dim - q_dim) >> 1;
        const uint32_t row0 = blockIdx.x * 16u + wave * 2u;
        const bool direct_x = (k_dim == 2048u && (tokn == 8u || tokn == 4u));
        if (!direct_x) {
            for (uint32_t e = tid; e < tokn * groups; e += blockDim.x) {
                const uint32_t t = e / groups;
                const uint32_t g = e - t * groups;
                s_xs[t * 80u + g] = x_scales[static_cast<uint64_t>(t) * groups + g];
            }
            const uint32_t row_vecs = k_dim / 16u;
            const uint32_t vecs = tokn * row_vecs;
            for (uint32_t v = tid; v < vecs; v += blockDim.x) {
                const uint32_t t = v / row_vecs;
                const uint32_t off = (v - t * row_vecs) * 16u;
                *reinterpret_cast<uint4*>(&s_x[t * k_dim + off]) =
                    *reinterpret_cast<const uint4*>(x_i8 + static_cast<uint64_t>(t) * k_dim + off);
            }
            __syncthreads();
        }
        if (row0 >= out_dim) return;
        const int8_t* wbase;
        const uint16_t* sbase;
        uint16_t* obase;
        uint32_t lrow0, odim;
        if (row0 < q_dim) {
            wbase = reinterpret_cast<const int8_t*>(qd[0]);
            sbase = reinterpret_cast<const uint16_t*>(qd[1]);
            obase = reinterpret_cast<uint16_t*>(qd[6]);
            lrow0 = row0; odim = q_dim;
        } else if (row0 < q_dim + kv_dim) {
            wbase = reinterpret_cast<const int8_t*>(qd[2]);
            sbase = reinterpret_cast<const uint16_t*>(qd[3]);
            obase = reinterpret_cast<uint16_t*>(qd[7]);
            lrow0 = row0 - q_dim; odim = kv_dim;
        } else {
            wbase = reinterpret_cast<const int8_t*>(qd[4]);
            sbase = reinterpret_cast<const uint16_t*>(qd[5]);
            obase = reinterpret_cast<uint16_t*>(qd[8]);
            lrow0 = row0 - q_dim - kv_dim; odim = kv_dim;
        }
        const uint32_t lrow1 = lrow0 + 1u;
        const bool a1 = (lrow1 < odim);
        const int8_t* wr0 = wbase + static_cast<uint64_t>(lrow0) * k_dim;
        const int8_t* wr1 = wbase + static_cast<uint64_t>(a1 ? lrow1 : lrow0) * k_dim;
        const uint16_t* sr0 = sbase + static_cast<uint64_t>(lrow0) * groups;
        const uint16_t* sr1 = sbase + static_cast<uint64_t>(a1 ? lrow1 : lrow0) * groups;
        float acc0[8], acc1[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        const uint32_t gl = lane >> 3;
        const uint32_t nsteps = k_dim / 512u;
        const int8_t* xb = direct_x ? x_i8 : s_x;
        const float* xsb = direct_x ? x_scales : s_xs;
        const uint32_t x_str = k_dim;
        const uint32_t xs_str = direct_x ? groups : 80u;
        uint4 wv0_cur = *reinterpret_cast<const uint4*>(wr0 + lane * 16u);
        uint4 wv1_cur = a1 ? *reinterpret_cast<const uint4*>(wr1 + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
        float ws0_cur = ferrite_bf16_to_f32(sr0[gl]);
        float ws1_cur = a1 ? ferrite_bf16_to_f32(sr1[gl]) : 0.0f;
        #pragma unroll 1
        for (uint32_t step = 0u; step < nsteps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            const uint32_t g = step * 4u + gl;
            uint4 wv0_nxt = make_uint4(0u, 0u, 0u, 0u), wv1_nxt = wv0_nxt;
            float ws0_nxt = 0.0f, ws1_nxt = 0.0f;
            if (step + 1u < nsteps) {
                const uint32_t nbyte = (step + 1u) * 512u + lane * 16u;
                const uint32_t ng = (step + 1u) * 4u + gl;
                wv0_nxt = *reinterpret_cast<const uint4*>(wr0 + nbyte);
                if (a1) wv1_nxt = *reinterpret_cast<const uint4*>(wr1 + nbyte);
                ws0_nxt = ferrite_bf16_to_f32(sr0[ng]);
                if (a1) ws1_nxt = ferrite_bf16_to_f32(sr1[ng]);
            }
            if (tokn == 8u) {
                ferrite_df_aff2_dot_sub<0u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
                ferrite_df_aff2_dot_sub<2u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
                ferrite_df_aff2_dot_sub<4u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
                ferrite_df_aff2_dot_sub<6u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
            } else if (tokn == 4u) {
                ferrite_df_aff2_dot_sub<0u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
                ferrite_df_aff2_dot_sub<2u, 2u>(xb, xsb, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, x_str, xs_str, byte0, g, acc0, acc1);
            } else {
                for (uint32_t t = 0u; t < tokn; ++t) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * k_dim + byte0]);
                    const float xs = s_xs[t * 80u + g];
                    int32_t i0 = 0, i1 = 0;
                    i0 = __builtin_amdgcn_sudot4(true, wv0_cur.x, true, xv.x, i0, false);
                    i0 = __builtin_amdgcn_sudot4(true, wv0_cur.y, true, xv.y, i0, false);
                    i0 = __builtin_amdgcn_sudot4(true, wv0_cur.z, true, xv.z, i0, false);
                    i0 = __builtin_amdgcn_sudot4(true, wv0_cur.w, true, xv.w, i0, false);
                    acc0[t] = fmaf(static_cast<float>(i0), xs * ws0_cur, acc0[t]);
                    if (a1) {
                        i1 = __builtin_amdgcn_sudot4(true, wv1_cur.x, true, xv.x, i1, false);
                        i1 = __builtin_amdgcn_sudot4(true, wv1_cur.y, true, xv.y, i1, false);
                        i1 = __builtin_amdgcn_sudot4(true, wv1_cur.z, true, xv.z, i1, false);
                        i1 = __builtin_amdgcn_sudot4(true, wv1_cur.w, true, xv.w, i1, false);
                        acc1[t] = fmaf(static_cast<float>(i1), xs * ws1_cur, acc1[t]);
                    }
                }
            }
            wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
            ws0_cur = ws0_nxt; ws1_cur = ws1_nxt;
        }
        if (tokn <= 4u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                acc0[t] = ferrite_df_reduce_sum_dpp(acc0[t]);
                acc1[t] = ferrite_df_reduce_sum_dpp(acc1[t]);
            }
        } else {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                acc0[t] = ferrite_df_reduce_sum_dpp(acc0[t]);
                acc1[t] = ferrite_df_reduce_sum_dpp(acc1[t]);
            }
        }
        if (lane == 0u) {
            for (uint32_t t = 0u; t < tokn; ++t) {
                obase[static_cast<uint64_t>(t) * odim + lrow0] = ferrite_f32_to_bf16(acc0[t]);
                if (a1) obase[static_cast<uint64_t>(t) * odim + lrow1] = ferrite_f32_to_bf16(acc1[t]);
            }
        }
        return;
    }

    // Wave 69C PROMOTED: 2-rows-per-wave path when caller launches grid.x = ceil(out_dim/16)
    // (w_b == nullptr && gridDim.x * 8u < out_dim). Halves s_x LDS staging & reads on
    // wide GEMMs (gate_up 40.4 -> 32.9 us, down 23.6 -> 19.8 us, 100% bit-exact).
    if (w_b == nullptr && gridDim.x * 8u < out_dim) {
        const uint32_t row0 = blockIdx.x * 16u + wave * 2u;
        const uint32_t row1 = row0 + 1u;
        const bool a0 = (row0 < out_dim);
        const bool a1 = (row1 < out_dim);
        const int8_t* wr0 = w_i8 + static_cast<uint64_t>(min(row0, out_dim - 1u)) * k_dim;
        const int8_t* wr1 = w_i8 + static_cast<uint64_t>(min(row1, out_dim - 1u)) * k_dim;
        const uint16_t* sr0 = w_scales_bf16 + static_cast<uint64_t>(min(row0, out_dim - 1u)) * groups;
        const uint16_t* sr1 = w_scales_bf16 + static_cast<uint64_t>(min(row1, out_dim - 1u)) * groups;
        for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
            const uint32_t tc0 = tok0 + tc * tokn;
            float acc0[8], acc1[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
            for (uint32_t e = tid; e < tokn * groups; e += blockDim.x) {
                const uint32_t t = e / groups;
                const uint32_t g = e - t * groups;
                s_xs[t * 80u + g] = x_scales[(static_cast<uint64_t>(tc0) + t) * groups + g];
            }
            for (uint32_t col0 = 0u; col0 < k_dim; col0 += tile) {
                const uint32_t ncols = (k_dim - col0 < tile) ? (k_dim - col0) : tile;
                const uint32_t row_vecs = ncols / 16u;
                const uint32_t vecs = tokn * row_vecs;
                for (uint32_t v = tid; v < vecs; v += blockDim.x) {
                    const uint32_t t = v / row_vecs;
                    const uint32_t off = (v - t * row_vecs) * 16u;
                    *reinterpret_cast<uint4*>(&s_x[t * ncols + off]) =
                        *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(tc0) + t) * k_dim + col0 + off);
                }
            const uint32_t gbase = col0 / 128u;
            const uint32_t gl = lane >> 3;
            uint4 wv0_cur = make_uint4(0u, 0u, 0u, 0u), wv1_cur = wv0_cur;
            float ws0_cur = 0.0f, ws1_cur = 0.0f;
            if (a0) {
                wv0_cur = *reinterpret_cast<const uint4*>(wr0 + col0 + lane * 16u);
                if (a1) wv1_cur = *reinterpret_cast<const uint4*>(wr1 + col0 + lane * 16u);
                ws0_cur = ferrite_bf16_to_f32(sr0[gbase + gl]);
                if (a1) ws1_cur = ferrite_bf16_to_f32(sr1[gbase + gl]);
            }
            __syncthreads();
            if (a0) {
                const uint32_t nsteps = ncols / 512u;
                #pragma unroll 1
                for (uint32_t step = 0u; step < nsteps; ++step) {
                    const uint32_t g = gbase + step * 4u + gl;
                    const uint32_t soff = step * 512u + lane * 16u;
                    uint4 wv0_nxt = make_uint4(0u, 0u, 0u, 0u), wv1_nxt = wv0_nxt;
                    float ws0_nxt = 0.0f, ws1_nxt = 0.0f;
                    if (step + 1u < nsteps) {
                        const uint32_t nbyte = col0 + (step + 1u) * 512u + lane * 16u;
                        const uint32_t ng = gbase + (step + 1u) * 4u + gl;
                        wv0_nxt = *reinterpret_cast<const uint4*>(wr0 + nbyte);
                        if (a1) wv1_nxt = *reinterpret_cast<const uint4*>(wr1 + nbyte);
                        ws0_nxt = ferrite_bf16_to_f32(sr0[ng]);
                        if (a1) ws1_nxt = ferrite_bf16_to_f32(sr1[ng]);
                    }
                    if (tokn == 8u) {
                        ferrite_df_aff2_dot_sub<0u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                        ferrite_df_aff2_dot_sub<2u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                        ferrite_df_aff2_dot_sub<4u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                        ferrite_df_aff2_dot_sub<6u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                    } else if (tokn == 4u) {
                        ferrite_df_aff2_dot_sub<0u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                        ferrite_df_aff2_dot_sub<2u, 2u>(s_x, s_xs, wv0_cur, wv1_cur, ws0_cur, ws1_cur, a1, ncols, 80u, soff, g, acc0, acc1);
                    } else {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (t < tokn) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * ncols + soff]);
                                const float xs = s_xs[t * 80u + g];
                                int32_t i0 = 0, i1 = 0;
                                i0 = __builtin_amdgcn_sudot4(true, wv0_cur.x, true, xv.x, i0, false);
                                i0 = __builtin_amdgcn_sudot4(true, wv0_cur.y, true, xv.y, i0, false);
                                i0 = __builtin_amdgcn_sudot4(true, wv0_cur.z, true, xv.z, i0, false);
                                i0 = __builtin_amdgcn_sudot4(true, wv0_cur.w, true, xv.w, i0, false);
                                acc0[t] = fmaf(static_cast<float>(i0), xs * ws0_cur, acc0[t]);
                                if (a1) {
                                    i1 = __builtin_amdgcn_sudot4(true, wv1_cur.x, true, xv.x, i1, false);
                                    i1 = __builtin_amdgcn_sudot4(true, wv1_cur.y, true, xv.y, i1, false);
                                    i1 = __builtin_amdgcn_sudot4(true, wv1_cur.z, true, xv.z, i1, false);
                                    i1 = __builtin_amdgcn_sudot4(true, wv1_cur.w, true, xv.w, i1, false);
                                    acc1[t] = fmaf(static_cast<float>(i1), xs * ws1_cur, acc1[t]);
                                }
                            }
                        }
                    }
                    wv0_cur = wv0_nxt; wv1_cur = wv1_nxt;
                    ws0_cur = ws0_nxt; ws1_cur = ws1_nxt;
                }
            }
                if (col0 + tile < k_dim || tc + 1u < t_chunks) __syncthreads();
            }
            if (a0) {
                if (tokn <= 4u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        acc0[t] = ferrite_df_reduce_sum_dpp(acc0[t]);
                        acc1[t] = ferrite_df_reduce_sum_dpp(acc1[t]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        acc0[t] = ferrite_df_reduce_sum_dpp(acc0[t]);
                        acc1[t] = ferrite_df_reduce_sum_dpp(acc1[t]);
                    }
                }
                if (lane == 0u) {
                    for (uint32_t t = 0u; t < tokn; ++t) {
                        uint16_t o0 = ferrite_f32_to_bf16(acc0[t]);
                        if (res != nullptr) {
                            const uint64_t ri = (static_cast<uint64_t>(tc0) + t) * out_dim + row0;
                            o0 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o0) + ferrite_bf16_to_f32(res[ri]));
                        }
                        out_bf16[(static_cast<uint64_t>(tc0) + t) * out_dim + row0] = o0;
                        if (a1) {
                            uint16_t o1 = ferrite_f32_to_bf16(acc1[t]);
                            if (res != nullptr) {
                                const uint64_t ri = (static_cast<uint64_t>(tc0) + t) * out_dim + row1;
                                o1 = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o1) + ferrite_bf16_to_f32(res[ri]));
                            }
                            out_bf16[(static_cast<uint64_t>(tc0) + t) * out_dim + row1] = o1;
                        }
                    }
                }
            }
        }
        return;
    }

    uint32_t wrow = row;
    if (w_b != nullptr && row >= split_row) {
        w_i8 = w_b;
        w_scales_bf16 = ws_b;
        wrow = row - split_row;
    }

    const bool active = row < out_dim;
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(wrow) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(wrow) * groups;
    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
        const uint32_t tc0 = tok0 + tc * tokn;
        float acc[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;

        for (uint32_t e = tid; e < tokn * groups; e += blockDim.x) {
            const uint32_t t = e / groups;
            const uint32_t g = e - t * groups;
            s_xs[t * 80u + g] = x_scales[(static_cast<uint64_t>(tc0) + t) * groups + g];
        }

        // Wave 66C PROMOTED: stage x_scales in LDS + hoist 4 weight steps per
        // 2048-K tile before the staging barrier (1.08x-1.26x across q/kv/gu/dn,
        // 100% bit-exact, 0 priv, 0 spills).
        for (uint32_t col0 = 0u; col0 < k_dim; col0 += tile) {
            const uint32_t ncols = (k_dim - col0 < tile) ? (k_dim - col0) : tile;
            const uint32_t row_vecs = ncols / 16u;
            const uint32_t vecs = tokn * row_vecs;
            for (uint32_t v = tid; v < vecs; v += blockDim.x) {
                const uint32_t t = v / row_vecs;
                const uint32_t off = (v - t * row_vecs) * 16u;
                *reinterpret_cast<uint4*>(&s_x[t * ncols + off]) =
                    *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(tc0) + t) * k_dim + col0 + off);
            }
            const uint32_t gbase = col0 / 128u;
            if (ncols == 2048u) {
                uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = wv0, wv2 = wv0, wv3 = wv0;
                float wsc0 = 0.0f, wsc1 = 0.0f, wsc2 = 0.0f, wsc3 = 0.0f;
                const uint32_t gl = lane >> 3;
                if (active) {
                    wv0 = *reinterpret_cast<const uint4*>(w_row + col0 + 0u    + lane * 16u);
                    wv1 = *reinterpret_cast<const uint4*>(w_row + col0 + 512u  + lane * 16u);
                    wv2 = *reinterpret_cast<const uint4*>(w_row + col0 + 1024u + lane * 16u);
                    wv3 = *reinterpret_cast<const uint4*>(w_row + col0 + 1536u + lane * 16u);
                    wsc0 = ferrite_bf16_to_f32(ws_row[gbase + 0u  + gl]);
                    wsc1 = ferrite_bf16_to_f32(ws_row[gbase + 4u  + gl]);
                    wsc2 = ferrite_bf16_to_f32(ws_row[gbase + 8u  + gl]);
                    wsc3 = ferrite_bf16_to_f32(ws_row[gbase + 12u + gl]);
                }
                __syncthreads();
                if (active) {
                    #define FERRITE_AFF_STEP(SOFF, WV, WSC, G_IDX)                                     \
                        for (uint32_t t = 0u; t < tokn; ++t) {                                     \
                            const uint4 xv = *reinterpret_cast<const uint4*>(                      \
                                &s_x[t * 2048u + (SOFF) + lane * 16u]);                            \
                            const float comb = s_xs[t * 80u + (G_IDX)] * (WSC);                    \
                            int32_t iacc = 0;                                                      \
                            iacc = __builtin_amdgcn_sudot4(true, (WV).x, true, xv.x, iacc, false); \
                            iacc = __builtin_amdgcn_sudot4(true, (WV).y, true, xv.y, iacc, false); \
                            iacc = __builtin_amdgcn_sudot4(true, (WV).z, true, xv.z, iacc, false); \
                            iacc = __builtin_amdgcn_sudot4(true, (WV).w, true, xv.w, iacc, false); \
                            acc[t] = fmaf(static_cast<float>(iacc), comb, acc[t]);                 \
                        }
                    FERRITE_AFF_STEP(0u,    wv0, wsc0, gbase + 0u  + gl);
                    FERRITE_AFF_STEP(512u,  wv1, wsc1, gbase + 4u  + gl);
                    FERRITE_AFF_STEP(1024u, wv2, wsc2, gbase + 8u  + gl);
                    FERRITE_AFF_STEP(1536u, wv3, wsc3, gbase + 12u + gl);
                    #undef FERRITE_AFF_STEP
                }
            } else {
                __syncthreads();
                if (active) {
                    const uint32_t nsteps = ncols / 512u;
                    #pragma unroll 1
                    for (uint32_t step = 0u; step < nsteps; ++step) {
                        const uint32_t byte0 = col0 + step * 512u + lane * 16u;
                        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
                        const uint32_t g = gbase + step * 4u + (lane >> 3);
                        const float wsc = ferrite_bf16_to_f32(ws_row[g]);
                        const uint32_t soff = step * 512u + lane * 16u;
                        for (uint32_t t = 0u; t < tokn; ++t) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * ncols + soff]);
                            const float comb = s_xs[t * 80u + g] * wsc;
                            int32_t iacc = 0;
                            iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                            acc[t] = fmaf(static_cast<float>(iacc), comb, acc[t]);
                        }
                    }
                }
            }
            if (col0 + tile < k_dim || tc + 1u < t_chunks) __syncthreads();
        }
        if (active) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                acc[t] = wave32_reduce_sum(acc[t]);
            }
            if (lane == 0u) {
                const bool hi = (w_b != nullptr && row >= split_row);
                uint16_t* dst = hi ? out_b : out_bf16;
                const uint32_t drow = hi ? (row - split_row) : row;
                const uint32_t dstride = hi ? (out_dim - split_row)
                                            : (w_b != nullptr ? split_row : out_dim);
                for (uint32_t t = 0u; t < tokn; ++t) {
                    uint16_t o = ferrite_f32_to_bf16(acc[t]);
                    if (res != nullptr) {
                        const uint64_t ri = (static_cast<uint64_t>(tc0) + t) * out_dim + row;
                        o = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o) + ferrite_bf16_to_f32(res[ri]));
                    }
                    dst[(static_cast<uint64_t>(tc0) + t) * dstride + drow] = o;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_draft_head_u2_argmax_r4(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ partial_max_logit,  // [t_count, n_chunks]
    int32_t* __restrict__ partial_argmax_id,// [t_count, n_chunks]
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ __align__(16) uint16_t s_x[TMAX][2048]; // 28 KiB bf16 staging
    __shared__ float s_best_val[TMAX][8];
    __shared__ int32_t s_best_id[TMAX][8];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u; // 64 codes per lane per step

    // Stage the t_count bf16 rows once per block (uint4 = 8 bf16), XOR-
    // swizzled per 16 B unit; zero-fill past t_count.
    const uint32_t vecs = t_count * (hidden / 8u);
    for (uint32_t v = tid; v < TMAX * (hidden / 8u); v += 256u) {
        const uint32_t t = v / (hidden / 8u);
        const uint32_t off = (v - t * (hidden / 8u)) * 8u;
        const uint4 xv = (v < vecs)
            ? *reinterpret_cast<const uint4*>(
                  x + static_cast<uint64_t>(t) * hidden + off)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_x[t][off ^ (((v >> 3u) & 7u) * 8u)]) = xv;
    }
    __syncthreads();

    float best[TMAX];
    int32_t best_id[TMAX];
    for (uint32_t t = 0u; t < TMAX; ++t) {
        best[t] = -1e30f;
        best_id[t] = -1;
    }

        const uint32_t vbase = chunk * 32u + wave * 4u;
        {
            float acc[4][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t step = 0u; step < steps; ++step) {
                const uint32_t byte0 = step * 512u + lane * 16u;
                uint4 cvr[4];
                float scr[4], zr[4];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t vid = vbase + r;
                    cvr[r] = (vid < vocab)
                        ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t g = step * 16u + (lane >> 1);
                    if (vid < vocab) {
                        scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                        zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                    } else { scr[r] = 0.0f; zr[r] = 0.0f; }
                }
                const uint32_t k0 = step * 2048u + lane * 64u;
                float psum[4][TMAX];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
                }
                #pragma unroll 1
                for (uint32_t word = 0u; word < 4u; ++word) {
                    uint4 xr[TMAX * 2];
                    const uint32_t kw = (k0 + word * 16u) ^ ((lane & 7u) * 8u);
                    const uint32_t kwb = (k0 + word * 16u + 8u) ^ ((lane & 7u) * 8u);
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) {
                        xr[2 * t] = *reinterpret_cast<const uint4*>(&s_x[t][kw]);
                        xr[2 * t + 1u] = *reinterpret_cast<const uint4*>(&s_x[t][kwb]);
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint32_t cw = (word == 0u) ? cvr[r].x : (word == 1u) ? cvr[r].y
                                      : (word == 2u) ? cvr[r].z : cvr[r].w;
                        const float z = zr[r];
                        #pragma unroll
                        for (uint32_t t = 0u; t < TMAX; ++t) {
                            const uint4 xa = xr[2 * t];
                            const uint4 xb = xr[2 * t + 1u];
                            float p = psum[r][t];
                            p = fmaf(static_cast<float>((cw >>  0u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >>  2u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                            p = fmaf(static_cast<float>((cw >>  4u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >>  6u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                            p = fmaf(static_cast<float>((cw >>  8u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 10u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                            p = fmaf(static_cast<float>((cw >> 12u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 14u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                            p = fmaf(static_cast<float>((cw >> 16u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 18u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                            p = fmaf(static_cast<float>((cw >> 20u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 22u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                            p = fmaf(static_cast<float>((cw >> 24u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 26u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                            p = fmaf(static_cast<float>((cw >> 28u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                            p = fmaf(static_cast<float>((cw >> 30u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                            psum[r][t] = p;
                        }
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) {
                        if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t vid = vbase + r;
                if (vid >= vocab) break;
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t >= t_count) continue;
                    const float v = wave32_reduce_sum(acc[r][t]);
                    if (v > best[t]) { best[t] = v; best_id[t] = static_cast<int32_t>(vid); }
                }
            }
        }
    if (lane == 0u) {
        for (uint32_t t = 0u; t < TMAX; ++t) {
            s_best_val[t][wave] = best[t];
            s_best_id[t][wave] = best_id[t];
        }
    }
    __syncthreads();
    if (tid < t_count) {
        const uint32_t t = tid;
        float gmax = -1e30f;
        int32_t gid = -1;
        for (uint32_t w = 0u; w < 8u; ++w) { // ascending waves: ties keep the lowest id
            if (s_best_val[t][w] > gmax) {
                gmax = s_best_val[t][w];
                gid = s_best_id[t][w];
            }
        }
        const uint64_t p = static_cast<uint64_t>(t) * n_chunks + chunk;
        partial_max_logit[p] = gmax;
        partial_argmax_id[p] = gid;
    }
}

extern "C" __global__ void ferrite_dflash_partial_fold(
    const float* __restrict__ partial_max_logit,
    const int32_t* __restrict__ partial_argmax_id,
    float* __restrict__ folded_max_logit,
    int32_t* __restrict__ folded_argmax_id,
    uint32_t n_chunks,
    uint32_t fold,
    uint32_t t_count
) {
    const uint32_t t = ferrite_block_y();
    if (t >= t_count) return;
    const uint32_t f = blockIdx.x;
    const uint32_t start = f * fold;
    const uint32_t end = (start + fold < n_chunks) ? (start + fold) : n_chunks;
    float best = -1e30f;
    int32_t bid = -1;
    uint32_t bc = 0xFFFFFFFFu; // chunk offset of the current best (tie: lowest)
    for (uint32_t c = threadIdx.x; start + c < end; c += 32u) {
        const uint64_t p = static_cast<uint64_t>(t) * n_chunks + start + c;
        const float v = partial_max_logit[p];
        if (v > best || (v == best && c < bc)) { // ties keep lowest chunk id
            best = v;
            bid = partial_argmax_id[p];
            bc = c;
        }
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1u) {
        const float ov = __shfl_down_sync(0xFFFFFFFFull, best, o);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFull, bid, o);
        const uint32_t oc = __shfl_down_sync(0xFFFFFFFFull, bc, o);
        if (ov > best || (ov == best && oc < bc)) { best = ov; bid = oi; bc = oc; }
    }
    if (threadIdx.x == 0u) {
        folded_max_logit[static_cast<uint64_t>(t) * gridDim.x + f] = best;
        folded_argmax_id[static_cast<uint64_t>(t) * gridDim.x + f] = bid;
    }
}

extern "C" __global__ __launch_bounds__(512)
void ferrite_dflash_rmsnorm_quant_i8(
    const uint16_t* __restrict__ x,    // [rows, cols] bf16
    const uint16_t* __restrict__ w,    // [cols] bf16 gain
    int8_t* __restrict__ out_i8,       // [rows, cols] rotated i8
    float* __restrict__ out_scales,    // [rows, cols/128] f32
    float eps,
    float wadd,
    uint32_t cols
) {
    __shared__ float s_ss[16];
    __shared__ __align__(16) uint16_t s_h[2048];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint64_t rowb = static_cast<uint64_t>(blockIdx.x) * cols;

    float ss = 0.0f;
    for (uint32_t base = tid * 8u; base < cols; base += 512u * 8u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + rowb + base);
        float f0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        float f1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        float f2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        float f3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        float f4 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
        float f5 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
        float f6 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
        float f7 = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));
        ss += f0 * f0; ss += f1 * f1; ss += f2 * f2; ss += f3 * f3;
        ss += f4 * f4; ss += f5 * f5; ss += f6 * f6; ss += f7 * f7;
    }
    ss = ferrite_df_reduce_sum_dpp(ss);
    if (lane == 0u) s_ss[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) tot += s_ss[i];
    const float inv = 1.0f / sqrtf(tot / static_cast<float>(cols) + eps);

    for (uint32_t base = tid * 8u; base < cols; base += 512u * 8u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + rowb + base);
        const uint4 wv = *reinterpret_cast<const uint4*>(w + base);
        uint4 o;
        float f, g;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) + wadd;
        o.x = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) + wadd;
        o.x |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) + wadd;
        o.y = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) + wadd;
        o.y |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) + wadd;
        o.z = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.z >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)) + wadd;
        o.z |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) + wadd;
        o.w = static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g));
        f = ferrite_bf16_to_f32(static_cast<uint16_t>(xv.w >> 16));
        g = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)) + wadd;
        o.w |= static_cast<uint32_t>(ferrite_f32_to_bf16(f * inv * g)) << 16;
        *reinterpret_cast<uint4*>(&s_h[base]) = o;
    }
    __syncthreads();

    const uint32_t off = wave * 128u + lane * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(&s_h[off]);
    float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
    const float amax = ferrite_df_reduce_max_dpp(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    const uint32_t q0 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
    *reinterpret_cast<uint32_t*>(out_i8 + rowb + off) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    if (lane == 0u) out_scales[static_cast<uint64_t>(blockIdx.x) * (cols / 128u) + wave] = amax_safe / 127.0f;
}

// ------------------------------------------------- fused swiglu + quant
// Wave 28B / Wave 74B: zero-LDS register-only swiglu + DPP fwht128-i8 quant
// (tid * 4 == wave * 128 + lane * 4, bit-exact bf16 round preserved).
extern "C" __global__ __launch_bounds__(512)
void ferrite_dflash_swiglu_quant_i8(
    const uint16_t* __restrict__ gu,   // [rows, 2 * n_ff] bf16
    int8_t* __restrict__ out_i8,       // [rows, n_ff] rotated i8
    float* __restrict__ out_scales,    // [rows, n_ff / 128] f32
    uint32_t n_ff
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t row = blockIdx.x;
    const uint32_t c0 = ferrite_block_y() * 2048u;
    const uint32_t off = tid * 4u;
    const uint64_t gb = static_cast<uint64_t>(row) * (2u * n_ff) + c0 + off;

    const uint2 gv = *reinterpret_cast<const uint2*>(gu + gb);
    const uint2 uv = *reinterpret_cast<const uint2*>(gu + gb + n_ff);
    const float g0 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x & 0xFFFFu));
    const float g1 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.x >> 16));
    const float g2 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y & 0xFFFFu));
    const float g3 = ferrite_bf16_to_f32(static_cast<uint16_t>(gv.y >> 16));
    const float u0 = ferrite_bf16_to_f32(static_cast<uint16_t>(uv.x & 0xFFFFu));
    const float u1 = ferrite_bf16_to_f32(static_cast<uint16_t>(uv.x >> 16));
    const float u2 = ferrite_bf16_to_f32(static_cast<uint16_t>(uv.y & 0xFFFFu));
    const float u3 = ferrite_bf16_to_f32(static_cast<uint16_t>(uv.y >> 16));
    float v0 = ferrite_bf16_to_f32(ferrite_f32_to_bf16((g0 / (1.0f + expf(-g0))) * u0));
    float v1 = ferrite_bf16_to_f32(ferrite_f32_to_bf16((g1 / (1.0f + expf(-g1))) * u1));
    float v2 = ferrite_bf16_to_f32(ferrite_f32_to_bf16((g2 / (1.0f + expf(-g2))) * u2));
    float v3 = ferrite_bf16_to_f32(ferrite_f32_to_bf16((g3 / (1.0f + expf(-g3))) * u3));

    ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
    const float amax = ferrite_df_reduce_max_dpp(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    const uint32_t q0 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
    *reinterpret_cast<uint32_t*>(out_i8 + static_cast<uint64_t>(row) * n_ff + c0 + off) =
        q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    if (lane == 0u) {
        out_scales[static_cast<uint64_t>(row) * (n_ff / 128u) + ferrite_block_y() * 16u + wave] = amax_safe / 127.0f;
    }
}

// ===========================================================================
// Wave 33B — the two DFlash2 components Wave 28B left out: the per-layer
// `dflash_conv` (prepare + finish, 4 convolutions a layer over 5 layers) and
// the candidate reranker `dflash_select` (top-16 draft head + greedy walk).
// Exact reference semantics:
//   * libref/ref_qsa.cpp ref_dflash_conv:
//       out[t][h] = sum over taps j with (j == 0 || t % block_size >= j) of
//         (f32(base[j][h]) + f32(coef[t][coef_off + j*ng + h/group])) * f32(x[t-j][h])
//     in tap order (acc = term0; acc = acc + term1), rounded once to bf16;
//     `out` must not alias `x` (tap 1 reads row t-1).
//   * libgeneric/gen_dflash_select_bf16.hip (the device row):
//       sa[r] = f32(pred[pid][r]) * f32(hp[row][r]);
//       score[c] = unary[c] + xor-butterfly sum_r sa[r] * f32(succ[cand[c]][r])
//         (lane r, r+32, ... strided f32 adds; out-of-range candidate = unary only);
//       pick = argmax over c with strict > (ties to the lower c); pid = cand[pick].
//   * libref/ref_common.h topk_next / ref_row_topk: per-row top-R descending,
//     ties to the LOWER id; the logits are bf16 (dlog is the bf16 GEMM out),
//     so every logit rounds to bf16 before the comparison.
// Container facts (qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad metadata, read
// via ferrite-inspect 2026-12-17): conv_kernel_size 2, conv_group_size 16
// (NG = 2048/16 = 128, coef_dim 512), selector_rank 256, selector_top_k 16,
// block_size 8, is_causal 1, output_multiplier 1, no final softcap.
// Every kernel: 0 B private segment, 0 VGPR/SGPR spills (ferrite-hsaco-gate).
// ===========================================================================

// ------------------------------------------------- plain bf16 GEMM (gemm_nt)
// out[t][n] = bf16( sum_k f32(x[t][k]) * f32(w[n][k]) ) — the reference bf16
// `gemm_nt` seam for the conv coefficient projections ([8, 2048] x [512, 2048]
// -> [8, 512]) and the selector's hidden_projection ([7, 2048] x [256, 2048]
// -> [7, 256]). One wave per output row, tokn activation rows staged in
// dynamic LDS (tokn * k_dim * 2 <= 32 KiB, XOR-swizzled per 16 B unit);
// lane l reads 16 B (8 bf16) per 256-element step with a 16-term fmaf chain,
// then the wave32 butterfly sum — the same reduction seam as the affine GEMMs.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_bf16_gemm_t8(
    const uint16_t* __restrict__ x,   // [tok0..+tokn, k_dim] bf16
    const uint16_t* __restrict__ w,   // [out_dim, k_dim] bf16
    uint16_t* __restrict__ out,       // [tok0..+tokn, out_dim] bf16
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn
) {
    extern __shared__ __align__(16) uint16_t s_x[];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Wave 69C PROMOTED: WMMA 16x16x16 bf16 path when caller launches grid.x = out_dim/16
    // (12.66 -> 5.69 us on conv_proj, max_err 0.000e0 vs scalar; 0 dynamic LDS).
    if (gridDim.x * 8u < out_dim && tokn <= 8u && (k_dim % 128u) == 0u) {
        float* s_part = reinterpret_cast<float*>(s_x);
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4;
        const uint32_t row_w = blockIdx.x * 16u + c;
        const uint16_t* w_row = w + static_cast<uint64_t>(min(row_w, out_dim - 1u)) * k_dim;
        const uint16_t* x_row = x + static_cast<uint64_t>(min(c, tokn - 1u)) * k_dim;
        const uint32_t kbase = wave * (k_dim / 8u);
        const uint32_t nsteps = (k_dim / 8u) / 16u;

        typedef unsigned short ferrite_bf_bf16v8 __attribute__((ext_vector_type(8)));
        typedef float ferrite_bf_f32v8 __attribute__((ext_vector_type(8)));
        ferrite_bf_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t ks = 0u; ks < nsteps; ++ks) {
            const uint32_t kk = kbase + ks * 16u + h * 8u;
            const ferrite_bf_bf16v8 af = *reinterpret_cast<const ferrite_bf_bf16v8*>(x_row + kk);
            const ferrite_bf_bf16v8 bf = *reinterpret_cast<const ferrite_bf_bf16v8*>(w_row + kk);
            raw = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, raw);
        }
        if (h == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j < tokn) s_part[(wave * 8u + j) * 16u + c] = raw[j];
            }
        }
        __syncthreads();
        if (tid < tokn * 16u) {
            const uint32_t m = tid >> 4u;
            const uint32_t col = tid & 15u;
            float sum = s_part[m * 16u + col];
            #pragma unroll
            for (uint32_t wv = 1u; wv < 8u; ++wv) sum += s_part[(wv * 8u + m) * 16u + col];
            if (blockIdx.x * 16u + col < out_dim) {
                out[static_cast<uint64_t>(m) * out_dim + blockIdx.x * 16u + col] = ferrite_f32_to_bf16(sum);
            }
        }
        return;
    }

    // Wave 70C PROMOTED: zero-LDS scalar path reading L1/L2-hot x directly (0 barriers,
    // full occupancy across 64 CUs, 100% bit-exact, 11.2 -> 10.0 us on conv_proj).
    const uint32_t rpb = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * rpb + wave;
    const uint32_t tok0 = ferrite_block_y() * tokn;
    if (row >= out_dim) return;

    const uint16_t* w_row = w + static_cast<uint64_t>(row) * k_dim;
    float acc[8];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
    const uint32_t nsteps = k_dim / 256u;
    uint4 wv = *reinterpret_cast<const uint4*>(w_row + lane * 8u);
    #pragma unroll 1
    for (uint32_t step = 0u; step < nsteps; ++step) {
        const uint32_t e0 = step * 256u + lane * 8u;
        const uint32_t nstep = (step + 1u < nsteps) ? (step + 1u) : (nsteps - 1u);
        const uint4 wv_n = *reinterpret_cast<const uint4*>(w_row + nstep * 256u + lane * 8u);
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
        const float w2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const float w3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
        const float w4 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const float w5 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16));
        const float w6 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const float w7 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16));
        if (tokn == 8u) {
            uint4 xa_cur = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0) * k_dim + e0);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                uint4 xa_nxt;
                if (t + 1u < 8u) {
                    xa_nxt = *reinterpret_cast<const uint4*>(x + (static_cast<uint64_t>(tok0) + t + 1u) * k_dim + e0);
                }
                float a = acc[t];
                a = fmaf(w0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.x & 0xFFFFu)), a);
                a = fmaf(w1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.x >> 16)), a);
                a = fmaf(w2, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.y & 0xFFFFu)), a);
                a = fmaf(w3, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.y >> 16)), a);
                a = fmaf(w4, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.z & 0xFFFFu)), a);
                a = fmaf(w5, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.z >> 16)), a);
                a = fmaf(w6, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.w & 0xFFFFu)), a);
                a = fmaf(w7, ferrite_bf16_to_f32(static_cast<uint16_t>(xa_cur.w >> 16)), a);
                acc[t] = a;
                if (t + 1u < 8u) xa_cur = xa_nxt;
            }
        } else {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t >= tokn) break;
                const uint4 xa = *reinterpret_cast<const uint4*>(x + (static_cast<uint64_t>(tok0) + t) * k_dim + e0);
                float a = acc[t];
                a = fmaf(w0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), a);
                a = fmaf(w1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), a);
                a = fmaf(w2, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), a);
                a = fmaf(w3, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), a);
                a = fmaf(w4, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), a);
                a = fmaf(w5, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), a);
                a = fmaf(w6, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), a);
                a = fmaf(w7, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), a);
                acc[t] = a;
            }
        }
        wv = wv_n;
    }
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = ferrite_df_reduce_sum_dpp(acc[t]);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= tokn) break;
            out[(static_cast<uint64_t>(tok0) + t) * out_dim + row] = ferrite_f32_to_bf16(acc[t]);
        }
    }
}

// ---------------------------------------------------------------- dflash_conv
// Reference `dflash_conv` (hidden 2048, group 16, taps 2, block_size 8):
//   out[t][h] = (f32(base0[h]) + f32(coef[t][off + h/16])) * f32(x[t][h])
//             + (t % block_size >= 1)
//               ? (f32(base1[h]) + f32(coef[t][off + 128 + h/16])) * f32(x[t-1][h]) : 0
// rounded once to bf16 (the reference tap order: acc = term0; acc = acc + term1).
// One 256-thread block per row t; thread tid owns the 8 columns [8tid, 8tid+8),
// which lie wholly inside group tid/2. `out` must not alias `x`. The runner
// passes base already sliced to the prepare half (rows [0, taps*hidden)) or
// the finish half, and coef offset by 0 (prepare) or taps*NG (finish).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_conv_bf16(
    const uint16_t* __restrict__ x,    // [T, 2048] bf16
    const uint16_t* __restrict__ coef, // [T, coef_pitch] bf16, read at its row pitch
    const uint16_t* __restrict__ base, // [2, 2048] bf16 (the selected half)
    uint16_t* __restrict__ out,        // [T, 2048] bf16 (may alias x)
    const uint16_t* __restrict__ res,  // [T, 2048] bf16 residual add (or null)
    int8_t* __restrict__ qi8,          // [T, 2048] fused fwht-i8 out (or null)
    float* __restrict__ qs,            // [T, 16] fused scales (or null)
    uint32_t coef_pitch,               // elements a coef row (512)
    uint32_t coef_off,                 // 0 (prepare) or taps*NG (finish)
    uint32_t ng,                       // hidden / group_size (128)
    uint32_t block_size,               // conv block mask (8)
    const uint16_t* __restrict__ norm_w, // [2048] bf16 fused post-conv rmsnorm weight (or null)
    uint16_t* __restrict__ norm_out,   // [T, 2048] bf16 fused rmsnorm out (or null)
    float eps,
    float wadd
) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t b = tid * 8u;
    const uint64_t rowb = static_cast<uint64_t>(t) * 2048u;
    __shared__ union {
        __align__(16) uint16_t row[2048];
        float ss[8];
    } s_mem;
    const bool do_quant = (qi8 != nullptr);
    const bool do_norm = (norm_w != nullptr);
    const uint32_t g = tid >> 1; // the single group this thread's 8 columns sit in
    const bool tap1 = (t % block_size) >= 1u;

    const float d0 = ferrite_bf16_to_f32(coef[static_cast<uint64_t>(t) * coef_pitch + coef_off + g]);
    const float d1 = tap1
        ? ferrite_bf16_to_f32(coef[static_cast<uint64_t>(t) * coef_pitch + coef_off + ng + g])
        : 0.0f;
    const uint4 x0v = *reinterpret_cast<const uint4*>(x + rowb + b);
    const uint4 b0v = *reinterpret_cast<const uint4*>(base + b);
    const uint4 x1v = tap1 ? *reinterpret_cast<const uint4*>(x + rowb - 2048u + b) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 b1v = tap1 ? *reinterpret_cast<const uint4*>(base + 2048u + b) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t xw[4] = {x0v.x, x0v.y, x0v.z, x0v.w};
    const uint32_t bw[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
    const uint32_t x1w[4] = {x1v.x, x1v.y, x1v.z, x1v.w};
    const uint32_t b1w[4] = {b1v.x, b1v.y, b1v.z, b1v.w};

    uint32_t ow[4];
    float vals[8];
    float ss = 0.0f;
    const uint4 rvv = res
        ? *reinterpret_cast<const uint4*>(res + rowb + b) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t rw[4] = {rvv.x, rvv.y, rvv.z, rvv.w};
    #pragma unroll
    for (uint32_t wd = 0u; wd < 4u; ++wd) {
        uint32_t outw = 0u;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint16_t xh = static_cast<uint16_t>(h ? (xw[wd] >> 16) : (xw[wd] & 0xFFFFu));
            const uint16_t bh = static_cast<uint16_t>(h ? (bw[wd] >> 16) : (bw[wd] & 0xFFFFu));
            // The reference sums the tap terms without FMA contraction
            // (ref_qsa.cpp: "each term rounded as written ... no FMA").
            float acc = __fmul_rn(ferrite_bf16_to_f32(bh) + d0, ferrite_bf16_to_f32(xh));
            if (tap1) {
                const uint16_t x1h = static_cast<uint16_t>(h ? (x1w[wd] >> 16) : (x1w[wd] & 0xFFFFu));
                const uint16_t b1h = static_cast<uint16_t>(h ? (b1w[wd] >> 16) : (b1w[wd] & 0xFFFFu));
                acc = __fadd_rn(acc, __fmul_rn(ferrite_bf16_to_f32(b1h) + d1, ferrite_bf16_to_f32(x1h)));
            }
            // Fused residual: reference rounds the conv output to bf16 first,
            // then adds x and rounds again (conv + add_bf16 in one kernel).
            const float cv = ferrite_bf16_to_f32(ferrite_f32_to_bf16(acc));
            const float fv = res
                ? __fadd_rn(cv, ferrite_bf16_to_f32(static_cast<uint16_t>(h ? (rw[wd] >> 16) : (rw[wd] & 0xFFFFu))))
                : cv;
            const uint16_t fb = ferrite_f32_to_bf16(fv);
            outw |= static_cast<uint32_t>(fb) << (h * 16u);
            if (do_norm) {
                const float fval = ferrite_bf16_to_f32(fb);
                vals[wd * 2u + h] = fval;
                ss += fval * fval;
            }
        }
        ow[wd] = outw;
    }
    uint4 o;
    o.x = ow[0]; o.y = ow[1]; o.z = ow[2]; o.w = ow[3];
    if (out != nullptr) *reinterpret_cast<uint4*>(out + rowb + b) = o;
    if (do_norm) {
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5;
        ss = ferrite_df_reduce_sum_dpp(ss);
        if (lane == 0u) s_mem.ss[wave] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) tot += s_mem.ss[i];
        const float inv = 1.0f / sqrtf(tot / 2048.0f + eps);
        const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + b);
        uint4 no;
        no.x = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[0] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) + wadd)))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[1] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) + wadd))) << 16);
        no.y = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[2] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) + wadd)))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[3] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) + wadd))) << 16);
        no.z = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[4] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) + wadd)))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[5] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)) + wadd))) << 16);
        no.w = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[6] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) + wadd)))
             | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[7] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)) + wadd))) << 16);
        *reinterpret_cast<uint4*>(norm_out + rowb + b) = no;
        return;
    }
    if (!do_quant) return;

    // Fused fwht-128 i8 quantize (bit-identical to ferrite_dflash_fwht_quant_i8:
    // same 128-column blocks, same per-wave amax reduction, same rounding).
    *reinterpret_cast<uint4*>(&s_mem.row[b]) = o;
    __syncthreads();
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;   // 8 waves, 2 blocks of 128 each
    #pragma unroll
    for (uint32_t blk = 0u; blk < 2u; ++blk) {
        const uint32_t off = (blk * 8u + wave) * 128u + lane * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(&s_mem.row[off]);
        float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
        const float amax = ferrite_df_reduce_max_dpp(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint32_t q0 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
        const uint32_t q1 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
        const uint32_t q2 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
        const uint32_t q3 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
        *reinterpret_cast<uint32_t*>(qi8 + rowb + off) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        if (lane == 0u) qs[static_cast<uint64_t>(t) * 16u + blk * 8u + wave] = amax_safe / 127.0f;
    }
}

// ------------------------------------------- batched draft head + per-chunk top-32
// Same AffineU2F16 dot and one-weight-pass structure as
// ferrite_dflash_draft_head_u2_argmax_r4 (grid (ceil(vocab/32), 1), block 256,
// one wave per 4 vocab rows, all 7 token rows per pass), but instead of a
// per-chunk argmax it emits the per-chunk TOP-32 (sorted descending, ties to
// the lower id, reference row_topk's rule): logits round to bf16 first (the
// dlog plane is bf16), the wave stages its 4 bf16-rounded scores, and a rank
// pass counts how many of the chunk's 32 candidates beat each one (ties to
// the lower id). Wave 35B: the width is the rerank ceiling kRerankR = 32
// (rad_block_dflash2.h), so every candidate of the chunk (exactly 32 vocab
// rows) lands in its sorted slot list. Wave 36B kept the 32-wide emission:
// the e2e parity fixture's real logits show one 32-row chunk holding 10 of
// the global top-32 (top variants cluster in vocab-id space), so a top-8 or
// top-16 per-chunk filter is NOT exact. Unfilled slots (id < 0) are dropped
// by ferrite_dflash_topk_merge.
extern "C" __global__ __launch_bounds__(256, 2)
// Wave 47B PROMOTED: low-register restructure of the Wave 44B body
// (ferrite_w47_head_lowr twin, byte-exact): per-token x loads inside an
// unroll-1 word loop, 188 -> 163 VGPR, 0 priv / 0 spills, adjacent A/B
// 1.103x at 7 rows and 1.086x at 28 rows (bit-exact both).
// Wave 52B DEMOTED to probe control: the Wave 47B low-register scalar body,
// kept as `ferrite_w52_head_scalar_ctrl1` for the head A/Bs after the WMMA
// promotion of ferrite_dflash_draft_head_u2_topk_r4.
void ferrite_w52_head_scalar_ctrl1(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            // unroll 1 + per-token loads: only ONE token's two uint4 stay
            // live at a time (8 VGPR) instead of the whole 14-uint4 plane.
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    uint4 xa, xb;
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        float p = psum[0][t];
                        p = fmaf(static_cast<float>((cw0 >>  0u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  2u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  4u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  6u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  8u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 10u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 12u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 14u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 16u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 18u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 20u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 22u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 24u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 26u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 28u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 30u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        p = fmaf(static_cast<float>((cw1 >>  0u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  2u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  4u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  6u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  8u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 10u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 12u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 14u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 16u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 18u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 20u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 22u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 24u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 26u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 28u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 30u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave 48B: 16-wide partial lists. A 16-row vocab chunk holds at most 16
    // of the global top-32, so the Wave 44B 32-wide padding was provably dead
    // weight: halving it halves head write + merge read traffic (C=1 merge
    // 27.8 -> 13.9 MB, C=4 head write 111 -> 55.5 MB). The merge kernel
    // already parameterizes pw.
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// --------------------------------------- Wave 51B PROBE: draft_head x-hoist twin
// Same dot (identical per-(row, token, word) fmaf chains, identical butterfly
// reduce and emission) as ferrite_dflash_draft_head_u2_topk_r4, with the inner
// step loop restructured:
//  * the u2 codes of BOTH vocab rows are unpacked to (float)c - z form ONCE
//    per (step, word) and reused across all 7 token rows (the routed kernel
//    re-unpacks every element for every token: 7x shift/and/cvt/sub);
//  * each token's 32 bf16 x values convert to f32 once per
//    (step, word, token) and feed both row chains (the routed kernel
//    converts inside each row block: 2x cvt per x value).
// Every fmaf operand is numerically identical and the per-(row, token) chain
// order is unchanged, so the partials are BIT-EXACT vs the routed head.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w51_head_xhoist(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 16] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                // Unpack both rows' 16 u2 codes once per (step, word); the
                // values are exactly what the routed kernel computes inline.
                float cf0[16], cf1[16];
                #pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) {
                    cf0[e] = static_cast<float>((cw0 >> (2u * e)) & 3u) - z0;
                    cf1[e] = static_cast<float>((cw1 >> (2u * e)) & 3u) - z1;
                }
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    uint4 xa, xb;
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    float xf[16];
                    xf[0]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu));
                    xf[1]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16));
                    xf[2]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu));
                    xf[3]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16));
                    xf[4]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu));
                    xf[5]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16));
                    xf[6]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu));
                    xf[7]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16));
                    xf[8]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu));
                    xf[9]  = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16));
                    xf[10] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu));
                    xf[11] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16));
                    xf[12] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu));
                    xf[13] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16));
                    xf[14] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu));
                    xf[15] = ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16));
                    {
                        float p = psum[0][t];
                        #pragma unroll
                        for (uint32_t e = 0u; e < 16u; ++e) p = fmaf(cf0[e], xf[e], p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        #pragma unroll
                        for (uint32_t e = 0u; e < 16u; ++e) p = fmaf(cf1[e], xf[e], p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// --------------------------------------- Wave 47B PROBE: draft_head low-register twin
// Same dot (identical per-(row, token, word) fmaf chains, identical butterfly
// reduce and emission) as ferrite_dflash_draft_head_u2_topk_r4, but the x loads
// are restructured: the word loop runs `#pragma unroll 1` and loads each
// token's two uint4 words just before their fmaf chains instead of keeping
// all 14 uint4 (56 VGPR) live across the fully unrolled word body. The
// promoted body needs 188 VGPR = 1 workgroup/CU at 256 threads; this twin
// targets <= 128 VGPR = 2 workgroups/CU (the head is latency/occupancy-bound
// per Waves 39A/40B). Probe only: promoted in place only if the adjacent A/B
// wins bit-exact at 7 AND 28 rows with 0 spills (keep-only-winners).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w47_head_lowr(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            // unroll 1 + per-token loads: only ONE token's two uint4 stay
            // live at a time (8 VGPR) instead of the whole 14-uint4 plane.
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    uint4 xa, xb;
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        float p = psum[0][t];
                        p = fmaf(static_cast<float>((cw0 >>  0u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  2u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  4u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  6u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  8u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 10u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 12u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 14u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 16u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 18u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 20u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 22u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 24u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 26u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 28u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 30u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        p = fmaf(static_cast<float>((cw1 >>  0u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  2u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  4u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  6u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  8u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 10u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 12u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 14u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 16u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 18u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 20u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 22u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 24u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 26u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 28u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 30u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave 48B: 16-wide partial lists. A 16-row vocab chunk holds at most 16
    // of the global top-32, so the Wave 44B 32-wide padding was provably dead
    // weight: halving it halves head write + merge read traffic (C=1 merge
    // 27.8 -> 13.9 MB, C=4 head write 111 -> 55.5 MB). The merge kernel
    // already parameterizes pw.
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// ------------------------------------ Wave 47B PROBE: draft_head low-register twin v2
// Wave 47B second variant: same restructure as ferrite_w47_head_lowr PLUS
// `#pragma unroll 1` on the per-token loop, so the allocator cannot
// software-pipeline all seven token loads back into one live plane.
// Probe only: same keep-only-winners contract.
// Same dot (identical per-(row, token, word) fmaf chains, identical butterfly
// reduce and emission) as ferrite_dflash_draft_head_u2_topk_r4, but the x loads
// are restructured: the word loop runs `#pragma unroll 1` and loads each
// token's two uint4 words just before their fmaf chains instead of keeping
// all 14 uint4 (56 VGPR) live across the fully unrolled word body. The
// promoted body needs 188 VGPR = 1 workgroup/CU at 256 threads; this twin
// targets <= 128 VGPR = 2 workgroups/CU (the head is latency/occupancy-bound
// per Waves 39A/40B). Probe only: promoted in place only if the adjacent A/B
// wins bit-exact at 7 AND 28 rows with 0 spills (keep-only-winners).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w47_head_lowr2(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            // unroll 1 + per-token loads: only ONE token's two uint4 stay
            // live at a time (8 VGPR) instead of the whole 14-uint4 plane.
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                #pragma unroll 1
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    uint4 xa, xb;
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        float p = psum[0][t];
                        p = fmaf(static_cast<float>((cw0 >>  0u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  2u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  4u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  6u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  8u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 10u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 12u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 14u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 16u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 18u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 20u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 22u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 24u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 26u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 28u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 30u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        p = fmaf(static_cast<float>((cw1 >>  0u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  2u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  4u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  6u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  8u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 10u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 12u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 14u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 16u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 18u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 20u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 22u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 24u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 26u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 28u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 30u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave 48B: 16-wide partial lists. A 16-row vocab chunk holds at most 16
    // of the global top-32, so the Wave 44B 32-wide padding was provably dead
    // weight: halving it halves head write + merge read traffic (C=1 merge
    // 27.8 -> 13.9 MB, C=4 head write 111 -> 55.5 MB). The merge kernel
    // already parameterizes pw.
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// ------------------------------------------- Wave 42B PROBE: draft_head token-group twin
// Same dot (identical fmaf chains and butterfly order per token row) and
// the same 32-wide emission as ferrite_dflash_draft_head_u2_topk_r4, but x is
// staged in token groups of 4: block LDS 30464 -> 21504 B, which raises
// LDS-bound occupancy from 2 to 3 blocks/CU. Probe only: routed only if
// the adjacent micro A/B wins bit-exact with 0 spills (keep rule).
extern "C" __global__ __launch_bounds__(256, 3)
void ferrite_w42_head_tg(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    constexpr uint32_t TG = 4u;   // Wave 42B: token-group staging width
    __shared__ __align__(16) uint16_t s_x[TG][2048]; // 16 KiB bf16 staging
    __shared__ float s_wv[8][TMAX][4];
    __shared__ int32_t s_wid[8][TMAX][4];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u; // 64 codes per lane per step

    const uint32_t vbase = chunk * 32u + wave * 4u;
    for (uint32_t t0 = 0u; t0 < t_count; t0 += TG) {
    const uint32_t ng = (t_count - t0 < TG) ? (t_count - t0) : TG;
    const uint32_t vecs = ng * (hidden / 8u);
    for (uint32_t v = tid; v < TG * (hidden / 8u); v += 256u) {
        const uint32_t t = v / (hidden / 8u);
        const uint32_t off = (v - t * (hidden / 8u)) * 8u;
        const uint4 xv = (v < vecs)
            ? *reinterpret_cast<const uint4*>(
                  x + static_cast<uint64_t>(t0 + t) * hidden + off)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_x[t][off ^ (((v >> 3u) & 7u) * 8u)]) = xv;
    }
    __syncthreads();

    {
        float acc[4][TG];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TG; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[4];
            float scr[4], zr[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            const uint32_t k0 = step * 2048u + lane * 64u;
            float psum[4][TG];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TG; ++t) psum[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                uint4 xr[TG * 2];
                const uint32_t kw = (k0 + word * 16u) ^ ((lane & 7u) * 8u);
                const uint32_t kwb = (k0 + word * 16u + 8u) ^ ((lane & 7u) * 8u);
                #pragma unroll
                for (uint32_t t = 0u; t < TG; ++t) {
                    if (t < ng) {
                        xr[2 * t] = *reinterpret_cast<const uint4*>(&s_x[t][kw]);
                        xr[2 * t + 1u] = *reinterpret_cast<const uint4*>(&s_x[t][kwb]);
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t cw = (word == 0u) ? cvr[r].x : (word == 1u) ? cvr[r].y
                                  : (word == 2u) ? cvr[r].z : cvr[r].w;
                    const float z = zr[r];
                    #pragma unroll
                    for (uint32_t t = 0u; t < TG; ++t) {
                        const uint4 xa = xr[2 * t];
                        const uint4 xb = xr[2 * t + 1u];
                        float p = psum[r][t];
                        p = fmaf(static_cast<float>((cw >>  0u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  2u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  4u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  6u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  8u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 10u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 12u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 14u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 16u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 18u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 20u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 22u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 24u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 26u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 28u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 30u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[r][t] = p;
                    }
                }
            }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) {
                        if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                    }
                }
        }
        // Wave tail: bf16-round each row's logit (the dlog seam) and stage.
        // The butterfly reduce runs on the full wave (shfl_xor with diverged
        // lanes is undefined); lane 0 writes LDS, argmax-r4's exact pattern.
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TG; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < ng) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t0 + t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t0 + t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t0 + t][r] = -INFINITY;
                        s_wid[wave][t0 + t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();   // s_x is restaged by the next token group
    }

    // Clear the chunk's 32 slots per token, then rank every candidate against
    // all 32 (descending value, ties to the lower id: row_topk's order) and
    // write the full sorted chunk list (Wave 36B: a per-chunk top-8 filter
    // was measured inexact on real logits — one chunk held 10 of the global
    // top-32 — so the emission stays 32-wide and the merge parallelizes).
    constexpr uint32_t PW = 32u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 32u) {
        const uint32_t t = tid >> 5u, p = tid & 31u;
        const float v = s_wv[p >> 2][t][p & 3u];
        const int32_t id = s_wid[p >> 2][t][p & 3u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 32u; ++q) {
            const float vq = s_wv[q >> 2][t][q & 3u];
            const int32_t iq = s_wid[q >> 2][t][q & 3u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < PW) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}


// --------------------------------- Wave 44B PROBE A: zero-LDS draft head (r4)
// Same geometry and same 32-wide emission as
// ferrite_dflash_draft_head_u2_topk_r4 (one block per 32-row vocab chunk, 8
// waves x 4 rows), but x is read DIRECTLY from global instead of staged in
// 28 KiB of LDS: block LDS drops 30464 -> 2048 B, removing the LDS-bound
// 2 blocks/CU occupancy cap (x is t_count x 4 KiB = 28 KiB max, L1/L2-
// resident after the first wave touches it). Same fmaf chains and butterfly
// order => bit-identical emission. Probe only: promoted IN PLACE into the
// routed kernel only on a clean adjacent A/B win with 0 priv / 0 spills.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w44_head_nolds(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][4];
    __shared__ int32_t s_wid[8][TMAX][4];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 31u) / 32u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u; // 64 codes per lane per step

    const uint32_t vbase = chunk * 32u + wave * 4u;
    {
        float acc[4][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[4];
            float scr[4], zr[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            const uint32_t k0 = step * 2048u + lane * 64u;
            float psum[4][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                uint4 xr[TMAX * 2];
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden + k0 + word * 16u;
                        xr[2 * t] = *reinterpret_cast<const uint4*>(xrow);
                        xr[2 * t + 1u] = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xr[2 * t] = make_uint4(0u, 0u, 0u, 0u);
                        xr[2 * t + 1u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t cw = (word == 0u) ? cvr[r].x : (word == 1u) ? cvr[r].y
                                  : (word == 2u) ? cvr[r].z : cvr[r].w;
                    const float z = zr[r];
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) {
                        const uint4 xa = xr[2 * t];
                        const uint4 xb = xr[2 * t + 1u];
                        float p = psum[r][t];
                        p = fmaf(static_cast<float>((cw >>  0u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  2u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  4u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  6u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  8u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 10u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 12u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 14u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 16u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 18u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 20u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 22u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 24u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 26u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 28u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 30u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[r][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        // Wave tail: bf16-round each row's logit (the dlog seam) and stage.
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t PW = 32u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 32u) {
        const uint32_t t = tid >> 5u, p = tid & 31u;
        const float v = s_wv[p >> 2][t][p & 3u];
        const int32_t id = s_wid[p >> 2][t][p & 3u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 32u; ++q) {
            const float vq = s_wv[q >> 2][t][q & 3u];
            const int32_t iq = s_wid[q >> 2][t][q & 3u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < PW) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// -------------------------------- Wave 44B PROBE B: 2-row/wave zero-LDS head
// Half the rows per wave of the routed r4 head: one block per 16-row vocab
// chunk (grid = ceil(vocab / 16), 256 threads = 8 waves x 2 rows), x read
// directly from global (no LDS staging: 896 B total). acc halves to 14
// floats and the LDS cap disappears, trading a 2x weight-plane re-read for
// occupancy. Emission: each 16-row chunk writes its sorted 16 candidates
// into the first 16 slots of its 32-wide list (ranks 16..31 stay -1); the
// merge kernel skips id < 0 entries, so the global top-32 is unchanged.
// Probe only (keep rule: promote only on a clean adjacent A/B win).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w44_head_r2(
    const uint16_t* __restrict__ x,         // [t_count, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [t_count, n_chunks * 32] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count                        // 1..=7
) {
    constexpr uint32_t TMAX = 7u;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            const uint32_t k0 = step * 2048u + lane * 64u;
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                uint4 xr[TMAX * 2];
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(t) * hidden + k0 + word * 16u;
                        xr[2 * t] = *reinterpret_cast<const uint4*>(xrow);
                        xr[2 * t + 1u] = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xr[2 * t] = make_uint4(0u, 0u, 0u, 0u);
                        xr[2 * t + 1u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    const uint32_t cw = (word == 0u) ? cvr[r].x : (word == 1u) ? cvr[r].y
                                  : (word == 2u) ? cvr[r].z : cvr[r].w;
                    const float z = zr[r];
                    #pragma unroll
                    for (uint32_t t = 0u; t < TMAX; ++t) {
                        const uint4 xa = xr[2 * t];
                        const uint4 xb = xr[2 * t + 1u];
                        float p = psum[r][t];
                        p = fmaf(static_cast<float>((cw >>  0u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  2u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  4u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >>  6u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >>  8u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 10u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 12u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 14u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 16u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 18u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 20u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 22u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 24u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 26u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw >> 28u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw >> 30u) & 3u) - z, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[r][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave 48B: 16-wide partial lists (matches the promoted routed body).
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// --------------------------------------- global top-K merge (row_topk), K = 16 or 32
// One block per (token row, window): merge the window's sorted pw-wide
// partial planes into the global top-out_k (descending, ties to the lower
// id). Each thread merges its strided chunks into its own LDS-register
// top-32 (candidate lists are sorted, so a thread stops a chunk early at the
// first entry its list rejects); the rounds pass then extracts the global
// top-out_k two winners at a time (the global top-2 always sits in the union
// of the per-wave top-2s). Unfilled slots (id < 0) are dropped.
// Wave 35B: out_k = 32 feeds the DraftHeadQ2 rerank (kRerankR); out_k = 16
// is the no-output.weight path.
// ------------------------------------------- Wave 42B: bitonic merge-tree body
// Body of the probe twin ferrite_w42_topk_merge_bt (see the Wave 42B A/B note
// on ferrite_dflash_topk_merge: measured, lost the routed gate-clean A/B, kept
// as probe evidence). Each thread folds its stride
// window of the draft head's 32-wide partial lists into a register
// top-32 (descending, ties to the lower id). The 16-round two-winners-per-
// round extraction (Wave 36B) is replaced by a merge tree over all 256
// per-thread lists: five intra-wave rounds (32 lane lists -> 1, shuffle
// based) then three cross-wave rounds (8 wave lists -> 1, LDS staged).
// Each merge is a bitonic half-cleaner chain (mine desc vs theirs asc ->
// keep the 32 maxima, then five constant-index compare-exchange passes
// finish the bitonic merge). Same total order => bit-identical output;
// measured 1.15x (7 rows) / 1.22x (28 rows) vs the extraction body.
__device__ __forceinline__ void ferrite_w42_merge_tree_body(
    const float* __restrict__ part_val,   // [t_count, n_chunks * pw]
    const int32_t* __restrict__ part_id,  // same shape
    float* __restrict__ cand_val,         // [t_count, gridDim.y * out_k] f32
    int32_t* __restrict__ cand_id,        // same shape
    uint32_t n_chunks,
    uint32_t c0,                          // first chunk of this block's window
    uint32_t cspan,                       // chunks owned by this block's window
    uint32_t out_k,                       // 16 or 32
    uint32_t pw                           // partial list width (32 today)
) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float rlist[32];
    int32_t ridx[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) { rlist[j] = -INFINITY; ridx[j] = 0x7FFFFFFF; }
    __syncthreads();

    // Fold: verbatim ferrite_dflash_topk_merge (Wave 36B) body. Threads stride
    // by blockDim so the per-chunk pw-float lists read fully coalesced,
    // four entries at a time (two 16-entry halves keep live registers low).
    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    for (uint32_t c = w0 + tid; c < w1; c += 256u) {
        const uint64_t base = (static_cast<uint64_t>(t) * n_chunks + c) * pw;
        for (uint32_t h0 = 0u; h0 < pw; h0 += 16u) {
            const uint32_t nh = (pw - h0 < 16u) ? (pw - h0) : 16u;
            float vals[16];
            int32_t ids[16];
            const float4* pv4 = reinterpret_cast<const float4*>(part_val + base + h0);
            const int4* pi4 = reinterpret_cast<const int4*>(part_id + base + h0);
            const uint32_t nvec = nh >> 2u;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (q >= nvec) break;
                const float4 fv = pv4[q];
                const int4 iv = pi4[q];
                vals[q * 4u] = fv.x; vals[q * 4u + 1u] = fv.y;
                vals[q * 4u + 2u] = fv.z; vals[q * 4u + 3u] = fv.w;
                ids[q * 4u] = iv.x; ids[q * 4u + 1u] = iv.y;
                ids[q * 4u + 2u] = iv.z; ids[q * 4u + 3u] = iv.w;
            }
            bool stop = false;
            for (uint32_t j = 0u; j < nh && !stop; ++j) {
                const int32_t id = ids[j];
                if (id < 0) break;
                const float v = vals[j];
                if (v < rlist[31u] || (v == rlist[31u] && id >= ridx[31u])) {
                    stop = true;
                    continue;
                }
                // Wave 42B: constant-index insert. LLVM demoted rlist/ridx
                // to the scratch segment (144 B private, gate FAIL) when any
                // subscript was runtime-variable AND the merge tree kept the
                // code too big for its fold unroll heuristics. The scan is a
                // branch-free count (the list is sorted: p = the number of
                // entries that outrank (v, id)); a branch-chain unroll of
                // the while loop cost ~40 SGPRs in predicate state. The
                // shift+place is an unrolled constant-index select ladder.
                // Same total order => bit-identical lists.
                uint32_t p = 0u;
                #pragma unroll
                for (uint32_t q = 0u; q < 32u; ++q) {
                    if (!(v > rlist[q] || (v == rlist[q] && id < ridx[q]))) ++p;
                }
                #pragma unroll
                for (uint32_t q = 31u; q >= 1u; --q) {
                    if (q > p) { rlist[q] = rlist[q - 1u]; ridx[q] = ridx[q - 1u]; }
                    else if (q == p) { rlist[q] = v; ridx[q] = id; }
                }
                if (p == 0u) { rlist[0] = v; ridx[0] = id; }
            }
        }
    }
    __syncthreads();

    // Merge tree over all 256 per-thread lists (each thread owns one
    // 32-entry descending-sorted list in registers). Phase A (5 rounds)
    // folds each wave's 32 lane lists into lane 0's list via SHUFFLES
    // (wave-local: reader lane l merges against writer lane l+npair's
    // list; writers never merge, so source lists are stable while
    // pulled). Phase B (3 rounds) folds the 8 wave lists into thread 0's
    // list through LDS staging (4 slots x 33 floats x (val,id) = 1056 B;
    // only lane 0 of each wave touches it). Each merge: the bitonic
    // concat is (mine desc, theirs asc); the half-cleaner pairs position
    // i with i+32, i.e. mine[i] with theirs[31-i], keeping the larger;
    // then five constant-index compare-exchange passes (h = 16,8,4,2,1)
    // finish the bitonic merge.
    __shared__ __align__(16) float s_mv[4][36];
    __shared__ __align__(16) int32_t s_mi[4][36];

    // beats(b, a): b outranks a (value desc, ties to the lower id).
    #define FERRITE_BEATS(vb, ib, va, ia) ((vb) > (va) || ((vb) == (va) && (ib) < (ia)))

    // Bitonic finish passes: my 32-entry list (kept maxima) is bitonic;
    // five constant-index compare-exchange passes sort it descending.
    #define FERRITE_BITONIC32()                                                          \
        _Pragma("unroll") for (uint32_t h = 16u; h >= 1u; h >>= 1u) {                 \
            _Pragma("unroll") for (uint32_t i = 0u; i < 32u; ++i) {                    \
                if ((i & h) != 0u) continue;   /* pair (i, i|h) */                     \
                const uint32_t j = i | h;                                              \
                if (FERRITE_BEATS(rlist[j], ridx[j], rlist[i], ridx[i])) {                  \
                    const float tv = rlist[i]; const int32_t ti = ridx[i];              \
                    rlist[i] = rlist[j]; ridx[i] = ridx[j];                             \
                    rlist[j] = tv; ridx[j] = ti;                                        \
                }                                                                      \
            }                                                                          \
        }

    // Phase A: intra-wave, 32 lane lists -> lane 0 (5 shuffle rounds).
    // Pull and apply interleave with a FULL mask (all lanes execute every
    // __shfl_sync, keeping it defined); only readers (lane < npair) apply.
    // Readers are never pull sources this round (sources are lanes
    // npair..2*npair-1), so updating rlist[i] right after the pull cannot
    // corrupt another lane's pending pull — and it drops the 64-register
    // pull buffer that spilled the SGPR budget.
    // theirs_asc[i] = theirs_desc[31-i]: pull the writer's entry 31-i.
    // unroll 1 on the round loops: the merge is latency-bound, not
    // unroll-bound, and the smaller code keeps the fold's register
    // promotion cheap (full unroll pushed VGPR to 198 = 1 block/CU).
    #pragma unroll 1
    for (uint32_t round = 0u; round < 5u; ++round) {
        const uint32_t npair = 16u >> round;
        const uint32_t src = lane + npair;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float bv = __shfl_sync(0xffffffffffffffffull, rlist[31u - i], src);
            const int32_t bi = __shfl_sync(0xffffffffffffffffull, ridx[31u - i], src);
            if (lane < npair && FERRITE_BEATS(bv, bi, rlist[i], ridx[i])) {
                rlist[i] = bv;
                ridx[i] = bi;
            }
        }
        if (lane < npair) {
            FERRITE_BITONIC32();
        }
    }

    // Phase B: cross-wave, 8 wave lists (each held by that wave's lane 0)
    // -> thread 0 (3 LDS-staged rounds). Writers stage ASCENDING as
    // vector ops (slot[31-i] = rlist[i]); the reader's half-cleaner reads
    // slot[i]. float4 staging keeps the LDS op count low and the SGPR
    // address state minimal (the scalar ladder pushed SGPRs to 107).
    #pragma unroll 1
    for (uint32_t round = 0u; round < 3u; ++round) {
        const uint32_t npair = 4u >> round;
        if (lane == 0u && wave >= npair && wave < 2u * npair) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                // ascending: slot[j] = rlist[31-j]
                *reinterpret_cast<float4*>(&s_mv[wave - npair][t * 4u]) =
                    make_float4(rlist[31u - t * 4u], rlist[30u - t * 4u],
                                rlist[29u - t * 4u], rlist[28u - t * 4u]);
                *reinterpret_cast<int4*>(&s_mi[wave - npair][t * 4u]) =
                    make_int4(ridx[31u - t * 4u], ridx[30u - t * 4u],
                              ridx[29u - t * 4u], ridx[28u - t * 4u]);
            }
        }
        __syncthreads();
        if (lane == 0u && wave < npair) {
            #pragma unroll
            for (uint32_t q = 0u; q < 8u; ++q) {
                const float4 fv = *reinterpret_cast<const float4*>(&s_mv[wave][q * 4u]);
                const int4 iv = *reinterpret_cast<const int4*>(&s_mi[wave][q * 4u]);
                const uint32_t i = q * 4u;
                if (FERRITE_BEATS(fv.x, iv.x, rlist[i + 0u], ridx[i + 0u])) { rlist[i + 0u] = fv.x; ridx[i + 0u] = iv.x; }
                if (FERRITE_BEATS(fv.y, iv.y, rlist[i + 1u], ridx[i + 1u])) { rlist[i + 1u] = fv.y; ridx[i + 1u] = iv.y; }
                if (FERRITE_BEATS(fv.z, iv.z, rlist[i + 2u], ridx[i + 2u])) { rlist[i + 2u] = fv.z; ridx[i + 2u] = iv.z; }
                if (FERRITE_BEATS(fv.w, iv.w, rlist[i + 3u], ridx[i + 3u])) { rlist[i + 3u] = fv.w; ridx[i + 3u] = iv.w; }
            }
            FERRITE_BITONIC32();
        }
        __syncthreads();
    }

    // Thread 0 holds the block's top-32; emit the row.
    if (tid == 0u) {
        const uint64_t orow =
            (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k;
        for (uint32_t k = 0u; k < out_k; ++k) {
            cand_val[orow + k] = rlist[k];
            cand_id[orow + k] = (ridx[k] == 0x7FFFFFFF) ? -1 : ridx[k];
        }
    }
    #undef FERRITE_BITONIC32
    #undef FERRITE_BEATS
}

// Wave 36B: two-stage parallel reduction (the single-block serial fold is
// what regressed draft_ms 2.64 -> 3.11 in Wave 35B). Stage 1 runs grid
// (rows, G) over the draft head's 32-wide partials (cspan chunks per
// window, all 64 CUs busy) and writes G 32-wide window lists; stage 2 runs
// grid (rows, 1) over the window lists. Exact for any input: a global
// top-out_k entry has at most out_k - 1 entries above it in its own window,
// so it survives every intermediate top-32 fold.
// Wave 42B A/B: the bitonic merge tree above stays PROBE-ONLY. Measured
// adjacent in-binary: the merge tree beat this extraction body only while
// rlist lived in the scratch segment (0.354 vs 0.410 ms at 7 rows, 0.371
// vs 0.451 at 28) which violates the zero-private gate; the gate-clean
// register-resident variant is SLOWER than this body (0.467 vs 0.410 at
// 7 rows, 0.497 vs 0.431 routed C=1 stage). Keep-only-winners: routed
// body unchanged, twin kept compiled as probe evidence.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_topk_merge(
    const float* __restrict__ part_val,   // [t_count, n_chunks * pw] (+ [t_count, n_chunks] cmax if pw bit31 set)
    const int32_t* __restrict__ part_id,  // same shape
    float* __restrict__ cand_val,         // [t_count, gridDim.y * out_k] f32
    int32_t* __restrict__ cand_id,        // same shape
    uint32_t n_chunks,
    uint32_t c0,                          // first chunk of this block's window
    uint32_t cspan,                       // chunks owned by this block's window
    uint32_t out_k,                       // 16 or 32
    uint32_t pw_in                        // partial list width (low 16) | bit31 = cmax fast path
) {
    (void)n_chunks;
    const uint32_t pw = pw_in & 0xFFFFu;
    const bool use_cmax = (pw_in & 0x80000000u) != 0u;
    const bool listed_ids = (pw_in & 0x40000000u) != 0u;
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    __shared__ uint32_t s_hits[256];
    __shared__ uint32_t s_nhits;
    __shared__ float s_thr_v;

    auto beats = [](float vb, int32_t ib, float va, int32_t ia) -> bool {
        return vb > va || (vb == va && ib < ia);
    };
    auto cross_wave_top32 = [&](float& my_v, int32_t& my_i) {
        #pragma unroll
        for (uint32_t stride = 4u; stride >= 1u; stride >>= 1u) {
            const uint32_t off = (stride == 4u) ? 0u : ((stride == 2u) ? 128u : 192u);
            if (wave >= stride && wave < 2u * stride) {
                s_v[off + (wave - stride) * 32u + lane] = my_v;
                s_i[off + (wave - stride) * 32u + lane] = my_i;
            }
            __syncthreads();
            if (wave < stride) {
                const float pv = s_v[off + wave * 32u + (31u - lane)];
                const int32_t pi = s_i[off + wave * 32u + (31u - lane)];
                if (beats(pv, pi, my_v, my_i)) { my_v = pv; my_i = pi; }
                #define FERRITE_CW_STAGE(H)                                                  \
                    {                                                                    \
                        const float qv = ferrite_df_xor_f<H>(my_v);                          \
                        const int32_t qi = ferrite_df_xor_i32<H>(my_i);                      \
                        const bool take = ((lane & (H)) == 0u)                           \
                            ? beats(qv, qi, my_v, my_i)                                  \
                            : beats(my_v, my_i, qv, qi);                                 \
                        if (take) { my_v = qv; my_i = qi; }                              \
                    }
                FERRITE_CW_STAGE(16u);
                FERRITE_CW_STAGE(8u);
                FERRITE_CW_STAGE(4u);
                FERRITE_CW_STAGE(2u);
                FERRITE_CW_STAGE(1u);
                #undef FERRITE_CW_STAGE
            }
        }
    };

    if (!use_cmax && !listed_ids && cspan <= 32u && pw == out_k && out_k <= 32u) {
        if (cspan <= 16u) {
            // Wave 70C/74B PROMOTED: Stage-2 bitonic tree (cspan <= 16: 1 or 2 sorted lists per wave).
            float my_v = -INFINITY;
            int32_t my_i = 0x7FFFFFFF;
            if (wave < cspan && lane < pw) {
                const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + c0 + wave) * pw + lane;
                const int32_t lid = part_id[o];
                if (lid >= 0 && lid != 0x7FFFFFFF) {
                    my_v = part_val[o];
                    my_i = lid;
                }
            }
            if (wave + 8u < cspan) {
                float nv = -INFINITY;
                int32_t ni = 0x7FFFFFFF;
                if (lane < pw) {
                    const uint64_t o = (static_cast<uint64_t>(t) * n_chunks + c0 + wave + 8u) * pw + lane;
                    const int32_t lid = part_id[o];
                    if (lid >= 0 && lid != 0x7FFFFFFF) {
                        nv = part_val[o];
                        ni = lid;
                    }
                }
                const float brev_v = __shfl_xor(nv, 31, 32);
                const int32_t brev_i = __shfl_xor(ni, 31, 32);
                if (beats(brev_v, brev_i, my_v, my_i)) { my_v = brev_v; my_i = brev_i; }
                #define FERRITE_S2_MRG(H) \
                    { \
                        const float pv = ferrite_df_xor_f<H>(my_v); \
                        const int32_t pi = ferrite_df_xor_i32<H>(my_i); \
                        const bool take_p = ((lane & (H)) == 0u) ? beats(pv, pi, my_v, my_i) : beats(my_v, my_i, pv, pi); \
                        if (take_p) { my_v = pv; my_i = pi; } \
                    }
                FERRITE_S2_MRG(16u);
                FERRITE_S2_MRG(8u);
                FERRITE_S2_MRG(4u);
                FERRITE_S2_MRG(2u);
                FERRITE_S2_MRG(1u);
                #undef FERRITE_S2_MRG
            }
            cross_wave_top32(my_v, my_i);
            if (wave == 0u && lane < out_k) {
                const uint64_t o = (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + lane;
                cand_val[o] = my_v;
                cand_id[o] = (my_i == 0x7FFFFFFF) ? -1 : my_i;
            }
            return;
        }
        const uint32_t n = cspan * pw;
        for (uint32_t e = tid; e < n; e += 256u) {
            const uint64_t o =
                (static_cast<uint64_t>(t) * n_chunks + c0 + e / pw) * pw + (e % pw);
            s_v[e] = part_val[o];
            s_i[e] = (part_id[o] == 0x7FFFFFFF) ? -1 : part_id[o];
        }
        __syncthreads();
        for (uint32_t e = tid; e < n; e += 256u) {
            const float v = s_v[e];
            const int32_t id = s_i[e];
            uint32_t rank = 0u;
            uint32_t nvalid = 0u;
            for (uint32_t q = 0u; q < n; ++q) {
                const int32_t iq = s_i[q];
                if (iq >= 0) ++nvalid;
                if (s_v[q] > v || (s_v[q] == v && iq < id)) ++rank;
            }
            if (id < 0) {
                rank = nvalid;
                for (uint32_t q = 0u; q < e; ++q) {
                    if (s_i[q] < 0) ++rank;
                }
            }
            if (rank < out_k) {
                const uint64_t o =
                    (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + rank;
                cand_val[o] = v;
                cand_id[o] = id;
            }
        }
        return;
    }

    float my_v = -INFINITY;
    int32_t my_i = 0x7FFFFFFF;

    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    const uint64_t row_base = static_cast<uint64_t>(t) * n_chunks;

    if (use_cmax) {
        const float* cmax =
            part_val + static_cast<uint64_t>(gridDim.x) * n_chunks * pw + row_base;
        float tmax = -INFINITY;
        #pragma unroll 4
        for (uint32_t c = w0 + tid; c < w1; c += 256u) {
            tmax = fmaxf(tmax, cmax[c]);
        }
        // Wave 70C PROMOTED: bitonic threshold selection (eliminates O(256^2) LDS loops).
        float tv = tmax;
        int32_t ti = static_cast<int32_t>(tid);
        #define FERRITE_BM_STEP(K, J)                                                      \
            {                                                                          \
                const float pv = ferrite_df_xor_f<J>(tv);                                  \
                const int32_t pi = ferrite_df_xor_i32<J>(ti);                              \
                const bool dir = ((lane & (K)) == 0u);                                 \
                const bool swap = dir                                                  \
                    ? (((lane & (J)) == 0u) ? beats(pv, pi, tv, ti) : beats(tv, ti, pv, pi)) \
                    : (((lane & (J)) == 0u) ? beats(tv, ti, pv, pi) : beats(pv, pi, tv, ti));\
                if (swap) { tv = pv; ti = pi; }                                        \
            }
        FERRITE_BM_STEP(2u, 1u);
        FERRITE_BM_STEP(4u, 2u); FERRITE_BM_STEP(4u, 1u);
        FERRITE_BM_STEP(8u, 4u); FERRITE_BM_STEP(8u, 2u); FERRITE_BM_STEP(8u, 1u);
        FERRITE_BM_STEP(16u, 8u); FERRITE_BM_STEP(16u, 4u); FERRITE_BM_STEP(16u, 2u); FERRITE_BM_STEP(16u, 1u);
        FERRITE_BM_STEP(32u, 16u); FERRITE_BM_STEP(32u, 8u); FERRITE_BM_STEP(32u, 4u); FERRITE_BM_STEP(32u, 2u); FERRITE_BM_STEP(32u, 1u);
        #undef FERRITE_BM_STEP
        if (tid == 0u) s_nhits = 0u;
        cross_wave_top32(tv, ti);
        if (wave == 0u && lane == (out_k - 1u)) s_thr_v = tv;
        __syncthreads();
        const float thr_v = s_thr_v;
        #pragma unroll 4
        for (uint32_t c = w0 + tid; c < w1; c += 256u) {
            if (cmax[c] > -INFINITY && cmax[c] >= thr_v) {
                const uint32_t idx = atomicAdd(&s_nhits, 1u);
                if (idx < 256u) s_hits[idx] = c;
            }
        }
        __syncthreads();

        auto merge_chunk_cmax = [&](uint32_t chit) {
            float nv = -INFINITY;
            int32_t ni = 0x7FFFFFFF;
            if (pw <= 16u) {
                if (lane >= 16u && (lane - 16u) < pw) {
                    const uint64_t off = (row_base + chit) * pw + (lane - 16u);
                    const uint16_t b16 = reinterpret_cast<const uint16_t*>(part_val)[off];
                    if (b16 != 0xFF80u) {
                        const uint64_t vidx = chit * pw + (lane - 16u);
                        const int32_t lid = listed_ids ? part_id[vidx] : static_cast<int32_t>(vidx);
                        if (lid >= 0) {
                            nv = ferrite_bf16_to_f32(b16);
                            ni = lid;
                        } else {
                            nv = -INFINITY;
                        }
                    }
                }
                #define FERRITE_CM16_STEP(K, J)                                                \
                    {                                                                      \
                        const float pv = ferrite_df_xor_f<J>(nv);                              \
                        const int32_t pi = ferrite_df_xor_i32<J>(ni);                          \
                        const bool dir = ((lane & (K)) == 0u);                             \
                        const bool swap = dir                                              \
                            ? (((lane & (J)) == 0u) ? beats(pv, pi, nv, ni) : beats(nv, ni, pv, pi)) \
                            : (((lane & (J)) == 0u) ? beats(nv, ni, pv, pi) : beats(pv, pi, nv, ni));\
                        if (swap) { nv = pv; ni = pi; }                                    \
                    }
                FERRITE_CM16_STEP(2u, 1u);
                FERRITE_CM16_STEP(4u, 2u); FERRITE_CM16_STEP(4u, 1u);
                FERRITE_CM16_STEP(8u, 4u); FERRITE_CM16_STEP(8u, 2u); FERRITE_CM16_STEP(8u, 1u);
                FERRITE_CM16_STEP(16u, 8u); FERRITE_CM16_STEP(16u, 4u); FERRITE_CM16_STEP(16u, 2u); FERRITE_CM16_STEP(16u, 1u);
                #undef FERRITE_CM16_STEP
                if (beats(nv, ni, my_v, my_i)) { my_v = nv; my_i = ni; }
            } else {
                if (lane < pw) {
                    const uint64_t off = (row_base + chit) * pw + lane;
                    const int32_t lid = part_id[off];
                    if (lid >= 0 && lid != 0x7FFFFFFF) { nv = part_val[off]; ni = lid; }
                }
                #pragma unroll
                for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
                    #pragma unroll
                    for (uint32_t j = k >> 1u; j >= 1u; j >>= 1u) {
                        const float pv = __shfl_xor(nv, j, 32);
                        const int32_t pi = __shfl_xor(ni, j, 32);
                        const bool dir = ((lane & k) == 0u);
                        const bool swap = dir
                            ? (((lane & j) == 0u) ? beats(pv, pi, nv, ni) : beats(nv, ni, pv, pi))
                            : (((lane & j) == 0u) ? beats(nv, ni, pv, pi) : beats(pv, pi, nv, ni));
                        if (swap) { nv = pv; ni = pi; }
                    }
                }
                const float brev_v = __shfl_xor(nv, 31, 32);
                const int32_t brev_i = __shfl_xor(ni, 31, 32);
                if (beats(brev_v, brev_i, my_v, my_i)) { my_v = brev_v; my_i = brev_i; }
            }
            #define FERRITE_MRG_STEP(H)                                                      \
                {                                                                        \
                    const float pv = ferrite_df_xor_f<H>(my_v);                              \
                    const int32_t pi = ferrite_df_xor_i32<H>(my_i);                          \
                    const bool take_p = ((lane & (H)) == 0u)                             \
                        ? beats(pv, pi, my_v, my_i)                                      \
                        : beats(my_v, my_i, pv, pi);                                     \
                    if (take_p) { my_v = pv; my_i = pi; }                                \
                }
            FERRITE_MRG_STEP(16u);
            FERRITE_MRG_STEP(8u);
            FERRITE_MRG_STEP(4u);
            FERRITE_MRG_STEP(2u);
            FERRITE_MRG_STEP(1u);
            #undef FERRITE_MRG_STEP
        };

        const uint32_t nhits = s_nhits;
        if (nhits <= 256u) {
            for (uint32_t hi = wave; hi < nhits; hi += 8u) merge_chunk_cmax(s_hits[hi]);
        } else {
            for (uint32_t cbase = w0 + wave * 32u; cbase < w1; cbase += 256u) {
                const uint32_t c = cbase + lane;
                float cv = (c < w1) ? cmax[c] : -INFINITY;
                float tv2 = __shfl(my_v, 31);
                uint32_t mask = static_cast<uint32_t>(__ballot((c < w1) && (cv > -INFINITY) && (cv >= tv2)));
                while (mask != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                    mask &= (mask - 1u);
                    tv2 = __shfl(my_v, 31);
                    if (__shfl(cv, bit) < tv2) continue;
                    merge_chunk_cmax(cbase + bit);
                }
            }
        }
        __syncthreads();
        cross_wave_top32(my_v, my_i);
        if (wave == 0u && lane < out_k) {
            const uint64_t o = (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + lane;
            cand_val[o] = my_v;
            cand_id[o] = (my_i == 0x7FFFFFFF) ? -1 : my_i;
        }
        return;
    }

    for (uint32_t cbase = w0 + wave * 32u; cbase < w1; cbase += 256u) {
        const uint32_t c = cbase + lane;
        float cv = -INFINITY;
        int32_t ci = -1;
        if (c < w1) {
            const uint64_t off = (row_base + c) * pw;
            cv = part_val[off];
            ci = part_id[off];
        }
        float tv = __shfl(my_v, 31);
        int32_t ti = __shfl(my_i, 31);
        uint32_t mask = static_cast<uint32_t>(
            __ballot((c < w1) && (ci >= 0) && (ci != 0x7FFFFFFF) && beats(cv, ci, tv, ti)));
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
            mask &= (mask - 1u);
            const uint32_t chit = cbase + bit;
            tv = __shfl(my_v, 31);
            ti = __shfl(my_i, 31);
            const float hmax_v = __shfl(cv, bit);
            const int32_t hmax_i = __shfl(ci, bit);
            if (!beats(hmax_v, hmax_i, tv, ti)) continue;

            float nv = -INFINITY;
            int32_t ni = 0x7FFFFFFF;
            if (lane < pw) {
                const uint64_t off = (row_base + chit) * pw + lane;
                const int32_t lid = part_id[off];
                if (lid >= 0 && lid != 0x7FFFFFFF) {
                    nv = part_val[off];
                    ni = lid;
                }
            }
            const float brev_v = __shfl_xor(nv, 31, 32);
            const int32_t brev_i = __shfl_xor(ni, 31, 32);
            if (beats(brev_v, brev_i, my_v, my_i)) {
                my_v = brev_v;
                my_i = brev_i;
            }
            #define FERRITE_FALLBACK_MRG(H)                                                  \
                {                                                                        \
                    const float pv = ferrite_df_xor_f<H>(my_v);                              \
                    const int32_t pi = ferrite_df_xor_i32<H>(my_i);                          \
                    const bool take_p = ((lane & (H)) == 0u)                             \
                        ? beats(pv, pi, my_v, my_i)                                      \
                        : beats(my_v, my_i, pv, pi);                                     \
                    if (take_p) { my_v = pv; my_i = pi; }                                \
                }
            FERRITE_FALLBACK_MRG(16u);
            FERRITE_FALLBACK_MRG(8u);
            FERRITE_FALLBACK_MRG(4u);
            FERRITE_FALLBACK_MRG(2u);
            FERRITE_FALLBACK_MRG(1u);
            #undef FERRITE_FALLBACK_MRG
        }
    }

    // Wave 87: replace the O(256^2) LDS rank scan on the non-cmax path (hit
    // by FERRITE_DF_DRAFT_VOCAB=1 Stage-1 merge) with the exact DPP cross-wave
    // bitonic top-32 reduction.
    cross_wave_top32(my_v, my_i);
    if (wave == 0u && lane < out_k) {
        const uint64_t o = (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + lane;
        cand_val[o] = my_v;
        cand_id[o] = (my_i == 0x7FFFFFFF) ? -1 : my_i;
    }
}

// ------------------------------------------- Wave 61B PROBE: wave-bitonic Stage-1 merge
// Re-body of the routed ferrite_dflash_topk_merge GENERAL path (the two-stage
// Stage 1 shape cspan=970/pw=16/out_k=32 at C=1): the 16-round extraction
// epilogue (every round scans all 256 per-thread lists, ~130 us/block) is
// replaced by (A) a wave-local bitonic top-32: five shuffle rounds merge
// each wave's 32 lane lists into lane 0 (Wave 42B probe Phase A verbatim),
// then (B) ONE parallel rank-select pass: the 8 wave lists (256 entries)
// are staged in LDS and every thread counts its entry's global rank
// (Wave 59B stage-2 rule verbatim: value desc, id asc, unfilled padding
// placed after the valid entries in list order). Zero serial rounds, zero
// per-round barriers. The fold is the routed body verbatim (per-thread
// top-32 lists, same order). Exact: a global top-out_k entry has at most
// out_k-1 <= 31 entries above it at every level, so it survives the
// per-thread and per-wave top-32 folds and lands in the rank pool.
// Promote IN PLACE only on a clean adjacent A/B win, bit-exact.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w61_merge_s1_bt(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    uint32_t n_chunks,
    uint32_t c0,
    uint32_t cspan,
    uint32_t out_k,
    uint32_t pw)
{
    (void)n_chunks;
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Stage-2 fast path: verbatim routed (rank-select over <= 1024 entries).
    if (cspan <= 32u && pw == out_k && out_k <= 32u) {
        const uint32_t n = cspan * pw;
        __shared__ float s_v[1024];
        __shared__ int32_t s_i[1024];
        for (uint32_t e = tid; e < n; e += 256u) {
            const uint64_t o =
                (static_cast<uint64_t>(t) * n_chunks + c0 + e / pw) * pw + (e % pw);
            s_v[e] = part_val[o];
            s_i[e] = (part_id[o] == 0x7FFFFFFF) ? -1 : part_id[o];
        }
        __syncthreads();
        for (uint32_t e = tid; e < n; e += 256u) {
            const float v = s_v[e];
            const int32_t id = s_i[e];
            uint32_t rank = 0u;
            uint32_t nvalid = 0u;
            for (uint32_t q = 0u; q < n; ++q) {
                const int32_t iq = s_i[q];
                if (iq >= 0) ++nvalid;
                if (s_v[q] > v || (s_v[q] == v && iq < id)) ++rank;
            }
            if (id < 0) {
                rank = nvalid;
                for (uint32_t q = 0u; q < e; ++q) {
                    if (s_i[q] < 0) ++rank;
                }
            }
            if (rank < out_k) {
                const uint64_t o =
                    (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + rank;
                cand_val[o] = v;
                cand_id[o] = id;
            }
        }
        return;
    }

    float rlist[32];
    int32_t ridx[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) { rlist[j] = -INFINITY; ridx[j] = 0x7FFFFFFF; }
    __syncthreads();

    // Fold: verbatim routed body (vectorized per-chunk staging, sorted-list
    // early-out, while-scan insert).
    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    for (uint32_t c = w0 + tid; c < w1; c += 256u) {
        const uint64_t base = (static_cast<uint64_t>(t) * n_chunks + c) * pw;
        for (uint32_t h0 = 0u; h0 < pw; h0 += 16u) {
            const uint32_t nh = (pw - h0 < 16u) ? (pw - h0) : 16u;
            float vals[16];
            int32_t ids[16];
            const float4* pv4 = reinterpret_cast<const float4*>(part_val + base + h0);
            const int4* pi4 = reinterpret_cast<const int4*>(part_id + base + h0);
            const uint32_t nvec = nh >> 2u;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (q >= nvec) break;
                const float4 fv = pv4[q];
                const int4 iv = pi4[q];
                vals[q * 4u] = fv.x; vals[q * 4u + 1u] = fv.y;
                vals[q * 4u + 2u] = fv.z; vals[q * 4u + 3u] = fv.w;
                ids[q * 4u] = iv.x; ids[q * 4u + 1u] = iv.y;
                ids[q * 4u + 2u] = iv.z; ids[q * 4u + 3u] = iv.w;
            }
            bool stop = false;
            for (uint32_t j = 0u; j < nh && !stop; ++j) {
                const int32_t id = ids[j];
                if (id < 0) break;
                const float v = vals[j];
                if (v < rlist[31u] || (v == rlist[31u] && id >= ridx[31u])) {
                    stop = true;
                    continue;
                }
                uint32_t p = 0u;
                while (p < 32u && !(v > rlist[p] || (v == rlist[p] && id < ridx[p]))) ++p;
                for (uint32_t q = 31u; q > p; --q) { rlist[q] = rlist[q - 1u]; ridx[q] = ridx[q - 1u]; }
                rlist[p] = v;
                ridx[p] = id;
            }
        }
    }
    __syncthreads();

    // beats(b, a): b outranks a (value desc, ties to the lower id).
    #define FERRITE_BEATS(vb, ib, va, ia) ((vb) > (va) || ((vb) == (va) && (ib) < (ia)))

    // Bitonic finish passes: my 32-entry list (kept maxima) is bitonic;
    // five constant-index compare-exchange passes sort it descending.
    #define FERRITE_BITONIC32()                                                          \
        _Pragma("unroll") for (uint32_t h = 16u; h >= 1u; h >>= 1u) {                 \
            _Pragma("unroll") for (uint32_t i = 0u; i < 32u; ++i) {                    \
                if ((i & h) != 0u) continue;   /* pair (i, i|h) */                     \
                const uint32_t j = i | h;                                              \
                if (FERRITE_BEATS(rlist[j], ridx[j], rlist[i], ridx[i])) {                  \
                    const float tv = rlist[i]; const int32_t ti = ridx[i];              \
                    rlist[i] = rlist[j]; ridx[i] = ridx[j];                             \
                    rlist[j] = tv; ridx[j] = ti;                                        \
                }                                                                      \
            }                                                                          \
        }

    // Phase A (Wave 42B probe verbatim): intra-wave, 32 lane lists -> lane 0
    // (5 shuffle rounds; full-mask pulls, only lanes < npair apply).
    #pragma unroll 1
    for (uint32_t round = 0u; round < 5u; ++round) {
        const uint32_t npair = 16u >> round;
        const uint32_t src = lane + npair;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float bv = __shfl_sync(0xffffffffffffffffull, rlist[31u - i], src);
            const int32_t bi = __shfl_sync(0xffffffffffffffffull, ridx[31u - i], src);
            if (lane < npair && FERRITE_BEATS(bv, bi, rlist[i], ridx[i])) {
                rlist[i] = bv;
                ridx[i] = bi;
            }
        }
        if (lane < npair) {
            FERRITE_BITONIC32();
        }
    }

    // Phase B: stage the 8 wave top-32 lists (lane 0 of each wave) into LDS,
    // then ONE parallel rank pass: thread e counts its entry's global rank
    // against the 256 pool entries (same rule and padding emulation as the
    // stage-2 fast path above).
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            s_v[wave * 32u + q * 4u + 0u] = rlist[q * 4u + 0u];
            s_v[wave * 32u + q * 4u + 1u] = rlist[q * 4u + 1u];
            s_v[wave * 32u + q * 4u + 2u] = rlist[q * 4u + 2u];
            s_v[wave * 32u + q * 4u + 3u] = rlist[q * 4u + 3u];
            s_i[wave * 32u + q * 4u + 0u] = (ridx[q * 4u + 0u] == 0x7FFFFFFF) ? -1 : ridx[q * 4u + 0u];
            s_i[wave * 32u + q * 4u + 1u] = (ridx[q * 4u + 1u] == 0x7FFFFFFF) ? -1 : ridx[q * 4u + 1u];
            s_i[wave * 32u + q * 4u + 2u] = (ridx[q * 4u + 2u] == 0x7FFFFFFF) ? -1 : ridx[q * 4u + 2u];
            s_i[wave * 32u + q * 4u + 3u] = (ridx[q * 4u + 3u] == 0x7FFFFFFF) ? -1 : ridx[q * 4u + 3u];
        }
    }
    __syncthreads();
    {
        const float v = s_v[tid];
        const int32_t id = s_i[tid];
        uint32_t rank = 0u;
        uint32_t nvalid = 0u;
        for (uint32_t q = 0u; q < 256u; ++q) {
            const int32_t iq = s_i[q];
            if (iq >= 0) ++nvalid;
            if (s_v[q] > v || (s_v[q] == v && iq < id)) ++rank;
        }
        if (id < 0) {
            rank = nvalid;
            for (uint32_t q = 0u; q < tid; ++q) {
                if (s_i[q] < 0) ++rank;
            }
        }
        if (rank < out_k) {
            const uint64_t o =
                (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k + rank;
            cand_val[o] = v;
            cand_id[o] = id;
        }
    }
    #undef FERRITE_BITONIC32
    #undef FERRITE_BEATS
}

// ------------------------------------------- Wave 48B PROBE: branch-free-insert merge
// Routed ferrite_dflash_topk_merge body with the while-scan insert replaced
// by the Wave 42B constant-index ladder (see ferrite_w48_merge_ci body
// insert). Promote IN PLACE only on an adjacent A/B win, bit-exact.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w48_merge_ci(
    const float* __restrict__ part_val,   // [t_count, n_chunks * pw]
    const int32_t* __restrict__ part_id,  // same shape
    float* __restrict__ cand_val,         // [t_count, gridDim.y * out_k] f32
    int32_t* __restrict__ cand_id,        // same shape
    uint32_t n_chunks,
    uint32_t c0,                          // first chunk of this block's window
    uint32_t cspan,                       // chunks owned by this block's window
    uint32_t out_k,                       // 16 or 32
    uint32_t pw                           // partial list width (32 today)
) {
    (void)n_chunks;
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float rlist[32];
    int32_t ridx[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) { rlist[j] = -INFINITY; ridx[j] = 0x7FFFFFFF; }
    __syncthreads();

    // Single-phase merge: block (x=t, y=g) folds chunks
    // [c0 + g * cspan, c0 + (g + 1) * cspan). Threads stride by blockDim so
    // the per-chunk pw-float lists read fully coalesced, four entries at a
    // time (two 16-entry halves keep the live registers down).
    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    for (uint32_t c = w0 + tid; c < w1; c += 256u) {
        const uint64_t base = (static_cast<uint64_t>(t) * n_chunks + c) * pw;
        // Stage each chunk's pw (val, id) pairs in halves of up to 16 with
        // vector loads per plane: dependent scalar loads are pure latency
        // chains. pw = 8 stages one 8-entry half; pw = 32 stages two 16s.
        for (uint32_t h0 = 0u; h0 < pw; h0 += 16u) {
            const uint32_t nh = (pw - h0 < 16u) ? (pw - h0) : 16u;
            float vals[16];
            int32_t ids[16];
            const float4* pv4 = reinterpret_cast<const float4*>(part_val + base + h0);
            const int4* pi4 = reinterpret_cast<const int4*>(part_id + base + h0);
            const uint32_t nvec = nh >> 2u;   // 2 (pw = 8) or 4 (pw = 16 half)
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (q >= nvec) break;
                const float4 fv = pv4[q];
                const int4 iv = pi4[q];
                vals[q * 4u] = fv.x; vals[q * 4u + 1u] = fv.y;
                vals[q * 4u + 2u] = fv.z; vals[q * 4u + 3u] = fv.w;
                ids[q * 4u] = iv.x; ids[q * 4u + 1u] = iv.y;
                ids[q * 4u + 2u] = iv.z; ids[q * 4u + 3u] = iv.w;
            }
            bool stop = false;
            for (uint32_t j = 0u; j < nh && !stop; ++j) {
                const int32_t id = ids[j];
                if (id < 0) break;             // sorted: the rest are unfilled
                const float v = vals[j];
                if (v < rlist[31u] || (v == rlist[31u] && id >= ridx[31u])) {
                    // The chunk is sorted descending: once an entry misses the
                    // bottom of this thread's list, later entries miss too.
                    stop = true;
                    continue;
                }
                // Wave 48B: branch-free rank count + constant-index
                // shift+place ladder (Wave 42B bt-body insert). Same total
                // order => bit-identical lists; no data-dependent while-scan
                // (the mispredicted p-loop is the measured fold cost).
                uint32_t p = 0u;
                #pragma unroll
                for (uint32_t q = 0u; q < 32u; ++q) {
                    if (!(v > rlist[q] || (v == rlist[q] && id < ridx[q]))) ++p;
                }
                #pragma unroll
                for (uint32_t q = 31u; q >= 1u; --q) {
                    if (q > p) { rlist[q] = rlist[q - 1u]; ridx[q] = ridx[q - 1u]; }
                    else if (q == p) { rlist[q] = v; ridx[q] = id; }
                }
                if (p == 0u) { rlist[0] = v; ridx[0] = id; }
            }
        }
    }
    __syncthreads();

    // out_k/2 extraction rounds, 2 winners each: the global top-2 always
    // sits in the union of the per-wave top-2s, so each wave stages its two
    // best (two butterflies), ONE barrier publishes them, every thread folds
    // the ordered pair itself (parity buffers stop round r+1's writes racing
    // round r's reads) and removes both winners from its own list (ids are
    // unique, so the match is exact).
    __shared__ float s_kv[2][2][8];
    __shared__ int32_t s_ki[2][2][8];
    for (uint32_t r = 0u; r < out_k / 2u; ++r) {
        float mv[2];
        int32_t mi[2];
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            mv[k] = -INFINITY;
            mi[k] = 0x7FFFFFFF;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if ((k > 0u) && (ridx[j] == mi[0])) continue;   // staged already
                if (rlist[j] > mv[k] || (rlist[j] == mv[k] && ridx[j] < mi[k])) {
                    mv[k] = rlist[j]; mi[k] = ridx[j];
                }
            }
            // pair butterfly (value with its id, same compare as the lists)
            #pragma unroll
            for (uint32_t o = 16u; o >= 1u; o >>= 1u) {
                const float ov = __shfl_xor(mv[k], o);
                const int32_t oi = __shfl_xor(mi[k], o);
                if (ov > mv[k] || (ov == mv[k] && oi < mi[k])) { mv[k] = ov; mi[k] = oi; }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                s_kv[r & 1u][k][wave] = mv[k];
                s_ki[r & 1u][k][wave] = mi[k];
            }
        }
        __syncthreads();
        // Fold the 16 staged pairs into the ordered global top-2.
        float gv[2];
        int32_t gi[2];
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            gv[k] = -INFINITY;
            gi[k] = 0x7FFFFFFF;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                #pragma unroll
                for (uint32_t k2 = 0u; k2 < 2u; ++k2) {
                    const float v = s_kv[r & 1u][k2][w];
                    const int32_t id = s_ki[r & 1u][k2][w];
                    if (k > 0u && id == gi[0]) continue;   // ids are unique
                    if (v > gv[k] || (v == gv[k] && id < gi[k])) { gv[k] = v; gi[k] = id; }
                }
            }
            if (tid == 0u) {
                const uint64_t orow =
                    (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k;
                cand_val[orow + r * 2u + k] = gv[k];
                cand_id[orow + r * 2u + k] = (gi[k] == 0x7FFFFFFF) ? -1 : gi[k];
            }
            if (gi[k] == 0x7FFFFFFF) continue;
            bool removed = false;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (!removed && rlist[j] == gv[k] && ridx[j] == gi[k]) {
                    rlist[j] = -INFINITY;   // list order no longer matters
                    removed = true;
                }
            }
        }
    }
}

// ------------------------------------------- Wave 42B PROBE: bitonic merge-tree twin
// Thin wrapper over the shared merge-tree body: kept compiled as the A/B
// reference the e2e bench checks the routed kernel against (probe only,
// not in the manifest).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w42_topk_merge_bt(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    uint32_t n_chunks,
    uint32_t c0,
    uint32_t cspan,
    uint32_t out_k,
    uint32_t pw
) {
    ferrite_w42_merge_tree_body(part_val, part_id, cand_val, cand_id,
                            n_chunks, c0, cspan, out_k, pw);
}

// ------------------------------------------- DraftHeadQ2 candidate rerank (op_drerank)
// Faithful port of libgeneric gen_logit_rerank_body<I8, TB=0> (the
// logit_rerank_i8 row executed over output.weight on gfx120x; the device
// plugin declares no own form, so this is the deployed seam). One block per
// token row (grid 7, block 256 = 8 waves): wave wv rescores candidates
// r = wv, wv+8, ... of the coarse top-32 by dotting the bf16 sel_h row
// against the i8 output.weight row (dequantized as code * bf16 scale per
// 1x128 group; sel_h is NOT requantized). The vec path is exact: lane l
// takes 16-column chunks at k = 16*l + 512*u (u < K/512), one ascending
// 16-product fmaf chain per chunk, one scale multiply per chunk, then the
// xor-butterfly wave sum (16,8,4,2,1). Out-of-range candidates become pads
// (-1, -inf). Wave 0 then re-sorts all 32 rescored candidates (value
// descending, ties to the lower id, pads last: the tk_key_f32 order) and
// writes the top out_k into cand_val/cand_id in place; dflash_select reads
// the first 16 columns exactly like bcol(cand, 0, sel_topk).
extern "C" __global__ __launch_bounds__(1024)
void ferrite_dflash_rerank_i8(
    const uint16_t* __restrict__ x,       // [rows, hidden] bf16 (sel_h)
    const int8_t* __restrict__ codes,     // [vocab, hidden] i8 (output.weight codes)
    const uint16_t* __restrict__ scales,  // [vocab, hidden/128] bf16
    float* __restrict__ cand_val,         // [rows, 32] in, [rows, out_k] out
    int32_t* __restrict__ cand_id,        // same shape
    uint32_t hidden,
    uint32_t vocab,
    uint32_t out_k                        // 16 (dflash_select's width)
) {
    __shared__ __align__(16) uint16_t s_x[2048];
    __shared__ float s_sc[32];
    __shared__ int s_id[32];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wv = tid >> 5;
    const uint16_t* const xr = x + static_cast<uint64_t>(t) * hidden;
    const uint32_t n_grp = hidden / 128u;

    // Wave 69C PROMOTED: 1024-thread mode (1 candidate per wave + s_x LDS, 8.6 -> 7.1 us).
    if (blockDim.x >= 1024u) {
        for (uint32_t k0 = tid * 8u; k0 < hidden; k0 += 1024u * 8u) {
            *reinterpret_cast<uint4*>(&s_x[k0]) = *reinterpret_cast<const uint4*>(xr + k0);
        }
        const int gid = cand_id[t * 32u + wv];
        const bool own = gid >= 0 && gid < static_cast<int>(vocab);
        const uint32_t gsafe = own ? static_cast<uint32_t>(gid) : 0u;
        const int8_t* wr = codes + static_cast<uint64_t>(gsafe) * hidden;
        const uint16_t* sr = scales + static_cast<uint64_t>(gsafe) * n_grp;
        __syncthreads();

        float acc = 0.0f;
        if (own) {
            for (uint32_t k0 = 16u * lane; k0 < hidden; k0 += 512u) {
                const uint4 xv0 = *reinterpret_cast<const uint4*>(&s_x[k0]);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(&s_x[k0 + 8u]);
                const uint32_t xw[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
                const uint32_t gidx = k0 / 128u;
                const uint4 cv = *reinterpret_cast<const uint4*>(wr + k0);
                const float sc = ferrite_bf16_to_f32(sr[gidx]);
                const uint32_t cw[4] = { cv.x, cv.y, cv.z, cv.w };
                float part = 0.0f;
                #pragma unroll
                for (uint32_t d = 0u; d < 4u; ++d) {
                    float f[4];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        f[q] = static_cast<float>(
                            static_cast<int>(cw[d] << (24u - 8u * q)) >> 24);
                    }
                    part = fmaf(f[0], __uint_as_float(xw[2 * d] << 16), part);
                    part = fmaf(f[1], __uint_as_float(xw[2 * d] & 0xffff0000u), part);
                    part = fmaf(f[2], __uint_as_float(xw[2 * d + 1u] << 16), part);
                    part = fmaf(f[3], __uint_as_float(xw[2 * d + 1u] & 0xffff0000u), part);
                }
                acc = fmaf(part, sc, acc);
            }
            acc = ferrite_df_reduce_sum_dpp(acc);
        }
        if (lane == 0u) {
            s_sc[wv] = own ? acc : -INFINITY;
            s_id[wv] = own ? gid : -1;
        }
        __syncthreads();
        if (tid < 32u) {
            const float v = s_sc[tid];
            const int id = s_id[tid];
            uint32_t rank = 0u;
            #pragma unroll
            for (uint32_t q = 0u; q < 32u; ++q) {
                const float vq = s_sc[q];
                const int iq = s_id[q];
                bool before;
                if (id < 0) before = (iq >= 0) || (q < tid);
                else if (iq < 0) before = false;
                else before = (vq > v) || (vq == v && iq < id);
                rank += before ? 1u : 0u;
            }
            if (rank < out_k) {
                const uint64_t o = static_cast<uint64_t>(t) * out_k + rank;
                cand_val[o] = v;
                cand_id[o] = id;
            }
        }
        return;
    }

    int gid[4];
    bool own[4];
    const int8_t* wr[4];
    const uint16_t* sr[4];
    float acc[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        gid[i] = cand_id[t * 32u + wv + i * 8u];
        own[i] = gid[i] >= 0 && gid[i] < static_cast<int>(vocab);
        const uint32_t gsafe = own[i] ? static_cast<uint32_t>(gid[i]) : 0u;
        wr[i] = codes + static_cast<uint64_t>(gsafe) * hidden;
        sr[i] = scales + static_cast<uint64_t>(gsafe) * n_grp;
        acc[i] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t k0 = 16u * lane; k0 < hidden; k0 += 512u) {
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xr + k0);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xr + k0 + 8u);
        const uint32_t xw[8] = { xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w };
        const uint32_t gidx = k0 / 128u;
        uint4 cv[4];
        float sc[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (own[i]) {
                cv[i] = *reinterpret_cast<const uint4*>(wr[i] + k0);
                sc[i] = ferrite_bf16_to_f32(sr[i][gidx]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (!own[i]) continue;
            const uint32_t cw[4] = { cv[i].x, cv[i].y, cv[i].z, cv[i].w };
            float part = 0.0f;
            #pragma unroll
            for (uint32_t d = 0u; d < 4u; ++d) {
                float f[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    f[q] = static_cast<float>(
                        static_cast<int>(cw[d] << (24u - 8u * q)) >> 24);
                }
                part = fmaf(f[0], __uint_as_float(xw[2 * d] << 16), part);
                part = fmaf(f[1], __uint_as_float(xw[2 * d] & 0xffff0000u), part);
                part = fmaf(f[2], __uint_as_float(xw[2 * d + 1u] << 16), part);
                part = fmaf(f[3], __uint_as_float(xw[2 * d + 1u] & 0xffff0000u), part);
            }
            acc[i] = fmaf(part, sc[i], acc[i]);
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        acc[i] = wave32_reduce_sum(acc[i]);
        if (lane == 0u) {
            s_sc[wv + i * 8u] = own[i] ? acc[i] : -INFINITY;
            s_id[wv + i * 8u] = own[i] ? gid[i] : -1;
        }
    }
    __syncthreads();
    if (wv != 0u) return;

    // Wave 0: rank every candidate against all 32 on the tk_key_f32 total
    // order (value ascending key = descending value, ties to the lower id;
    // pads rank last) and write the top out_k into the row's own slots. All
    // 32 inputs were staged to LDS before the barrier, so the in-place write
    // is race-free.
    if (lane < 32u) {
        const float v = s_sc[lane];
        const int id = s_id[lane];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 32u; ++q) {
            const float vq = s_sc[q];
            const int iq = s_id[q];
            bool before;
            if (id < 0) before = (iq >= 0) || (q < lane);
            else if (iq < 0) before = false;
            else before = (vq > v) || (vq == v && iq < id);
            rank += before ? 1u : 0u;
        }
        if (rank < out_k) {
            const uint64_t o = static_cast<uint64_t>(t) * out_k + rank;
            cand_val[o] = v;
            cand_id[o] = id;
        }
    }
}

// ------------------------------------------------------- dflash_select (greedy walk)
// One block walks one sequence's candidate lattice (steps rows x K candidates,
// rank R codebooks). Exact gen_dflash_select_bf16 seam: sa[r] = f32(pred[pid]
// [r]) * f32(hp[row][r]) in LDS; per candidate the lane-strided f32 sum over
// r = lane, lane+32, ... of sa[r] * f32(succ[cand][r]) + xor-butterfly, plus
// the unary logit; the pick is the strict argmax over c (ties to the lower c);
// the next step's predecessor is the picked token. An out-of-range candidate
// scores its unary term alone; an out-of-range predecessor zeroes sa.
// Rank-based top-16 fold: block (x=row t, y=group g) gathers the chunk lists
// [c0 + g*cspan, c0 + (g+1)*cspan) (at most 2048 candidates) into LDS, pads
// with (-inf, INT_MAX), and ranks every candidate against all of them
// (value desc, ties to the lower id — the exact same total order the rounds
// merge used). Candidates with rank < 16 land directly in out[rank]. No
// barriers beyond the gather sync, so it is latency-cheap for small windows.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_topk_rank(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_id,
    uint32_t n_chunks,
    uint32_t c0,
    uint32_t cspan
) {
    __shared__ uint64_t s_k[2048];
    const uint32_t tid = threadIdx.x;
    const uint32_t t = blockIdx.x;
    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    const uint32_t nc = (w1 - w0) * 16u;
    const uint64_t gbase = (static_cast<uint64_t>(t) * n_chunks + w0) * 16u;
    // Pack each (value, id) into one u64 order key: float bits mapped
    // monotonically ascending on top, inverted id below (ids are unique, so
    // the order is total and matches value desc / lower id on ties).
    for (uint32_t e = tid; e < nc; e += 256u) {
        const float v = part_val[gbase + e];
        const int32_t id = part_id[gbase + e];
        const uint32_t fv = __float_as_uint(v);
        s_k[e] = (static_cast<uint64_t>(fv ^ ((fv >> 31) | 0x80000000u)) << 32) |
                 static_cast<uint32_t>(0x7FFFFFFF - id);
    }
    for (uint32_t e = nc + tid; e < 2048u; e += 256u) {
        s_k[e] = 0ull;   // below every real key: pads never outrank candidates
    }
    __syncthreads();
    for (uint32_t e = tid; e < nc; e += 256u) {
        const uint64_t key = s_k[e];
        uint32_t rk = 0u;
        #pragma unroll 32
        for (uint32_t q = 0u; q < 2048u; ++q) {
            rk += (s_k[q] > key) ? 1u : 0u;   // ranked above me = bigger key
        }
        if (rk < 16u) {
            const uint64_t orow = (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * 16u;
            const uint32_t ord = static_cast<uint32_t>(key >> 32);
            const uint32_t fv = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (ord ^ 0xFFFFFFFFu);
            out_val[orow + rk] = __uint_as_float(fv);
            out_id[orow + rk] = 0x7FFFFFFF - static_cast<uint32_t>(key & 0xFFFFFFFFu);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_select(
    const int32_t* __restrict__ cand,   // [steps, k] i32 global ids
    const float* __restrict__ unary,    // [steps, k] f32 logits
    const uint16_t* __restrict__ hp,    // [steps, rank] bf16
    const int32_t* anchor_p,            // Wave 42B: device-read last committed
                                        // token id (graph-replay safe; the ABI
                                        // was a baked scalar)
    const uint16_t* __restrict__ pred,  // [vocab, rank] bf16
    const uint16_t* __restrict__ succ,  // [vocab, rank] bf16
    int32_t* __restrict__ out,          // [steps] i32
    uint32_t steps,
    uint32_t k,
    uint32_t rank,
    uint32_t vocab
) {
    __shared__ float s_a[256];   // pred[pid] * hp for the current step
    __shared__ float s_sc[32];   // candidate scores for the current step
    __shared__ int32_t s_pid;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const bool emit_conf = (steps & 0x80000000u) != 0u;
    const uint32_t n_steps = steps & 0xFFu;
    float* conf_out = emit_conf ? reinterpret_cast<float*>(out + n_steps) : nullptr;
    if (tid == 0u) s_pid = *anchor_p;
    __syncthreads();

    if (k <= 16u && rank == 256u) {
        for (uint32_t l = 0u; l < n_steps; ++l) {
            const uint32_t row = l;
            const int32_t pid = s_pid;
            const bool pid_ok = (pid >= 0) && (pid < (int32_t)vocab);
            // Overlap pred[pid] * hp[row] with both candidates' succ[cid] loads (succ does not depend on pid).
            s_a[tid] = pid_ok
                ? ferrite_bf16_to_f32(pred[static_cast<uint64_t>(pid) * 256u + tid]) *
                  ferrite_bf16_to_f32(hp[static_cast<uint64_t>(row) * 256u + tid])
                : 0.0f;
            int32_t cid0 = -1, cid1 = -1;
            float un0 = 0.0f, un1 = 0.0f;
            bool ok0 = false, ok1 = false;
            uint16_t sv0[8], sv1[8];
            const uint32_t c0 = wave;
            const uint32_t c1 = wave + 8u;
            if (c0 < k) {
                cid0 = cand[row * k + c0];
                un0 = unary[row * k + c0];
                ok0 = (cid0 >= 0) && (cid0 < (int32_t)vocab);
                const uint16_t* srow0 = succ + (ok0 ? static_cast<uint64_t>(cid0) * 256u : 0ull);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sv0[j] = srow0[j * 32u + lane];
            }
            if (c1 < k) {
                cid1 = cand[row * k + c1];
                un1 = unary[row * k + c1];
                ok1 = (cid1 >= 0) && (cid1 < (int32_t)vocab);
                const uint16_t* srow1 = succ + (ok1 ? static_cast<uint64_t>(cid1) * 256u : 0ull);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sv1[j] = srow1[j * 32u + lane];
            }
            __syncthreads();

            if (c0 < k) {
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc = __fadd_rn(acc, __fmul_rn(s_a[j * 32u + lane], ferrite_bf16_to_f32(sv0[j])));
                }
                acc = ferrite_df_reduce_sum_dpp(ok0 ? acc : 0.0f);
                if (lane == 0u) s_sc[c0] = ok0 ? __fadd_rn(acc, un0) : un0;
            }
            if (c1 < k) {
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc = __fadd_rn(acc, __fmul_rn(s_a[j * 32u + lane], ferrite_bf16_to_f32(sv1[j])));
                }
                acc = ferrite_df_reduce_sum_dpp(ok1 ? acc : 0.0f);
                if (lane == 0u) s_sc[c1] = ok1 ? __fadd_rn(acc, un1) : un1;
            }
            __syncthreads();

            if (wave == 0u) {
                const float sc_lane = (lane < k) ? s_sc[lane] : -INFINITY;
                float mv = sc_lane;
                int32_t mi = (lane < k) ? static_cast<int32_t>(lane) : 0x7FFFFFFF;
                #define FERRITE_SEL_MAX(D) \
                    { \
                        const float pv = ferrite_df_xor_f<D>(mv); \
                        const int32_t pi = ferrite_df_xor_i32<D>(mi); \
                        if (pv > mv || (pv == mv && pi < mi)) { mv = pv; mi = pi; } \
                    }
                FERRITE_SEL_MAX(8u);
                FERRITE_SEL_MAX(4u);
                FERRITE_SEL_MAX(2u);
                FERRITE_SEL_MAX(1u);
                #undef FERRITE_SEL_MAX
                float p_conf = 0.0f;
                if (emit_conf) {
                    float ex = (lane < k && isfinite(mv)) ? __expf(sc_lane - mv) : 0.0f;
                    ex += ferrite_df_xor_f<8u>(ex);
                    ex += ferrite_df_xor_f<4u>(ex);
                    ex += ferrite_df_xor_f<2u>(ex);
                    ex += ferrite_df_xor_f<1u>(ex);
                    if (lane == 0u && ex > 0.0f && isfinite(ex)) {
                        p_conf = __fdividef(1.0f, ex);
                    }
                }
                if (lane == 0u) {
                    const int32_t tok = cand[row * k + static_cast<uint32_t>(mi)];
                    s_pid = tok;
                    out[row] = tok;
                    if (emit_conf) conf_out[row] = p_conf;
                }
            }
            if (l + 1u < n_steps) __syncthreads();
        }
        return;
    }

    for (uint32_t l = 0u; l < n_steps; ++l) {
        const uint32_t row = l;
        if (l > 0u) __syncthreads(); // s_pid from the previous step
        const int32_t pid = s_pid;
        const bool pid_ok = (pid >= 0) && (pid < (int32_t)vocab);
        for (uint32_t r = tid; r < rank; r += 256u) {
            s_a[r] = pid_ok
                ? ferrite_bf16_to_f32(pred[static_cast<uint64_t>(pid) * rank + r]) *
                  ferrite_bf16_to_f32(hp[static_cast<uint64_t>(row) * rank + r])
                : 0.0f;
        }
        __syncthreads();

        // One wave per candidate, striding (c = wave, wave+8, ...): the
        // reference's CPW loop. An out-of-range candidate reads succ row 0
        // and drops the sum, keeping its unary term alone.
        for (uint32_t c = wave; c < k; c += 8u) {
            const int32_t cid = cand[row * k + c];
            const float un = unary[row * k + c];
            const bool ok = (cid >= 0) && (cid < (int32_t)vocab);
            const uint16_t* srow = succ + (ok ? static_cast<uint64_t>(cid) * rank : 0ull);
            float acc = 0.0f;
            #pragma unroll 8
            for (uint32_t r = lane; r < rank; r += 32u) {
                // ref_dflash_select: f32 sums in ascending order, no FMA.
                acc = __fadd_rn(acc, __fmul_rn(s_a[r], ferrite_bf16_to_f32(srow[r])));
            }
            acc = ferrite_df_reduce_sum_dpp(ok ? acc : 0.0f);
            if (lane == 0u) s_sc[c] = ok ? __fadd_rn(acc, un) : un;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t best = 0u;
            float bv = -INFINITY;
            for (uint32_t c2 = 0u; c2 < k; ++c2) {
                if (s_sc[c2] > bv) { bv = s_sc[c2]; best = c2; }
            }
            const int32_t tok = cand[row * k + best];
            s_pid = tok;
            out[row] = tok;
            if (emit_conf) {
                float ex = 0.0f;
                if (isfinite(bv)) {
                    for (uint32_t c2 = 0u; c2 < k; ++c2) ex += __expf(s_sc[c2] - bv);
                }
                conf_out[row] = (ex > 0.0f && isfinite(ex)) ? __fdividef(1.0f, ex) : 0.0f;
            }
        }
        __syncthreads(); // next step rewrites s_a
    }
}

// ===========================================================================
// Wave 39A — the batched-C DFlash2 draft head and selector.
//
// The Wave 28B/33B heads stream the 139 MiB AffineU2F16 draft-head weight
// table ONCE PER SEQUENCE (each `draft_7_tokens_with_anchor` carries its own
// 7 mask rows). At `--batch-seqs 4` that is 4 full VRAM passes (~6-8 ms).
// These two kernels fold all C * 7 rows into ONE weight pass: the activation
// side is tiny (28 x 2048 bf16 = 112 KiB, fully L2/Infinity-Cache resident),
// so each wave reads its 4 vocab rows' u2 codes ONCE from VRAM per step and
// dots them against every sequence's rows from L1/L2. The per-(vocab row,
// token row) accumulation order, the fmaf chains, the wave32 butterfly and
// the bf16 logit rounding are identical to ferrite_dflash_draft_head_u2_topk_r4,
// so every (row, chunk) partial is BIT-identical to the per-sequence kernel.
// ===========================================================================

// --------------------------------- Wave 48B PROBE: 14-row batched head
// The Wave 39A batched head staged 7 token rows per block in 29.7 KiB of LDS
// (150 VGPR -> 1 WG/CU) and lost the routed A/B (Waves 39A/40B: the head is
// occupancy/latency-bound). This twin keeps the Wave 47B promoted body's
// zero-LDS x-load restructure and DOUBLES the token rows per weight pass:
// one block covers 16 vocab rows x up to 14 token rows (grid
// (ceil(vocab/16), ceil(n_rows/14)), block 256), so a C = 4 draft streams the
// 139 MiB u2 code plane 2x instead of 4x while acc stays 2x14 + psum 2x7 per
// 7-row sub-chunk (the code stream is read ONCE per step for all 14 rows).
// The per-(vocab row, token row) fmaf chains (copied verbatim from the routed
// body), word order, per-step scale fold, butterfly and emission are
// byte-identical, so every (row, chunk) partial is BIT-identical to four
// routed per-sequence launches. Probe twin: promote IN PLACE into
// ferrite_dflash_draft_head_u2_topk_r4_batch only on an adjacent A/B win
// (B/A < 0.90) with byte-exact part planes and 0 priv / 0 spills.
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w48_head_batch14(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [n_rows, n_chunks * 16] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows                         // 7..=28 (grid.y covers 14/block)
) {
    constexpr uint32_t TMAX = 14u;
    const uint32_t row0 = ferrite_block_y() * TMAX;
    const uint32_t n_left = (n_rows > row0) ? (n_rows - row0) : 0u;
    const uint32_t t_count = (n_left < TMAX) ? n_left : TMAX;
    if (t_count == 0u) return;

    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;
    const uint32_t vbase = chunk * 16u + wave * 2u;

    float acc[2][TMAX];
    #pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        #pragma unroll
        for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
    }
    #pragma unroll 1
    for (uint32_t step = 0u; step < steps; ++step) {
        const uint32_t byte0 = step * 512u + lane * 16u;
        uint4 cvr[2];
        float scr[2], zr[2];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t vid = vbase + r;
            cvr[r] = (vid < vocab)
                ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t g = step * 16u + (lane >> 1);
            if (vid < vocab) {
                scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
            } else { scr[r] = 0.0f; zr[r] = 0.0f; }
        }
        // Two 7-row token sub-chunks per step: the code stream is read ONCE
        // for all 14 rows; the unrolled sub loop keeps every acc index
        // constant (psum stays 2x7 registers).
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            float psum[2][7];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < 7u; ++t) psum[r][t] = 0.0f;
            }
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                #pragma unroll
                for (uint32_t t = 0u; t < 7u; ++t) {
                    const uint32_t tr = sub * 7u + t;
                    uint4 xa, xb;
                    if (tr < t_count) {
                        const uint16_t* xrow = x + static_cast<uint64_t>(row0 + tr) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        float p = psum[0][t];
                        p = fmaf(static_cast<float>((cw0 >>  0u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  2u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  4u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  6u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  8u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 10u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 12u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 14u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 16u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 18u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 20u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 22u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 24u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 26u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 28u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 30u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        p = fmaf(static_cast<float>((cw1 >>  0u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  2u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  4u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  6u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  8u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 10u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 12u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 14u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 16u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 18u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 20u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 22u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 24u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 26u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 28u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 30u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < 7u; ++t) {
                    if (sub * 7u + t < t_count) {
                        acc[r][sub * 7u + t] = fmaf(scr[r], psum[r][t], acc[r][sub * 7u + t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        #pragma unroll
        for (uint32_t t = 0u; t < TMAX; ++t) {
            const float v = wave32_reduce_sum(acc[r][t]);
            if (lane == 0u && t < t_count) {
                const uint32_t vid = vbase + r;
                if (vid < vocab) {
                    s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                    s_wid[wave][t][r] = static_cast<int32_t>(vid);
                } else {
                    s_wv[wave][t][r] = -INFINITY;
                    s_wid[wave][t][r] = 0x7FFFFFFF;
                }
            }
        }
    }
    __syncthreads();

    // Emission: 16-wide partial lists (Wave 48B: a 16-row chunk holds at
    // most 16 of the global top-32, so the 32-wide padding was dead weight).
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(row0 + t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(row0 + t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// ------------------------------------------- batched-C draft head (Wave 48B re-body)
// Wave 39A's batched head staged 7 token rows per block in 29.7 KiB of LDS
// (150 VGPR -> 1 WG/CU) and lost the routed A/B twice (Waves 39A/40B). A
// Wave 48B 14-row zero-LDS variant (ferrite_w48_head_batch14, 2 weight passes)
// ALSO lost the adjacent A/B (1.31x routed avg): the head is ALU-bound on the
// u2 unpack ladder, not weight-bandwidth-bound, and doubling the dependent
// per-step chain hurts more than halving the code-plane passes. The winning
// shape is the routed body unchanged, launched ONCE over all C * 7 rows with
// grid.y splitting them into 7-row windows: identical per-wave work
// (identical scheduling), 4x fewer launches, and the merge gets one fixed
// launch sequence for hipGraph capture. Every (row, chunk) partial is
// BIT-identical to the per-sequence launches (same body, same geometry).
// ABI: (x, codes, scales, zeros, part_val, part_id, hidden, vocab, n_rows,
// n_seqs); grid (ceil(vocab/16), ceil(n_rows/7)), block 256.
// Wave 52B DEMOTED to probe control: the scalar 7-row-window batch body,
// kept as `ferrite_w52_head_scalar_ctrl` for the head A/Bs after the WMMA
// promotion of ferrite_dflash_draft_head_u2_topk_r4_batch.
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w52_head_scalar_ctrl(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [n_rows, n_chunks * 16] f32
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows,                        // 7..=28
    uint32_t n_seqs                         // ABI parity; unused
) {
    (void)n_seqs;
    constexpr uint32_t TMAX = 7u;
    const uint32_t row0 = ferrite_block_y() * TMAX;   // Wave 48B: token-row window
    const uint32_t n_left = (n_rows > row0) ? (n_rows - row0) : 0u;
    const uint32_t t_count = (n_left < TMAX) ? n_left : TMAX;
    if (t_count == 0u) return;
    __shared__ float s_wv[8][TMAX][2];
    __shared__ int32_t s_wid[8][TMAX][2];

    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t steps = hidden / 2048u;

    const uint32_t vbase = chunk * 16u + wave * 2u;
    const uint16_t* xwin = x + static_cast<uint64_t>(row0) * hidden;
    {
        float acc[2][TMAX];
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t step = 0u; step < steps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            uint4 cvr[2];
            float scr[2], zr[2];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint32_t vid = vbase + r;
                cvr[r] = (vid < vocab)
                    ? *reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(vid) * (hidden / 4u) + byte0)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t g = step * 16u + (lane >> 1);
                if (vid < vocab) {
                    scr[r] = __half2float(*reinterpret_cast<const __half*>(&scales[static_cast<uint64_t>(vid) * groups + g]));
                    zr[r] = static_cast<float>(zeros[static_cast<uint64_t>(vid) * groups + g]);
                } else { scr[r] = 0.0f; zr[r] = 0.0f; }
            }
            float psum[2][TMAX];
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) psum[r][t] = 0.0f;
            }
            // unroll 1 + per-token loads: only ONE token's two uint4 stay
            // live at a time (8 VGPR) instead of the whole 14-uint4 plane.
            #pragma unroll 1
            for (uint32_t word = 0u; word < 4u; ++word) {
                const uint32_t cw0 = (word == 0u) ? cvr[0].x : (word == 1u) ? cvr[0].y
                                  : (word == 2u) ? cvr[0].z : cvr[0].w;
                const uint32_t cw1 = (word == 0u) ? cvr[1].x : (word == 1u) ? cvr[1].y
                                  : (word == 2u) ? cvr[1].z : cvr[1].w;
                const float z0 = zr[0];
                const float z1 = zr[1];
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    uint4 xa, xb;
                    if (t < t_count) {
                        const uint16_t* xrow = xwin + static_cast<uint64_t>(t) * hidden
                            + step * 2048u + lane * 64u + word * 16u;
                        xa = *reinterpret_cast<const uint4*>(xrow);
                        xb = *reinterpret_cast<const uint4*>(xrow + 8u);
                    } else {
                        xa = make_uint4(0u, 0u, 0u, 0u);
                        xb = make_uint4(0u, 0u, 0u, 0u);
                    }
                    {
                        float p = psum[0][t];
                        p = fmaf(static_cast<float>((cw0 >>  0u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  2u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  4u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >>  6u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >>  8u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 10u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 12u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 14u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 16u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 18u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 20u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 22u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 24u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 26u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw0 >> 28u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw0 >> 30u) & 3u) - z0, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[0][t] = p;
                    }
                    {
                        float p = psum[1][t];
                        p = fmaf(static_cast<float>((cw1 >>  0u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  2u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  4u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >>  6u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >>  8u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 10u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 12u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 14u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 16u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 18u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.x >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 20u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 22u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.y >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 24u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 26u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.z >> 16)), p);
                        p = fmaf(static_cast<float>((cw1 >> 28u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w & 0xFFFFu)), p);
                        p = fmaf(static_cast<float>((cw1 >> 30u) & 3u) - z1, ferrite_bf16_to_f32(static_cast<uint16_t>(xb.w >> 16)), p);
                        psum[1][t] = p;
                    }
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                #pragma unroll
                for (uint32_t t = 0u; t < TMAX; ++t) {
                    if (t < t_count) acc[r][t] = fmaf(scr[r], psum[r][t], acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint32_t t = 0u; t < TMAX; ++t) {
                const float v = wave32_reduce_sum(acc[r][t]);
                if (lane == 0u && t < t_count) {
                    const uint32_t vid = vbase + r;
                    if (vid < vocab) {
                        s_wv[wave][t][r] = ferrite_bf16_to_f32(ferrite_f32_to_bf16(v));
                        s_wid[wave][t][r] = static_cast<int32_t>(vid);
                    } else {
                        s_wv[wave][t][r] = -INFINITY;
                        s_wid[wave][t][r] = 0x7FFFFFFF;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Wave 48B: 16-wide partial lists. A 16-row vocab chunk holds at most 16
    // of the global top-32, so the Wave 44B 32-wide padding was provably dead
    // weight: halving it halves head write + merge read traffic (C=1 merge
    // 27.8 -> 13.9 MB, C=4 head write 111 -> 55.5 MB). The merge kernel
    // already parameterizes pw.
    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_count * PW; i += 256u) {
        const uint32_t t = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(row0 + t) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_count * 16u) {
        const uint32_t t = tid >> 4u, p = tid & 15u;
        const float v = s_wv[p >> 1][t][p & 1u];
        const int32_t id = s_wid[p >> 1][t][p & 1u];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_wv[q >> 1][t][q & 1u];
            const int32_t iq = s_wid[q >> 1][t][q & 1u];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(row0 + t) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// ------------------------------------ Wave 52B PROBE: BF16 WMMA draft head
// Tensor-core re-body of the draft head dot (Wave 51B verdict: the scalar
// head is FMA-chain-bound, not unpack-bound; the clean way past the
// 0.93 ms / 3.7 ms floor is the gfx1201 16x16x16 BF16 WMMA).
//
// Geometry: block = one 16-row vocab chunk x one 16-token row window (grid
// (ceil(vocab/16), ceil(n_rows/16)), block 256 = 8 waves). Each wave owns a
// 256-K slice (2 of the 16 per-128 groups) and runs 16 WMMA steps:
//   A = x tile [16 tokens][k] — bf16 straight from memory (lane l holds
//       A[c][h*8+j], c = lane&15 token, h = lane>>4 K half; ferrite_wmma_fp8
//       lane map);
//   B = weight row n = c unpacked from u2 to bf16 (code - zero) in registers
//       (lane l holds B[h*8+j][c]) — exact small-int bf16s via a 7-entry LUT
//       (u2 code 0..3 minus u8 zero 0..3 lands in [-3,3]; a zero outside
//       0..3 falls back to the exact int->bf16 conversion);
//   accumulator slot j of lane (c, h) is D[token h*8+j][vocab c].
// The per-128-group f16 row scale folds ONCE per group into the f32
// accumulator (identical fold point to the scalar body); the 8 wave partials
// reduce through LDS in fixed ascending wave order, then the bf16 rounding,
// ties-to-lower-id rank and 16-wide emission are the routed body's. The K
// accumulation ORDER differs from the scalar fmaf chain, so logits carry
// ~1e-5 association noise: the merge + exact INT8 rerank stage keeps the
// final drafted token lossless as long as the true argmax stays inside the
// top-32 coarse candidates (verified by the e2e drafted-ID gates).
// ABI-compatible with ferrite_dflash_draft_head_u2_topk_r4_batch (grid.y windows
// are 16 rows instead of 7). Probe twin: promote IN PLACE only on an
// adjacent A/B win with 0 priv / 0 spills + drafted-ID parity.
typedef unsigned short ferrite_w52_bf16v8 __attribute__((ext_vector_type(8)));
typedef float ferrite_w52_f32v8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ferrite_w52_f32v8 ferrite_w52_wmma_bf16(
    ferrite_w52_bf16v8 a, ferrite_w52_bf16v8 b, ferrite_w52_f32v8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// Wave 66C PROMOTED: branchless register-only u2-minus-zero -> bf16 bits
// (replaces the .rodata LUT load that stalled every code word), paired with
// uint4 code loads via lane^16 shuffle and zero-init barrier elimination.
__device__ __forceinline__ uint16_t ferrite_w52_bcode(
    uint32_t cw, uint32_t sh, int32_t z) {
    const int32_t d = static_cast<int32_t>((cw >> sh) & 3u) - z;
    return static_cast<uint16_t>(__float_as_uint(static_cast<float>(d)) >> 16);
}
__device__ __forceinline__ uint16_t ferrite_w52_bcode(
    uint32_t cw, uint32_t sh, int32_t z, bool) {
    return ferrite_w52_bcode(cw, sh, z);
}

__device__ __forceinline__ ferrite_w52_bf16v8 ferrite_w52_perm8(
    uint32_t cw, uint32_t p01, uint32_t p23) {
    const uint32_t cw2 = cw | (cw << 14u);
    const uint32_t t0 = cw2 & 0x00030003u;
    const uint32_t t1 = (cw2 >> 4u) & 0x00030003u;
    const uint32_t t2 = (cw2 >> 8u) & 0x00030003u;
    const uint32_t t3 = (cw2 >> 12u) & 0x00030003u;
    uint4 uv;
    uv.x = __builtin_amdgcn_perm(p23, p01, t0 * 0x0202u + 0x01000100u);
    uv.y = __builtin_amdgcn_perm(p23, p01, t1 * 0x0202u + 0x01000100u);
    uv.z = __builtin_amdgcn_perm(p23, p01, t2 * 0x0202u + 0x01000100u);
    uv.w = __builtin_amdgcn_perm(p23, p01, t3 * 0x0202u + 0x01000100u);
    return *reinterpret_cast<const ferrite_w52_bf16v8*>(&uv);
}

template <uint32_t PW_EM = 16u>
__device__ __forceinline__ void ferrite_w52_head_body(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [n_rows, n_chunks * PW_EM] f32 (+ cmax if bit31 set)
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows_in                      // low 16: 1..=32; bit31 = cmax fast path
) {
    __shared__ float s_part[8][16][16];
    const uint32_t n_rows = n_rows_in & 0xFFFFu;
    const bool write_cmax = (n_rows_in & 0x80000000u) != 0u;

    const uint32_t chunk = blockIdx.x;
    const uint32_t row0 = ferrite_block_y() * 16u;
    if (row0 >= n_rows) {
        return;
    }
    const uint32_t t_cnt = min(16u, n_rows - row0);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t vid = chunk * 16u + c;

    const uint32_t kbase = wave * 256u;
    const uint32_t crow = (vid < vocab) ? vid : (vocab - 1u);
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow = x + static_cast<uint64_t>(min(row0 + c, n_rows - 1u)) * hidden;

    const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(&splane[wave * 2u]);
    const uint16_t z_pair = *reinterpret_cast<const uint16_t*>(&zplane[wave * 2u]);
    // Wave 69C PROMOTED: preload cq0+cq1 upfront, share shfl_xor across halves,
    // preload af in 4-step halves (54 VGPRs, lb4), and skip m >= t_cnt reduction.
    const uint4 cq0 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u) * 32u + h * 16u);
    const uint4 cq1 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u + 1u) * 32u + h * 16u);

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const float wsc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g == 0u ? (sc_pair & 0xFFFFu) : (sc_pair >> 16))));
        const int32_t z = static_cast<int32_t>(
            g == 0u ? (z_pair & 0xFFu) : (z_pair >> 8));
        const uint32_t p01 = ferrite_w52_bcode(0u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(1u, 0u, z)) << 16u);
        const uint32_t p23 = ferrite_w52_bcode(2u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(3u, 0u, z)) << 16u);
        const uint4 cq = (g == 0u) ? cq0 : cq1;
        const uint32_t px = __shfl_xor(cq.x, 16, 32);
        const uint32_t py = __shfl_xor(cq.y, 16, 32);
        const uint32_t pz = __shfl_xor(cq.z, 16, 32);
        const uint32_t pw = __shfl_xor(cq.w, 16, 32);
        const uint32_t d0_x = (h != 0u) ? px : cq.x;
        const uint32_t d0_y = (h != 0u) ? py : cq.y;
        const uint32_t d0_z = (h != 0u) ? pz : cq.z;
        const uint32_t d0_w = (h != 0u) ? pw : cq.w;
        const uint32_t d1_x = (h == 0u) ? px : cq.x;
        const uint32_t d1_y = (h == 0u) ? py : cq.y;
        const uint32_t d1_z = (h == 0u) ? pz : cq.z;
        const uint32_t d1_w = (h == 0u) ? pw : cq.w;
        const uint32_t cw[8] = {
            (h == 0u) ? (d0_x & 0xFFFFu) : (d0_x >> 16),
            (h == 0u) ? (d0_y & 0xFFFFu) : (d0_y >> 16),
            (h == 0u) ? (d0_z & 0xFFFFu) : (d0_z >> 16),
            (h == 0u) ? (d0_w & 0xFFFFu) : (d0_w >> 16),
            (h == 0u) ? (d1_x & 0xFFFFu) : (d1_x >> 16),
            (h == 0u) ? (d1_y & 0xFFFFu) : (d1_y >> 16),
            (h == 0u) ? (d1_z & 0xFFFFu) : (d1_z >> 16),
            (h == 0u) ? (d1_w & 0xFFFFu) : (d1_w >> 16),
        };
        const uint32_t kk0 = kbase + g * 128u + h * 8u;
        ferrite_w52_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const ferrite_w52_bf16v8 af0 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 0u);
            const ferrite_w52_bf16v8 af1 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 16u);
            const ferrite_w52_bf16v8 af2 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 32u);
            const ferrite_w52_bf16v8 af3 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 48u);
            raw = ferrite_w52_wmma_bf16(af0, ferrite_w52_perm8(cw[0], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af1, ferrite_w52_perm8(cw[1], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af2, ferrite_w52_perm8(cw[2], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af3, ferrite_w52_perm8(cw[3], p01, p23), raw);
        }
        {
            const ferrite_w52_bf16v8 af4 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 64u);
            const ferrite_w52_bf16v8 af5 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 80u);
            const ferrite_w52_bf16v8 af6 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 96u);
            const ferrite_w52_bf16v8 af7 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 112u);
            raw = ferrite_w52_wmma_bf16(af4, ferrite_w52_perm8(cw[4], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af5, ferrite_w52_perm8(cw[5], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af6, ferrite_w52_perm8(cw[6], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af7, ferrite_w52_perm8(cw[7], p01, p23), raw);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = fmaf(raw[j], wsc, acc[j]);
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (h * 8u + j < t_cnt) s_part[wave][h * 8u + j][c] = acc[j];
    }
    __syncthreads();
    constexpr uint32_t PW = PW_EM;
    if (write_cmax) {
        if (tid < t_cnt * 16u) {
            const uint32_t m = tid >> 4u, n = tid & 15u;
            const uint32_t vidn = chunk * 16u + n;
            float sum = s_part[0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum += s_part[w][m][n];
            const float v = (vidn < vocab) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum)) : -INFINITY;
            const int32_t id = (vidn < vocab) ? static_cast<int32_t>(vidn) : -1;
            const uint64_t o = (static_cast<uint64_t>(row0 + m) * n_chunks + chunk) * PW + n;
            part_val[o] = v;
            part_id[o] = id;
            float mv = v;
            #pragma unroll
            for (uint32_t d = 8u; d >= 1u; d >>= 1u) {
                mv = fmaxf(mv, __shfl_xor(mv, d, 32));
            }
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(row0 + m) * n_chunks + chunk] = mv;
            }
        }
        return;
    }
    {
        const uint32_t m = tid >> 4, n = tid & 15u;
        const uint32_t vidn = chunk * 16u + n;
        float sum = -INFINITY;
        if (m < t_cnt) {
            sum = s_part[0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum += s_part[w][m][n];
        }
        __syncthreads();
        if (m < t_cnt) {
            s_part[0][m][n] = (vidn < vocab) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum)) : -INFINITY;
        }
        if (m == 0u) {
            reinterpret_cast<int32_t*>(&s_part[1][0][0])[n] =
                (vidn < vocab) ? static_cast<int32_t>(vidn) : -1;
        }
    }
    __syncthreads();

    if (tid < t_cnt * 16u) {
        const uint32_t m = tid >> 4u, p = tid & 15u;
        const float v = s_part[0][m][p];
        const int32_t id = reinterpret_cast<int32_t*>(&s_part[1][0][0])[p];
        uint32_t rank = p;
        if (id >= 0) {
            rank = 0u;
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                const float vq = s_part[0][m][q];
                const int32_t iq = reinterpret_cast<int32_t*>(&s_part[1][0][0])[q];
                if (iq >= 0 && (vq > v || (vq == v && iq < id))) ++rank;
            }
        }
        if (rank < PW) {
            const uint64_t o = (static_cast<uint64_t>(row0 + m) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

template <uint32_t PW_EM = 16u>
__device__ __forceinline__ void ferrite_w53_head_body_dual(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [vocab, hidden / 128] u8
    float* __restrict__ part_val,           // [n_rows, n_chunks * PW_EM] f32 (+ cmax if bit31 set)
    int32_t* __restrict__ part_id,          // same shape; -1 = unfilled
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows_in                      // low 16: 1..=32; bit31 = cmax fast path
) {
    __shared__ float s_part[2][8][16][16];
    __shared__ float s_val[2][16][16];
    __shared__ int32_t s_id[16];

    const uint32_t n_rows = n_rows_in & 0xFFFFu;
    const bool write_cmax = (n_rows_in & 0x80000000u) != 0u;
    const uint32_t chunk = blockIdx.x;
    const uint32_t t_cnt0 = min(16u, n_rows);
    const uint32_t t_cnt1 = (n_rows > 16u) ? min(16u, n_rows - 16u) : 0u;
    const uint32_t total_t = t_cnt0 + t_cnt1;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t vid = chunk * 16u + c;

    const uint32_t kbase = wave * 256u;
    const uint32_t crow = (vid < vocab) ? vid : (vocab - 1u);
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow0 = x + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;
    const uint16_t* xrow1 = x + static_cast<uint64_t>(min(16u + c, n_rows - 1u)) * hidden;

    const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(&splane[wave * 2u]);
    const uint16_t z_pair = *reinterpret_cast<const uint16_t*>(&zplane[wave * 2u]);
    const uint4 cq0 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u) * 32u + h * 16u);
    const uint4 cq1 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u + 1u) * 32u + h * 16u);

    float acc0[8], acc1[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const float wsc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g == 0u ? (sc_pair & 0xFFFFu) : (sc_pair >> 16))));
        const int32_t z = static_cast<int32_t>(
            g == 0u ? (z_pair & 0xFFu) : (z_pair >> 8));
        const uint32_t p01 = ferrite_w52_bcode(0u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(1u, 0u, z)) << 16u);
        const uint32_t p23 = ferrite_w52_bcode(2u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(3u, 0u, z)) << 16u);
        const uint4 cq = (g == 0u) ? cq0 : cq1;
        ferrite_w52_f32v8 raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w52_f32v8 raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #define FERRITE_W53_DP_STEP(KS, FIELD, FROM_PEER)                                   \
            {                                                                           \
                const uint32_t kk = kbase + g * 128u + (KS) * 16u;                      \
                const ferrite_w52_bf16v8 af0 =                                              \
                    *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow0 + kk + h * 8u);      \
                const uint32_t p = __shfl_xor((FIELD), 16, 32);                         \
                const uint32_t dw = (FROM_PEER) ? p : (FIELD);                          \
                const uint32_t cw = (h == 0u) ? (dw & 0xFFFFu) : (dw >> 16);            \
                const ferrite_w52_bf16v8 bf = ferrite_w52_perm8(cw, p01, p23);                  \
                raw0 = ferrite_w52_wmma_bf16(af0, bf, raw0);                                \
                if (t_cnt1 != 0u) {                                                     \
                    const ferrite_w52_bf16v8 af1 =                                          \
                        *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow1 + kk + h * 8u);  \
                    raw1 = ferrite_w52_wmma_bf16(af1, bf, raw1);                            \
                }                                                                       \
            }
        FERRITE_W53_DP_STEP(0u, cq.x, h != 0u);
        FERRITE_W53_DP_STEP(1u, cq.y, h != 0u);
        FERRITE_W53_DP_STEP(2u, cq.z, h != 0u);
        FERRITE_W53_DP_STEP(3u, cq.w, h != 0u);
        FERRITE_W53_DP_STEP(4u, cq.x, h == 0u);
        FERRITE_W53_DP_STEP(5u, cq.y, h == 0u);
        FERRITE_W53_DP_STEP(6u, cq.z, h == 0u);
        FERRITE_W53_DP_STEP(7u, cq.w, h == 0u);
        #undef FERRITE_W53_DP_STEP
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] = fmaf(raw0[j], wsc, acc0[j]);
            acc1[j] = fmaf(raw1[j], wsc, acc1[j]);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        s_part[0][wave][h * 8u + j][c] = acc0[j];
        s_part[1][wave][h * 8u + j][c] = acc1[j];
    }
    __syncthreads();
    constexpr uint32_t PW = PW_EM;
    if (write_cmax) {
        const uint32_t m = tid >> 4u, n = tid & 15u;
        const uint32_t vidn = chunk * 16u + n;
        if (m < t_cnt0) {
            float sum0 = s_part[0][0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum0 += s_part[0][w][m][n];
            const uint16_t b0 = (vidn < vocab) ? ferrite_f32_to_bf16(sum0) : 0xFF80u;
            const float v0 = ferrite_bf16_to_f32(b0);
            const uint64_t o0 = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            reinterpret_cast<uint16_t*>(part_val)[o0] = b0;
            float mv0 = v0;
            #pragma unroll
            for (uint32_t d = 8u; d >= 1u; d >>= 1u) {
                mv0 = fmaxf(mv0, __shfl_xor(mv0, d, 32));
            }
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(m) * n_chunks + chunk] = mv0;
            }
        }
        if (m < t_cnt1) {
            float sum1 = s_part[1][0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum1 += s_part[1][w][m][n];
            const uint16_t b1 = (vidn < vocab) ? ferrite_f32_to_bf16(sum1) : 0xFF80u;
            const float v1 = ferrite_bf16_to_f32(b1);
            const uint64_t o1 = (static_cast<uint64_t>(16u + m) * n_chunks + chunk) * PW + n;
            reinterpret_cast<uint16_t*>(part_val)[o1] = b1;
            float mv1 = v1;
            #pragma unroll
            for (uint32_t d = 8u; d >= 1u; d >>= 1u) {
                mv1 = fmaxf(mv1, __shfl_xor(mv1, d, 32));
            }
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(16u + m) * n_chunks + chunk] = mv1;
            }
        }
        return;
    }
    {
        const uint32_t m = tid >> 4, n = tid & 15u;
        float sum0 = s_part[0][0][m][n];
        float sum1 = s_part[1][0][m][n];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sum0 += s_part[0][w][m][n];
            sum1 += s_part[1][w][m][n];
        }
        const uint32_t vidn = chunk * 16u + n;
        s_val[0][m][n] = (vidn < vocab) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum0)) : -INFINITY;
        s_val[1][m][n] = (vidn < vocab) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum1)) : -INFINITY;
        if (m == 0u) s_id[n] = (vidn < vocab) ? static_cast<int32_t>(vidn) : -1;
    }
    __syncthreads();

    for (uint32_t e = tid; e < total_t * 16u; e += 256u) {
        const uint32_t m = e >> 4u, p = e & 15u;
        const uint32_t tile = (m < t_cnt0) ? 0u : 1u;
        const uint32_t mm = m - (tile * t_cnt0);
        const uint32_t row = (m < t_cnt0) ? m : (16u + mm);
        const float v = s_val[tile][mm][p];
        const int32_t id = s_id[p];
        uint32_t rank = p;
        if (id >= 0) {
            rank = 0u;
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                const float vq = s_val[tile][mm][q];
                const int32_t iq = s_id[q];
                if (iq >= 0 && (vq > v || (vq == v && iq < id))) ++rank;
            }
        }
        if (rank < PW) {
            const uint64_t o = (static_cast<uint64_t>(row) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// Wave 70C PROMOTED: 54-VGPR / 4 KiB LDS single-tile WMMA draft head with
// early af0..3 preload before permlanex16/perm8. Supports both cmax fast path
// (bit31 set: packed bf16 part_val + zero part_id writes) and sorted 16-wide path.
extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_dflash_draft_head_u2_topk_r4(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t t_count
) {
    __shared__ float s_part[8][8][16];
    const uint32_t n_rows = t_count & 0xFFFFu;
    const bool write_cmax = (t_count & 0x80000000u) != 0u;
    const uint32_t t_cnt = min(8u, n_rows);
    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t vid = chunk * 16u + c;
    const uint32_t crow = (vid < vocab) ? vid : (vocab - 1u);
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow = x + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;
    const uint32_t sh = h << 4u;
    constexpr uint32_t PW = 16u;
    const uint32_t kbase = wave * 256u;

    const uint32_t sc_or_z = (h == 0u)
        ? *reinterpret_cast<const uint32_t*>(&splane[wave * 2u])
        : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&zplane[wave * 2u]));
    const uint32_t sz_peer = ferrite_df_xor16_u32(sc_or_z);
    const uint32_t sc_pair = (h == 0u) ? sc_or_z : sz_peer;
    const uint16_t z_pair = static_cast<uint16_t>((h == 0u) ? sz_peer : sc_or_z);
    const uint4 cq0 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u) * 32u + h * 16u);
    const uint4 cq1 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u + 1u) * 32u + h * 16u);

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t kk0 = kbase + g * 128u + h * 8u;
        const ferrite_w52_bf16v8 af0 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 0u);
        const ferrite_w52_bf16v8 af1 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 16u);
        const ferrite_w52_bf16v8 af2 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 32u);
        const ferrite_w52_bf16v8 af3 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 48u);
        const float wsc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g == 0u ? (sc_pair & 0xFFFFu) : (sc_pair >> 16))));
        const int32_t z = static_cast<int32_t>(
            g == 0u ? (z_pair & 0xFFu) : (z_pair >> 8));
        const uint32_t p01 = ferrite_w52_bcode(0u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(1u, 0u, z)) << 16u);
        const uint32_t p23 = ferrite_w52_bcode(2u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(3u, 0u, z)) << 16u);
        const uint4 cq = (g == 0u) ? cq0 : cq1;
        const uint32_t px = ferrite_df_xor16_u32(cq.x);
        const uint32_t py = ferrite_df_xor16_u32(cq.y);
        const uint32_t pz = ferrite_df_xor16_u32(cq.z);
        const uint32_t pw = ferrite_df_xor16_u32(cq.w);
        const uint32_t d0_x = (h != 0u) ? px : cq.x;
        const uint32_t d0_y = (h != 0u) ? py : cq.y;
        const uint32_t d0_z = (h != 0u) ? pz : cq.z;
        const uint32_t d0_w = (h != 0u) ? pw : cq.w;
        const uint32_t d1_x = (h == 0u) ? px : cq.x;
        const uint32_t d1_y = (h == 0u) ? py : cq.y;
        const uint32_t d1_z = (h == 0u) ? pz : cq.z;
        const uint32_t d1_w = (h == 0u) ? pw : cq.w;
        const uint32_t cw[8] = {
            __builtin_amdgcn_ubfe(d0_x, sh, 16u),
            __builtin_amdgcn_ubfe(d0_y, sh, 16u),
            __builtin_amdgcn_ubfe(d0_z, sh, 16u),
            __builtin_amdgcn_ubfe(d0_w, sh, 16u),
            __builtin_amdgcn_ubfe(d1_x, sh, 16u),
            __builtin_amdgcn_ubfe(d1_y, sh, 16u),
            __builtin_amdgcn_ubfe(d1_z, sh, 16u),
            __builtin_amdgcn_ubfe(d1_w, sh, 16u),
        };
        ferrite_w52_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        raw = ferrite_w52_wmma_bf16(af0, ferrite_w52_perm8(cw[0], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af1, ferrite_w52_perm8(cw[1], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af2, ferrite_w52_perm8(cw[2], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af3, ferrite_w52_perm8(cw[3], p01, p23), raw);
        {
            const ferrite_w52_bf16v8 af4 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 64u);
            const ferrite_w52_bf16v8 af5 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 80u);
            const ferrite_w52_bf16v8 af6 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 96u);
            const ferrite_w52_bf16v8 af7 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 112u);
            raw = ferrite_w52_wmma_bf16(af4, ferrite_w52_perm8(cw[4], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af5, ferrite_w52_perm8(cw[5], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af6, ferrite_w52_perm8(cw[6], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af7, ferrite_w52_perm8(cw[7], p01, p23), raw);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = fmaf(raw[j], wsc, acc[j]);
    }
    if (h == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j < t_cnt) s_part[wave][j][c] = acc[j];
        }
    }
    __syncthreads();
    if (tid < t_cnt * 16u) {
        const uint32_t m = tid >> 4u, n = tid & 15u;
        const uint32_t vidn = chunk * 16u + n;
        float sum = s_part[0][m][n];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) sum += s_part[w][m][n];
        if (write_cmax) {
            const uint16_t b16 = (vidn < vocab) ? ferrite_f32_to_bf16(sum) : 0xFF80u;
            const float v = ferrite_bf16_to_f32(b16);
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            reinterpret_cast<uint16_t*>(part_val)[o] = b16;
            float mv = v;
            mv = fmaxf(mv, ferrite_df_xor8_f(mv));
            mv = fmaxf(mv, ferrite_df_xor4_f(mv));
            mv = fmaxf(mv, ferrite_df_xor2_f(mv));
            mv = fmaxf(mv, ferrite_df_xor1_f(mv));
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(m) * n_chunks + chunk] = mv;
            }
        } else {
            float v = (vidn < vocab) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum)) : -INFINITY;
            int32_t id = (vidn < vocab) ? static_cast<int32_t>(vidn) : -1;
            int32_t sort_id = (id < 0) ? 0x7FFFFFFF : id;
            #pragma unroll
            for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
                #pragma unroll
                for (uint32_t j = k >> 1u; j >= 1u; j >>= 1u) {
                    const float pv = __shfl_xor(v, j, 32);
                    const int32_t pi = __shfl_xor(sort_id, j, 32);
                    const bool dir = ((n & k) == 0u);
                    const bool beats = (pv > v) || (pv == v && pi < sort_id);
                    const bool rbeats = (v > pv) || (v == pv && sort_id < pi);
                    const bool swap = dir
                        ? (((n & j) == 0u) ? beats : rbeats)
                        : (((n & j) == 0u) ? rbeats : beats);
                    if (swap) { v = pv; sort_id = pi; }
                }
            }
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            part_val[o] = v;
            part_id[o] = (sort_id == 0x7FFFFFFF) ? -1 : sort_id;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_dflash_draft_head_u2_topk_r4_batch(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows,
    uint32_t n_seqs
) {
    (void)n_seqs;
    // Wave 53B: single-weight-pass dual-tile body (grid.y = 1 covers up to
    // 32 rows; byte-identical partials to the Wave 52B two-window launch).
    ferrite_w53_head_body_dual(x, codes, scales, zeros, part_val, part_id,
                           hidden, vocab, n_rows);
}

// ---------------------------------- Wave 59B PROBE: per-chunk top-K filter
// Narrow-emission twins of the routed batch head (PROBE-ONLY: not in the
// manifest; loaded via the Wave 42B probe seam). Identical ABI; the dot,
// bf16 rounding and rank rules are verbatim, but only the chunk's top
// PW_EM entries are emitted as a compact sorted prefix, so the partial
// plane stride becomes n_chunks * PW_EM and the caller must pass the same
// pw to ferrite_dflash_topk_merge. Exactness for the global top-DF_RERANK_R
// requires max per-chunk top-32 membership <= PW_EM (measured by the
// FERRITE_W59B_MICRO chunk-hits probe).
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w59_head_pw4_batch(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows,
    uint32_t n_seqs
) {
    (void)n_seqs;
    ferrite_w53_head_body_dual<4u>(x, codes, scales, zeros, part_val, part_id,
                               hidden, vocab, n_rows);
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w59_head_pw8_batch(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows,
    uint32_t n_seqs
) {
    (void)n_seqs;
    ferrite_w53_head_body_dual<8u>(x, codes, scales, zeros, part_val, part_id,
                               hidden, vocab, n_rows);
}

// ----------------------------------------- Wave 59B PROBE: 16-wave merge
// The routed ferrite_dflash_topk_merge body at 512 threads (16 waves): halves
// the serial per-thread chunk walk over the 15,520-chunk window; same
// per-thread 32-entry list, same 2-winner rounds epilogue widened to 16
// staged waves. Same ABI, launched with blockDim.x = 512. Exact by the
// same argument as the routed body (window top-32 fold).
extern "C" __global__ __launch_bounds__(512)
void ferrite_w59_topk_merge_w512(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    uint32_t n_chunks,
    uint32_t c0,
    uint32_t cspan,
    uint32_t out_k,
    uint32_t pw
) {
    (void)n_chunks;
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float rlist[32];
    int32_t ridx[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) { rlist[j] = -INFINITY; ridx[j] = 0x7FFFFFFF; }
    __syncthreads();

    const uint32_t w0 = c0 + ferrite_block_y() * cspan;
    const uint32_t w1 = (w0 + cspan < n_chunks) ? (w0 + cspan) : n_chunks;
    for (uint32_t c = w0 + tid; c < w1; c += 512u) {
        const uint64_t base = (static_cast<uint64_t>(t) * n_chunks + c) * pw;
        for (uint32_t h0 = 0u; h0 < pw; h0 += 16u) {
            const uint32_t nh = (pw - h0 < 16u) ? (pw - h0) : 16u;
            float vals[16];
            int32_t ids[16];
            const float4* pv4 = reinterpret_cast<const float4*>(part_val + base + h0);
            const int4* pi4 = reinterpret_cast<const int4*>(part_id + base + h0);
            const uint32_t nvec = nh >> 2u;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (q >= nvec) break;
                const float4 fv = pv4[q];
                const int4 iv = pi4[q];
                vals[q * 4u] = fv.x; vals[q * 4u + 1u] = fv.y;
                vals[q * 4u + 2u] = fv.z; vals[q * 4u + 3u] = fv.w;
                ids[q * 4u] = iv.x; ids[q * 4u + 1u] = iv.y;
                ids[q * 4u + 2u] = iv.z; ids[q * 4u + 3u] = iv.w;
            }
            bool stop = false;
            for (uint32_t j = 0u; j < nh && !stop; ++j) {
                const int32_t id = ids[j];
                if (id < 0) break;
                const float v = vals[j];
                if (v < rlist[31u] || (v == rlist[31u] && id >= ridx[31u])) {
                    stop = true;
                    continue;
                }
                uint32_t p = 0u;
                while (p < 32u && !(v > rlist[p] || (v == rlist[p] && id < ridx[p]))) ++p;
                for (uint32_t q = 31u; q > p; --q) { rlist[q] = rlist[q - 1u]; ridx[q] = ridx[q - 1u]; }
                rlist[p] = v;
                ridx[p] = id;
            }
        }
    }
    __syncthreads();

    __shared__ float s_kv[2][2][16];
    __shared__ int32_t s_ki[2][2][16];
    for (uint32_t r = 0u; r < out_k / 2u; ++r) {
        float mv[2];
        int32_t mi[2];
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            mv[k] = -INFINITY;
            mi[k] = 0x7FFFFFFF;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if ((k > 0u) && (ridx[j] == mi[0])) continue;
                if (rlist[j] > mv[k] || (rlist[j] == mv[k] && ridx[j] < mi[k])) {
                    mv[k] = rlist[j]; mi[k] = ridx[j];
                }
            }
            #pragma unroll
            for (uint32_t o = 16u; o >= 1u; o >>= 1u) {
                const float ov = __shfl_xor(mv[k], o);
                const int32_t oi = __shfl_xor(mi[k], o);
                if (ov > mv[k] || (ov == mv[k] && oi < mi[k])) { mv[k] = ov; mi[k] = oi; }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                s_kv[r & 1u][k][wave] = mv[k];
                s_ki[r & 1u][k][wave] = mi[k];
            }
        }
        __syncthreads();
        float gv[2];
        int32_t gi[2];
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            gv[k] = -INFINITY;
            gi[k] = 0x7FFFFFFF;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                #pragma unroll
                for (uint32_t k2 = 0u; k2 < 2u; ++k2) {
                    const float v = s_kv[r & 1u][k2][w];
                    const int32_t id = s_ki[r & 1u][k2][w];
                    if (k > 0u && id == gi[0]) continue;
                    if (v > gv[k] || (v == gv[k] && id < gi[k])) { gv[k] = v; gi[k] = id; }
                }
            }
            if (tid == 0u) {
                const uint64_t orow =
                    (static_cast<uint64_t>(t) * gridDim.y + ferrite_block_y()) * out_k;
                cand_val[orow + r * 2u + k] = gv[k];
                cand_id[orow + r * 2u + k] = (gi[k] == 0x7FFFFFFF) ? -1 : gi[k];
            }
            if (gi[k] == 0x7FFFFFFF) continue;
            bool removed = false;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                if (!removed && rlist[j] == gv[k] && ridx[j] == gi[k]) {
                    rlist[j] = -INFINITY;
                    removed = true;
                }
            }
        }
    }
}

// ------------------------------------ Wave 59B PROBE: rank-select s2 merge
// Two-stage merge stage 2 by rank counting instead of 16 extraction rounds:
// G sorted window lists of out_k entries (the stage-1 output layout) live
// in LDS; thread e counts how many entries beat entry e (G*out_k compares,
// LDS-resident, fully parallel across G*out_k threads), then the winner
// with rank < out_k writes itself. The routed s2 pays ~130 us of
// barrier/butterfly rounds for 512 entries; this body is one parallel
// counting pass. Output order and tie rule (value desc, id asc) are the
// routed body's verbatim -> byte-identical cand lists. grid (rows, 1),
// block G*out_k threads (512 for G=16, out_k=32).
extern "C" __global__ __launch_bounds__(512)
void ferrite_w59_merge_s2_rank(
    const float* __restrict__ part_val,   // [rows, g * out_k]
    const int32_t* __restrict__ part_id,
    float* __restrict__ cand_val,         // [rows, out_k]
    int32_t* __restrict__ cand_id,
    uint32_t g,                           // window lists per row
    uint32_t out_k                        // 32
) {
    const uint32_t t = blockIdx.x;
    const uint32_t e = threadIdx.x;
    __shared__ float s_v[512];
    __shared__ int32_t s_i[512];
    if (e < g * out_k) {
        const uint64_t o = (static_cast<uint64_t>(t) * g) * out_k + e;
        s_v[e] = part_val[o];
        s_i[e] = part_id[o];
    }
    __syncthreads();
    if (e >= g * out_k) return;
    const float v = s_v[e];
    const int32_t id = s_i[e];
    uint32_t rank = 0u;
    for (uint32_t q = 0u; q < g * out_k; ++q) {
        const float vq = s_v[q];
        const int32_t iq = s_i[q];
        if (vq > v || (vq == v && iq < id)) ++rank;
    }
    if (rank < out_k) {
        const uint64_t o = static_cast<uint64_t>(t) * out_k + rank;
        cand_val[o] = v;
        cand_id[o] = (id == 0x7FFFFFFF) ? -1 : id;
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void ferrite_w52_head_wmma(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows,
    uint32_t n_seqs
) {
    (void)n_seqs;
    ferrite_w52_head_body(x, codes, scales, zeros, part_val, part_id,
                      hidden, vocab, n_rows);
}

// -------------------------------- Wave 53B PROBE: C=1 head tuning twins
// Wave 52B left the C=1 head (7 rows) at 0.681 ms (target <= 0.50 ms).
// Two geometry twins, probe-only until an adjacent A/B wins with 0 spills:
//   ferrite_w53_head_nt32 — N_TILE=32: TWO 16-vocab chunks per workgroup share
//     ONE x A-fragment load per K step and one LDS reduce plane; grid.x
//     halves (x traffic halved, weight traffic unchanged).
//   ferrite_w53_head_k4 — 4-wave 512-K split (block 128): half the waves, half
//     the LDS partials, 4-way cross-wave fold (different association ->
//     same ~1e-5 WMMA noise band as every WMMA variant).
// Both keep the Wave 52B per-group scale fold, bf16 rounding, ties-to-lower
// rank and 16-wide emission verbatim.
extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_w53_head_nt32(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows
) {
    __shared__ float s_part[2][8][16][16];
    __shared__ float s_val[2][16][16];
    __shared__ int32_t s_id[2][16];

    const uint32_t chunk_a = blockIdx.x * 2u;
    const uint32_t chunk_b = chunk_a + 1u;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const bool has_b = (chunk_b < n_chunks);
    const uint32_t t_cnt = min(16u, n_rows);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t groups = hidden / 128u;
    const uint32_t kbase = wave * 256u;

    const uint32_t crow_a = (chunk_a * 16u + c < vocab) ? chunk_a * 16u + c : (vocab - 1u);
    const uint32_t crow_b = has_b
        ? ((chunk_b * 16u + c < vocab) ? chunk_b * 16u + c : (vocab - 1u))
        : crow_a;
    const uint8_t* cplane_a = codes + static_cast<uint64_t>(crow_a) * (hidden / 4u);
    const uint8_t* cplane_b = codes + static_cast<uint64_t>(crow_b) * (hidden / 4u);
    const uint16_t* splane_a = scales + static_cast<uint64_t>(crow_a) * groups;
    const uint16_t* splane_b = scales + static_cast<uint64_t>(crow_b) * groups;
    const uint8_t* zplane_a = zeros + static_cast<uint64_t>(crow_a) * groups;
    const uint8_t* zplane_b = zeros + static_cast<uint64_t>(crow_b) * groups;
    const uint16_t* xrow = x + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;

    float acc_a[8], acc_b[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) { acc_a[j] = 0.0f; acc_b[j] = 0.0f; }

    #pragma unroll 1
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t gi = wave * 2u + g;
        const float wsc_a = __half2float(
            *reinterpret_cast<const __half*>(&splane_a[gi]));
        const int32_t z_a = static_cast<int32_t>(zplane_a[gi]);
        const bool lut_a = (z_a <= 3);
        const float wsc_b = __half2float(
            *reinterpret_cast<const __half*>(&splane_b[gi]));
        const int32_t z_b = static_cast<int32_t>(zplane_b[gi]);
        const bool lut_b = (z_b <= 3);
        ferrite_w52_f32v8 raw_a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w52_f32v8 raw_b = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kk = kbase + g * 128u + ks * 16u;
            const ferrite_w52_bf16v8 af = *reinterpret_cast<const ferrite_w52_bf16v8*>(
                xrow + kk + h * 8u);
            const uint32_t cw_a = *reinterpret_cast<const uint16_t*>(
                cplane_a + (kk >> 2) + h * 2u);
            ferrite_w52_bf16v8 bfa;
            bfa.s0 = ferrite_w52_bcode(cw_a,  0u, z_a, lut_a);
            bfa.s1 = ferrite_w52_bcode(cw_a,  2u, z_a, lut_a);
            bfa.s2 = ferrite_w52_bcode(cw_a,  4u, z_a, lut_a);
            bfa.s3 = ferrite_w52_bcode(cw_a,  6u, z_a, lut_a);
            bfa.s4 = ferrite_w52_bcode(cw_a,  8u, z_a, lut_a);
            bfa.s5 = ferrite_w52_bcode(cw_a, 10u, z_a, lut_a);
            bfa.s6 = ferrite_w52_bcode(cw_a, 12u, z_a, lut_a);
            bfa.s7 = ferrite_w52_bcode(cw_a, 14u, z_a, lut_a);
            raw_a = ferrite_w52_wmma_bf16(af, bfa, raw_a);
            if (has_b) {
                const uint32_t cw_b = *reinterpret_cast<const uint16_t*>(
                    cplane_b + (kk >> 2) + h * 2u);
                ferrite_w52_bf16v8 bfb;
                bfb.s0 = ferrite_w52_bcode(cw_b,  0u, z_b, lut_b);
                bfb.s1 = ferrite_w52_bcode(cw_b,  2u, z_b, lut_b);
                bfb.s2 = ferrite_w52_bcode(cw_b,  4u, z_b, lut_b);
                bfb.s3 = ferrite_w52_bcode(cw_b,  6u, z_b, lut_b);
                bfb.s4 = ferrite_w52_bcode(cw_b,  8u, z_b, lut_b);
                bfb.s5 = ferrite_w52_bcode(cw_b, 10u, z_b, lut_b);
                bfb.s6 = ferrite_w52_bcode(cw_b, 12u, z_b, lut_b);
                bfb.s7 = ferrite_w52_bcode(cw_b, 14u, z_b, lut_b);
                raw_b = ferrite_w52_wmma_bf16(af, bfb, raw_b);
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc_a[j] = fmaf(raw_a[j], wsc_a, acc_a[j]);
            acc_b[j] = fmaf(raw_b[j], wsc_b, acc_b[j]);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        s_part[0][wave][h * 8u + j][c] = acc_a[j];
        s_part[1][wave][h * 8u + j][c] = acc_b[j];
    }
    __syncthreads();
    {
        const uint32_t m = tid >> 4, n = tid & 15u;
        float sum_a = s_part[0][0][m][n];
        float sum_b = s_part[1][0][m][n];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sum_a += s_part[0][w][m][n];
            sum_b += s_part[1][w][m][n];
        }
        const uint32_t vid_a = chunk_a * 16u + n;
        const uint32_t vid_b = chunk_b * 16u + n;
        s_val[0][m][n] = (vid_a < vocab)
            ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum_a)) : -INFINITY;
        s_val[1][m][n] = (has_b && vid_b < vocab)
            ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum_b)) : -INFINITY;
        if (m == 0u) {
            s_id[0][n] = (vid_a < vocab) ? static_cast<int32_t>(vid_a) : 0x7FFFFFFF;
            s_id[1][n] = (has_b && vid_b < vocab)
                ? static_cast<int32_t>(vid_b) : 0x7FFFFFFF;
        }
    }
    __syncthreads();

    constexpr uint32_t PW = 16u;
    #pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        const uint32_t chunk = chunk_a + t;
        if (t == 1u && !has_b) break;
        for (uint32_t i = tid; i < t_cnt * PW; i += 256u) {
            const uint32_t r = i / PW, j = i % PW;
            const uint64_t o = (static_cast<uint64_t>(r) * n_chunks + chunk) * PW + j;
            part_val[o] = -INFINITY;
            part_id[o] = -1;
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        const uint32_t chunk = chunk_a + t;
        if (t == 1u && !has_b) break;
        if (tid < t_cnt * 16u) {
            const uint32_t m = tid >> 4u, p = tid & 15u;
            const float v = s_val[t][m][p];
            const int32_t id = s_id[t][p];
            uint32_t rank = 0u;
            #pragma unroll
            for (uint32_t q = 0u; q < 16u; ++q) {
                const float vq = s_val[t][m][q];
                const int32_t iq = s_id[t][q];
                if (vq > v || (vq == v && iq < id)) ++rank;
            }
            if (rank < 16u) {
                const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + rank;
                part_val[o] = v;
                part_id[o] = id;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void ferrite_w53_head_k4(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    uint32_t hidden,
    uint32_t vocab,
    uint32_t n_rows
) {
    __shared__ float s_part[4][16][16];
    __shared__ float s_val[16][16];
    __shared__ int32_t s_id[16];

    const uint32_t chunk = blockIdx.x;
    const uint32_t t_cnt = min(16u, n_rows);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;          // 0..3
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (vocab + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t vid = chunk * 16u + c;
    const uint32_t kbase = wave * 512u;      // 4 waves x 512 K

    const uint32_t crow = (vid < vocab) ? vid : (vocab - 1u);
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow = x
        + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t gi = wave * 4u + g;
        const float wsc = __half2float(
            *reinterpret_cast<const __half*>(&splane[gi]));
        const int32_t z = static_cast<int32_t>(zplane[gi]);
        const bool lut_ok = (z <= 3);
        ferrite_w52_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kk = kbase + g * 128u + ks * 16u;
            const ferrite_w52_bf16v8 af = *reinterpret_cast<const ferrite_w52_bf16v8*>(
                xrow + kk + h * 8u);
            const uint32_t cw = *reinterpret_cast<const uint16_t*>(
                cplane + (kk >> 2) + h * 2u);
            ferrite_w52_bf16v8 bf;
            bf.s0 = ferrite_w52_bcode(cw,  0u, z, lut_ok);
            bf.s1 = ferrite_w52_bcode(cw,  2u, z, lut_ok);
            bf.s2 = ferrite_w52_bcode(cw,  4u, z, lut_ok);
            bf.s3 = ferrite_w52_bcode(cw,  6u, z, lut_ok);
            bf.s4 = ferrite_w52_bcode(cw,  8u, z, lut_ok);
            bf.s5 = ferrite_w52_bcode(cw, 10u, z, lut_ok);
            bf.s6 = ferrite_w52_bcode(cw, 12u, z, lut_ok);
            bf.s7 = ferrite_w52_bcode(cw, 14u, z, lut_ok);
            raw = ferrite_w52_wmma_bf16(af, bf, raw);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc[j] = fmaf(raw[j], wsc, acc[j]);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        s_part[wave][h * 8u + j][c] = acc[j];
    }
    __syncthreads();
    {
        // 128 threads cover the 16x16 plane as two m-halves.
        const uint32_t n = tid & 15u;
        const uint32_t m0 = tid >> 4u;   // 0..7
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t m = m0 + mi * 8u;
            float sum = s_part[0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 4u; ++w) sum += s_part[w][m][n];
            const uint32_t vidn = chunk * 16u + n;
            s_val[m][n] = (vidn < vocab)
                ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum)) : -INFINITY;
            if (m == 0u) {
                s_id[n] = (vidn < vocab)
                    ? static_cast<int32_t>(vidn) : 0x7FFFFFFF;
            }
        }
    }
    __syncthreads();

    constexpr uint32_t PW = 16u;
    for (uint32_t i = tid; i < t_cnt * PW; i += 128u) {
        const uint32_t r = i / PW, j = i % PW;
        const uint64_t o = (static_cast<uint64_t>(r) * n_chunks + chunk) * PW + j;
        part_val[o] = -INFINITY;
        part_id[o] = -1;
    }
    __syncthreads();
    if (tid < t_cnt * 16u) {
        const uint32_t m = tid >> 4u, p = tid & 15u;
        const float v = s_val[m][p];
        const int32_t id = s_id[p];
        uint32_t rank = 0u;
        #pragma unroll
        for (uint32_t q = 0u; q < 16u; ++q) {
            const float vq = s_val[m][q];
            const int32_t iq = s_id[q];
            if (vq > v || (vq == v && iq < id)) ++rank;
        }
        if (rank < 16u) {
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + rank;
            part_val[o] = v;
            part_id[o] = id;
        }
    }
}

// ------------------------------------------- batched-C greedy selector walk
// One block walks one sequence's candidate lattice: block x handles rows
// [x * steps, x * steps + steps) of the batched cand/unary/hp/out planes and
// starts from anchors[x]. The per-step math (sa gather, strided f32 sum,
// strict argmax ties-to-lower-c) is byte-for-byte ferrite_dflash_select's.
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_select_seqs(
    const int32_t* __restrict__ cand,   // [n_seqs * steps, k] i32 global ids
    const float* __restrict__ unary,    // [n_seqs * steps, k] f32 logits
    const uint16_t* __restrict__ hp,    // [n_seqs * steps, rank] bf16
    const int32_t* __restrict__ anchors,// [n_seqs] last committed token per seq
    const uint16_t* __restrict__ pred,  // [vocab, rank] bf16
    const uint16_t* __restrict__ succ,  // [vocab, rank] bf16
    int32_t* __restrict__ out,          // [n_seqs * steps] i32
    uint32_t steps,
    uint32_t k,
    uint32_t rank,
    uint32_t vocab
) {
    __shared__ float s_a[256];
    __shared__ float s_sc[32];
    __shared__ int32_t s_pid;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const bool emit_conf = (steps & 0x80000000u) != 0u;
    const uint32_t n_steps = steps & 0xFFu;
    const uint32_t row0 = blockIdx.x * n_steps;
    float* conf_out = emit_conf
        ? (reinterpret_cast<float*>(out + static_cast<uint64_t>(gridDim.x) * n_steps) + row0)
        : nullptr;
    if (tid == 0u) s_pid = anchors[blockIdx.x];
    cand += static_cast<uint64_t>(row0) * k;
    unary += static_cast<uint64_t>(row0) * k;
    hp += static_cast<uint64_t>(row0) * rank;
    out += row0;
    __syncthreads();

    if (k <= 16u && rank == 256u) {
        for (uint32_t l = 0u; l < n_steps; ++l) {
            const uint32_t row = l;
            const int32_t pid = s_pid;
            const bool pid_ok = (pid >= 0) && (pid < (int32_t)vocab);
            s_a[tid] = pid_ok
                ? ferrite_bf16_to_f32(pred[static_cast<uint64_t>(pid) * 256u + tid]) *
                  ferrite_bf16_to_f32(hp[static_cast<uint64_t>(row) * 256u + tid])
                : 0.0f;
            int32_t cid0 = -1, cid1 = -1;
            float un0 = 0.0f, un1 = 0.0f;
            bool ok0 = false, ok1 = false;
            uint16_t sv0[8], sv1[8];
            const uint32_t c0 = wave;
            const uint32_t c1 = wave + 8u;
            if (c0 < k) {
                cid0 = cand[row * k + c0];
                un0 = unary[row * k + c0];
                ok0 = (cid0 >= 0) && (cid0 < (int32_t)vocab);
                const uint16_t* srow0 = succ + (ok0 ? static_cast<uint64_t>(cid0) * 256u : 0ull);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sv0[j] = srow0[j * 32u + lane];
            }
            if (c1 < k) {
                cid1 = cand[row * k + c1];
                un1 = unary[row * k + c1];
                ok1 = (cid1 >= 0) && (cid1 < (int32_t)vocab);
                const uint16_t* srow1 = succ + (ok1 ? static_cast<uint64_t>(cid1) * 256u : 0ull);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sv1[j] = srow1[j * 32u + lane];
            }
            __syncthreads();

            if (c0 < k) {
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc = __fadd_rn(acc, __fmul_rn(s_a[j * 32u + lane], ferrite_bf16_to_f32(sv0[j])));
                }
                acc = ferrite_df_reduce_sum_dpp(ok0 ? acc : 0.0f);
                if (lane == 0u) s_sc[c0] = ok0 ? __fadd_rn(acc, un0) : un0;
            }
            if (c1 < k) {
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc = __fadd_rn(acc, __fmul_rn(s_a[j * 32u + lane], ferrite_bf16_to_f32(sv1[j])));
                }
                acc = ferrite_df_reduce_sum_dpp(ok1 ? acc : 0.0f);
                if (lane == 0u) s_sc[c1] = ok1 ? __fadd_rn(acc, un1) : un1;
            }
            __syncthreads();

            if (wave == 0u) {
                const float sc_lane = (lane < k) ? s_sc[lane] : -INFINITY;
                float mv = sc_lane;
                int32_t mi = (lane < k) ? static_cast<int32_t>(lane) : 0x7FFFFFFF;
                #define FERRITE_SEL_SQ_MAX(D) \
                    { \
                        const float pv = ferrite_df_xor_f<D>(mv); \
                        const int32_t pi = ferrite_df_xor_i32<D>(mi); \
                        if (pv > mv || (pv == mv && pi < mi)) { mv = pv; mi = pi; } \
                    }
                FERRITE_SEL_SQ_MAX(8u);
                FERRITE_SEL_SQ_MAX(4u);
                FERRITE_SEL_SQ_MAX(2u);
                FERRITE_SEL_SQ_MAX(1u);
                #undef FERRITE_SEL_SQ_MAX
                float p_conf = 0.0f;
                if (emit_conf) {
                    float ex = (lane < k && isfinite(mv)) ? __expf(sc_lane - mv) : 0.0f;
                    ex += ferrite_df_xor_f<8u>(ex);
                    ex += ferrite_df_xor_f<4u>(ex);
                    ex += ferrite_df_xor_f<2u>(ex);
                    ex += ferrite_df_xor_f<1u>(ex);
                    if (lane == 0u && ex > 0.0f && isfinite(ex)) {
                        p_conf = __fdividef(1.0f, ex);
                    }
                }
                if (lane == 0u) {
                    const int32_t tok = cand[row * k + static_cast<uint32_t>(mi)];
                    s_pid = tok;
                    out[row] = tok;
                    if (emit_conf) conf_out[row] = p_conf;
                }
            }
            if (l + 1u < n_steps) __syncthreads();
        }
        return;
    }

    for (uint32_t l = 0u; l < n_steps; ++l) {
        const uint32_t row = l;
        if (l > 0u) __syncthreads(); // s_pid from the previous step
        const int32_t pid = s_pid;
        const bool pid_ok = (pid >= 0) && (pid < (int32_t)vocab);
        for (uint32_t r = tid; r < rank; r += 256u) {
            s_a[r] = pid_ok
                ? ferrite_bf16_to_f32(pred[static_cast<uint64_t>(pid) * rank + r]) *
                  ferrite_bf16_to_f32(hp[static_cast<uint64_t>(row) * rank + r])
                : 0.0f;
        }
        __syncthreads();

        for (uint32_t c = wave; c < k; c += 8u) {
            const int32_t cid = cand[row * k + c];
            const float un = unary[row * k + c];
            const bool ok = (cid >= 0) && (cid < (int32_t)vocab);
            const uint16_t* srow = succ + (ok ? static_cast<uint64_t>(cid) * rank : 0ull);
            float acc = 0.0f;
            #pragma unroll 8
            for (uint32_t r = lane; r < rank; r += 32u) {
                // ref_dflash_select: f32 sums in ascending order, no FMA.
                acc = __fadd_rn(acc, __fmul_rn(s_a[r], ferrite_bf16_to_f32(srow[r])));
            }
            acc = ferrite_df_reduce_sum_dpp(ok ? acc : 0.0f);
            if (lane == 0u) s_sc[c] = ok ? __fadd_rn(acc, un) : un;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t best = 0u;
            float bv = -INFINITY;
            for (uint32_t c2 = 0u; c2 < k; ++c2) {
                if (s_sc[c2] > bv) { bv = s_sc[c2]; best = c2; }
            }
            const int32_t tok = cand[row * k + best];
            s_pid = tok;
            out[row] = tok;
            if (emit_conf) {
                float ex = 0.0f;
                if (isfinite(bv)) {
                    for (uint32_t c2 = 0u; c2 < k; ++c2) ex += __expf(s_sc[c2] - bv);
                }
                conf_out[row] = (ex > 0.0f && isfinite(ex)) ? __fdividef(1.0f, ex) : 0.0f;
            }
        }
        __syncthreads(); // next step rewrites s_a
    }
}


// ===========================================================================
// Wave 40B — the batched C-sequence DFlash2 layer primitives.
//
// At --batch-seqs 4 the Stage-A block pass ran each sequence's 5-layer trunk
// serially: every weight matrix (qkv, o_proj, gate_up, down, conv_proj) was
// streamed from VRAM once PER SEQUENCE (4x), and Stage B launched the
// draft_head per sequence (4 x 139 MiB). These kernels fold all C * 8 rows
// into ONE weight pass each:
//   * ferrite_dflash_bf16_gemm_t32: the plain bf16 GEMM with a t_chunks loop
//     (same bit-exact replay pattern as the affine_i8_gemm_t8 extension);
//   * the affine_i8_gemm_t8 t_chunks extension (in place, no new entry).
// The low-VGPR batched-C draft head (one 139 MiB weight pass for all
// C * 7 mask rows) was built and measured here, LOST the adjacent e2e A/B
// against C per-sequence topk_r4 launches (8.5 ms vs 7.6 ms at C = 4),
// and was removed before merge (keep rule: ship only winners).
// Every kernel: 0 B private segment, 0 VGPR/SGPR spills (ferrite-hsaco-gate).
// ===========================================================================

// ------------------------------------------- batched bf16 GEMM (t_chunks)
// Same gemm_nt seam and BIT-identical per-(row, token) order as
// ferrite_dflash_bf16_gemm_t8: one wave per weight row; the weight row is read
// ONCE and the tokn-row activation chunks replay the identical step loop
// from LDS staging (chunk staging keeps LDS at tokn * k_dim * 2 bytes).
extern "C" __global__ __launch_bounds__(256)
void ferrite_dflash_bf16_gemm_t32(
    const uint16_t* __restrict__ x,   // [tok0..+tokn*t_chunks, k_dim] bf16
    const uint16_t* __restrict__ w,   // [out_dim, k_dim] bf16
    uint16_t* __restrict__ out,       // [tok0..+tokn*t_chunks, out_dim] bf16
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn,                    // rows staged per chunk (8)
    uint32_t t_chunks                 // 8-row chunks folded into one weight pass
) {
    extern __shared__ __align__(16) uint16_t s_x[];  // [tokn][k_dim] bf16
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Single-weight-pass dual-M-tile 16x16x16 BF16 WMMA path for batched C=2..4
    // (total_rows <= 32, caller launches grid.x = out_dim / 16 and lds = 12,288 B):
    // replaces 4x repeated scalar FMA weight passes + 20 KiB x-staging with ONE
    // weight pass and bank-conflict-free 12 KiB reduction scratch.
    const uint32_t total_rows = tokn * t_chunks;
    if (blockDim.x == 256u && gridDim.x * 8u < out_dim && total_rows > 0u
        && total_rows <= 32u && (k_dim % 128u) == 0u) {
        float* s_part = reinterpret_cast<float*>(s_x); // [8][8][48] = 12,288 B
        const uint32_t c = lane & 15u;
        const uint32_t h = lane >> 4u;
        const uint32_t row_w = blockIdx.x * 16u + c;
        const uint16_t* w_row = w + static_cast<uint64_t>(min(row_w, out_dim - 1u)) * k_dim;
        const uint32_t t_cnt0 = min(16u, total_rows);
        const uint32_t t_cnt1 = (total_rows > 16u) ? (total_rows - 16u) : 0u;
        const uint16_t* x_row0 = x + static_cast<uint64_t>(min(c, total_rows - 1u)) * k_dim;
        const uint32_t kbase = wave * (k_dim / 8u);
        const uint32_t nsteps = (k_dim / 8u) / 16u;
        const uint32_t sc_col = (h << 4u) + c;

        typedef unsigned short ferrite_bf_bf16v8 __attribute__((ext_vector_type(8)));
        typedef float ferrite_bf_f32v8 __attribute__((ext_vector_type(8)));

        auto emit_tile = [&](uint32_t tile_cnt, uint32_t row_base) {
            const uint32_t m = tid >> 4u;
            const uint32_t col = tid & 15u;
            const uint32_t j_idx = m & 7u;
            const uint32_t h_col = ((m >> 3u) << 4u) + col;
            if (m < tile_cnt && blockIdx.x * 16u + col < out_dim) {
                float sum = s_part[j_idx * 48u + h_col];
                #pragma unroll
                for (uint32_t wv = 1u; wv < 8u; ++wv) {
                    sum += s_part[(wv * 8u + j_idx) * 48u + h_col];
                }
                out[static_cast<uint64_t>(row_base + m) * out_dim + blockIdx.x * 16u + col] =
                    ferrite_f32_to_bf16(sum);
            }
        };

        if (t_cnt1 == 0u) {
            ferrite_bf_f32v8 raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t ks = 0u; ks < nsteps; ++ks) {
                const uint32_t kk = kbase + ks * 16u + h * 8u;
                const ferrite_bf_bf16v8 af0 = *reinterpret_cast<const ferrite_bf_bf16v8*>(x_row0 + kk);
                const ferrite_bf_bf16v8 bf = *reinterpret_cast<const ferrite_bf_bf16v8*>(w_row + kk);
                raw0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf, raw0);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                s_part[(wave * 8u + j) * 48u + sc_col] = raw0[j];
            }
            __syncthreads();
            emit_tile(t_cnt0, 0u);
        } else {
            const uint16_t* x_row1 = x + static_cast<uint64_t>(min(16u + c, total_rows - 1u)) * k_dim;
            ferrite_bf_f32v8 raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            ferrite_bf_f32v8 raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t ks = 0u; ks < nsteps; ++ks) {
                const uint32_t kk = kbase + ks * 16u + h * 8u;
                const ferrite_bf_bf16v8 bf = *reinterpret_cast<const ferrite_bf_bf16v8*>(w_row + kk);
                const ferrite_bf_bf16v8 af0 = *reinterpret_cast<const ferrite_bf_bf16v8*>(x_row0 + kk);
                const ferrite_bf_bf16v8 af1 = *reinterpret_cast<const ferrite_bf_bf16v8*>(x_row1 + kk);
                raw0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bf, raw0);
                raw1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bf, raw1);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                s_part[(wave * 8u + j) * 48u + sc_col] = raw0[j];
            }
            __syncthreads();
            emit_tile(t_cnt0, 0u);
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                s_part[(wave * 8u + j) * 48u + sc_col] = raw1[j];
            }
            __syncthreads();
            emit_tile(t_cnt1, 16u);
        }
        return;
    }

    if (blockDim.x == 128u) {
        const uint32_t row0 = blockIdx.x * 8u + wave * 2u;
        const uint32_t row1 = row0 + 1u;
        const uint32_t tok0 = ferrite_block_y() * tokn;
        const uint32_t row_vecs = k_dim / 8u;
        const uint32_t vecs = tokn * row_vecs;
        for (uint32_t v = tid; v < vecs; v += 128u) {
            const uint32_t t = v / row_vecs;
            const uint32_t off = (v - t * row_vecs) * 8u;
            *reinterpret_cast<uint4*>(&s_x[t * k_dim + (off ^ (((off >> 6u) & 7u) * 8u))]) =
                *reinterpret_cast<const uint4*>(x + (static_cast<uint64_t>(tok0) + t) * k_dim + off);
        }
        __syncthreads();
        if (row0 >= out_dim) return;
        const bool a1 = (row1 < out_dim);
        const uint16_t* w0_p = w + static_cast<uint64_t>(row0) * k_dim;
        const uint16_t* w1_p = a1 ? (w + static_cast<uint64_t>(row1) * k_dim) : w0_p;
        float acc0[8], acc1[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        const uint32_t nsteps = k_dim / 256u;
        uint4 wv0 = *reinterpret_cast<const uint4*>(w0_p + lane * 8u);
        uint4 wv1 = a1 ? *reinterpret_cast<const uint4*>(w1_p + lane * 8u) : wv0;
        #pragma unroll 1
        for (uint32_t step = 0u; step < nsteps; ++step) {
            const uint32_t e0 = step * 256u + lane * 8u;
            const uint32_t nstep = (step + 1u < nsteps) ? (step + 1u) : (nsteps - 1u);
            const uint4 wv0_n = *reinterpret_cast<const uint4*>(w0_p + nstep * 256u + lane * 8u);
            const uint4 wv1_n = a1 ? *reinterpret_cast<const uint4*>(w1_p + nstep * 256u + lane * 8u) : wv0_n;
            const float wa0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.x & 0xFFFFu));
            const float wa1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.x >> 16));
            const float wa2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.y & 0xFFFFu));
            const float wa3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.y >> 16));
            const float wa4 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.z & 0xFFFFu));
            const float wa5 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.z >> 16));
            const float wa6 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.w & 0xFFFFu));
            const float wa7 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv0.w >> 16));
            const float wb0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.x & 0xFFFFu));
            const float wb1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.x >> 16));
            const float wb2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.y & 0xFFFFu));
            const float wb3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.y >> 16));
            const float wb4 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.z & 0xFFFFu));
            const float wb5 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.z >> 16));
            const float wb6 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.w & 0xFFFFu));
            const float wb7 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv1.w >> 16));
            const uint32_t sw = e0 ^ ((((e0 >> 3u) >> 3u) & 7u) * 8u);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t >= tokn) break;
                const uint4 xa = *reinterpret_cast<const uint4*>(&s_x[t * k_dim + sw]);
                const float x0 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu));
                const float x1 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16));
                const float x2 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu));
                const float x3 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16));
                const float x4 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu));
                const float x5 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16));
                const float x6 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu));
                const float x7 = ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16));
                float a = acc0[t];
                a = fmaf(wa0, x0, a); a = fmaf(wa1, x1, a); a = fmaf(wa2, x2, a); a = fmaf(wa3, x3, a);
                a = fmaf(wa4, x4, a); a = fmaf(wa5, x5, a); a = fmaf(wa6, x6, a); a = fmaf(wa7, x7, a);
                acc0[t] = a;
                if (a1) {
                    float b = acc1[t];
                    b = fmaf(wb0, x0, b); b = fmaf(wb1, x1, b); b = fmaf(wb2, x2, b); b = fmaf(wb3, x3, b);
                    b = fmaf(wb4, x4, b); b = fmaf(wb5, x5, b); b = fmaf(wb6, x6, b); b = fmaf(wb7, x7, b);
                    acc1[t] = b;
                }
            }
            wv0 = wv0_n; wv1 = wv1_n;
        }
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            acc0[t] = wave32_reduce_sum(acc0[t]);
            acc1[t] = wave32_reduce_sum(acc1[t]);
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t >= tokn) break;
                out[(static_cast<uint64_t>(tok0) + t) * out_dim + row0] = ferrite_f32_to_bf16(acc0[t]);
                if (a1) out[(static_cast<uint64_t>(tok0) + t) * out_dim + row1] = ferrite_f32_to_bf16(acc1[t]);
            }
        }
        return;
    }

    const uint32_t row = blockIdx.x * 8u + wave;
    const uint32_t tok0 = ferrite_block_y() * (tokn * t_chunks);

    // Wave 40B: tail-block guard (all production out_dims are multiples of
    // 8; keeps every wave at the loop barriers).
    const bool active = row < out_dim;
    const uint16_t* w_row = w + static_cast<uint64_t>(row) * k_dim;

    const uint32_t row_vecs = k_dim / 8u;
    const uint32_t vecs = tokn * row_vecs;
    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
        const uint32_t tc0 = tok0 + tc * tokn;
        // Stage the chunk (uint4 = 8 bf16), XOR-swizzled per 16 B unit
        // (topk_r4's bank-conflict-free pattern).
        for (uint32_t v = tid; v < vecs; v += blockDim.x) {
            const uint32_t t = v / row_vecs;
            const uint32_t off = (v - t * row_vecs) * 8u;
            *reinterpret_cast<uint4*>(&s_x[t * k_dim + (off ^ (((off >> 6u) & 7u) * 8u))]) =
                *reinterpret_cast<const uint4*>(x + (static_cast<uint64_t>(tc0) + t) * k_dim + off);
        }
        __syncthreads();

        if (active) {
            float acc[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
            #pragma unroll 1
            for (uint32_t e0 = lane * 8u; e0 < k_dim; e0 += 256u) {
                const uint4 wv = *reinterpret_cast<const uint4*>(w_row + e0);
                const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
                const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
                const float w2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
                const float w3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
                const float w4 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
                const float w5 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16));
                const float w6 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
                const float w7 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16));
                const uint32_t sw = e0 ^ ((((e0 >> 3u) >> 3u) & 7u) * 8u);
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    if (t >= tokn) break;
                    const uint4 xa = *reinterpret_cast<const uint4*>(&s_x[t * k_dim + sw]);
                    float a = acc[t];
                    a = fmaf(w0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), a);
                    a = fmaf(w1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), a);
                    a = fmaf(w2, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), a);
                    a = fmaf(w3, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), a);
                    a = fmaf(w4, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), a);
                    a = fmaf(w5, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), a);
                    a = fmaf(w6, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), a);
                    a = fmaf(w7, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), a);
                    acc[t] = a;
                }
            }
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) acc[t] = wave32_reduce_sum(acc[t]);
            if (lane == 0u) {
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    if (t >= tokn) break;
                    out[(static_cast<uint64_t>(tc0) + t) * out_dim + row] = ferrite_f32_to_bf16(acc[t]);
                }
            }
        }
        if (tc + 1u < t_chunks) __syncthreads(); // next staging
    }
}

// ---------------------------------------------------------------- Wave 45B
// EXACT INT8 WMMA trunk twin of ferrite_dflash_affine_i8_gemm_t8 (production
// manifest entry since Wave 46A: auto-routed for batch drafts c >= 2; the
// adjacent A/B in ferrite-dflash2-parity.rs re-decides per-shape routing).
//
// Operand contract of the proven ferrite_dense_i8_proj_wmma_batched_body
// (ferrite_dense_trunk.hip, Wave 38C): T_TILE = 16 token rows per blockIdx.y,
// one 16-row output tile per wave, runtime 4-wave (128 threads, 64 rows/
// block) or 8-wave (256 threads, 128 rows/block) geometry via blockDim.x.
// Lane (c, h) loads A: w_i8[tile + c][k0 + ks*16 + h*8 .. +7] and B:
// s_x[c][k0 + ks*16 + h*8 .. +7]; accumulator slot j of lane (c, h) is
// D[tile + h*8 + j][token c]. A 128-K group is 8 exact i8 WMMA steps
// (|sum| <= 128 * 127 * 127 = 2,064,512 << 2^31: EXACT int32 partials,
// zero operand rounding — both planes are int8) and the scales fold ONCE
// per group: acc[j] = fmaf((float)raw[j], wsc * xsc, acc[j]). The only
// difference vs the scalar sudot4 twin is the f32 association inside the
// per-group sum (~1e-5 rel); the group order is ascending and identical.
//
// DFlash2 adaptations: (1) optional fused bf16 residual add with the exact
// scalar rounding seam (bf16(gemm), then bf16(f32 + f32(res))); (2) the K/V
// split-output weight planes — rows >= split_row read w_b/ws_b and write
// out_b columns row - split_row (production split_row = 256 is a multiple
// of the 16-row wave tile, so no A tile straddles the split; the s_ws
// staging and the store resolve the plane PER ROW so a straddle would still
// be correct). LDS: s_x[16 * 136] + s_xsc[16] f32 + s_ws[128] u16 = 2,304 B.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w45_dflash_i8_wmma(
    const int8_t* __restrict__ x_i8,            // [t_total, k_dim] rotated i8
    const float* __restrict__ x_scales,         // [t_total, k_dim / 128] f32
    const int8_t* __restrict__ w_i8,            // [lo_dim, k_dim] rows < split_row
    const uint16_t* __restrict__ w_scales_bf16, // [lo_dim, k_dim / 128] bf16
    uint16_t* __restrict__ out_bf16,            // [t_total, lo_dim] bf16
    uint32_t k_dim,
    uint32_t out_dim,                           // full logical width
    const uint16_t* __restrict__ res,           // [t_total, out_dim] bf16 or null
    const int8_t* __restrict__ w_b,             // rows >= split_row or null
    const uint16_t* __restrict__ ws_b,
    uint16_t* __restrict__ out_b,               // [t_total, out_dim - split_row]
    uint32_t split_row,
    uint32_t t_total
) {
    __shared__ __align__(16) int8_t s_x[16 * 136];
    __shared__ float s_xsc[16];
    __shared__ uint16_t s_ws[128];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t c = lane & 15u;   // tile row (A) / token (B)
    const uint32_t h = lane >> 4;    // K half: 8 of the 16 K per WMMA step

    const uint32_t waves = blockDim.x >> 5;   // 4 or 8 (runtime A/B)
    const uint32_t row_block = blockIdx.x * (waves * 16u);
    const uint32_t row_tile = row_block + wave * 16u;
    const uint32_t groups = k_dim / 128u;
    const uint32_t t0 = ferrite_block_y() * 16u;
    const uint32_t t_cnt = min(16u, t_total - t0);

    const bool split_on = (w_b != nullptr);
    const uint32_t lo_dim = split_on ? split_row : out_dim;
    const uint32_t hi_dim = out_dim - lo_dim;

    // This wave's 16-row tile plane (uniform: production splits are
    // multiples of 16). Rows past the plane clamp; the store mask drops them.
    const bool hi = split_on && (row_tile >= split_row);
    const uint32_t plane_rows = hi ? hi_dim : lo_dim;
    const uint32_t tile_base = hi ? (row_tile - split_row) : row_tile;
    const int8_t* w_row = (hi ? w_b : w_i8)
        + static_cast<uint64_t>(min(tile_base + c, plane_rows - 1u)) * k_dim;

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll 1
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t k0 = g * 128u;
        // Stage the 16 token rows x 128 K of this group (uint2 8 B loads).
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
        // Stage the block tile's per-row weight scales for this group,
        // resolving the plane PER ROW (belt-and-braces for a straddling
        // tile) and clamping tail rows to the last valid row.
        for (uint32_t i = tid; i < waves * 16u; i += blockDim.x) {
            const uint32_t gr = row_block + i;
            const bool ghi = split_on && (gr >= split_row);
            const uint32_t prow = ghi ? (gr - split_row) : gr;
            const uint32_t pmax = ghi ? hi_dim : lo_dim;
            s_ws[i] = (ghi ? ws_b : w_scales_bf16)
                [static_cast<uint64_t>(min(prow, pmax - 1u)) * groups + g];
        }
        // One 128-K group = 8 exact i8 WMMA steps. Wave 55B: the Wave 45B
        // unroll-2 pair left FOUR serial DRAM-latency exposures per group
        // per wave (measured: the kernel streams only ~110 GB/s at 16 WGs
        // and narrow 1/2-wave grids LOSE — it is memory-LATENCY-bound, not
        // CU-starved). Hoist all 8 A fragments of the group into registers
        // BEFORE the staging barrier so the weight loads overlap the
        // activation staging (weights are read-only, disjoint from s_x),
        // then run the fixed WMMA accumulate chain. Load hoisting does not
        // reorder the accumulation: outputs stay BIT-identical.
        ferrite_w38_i2v af[8];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            af[ks] = *reinterpret_cast<const ferrite_w38_i2v*>(
                w_row + k0 + ks * 16u + h * 8u);
        }
        __syncthreads();

        ferrite_w38_i8v raw = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const ferrite_w38_i2v bf = *reinterpret_cast<const ferrite_w38_i2v*>(
                s_x + c * 136u + ks * 16u + h * 8u);
            raw = ferrite_w38_i8_step(af[ks], bf, raw);
        }

        // Fold once per group: slot j of lane (c, h) is D[tile + h*8 + j][c].
        const float xsc = s_xsc[c];
        const uint16_t* ws_t = s_ws + wave * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float wsc = ferrite_bf16_to_f32(ws_t[h * 8u + j]);
            acc[j] = fmaf(static_cast<float>(raw[j]), wsc * xsc, acc[j]);
        }
        __syncthreads();   // s_x / s_xsc / s_ws re-stage next group
    }

    // Store: slot j of lane (c, h) = out[token t0 + c][row tile + h*8 + j]
    // — eight CONSECUTIVE output rows of one token. With split, the run
    // stays inside this wave's tile (splits are multiples of 16), so `hi`
    // and the plane stride are uniform for the vector store.
    if (t0 + c < t_total) {
        const uint32_t row_base = row_tile + h * 8u;
        const uint32_t drow = hi ? (row_base - split_row) : row_base;
        uint16_t* dst = (hi ? out_b : out_bf16)
            + (static_cast<uint64_t>(t0) + c) * (hi ? hi_dim : lo_dim) + drow;
        const uint32_t dmax = hi ? hi_dim : lo_dim;
        uint16_t packed[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint16_t o = ferrite_f32_to_bf16(acc[j]);
            if (res != nullptr && row_base + j < out_dim) {
                // bit-identical to ferrite_dflash_add_bf16(res, o): bf16(f32+f32)
                const uint64_t ri = (static_cast<uint64_t>(t0) + c) * out_dim + row_base + j;
                o = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o) + ferrite_bf16_to_f32(res[ri]));
            }
            packed[j] = o;
        }
        if (drow + 8u <= dmax) {
            *reinterpret_cast<ferrite_w38_u4v*>(dst) =
                *reinterpret_cast<const ferrite_w38_u4v*>(packed);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (drow + j < dmax) dst[j] = packed[j];
            }
        }
    }
}


// ===========================================================================
// Wave 58B (magnus): weight-lookahead prefetch twins of the two scalar C=1
// draft trunk GEMMs. Identical staging, identical per-(row, token) step
// order, identical sudot4/fmaf chains and reductions -- BIT-identical
// outputs; the only change is issuing step+1's weight uint4 (+ scale) load
// BEFORE the current step's compute (clamped reload on the last step), so
// the global-load latency pipelines across steps instead of serializing
// inside `#pragma unroll 1` (the Wave 46B TrellisU5 lookahead pattern).
// Probe-only bundle entries (manifest unchanged); promoted IN-PLACE into
// ferrite_dflash_affine_i8_gemm_t8 / ferrite_dflash_bf16_gemm_t8 only on a clear
// multi-run adjacent A/B win (ferrite-dflash2-parity, FERRITE_W58B_MICRO).
// ===========================================================================

extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_affine_t8_pf(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn,
    const uint16_t* __restrict__ res,
    const int8_t* __restrict__ w_b,
    const uint16_t* __restrict__ ws_b,
    uint16_t* __restrict__ out_b,
    uint32_t split_row,
    uint32_t t_chunks
) {
    extern __shared__ __align__(16) uint8_t s_raw[];
    int8_t* s_x = reinterpret_cast<int8_t*>(s_raw);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rpb = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * rpb + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t tok0 = ferrite_block_y() * (tokn * t_chunks);
    uint32_t wrow = row;
    if (w_b != nullptr && row >= split_row) {
        w_i8 = w_b;
        w_scales_bf16 = ws_b;
        wrow = row - split_row;
    }

    const bool active = row < out_dim;
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(wrow) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(wrow) * groups;
    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
        const uint32_t tc0 = tok0 + tc * tokn;
        const uint32_t vecs = tokn * (k_dim / 16u);
        for (uint32_t v = tid; v < vecs; v += blockDim.x) {
            const uint32_t t = v / (k_dim / 16u);
            const uint32_t off = (v - t * (k_dim / 16u)) * 16u;
            *reinterpret_cast<uint4*>(&s_x[t * k_dim + off]) =
                *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(tc0) + t) * k_dim + off);
        }
        __syncthreads();

        if (active) {
        float acc[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
        const uint32_t nsteps = k_dim / 512u;
        // Prologue: step 0's weight vector + scale.
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + lane * 16u);
        uint32_t g = lane >> 3;
        float wsc = ferrite_bf16_to_f32(ws_row[g]);
        #pragma unroll 1
        for (uint32_t step = 0u; step < nsteps; ++step) {
            const uint32_t byte0 = step * 512u + lane * 16u;
            // Issue step+1's weight/scale loads before the current compute
            // (clamped: the last step re-reads its own vector, harmless).
            const uint32_t nstep = (step + 1u < nsteps) ? (step + 1u) : (nsteps - 1u);
            const uint4 wv_n = *reinterpret_cast<const uint4*>(w_row + nstep * 512u + lane * 16u);
            const uint32_t g_n = nstep * 4u + (lane >> 3);
            const float wsc_n = ferrite_bf16_to_f32(ws_row[g_n]);
            for (uint32_t t = 0u; t < tokn; ++t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * k_dim + byte0]);
                const float comb = x_scales[(static_cast<uint64_t>(tc0) + t) * groups + g] * wsc;
                int32_t iacc = 0;
                iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                acc[t] = fmaf(static_cast<float>(iacc), comb, acc[t]);
            }
            wv = wv_n;
            g = g_n;
            wsc = wsc_n;
        }
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            acc[t] = wave32_reduce_sum(acc[t]);
        }
        if (lane == 0u) {
            const bool hi = (w_b != nullptr && row >= split_row);
            uint16_t* dst = hi ? out_b : out_bf16;
            const uint32_t drow = hi ? (row - split_row) : row;
            const uint32_t dstride = hi ? (out_dim - split_row)
                                        : (w_b != nullptr ? split_row : out_dim);
            for (uint32_t t = 0u; t < tokn; ++t) {
                uint16_t o = ferrite_f32_to_bf16(acc[t]);
                if (res != nullptr) {
                    const uint64_t ri = (static_cast<uint64_t>(tc0) + t) * out_dim + row;
                    o = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o) + ferrite_bf16_to_f32(res[ri]));
                }
                dst[(static_cast<uint64_t>(tc0) + t) * dstride + drow] = o;
            }
        }
        }
        if (tc + 1u < t_chunks) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_bf16_gemm_t8_pf(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn
) {
    extern __shared__ __align__(16) uint16_t s_x[];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    // Wave 70C PROMOTED: zero-LDS scalar path reading L1/L2-hot x directly (0 barriers,
    // full occupancy across 64 CUs, 100% bit-exact, 11.2 -> 10.0 us on conv_proj).
    const uint32_t rpb = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * rpb + wave;
    const uint32_t tok0 = ferrite_block_y() * tokn;
    if (row >= out_dim) return;

    const uint16_t* w_row = w + static_cast<uint64_t>(row) * k_dim;
    float acc[8];
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
    const uint32_t nsteps = k_dim / 256u;
    uint4 wv = *reinterpret_cast<const uint4*>(w_row + lane * 8u);
    #pragma unroll 1
    for (uint32_t step = 0u; step < nsteps; ++step) {
        const uint32_t e0 = step * 256u + lane * 8u;
        const uint32_t nstep = (step + 1u < nsteps) ? (step + 1u) : (nsteps - 1u);
        const uint4 wv_n = *reinterpret_cast<const uint4*>(w_row + nstep * 256u + lane * 8u);
        const float w0 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const float w1 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16));
        const float w2 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const float w3 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16));
        const float w4 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const float w5 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16));
        const float w6 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const float w7 = ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16));
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= tokn) break;
            const uint4 xa = *reinterpret_cast<const uint4*>(x + (static_cast<uint64_t>(tok0) + t) * k_dim + e0);
            float a = acc[t];
            a = fmaf(w0, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x & 0xFFFFu)), a);
            a = fmaf(w1, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.x >> 16)), a);
            a = fmaf(w2, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y & 0xFFFFu)), a);
            a = fmaf(w3, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.y >> 16)), a);
            a = fmaf(w4, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z & 0xFFFFu)), a);
            a = fmaf(w5, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.z >> 16)), a);
            a = fmaf(w6, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w & 0xFFFFu)), a);
            a = fmaf(w7, ferrite_bf16_to_f32(static_cast<uint16_t>(xa.w >> 16)), a);
            acc[t] = a;
        }
        wv = wv_n;
    }
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) acc[t] = ferrite_df_reduce_sum_dpp(acc[t]);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= tokn) break;
            out[(static_cast<uint64_t>(tok0) + t) * out_dim + row] = ferrite_f32_to_bf16(acc[t]);
        }
    }
}

// Wave 58B D2: k-tiled twin of ferrite_dflash_affine_i8_gemm_t8. Stages the
// activation rows in column tiles of <= 2048 i8 (tokn * 2 KiB = 16 KiB LDS)
// instead of the full row (dn: 48 KiB -> 1 block/CU; tiled: 16 KiB ->
// 4 blocks/CU), so staging latency overlaps other blocks' compute. Steps
// still run ascending over k (tile-major, step-minor), so every output row
// is BIT-identical to the untiled kernel. Dynamic LDS = tokn * min(k,2048).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w58_affine_t8_kt(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_scales_bf16,
    uint16_t* __restrict__ out_bf16,
    uint32_t k_dim,
    uint32_t out_dim,
    uint32_t tokn,
    const uint16_t* __restrict__ res,
    const int8_t* __restrict__ w_b,
    const uint16_t* __restrict__ ws_b,
    uint16_t* __restrict__ out_b,
    uint32_t split_row,
    uint32_t t_chunks
) {
    extern __shared__ __align__(16) uint8_t s_raw[];
    int8_t* s_x = reinterpret_cast<int8_t*>(s_raw);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rpb = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * rpb + wave;
    const uint32_t groups = k_dim / 128u;
    const uint32_t tok0 = ferrite_block_y() * (tokn * t_chunks);
    const uint32_t tile = 2048u;

    uint32_t wrow = row;
    if (w_b != nullptr && row >= split_row) {
        w_i8 = w_b;
        w_scales_bf16 = ws_b;
        wrow = row - split_row;
    }

    const bool active = row < out_dim;
    const int8_t* w_row = w_i8 + static_cast<uint64_t>(wrow) * k_dim;
    const uint16_t* ws_row = w_scales_bf16 + static_cast<uint64_t>(wrow) * groups;
    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
        const uint32_t tc0 = tok0 + tc * tokn;
        float acc[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0f;
        if (k_dim <= tile) {
            // Single-tile fast path: the untiled kernel's body verbatim.
            const uint32_t vecs = tokn * (k_dim / 16u);
            for (uint32_t v = tid; v < vecs; v += blockDim.x) {
                const uint32_t t = v / (k_dim / 16u);
                const uint32_t off = (v - t * (k_dim / 16u)) * 16u;
                *reinterpret_cast<uint4*>(&s_x[t * k_dim + off]) =
                    *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(tc0) + t) * k_dim + off);
            }
            __syncthreads();
            if (active) {
                #pragma unroll 1
                for (uint32_t step = 0u; step * 512u < k_dim; ++step) {
                    const uint32_t byte0 = step * 512u + lane * 16u;
                    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
                    const uint32_t g = step * 4u + (lane >> 3);
                    const float wsc = ferrite_bf16_to_f32(ws_row[g]);
                    for (uint32_t t = 0u; t < tokn; ++t) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * k_dim + byte0]);
                        const float comb = x_scales[(static_cast<uint64_t>(tc0) + t) * groups + g] * wsc;
                        int32_t iacc = 0;
                        iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                        iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                        iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                        iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                        acc[t] = fmaf(static_cast<float>(iacc), comb, acc[t]);
                    }
                }
            }
            if (tc + 1u < t_chunks) __syncthreads();
        } else {
            for (uint32_t col0 = 0u; col0 < k_dim; col0 += tile) {
                const uint32_t ncols = (k_dim - col0 < tile) ? (k_dim - col0) : tile;
                const uint32_t row_vecs = ncols / 16u;
                const uint32_t vecs = tokn * row_vecs;
                for (uint32_t v = tid; v < vecs; v += blockDim.x) {
                    const uint32_t t = v / row_vecs;
                    const uint32_t off = (v - t * row_vecs) * 16u;
                    *reinterpret_cast<uint4*>(&s_x[t * tile + off]) =
                        *reinterpret_cast<const uint4*>(x_i8 + (static_cast<uint64_t>(tc0) + t) * k_dim + col0 + off);
                }
                __syncthreads();
                if (active) {
                    const uint32_t nsteps = ncols / 512u;
                    const uint32_t gbase = col0 / 128u;
                    #pragma unroll 1
                    for (uint32_t step = 0u; step < nsteps; ++step) {
                        const uint32_t byte0 = col0 + step * 512u + lane * 16u;
                        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + byte0);
                        const uint32_t g = gbase + step * 4u + (lane >> 3);
                        const float wsc = ferrite_bf16_to_f32(ws_row[g]);
                        const uint32_t soff = step * 512u + lane * 16u;
                        for (uint32_t t = 0u; t < tokn; ++t) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[t * tile + soff]);
                            const float comb = x_scales[(static_cast<uint64_t>(tc0) + t) * groups + g] * wsc;
                            int32_t iacc = 0;
                            iacc = __builtin_amdgcn_sudot4(true, wv.x, true, xv.x, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.y, true, xv.y, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.z, true, xv.z, iacc, false);
                            iacc = __builtin_amdgcn_sudot4(true, wv.w, true, xv.w, iacc, false);
                            acc[t] = fmaf(static_cast<float>(iacc), comb, acc[t]);
                        }
                    }
                }
                // Barrier only when another staging pass follows (next tile
                // or next chunk); the trailing reduce/store reads registers.
                if (col0 + tile < k_dim || tc + 1u < t_chunks) __syncthreads();
            }
        }
        if (active) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                acc[t] = wave32_reduce_sum(acc[t]);
            }
            if (lane == 0u) {
                const bool hi = (w_b != nullptr && row >= split_row);
                uint16_t* dst = hi ? out_b : out_bf16;
                const uint32_t drow = hi ? (row - split_row) : row;
                const uint32_t dstride = hi ? (out_dim - split_row)
                                            : (w_b != nullptr ? split_row : out_dim);
                for (uint32_t t = 0u; t < tokn; ++t) {
                    uint16_t o = ferrite_f32_to_bf16(acc[t]);
                    if (res != nullptr) {
                        const uint64_t ri = (static_cast<uint64_t>(tc0) + t) * out_dim + row;
                        o = ferrite_f32_to_bf16(ferrite_bf16_to_f32(o) + ferrite_bf16_to_f32(res[ri]));
                    }
                    dst[(static_cast<uint64_t>(tc0) + t) * dstride + drow] = o;
                }
            }
        }
    }
}


// ===========================================================================
// Wave 75A — Listed-vocab DFlash2 draft-head kernels (24K base + 1K ctx).
//
// Scores ONLY the `n_listed` rows in `vocab_ids[0..n_listed]` of
// `dflash.draft_head.weight` (AffineU2F16) and emits `(val, real_vocab_id)`
// sorted 16-wide partial chunks (`part_val`, `part_id`) so the existing
// `ferrite_dflash_topk_merge`, `ferrite_dflash_rerank_i8`, and `ferrite_dflash_select*`
// kernels work unchanged. Any slot with `vocab_ids[idx] < 0` (unused context
// ring slot or alignment padding) emits `(-INFINITY, -1)`; chunks where all
// 16 entries are `< 0` skip the weight read and WMMA completely.
// ===========================================================================

extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_dflash_draft_head_u2_topk_r4_listed(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [full_vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [full_vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [full_vocab, hidden / 128] u8
    const int32_t* __restrict__ vocab_ids,  // [n_listed] real token ids (or -1)
    float* __restrict__ part_val,           // [n_rows, n_chunks * 16] f32
    int32_t* __restrict__ part_id,          // [n_rows, n_chunks * 16] i32
    uint32_t hidden,
    uint32_t n_listed,
    uint32_t t_count                        // low 16: n_rows (1..=8)
) {
    __shared__ float s_part[8][8][16];
    const uint32_t n_rows = t_count & 0xFFFFu;
    const bool write_cmax = (t_count & 0x80000000u) != 0u;
    if (n_rows == 0u) return;
    const uint32_t t_cnt = min(8u, n_rows);
    const uint32_t chunk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (n_listed + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t idx = chunk * 16u + c;
    const int32_t raw_id = (idx < n_listed) ? vocab_ids[idx] : -1;
    constexpr uint32_t PW = 16u;

    if (static_cast<uint32_t>(__ballot(raw_id >= 0)) == 0u) {
        if (tid < t_cnt * 16u) {
            const uint32_t m = tid >> 4u;
            const uint32_t n = tid & 15u;
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            if (write_cmax) {
                reinterpret_cast<uint16_t*>(part_val)[o] = 0xFF80u;
                if (n == 0u) {
                    part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                             + static_cast<uint64_t>(m) * n_chunks + chunk] = -INFINITY;
                }
            } else {
                part_val[o] = -INFINITY;
                part_id[o] = -1;
            }
        }
        return;
    }

    const uint32_t crow = (raw_id >= 0) ? static_cast<uint32_t>(raw_id) : 0u;
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow = x + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;
    const uint32_t sh = h << 4u;
    const uint32_t kbase = wave * 256u;

    const uint32_t sc_or_z = (h == 0u)
        ? *reinterpret_cast<const uint32_t*>(&splane[wave * 2u])
        : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&zplane[wave * 2u]));
    const uint32_t sz_peer = ferrite_df_xor16_u32(sc_or_z);
    const uint32_t sc_pair = (h == 0u) ? sc_or_z : sz_peer;
    const uint16_t z_pair = static_cast<uint16_t>((h == 0u) ? sz_peer : sc_or_z);
    const uint4 cq0 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u) * 32u + h * 16u);
    const uint4 cq1 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u + 1u) * 32u + h * 16u);

    float acc[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t kk0 = kbase + g * 128u + h * 8u;
        const ferrite_w52_bf16v8 af0 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 0u);
        const ferrite_w52_bf16v8 af1 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 16u);
        const ferrite_w52_bf16v8 af2 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 32u);
        const ferrite_w52_bf16v8 af3 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 48u);
        const float wsc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g == 0u ? (sc_pair & 0xFFFFu) : (sc_pair >> 16))));
        const int32_t z = static_cast<int32_t>(
            g == 0u ? (z_pair & 0xFFu) : (z_pair >> 8));
        const uint32_t p01 = ferrite_w52_bcode(0u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(1u, 0u, z)) << 16u);
        const uint32_t p23 = ferrite_w52_bcode(2u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(3u, 0u, z)) << 16u);
        const uint4 cq = (g == 0u) ? cq0 : cq1;
        const uint32_t px = ferrite_df_xor16_u32(cq.x);
        const uint32_t py = ferrite_df_xor16_u32(cq.y);
        const uint32_t pz = ferrite_df_xor16_u32(cq.z);
        const uint32_t pw = ferrite_df_xor16_u32(cq.w);
        const uint32_t d0_x = (h != 0u) ? px : cq.x;
        const uint32_t d0_y = (h != 0u) ? py : cq.y;
        const uint32_t d0_z = (h != 0u) ? pz : cq.z;
        const uint32_t d0_w = (h != 0u) ? pw : cq.w;
        const uint32_t d1_x = (h == 0u) ? px : cq.x;
        const uint32_t d1_y = (h == 0u) ? py : cq.y;
        const uint32_t d1_z = (h == 0u) ? pz : cq.z;
        const uint32_t d1_w = (h == 0u) ? pw : cq.w;
        const uint32_t cw[8] = {
            __builtin_amdgcn_ubfe(d0_x, sh, 16u),
            __builtin_amdgcn_ubfe(d0_y, sh, 16u),
            __builtin_amdgcn_ubfe(d0_z, sh, 16u),
            __builtin_amdgcn_ubfe(d0_w, sh, 16u),
            __builtin_amdgcn_ubfe(d1_x, sh, 16u),
            __builtin_amdgcn_ubfe(d1_y, sh, 16u),
            __builtin_amdgcn_ubfe(d1_z, sh, 16u),
            __builtin_amdgcn_ubfe(d1_w, sh, 16u),
        };
        ferrite_w52_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        raw = ferrite_w52_wmma_bf16(af0, ferrite_w52_perm8(cw[0], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af1, ferrite_w52_perm8(cw[1], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af2, ferrite_w52_perm8(cw[2], p01, p23), raw);
        raw = ferrite_w52_wmma_bf16(af3, ferrite_w52_perm8(cw[3], p01, p23), raw);
        {
            const ferrite_w52_bf16v8 af4 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 64u);
            const ferrite_w52_bf16v8 af5 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 80u);
            const ferrite_w52_bf16v8 af6 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 96u);
            const ferrite_w52_bf16v8 af7 = *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow + kk0 + 112u);
            raw = ferrite_w52_wmma_bf16(af4, ferrite_w52_perm8(cw[4], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af5, ferrite_w52_perm8(cw[5], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af6, ferrite_w52_perm8(cw[6], p01, p23), raw);
            raw = ferrite_w52_wmma_bf16(af7, ferrite_w52_perm8(cw[7], p01, p23), raw);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = fmaf(raw[j], wsc, acc[j]);
    }
    if (h == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j < t_cnt) s_part[wave][j][c] = acc[j];
        }
    }
    __syncthreads();
    if (tid < t_cnt * 16u) {
        const uint32_t m = tid >> 4u, n = tid & 15u;
        float sum = s_part[0][m][n];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) sum += s_part[w][m][n];
        if (write_cmax) {
            const uint16_t b16 = (raw_id >= 0) ? ferrite_f32_to_bf16(sum) : 0xFF80u;
            const float v = ferrite_bf16_to_f32(b16);
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            reinterpret_cast<uint16_t*>(part_val)[o] = b16;
            float mv = v;
            mv = fmaxf(mv, ferrite_df_xor8_f(mv));
            mv = fmaxf(mv, ferrite_df_xor4_f(mv));
            mv = fmaxf(mv, ferrite_df_xor2_f(mv));
            mv = fmaxf(mv, ferrite_df_xor1_f(mv));
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(m) * n_chunks + chunk] = mv;
            }
        } else {
            float v = (raw_id >= 0) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum)) : -INFINITY;
            int32_t sort_id = (raw_id >= 0) ? raw_id : 0x7FFFFFFF;
            #pragma unroll
            for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
                #pragma unroll
                for (uint32_t j = k >> 1u; j >= 1u; j >>= 1u) {
                    const float pv = __shfl_xor(v, j, 32);
                    const int32_t pi = __shfl_xor(sort_id, j, 32);
                    const bool dir = ((n & k) == 0u);
                    const bool beats = (pv > v) || (pv == v && pi < sort_id);
                    const bool rbeats = (v > pv) || (v == pv && sort_id < pi);
                    const bool swap = dir
                        ? (((n & j) == 0u) ? beats : rbeats)
                        : (((n & j) == 0u) ? rbeats : beats);
                    if (swap) { v = pv; sort_id = pi; }
                }
            }
            const uint64_t o = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            part_val[o] = v;
            part_id[o] = (sort_id == 0x7FFFFFFF) ? -1 : sort_id;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void ferrite_dflash_draft_head_u2_topk_r4_batch_listed(
    const uint16_t* __restrict__ x,         // [n_rows, hidden] bf16
    const uint8_t* __restrict__ codes,      // [full_vocab, hidden / 4] packed u2
    const uint16_t* __restrict__ scales,    // [full_vocab, hidden / 128] f16
    const uint8_t* __restrict__ zeros,      // [full_vocab, hidden / 128] u8
    const int32_t* __restrict__ vocab_ids,  // [n_listed] real token ids (or -1)
    float* __restrict__ part_val,           // [n_rows, n_chunks * 16] f32
    int32_t* __restrict__ part_id,          // [n_rows, n_chunks * 16] i32
    uint32_t hidden,
    uint32_t n_listed,
    uint32_t n_rows_in,                     // low 16: 1..=32
    uint32_t n_seqs
) {
    (void)n_seqs;
    // 8,192 B union LDS (down from 18,432 B): lifts gfx1201 occupancy from 24 -> 32 waves/CU.
    __shared__ union {
        float part[8][16][16]; // 8,192 B
        float val[2][16][16];  // 2,048 B (non-cmax path only)
    } u_lds;

    const uint32_t n_rows = n_rows_in & 0xFFFFu;
    const bool write_cmax = (n_rows_in & 0x80000000u) != 0u;
    if (n_rows == 0u) return;
    const uint32_t chunk = blockIdx.x;
    const uint32_t t_cnt0 = min(16u, n_rows);
    const uint32_t t_cnt1 = (n_rows > 16u) ? min(16u, n_rows - 16u) : 0u;
    const uint32_t total_t = t_cnt0 + t_cnt1;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t n_chunks = (n_listed + 15u) / 16u;
    const uint32_t groups = hidden / 128u;
    const uint32_t idx = chunk * 16u + c;
    const int32_t raw_id = (idx < n_listed) ? vocab_ids[idx] : -1;
    constexpr uint32_t PW = 16u;

    if (static_cast<uint32_t>(__ballot(raw_id >= 0)) == 0u) {
        for (uint32_t e = tid; e < total_t * 16u; e += 256u) {
            const uint32_t row = e >> 4u;
            const uint32_t p = e & 15u;
            const uint64_t o = (static_cast<uint64_t>(row) * n_chunks + chunk) * PW + p;
            if (write_cmax) {
                reinterpret_cast<uint16_t*>(part_val)[o] = 0xFF80u;
                if (p == 0u) {
                    part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                             + static_cast<uint64_t>(row) * n_chunks + chunk] = -INFINITY;
                }
            } else {
                part_val[o] = -INFINITY;
                part_id[o] = -1;
            }
        }
        return;
    }

    const uint32_t kbase = wave * 256u;
    const uint32_t crow = (raw_id >= 0) ? static_cast<uint32_t>(raw_id) : 0u;
    const uint8_t* cplane = codes + static_cast<uint64_t>(crow) * (hidden / 4u);
    const uint16_t* splane = scales + static_cast<uint64_t>(crow) * groups;
    const uint8_t* zplane = zeros + static_cast<uint64_t>(crow) * groups;
    const uint16_t* xrow0 = x + static_cast<uint64_t>(min(c, n_rows - 1u)) * hidden;
    const uint16_t* xrow1 = x + static_cast<uint64_t>(min(16u + c, n_rows - 1u)) * hidden;

    const uint32_t sc_pair = *reinterpret_cast<const uint32_t*>(&splane[wave * 2u]);
    const uint16_t z_pair = *reinterpret_cast<const uint16_t*>(&zplane[wave * 2u]);
    const uint4 cq0 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u) * 32u + h * 16u);
    const uint4 cq1 = *reinterpret_cast<const uint4*>(cplane + (wave * 2u + 1u) * 32u + h * 16u);

    float acc0[8], acc1[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const float wsc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g == 0u ? (sc_pair & 0xFFFFu) : (sc_pair >> 16))));
        const int32_t z = static_cast<int32_t>(
            g == 0u ? (z_pair & 0xFFu) : (z_pair >> 8));
        const uint32_t p01 = ferrite_w52_bcode(0u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(1u, 0u, z)) << 16u);
        const uint32_t p23 = ferrite_w52_bcode(2u, 0u, z) | (static_cast<uint32_t>(ferrite_w52_bcode(3u, 0u, z)) << 16u);
        const uint4 cq = (g == 0u) ? cq0 : cq1;
        ferrite_w52_f32v8 raw0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ferrite_w52_f32v8 raw1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #define FERRITE_W75_DP_STEP(KS, FIELD, FROM_PEER)                                   \
            {                                                                           \
                const uint32_t kk = kbase + g * 128u + (KS) * 16u;                      \
                const ferrite_w52_bf16v8 af0 =                                              \
                    *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow0 + kk + h * 8u);      \
                const uint32_t p = __shfl_xor((FIELD), 16, 32);                         \
                const uint32_t dw = (FROM_PEER) ? p : (FIELD);                          \
                const uint32_t cw = (h == 0u) ? (dw & 0xFFFFu) : (dw >> 16);            \
                const ferrite_w52_bf16v8 bf = ferrite_w52_perm8(cw, p01, p23);                  \
                raw0 = ferrite_w52_wmma_bf16(af0, bf, raw0);                                \
                if (t_cnt1 != 0u) {                                                     \
                    const ferrite_w52_bf16v8 af1 =                                          \
                        *reinterpret_cast<const ferrite_w52_bf16v8*>(xrow1 + kk + h * 8u);  \
                    raw1 = ferrite_w52_wmma_bf16(af1, bf, raw1);                            \
                }                                                                       \
            }
        FERRITE_W75_DP_STEP(0u, cq.x, h != 0u);
        FERRITE_W75_DP_STEP(1u, cq.y, h != 0u);
        FERRITE_W75_DP_STEP(2u, cq.z, h != 0u);
        FERRITE_W75_DP_STEP(3u, cq.w, h != 0u);
        FERRITE_W75_DP_STEP(4u, cq.x, h == 0u);
        FERRITE_W75_DP_STEP(5u, cq.y, h == 0u);
        FERRITE_W75_DP_STEP(6u, cq.z, h == 0u);
        FERRITE_W75_DP_STEP(7u, cq.w, h == 0u);
        #undef FERRITE_W75_DP_STEP
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] = fmaf(raw0[j], wsc, acc0[j]);
            acc1[j] = fmaf(raw1[j], wsc, acc1[j]);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        u_lds.part[wave][h * 8u + j][c] = acc0[j];
    }
    __syncthreads();
    if (write_cmax) {
        const uint32_t m = tid >> 4u, n = tid & 15u;
        if (m < t_cnt0) {
            float sum0 = u_lds.part[0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) sum0 += u_lds.part[w][m][n];
            const uint16_t b0 = (raw_id >= 0) ? ferrite_f32_to_bf16(sum0) : 0xFF80u;
            const float v0 = ferrite_bf16_to_f32(b0);
            const uint64_t o0 = (static_cast<uint64_t>(m) * n_chunks + chunk) * PW + n;
            reinterpret_cast<uint16_t*>(part_val)[o0] = b0;
            float mv0 = v0;
            #pragma unroll
            for (uint32_t d = 8u; d >= 1u; d >>= 1u) {
                mv0 = fmaxf(mv0, __shfl_xor(mv0, d, 32));
            }
            if (n == 0u) {
                part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                         + static_cast<uint64_t>(m) * n_chunks + chunk] = mv0;
            }
        }
        if (t_cnt1 != 0u) {
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                u_lds.part[wave][h * 8u + j][c] = acc1[j];
            }
            __syncthreads();
            if (m < t_cnt1) {
                float sum1 = u_lds.part[0][m][n];
                #pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) sum1 += u_lds.part[w][m][n];
                const uint16_t b1 = (raw_id >= 0) ? ferrite_f32_to_bf16(sum1) : 0xFF80u;
                const float v1 = ferrite_bf16_to_f32(b1);
                const uint64_t o1 = (static_cast<uint64_t>(16u + m) * n_chunks + chunk) * PW + n;
                reinterpret_cast<uint16_t*>(part_val)[o1] = b1;
                float mv1 = v1;
                #pragma unroll
                for (uint32_t d = 8u; d >= 1u; d >>= 1u) {
                    mv1 = fmaxf(mv1, __shfl_xor(mv1, d, 32));
                }
                if (n == 0u) {
                    part_val[static_cast<uint64_t>(n_rows) * n_chunks * PW
                             + static_cast<uint64_t>(16u + m) * n_chunks + chunk] = mv1;
                }
            }
        }
        return;
    }
    {
        const uint32_t m = tid >> 4, n = tid & 15u;
        float sum0 = u_lds.part[0][m][n];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            sum0 += u_lds.part[w][m][n];
        }
        const float v0_reg = (raw_id >= 0) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum0)) : -INFINITY;
        float v1_reg = -INFINITY;
        if (t_cnt1 != 0u) {
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                u_lds.part[wave][h * 8u + j][c] = acc1[j];
            }
            __syncthreads();
            float sum1 = u_lds.part[0][m][n];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                sum1 += u_lds.part[w][m][n];
            }
            v1_reg = (raw_id >= 0) ? ferrite_bf16_to_f32(ferrite_f32_to_bf16(sum1)) : -INFINITY;
        }
        __syncthreads();
        u_lds.val[0][m][n] = v0_reg;
        u_lds.val[1][m][n] = v1_reg;
    }
    __syncthreads();

    for (uint32_t e = tid; e < total_t * 16u; e += 256u) {
        const uint32_t m = e >> 4u, p = e & 15u;
        const uint32_t tile = (m < t_cnt0) ? 0u : 1u;
        const uint32_t mm = m - (tile * t_cnt0);
        const uint32_t row = (m < t_cnt0) ? m : (16u + mm);
        float v = u_lds.val[tile][mm][p];
        int32_t sort_id = (raw_id >= 0) ? raw_id : 0x7FFFFFFF;
        #pragma unroll
        for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
            #pragma unroll
            for (uint32_t j = k >> 1u; j >= 1u; j >>= 1u) {
                const float pv = __shfl_xor(v, j, 32);
                const int32_t pi = __shfl_xor(sort_id, j, 32);
                const bool dir = ((p & k) == 0u);
                const bool beats = (pv > v) || (pv == v && pi < sort_id);
                const bool rbeats = (v > pv) || (v == pv && sort_id < pi);
                const bool swap = dir
                    ? (((p & j) == 0u) ? beats : rbeats)
                    : (((p & j) == 0u) ? rbeats : beats);
                if (swap) { v = pv; sort_id = pi; }
            }
        }
        const uint64_t o = (static_cast<uint64_t>(row) * n_chunks + chunk) * PW + p;
        part_val[o] = v;
        part_id[o] = (sort_id == 0x7FFFFFFF) ? -1 : sort_id;
    }
}

// Wave 89 — Split-KV GQA-8 shared-KV double-buffered LDS cross+self attention.
// Grid: (2, n_block, n_splits), Block: 256 (8 Wave32 warps = 8 Q heads per KV head `kvh = blockIdx.x`).
// Splits [0 .. n_keys) across `n_splits` in contiguous 16-key chunks (TILE_KV = 16).
// Empty splits (k_start >= k_end) emit part_ml = {-INFINITY, 0.0f} and part_o = 0.0f.
// If k_blk/v_blk are nullptr, keys >= n_ctx are read directly from k_ctx/v_ctx at [n_ctx .. n_keys).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w89_dflash_cross_self_attn_gqa8_splitkv(
    const uint16_t* __restrict__ q_blk,       // [n_block, 16, 128] bf16
    const uint16_t* __restrict__ k_ctx,       // [ctx_cap, 2, 128] bf16
    const uint16_t* __restrict__ v_ctx,       // [ctx_cap, 2, 128] bf16
    const uint16_t* __restrict__ k_blk,       // [n_block, 2, 128] bf16 (nullable: contiguous after k_ctx if null)
    const uint16_t* __restrict__ v_blk,       // [n_block, 2, 128] bf16 (nullable: contiguous after v_ctx if null)
    const int32_t* __restrict__ n_ctx_p,      // [1] dynamic ctx len
    float* __restrict__ part_o,               // [n_splits, n_block, 16, 128] f32 (unnormalized online softmax acc)
    float* __restrict__ part_ml,              // [n_splits, n_block, 16, 2] f32: [0]=m, [1]=l
    uint32_t n_block,
    uint32_t n_splits,
    uint32_t causal_blk,
    float scale
) {
    constexpr uint32_t TILE_KV = 16u;
    constexpr uint32_t N_Q = 16u;
    constexpr uint32_t N_KV = 2u;
    constexpr uint32_t GQA = 8u;
    __shared__ __align__(16) uint16_t sK[2][TILE_KV][128];
    __shared__ __align__(16) uint16_t sV[2][TILE_KV][128];

    const uint32_t kvh = blockIdx.x;
    const uint32_t raw_y = ferrite_block_y();
    const uint32_t sp = blockIdx.z;
    if (kvh >= N_KV || n_block == 0u || sp >= n_splits || n_splits == 0u) return;
    const bool batched = (causal_blk & 0x80000000u) != 0u;
    const uint32_t bi = batched ? (raw_y / n_block) : 0u;
    const uint32_t qi = batched ? (raw_y - bi * n_block) : raw_y;
    if (qi >= n_block) return;
    if (batched) {
        const uint32_t s = (causal_blk >> (4u + bi * 4u)) & 0xFu;
        const uint32_t lay = (causal_blk >> 20u) & 0xFu;
        const uint64_t* sd = reinterpret_cast<const uint64_t*>(k_ctx) + static_cast<uint64_t>(s) * 16u;
        q_blk += static_cast<uint64_t>(bi) * n_block * N_Q * 128u;
        k_ctx = reinterpret_cast<const uint16_t*>(sd[5u + lay]);
        v_ctx = reinterpret_cast<const uint16_t*>(sd[10u + lay]);
        n_ctx_p = reinterpret_cast<const int32_t*>(sd[2]);
        part_o = reinterpret_cast<float*>(sd[3]);
        part_ml = reinterpret_cast<float*>(sd[4]);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;
    const uint32_t qh = kvh * GQA + wave;

    const uint32_t n_ctx = (n_ctx_p != nullptr && *n_ctx_p > 0)
        ? static_cast<uint32_t>(*n_ctx_p)
        : 0u;
    const bool ring_mode = (causal_blk & 2u) != 0u;
    const uint32_t ring_start = (ring_mode && n_ctx_p != nullptr)
        ? static_cast<uint32_t>(n_ctx_p[2])
        : 0u;
    const uint32_t n_keys = n_ctx + ((causal_blk & 1u) ? (qi + 1u) : n_block);

    const uint32_t raw_chunk = (n_keys + n_splits - 1u) / n_splits;
    const uint32_t chunk = ((raw_chunk + 15u) >> 4u) << 4u;
    const uint64_t k_start64 = static_cast<uint64_t>(sp) * chunk;
    const uint32_t k_start = (k_start64 < n_keys) ? static_cast<uint32_t>(k_start64) : n_keys;
    const uint64_t k_end64 = k_start64 + chunk;
    const uint32_t k_end = (k_end64 < n_keys) ? static_cast<uint32_t>(k_end64) : n_keys;

    const uint64_t po_base = ((static_cast<uint64_t>(sp) * n_block + qi) * N_Q + qh) * 128u;
    const uint64_t ml_base = ((static_cast<uint64_t>(sp) * n_block + qi) * N_Q + qh) * 2u;

    if (k_start >= k_end) {
        *reinterpret_cast<float4*>(part_o + po_base + d0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0u) {
            part_ml[ml_base + 0u] = -INFINITY;
            part_ml[ml_base + 1u] = 0.0f;
        }
        return;
    }

    const uint2 qv = *reinterpret_cast<const uint2*>(
        q_blk + (static_cast<uint64_t>(qi) * N_Q + qh) * 128u + d0);
    const float q0 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)) * scale;
    const float q1 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16)) * scale;
    const float q2 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)) * scale;
    const float q3 = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16)) * scale;

    float m = -1e30f;
    float lsum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    constexpr uint64_t kstride = static_cast<uint64_t>(N_KV) * 128u;
    const uint64_t kh_off = static_cast<uint64_t>(kvh) * 128u;
    const uint32_t load_r = tid >> 4u;
    const uint32_t load_c = (tid & 15u) * 8u;

    auto load_kv_row = [&](uint32_t row, uint4& out_k, uint4& out_v) {
        if (row < n_ctx) {
            const uint32_t phys = ring_mode ? ((ring_start + row) & 2047u) : row;
            const uint64_t off_ctx = static_cast<uint64_t>(phys) * kstride + kh_off + load_c;
            out_k = *reinterpret_cast<const uint4*>(k_ctx + off_ctx);
            out_v = *reinterpret_cast<const uint4*>(v_ctx + off_ctx);
        } else {
            const uint32_t brow = row - n_ctx;
            const uint32_t phys = ring_mode ? (2048u + brow) : row;
            const uint64_t off_ctx = static_cast<uint64_t>(phys) * kstride + kh_off + load_c;
            const uint64_t off_blk = static_cast<uint64_t>(brow) * kstride + kh_off + load_c;
            const uint16_t* kp = (k_blk == nullptr) ? (k_ctx + off_ctx) : (k_blk + off_blk);
            const uint16_t* vp = (v_blk == nullptr) ? (v_ctx + off_ctx) : (v_blk + off_blk);
            out_k = *reinterpret_cast<const uint4*>(kp);
            out_v = *reinterpret_cast<const uint4*>(vp);
        }
    };

    uint32_t buf = 0u;
    if (k_start + load_r < k_end) {
        uint4 nk, nv;
        load_kv_row(k_start + load_r, nk, nv);
        *reinterpret_cast<uint4*>(&sK[0][load_r][load_c]) = nk;
        *reinterpret_cast<uint4*>(&sV[0][load_r][load_c]) = nv;
    }
    __syncthreads();

    auto dot4 = [&](uint2 kv_) -> float {
        float dot = q0 * ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x & 0xFFFFu));
        dot = fmaf(q1, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.x >> 16)), dot);
        dot = fmaf(q2, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y & 0xFFFFu)), dot);
        dot = fmaf(q3, ferrite_bf16_to_f32(static_cast<uint16_t>(kv_.y >> 16)), dot);
        return ferrite_df_reduce_sum_dpp(dot);
    };
    auto step_v = [&](float dot, uint2 vv) {
        const float m_new = fmaxf(m, dot);
        const float alpha = __expf(m - m_new);
        const float prob = __expf(dot - m_new);
        lsum = lsum * alpha + prob;
        o0 = o0 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x & 0xFFFFu));
        o1 = o1 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.x >> 16));
        o2 = o2 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y & 0xFFFFu));
        o3 = o3 * alpha + prob * ferrite_bf16_to_f32(static_cast<uint16_t>(vv.y >> 16));
        m = m_new;
    };

    #pragma unroll 1
    for (uint32_t j0 = k_start; j0 < k_end; j0 += TILE_KV) {
        const uint32_t next_j0 = j0 + TILE_KV;
        const uint32_t next_buf = buf ^ 1u;
        uint4 nk = make_uint4(0u, 0u, 0u, 0u);
        uint4 nv = make_uint4(0u, 0u, 0u, 0u);
        const bool has_next_row = (next_j0 + load_r) < k_end;
        if (has_next_row) {
            load_kv_row(next_j0 + load_r, nk, nv);
        }

        const uint32_t rem = k_end - j0;
        const uint32_t tile_len = (rem < TILE_KV) ? rem : TILE_KV;
        if (tile_len == TILE_KV) {
            #pragma unroll 1
            for (uint32_t r = 0u; r < TILE_KV; r += 2u) {
                const uint2 k0 = *reinterpret_cast<const uint2*>(&sK[buf][r + 0u][d0]);
                const uint2 k1 = *reinterpret_cast<const uint2*>(&sK[buf][r + 1u][d0]);
                const float d_0 = dot4(k0);
                const float d_1 = dot4(k1);
                const uint2 v0 = *reinterpret_cast<const uint2*>(&sV[buf][r + 0u][d0]);
                const uint2 v1 = *reinterpret_cast<const uint2*>(&sV[buf][r + 1u][d0]);
                step_v(d_0, v0);
                step_v(d_1, v1);
            }
        } else {
            #pragma unroll 1
            for (uint32_t r = 0u; r < tile_len; ++r) {
                const uint2 kv_ = *reinterpret_cast<const uint2*>(&sK[buf][r][d0]);
                const float dot = dot4(kv_);
                const uint2 vv = *reinterpret_cast<const uint2*>(&sV[buf][r][d0]);
                step_v(dot, vv);
            }
        }

        if (next_j0 < k_end) {
            if (has_next_row) {
                *reinterpret_cast<uint4*>(&sK[next_buf][load_r][load_c]) = nk;
                *reinterpret_cast<uint4*>(&sV[next_buf][load_r][load_c]) = nv;
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    *reinterpret_cast<float4*>(part_o + po_base + d0) = make_float4(o0, o1, o2, o3);
    if (lane == 0u) {
        part_ml[ml_base + 0u] = m;
        part_ml[ml_base + 1u] = lsum;
    }
}

// Wave 89 — Split-KV combine + optional BF16 store + optional fused FWHT-128 & symmetric i8 quant.
// Grid: (2, n_block, 1), Block: 256 (8 Wave32 warps = 8 Q heads per KV head `kvh = blockIdx.x`).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w89_dflash_splitkv_combine_fwht_i8(
    const float* __restrict__ part_o,         // [n_splits, n_block, 16, 128] f32
    const float* __restrict__ part_ml,        // [n_splits, n_block, 16, 2] f32
    int8_t* __restrict__ out_i8,              // [n_block, 2048] i8 (nullable)
    float* __restrict__ out_scales,           // [n_block, 16] f32 (nullable)
    uint16_t* __restrict__ out_bf16,          // [n_block, 2048] bf16 (nullable)
    uint32_t n_block,
    uint32_t n_splits
) {
    constexpr uint32_t N_Q = 16u;
    constexpr uint32_t N_KV = 2u;
    constexpr uint32_t GQA = 8u;

    const uint32_t kvh = blockIdx.x;
    const uint32_t raw_y = ferrite_block_y();
    if (kvh >= N_KV || n_block == 0u) return;
    const bool batched = (n_splits & 0x80000000u) != 0u;
    const uint32_t bi = batched ? (raw_y / n_block) : 0u;
    const uint32_t qi = batched ? (raw_y - bi * n_block) : raw_y;
    if (qi >= n_block) return;
    if (batched) {
        const uint32_t s = (n_splits >> (8u + bi * 4u)) & 0xFu;
        n_splits &= 0xFFu;
        const uint64_t* sd = reinterpret_cast<const uint64_t*>(part_o) + static_cast<uint64_t>(s) * 16u;
        part_o = reinterpret_cast<const float*>(sd[3]);
        part_ml = reinterpret_cast<const float*>(sd[4]);
        if (out_i8 != nullptr) out_i8 += static_cast<uint64_t>(bi) * n_block * 2048u;
        if (out_scales != nullptr) out_scales += static_cast<uint64_t>(bi) * n_block * 16u;
        if (out_bf16 != nullptr) out_bf16 += static_cast<uint64_t>(bi) * n_block * 2048u;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 4u;
    const uint32_t qh = kvh * GQA + wave;

    float m_max = -INFINITY;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const uint64_t ml_base = ((static_cast<uint64_t>(sp) * n_block + qi) * N_Q + qh) * 2u;
        const float m_sp = part_ml[ml_base + 0u];
        const float l_sp = part_ml[ml_base + 1u];
        if (l_sp > 0.0f) {
            m_max = fmaxf(m_max, m_sp);
        }
    }

    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const uint64_t ml_base = ((static_cast<uint64_t>(sp) * n_block + qi) * N_Q + qh) * 2u;
        const float m_sp = part_ml[ml_base + 0u];
        const float l_sp = part_ml[ml_base + 1u];
        if (l_sp > 0.0f) {
            const float w = expf(m_sp - m_max);
            l_sum += l_sp * w;
            const uint64_t po_base = ((static_cast<uint64_t>(sp) * n_block + qi) * N_Q + qh) * 128u;
            const float4 po = *reinterpret_cast<const float4*>(part_o + po_base + d0);
            o0 = fmaf(po.x, w, o0);
            o1 = fmaf(po.y, w, o1);
            o2 = fmaf(po.z, w, o2);
            o3 = fmaf(po.w, w, o3);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 outv;
    outv.x = static_cast<uint32_t>(ferrite_f32_to_bf16(o0 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o1 * inv_l)) << 16);
    outv.y = static_cast<uint32_t>(ferrite_f32_to_bf16(o2 * inv_l))
           | (static_cast<uint32_t>(ferrite_f32_to_bf16(o3 * inv_l)) << 16);

    const uint64_t out_off = static_cast<uint64_t>(qi) * 2048u + static_cast<uint64_t>(qh) * 128u + d0;
    if (out_bf16 != nullptr) {
        *reinterpret_cast<uint2*>(out_bf16 + out_off) = outv;
    }

    if (out_i8 != nullptr && out_scales != nullptr) {
        float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x & 0xFFFFu));
        float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x >> 16));
        float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y & 0xFFFFu));
        float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y >> 16));
        ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
        const float amax = ferrite_df_reduce_max_dpp(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float amax_safe = fmaxf(amax, 1e-12f);
        const float inv_s = 127.0f / amax_safe;
        const uint32_t q0_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
        const uint32_t q1_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
        const uint32_t q2_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
        const uint32_t q3_i = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
        *reinterpret_cast<uint32_t*>(out_i8 + out_off) = q0_i | (q1_i << 8u) | (q2_i << 16u) | (q3_i << 24u);
        if (lane == 0u) {
            out_scales[static_cast<uint64_t>(qi) * N_Q + qh] = amax_safe / 127.0f;
        }
    }
}

// ===========================================================================
// Wave 90A — Fused DFlash2 conv_proj + conv_prepare + FWHT-128 + i8 quant
// and specialized zero-LDS/low-LDS conv junctions for gfx1201.
//
// Note on run_block_launches (dflash2_runner.rs):
// `ferrite_dflash_conv_bf16` already fuses conv_prepare + fwht_quant_i8 (10 calls)
// and conv_finish + res_add + rmsnorm (10 calls). The remaining 10 unfused
// pairs around conv_bf16 are the 10 `bf16_gemm(conv_proj)` + `conv_prepare`
// calls (5 attn_conv + 5 ffn_conv across the 5 DFlash2 layers).
// `ferrite_w90_dflash_conv_proj_prep_quant_i8` fuses each pair (20 -> 10 launches).
// `ferrite_w90_dflash_conv_had_quant_i8` and `ferrite_w90_dflash_conv_add_rmsnorm`
// provide specialized zero-branch / minimal-LDS replacements for standalone
// conv_prepare (0 B LDS, 64 CTAs) and conv_finish (32 B LDS vs 4 KiB).
// ===========================================================================

__device__ __forceinline__ uint2 ferrite_w90_conv4_bf16(
    uint2 x0v, uint2 b0v, float d0,
    bool tap1, uint2 x1v, uint2 b1v, float d1
) {
    const uint32_t x0w[2] = {x0v.x, x0v.y};
    const uint32_t b0w[2] = {b0v.x, b0v.y};
    const uint32_t x1w[2] = {x1v.x, x1v.y};
    const uint32_t b1w[2] = {b1v.x, b1v.y};
    uint32_t ow[2];
    #pragma unroll
    for (uint32_t wd = 0u; wd < 2u; ++wd) {
        uint32_t outw = 0u;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint16_t x0h = static_cast<uint16_t>(h ? (x0w[wd] >> 16) : (x0w[wd] & 0xFFFFu));
            const uint16_t b0h = static_cast<uint16_t>(h ? (b0w[wd] >> 16) : (b0w[wd] & 0xFFFFu));
            float acc = __fmul_rn(ferrite_bf16_to_f32(b0h) + d0, ferrite_bf16_to_f32(x0h));
            if (tap1) {
                const uint16_t x1h = static_cast<uint16_t>(h ? (x1w[wd] >> 16) : (x1w[wd] & 0xFFFFu));
                const uint16_t b1h = static_cast<uint16_t>(h ? (b1w[wd] >> 16) : (b1w[wd] & 0xFFFFu));
                acc = __fadd_rn(acc, __fmul_rn(ferrite_bf16_to_f32(b1h) + d1, ferrite_bf16_to_f32(x1h)));
            }
            outw |= static_cast<uint32_t>(ferrite_f32_to_bf16(acc)) << (h * 16u);
        }
        ow[wd] = outw;
    }
    return make_uint2(ow[0], ow[1]);
}

__device__ __forceinline__ void ferrite_w90_fwht_quant_i8_wave(
    uint2 outv,
    int8_t* __restrict__ qi8,
    float* __restrict__ qs,
    uint64_t q_off,
    uint64_t s_off,
    uint32_t lane
) {
    float v0 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x & 0xFFFFu));
    float v1 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.x >> 16));
    float v2 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y & 0xFFFFu));
    float v3 = ferrite_bf16_to_f32(static_cast<uint16_t>(outv.y >> 16));
    ferrite_df_fwht128_dpp(v0, v1, v2, v3, lane);
    const float amax = ferrite_df_reduce_max_dpp(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float amax_safe = fmaxf(amax, 1e-12f);
    const float inv_s = 127.0f / amax_safe;
    const uint32_t q0 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v0 * inv_s))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v1 * inv_s))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v2 * inv_s))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(v3 * inv_s))) & 0xFFu;
    *reinterpret_cast<uint32_t*>(qi8 + q_off) = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    if (lane == 0u) qs[s_off] = amax_safe / 127.0f;
}

// Wave 90A — Fused conv_proj (WMMA bf16 GEMM) + conv_prepare + FWHT-128 + i8 quant.
// Grid: ((hidden / 128) + (coef_pitch - 2 * ng) / 16, 1, 1) -> (32, 1, 1) for hidden=2048, coef_pitch=512.
// Block: (256, 1, 1), Dynamic LDS: 0 (4352 B static LDS).
// Blocks [0 .. hidden/128) compute the 16 prepare coefs for 128-col chunk `kb` in LDS,
// optionally mirror to `coef`, and immediately execute conv_prepare + FWHT-128 + i8 quant
// across waves 0..tokn-1. Blocks [hidden/128 .. 32) compute the finish coefs [2*ng .. coef_pitch)
// and write them to `coef` for the trailing conv_finish launch.
extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_dflash_conv_proj_prep_quant_i8(
    const uint16_t* __restrict__ x,      // [tokn, hidden] bf16 (s.h)
    const uint16_t* __restrict__ w,      // [coef_pitch, hidden] bf16 (*_conv_proj)
    const uint16_t* __restrict__ base,   // [2, hidden] bf16 (*_conv_base prepare half)
    uint16_t* __restrict__ coef,         // [tokn, coef_pitch] bf16 (s.coef)
    int8_t* __restrict__ qi8,            // [tokn, hidden] i8 (s.qi8)
    float* __restrict__ qs,              // [tokn, hidden / 128] f32 (s.qs)
    uint32_t hidden,                     // 2048 (multiple of 128)
    uint32_t coef_pitch,                 // 512 (2 * 2 * ng)
    uint32_t ng,                         // 128 (hidden / 16)
    uint32_t block_size,                 // 8
    uint32_t tokn                        // T <= 8
) {
    if (tokn == 0u || tokn > 8u) return;

    __shared__ __align__(16) float s_part[8 * 8 * 16];
    __shared__ __align__(16) uint16_t s_coef[8][16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_prep_blk = hidden / 128u;
    const bool is_prep = (blockIdx.x < n_prep_blk);
    const uint32_t kb = is_prep ? blockIdx.x : (blockIdx.x - n_prep_blk);

    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4;
    const uint32_t row_w = is_prep
        ? ((c < 8u) ? (kb * 8u + c) : (ng + kb * 8u + (c - 8u)))
        : (2u * ng + kb * 16u + c);
    const uint16_t* w_row = w + static_cast<uint64_t>(min(row_w, coef_pitch - 1u)) * hidden;
    const uint16_t* x_row = x + static_cast<uint64_t>(min(c, tokn - 1u)) * hidden;
    const uint32_t kbase = wave * (hidden / 8u);
    const uint32_t nsteps = (hidden / 8u) / 16u;

    typedef unsigned short ferrite_w90_bf16v8 __attribute__((ext_vector_type(8)));
    typedef float ferrite_w90_f32v8 __attribute__((ext_vector_type(8)));
    ferrite_w90_f32v8 raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t ks = 0u; ks < nsteps; ++ks) {
        const uint32_t kk = kbase + ks * 16u + h * 8u;
        const ferrite_w90_bf16v8 af = *reinterpret_cast<const ferrite_w90_bf16v8*>(x_row + kk);
        const ferrite_w90_bf16v8 bf = *reinterpret_cast<const ferrite_w90_bf16v8*>(w_row + kk);
        raw = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, raw);
    }
    if (h == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j < tokn) s_part[(wave * 8u + j) * 16u + c] = raw[j];
        }
    }
    __syncthreads();

    if (tid < tokn * 16u) {
        const uint32_t m = tid >> 4u;
        const uint32_t col = tid & 15u;
        float sum = s_part[m * 16u + col];
        #pragma unroll
        for (uint32_t wv = 1u; wv < 8u; ++wv) sum += s_part[(wv * 8u + m) * 16u + col];
        const uint16_t bval = ferrite_f32_to_bf16(sum);
        const uint32_t dst_col = is_prep
            ? ((col < 8u) ? (kb * 8u + col) : (ng + kb * 8u + (col - 8u)))
            : (2u * ng + kb * 16u + col);
        if (coef != nullptr && dst_col < coef_pitch) {
            coef[static_cast<uint64_t>(m) * coef_pitch + dst_col] = bval;
        }
        if (is_prep) {
            s_coef[m][col] = bval;
        }
    }
    if (!is_prep) return;
    __syncthreads();

    if (wave >= tokn) return;
    const uint32_t t = wave;
    const uint32_t col0 = kb * 128u + lane * 4u;
    const uint32_t g_loc = lane >> 2;
    const float d0 = ferrite_bf16_to_f32(s_coef[t][g_loc]);
    const bool tap1 = (t % block_size) >= 1u;
    const float d1 = tap1 ? ferrite_bf16_to_f32(s_coef[t][8u + g_loc]) : 0.0f;

    const uint64_t rowb = static_cast<uint64_t>(t) * hidden;
    const uint2 x0v = *reinterpret_cast<const uint2*>(x + rowb + col0);
    const uint2 b0v = *reinterpret_cast<const uint2*>(base + col0);
    const uint2 x1v = tap1 ? *reinterpret_cast<const uint2*>(x + rowb - hidden + col0) : make_uint2(0u, 0u);
    const uint2 b1v = tap1 ? *reinterpret_cast<const uint2*>(base + hidden + col0) : make_uint2(0u, 0u);

    const uint2 cv = ferrite_w90_conv4_bf16(x0v, b0v, d0, tap1, x1v, b1v, d1);
    ferrite_w90_fwht_quant_i8_wave(
        cv, qi8, qs,
        rowb + col0,
        static_cast<uint64_t>(t) * n_prep_blk + kb,
        lane
    );
}

// Wave 90A — Standalone specialized conv_prepare + FWHT-128 + i8 quant.
// Zero LDS, zero barriers, 64 CTAs on gfx1201 for T=8, hidden=2048.
// Grid: (T, hidden / 256, 1), Block: (64, 1, 1), Dynamic LDS: 0.
extern "C" __global__ __launch_bounds__(64)
void ferrite_w90_dflash_conv_had_quant_i8(
    const uint16_t* __restrict__ x,      // [T, hidden] bf16
    const uint16_t* __restrict__ coef,   // [T, coef_pitch] bf16
    const uint16_t* __restrict__ base,   // [2, hidden] bf16
    int8_t* __restrict__ qi8,            // [T, hidden] i8
    float* __restrict__ qs,              // [T, hidden / 128] f32
    uint32_t hidden,                     // 2048 (multiple of 256)
    uint32_t coef_pitch,                 // 512
    uint32_t coef_off,                   // 0
    uint32_t ng,                         // 128 (hidden / 16)
    uint32_t block_size                  // 8
) {
    const uint32_t t = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kb = ferrite_block_y() * 2u + wave;
    const uint32_t n_groups_128 = hidden / 128u;
    if (kb >= n_groups_128) return;

    const uint32_t col0 = kb * 128u + lane * 4u;
    const uint32_t g = kb * 8u + (lane >> 2);
    const bool tap1 = (t % block_size) >= 1u;

    const uint64_t crow = static_cast<uint64_t>(t) * coef_pitch + coef_off;
    const float d0 = ferrite_bf16_to_f32(coef[crow + g]);
    const float d1 = tap1 ? ferrite_bf16_to_f32(coef[crow + ng + g]) : 0.0f;

    const uint64_t rowb = static_cast<uint64_t>(t) * hidden;
    const uint2 x0v = *reinterpret_cast<const uint2*>(x + rowb + col0);
    const uint2 b0v = *reinterpret_cast<const uint2*>(base + col0);
    const uint2 x1v = tap1 ? *reinterpret_cast<const uint2*>(x + rowb - hidden + col0) : make_uint2(0u, 0u);
    const uint2 b1v = tap1 ? *reinterpret_cast<const uint2*>(base + hidden + col0) : make_uint2(0u, 0u);

    const uint2 cv = ferrite_w90_conv4_bf16(x0v, b0v, d0, tap1, x1v, b1v, d1);
    ferrite_w90_fwht_quant_i8_wave(
        cv, qi8, qs,
        rowb + col0,
        static_cast<uint64_t>(t) * n_groups_128 + kb,
        lane
    );
}

// Wave 90A — Standalone specialized conv_finish + residual add + RMSNorm.
// Replaces ferrite_dflash_conv_bf16 on the 10 conv_finish sites with 32 B LDS
// (vs 4096 B) and zero quant branches/VGPRs. Requires x, res, out disjoint.
// Grid: (T, 1, 1), Block: (256, 1, 1), Dynamic LDS: 0 (32 B static LDS).
extern "C" __global__ __launch_bounds__(256)
void ferrite_w90_dflash_conv_add_rmsnorm(
    const uint16_t* __restrict__ x,      // [T, hidden] bf16 (s.o)
    const uint16_t* __restrict__ coef,   // [T, coef_pitch] bf16 (s.coef)
    const uint16_t* __restrict__ base,   // [2, hidden] bf16 (*_conv_base finish half)
    const uint16_t* __restrict__ res,    // [T, hidden] bf16 (x_src)
    const uint16_t* __restrict__ norm_w, // [hidden] bf16 (nullable: skips rmsnorm if null)
    uint16_t* __restrict__ out,          // [T, hidden] bf16 (s.ffn or s.x)
    uint16_t* __restrict__ norm_out,     // [T, hidden] bf16 (s.h, nullable if norm_w == null)
    uint32_t hidden,                     // 2048
    uint32_t coef_pitch,                 // 512
    uint32_t coef_off,                   // 256 (taps * ng)
    uint32_t ng,                         // 128 (hidden / 16)
    uint32_t block_size,                 // 8
    float eps,
    float wadd
) {
    __shared__ float s_ss[8];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t b = tid * 8u;
    const bool active = (b < hidden);

    const uint64_t rowb = static_cast<uint64_t>(t) * hidden;
    const uint32_t g = tid >> 1;
    const bool tap1 = (t % block_size) >= 1u;

    uint32_t ow[4] = {0u, 0u, 0u, 0u};
    float vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ss = 0.0f;

    if (active) {
        const uint64_t crow = static_cast<uint64_t>(t) * coef_pitch + coef_off;
        const float d0 = ferrite_bf16_to_f32(coef[crow + g]);
        const float d1 = tap1 ? ferrite_bf16_to_f32(coef[crow + ng + g]) : 0.0f;

        const uint4 x0v = *reinterpret_cast<const uint4*>(x + rowb + b);
        const uint4 b0v = *reinterpret_cast<const uint4*>(base + b);
        const uint4 x1v = tap1 ? *reinterpret_cast<const uint4*>(x + rowb - hidden + b) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b1v = tap1 ? *reinterpret_cast<const uint4*>(base + hidden + b) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 rvv = *reinterpret_cast<const uint4*>(res + rowb + b);

        const uint32_t xw[4]  = {x0v.x, x0v.y, x0v.z, x0v.w};
        const uint32_t bw[4]  = {b0v.x, b0v.y, b0v.z, b0v.w};
        const uint32_t x1w[4] = {x1v.x, x1v.y, x1v.z, x1v.w};
        const uint32_t b1w[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
        const uint32_t rw[4]  = {rvv.x, rvv.y, rvv.z, rvv.w};

        #pragma unroll
        for (uint32_t wd = 0u; wd < 4u; ++wd) {
            uint32_t outw = 0u;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint16_t xh = static_cast<uint16_t>(h ? (xw[wd] >> 16) : (xw[wd] & 0xFFFFu));
                const uint16_t bh = static_cast<uint16_t>(h ? (bw[wd] >> 16) : (bw[wd] & 0xFFFFu));
                float acc = __fmul_rn(ferrite_bf16_to_f32(bh) + d0, ferrite_bf16_to_f32(xh));
                if (tap1) {
                    const uint16_t x1h = static_cast<uint16_t>(h ? (x1w[wd] >> 16) : (x1w[wd] & 0xFFFFu));
                    const uint16_t b1h = static_cast<uint16_t>(h ? (b1w[wd] >> 16) : (b1w[wd] & 0xFFFFu));
                    acc = __fadd_rn(acc, __fmul_rn(ferrite_bf16_to_f32(b1h) + d1, ferrite_bf16_to_f32(x1h)));
                }
                const float cv = ferrite_bf16_to_f32(ferrite_f32_to_bf16(acc));
                const float fv = __fadd_rn(
                    cv, ferrite_bf16_to_f32(static_cast<uint16_t>(h ? (rw[wd] >> 16) : (rw[wd] & 0xFFFFu))));
                const uint16_t fb = ferrite_f32_to_bf16(fv);
                outw |= static_cast<uint32_t>(fb) << (h * 16u);
                const float fval = ferrite_bf16_to_f32(fb);
                vals[wd * 2u + h] = fval;
                ss += fval * fval;
            }
            ow[wd] = outw;
        }
        *reinterpret_cast<uint4*>(out + rowb + b) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (norm_w == nullptr || norm_out == nullptr) return;

    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    ss = ferrite_df_reduce_sum_dpp(ss);
    if (lane == 0u) s_ss[wave] = ss;
    __syncthreads();
    if (!active) return;

    float tot = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) tot += s_ss[i];
    const float inv = 1.0f / sqrtf(tot / static_cast<float>(hidden) + eps);
    const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + b);
    uint4 no;
    no.x = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[0] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) + wadd)))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[1] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) + wadd))) << 16);
    no.y = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[2] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) + wadd)))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[3] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) + wadd))) << 16);
    no.z = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[4] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) + wadd)))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[5] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)) + wadd))) << 16);
    no.w = static_cast<uint32_t>(ferrite_f32_to_bf16(vals[6] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) + wadd)))
         | (static_cast<uint32_t>(ferrite_f32_to_bf16(vals[7] * inv * (ferrite_bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)) + wadd))) << 16);
    *reinterpret_cast<uint4*>(norm_out + rowb + b) = no;
}


