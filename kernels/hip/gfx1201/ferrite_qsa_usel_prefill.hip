#include "ferrite_common.h"

// Full-coverage zero-spill QSA sparse prefill for Qwen4-35B-A3B
// (`head_dim=256, GQA=8, bs=4, i8 KV`) -- a shape the baseline `ferrite_attn_usel_kernel` never compiled: its
// `ferrite_attn_usel_kernel` only shipped `GQA=12, bf16`, and the paged decode kernel serves one
// launch row per wave, re-gathering every page per row at prefill lengths.
//
// Wave 15 Slice B: the Wave 14 kernel tiled 8 query ROWS per workgroup with warp `w` owning
// row `tile*8+w` and q_head `kvh*8+w`, so every token only ever wrote its diagonal cell
// (head % 8 == row % 8) and 14 of its 16 GQA heads stayed zero. This rewrite gives grid
// (n_tokens, n_kv_heads): ONE token per workgroup, and the 8 Wave32 warps split its 8 query
// heads of one KV head (h = kvh*8 + warp). All 8 heads of a token share the token's selected
// page list, so each page's 4 K rows + 4 V rows (2 KiB) are staged into LDS ONCE and reused
// by all 8 warps -- 8x KV bandwidth reuse with no union hash: one token's heads have ONE list.
//
// Per staged page every wave runs its own head's exact online softmax over the 4 slots (the
// decode kernel's arithmetic): causal mask kv_pos = pi*4 + slot <= t (pi is the page's index
// in the token's own selected stream; future slots never enter the softmax), per-slot i8
// scales, and 8 dims per lane across Wave32 (32 lanes x 8 dims = 256 = head_dim, the decode
// kernel's low/high 128 split). The epilogue applies the decode kernel's output gate,
// out = attn * sigmoid(q_gate), and writes BF16 for ALL (t, h, d). Zero stack-indexed arrays,
// 0 B spill, ~2.1 KiB static LDS.

// Full-coverage sparse QSA prefill. Grid (n_tokens, n_kv_heads, 1); block 256 = 8 Wave32
// warps, warp `w` owning query head kvh*8+w of token blockIdx.x -- every token gets ALL 16
// GQA heads. `selected_pages` [T, 512] and `num_sel_pages` [T] name each token's page list
// exactly as the decode kernel's; KV pages are [n_pages, n_kv_heads, 4, 256] i8 with one f32
// scale per (page, kv_head, slot); list index pi is the page's position in the token's own
// selected stream (causal mask kv_pos = pi*4 + slot <= q_pos = t).
extern "C" __global__ __launch_bounds__(256)
void ferrite_qsa_usel_prefill_gqa8_i8(
    const uint16_t* __restrict__ q_bf16,       // [T, 16, 256] query (16 Q heads)
    const uint16_t* __restrict__ q_gate_bf16,  // [T, 16, 256] sigmoid output gate
    const int8_t* __restrict__ k_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ k_scales,        // [n_pages, 2, 4]
    const int8_t* __restrict__ v_pages_i8,     // [n_pages, 2, 4, 256]
    const float* __restrict__ v_scales,        // [n_pages, 2, 4]
    const int32_t* __restrict__ selected_pages,// [T, 512]
    const uint32_t* __restrict__ num_sel_pages,// [T]
    uint16_t* __restrict__ out_bf16,           // [T, 16, 256] attention output
    float attn_scale,
    uint32_t n_tokens,
    uint32_t n_kv_heads
) {
    constexpr uint32_t kMaxPages = 512u;        // widest page list per row

    const uint32_t tok = blockIdx.x;            // query token = q_pos
    const uint32_t kvh = ferrite_block_y();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;             // 0..7: the query head this warp owns
    const uint32_t lane = tid & 31u;
    const uint32_t q_head = kvh * 8u + warp;    // GQA = 8: 8 Q heads per KV head

    __shared__ float s_ksc[4], s_vsc[4];        // staged page scales (4 slots)
    __shared__ int8_t sK[4 * 260];              // 4 K rows x 260 B (256 dims + 4 pad)
    __shared__ int8_t sV[4 * 260];              // one 16-byte copy per plane; no overlap

    // ---- This warp's query: 8 dims per lane, the decode kernel's low/high 128 split.
    const uint64_t q_base = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const float q0 = ferrite_bf16_to_f32(q_bf16[q_base + 0u]) * attn_scale;
    const float q1 = ferrite_bf16_to_f32(q_bf16[q_base + 1u]) * attn_scale;
    const float q2 = ferrite_bf16_to_f32(q_bf16[q_base + 2u]) * attn_scale;
    const float q3 = ferrite_bf16_to_f32(q_bf16[q_base + 3u]) * attn_scale;
    const float q4 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 0u]) * attn_scale;
    const float q5 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 1u]) * attn_scale;
    const float q6 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 2u]) * attn_scale;
    const float q7 = ferrite_bf16_to_f32(q_bf16[q_base + 128u + 3u]) * attn_scale;

    float m_run = -1e30f, l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // ---- Walk the token's OWN page list. Threads 0..127 stage the page's K and V
    // (4 rows x 16 chunks = 1024 B per plane, one int4 copy per plane), threads 0..3 stage
    // the 4 slot scales; then all 8 waves compute their own head's masked online-softmax
    // step over the staged plane. One staging pass serves all 8 GQA query heads.
    const uint32_t n_pages = __builtin_amdgcn_readfirstlane(num_sel_pages[tok]);
    const uint32_t limit = (n_pages < kMaxPages) ? n_pages : kMaxPages;
    for (uint32_t pi = 0; pi < limit; ++pi) {
        const uint32_t page = static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(
                selected_pages[static_cast<uint64_t>(tok) * kMaxPages + pi]));
        if (tid < 128u) {
            const uint32_t row4 = (tid >> 4) & 3u;   // 0..3: the staged KV row
            const uint32_t chunk = tid & 15u;        // 16-byte chunk within the row
            const uint64_t kv_off = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * (4u * 256u)
                                  + row4 * 256u + chunk * 16u;
            const int8_t* src = (tid >= 64u) ? v_pages_i8 + kv_off : k_pages_i8 + kv_off;
            int8_t* dst = ((tid >= 64u) ? sV : sK) + row4 * 260u + chunk * 16u;
            *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(src);
        }
        if (tid < 4u) {
            const uint64_t sc_off = (static_cast<uint64_t>(page) * n_kv_heads + kvh) * 4u + tid;
            s_ksc[tid] = k_scales[sc_off];
            s_vsc[tid] = v_scales[sc_off];
        }
        __syncthreads();

        // This head's causal-masked online-softmax step over the staged page.
        // kv_pos = pi*4 + slot (the token's own selected stream); future slots
        // (kv_pos > q_pos = tok) are masked out and never enter the softmax.
        #pragma unroll 1
        for (uint32_t slot = 0; slot < 4u; ++slot) {
            const uint32_t kv_pos = pi * 4u + slot;
            if (kv_pos > tok) break;                 // list order is causal-ascending
            const float ksc = s_ksc[slot];
            const float vsc = s_vsc[slot];
            const uint64_t kb = static_cast<uint64_t>(slot) * 260u + lane * 4u;

            float dot = 0.0f;
            dot = fmaf(q0, static_cast<float>(sK[kb + 0u]), dot);
            dot = fmaf(q1, static_cast<float>(sK[kb + 1u]), dot);
            dot = fmaf(q2, static_cast<float>(sK[kb + 2u]), dot);
            dot = fmaf(q3, static_cast<float>(sK[kb + 3u]), dot);
            dot = fmaf(q4, static_cast<float>(sK[kb + 128u + 0u]), dot);
            dot = fmaf(q5, static_cast<float>(sK[kb + 128u + 1u]), dot);
            dot = fmaf(q6, static_cast<float>(sK[kb + 128u + 2u]), dot);
            dot = fmaf(q7, static_cast<float>(sK[kb + 128u + 3u]), dot);
            const float score = wave32_reduce_sum(dot) * ksc;

            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float pv = p * vsc;

            o0 = fmaf(pv, static_cast<float>(sV[kb + 0u]), o0 * alpha);
            o1 = fmaf(pv, static_cast<float>(sV[kb + 1u]), o1 * alpha);
            o2 = fmaf(pv, static_cast<float>(sV[kb + 2u]), o2 * alpha);
            o3 = fmaf(pv, static_cast<float>(sV[kb + 3u]), o3 * alpha);
            o4 = fmaf(pv, static_cast<float>(sV[kb + 128u + 0u]), o4 * alpha);
            o5 = fmaf(pv, static_cast<float>(sV[kb + 128u + 1u]), o5 * alpha);
            o6 = fmaf(pv, static_cast<float>(sV[kb + 128u + 2u]), o6 * alpha);
            o7 = fmaf(pv, static_cast<float>(sV[kb + 128u + 3u]), o7 * alpha);
            m_run = m_new;
        }
        __syncthreads();   // the next page's staging must not overwrite the plane being read
    }

    // ---- Epilogue: normalize, apply the decode kernel's sigmoid output
    // gate, write the attention row as bf16 (ALL 16 heads x 256 dims).
    const float inv_l = 1.0f / fmaxf(l_run, 1e-12f);
    const uint64_t qb = (static_cast<uint64_t>(tok) * 16u + q_head) * 256u + lane * 4u;
    const uint64_t ob = qb;
    const float g0 = ferrite_bf16_to_f32(q_gate_bf16[qb + 0u]);
    const float g1 = ferrite_bf16_to_f32(q_gate_bf16[qb + 1u]);
    const float g2 = ferrite_bf16_to_f32(q_gate_bf16[qb + 2u]);
    const float g3 = ferrite_bf16_to_f32(q_gate_bf16[qb + 3u]);
    const float g4 = ferrite_bf16_to_f32(q_gate_bf16[qb + 128u + 0u]);
    const float g5 = ferrite_bf16_to_f32(q_gate_bf16[qb + 128u + 1u]);
    const float g6 = ferrite_bf16_to_f32(q_gate_bf16[qb + 128u + 2u]);
    const float g7 = ferrite_bf16_to_f32(q_gate_bf16[qb + 128u + 3u]);
    out_bf16[ob + 0u] = ferrite_f32_to_bf16(o0 * inv_l / (1.0f + __expf(-g0)));
    out_bf16[ob + 1u] = ferrite_f32_to_bf16(o1 * inv_l / (1.0f + __expf(-g1)));
    out_bf16[ob + 2u] = ferrite_f32_to_bf16(o2 * inv_l / (1.0f + __expf(-g2)));
    out_bf16[ob + 3u] = ferrite_f32_to_bf16(o3 * inv_l / (1.0f + __expf(-g3)));
    out_bf16[ob + 128u + 0u] = ferrite_f32_to_bf16(o4 * inv_l / (1.0f + __expf(-g4)));
    out_bf16[ob + 128u + 1u] = ferrite_f32_to_bf16(o5 * inv_l / (1.0f + __expf(-g5)));
    out_bf16[ob + 128u + 2u] = ferrite_f32_to_bf16(o6 * inv_l / (1.0f + __expf(-g6)));
    out_bf16[ob + 128u + 3u] = ferrite_f32_to_bf16(o7 * inv_l / (1.0f + __expf(-g7)));
}

// ============================================================================
// Wave 92A-4 — Union-Tiled Sparse QSA Prefill (`G=16`, GQA=8, `int8` KV)
//
// Three-kernel union-tiled pipeline matching `ferrite_w81_attn_qsa_pair_i8` bit-exact
// KV layout, causal boundary masking, online softmax, and fused epilogue
// (sigmoid(q_gate) + 128-wide Sylvester FWHT + symmetric i8 quant):
//   1. `ferrite_w92_usel_build_g16`: builds `(utab, usig, ucnt, fb, prow)` for G=16
//      query rows (`W=512`, `upitch=8224`, `kUselCap=6144`).
//   2. `ferrite_w92_attn_usel_gqa8_i8`: 8-wave cooperative i8->f16 staging of 16
//      union keys into `sK[16][264]` + `sV[256][24]`, wave-any tile skip, and
//      16x16x16 f16 WMMA attention for non-fallback tiles (`fb[g] == 0`).
//   3. `ferrite_w92_attn_usel_fallback_pair_i8`: guarded BQ=2 pair-WMMA fallback
//      serving only tiles where `fb[g] != 0`.
// ============================================================================
namespace {

constexpr int      kW92UselG        = 16;
constexpr int      kW92UselW        = 512;
constexpr int      kW92UselThreads  = 256;
constexpr int      kW92UselSlots    = 8192;
constexpr int      kW92UselCap      = 6144;
constexpr int      kW92UselPageBits = 30;
constexpr uint32_t kW92UselPageMask = (1u << kW92UselPageBits) - 1u;
constexpr uint32_t kW92UselHidden   = 1u << 30;
constexpr int      kW92UselPad      = 32;
constexpr int      kW92UselShareNum = 3;
constexpr int      kW92UselShareDen = 2;
constexpr int      kW92UselNoLimit  = 1 << 20;

typedef short    w92_v8s  __attribute__((ext_vector_type(8)));
typedef float    w92_v8f  __attribute__((ext_vector_type(8)));
typedef __fp16   w92_v8hf __attribute__((ext_vector_type(8)));
typedef __fp16   w92_v2hf __attribute__((ext_vector_type(2)));
typedef _Float16 w92_h2   __attribute__((ext_vector_type(2)));

constexpr float kW92Log2E  = 1.4426950408889634f;
constexpr float kW92VBoost = 128.0f;

__device__ __forceinline__ float w92_ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float w92_dpp_xor16_f(float v) {
    return __int_as_float(
        __builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

__device__ __forceinline__ bool w92_wave_any(bool c) {
    return __builtin_amdgcn_ballot_w32(c) != 0u;
}

__device__ __forceinline__ w92_v8hf w92_mk_v8hf(uint2 lo, uint2 hi) {
    union { uint32_t w[4]; w92_v8hf f; } u;
    u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = hi.x; u.w[3] = hi.y;
    return u.f;
}

__device__ __forceinline__ uint32_t w92_from_bf16w(uint32_t w) {
    union { w92_v2hf h; uint32_t u; } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(
        __builtin_bit_cast(float, w << 16u),
        __builtin_bit_cast(float, w & 0xFFFF0000u));
    return q.u;
}

__device__ __forceinline__ uint32_t w92_pk_f16(float x, float y) {
    union { w92_v2hf h; uint32_t u; } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(x, y);
    return q.u;
}

__device__ __forceinline__ w92_v8f w92_wmma_f16(w92_v8hf a, w92_v8hf b, w92_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ w92_v8hf w92_i8x8_to_v8hf(uint2 raw) {
    const uint32_t lo = raw.x ^ 0x80808080u;
    const uint32_t hi = raw.y ^ 0x80808080u;
    const w92_h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    const uint32_t x0 = __builtin_amdgcn_perm(hi, lo, 0x0c010c00u) | 0x64006400u;
    const uint32_t x1 = __builtin_amdgcn_perm(hi, lo, 0x0c030c02u) | 0x64006400u;
    const uint32_t x2 = __builtin_amdgcn_perm(hi, lo, 0x0c050c04u) | 0x64006400u;
    const uint32_t x3 = __builtin_amdgcn_perm(hi, lo, 0x0c070c06u) | 0x64006400u;
    const uint32_t w0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, x0) - bias);
    const uint32_t w1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, x1) - bias);
    const uint32_t w2 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, x2) - bias);
    const uint32_t w3 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, x3) - bias);
    return w92_mk_v8hf(make_uint2(w0, w1), make_uint2(w2, w3));
}

__device__ __forceinline__ w92_v8s w92_load_tr_b128(const void* p) {
    return __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) w92_v8s*)const_cast<void*>(p));
}

__device__ __forceinline__ void w92_unpack_vtr_i8(
    w92_v8s tr, w92_v8hf& vf_even, w92_v8hf& vf_odd
) {
    union { w92_v8s v; uint32_t w[4]; } u;
    u.v = tr;
    const w92_h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    uint32_t we[4], wo[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x  = u.w[q] ^ 0x80808080u;
        const uint32_t xe = __builtin_amdgcn_perm(0u, x, 0x0c020c00u) | 0x64006400u;
        const uint32_t xo = __builtin_amdgcn_perm(0u, x, 0x0c030c01u) | 0x64006400u;
        we[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, xe) - bias);
        wo[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(w92_h2, xo) - bias);
    }
    vf_even = w92_mk_v8hf(make_uint2(we[0], we[1]), make_uint2(we[2], we[3]));
    vf_odd  = w92_mk_v8hf(make_uint2(wo[0], wo[1]), make_uint2(wo[2], wo[3]));
}

__device__ __forceinline__ uint32_t w92_page_mask4(
    int32_t pg, uint32_t max_pg, uint32_t tail_mask
) {
    const uint32_t u = static_cast<uint32_t>(pg);
    return (u < max_pg) ? 0xFu : ((u == max_pg) ? tail_mask : 0u);
}

__device__ __forceinline__ uint32_t w92_pack_i8x4(
    float a, float b, float c, float d, float inv
) {
    const int ia = __float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = __float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = __float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = __float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return (static_cast<uint32_t>(static_cast<int8_t>(ia)) & 0xFFu) |
           ((static_cast<uint32_t>(static_cast<int8_t>(ib)) & 0xFFu) << 8u) |
           ((static_cast<uint32_t>(static_cast<int8_t>(ic)) & 0xFFu) << 16u) |
           ((static_cast<uint32_t>(static_cast<int8_t>(id)) & 0xFFu) << 24u);
}

__device__ __forceinline__ void w92_gate_pair(
    float ae, float ao, float inv_l, uint32_t gw_pair, float& out_e, float& out_o
) {
    const float ge = __uint_as_float(gw_pair << 16u);
    const float go = __uint_as_float(gw_pair & 0xFFFF0000u);
    out_e = (ae * inv_l) / (1.0f + __expf(-ge));
    out_o = (ao * inv_l) / (1.0f + __expf(-go));
}

__device__ __forceinline__ uint32_t w92_wave_prefix_u32(uint32_t x, uint32_t lane) {
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
    return (lane >= 16u) ? (x + lo) : x;
}

__device__ __forceinline__ void w92_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

union __attribute__((aligned(16))) W92UselGqa8Smem {
    struct {
        uint16_t sK[16][264];   // 8,448 B (16 keys x 264 f16, 0 bank conflicts)
        uint16_t sV[256][24];   // 12,288 B (256 dims x 24 f16)
        float    s_kscale[16];  // 64 B (k_scale * attn_scale * log2(e))
        float    s_vscale[16];  // 64 B (v_scale * 128.0f)
    } kv;                       // 20,864 B
    struct {
        float4 lo[2][256];      // 8,192 B: acc[8..9] elements 0..3 (epilogue)
        float4 hi[2][256];      // 8,192 B: acc[8..9] elements 4..7 (epilogue)
    } acc_ep;                   // 16,384 B (reuses dead kv space in epilogue)
};                              // Total = 20,864 B (<= 28 KiB -> 2 WGs/CU)

__device__ __forceinline__ void w92_pair_step_16keys(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    const w92_v8hf (&qf)[16],
    w92_v8f (&acc)[16],
    float& m_ref, float& l_i,
    uint32_t c, uint32_t h
) {
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok = (bid >= 0);
        safe_blk[b] = ok ? static_cast<uint32_t>(bid) : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    w92_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre0 = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    uint2 k_pre1 = *reinterpret_cast<const uint2*>(kptr + 16u + 8u * h);
    #pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt0 = make_uint2(0u, 0u);
        uint2 k_nxt1 = make_uint2(0u, 0u);
        if (g + 2 < 16) {
            k_nxt0 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 2)) + 8u * h);
            k_nxt1 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 3)) + 8u * h);
        }
        const w92_v8hf kb0 = w92_i8x8_to_v8hf(k_pre0);
        const w92_v8hf kb1 = w92_i8x8_to_v8hf(k_pre1);
        __builtin_amdgcn_sched_barrier(0);
        s = w92_wmma_f16(kb0, qf[g + 0], s);
        s = w92_wmma_f16(kb1, qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre0 = k_nxt0;
            k_pre1 = k_nxt1;
        }
    }

    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (w92_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, w92_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = w92_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    float pv[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float p   = ok ? w92_ex2(sc[e] - m_ref) : 0.0f;
        const float vse = ((h == 0u) ? vs_s[e] : vs_s[8 + e]) * kW92VBoost;
        lsum += p;
        pv[e] = ok ? (p * vse) : 0.0f;
    }
    l_i += lsum;

    const uint32_t pw0 = w92_pk_f16(pv[0], pv[1]);
    const uint32_t pw1 = w92_pk_f16(pv[2], pv[3]);
    const uint32_t pw2 = w92_pk_f16(pv[4], pv[5]);
    const uint32_t pw3 = w92_pk_f16(pv[6], pv[7]);
    const w92_v8hf pf = w92_mk_v8hf(make_uint2(pw0, pw1), make_uint2(pw2, pw3));

    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    w92_v8s tr0 = w92_load_tr_b128(vptr);
    w92_v8s tr1 = w92_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const w92_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = w92_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = w92_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        w92_v8hf vf_even, vf_odd;
        w92_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        acc[2 * p + 0] = w92_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = w92_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
    }
}

__device__ __forceinline__ void w92_pair_epilogue_interleaved(
    const uint16_t* __restrict__ qg_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    const w92_v8f (&acc)[16],
    float l_i,
    uint32_t tok, uint32_t q_head, bool valid_row, uint32_t h
) {
    const float l_tot = l_i + w92_dpp_xor16_f(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kW92VBoost * l_tot)) : 0.0f;
    const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
    const uint64_t g_row   = row_idx * 512u + 256u;
    const uint64_t o_row   = row_idx * 256u;
    const uint64_t sc_row  = row_idx * 2u;

    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const uint32_t d0 = static_cast<uint32_t>(grp) * 128u;
        float v[4][16];

        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
            uint4 g0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 g1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_row) {
                const uint16_t* gp = qg_bf16 + g_row + d_sub;
                g0 = *reinterpret_cast<const uint4*>(gp + 0u);
                g1 = *reinterpret_cast<const uint4*>(gp + 8u);
            }
            const w92_v8f ae = acc[grp * 8 + 2 * pr + 0];
            const w92_v8f ao = acc[grp * 8 + 2 * pr + 1];
            w92_gate_pair(ae[0], ao[0], inv_l, g0.x, v[pr][ 0], v[pr][ 1]);
            w92_gate_pair(ae[1], ao[1], inv_l, g0.y, v[pr][ 2], v[pr][ 3]);
            w92_gate_pair(ae[2], ao[2], inv_l, g0.z, v[pr][ 4], v[pr][ 5]);
            w92_gate_pair(ae[3], ao[3], inv_l, g0.w, v[pr][ 6], v[pr][ 7]);
            w92_gate_pair(ae[4], ao[4], inv_l, g1.x, v[pr][ 8], v[pr][ 9]);
            w92_gate_pair(ae[5], ao[5], inv_l, g1.y, v[pr][10], v[pr][11]);
            w92_gate_pair(ae[6], ao[6], inv_l, g1.z, v[pr][12], v[pr][13]);
            w92_gate_pair(ae[7], ao[7], inv_l, g1.w, v[pr][14], v[pr][15]);
        }

        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int st = 1; st <= 8; st <<= 1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = v[pr][j], x1 = v[pr][j + st];
                        v[pr][j]      = x0 + x1;
                        v[pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float o = w92_dpp_xor16_f(v[pr][k]);
                    v[pr][k] = __uint_as_float(__float_as_uint(v[pr][k]) ^ sm) + o;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a1 = v[1][k];
            v[0][k] = a0 + a1; v[1][k] = a0 - a1;
            const float b0 = v[2][k], b1 = v[3][k];
            v[2][k] = b0 + b1; v[3][k] = b0 - b1;
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = v[0][k], a2 = v[2][k];
            v[0][k] = a0 + a2; v[2][k] = a0 - a2;
            const float a1 = v[1][k], a3 = v[3][k];
            v[1][k] = a1 + a3; v[3][k] = a1 - a3;
        }

        float m = 0.0f;
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[pr][k]));
        }
        m = fmaxf(m, w92_dpp_xor16_f(m));

        const float amax_s = fmaxf(m, 1e-12f);
        const float inv    = 127.0f / amax_s;
        const float sc     = amax_s / 127.0f;

        if (valid_row) {
            if (h == 0u) out_scales[sc_row + static_cast<uint64_t>(grp)] = sc;
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                const uint32_t d_sub = d0 + static_cast<uint32_t>(32 * pr) + 16u * h;
                const uint32_t p0 = w92_pack_i8x4(v[pr][ 0], v[pr][ 1], v[pr][ 2], v[pr][ 3], inv);
                const uint32_t p1 = w92_pack_i8x4(v[pr][ 4], v[pr][ 5], v[pr][ 6], v[pr][ 7], inv);
                const uint32_t p2 = w92_pack_i8x4(v[pr][ 8], v[pr][ 9], v[pr][10], v[pr][11], inv);
                const uint32_t p3 = w92_pack_i8x4(v[pr][12], v[pr][13], v[pr][14], v[pr][15], inv);
                int8_t* qp = out_i8 + o_row + d_sub;
                *reinterpret_cast<uint4*>(qp) = make_uint4(p0, p1, p2, p3);
            }
        }
    }
}

__device__ __forceinline__ void w92_usel_epilogue_seq(
    const uint16_t* __restrict__ qg_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    W92UselGqa8Smem& smem,
    w92_v8f (&acc)[16],
    float l_i,
    uint32_t tid, uint32_t tok, uint32_t q_head, bool valid_row, uint32_t h
) {
    // Park acc[8..9] in dead smem.acc_ep during grp=0 so peak VGPR stays <= 184.
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const w92_v8f a = acc[8 + k];
        smem.acc_ep.lo[k][tid] = make_float4(a[0], a[1], a[2], a[3]);
        smem.acc_ep.hi[k][tid] = make_float4(a[4], a[5], a[6], a[7]);
    }
    __builtin_amdgcn_sched_barrier(0);

    const float l_tot = l_i + w92_dpp_xor16_f(l_i);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / (kW92VBoost * l_tot)) : 0.0f;
    const uint64_t row_idx = static_cast<uint64_t>(tok) * 16u + q_head;
    const uint64_t g_row   = row_idx * 512u + 256u;
    const uint64_t o_row   = row_idx * 256u;
    const uint64_t sc_row  = row_idx * 2u;

    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        if (grp == 1) {
            __builtin_amdgcn_sched_barrier(0);
#if defined(__GFX12__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float4 lo4 = smem.acc_ep.lo[k][tid];
                const float4 hi4 = smem.acc_ep.hi[k][tid];
                acc[8 + k] = w92_v8f{lo4.x, lo4.y, lo4.z, lo4.w, hi4.x, hi4.y, hi4.z, hi4.w};
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        const uint32_t d0 = static_cast<uint32_t>(grp) * 128u;
        const int base = grp * 8;

        #pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
            const uint32_t d_sub = d0 + static_cast<uint32_t>(16 * pr) + 8u * h;
            uint4 gw = make_uint4(0u, 0u, 0u, 0u);
            if (valid_row) {
                gw = *reinterpret_cast<const uint4*>(qg_bf16 + g_row + d_sub);
            }
            __builtin_amdgcn_sched_barrier(0);
            w92_v8f& a = acc[base + pr];
            float x0, x1;
            w92_gate_pair(a[0], a[1], inv_l, gw.x, x0, x1); a[0] = x0; a[1] = x1;
            __builtin_amdgcn_sched_barrier(0);
            w92_gate_pair(a[2], a[3], inv_l, gw.y, x0, x1); a[2] = x0; a[3] = x1;
            __builtin_amdgcn_sched_barrier(0);
            w92_gate_pair(a[4], a[5], inv_l, gw.z, x0, x1); a[4] = x0; a[5] = x1;
            __builtin_amdgcn_sched_barrier(0);
            w92_gate_pair(a[6], a[7], inv_l, gw.w, x0, x1); a[6] = x0; a[7] = x1;
            __builtin_amdgcn_sched_barrier(0);
        }

        // Stages 1, 2, 4: local within acc[base + pr][0..7].
        #pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
            #pragma unroll
            for (int st = 1; st <= 4; st <<= 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((j & st) == 0) {
                        const float x0 = acc[base + pr][j], x1 = acc[base + pr][j + st];
                        acc[base + pr][j]      = x0 + x1;
                        acc[base + pr][j + st] = x0 - x1;
                    }
                }
            }
        }
        // Stage 8: cross-half butterfly between h=0 and h=1.
        {
            const uint32_t sm = h ? 0x80000000u : 0u;
            #pragma unroll
            for (int pr = 0; pr < 8; ++pr) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float o = w92_dpp_xor16_f(acc[base + pr][k]);
                    acc[base + pr][k] =
                        __uint_as_float(__float_as_uint(acc[base + pr][k]) ^ sm) + o;
                }
            }
        }
        // Stage 16: local across pr=(0,1), (2,3), (4,5), (6,7).
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const float a0 = acc[base + p][k], a1 = acc[base + p + 1][k];
                acc[base + p][k] = a0 + a1; acc[base + p + 1][k] = a0 - a1;
            }
        }
        // Stage 32: local across pr=(0,2), (1,3), (4,6), (5,7).
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int p = 0; p < 8; p += 4) {
                const float a0 = acc[base + p + 0][k], a2 = acc[base + p + 2][k];
                acc[base + p + 0][k] = a0 + a2; acc[base + p + 2][k] = a0 - a2;
                const float a1 = acc[base + p + 1][k], a3 = acc[base + p + 3][k];
                acc[base + p + 1][k] = a1 + a3; acc[base + p + 3][k] = a1 - a3;
            }
        }
        // Stage 64: local across pr=(0,4), (1,5), (2,6), (3,7).
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float a0 = acc[base + p][k], a4 = acc[base + p + 4][k];
                acc[base + p][k] = a0 + a4; acc[base + p + 4][k] = a0 - a4;
            }
        }

        float m = 0.0f;
        #pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(acc[base + pr][k]));
        }
        m = fmaxf(m, w92_dpp_xor16_f(m));

        const float amax_s = fmaxf(m, 1e-12f);
        const float inv    = 127.0f / amax_s;
        const float sc     = amax_s / 127.0f;

        if (valid_row) {
            if (h == 0u) out_scales[sc_row + static_cast<uint64_t>(grp)] = sc;
            #pragma unroll
            for (int pr = 0; pr < 8; ++pr) {
                const uint32_t d_sub = d0 + static_cast<uint32_t>(16 * pr) + 8u * h;
                const uint32_t p0 = w92_pack_i8x4(
                    acc[base + pr][0], acc[base + pr][1], acc[base + pr][2], acc[base + pr][3], inv);
                const uint32_t p1 = w92_pack_i8x4(
                    acc[base + pr][4], acc[base + pr][5], acc[base + pr][6], acc[base + pr][7], inv);
                int8_t* qp = out_i8 + o_row + d_sub;
                *reinterpret_cast<uint2*>(qp) = make_uint2(p0, p1);
            }
        }
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Kernel 1: `ferrite_w92_usel_build_g16`
// Grid: [ceil(T / 16), 1, 1], Block: 256 (`__launch_bounds__(256, 1)`).
// Builds union table `(utab, usig, ucnt, fb, prow)` for G=16 query rows
// (`W=512`, `upitch=8224`, `kUselCap=6144`).
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 1)
void ferrite_w92_usel_build_g16(
    const int32_t* __restrict__ selected_pages, // [T, 512]
    const uint32_t* __restrict__ num_sel_pages, // [T]
    const uint32_t* __restrict__ positions,     // [T]
    int32_t* __restrict__ utab,                 // [tiles, upitch]
    uint16_t* __restrict__ usig,                // [tiles, upitch]
    int32_t* __restrict__ ucnt,                 // [tiles]
    int32_t* __restrict__ fb,                   // [tiles]
    uint32_t* __restrict__ prow,                // [T]
    uint32_t t_total,
    uint32_t upitch,
    int32_t lim
) {
    constexpr int NT  = kW92UselThreads;
    constexpr int NW  = NT / 32;
    constexpr int G   = kW92UselG;
    constexpr int S   = kW92UselSlots;
    constexpr int TPR = NT / G;                 // 16 threads per row
    constexpr int CH  = kW92UselW / TPR;        // 32 entries per thread

    __shared__ int32_t  s_key[S];               // 32,768 B: page id (-1 empty)
    __shared__ uint32_t s_sig[S / 2];           // 16,384 B: 16-bit row mask, then rank
    __shared__ uint16_t s_bp[NT * G];           //  8,192 B: counts -> in-place prefix
    __shared__ uint16_t s_tot[G * G];           //    512 B: bucket totals
    __shared__ uint16_t s_base[G * G];          //    512 B: bucket prefix bases
    __shared__ uint32_t s_nsel[G];
    __shared__ uint32_t s_max_pg[G];
    __shared__ uint32_t s_last[G];
    __shared__ int32_t  s_part[G];
    __shared__ uint32_t s_wt[NW];
    __shared__ uint32_t s_n;
    __shared__ volatile uint32_t s_over;
    __shared__ uint32_t s_hid;
    __shared__ int32_t  s_end;

    const uint32_t t    = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t wave = t >> 5u;
    const uint32_t g    = blockIdx.x;
    const uint32_t r0   = g * static_cast<uint32_t>(G);
    const uint32_t r    = t >> 4u;              // 0..15 (since TPR = 16)
    const uint32_t sub  = t & 15u;              // 0..15
    const uint32_t j0   = sub * static_cast<uint32_t>(CH);

    int32_t*  ut = utab + static_cast<uint64_t>(g) * upitch;
    uint16_t* us = usig + static_cast<uint64_t>(g) * upitch;
    uint16_t* const sig16 = reinterpret_cast<uint16_t*>(s_sig);

    // ---- 0: clear hash table, counts, and per-row metadata.
    for (uint32_t i = t; i < static_cast<uint32_t>(S); i += static_cast<uint32_t>(NT)) {
        s_key[i] = -1;
    }
    for (uint32_t i = t; i < static_cast<uint32_t>(S / 2); i += static_cast<uint32_t>(NT)) {
        s_sig[i] = 0u;
    }
    #pragma unroll 1
    for (int b = 0; b < G; ++b) {
        s_bp[t * static_cast<uint32_t>(G) + static_cast<uint32_t>(b)] = 0u;
    }
    s_tot[t] = 0u;
    if (t == 0u) {
        s_n    = 0u;
        s_over = 0u;
        s_hid  = 0u;
        s_end  = 0;
    }
    if (t < static_cast<uint32_t>(G)) {
        const bool valid = (r0 + t < t_total);
        const uint32_t raw_n  = valid ? num_sel_pages[r0 + t] : 0u;
        const uint32_t n      = (raw_n < static_cast<uint32_t>(kW92UselW))
                              ? raw_n : static_cast<uint32_t>(kW92UselW);
        const uint32_t pos    = valid ? positions[r0 + t] : 0u;
        const uint32_t max_pg = valid ? (pos >> 2u) : 0u;
        const uint32_t keys   = valid ? ((pos & 3u) + 1u) : 4u;
        s_nsel[t]   = n;
        s_max_pg[t] = max_pg;
        s_last[t]   = keys;
        s_part[t]   = -1;
    }
    w92_lds_barrier();

    auto slot_of = [&](int32_t page) -> uint32_t {
        uint32_t h = ((static_cast<uint32_t>(page) * 0x9E3779B1u) >> 12u) & static_cast<uint32_t>(S - 1);
        while (s_key[h] != page) {
            h = (h + 1u) & static_cast<uint32_t>(S - 1);
        }
        return h;
    };

    // ---- 1: insert live causal pages into LDS hash table.
    const uint32_t nrow     = s_nsel[r];
    const uint32_t max_pg_r = s_max_pg[r];
    const uint32_t keys_r   = s_last[r];
    const uint32_t row_idx  = (r0 + r < t_total) ? (r0 + r) : 0u;
    const int32_t* brow     = selected_pages + static_cast<uint64_t>(row_idx) * static_cast<uint32_t>(kW92UselW);

    #pragma unroll 1
    for (int i = 0; i < CH; ++i) {
        const uint32_t j = j0 + static_cast<uint32_t>(i);
        if (j >= nrow || s_over != 0u) break;
        const int32_t page = brow[j];
        if (page < 0) continue;
        if (static_cast<uint32_t>(page) > max_pg_r) continue;
        if (static_cast<uint32_t>(page) > kW92UselPageMask) {
            s_over = 1u;
            break;
        }
        if (static_cast<uint32_t>(page) == max_pg_r && keys_r < 4u) {
            s_part[r] = page;
        }
        uint32_t h = ((static_cast<uint32_t>(page) * 0x9E3779B1u) >> 12u) & static_cast<uint32_t>(S - 1);
        uint32_t probes = 0u;
        for (;;) {
            const int32_t old = atomicCAS(s_key + h, -1, page);
            if (old == -1) {
                if (atomicAdd(&s_n, 1u) >= static_cast<uint32_t>(kW92UselCap)) {
                    s_over = 1u;
                }
                break;
            }
            if (old == page) break;
            h = (h + 1u) & static_cast<uint32_t>(S - 1);
            if (++probes >= static_cast<uint32_t>(S)) {
                s_over = 1u;
                break;
            }
        }
        if (s_over != 0u) break;
        atomicOr(s_sig + (h >> 1u), (1u << r) << (16u * (h & 1u)));
    }
    w92_lds_barrier();
    if (s_over != 0u) {
        if (t == 0u) {
            ucnt[g] = 0;
            fb[g]   = 1;
        }
        return;
    }

    // ---- 2: count first appearances by (first_row = r, last_row = b).
    uint32_t first = 0u;
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) {
        const uint32_t j = j0 + static_cast<uint32_t>(i);
        if (j >= nrow) break;
        const int32_t page = brow[j];
        if (page < 0 || static_cast<uint32_t>(page) > max_pg_r) continue;
        const uint32_t sig = sig16[slot_of(page)];
        if ((sig & (0u - sig)) != (1u << r)) continue;
        first |= (1u << static_cast<uint32_t>(i));
        const uint32_t b = static_cast<uint32_t>(31 - __builtin_clz(sig));
        s_bp[t * static_cast<uint32_t>(G) + b] += 1u;
    }

    // In-place 16-lane DPP prefix over sub=0..15 (half-wave) for each bucket b.
    #pragma unroll 1
    for (int b = 0; b < G; ++b) {
        const uint32_t idx = t * static_cast<uint32_t>(G) + static_cast<uint32_t>(b);
        const uint32_t cnt = static_cast<uint32_t>(s_bp[idx]);
        uint32_t x = cnt;
        x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
        x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
        x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
        x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
        s_bp[idx] = static_cast<uint16_t>(x - cnt);
        if (sub == 15u) {
            s_tot[r * static_cast<uint32_t>(G) + static_cast<uint32_t>(b)] = static_cast<uint16_t>(x);
        }
    }
    w92_lds_barrier();

    // Prefix across all G * G = 256 buckets (1 bucket per thread).
    const uint32_t tot  = static_cast<uint32_t>(s_tot[t]);
    const uint32_t incl = w92_wave_prefix_u32(tot, lane);
    if (lane == 31u) s_wt[wave] = incl;
    w92_lds_barrier();
    uint32_t base  = incl - tot;
    uint32_t total = 0u;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        const uint32_t c = s_wt[w];
        if (static_cast<uint32_t>(w) < wave) base += c;
        total += c;
    }
    s_base[t] = static_cast<uint16_t>(base);
    w92_lds_barrier();

    // Emit union entries `(utab, usig)` and record `rank` back into `sig16[h]`.
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) {
        if (!((first >> static_cast<uint32_t>(i)) & 1u)) continue;
        const int32_t  page = brow[j0 + static_cast<uint32_t>(i)];
        const uint32_t h    = slot_of(page);
        const uint32_t sig  = sig16[h];
        const uint32_t b    = static_cast<uint32_t>(31 - __builtin_clz(sig));
        const uint32_t bp_i = t * static_cast<uint32_t>(G) + b;
        const uint32_t rank = static_cast<uint32_t>(s_base[r * static_cast<uint32_t>(G) + b])
                            + static_cast<uint32_t>(s_bp[bp_i]);
        s_bp[bp_i] += 1u;

        uint32_t seen = 0u;
        for (uint32_t l = sig; l != 0u; l &= l - 1u) {
            const uint32_t o = static_cast<uint32_t>(__builtin_ctz(l));
            const uint32_t k = (s_part[o] == page) ? s_last[o] : 4u;
            if (k > seen) seen = k;
        }
        const int32_t ent = static_cast<int32_t>(
            static_cast<uint32_t>(page) | ((4u - seen) << kW92UselPageBits));
        ut[rank] = ent;
        us[rank] = static_cast<uint16_t>(sig);
        sig16[h] = static_cast<uint16_t>(rank);
        if (rank + 1u == total) s_end = ent;
        if (seen < 4u) s_hid = 1u;
    }
    w92_lds_barrier();

    if (t == 0u) {
        uint32_t sum = 0u;
        for (int i = 0; i < G; ++i) sum += s_nsel[i];
        const bool thin = (lim < kW92UselNoLimit) &&
            (static_cast<uint64_t>(total) * kW92UselShareNum >
             static_cast<uint64_t>(sum) * kW92UselShareDen);
        ucnt[g] = static_cast<int32_t>(total | (s_hid ? kW92UselHidden : 0u));
        fb[g]   = (static_cast<int32_t>(total) > lim || thin) ? 1 : 0;
    }

    // ---- 3: pad `kUselPad` entries behind the union and store per-row `prow`.
    if (t < static_cast<uint32_t>(kW92UselPad) && total > 0u) {
        ut[total + t] = s_end;
        us[total + t] = 0u;
    }
    if (t < static_cast<uint32_t>(G) && r0 + t < t_total) {
        uint32_t pr = 0xffffu | (4u << 16u);
        if (s_part[t] >= 0) {
            pr = static_cast<uint32_t>(sig16[slot_of(s_part[t])]) | (s_last[t] << 16u);
        }
        prow[r0 + t] = pr;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: `ferrite_w92_attn_usel_gqa8_i8`
// Grid: [2, ceil(T / 16), 1], Block: 256 (`__launch_bounds__(256, 2)`).
// 8 Wave32s cooperatively stage 16 union keys (`sK[16][264]` + `sV[256][24]`,
// 20,864 B LDS), each wave computes BQ=2 tokens = 16 WMMA rows on 1 KV head.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w92_attn_usel_gqa8_i8(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [max_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [max_pages, 2, 4] f32
    const int32_t* __restrict__ utab,              // [tiles, upitch] i32
    const uint16_t* __restrict__ usig,             // [tiles, upitch] u16
    const int32_t* __restrict__ ucnt,              // [tiles] i32
    const int32_t* __restrict__ fb,                // [tiles] i32
    const uint32_t* __restrict__ prow,             // [T] u32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total,
    uint32_t upitch
) {
    const uint32_t kv_head = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t g       = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (__builtin_amdgcn_readfirstlane(fb[g]) != 0) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c    = lane & 15u;
    const uint32_t h    = lane >> 4u;

    const uint32_t bit0 = wave * 2u;
    const uint32_t bit1 = bit0 + 1u;
    const uint32_t r0   = g * 16u + bit0;
    const uint32_t r1   = r0 + 1u;
    const bool     has0 = (r0 < t_total);
    const bool     has1 = (r1 < t_total);

    const uint32_t qi        = c >> 3u;
    const uint32_t hi        = c & 7u;
    const uint32_t q_head    = kv_head * 8u + hi;
    const uint32_t tok       = (qi == 0u) ? r0 : r1;
    const bool     valid_row = (qi == 0u) ? has0 : has1;

    // Stream Q fragments from L0/L1-hot `q_bf16` on active tiles (0 persistent
    // Q VGPRs -> <=184 VGPRs, 0 spills, 2 WGs/CU = 16 waves/CU).
    const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(valid_row ? tok : 0u) * 16u + q_head) * 256u;

    w92_v8f acc[16];
    const w92_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    __shared__ W92UselGqa8Smem smem;

    const uint32_t uc     = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(ucnt[g]));
    const uint32_t np     = uc & (kW92UselHidden - 1u);
    const uint32_t ntiles = (np + 3u) >> 2u;

    if (ntiles > 0u) {

        const uint32_t pr0  = has0 ? __builtin_amdgcn_readfirstlane(static_cast<int>(prow[r0]))
                                   : (0xffffu | (4u << 16u));
        const uint32_t pr1  = has1 ? __builtin_amdgcn_readfirstlane(static_cast<int>(prow[r1]))
                                   : (0xffffu | (4u << 16u));
        const uint32_t pu0  = pr0 & 0xffffu;
        const uint32_t pcm0 = (1u << (pr0 >> 16u)) - 1u;
        const uint32_t pu1  = pr1 & 0xffffu;
        const uint32_t pcm1 = (1u << (pr1 >> 16u)) - 1u;

        const int32_t*  bt = utab + static_cast<uint64_t>(g) * upitch;
        const uint16_t* sg = usig + static_cast<uint64_t>(g) * upitch;
        const float mul = attn_scale * kW92Log2E;

        // Cooperative staging coordinates (fixed across tiles):
        const uint32_t k_key   = tid >> 4u;             // 0..15 (2 keys/wave)
        const uint32_t k_ch    = tid & 15u;             // 0..15 (dim = k_ch * 16)
        const uint32_t k_pgi   = k_key >> 2u;           // 0..3
        const uint32_t k_slot  = k_key & 3u;            // 0..3

        const uint32_t tr_grp  = tid >> 3u;             // 0..31
        const uint32_t vj      = tid & 7u;              // 0..7
        const uint32_t v_kg    = tr_grp & 1u;           // 0..1 (keys 0..7 or 8..15)
        const uint32_t v_dc    = tr_grp >> 1u;          // 0..15 (dim = v_dc * 16)
        const uint32_t v_key   = v_kg * 8u + vj;        // 0..15
        const uint32_t v_pgi   = v_key >> 2u;           // 0..3
        const uint32_t v_slot  = v_key & 3u;            // 0..3

        #pragma unroll 1
        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
            const uint32_t p_base = ti * 4u;
            const uint4 ent4 = *reinterpret_cast<const uint4*>(bt + p_base);

            auto pick_ent = [&](uint32_t pgi) -> uint32_t {
                return (pgi == 0u) ? ent4.x : (pgi == 1u) ? ent4.y : (pgi == 2u) ? ent4.z : ent4.w;
            };

            // Stage K[16][264] f16 (16 int8s -> 16 f16s per thread).
            const uint32_t k_ent    = pick_ent(k_pgi);
            const uint32_t k_unseen = k_ent >> kW92UselPageBits;
            const uint32_t k_pg     = k_ent & kW92UselPageMask;
            const bool     k_seen   = (k_slot + k_unseen) < 4u;
            w92_v8hf kf0 = {0, 0, 0, 0, 0, 0, 0, 0};
            w92_v8hf kf1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k_seen) {
                const uint64_t k_off =
                    ((static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + k_slot) * 256u + k_ch * 16u;
                const uint4 kraw = *reinterpret_cast<const uint4*>(k_pages + k_off);
                kf0 = w92_i8x8_to_v8hf(make_uint2(kraw.x, kraw.y));
                kf1 = w92_i8x8_to_v8hf(make_uint2(kraw.z, kraw.w));
            }
            *reinterpret_cast<w92_v8hf*>(&smem.kv.sK[k_key][k_ch * 16u + 0u]) = kf0;
            *reinterpret_cast<w92_v8hf*>(&smem.kv.sK[k_key][k_ch * 16u + 8u]) = kf1;
            __builtin_amdgcn_sched_barrier(0);

            // Stage V[256][24] f16 via 1 global_load_tr_b128 per thread.
            const uint32_t v_ent  = pick_ent(v_pgi);
            const uint32_t v_pg   = v_ent & kW92UselPageMask;
            const uint64_t v_off  =
                ((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + v_slot) * 256u + v_dc * 16u;
            const w92_v8s vtr = w92_load_tr_b128(v_pages + v_off);
            w92_v8hf vf_even, vf_odd;
            w92_unpack_vtr_i8(vtr, vf_even, vf_odd);
            {
                const uint32_t e0 = v_kg ? ent4.z : ent4.x;
                const uint32_t e1 = v_kg ? ent4.w : ent4.y;
                const uint32_t u0 = e0 >> kW92UselPageBits;
                const uint32_t u1 = e1 >> kW92UselPageBits;
                const uint32_t m0 = (u0 < 3u) ? 0xFFFFFFFFu : 0x0000FFFFu;
                const uint32_t m1 = (u0 == 0u) ? 0xFFFFFFFFu : ((u0 == 1u) ? 0x0000FFFFu : 0u);
                const uint32_t m2 = (u1 < 3u) ? 0xFFFFFFFFu : 0x0000FFFFu;
                const uint32_t m3 = (u1 == 0u) ? 0xFFFFFFFFu : ((u1 == 1u) ? 0x0000FFFFu : 0u);
                uint4 ve = __builtin_bit_cast(uint4, vf_even);
                uint4 vo = __builtin_bit_cast(uint4, vf_odd);
                ve.x &= m0; ve.y &= m1; ve.z &= m2; ve.w &= m3;
                vo.x &= m0; vo.y &= m1; vo.z &= m2; vo.w &= m3;
                *reinterpret_cast<uint4*>(&smem.kv.sV[v_dc * 16u + vj * 2u + 0u][v_kg * 8u]) = ve;
                *reinterpret_cast<uint4*>(&smem.kv.sV[v_dc * 16u + vj * 2u + 1u][v_kg * 8u]) = vo;
            }

            // Stage K/V slot scales (threads 0..15).
            if (tid < 16u) {
                const uint32_t s_ent    = pick_ent(tid >> 2u);
                const uint32_t s_unseen = s_ent >> kW92UselPageBits;
                const uint32_t s_pg     = s_ent & kW92UselPageMask;
                const uint32_t s_slot   = tid & 3u;
                const bool     s_seen   = (s_slot + s_unseen) < 4u;
                float ks = 0.0f, vs = 0.0f;
                if (s_seen) {
                    const uint64_t sc_off = (static_cast<uint64_t>(s_pg) * 2u + kv_head) * 4u + s_slot;
                    ks = k_scales[sc_off] * mul;
                    vs = v_scales[sc_off] * kW92VBoost;
                }
                smem.kv.s_kscale[tid] = ks;
                smem.kv.s_vscale[tid] = vs;
            }

            w92_lds_barrier();

            // Build per-query 16-bit mask `m16` from `usig` + `prow`.
            const uint2 s2  = *reinterpret_cast<const uint2*>(sg + p_base);
            const uint32_t sg0 = s2.x & 0xFFFFu;
            const uint32_t sg1 = s2.x >> 16u;
            const uint32_t sg2 = s2.y & 0xFFFFu;
            const uint32_t sg3 = s2.y >> 16u;

            uint32_t m0 = 0u;
            if (has0) {
                if ((sg0 >> bit0) & 1u) m0 |= ((p_base + 0u == pu0) ? pcm0 : 0xFu) << 0u;
                if ((sg1 >> bit0) & 1u) m0 |= ((p_base + 1u == pu0) ? pcm0 : 0xFu) << 4u;
                if ((sg2 >> bit0) & 1u) m0 |= ((p_base + 2u == pu0) ? pcm0 : 0xFu) << 8u;
                if ((sg3 >> bit0) & 1u) m0 |= ((p_base + 3u == pu0) ? pcm0 : 0xFu) << 12u;
            }
            uint32_t m1 = 0u;
            if (has1) {
                if ((sg0 >> bit1) & 1u) m1 |= ((p_base + 0u == pu1) ? pcm1 : 0xFu) << 0u;
                if ((sg1 >> bit1) & 1u) m1 |= ((p_base + 1u == pu1) ? pcm1 : 0xFu) << 4u;
                if ((sg2 >> bit1) & 1u) m1 |= ((p_base + 2u == pu1) ? pcm1 : 0xFu) << 8u;
                if ((sg3 >> bit1) & 1u) m1 |= ((p_base + 3u == pu1) ? pcm1 : 0xFu) << 12u;
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;

            if (w92_wave_any(my_mask != 0u)) {
                // Q @ K^T: stream Q from L0/L1-hot q_bf16 and K from sK[16][264].
                w92_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint16_t* krow = &smem.kv.sK[c][8u * h];
                #pragma unroll
                for (int gk = 0; gk < 16; ++gk) {
                    const uint4 w = *reinterpret_cast<const uint4*>(krow + 16u * static_cast<uint32_t>(gk));
                    const w92_v8hf kb = w92_mk_v8hf(make_uint2(w.x, w.y), make_uint2(w.z, w.w));
                    uint4 qu = make_uint4(0u, 0u, 0u, 0u);
                    if (valid_row) {
                        qu = *reinterpret_cast<const uint4*>(qp + static_cast<uint32_t>(16 * gk) + 8u * h);
                    }
                    const w92_v8hf qf_g = w92_mk_v8hf(
                        make_uint2(w92_from_bf16w(qu.x), w92_from_bf16w(qu.y)),
                        make_uint2(w92_from_bf16w(qu.z), w92_from_bf16w(qu.w)));
                    __builtin_amdgcn_sched_barrier(0);
                    s = w92_wmma_f16(kb, qf_g, s);
                    __builtin_amdgcn_sched_barrier(0);
                }

                // Online softmax + P*V_scale packing.
                const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
                float sc[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool ok = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
                    const float kse = smem.kv.s_kscale[8u * h + static_cast<uint32_t>(e)];
                    sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
                }

                float smax = sc[0];
                #pragma unroll
                for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

                if (w92_wave_any(smax > m_ref)) {
                    const float rmax  = fmaxf(smax, w92_dpp_xor16_f(smax));
                    const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                    const float alpha = w92_ex2(m_ref - mnew);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                    }
                    l_i *= alpha;
                    m_ref = mnew;
                }

                uint32_t pw[4];
                float lsum = 0.0f;
                #pragma unroll
                for (int ep = 0; ep < 4; ++ep) {
                    const int e0 = 2 * ep + 0;
                    const int e1 = 2 * ep + 1;
                    const bool ok0  = ((half_mask >> static_cast<uint32_t>(e0)) & 1u) != 0u;
                    const bool ok1  = ((half_mask >> static_cast<uint32_t>(e1)) & 1u) != 0u;
                    const float p0  = ok0 ? w92_ex2(sc[e0] - m_ref) : 0.0f;
                    const float p1  = ok1 ? w92_ex2(sc[e1] - m_ref) : 0.0f;
                    const float vs0 = smem.kv.s_vscale[8u * h + static_cast<uint32_t>(e0)];
                    const float vs1 = smem.kv.s_vscale[8u * h + static_cast<uint32_t>(e1)];
                    lsum += p0 + p1;
                    pw[ep] = w92_pk_f16(ok0 ? (p0 * vs0) : 0.0f, ok1 ? (p1 * vs1) : 0.0f);
                    __builtin_amdgcn_sched_barrier(0);
                }
                l_i += lsum;

                const w92_v8hf pf = w92_mk_v8hf(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

                // P @ V from sV[256][24].
                const uint16_t* vbase = &smem.kv.sV[c][8u * h];
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const uint4 w = *reinterpret_cast<const uint4*>(
                        vbase + static_cast<uint32_t>(dt) * 16u * 24u);
                    const w92_v8hf vb = w92_mk_v8hf(make_uint2(w.x, w.y), make_uint2(w.z, w.w));
                    __builtin_amdgcn_sched_barrier(0);
                    acc[dt] = w92_wmma_f16(vb, pf, acc[dt]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }

            w92_lds_barrier();
        }
    }

    w92_usel_epilogue_seq(qg_bf16, out_i8, out_scales, smem, acc, l_i, tid, tok, q_head, valid_row, h);
}

// ----------------------------------------------------------------------------
// Kernel 3: `ferrite_w92_attn_usel_fallback_pair_i8`
// Grid: [2, ceil(T / 2), 1], Block: 32 (`__launch_bounds__(32)`).
// Guarded exact BQ=2 pair-WMMA fallback matching `ferrite_w81_attn_qsa_pair_i8`
// verbatim, returning immediately when `fb[pair_idx / 8] == 0`.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void ferrite_w92_attn_usel_fallback_pair_i8(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [max_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [max_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [max_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    const int32_t* __restrict__ fb,                // [tiles] i32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total                               // total query tokens T
) {
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (__builtin_amdgcn_readfirstlane(fb[tok_group >> 3u]) == 0) return;

    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t c       = lane & 15u;
    const uint32_t h       = lane >> 4u;
    const uint32_t kv_head = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t r0      = tok_group * 2u;
    const uint32_t r1      = r0 + 1u;
    if (r0 >= t_total) return;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0       = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1       = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;
    const uint32_t hi        = c & 7u;
    const uint32_t q_head    = kv_head * 8u + hi;
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    w92_v8hf qf[16];
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            qf[t] = w92_mk_v8hf(
                make_uint2(w92_from_bf16w(u.x), w92_from_bf16w(u.y)),
                make_uint2(w92_from_bf16w(u.z), w92_from_bf16w(u.w)));
        }
    }

    w92_v8f acc[16];
    const w92_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kW92Log2E;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (static_cast<int>(lane) < n0) ? bt0[lane] : -1;
        int w1 = (static_cast<int>(lane) < n1) ? bt1[lane] : -2;
        while (i0 < n0 || i1 < n1) {
            if (i0 - base0 >= 16 && i0 < n0) {
                base0 = i0;
                w0 = (base0 + static_cast<int>(lane) < n0) ? bt0[base0 + static_cast<int>(lane)] : -1;
            }
            if (i1 - base1 >= 16 && i1 < n1) {
                base1 = i1;
                w1 = (base1 + static_cast<int>(lane) < n1) ? bt1[base1 + static_cast<int>(lane)] : -2;
            }
            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < n0 && i1 < n1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < n1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < n0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < n0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < n1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            w92_pair_step_16keys(
                k_pages, k_scales, v_pages, v_scales, kv_head,
                blk_id, my_mask, mul,
                qf, acc, m_ref, l_i, c, h
            );
        }
    }

    w92_pair_epilogue_interleaved(qg_bf16, out_i8, out_scales, acc, l_i, tok, q_head, valid_row, h);
}

// ============================================================================
// Wave 97 — Dynamic Paged Shared-Pool Union-Tiled Sparse QSA Prefill Kernels
//
// Translates logical page IDs in `utab` / `selected_pages` through
// `page_table[slot, logical_pg]` into physical KV pool pages while preserving
// exact logical causal masking (`usig`, `prow`, `w92_page_mask4`).
// ============================================================================
namespace {

__device__ __forceinline__ void w92_pair_step_16keys_paged(
    const int8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const int8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const uint32_t* __restrict__ pt,
    uint32_t pt_stride,
    uint32_t kv_head,
    const int32_t (&blk_id)[4],
    uint32_t my_mask,
    float mul,
    const w92_v8hf (&qf)[16],
    w92_v8f (&acc)[16],
    float& m_ref, float& l_i,
    uint32_t c, uint32_t h
) {
    uint32_t safe_blk[4];
    uint32_t valid_blks = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t bid = __builtin_amdgcn_readfirstlane(blk_id[b]);
        const bool ok_log = (bid >= 0) && (static_cast<uint32_t>(bid) < pt_stride);
        const uint32_t phys = ok_log
            ? __builtin_amdgcn_readfirstlane(pt[static_cast<uint32_t>(bid)])
            : 0xFFFFFFFFu;
        const bool ok = (phys != 0xFFFFFFFFu);
        safe_blk[b] = ok ? phys : 0u;
        if (ok) valid_blks |= (0xFu << (4 * b));
    }
    my_mask &= valid_blks;

    const uint32_t k_pg = safe_blk[c >> 2u];
    const uint64_t k_slot = (static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + (c & 3u);
    const int8_t* kptr = k_pages + k_slot * 256u;

    const int ks_bits = static_cast<int>(__float_as_uint(k_scales[k_slot]));
    const int vs_bits = static_cast<int>(__float_as_uint(v_scales[k_slot]));
    float ks_s[16], vs_s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ks_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(ks_bits, i)));
        vs_s[i] = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readlane(vs_bits, i)));
    }

    w92_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 k_pre0 = *reinterpret_cast<const uint2*>(kptr + 8u * h);
    uint2 k_pre1 = *reinterpret_cast<const uint2*>(kptr + 16u + 8u * h);
    #pragma unroll
    for (int g = 0; g < 16; g += 2) {
        uint2 k_nxt0 = make_uint2(0u, 0u);
        uint2 k_nxt1 = make_uint2(0u, 0u);
        if (g + 2 < 16) {
            k_nxt0 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 2)) + 8u * h);
            k_nxt1 = *reinterpret_cast<const uint2*>(kptr + static_cast<uint32_t>(16 * (g + 3)) + 8u * h);
        }
        const w92_v8hf kb0 = w92_i8x8_to_v8hf(k_pre0);
        const w92_v8hf kb1 = w92_i8x8_to_v8hf(k_pre1);
        __builtin_amdgcn_sched_barrier(0);
        s = w92_wmma_f16(kb0, qf[g + 0], s);
        s = w92_wmma_f16(kb1, qf[g + 1], s);
        if (g + 2 < 16) {
            k_pre0 = k_nxt0;
            k_pre1 = k_nxt1;
        }
    }

    const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
    float sc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float kse = ((h == 0u) ? ks_s[e] : ks_s[8 + e]) * mul;
        sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
    }

    float smax = sc[0];
    #pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

    if (w92_wave_any(smax > m_ref)) {
        const float rmax  = fmaxf(smax, w92_dpp_xor16_f(smax));
        const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = w92_ex2(m_ref - mnew);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        }
        l_i *= alpha;
        m_ref = mnew;
    }

    float pv[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const bool ok   = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
        const float p   = ok ? w92_ex2(sc[e] - m_ref) : 0.0f;
        const float vse = ((h == 0u) ? vs_s[e] : vs_s[8 + e]) * kW92VBoost;
        lsum += p;
        pv[e] = ok ? (p * vse) : 0.0f;
    }
    l_i += lsum;

    const uint32_t pw0 = w92_pk_f16(pv[0], pv[1]);
    const uint32_t pw1 = w92_pk_f16(pv[2], pv[3]);
    const uint32_t pw2 = w92_pk_f16(pv[4], pv[5]);
    const uint32_t pw3 = w92_pk_f16(pv[6], pv[7]);
    const w92_v8hf pf = w92_mk_v8hf(make_uint2(pw0, pw1), make_uint2(pw2, pw3));

    const uint32_t v_key = 8u * h + (c & 7u);
    const uint32_t v_pg  = safe_blk[v_key >> 2u];
    const int8_t* vptr = v_pages
        + (((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + (v_key & 3u)) * 256u)
        + ((c & 8u) ? 16u : 0u);

    w92_v8s tr0 = w92_load_tr_b128(vptr);
    w92_v8s tr1 = w92_load_tr_b128(vptr + 32u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const w92_v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = w92_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
            else       tr0 = w92_load_tr_b128(vptr + 32u * static_cast<uint32_t>(p + 2));
        }
        w92_v8hf vf_even, vf_odd;
        w92_unpack_vtr_i8(tr_cur, vf_even, vf_odd);
        acc[2 * p + 0] = w92_wmma_f16(vf_even, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = w92_wmma_f16(vf_odd,  pf, acc[2 * p + 1]);
    }
}

} // namespace

// 6a: Paged 8-wave cooperative GQA-8 union-tiled sparse QSA prefill.
extern "C" __global__ __launch_bounds__(256, 4)
void ferrite_w97_attn_usel_gqa8_i8_paged(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [pool_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [pool_pages, 2, 4] f32
    const int32_t* __restrict__ utab,              // [tiles, upitch] i32
    const uint16_t* __restrict__ usig,             // [tiles, upitch] u16
    const int32_t* __restrict__ ucnt,              // [tiles] i32
    const int32_t* __restrict__ fb,                // [tiles] i32
    const uint32_t* __restrict__ prow,             // [T] u32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total,
    uint32_t upitch,
    const uint32_t* __restrict__ page_table,       // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,      // slot map in ctrl->flags
    uint32_t pt_stride
) {
    const uint32_t kv_head = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t g       = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (__builtin_amdgcn_readfirstlane(fb[g]) != 0) return;

    const uint32_t slot_id = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, 0u));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot_id) * pt_stride;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t c    = lane & 15u;
    const uint32_t h    = lane >> 4u;

    const uint32_t bit0 = wave * 2u;
    const uint32_t bit1 = bit0 + 1u;
    const uint32_t r0   = g * 16u + bit0;
    const uint32_t r1   = r0 + 1u;
    const bool     has0 = (r0 < t_total);
    const bool     has1 = (r1 < t_total);

    const uint32_t qi        = c >> 3u;
    const uint32_t hi        = c & 7u;
    const uint32_t q_head    = kv_head * 8u + hi;
    const uint32_t tok       = (qi == 0u) ? r0 : r1;
    const bool     valid_row = (qi == 0u) ? has0 : has1;

    const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(valid_row ? tok : 0u) * 16u + q_head) * 256u;

    w92_v8f acc[16];
    const w92_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    __shared__ W92UselGqa8Smem smem;

    const uint32_t uc     = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(ucnt[g]));
    const uint32_t np     = uc & (kW92UselHidden - 1u);
    const uint32_t ntiles = (np + 3u) >> 2u;

    if (ntiles > 0u) {
        const uint32_t pr0  = has0 ? __builtin_amdgcn_readfirstlane(static_cast<int>(prow[r0]))
                                   : (0xffffu | (4u << 16u));
        const uint32_t pr1  = has1 ? __builtin_amdgcn_readfirstlane(static_cast<int>(prow[r1]))
                                   : (0xffffu | (4u << 16u));
        const uint32_t pu0  = pr0 & 0xffffu;
        const uint32_t pcm0 = (1u << (pr0 >> 16u)) - 1u;
        const uint32_t pu1  = pr1 & 0xffffu;
        const uint32_t pcm1 = (1u << (pr1 >> 16u)) - 1u;

        const int32_t*  bt = utab + static_cast<uint64_t>(g) * upitch;
        const uint16_t* sg = usig + static_cast<uint64_t>(g) * upitch;
        const float mul = attn_scale * kW92Log2E;

        const uint32_t k_key   = tid >> 4u;
        const uint32_t k_ch    = tid & 15u;
        const uint32_t k_pgi   = k_key >> 2u;
        const uint32_t k_slot  = k_key & 3u;

        const uint32_t tr_grp  = tid >> 3u;
        const uint32_t vj      = tid & 7u;
        const uint32_t v_kg    = tr_grp & 1u;
        const uint32_t v_dc    = tr_grp >> 1u;
        const uint32_t v_key   = v_kg * 8u + vj;
        const uint32_t v_pgi   = v_key >> 2u;
        const uint32_t v_slot  = v_key & 3u;

        #pragma unroll 1
        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
            const uint32_t p_base = ti * 4u;
            const uint4 ent4 = *reinterpret_cast<const uint4*>(bt + p_base);

            const uint32_t lpg0 = __builtin_amdgcn_readfirstlane(ent4.x & kW92UselPageMask);
            const uint32_t lpg1 = __builtin_amdgcn_readfirstlane(ent4.y & kW92UselPageMask);
            const uint32_t lpg2 = __builtin_amdgcn_readfirstlane(ent4.z & kW92UselPageMask);
            const uint32_t lpg3 = __builtin_amdgcn_readfirstlane(ent4.w & kW92UselPageMask);

            const uint32_t raw0 = (lpg0 < pt_stride) ? __builtin_amdgcn_readfirstlane(pt[lpg0]) : 0xFFFFFFFFu;
            const uint32_t raw1 = (lpg1 < pt_stride) ? __builtin_amdgcn_readfirstlane(pt[lpg1]) : 0xFFFFFFFFu;
            const uint32_t raw2 = (lpg2 < pt_stride) ? __builtin_amdgcn_readfirstlane(pt[lpg2]) : 0xFFFFFFFFu;
            const uint32_t raw3 = (lpg3 < pt_stride) ? __builtin_amdgcn_readfirstlane(pt[lpg3]) : 0xFFFFFFFFu;

            const uint32_t phys0 = (raw0 != 0xFFFFFFFFu) ? raw0 : 0u;
            const uint32_t phys1 = (raw1 != 0xFFFFFFFFu) ? raw1 : 0u;
            const uint32_t phys2 = (raw2 != 0xFFFFFFFFu) ? raw2 : 0u;
            const uint32_t phys3 = (raw3 != 0xFFFFFFFFu) ? raw3 : 0u;

            const uint32_t valid_blks =
                ((raw0 != 0xFFFFFFFFu) ? 0x000Fu : 0u) |
                ((raw1 != 0xFFFFFFFFu) ? 0x00F0u : 0u) |
                ((raw2 != 0xFFFFFFFFu) ? 0x0F00u : 0u) |
                ((raw3 != 0xFFFFFFFFu) ? 0xF000u : 0u);

            auto pick_ent = [&](uint32_t pgi) -> uint32_t {
                return (pgi == 0u) ? ent4.x : (pgi == 1u) ? ent4.y : (pgi == 2u) ? ent4.z : ent4.w;
            };
            auto pick_phys = [&](uint32_t pgi) -> uint32_t {
                return (pgi == 0u) ? phys0 : (pgi == 1u) ? phys1 : (pgi == 2u) ? phys2 : phys3;
            };

            const uint32_t k_ent    = pick_ent(k_pgi);
            const uint32_t k_unseen = k_ent >> kW92UselPageBits;
            const uint32_t k_pg     = pick_phys(k_pgi);
            const bool     k_seen   = ((k_slot + k_unseen) < 4u) && (((valid_blks >> k_key) & 1u) != 0u);
            w92_v8hf kf0 = {0, 0, 0, 0, 0, 0, 0, 0};
            w92_v8hf kf1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k_seen) {
                const uint64_t k_off =
                    ((static_cast<uint64_t>(k_pg) * 2u + kv_head) * 4u + k_slot) * 256u + k_ch * 16u;
                const uint4 kraw = *reinterpret_cast<const uint4*>(k_pages + k_off);
                kf0 = w92_i8x8_to_v8hf(make_uint2(kraw.x, kraw.y));
                kf1 = w92_i8x8_to_v8hf(make_uint2(kraw.z, kraw.w));
            }
            *reinterpret_cast<w92_v8hf*>(&smem.kv.sK[k_key][k_ch * 16u + 0u]) = kf0;
            *reinterpret_cast<w92_v8hf*>(&smem.kv.sK[k_key][k_ch * 16u + 8u]) = kf1;
            __builtin_amdgcn_sched_barrier(0);

            const uint32_t v_pg  = pick_phys(v_pgi);
            const uint64_t v_off =
                ((static_cast<uint64_t>(v_pg) * 2u + kv_head) * 4u + v_slot) * 256u + v_dc * 16u;
            const w92_v8s vtr = w92_load_tr_b128(v_pages + v_off);
            w92_v8hf vf_even, vf_odd;
            w92_unpack_vtr_i8(vtr, vf_even, vf_odd);
            {
                const uint32_t e0 = v_kg ? ent4.z : ent4.x;
                const uint32_t e1 = v_kg ? ent4.w : ent4.y;
                const uint32_t u0 = e0 >> kW92UselPageBits;
                const uint32_t u1 = e1 >> kW92UselPageBits;
                const uint32_t m0 = (u0 < 3u) ? 0xFFFFFFFFu : 0x0000FFFFu;
                const uint32_t m1 = (u0 == 0u) ? 0xFFFFFFFFu : ((u0 == 1u) ? 0x0000FFFFu : 0u);
                const uint32_t m2 = (u1 < 3u) ? 0xFFFFFFFFu : 0x0000FFFFu;
                const uint32_t m3 = (u1 == 0u) ? 0xFFFFFFFFu : ((u1 == 1u) ? 0x0000FFFFu : 0u);
                uint4 ve = __builtin_bit_cast(uint4, vf_even);
                uint4 vo = __builtin_bit_cast(uint4, vf_odd);
                ve.x &= m0; ve.y &= m1; ve.z &= m2; ve.w &= m3;
                vo.x &= m0; vo.y &= m1; vo.z &= m2; vo.w &= m3;
                *reinterpret_cast<uint4*>(&smem.kv.sV[v_dc * 16u + vj * 2u + 0u][v_kg * 8u]) = ve;
                *reinterpret_cast<uint4*>(&smem.kv.sV[v_dc * 16u + vj * 2u + 1u][v_kg * 8u]) = vo;
            }

            if (tid < 16u) {
                const uint32_t s_pgi    = tid >> 2u;
                const uint32_t s_ent    = pick_ent(s_pgi);
                const uint32_t s_unseen = s_ent >> kW92UselPageBits;
                const uint32_t s_pg     = pick_phys(s_pgi);
                const uint32_t s_slot   = tid & 3u;
                const bool     s_seen   = ((s_slot + s_unseen) < 4u) && (((valid_blks >> tid) & 1u) != 0u);
                float ks = 0.0f, vs = 0.0f;
                if (s_seen) {
                    const uint64_t sc_off = (static_cast<uint64_t>(s_pg) * 2u + kv_head) * 4u + s_slot;
                    ks = k_scales[sc_off] * mul;
                    vs = v_scales[sc_off] * kW92VBoost;
                }
                smem.kv.s_kscale[tid] = ks;
                smem.kv.s_vscale[tid] = vs;
            }

            w92_lds_barrier();

            const uint2 s2  = *reinterpret_cast<const uint2*>(sg + p_base);
            const uint32_t sg0 = s2.x & 0xFFFFu;
            const uint32_t sg1 = s2.x >> 16u;
            const uint32_t sg2 = s2.y & 0xFFFFu;
            const uint32_t sg3 = s2.y >> 16u;

            uint32_t m0 = 0u;
            if (has0) {
                if ((sg0 >> bit0) & 1u) m0 |= ((p_base + 0u == pu0) ? pcm0 : 0xFu) << 0u;
                if ((sg1 >> bit0) & 1u) m0 |= ((p_base + 1u == pu0) ? pcm0 : 0xFu) << 4u;
                if ((sg2 >> bit0) & 1u) m0 |= ((p_base + 2u == pu0) ? pcm0 : 0xFu) << 8u;
                if ((sg3 >> bit0) & 1u) m0 |= ((p_base + 3u == pu0) ? pcm0 : 0xFu) << 12u;
            }
            uint32_t m1 = 0u;
            if (has1) {
                if ((sg0 >> bit1) & 1u) m1 |= ((p_base + 0u == pu1) ? pcm1 : 0xFu) << 0u;
                if ((sg1 >> bit1) & 1u) m1 |= ((p_base + 1u == pu1) ? pcm1 : 0xFu) << 4u;
                if ((sg2 >> bit1) & 1u) m1 |= ((p_base + 2u == pu1) ? pcm1 : 0xFu) << 8u;
                if ((sg3 >> bit1) & 1u) m1 |= ((p_base + 3u == pu1) ? pcm1 : 0xFu) << 12u;
            }
            const uint32_t my_mask = ((qi == 0u) ? m0 : m1) & valid_blks;

            if (w92_wave_any(my_mask != 0u)) {
                w92_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint16_t* krow = &smem.kv.sK[c][8u * h];
                #pragma unroll
                for (int gk = 0; gk < 16; ++gk) {
                    const uint4 w = *reinterpret_cast<const uint4*>(krow + 16u * static_cast<uint32_t>(gk));
                    const w92_v8hf kb = w92_mk_v8hf(make_uint2(w.x, w.y), make_uint2(w.z, w.w));
                    uint4 qu = make_uint4(0u, 0u, 0u, 0u);
                    if (valid_row) {
                        qu = *reinterpret_cast<const uint4*>(qp + static_cast<uint32_t>(16 * gk) + 8u * h);
                    }
                    const w92_v8hf qf_g = w92_mk_v8hf(
                        make_uint2(w92_from_bf16w(qu.x), w92_from_bf16w(qu.y)),
                        make_uint2(w92_from_bf16w(qu.z), w92_from_bf16w(qu.w)));
                    __builtin_amdgcn_sched_barrier(0);
                    s = w92_wmma_f16(kb, qf_g, s);
                    __builtin_amdgcn_sched_barrier(0);
                }

                const uint32_t half_mask = (h == 0u) ? (my_mask & 0xFFu) : ((my_mask >> 8u) & 0xFFu);
                float sc[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool ok = ((half_mask >> static_cast<uint32_t>(e)) & 1u) != 0u;
                    const float kse = smem.kv.s_kscale[8u * h + static_cast<uint32_t>(e)];
                    sc[e] = ok ? (s[e] * kse) : -__builtin_inff();
                }

                float smax = sc[0];
                #pragma unroll
                for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

                if (w92_wave_any(smax > m_ref)) {
                    const float rmax  = fmaxf(smax, w92_dpp_xor16_f(smax));
                    const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                    const float alpha = w92_ex2(m_ref - mnew);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                    }
                    l_i *= alpha;
                    m_ref = mnew;
                }

                uint32_t pw[4];
                float lsum = 0.0f;
                #pragma unroll
                for (int ep = 0; ep < 4; ++ep) {
                    const int e0 = 2 * ep + 0;
                    const int e1 = 2 * ep + 1;
                    const bool ok0  = ((half_mask >> static_cast<uint32_t>(e0)) & 1u) != 0u;
                    const bool ok1  = ((half_mask >> static_cast<uint32_t>(e1)) & 1u) != 0u;
                    const float p0  = ok0 ? w92_ex2(sc[e0] - m_ref) : 0.0f;
                    const float p1  = ok1 ? w92_ex2(sc[e1] - m_ref) : 0.0f;
                    const float vs0 = smem.kv.s_vscale[8u * h + static_cast<uint32_t>(e0)];
                    const float vs1 = smem.kv.s_vscale[8u * h + static_cast<uint32_t>(e1)];
                    lsum += p0 + p1;
                    pw[ep] = w92_pk_f16(ok0 ? (p0 * vs0) : 0.0f, ok1 ? (p1 * vs1) : 0.0f);
                    __builtin_amdgcn_sched_barrier(0);
                }
                l_i += lsum;

                const w92_v8hf pf = w92_mk_v8hf(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

                const uint16_t* vbase = &smem.kv.sV[c][8u * h];
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const uint4 w = *reinterpret_cast<const uint4*>(
                        vbase + static_cast<uint32_t>(dt) * 16u * 24u);
                    const w92_v8hf vb = w92_mk_v8hf(make_uint2(w.x, w.y), make_uint2(w.z, w.w));
                    __builtin_amdgcn_sched_barrier(0);
                    acc[dt] = w92_wmma_f16(vb, pf, acc[dt]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }

            w92_lds_barrier();
        }
    }

    w92_usel_epilogue_seq(qg_bf16, out_i8, out_scales, smem, acc, l_i, tid, tok, q_head, valid_row, h);
}

// 6b: Paged guarded BQ=2 pair-WMMA fallback for union-tiled sparse QSA prefill.
extern "C" __global__ __launch_bounds__(32)
void ferrite_w97_attn_usel_fallback_pair_i8_paged(
    const uint16_t* __restrict__ q_bf16,           // [T, 16, 256] bf16
    const uint16_t* __restrict__ qg_bf16,          // [T, 16, 512] bf16 (gate at +256)
    const int8_t* __restrict__ k_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ k_scales,            // [pool_pages, 2, 4] f32
    const int8_t* __restrict__ v_pages,            // [pool_pages, 2, 4, 256] i8
    const float* __restrict__ v_scales,            // [pool_pages, 2, 4] f32
    const int32_t* __restrict__ selected_pages,    // [T, 512] i32
    const uint32_t* __restrict__ num_sel_pages,    // [T] u32
    const uint32_t* __restrict__ positions,        // [T] u32
    const int32_t* __restrict__ fb,                // [tiles] i32
    int8_t* __restrict__ out_i8,                   // [T, 16, 256] i8
    float* __restrict__ out_scales,                // [T, 16, 2] f32
    float attn_scale,                              // 1 / sqrt(256) = 0.0625
    uint32_t t_total,                              // total query tokens T
    const uint32_t* __restrict__ page_table,       // [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,      // slot map in ctrl->flags
    uint32_t pt_stride
) {
    const uint32_t tok_group = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    if (__builtin_amdgcn_readfirstlane(fb[tok_group >> 3u]) == 0) return;

    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t c       = lane & 15u;
    const uint32_t h       = lane >> 4u;
    const uint32_t kv_head = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t r0      = tok_group * 2u;
    const uint32_t r1      = r0 + 1u;
    if (r0 >= t_total) return;

    const uint32_t slot = __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, 0u));
    const uint32_t* __restrict__ pt = page_table + static_cast<uint64_t>(slot) * pt_stride;

    const bool has1 = (r1 < t_total);
    const uint32_t raw_n0 = __builtin_amdgcn_readfirstlane(num_sel_pages[r0]);
    const uint32_t raw_n1 = has1 ? __builtin_amdgcn_readfirstlane(num_sel_pages[r1]) : 0u;
    const int n0 = static_cast<int>((raw_n0 < 512u) ? raw_n0 : 512u);
    const int n1 = static_cast<int>((raw_n1 < 512u) ? raw_n1 : 512u);

    const uint32_t pos0       = __builtin_amdgcn_readfirstlane(positions[r0]);
    const uint32_t pos1       = has1 ? __builtin_amdgcn_readfirstlane(positions[r1]) : 0u;
    const uint32_t max_pg0    = pos0 >> 2u;
    const uint32_t tail_mask0 = (2u << (pos0 & 3u)) - 1u;
    const uint32_t max_pg1    = has1 ? (pos1 >> 2u) : 0u;
    const uint32_t tail_mask1 = has1 ? ((2u << (pos1 & 3u)) - 1u) : 0u;

    const uint32_t qi        = c >> 3u;
    const uint32_t hi        = c & 7u;
    const uint32_t q_head    = kv_head * 8u + hi;
    const uint32_t tok       = (qi == 0u) ? r0 : (has1 ? r1 : r0);
    const bool     valid_row = (qi == 0u) ? true : has1;

    w92_v8hf qf[16];
    {
        const uint16_t* qp = q_bf16 + (static_cast<uint64_t>(tok) * 16u + q_head) * 256u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 u = *reinterpret_cast<const uint4*>(
                qp + static_cast<uint32_t>(16 * t) + 8u * h);
            qf[t] = w92_mk_v8hf(
                make_uint2(w92_from_bf16w(u.x), w92_from_bf16w(u.y)),
                make_uint2(w92_from_bf16w(u.z), w92_from_bf16w(u.w)));
        }
    }

    w92_v8f acc[16];
    const w92_v8f zero_v8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt] = zero_v8f;
    }
    float m_ref = -3.0e38f;
    float l_i   = 0.0f;

    if (n0 > 0 || n1 > 0) {
        const int32_t* bt0 = selected_pages + static_cast<uint64_t>(r0) * 512u;
        const int32_t* bt1 = has1 ? (selected_pages + static_cast<uint64_t>(r1) * 512u) : bt0;
        const float mul = attn_scale * kW92Log2E;

        int i0 = 0, i1 = 0;
        int base0 = 0, base1 = 0;
        int w0 = (static_cast<int>(lane) < n0) ? bt0[lane] : -1;
        int w1 = (static_cast<int>(lane) < n1) ? bt1[lane] : -2;
        while (i0 < n0 || i1 < n1) {
            if (i0 - base0 >= 16 && i0 < n0) {
                base0 = i0;
                w0 = (base0 + static_cast<int>(lane) < n0) ? bt0[base0 + static_cast<int>(lane)] : -1;
            }
            if (i1 - base1 >= 16 && i1 < n1) {
                base1 = i1;
                w1 = (base1 + static_cast<int>(lane) < n1) ? bt1[base1 + static_cast<int>(lane)] : -2;
            }
            int32_t blk_id[4];
            uint32_t m0 = 0u, m1 = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (i0 < n0 && i1 < n1) {
                    const int off0 = i0 - base0;
                    const int off1 = i1 - base1;
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, off0);
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, off1);
                    if (p0 == p1) {
                        blk_id[b] = p0;
                        m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                        m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                        ++i0;
                        ++i1;
                    } else {
                        const uint32_t hit1 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off1 && (base1 + static_cast<int>(lane)) < n1 && w1 == p0);
                        const uint32_t hit0 = __builtin_amdgcn_ballot_w32(
                            static_cast<int>(lane) > off0 && (base0 + static_cast<int>(lane)) < n0 && w0 == p1);
                        const int d1 = hit1 ? (__builtin_ctz(hit1) - off1) : 64;
                        const int d0 = hit0 ? (__builtin_ctz(hit0) - off0) : 64;
                        if ((d1 < 64 && d1 <= d0) || (d1 == 64 && d0 == 64 && i0 > i1)) {
                            blk_id[b] = p1;
                            m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                            ++i1;
                        } else {
                            blk_id[b] = p0;
                            m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                            ++i0;
                        }
                    }
                } else if (i0 < n0) {
                    const int32_t p0 = __builtin_amdgcn_readlane(w0, i0 - base0);
                    blk_id[b] = p0;
                    m0 |= w92_page_mask4(p0, max_pg0, tail_mask0) << (4 * b);
                    ++i0;
                } else if (i1 < n1) {
                    const int32_t p1 = __builtin_amdgcn_readlane(w1, i1 - base1);
                    blk_id[b] = p1;
                    m1 |= w92_page_mask4(p1, max_pg1, tail_mask1) << (4 * b);
                    ++i1;
                } else {
                    blk_id[b] = blk_id[0];
                }
            }
            const uint32_t my_mask = (qi == 0u) ? m0 : m1;
            w92_pair_step_16keys_paged(
                k_pages, k_scales, v_pages, v_scales, pt, pt_stride, kv_head,
                blk_id, my_mask, mul,
                qf, acc, m_ref, l_i, c, h
            );
        }
    }

    w92_pair_epilogue_interleaved(qg_bf16, out_i8, out_scales, acc, l_i, tok, q_head, valid_row, h);
}
