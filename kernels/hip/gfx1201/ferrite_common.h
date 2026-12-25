#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

// Mask blockIdx.y (ttmp7[15:0]) to guard against upper-bit garbage under gfx1201 CWSR preemption.
// Keep the value opaque across an empty asm barrier so LLVM emits s_and_b32 ..., 0xffff natively
// with full SCC liveness tracking (never clobbering SCC silently between s_cmp and s_cbranch).
__device__ __forceinline__ uint32_t ferrite_block_y() {
    uint32_t y = static_cast<uint32_t>(blockIdx.y);
    asm("" : "+s"(y));
    return y & 0xffffu;
}

// Exact 64-byte match with Rust `ferrite_hal::arena::StepControlSlot`.
struct alignas(64) StepControlSlot {
    uint32_t step_index;
    uint32_t batch_tokens;
    uint32_t num_seqs_decode;
    uint32_t draft_window;
    uint32_t accepted_tokens;
    uint32_t gdn_ping_pong;
    uint32_t qsa_exact_bound;
    uint32_t flags;
    uint32_t seq_pos[4];
    uint32_t reserved[4];
};
static_assert(sizeof(StepControlSlot) == 64, "StepControlSlot must be 64 bytes");
static_assert(alignof(StepControlSlot) == 64, "StepControlSlot must be 64-byte aligned");

static constexpr uint32_t FERRITE_CTRL_FLAG_SLOT_MAP = 0x10000u;

// Map active batch index (0..3) to physical persistent state slot (0..3).
// When FERRITE_CTRL_FLAG_SLOT_MAP is clear (legacy callers), returns batch_idx.
__device__ __forceinline__ uint32_t ferrite_ctrl_slot_id(
    const StepControlSlot* __restrict__ ctrl,
    uint32_t batch_idx)
{
    uint32_t f = ctrl ? ctrl->flags : 0u;
    if (f & FERRITE_CTRL_FLAG_SLOT_MAP) {
        return (f >> (batch_idx * 4u)) & 0xFu;
    }
    return batch_idx;
}

static constexpr uint32_t FERRITE_TRELLIS_A = 0x00B5297Bu;
static constexpr uint32_t FERRITE_TRELLIS_B = 0x2545F491u;
static constexpr float FERRITE_W4NL_SCALE2 = 0.0001220703125f; // 2^-13

// Bit-exact float broadcast from lane 0 to SGPR via v_readfirstlane_b32.
// NEVER pass a float directly to __builtin_amdgcn_readfirstlane(int) — C++
// silently truncates float -> int (turning (0, 1) weights into 0.0f!).
__device__ __forceinline__ float ferrite_readfirstlane_f32(float v) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
}

__device__ __forceinline__ float ferrite_bf16_to_f32(uint16_t raw) {
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t ferrite_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

__device__ __forceinline__ float wave32_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

// Register-only 128-point Sylvester FWHT across 32 Wave32 lanes (4 values/lane).
// Zero LDS, zero barriers, zero private-segment spills.
// Cross-lane butterfly: the LOWER lane of each pair gets p + v, the UPPER lane
// gets p - v (s = -1) — one negation only. A second negation on the upper lane
// would flip its sign against the unnormalized Sylvester H_128 that
// `abi/rad_encoding.h` (fwhtN = H_N / N) and `fwht_128_inplace` pin; the pair
// (upper = v - p) is then no longer an involution (H*H != 128 I).
__device__ __forceinline__ void ferrite_fwht128_wave32(float &v0, float &v1, float &v2, float &v3) {
    // 4-point local butterfly (distances 1 and 2)
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;

    // 32-lane cross-lane butterflies (distances 4..64 -> lane xor 1,2,4,8,16)
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float s = (lane & mask) ? -1.0f : 1.0f;
        float p0 = __shfl_xor(v0, mask, 32);
        float p1 = __shfl_xor(v1, mask, 32);
        float p2 = __shfl_xor(v2, mask, 32);
        float p3 = __shfl_xor(v3, mask, 32);
        v0 = p0 + s * v0;
        v1 = p1 + s * v1;
        v2 = p2 + s * v2;
        v3 = p3 + s * v3;
    }
}

// Ferrite TrellisMad zero-LUT 16-bit state decode:
// h = (umul24(st, A) + B) & 0x3F3F3F3F, q = bytesum(h) - 126 in [-126, 126].
__device__ __forceinline__ int ferrite_trellis_mad_q(uint32_t st16, uint32_t a, uint32_t b) {
    uint32_t h = (__umul24(st16 & 0xFFFFu, a) + b) & 0x3F3F3F3Fu;
    // Sum 4 bytes via hardware sudot4 with 0x01010101u (1 instruction on gfx1201!).
    int sum = __builtin_amdgcn_sudot4(false, h, false, 0x01010101u, 0, false);
    return sum - 126;
}

// Register-only w4nl64a8h 16-entry symmetric codebook decode (no stack/LDS array!).
__device__ __forceinline__ float ferrite_w4nl_code_to_f32(uint32_t code4) {
    uint32_t sign_bit = (code4 >> 3) & 1u;
    uint32_t mag = sign_bit ? (code4 & 7u) : (7u - (code4 & 7u));
    float abs_v = (mag == 0u) ? 1.125f
                : (mag == 1u) ? 3.25f
                : (mag == 2u) ? 5.5f
                : (mag == 3u) ? 8.0f
                : (mag == 4u) ? 11.0f
                : (mag == 5u) ? 14.0f
                : (mag == 6u) ? 18.0f
                              : 22.0f;
    return sign_bit ? abs_v : -abs_v;
}

// ---------------------------------------------------------------------------
// Wave 38A operand types + the ONE exact i8 WMMA step (shared by the
// TrellisU5 projection, the Wave 38C affine-i8 batched bodies and the
// Wave 39C INT8 WMMA LM head). Lives in ferrite_common.h so every bundle can
// use it.
// ---------------------------------------------------------------------------
typedef float ferrite_w38_f32v __attribute__((ext_vector_type(8)));  // f32 accumulator: 8 VGPRs
typedef int ferrite_w38_i2v __attribute__((ext_vector_type(2)));     // i8 A/B operand: 2 VGPRs
typedef int ferrite_w38_i8v __attribute__((ext_vector_type(8)));     // i32 accumulator: 8 VGPRs
typedef uint ferrite_w38_u4v __attribute__((ext_vector_type(4)));    // bf16x8 output store: 4 VGPRs

// One 16x16x16 EXACT INT8 WMMA step at the gfx12 rate (the _gfx12-suffixed
// builtin; the unsuffixed RDNA3 form has different operand widths).
__device__ __forceinline__ ferrite_w38_i8v ferrite_w38_i8_step(ferrite_w38_i2v a, ferrite_w38_i2v b, ferrite_w38_i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// Wave 50A: the wide-grid decoupled gate_up's mid plane format. The
// production route stores v = SiLU(gate)*up as F32 (the 8w s_v plane's
// format) so the fwht128 + quant epilogue is BIT-EXACT vs the fused 8w;
// the bf16 form (the L2-minimal 64 KiB probe variant) rounds v before the
// FWHT and drifts the grouped rollback legs' conv-state noise band.
static constexpr bool FERRITE_W50_MID_F32 = true;

// Wave 75D: non-blocking gfx1201 SMEM -> L2/MALL prefetch helpers (0 VGPRs,
// 0 spills). `s_prefetch_data` takes a 128-B-aligned scalar base address and
// length in 128-B chunks (1..31 via immediate sdata, or 1..32 via SGPR soffset)
// with High-Temporal Device scope (`th:TH_LOAD_HT scope:SCOPE_DEV`) targeting
// R9700's 64 MiB MALL / L2 without polluting CU L0/L1.
template <uint32_t CHUNKS_128B>
__device__ __forceinline__ void ferrite_s_prefetch_const(const void* uniform_ptr) {
    static_assert(CHUNKS_128B >= 1u && CHUNKS_128B <= 31u,
                  "gfx1201 s_prefetch_data immediate chunks must be in 1..31");
    const uint64_t u = reinterpret_cast<uint64_t>(uniform_ptr);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u)));
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    const uint64_t saddr = (hi << 32) | lo;
    asm volatile(
        "s_prefetch_data %0, 0x0, null, %1 th:TH_LOAD_HT scope:SCOPE_DEV\n"
        :: "s"(saddr), "i"(CHUNKS_128B)
    );
}

__device__ __forceinline__ void ferrite_s_prefetch_stripe(
    const void* base_ptr,
    uint32_t total_bytes,
    uint32_t blk_idx,
    uint32_t n_blks,
    uint32_t wave
) {
    if (base_ptr == nullptr || total_bytes == 0u || wave != 0u) return;
    const uint64_t u = reinterpret_cast<uint64_t>(base_ptr);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u)));
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32)));
    const uint64_t base_u64 = (hi << 32) | lo;
    const uint32_t blk_u = __builtin_amdgcn_readfirstlane(blk_idx);
    const uint32_t nblks_u = __builtin_amdgcn_readfirstlane(n_blks);
    const uint32_t tot_u = __builtin_amdgcn_readfirstlane(total_bytes);
    constexpr uint32_t kStep = 3968u; // 31 * 128 B
    for (uint32_t off = blk_u * kStep; off < tot_u; off += nblks_u * kStep) {
        const uint32_t rem = tot_u - off;
        const uint32_t chunks = (rem + 127u) >> 7;
        const uint32_t nchunks = (chunks > 31u) ? 31u : chunks;
        const uint64_t p = base_u64 + static_cast<uint64_t>(off);
        asm volatile(
            "s_prefetch_data %0, 0x0, %1, 0 th:TH_LOAD_HT scope:SCOPE_DEV\n"
            :: "s"(p), "s"(nchunks)
        );
    }
}
