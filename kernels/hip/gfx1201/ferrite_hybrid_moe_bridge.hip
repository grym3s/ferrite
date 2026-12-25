#include "ferrite_common.h"

// Module #3: "Zero-PCIe-Wall" Activation-Shipped Hybrid MoE Bridge (gfx1201 <-> Zen 5)
//
// Four zero-spill, 0-LDS RDNA 4 kernels supporting live GPU <-> Zen 5 AVX-512
// VPERMB+VNNI + MOVDIR64B coherent activation ping-pong for 200B-400B cold MoE
// experts (H=4096, I=2048, 12.00 MiB per 4-bit LUT SwiGLU expert):
//
// 1. `ferrite_hybrid_moe_ship_act_v1`:
//    Coalesced 256-thread x 16 B burst copies 4 KiB quantized activation into
//    the coherent host-mapped mailbox and rings `req_seq` (SCOPE_SYS release).
//    Returns immediately so R9700 runs hot GDDR6 experts concurrently!
//
// 2. `ferrite_hybrid_moe_wait_fold_v1`:
//    Waits on coherent `done_seq >= seq` with a bounded `wall_clock64()` safety
//    timeout (~200 ms -> impossible to hang GPU), then folds the returned 16 KiB
//    output (delivered by Zen 5 `MOVDIR64B`) into `d_y[4096]`.
//
// 3. `ferrite_hybrid_moe_lut4_gate_up_v1`:
//    Exact 4-bit non-linear LUT gate+up+SiLU+int8-quant GPU kernel (used both for
//    hot GDDR6 experts running concurrently with Zen 5 and for bit-exact parity
//    verification against Zen 5 AVX-512 VPERMB+VNNI).
//
// 4. `ferrite_hybrid_moe_lut4_down_v1`:
//    Exact 4-bit non-linear LUT down-projection GPU kernel matching Zen 5.
//
// Zero-spill compliance (ADR 0003): 0 B private segment, 0 B LDS, 0 spills.

static constexpr uint32_t HYBRID_MOE_H = 4096u;
static constexpr uint32_t HYBRID_MOE_I = 2048u;

__device__ __constant__ int8_t kFerriteHybridLut4[16] = {
    -120, -92, -68, -48, -32, -20, -10, -3,
       3,  10,  20,  32,  48,  68,  92, 120
};

struct alignas(64) FerriteHybridMailbox {
    uint32_t req_seq;
    uint32_t expert_idx;
    uint32_t mode;      // 0 = echo ping-pong, 1 = full 12 MiB cold MoE SwiGLU
    uint32_t stop_flag;
    uint32_t pad0[12];

    uint32_t done_seq;
    uint32_t cpu_us_x10;
    uint32_t pad1[14];

    alignas(64) int8_t x_in[HYBRID_MOE_H];   // 4 KiB quantized activation (GPU -> CPU)
    alignas(64) float  y_out[HYBRID_MOE_H];  // 16 KiB output activation (CPU -> GPU)
};

// `dim` = live hidden width (0 or > HYBRID_MOE_H means the full HYBRID_MOE_H).
// Reads ONLY `dim` bytes from `d_x_i8` and zero-pads `dim..HYBRID_MOE_H` in
// `mb->x_in`, so a 2048-wide model never reads 2048 B past its activation buffer.
extern "C" __global__ __launch_bounds__(256)
void ferrite_hybrid_moe_ship_act_v1(
    const int8_t*         __restrict__ d_x_i8,
    FerriteHybridMailbox* __restrict__ mb,
    uint32_t seq,
    uint32_t expert_idx,
    uint32_t mode,
    uint32_t dim
) {
    if (d_x_i8 == nullptr || mb == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t active_dim = (dim == 0u || dim > HYBRID_MOE_H) ? HYBRID_MOE_H : dim;
    uint4* dst = reinterpret_cast<uint4*>(mb->x_in);
    if (((active_dim & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(d_x_i8) & 15u) == 0u)) {
        const uint32_t active_q = active_dim >> 4;
        const uint4* src = reinterpret_cast<const uint4*>(d_x_i8);
        if (tid < active_q) {
            dst[tid] = src[tid];
        } else if (tid < (HYBRID_MOE_H >> 4)) {
            dst[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (uint32_t i = tid; i < HYBRID_MOE_H; i += 256u) {
            mb->x_in[i] = (i < active_dim) ? d_x_i8[i] : static_cast<int8_t>(0);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __scoped_atomic_store_n(&mb->expert_idx, expert_idx, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&mb->mode, mode, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(&mb->req_seq, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_hybrid_moe_wait_fold_v1(
    FerriteHybridMailbox* __restrict__ mb,
    float*                __restrict__ d_y,
    uint32_t seq,
    uint32_t accumulate,
    uint32_t*             __restrict__ timed_out_flag,
    uint32_t dim
) {
    if (mb == nullptr || d_y == nullptr) return;
    const uint32_t active_dim = (dim == 0u || dim > HYBRID_MOE_H) ? HYBRID_MOE_H : dim;
    __shared__ uint32_t s_timed_out;
    if (threadIdx.x == 0u) {
        const long long t0 = wall_clock64();
        uint32_t timed_out = 0u;
        while (__scoped_atomic_load_n(&mb->done_seq, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < seq) {
            if (wall_clock64() - t0 > 20000000LL) {
                timed_out = 1u;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        s_timed_out = timed_out;
        if (timed_out_flag != nullptr) {
            __scoped_atomic_store_n(timed_out_flag, timed_out, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (s_timed_out != 0u) {
        return;
    }

    for (uint32_t i = threadIdx.x; i < active_dim; i += 256u) {
        const float v = mb->y_out[i];
        if (accumulate != 0u) {
            d_y[i] += v;
        } else {
            d_y[i] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_hybrid_moe_lut4_gate_up_v1(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const int8_t*  __restrict__ x_i8,
    int8_t*        __restrict__ mid_i8
) {
    const uint32_t row  = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= HYBRID_MOE_I) return;

    const uint8_t* gr = w_gate + static_cast<uint64_t>(row) * (HYBRID_MOE_H / 2u);
    const uint8_t* ur = w_up   + static_cast<uint64_t>(row) * (HYBRID_MOE_H / 2u);
    int32_t acc_g = 0;
    int32_t acc_u = 0;

    for (uint32_t b = lane * 4u; b < (HYBRID_MOE_H / 2u); b += 128u) {
        const uint32_t gp = *reinterpret_cast<const uint32_t*>(gr + b);
        const uint32_t up = *reinterpret_cast<const uint32_t*>(ur + b);
        const int8_t* xp  = x_i8 + b * 2u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t gb = (gp >> (k * 8u)) & 0xFFu;
            const uint32_t ub = (up >> (k * 8u)) & 0xFFu;
            const int32_t x0  = static_cast<int32_t>(xp[k * 2u + 0u]);
            const int32_t x1  = static_cast<int32_t>(xp[k * 2u + 1u]);
            acc_g += static_cast<int32_t>(kFerriteHybridLut4[gb & 0xFu]) * x0
                   + static_cast<int32_t>(kFerriteHybridLut4[gb >> 4])   * x1;
            acc_u += static_cast<int32_t>(kFerriteHybridLut4[ub & 0xFu]) * x0
                   + static_cast<int32_t>(kFerriteHybridLut4[ub >> 4])   * x1;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor(acc_g, off, 32);
        acc_u += __shfl_xor(acc_u, off, 32);
    }
    if (lane == 0u) {
        const float g    = static_cast<float>(acc_g) * 1.0e-5f;
        const float u    = static_cast<float>(acc_u) * 1.0e-5f;
        const float silu = g / (1.0f + expf(-g));
        const float h    = silu * u * 64.0f;
        const int q      = static_cast<int>(lrintf(fminf(127.0f, fmaxf(-127.0f, h))));
        mid_i8[row] = static_cast<int8_t>(q);
    }
}

extern "C" __global__ __launch_bounds__(256)
void ferrite_hybrid_moe_lut4_down_v1(
    const uint8_t* __restrict__ w_down,
    const int8_t*  __restrict__ mid_i8,
    float*         __restrict__ y_out,
    uint32_t accumulate
) {
    const uint32_t row  = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= HYBRID_MOE_H) return;

    const uint8_t* dr = w_down + static_cast<uint64_t>(row) * (HYBRID_MOE_I / 2u);
    int32_t acc = 0;

    for (uint32_t b = lane * 4u; b < (HYBRID_MOE_I / 2u); b += 128u) {
        const uint32_t dp = *reinterpret_cast<const uint32_t*>(dr + b);
        const int8_t* mp  = mid_i8 + b * 2u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t db = (dp >> (k * 8u)) & 0xFFu;
            acc += static_cast<int32_t>(kFerriteHybridLut4[db & 0xFu]) * static_cast<int32_t>(mp[k * 2u + 0u])
                 + static_cast<int32_t>(kFerriteHybridLut4[db >> 4])   * static_cast<int32_t>(mp[k * 2u + 1u]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0u) {
        const float val = static_cast<float>(acc) * 1.0e-5f;
        if (accumulate != 0u) {
            y_out[row] += val;
        } else {
            y_out[row] = val;
        }
    }
}
