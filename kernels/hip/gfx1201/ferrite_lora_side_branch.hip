#include "ferrite_common.h"

// Ferrite v0.3 Tier 2 — the on-device LoRA side branch (zero-spill).
//
// Two-GEMV apply over the FWHT-128-PRECOMPUTED A_rot / B planes,
// matching `crates/ferrite-runtime/src/lora_apply.rs` exactly:
//   down  = A_rot @ x_rot         (GEMV 1, rank rows)
//   delta = scaling * (B @ down)  (GEMV 2, out_features rows)
// The delta is FOLDED IN PLACE into the fold target — the projection's
// output plane the descriptor points at (`desc[3]`/`desc[10]`, column
// `desc[11]`). The fold target is bf16 (`desc[5] == 0`) or f32
// (`desc[5] == 1`) and carries its own row pitch (`desc[4]`).
//
// One workgroup per token (grid = [T, 1, 1], block 256). The rank
// dimension is tiled through a 256-float LDS buffer with UNIFORM
// barriers (the chunk-loop bounds depend only on `rank`, so every
// thread reaches every barrier — no divergence deadlock). Each output
// row is owned by exactly one thread (o = tid, tid + blockDim, ...),
// so the cross-chunk read-modify-write of the fold target is race-free.
//
// The per-module geometry rides a 16-word descriptor slot (indexed by
// `lora_slot`) inside the `lora_side_branch` scratch plane. Offsets
// `desc[0..=2]` are BYTE offsets from `side_base`:
//   desc[0]  a_rot_off
//   desc[1]  b_rot_off
//   desc[2]  x_rot_off
//   desc[3]  fold_addr_lo    (ABSOLUTE device address of the fold target)
//   desc[4]  fold_row_pitch  (fold-target row pitch, elements)
//   desc[5]  fold_f32        (1 = f32 target, 0 = bf16 target)
//   desc[6]  scaling         (f32 bit pattern)
//   desc[7]  rank
//   desc[8]  in_features
//   desc[9]  out_features
//   desc[10] fold_addr_hi    (upper 32 bits of the fold target address)
//   desc[11] fold_col_off    (column offset inside packed target plane)
//   desc[12] a_scale         (FP8 kernels only: f32 bit pattern)
//   desc[13] b_scale         (FP8 kernels only: f32 bit pattern)
// A zero-filled descriptor (`rank == 0`) makes the kernel inert.
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_side_branch_v1(
    const uint32_t* __restrict__ desc,
    char* __restrict__ side_base,
    uint32_t n_tokens)
{
    (void)n_tokens; // the grid covers the batch width (grid.x = T).
    const uint32_t rank = desc[7];
    if (rank == 0u) {
        return; // inert: zero-filled descriptor (no adapter uploaded).
    }
    const float scaling = __uint_as_float(desc[6]);
    const uint32_t in_f = desc[8];
    const uint32_t out_f = desc[9];
    const float* __restrict__ a_rot = (const float*)(side_base + desc[0]);
    const float* __restrict__ b_rot = (const float*)(side_base + desc[1]);
    const float* __restrict__ x_rot = (const float*)(side_base + desc[2]);
    const uint32_t fold_pitch = desc[4];
    const uint32_t fold_f32 = desc[5];
    char* __restrict__ fold_base =
        (char*)(((uint64_t)desc[10] << 32) | (uint64_t)desc[3]);
    const uint32_t t = blockIdx.x;

    __shared__ float down[256];

    for (uint32_t base = 0u; base < rank; base += 256u) {
        const uint32_t cnt = (rank - base < 256u) ? (rank - base) : 256u;
        // GEMV 1: down[r] = dot(A_rot[base + r, :], x_rot[t, :]).
        for (uint32_t r = threadIdx.x; r < cnt; r += blockDim.x) {
            const float* __restrict__ arow = a_rot + (base + r) * in_f;
            const float* __restrict__ xrow = x_rot + t * in_f;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < in_f; ++c) {
                acc += arow[c] * xrow[c];
            }
            down[r] = acc;
        }
        __syncthreads();
        // GEMV 2 + fold: fold_target[t, col_off + o] += scaling * dot(B[o, base..], down).
        const uint32_t col_off = desc[11];
        for (uint32_t o = threadIdx.x; o < out_f; o += blockDim.x) {
            const uint32_t oc = col_off + o;
            const float* __restrict__ brow = b_rot + o * rank + base;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < cnt; ++j) {
                acc += brow[j] * down[j];
            }
            const float scaled = scaling * acc;
            if (fold_f32) {
                float* __restrict__ frow = (float*)(fold_base + (size_t)t * fold_pitch * 4u);
                frow[oc] += scaled;
            } else {
                uint16_t* __restrict__ frow =
                    (uint16_t*)(fold_base + (size_t)t * fold_pitch * 2u);
                const float cur = ferrite_bf16_to_f32(frow[oc]);
                frow[oc] = ferrite_f32_to_bf16(cur + scaled);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Ferrite v0.3 Tier 2 — Zero-Master-Weight RDNA 4 Stochastic FP8 LoRA
// Side-Branch Forward (`ferrite_lora_fp8_side_branch_v1`) and Live In-Place
// Online Micro-TTT (`ferrite_lora_fp8_ttt_update_v1`).
//
// Descriptor extension (16-word slot, zero ABI break to v1):
//   desc[0..11] identical to `ferrite_lora_side_branch_v1`, except `a_rot`
//               and `b_rot` store `uint8_t` E4M3 FP8 bytes (4x less VRAM).
//   desc[12]    a_scale (f32 bit pattern): A_rot_val = cvt_f32_fp8(byte) * a_scale
//   desc[13]    b_scale (f32 bit pattern): B_val     = cvt_f32_fp8(byte) * b_scale
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_fp8_side_branch_v1(
    const uint32_t* __restrict__ desc,
    char* __restrict__ side_base,
    uint32_t n_tokens)
{
    if (desc == nullptr || side_base == nullptr || n_tokens == 0u || blockIdx.x >= n_tokens) {
        return;
    }
    const uint32_t rank = desc[7];
    const uint32_t in_f = desc[8];
    const uint32_t out_f = desc[9];
    char* __restrict__ fold_base =
        (char*)(((uint64_t)desc[10] << 32) | (uint64_t)desc[3]);
    if (rank == 0u || in_f == 0u || out_f == 0u || fold_base == nullptr) {
        return;
    }
    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
    const uint8_t* __restrict__ a_rot = (const uint8_t*)(side_base + desc[0]);
    const uint8_t* __restrict__ b_rot = (const uint8_t*)(side_base + desc[1]);
    const float* __restrict__ x_rot = (const float*)(side_base + desc[2]);
    const uint32_t fold_pitch = desc[4];
    const uint32_t fold_f32 = desc[5];
    const uint32_t col_off = desc[11];
    const uint32_t t = blockIdx.x;
    const uint32_t by = blockIdx.y;
    const uint32_t ny = gridDim.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float* __restrict__ xrow = x_rot + (size_t)t * in_f;

    // Multi-CU output partition when gridDim.y > 1 (100% compatible with gridDim.y == 1).
    const uint32_t o_chunk = (((out_f + ny - 1u) / ny) + 31u) & ~31u;
    const uint32_t o_lo = by * o_chunk;
    const uint32_t o_hi = (o_lo + o_chunk < out_f) ? (o_lo + o_chunk) : out_f;
    if (o_lo >= out_f) {
        return;
    }

    __shared__ float down[256];
    __shared__ float s_x[2048];
    const bool cache_x = (in_f <= 2048u);
    if (cache_x) {
        const bool x_u4_ok = ((in_f & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u);
        if (x_u4_ok) {
            const uint32_t n4 = in_f >> 2;
            const float4* __restrict__ x4 = reinterpret_cast<const float4*>(xrow);
            float4* __restrict__ sx4 = reinterpret_cast<float4*>(s_x);
            for (uint32_t q = threadIdx.x; q < n4; q += 256u) {
                sx4[q] = x4[q];
            }
        } else {
            for (uint32_t c = threadIdx.x; c < in_f; c += 256u) {
                s_x[c] = xrow[c];
            }
        }
        __syncthreads();
    }
    const float* __restrict__ xsrc = cache_x ? s_x : xrow;

    for (uint32_t base = 0u; base < rank; base += 256u) {
        const uint32_t cnt = (rank - base < 256u) ? (rank - base) : 256u;
        // Cooperative Wave32 GEMV 1: all 8 waves coalesce 16-byte `uint4` E4M3 chunks against LDS `s_x`.
        const uint32_t in_q16 = in_f >> 4;
        const uint32_t in_q4 = in_f >> 2;
        for (uint32_t r = wave; r < cnt; r += 8u) {
            const uint8_t* __restrict__ arow = a_rot + (size_t)(base + r) * in_f;
            const bool vec16_ok = ((in_f & 15u) == 0u)
                && ((reinterpret_cast<uintptr_t>(arow) & 15u) == 0u)
                && ((reinterpret_cast<uintptr_t>(xsrc) & 15u) == 0u);
            const bool vec4_ok = ((in_f & 3u) == 0u)
                && ((reinterpret_cast<uintptr_t>(arow) & 3u) == 0u)
                && ((reinterpret_cast<uintptr_t>(xsrc) & 15u) == 0u);
            float acc = 0.0f;
            if (vec16_ok) {
                for (uint32_t q = lane; q < in_q16; q += 32u) {
                    const uint32_t c0 = q << 4;
                    const uint4 a16 = *reinterpret_cast<const uint4*>(arow + c0);
                    const float4 x0 = *reinterpret_cast<const float4*>(xsrc + c0);
                    const float4 x1 = *reinterpret_cast<const float4*>(xsrc + c0 + 4u);
                    const float4 x2 = *reinterpret_cast<const float4*>(xsrc + c0 + 8u);
                    const float4 x3 = *reinterpret_cast<const float4*>(xsrc + c0 + 12u);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 0), x0.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 1), x0.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 2), x0.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 3), x0.w, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 0), x1.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 1), x1.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 2), x1.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 3), x1.w, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 0), x2.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 1), x2.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 2), x2.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 3), x2.w, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 0), x3.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 1), x3.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 2), x3.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 3), x3.w, acc);
                }
            } else if (vec4_ok) {
                for (uint32_t q = lane; q < in_q4; q += 32u) {
                    const uint32_t c0 = q << 2;
                    const uint32_t a4 = *(const uint32_t*)(arow + c0);
                    const float4 xv = *(const float4*)(xsrc + c0);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 0), xv.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 1), xv.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 2), xv.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 3), xv.w, acc);
                }
            } else {
                for (uint32_t c = lane; c < in_f; c += 32u) {
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0), xsrc[c], acc);
                }
            }
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) {
                acc += __shfl_down(acc, off, 32);
            }
            if (lane == 0u) {
                down[r] = acc * a_scale;
            }
        }
        __syncthreads();

        // GEMV 2 + fold: 128-bit coalesced `uint4` loads across row-major `B[o, rank]`!
        const float out_gain = scaling * b_scale;
        const bool b_vec16_rank = ((cnt & 15u) == 0u) && ((rank & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(b_rot + base) & 15u) == 0u);
        for (uint32_t o = o_lo + threadIdx.x; o < o_hi; o += 256u) {
            const uint32_t oc = col_off + o;
            const uint8_t* __restrict__ brow = b_rot + (size_t)o * rank + base;
            float acc = 0.0f;
            if (b_vec16_rank) {
                for (uint32_t j = 0u; j < cnt; j += 16u) {
                    const uint4 b16 = *reinterpret_cast<const uint4*>(brow + j);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 0), down[j],       acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 1), down[j + 1u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 2), down[j + 2u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 3), down[j + 3u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 0), down[j + 4u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 1), down[j + 5u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 2), down[j + 6u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 3), down[j + 7u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 0), down[j + 8u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 1), down[j + 9u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 2), down[j + 10u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 3), down[j + 11u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 0), down[j + 12u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 1), down[j + 13u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 2), down[j + 14u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 3), down[j + 15u], acc);
                }
            } else if (((cnt & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(brow) & 3u) == 0u)) {
                for (uint32_t j = 0u; j < cnt; j += 4u) {
                    const uint32_t b4 = *reinterpret_cast<const uint32_t*>(brow + j);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 0), down[j],      acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 1), down[j + 1u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 2), down[j + 2u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 3), down[j + 3u], acc);
                }
            } else {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[j], 0), down[j], acc);
                }
            }
            const float scaled = out_gain * acc;
            if (fold_f32) {
                float* __restrict__ frow = (float*)(fold_base + (size_t)t * fold_pitch * 4u);
                frow[oc] += scaled;
            } else {
                uint16_t* __restrict__ frow =
                    (uint16_t*)(fold_base + (size_t)t * fold_pitch * 2u);
                const float cur = ferrite_bf16_to_f32(frow[oc]);
                frow[oc] = ferrite_f32_to_bf16(cur + scaled);
            }
        }
        if (base + 256u < rank) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint8_t ferrite_quant_e4m3_sr(
    float val, uint32_t& rng, uint32_t use_sr)
{
    const float clean = isfinite(val) ? val : 0.0f;
    const float clamped = fminf(448.0f, fmaxf(-448.0f, clean));
    if (use_sr != 0u) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return (uint8_t)(__builtin_amdgcn_cvt_sr_fp8_f32(clamped, rng, 0u, 0) & 0xFFu);
    }
    return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(clamped, clamped, 0u, false) & 0xFFu);
}

// Live Zero-Master-Weight Online Micro-TTT kernel (RDNA 4 hardware stochastic FP8).
// Updates `a_rot` and `b_rot` IN-PLACE in VRAM for token 0 with zero FP32 master weights
// and zero VGPR spills (`rank <= 64`, 1 workgroup of 256 threads).
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_fp8_ttt_update_v1(
    const uint32_t* __restrict__ desc,
    char* __restrict__ side_base,
    const float* __restrict__ target_delta_rot,
    float* __restrict__ loss_out,
    float lr,
    uint32_t step_seed,
    uint32_t use_sr)
{
    if (blockIdx.x != 0u || blockIdx.y != 0u || blockIdx.z != 0u
        || desc == nullptr || side_base == nullptr || target_delta_rot == nullptr) {
        return;
    }
    const uint32_t rank = desc[7];
    const uint32_t in_f = desc[8];
    const uint32_t out_f = desc[9];
    const uint32_t active_rows_raw = desc[14] >> 16;
    const uint32_t active_rows = (active_rows_raw > 0u && active_rows_raw < rank) ? active_rows_raw : rank;
    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
    const float tau = __uint_as_float(desc[15]);
    const bool gated_mode = isfinite(tau) && (tau > 0.0f) && (tau < 0.99f);
    const float tau_hi = gated_mode ? fminf(tau + 0.03f, 0.99f) : 1.0f;
    const float inv_span = gated_mode ? (1.0f / fmaxf(tau_hi - tau, 1e-4f)) : 1.0f;
    if (rank == 0u || rank > 64u || in_f == 0u || out_f == 0u
        || !(a_scale > 0.0f) || !isfinite(a_scale)
        || !(b_scale > 0.0f) || !isfinite(b_scale)
        || !isfinite(scaling) || !isfinite(lr)) {
        return;
    }
    uint8_t* __restrict__ a_rot = (uint8_t*)(side_base + desc[0]);
    uint8_t* __restrict__ b_rot = (uint8_t*)(side_base + desc[1]);
    const float* __restrict__ x_rot = (const float*)(side_base + desc[2]);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float s_down[64];
    __shared__ float s_bt_e[64];
    __shared__ float s_wave[8];
    __shared__ uint32_t s_best_r;
    __shared__ float s_best_g;

    if (tid < rank) {
        s_down[tid] = 0.0f;
        s_bt_e[tid] = 0.0f;
    }

    // Step 1: Cooperative Wave32 forward down[r] = a_scale * dot(A_fp8[r, :], x_rot[:]).
    const uint32_t scan_rows = gated_mode ? active_rows : rank;
    const uint32_t in_q = in_f >> 2;
    for (uint32_t r = wave; r < scan_rows; r += 8u) {
        const uint8_t* __restrict__ arow = a_rot + (size_t)r * in_f;
        const bool vec4_ok = ((in_f & 3u) == 0u)
            && ((reinterpret_cast<uintptr_t>(arow) & 3u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_rot) & 15u) == 0u);
        float acc = 0.0f;
        if (vec4_ok) {
            for (uint32_t q = lane; q < in_q; q += 32u) {
                const uint32_t c0 = q << 2;
                const uint32_t a4 = *(const uint32_t*)(arow + c0);
                const float4 xv = *(const float4*)(x_rot + c0);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 0), xv.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 1), xv.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 2), xv.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 3), xv.w, acc);
            }
        } else {
            for (uint32_t c = lane; c < in_f; c += 32u) {
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0), x_rot[c], acc);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            acc += __shfl_down(acc, off, 32);
        }
        if (lane == 0u) {
            s_down[r] = acc * a_scale;
        }
    }
    __syncthreads();
    if (gated_mode) {
        if (tid == 0u) {
            uint32_t br = 0u;
            float bsim = -2.0f;
            for (uint32_t r = 0u; r < active_rows; ++r) {
                const float s = s_down[r];
                if (s > bsim) {
                    bsim = s;
                    br = r;
                }
            }
            s_best_r = br;
            s_best_g = (bsim <= tau) ? 0.0f : ((bsim >= tau_hi) ? 1.0f : ((bsim - tau) * inv_span));
        }
        __syncthreads();
    }

    // Step 2: Forward B, residual e[o], loss, and in-place FP8 B update.
    // In gated Winner-Take-All (Top-1) mode, only the single winning column
    // `best_r` activates (Gram matrix G = I, zero cross-slot interference and
    // zero perturbation of any other column r != best_r).
    const float out_gain = scaling * b_scale;
    const float inv_b_scale = (b_scale > 0.0f) ? (1.0f / b_scale) : 0.0f;
    const float lr_b_raw = lr * scaling * inv_b_scale;
    uint32_t rng = step_seed ^ (tid * 2654435761u + 0x9e3779b9u);
    if (rng == 0u) {
        rng = 0x6d2b79f5u;
    }

    float local_loss = 0.0f;
    const uint32_t o_iters = (out_f + 255u) >> 8;
    if (gated_mode) {
        const uint32_t br = s_best_r;
        const float bg = s_best_g;
        for (uint32_t it = 0u; it < o_iters; ++it) {
            const uint32_t o = it * 256u + tid;
            if (o < out_f) {
                uint8_t* __restrict__ brow = b_rot + (size_t)o * rank;
                if (bg > 0.0f) {
                    const float b_raw = __builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[br], 0);
                    const float e = out_gain * (b_raw * bg) - target_delta_rot[o];
                    local_loss = fmaf(e, e, local_loss);
                    brow[br] = ferrite_quant_e4m3_sr(b_raw - (lr_b_raw * e) * bg, rng, use_sr);
                } else {
                    const float e = -target_delta_rot[o];
                    local_loss = fmaf(e, e, local_loss);
                }
            }
        }
    } else {
    const bool b_vec4_ok = ((rank & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(b_rot) & 3u) == 0u);
    for (uint32_t it = 0u; it < o_iters; ++it) {
        const uint32_t o = it * 256u + tid;
        const bool valid_o = (o < out_f);
        uint8_t* __restrict__ brow = valid_o ? (b_rot + (size_t)o * rank) : nullptr;
        float e = 0.0f;
        if (valid_o) {
            float acc = 0.0f;
            if (b_vec4_ok) {
                for (uint32_t r = 0u; r < rank; r += 4u) {
                    const uint32_t b4 = *reinterpret_cast<const uint32_t*>(brow + r);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 0), s_down[r],      acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 1), s_down[r + 1u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 2), s_down[r + 2u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 3), s_down[r + 3u], acc);
                }
            } else {
                for (uint32_t r = 0u; r < rank; ++r) {
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[r], 0), s_down[r], acc);
                }
            }
            e = out_gain * acc - target_delta_rot[o];
            local_loss = fmaf(e, e, local_loss);
        }
        const float ge_b = valid_o ? (out_gain * e) : 0.0f;
        const float ge_step = valid_o ? (lr_b_raw * e) : 0.0f;
        if (b_vec4_ok) {
            for (uint32_t r = 0u; r < rank; r += 4u) {
                const uint32_t b4 = valid_o ? *reinterpret_cast<const uint32_t*>(brow + r) : 0u;
                float g0 = valid_o ? (ge_b * __builtin_amdgcn_cvt_f32_fp8(b4, 0)) : 0.0f;
                float g1 = valid_o ? (ge_b * __builtin_amdgcn_cvt_f32_fp8(b4, 1)) : 0.0f;
                float g2 = valid_o ? (ge_b * __builtin_amdgcn_cvt_f32_fp8(b4, 2)) : 0.0f;
                float g3 = valid_o ? (ge_b * __builtin_amdgcn_cvt_f32_fp8(b4, 3)) : 0.0f;
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1) {
                    g0 += __shfl_down(g0, off, 32);
                    g1 += __shfl_down(g1, off, 32);
                    g2 += __shfl_down(g2, off, 32);
                    g3 += __shfl_down(g3, off, 32);
                }
                if (lane == 0u) {
                    atomicAdd(&s_bt_e[r],      g0);
                    atomicAdd(&s_bt_e[r + 1u], g1);
                    atomicAdd(&s_bt_e[r + 2u], g2);
                    atomicAdd(&s_bt_e[r + 3u], g3);
                }
                if (valid_o) {
                    const uint8_t n0 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(b4, 0) - ge_step * s_down[r],      rng, use_sr);
                    const uint8_t n1 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(b4, 1) - ge_step * s_down[r + 1u], rng, use_sr);
                    const uint8_t n2 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(b4, 2) - ge_step * s_down[r + 2u], rng, use_sr);
                    const uint8_t n3 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(b4, 3) - ge_step * s_down[r + 3u], rng, use_sr);
                    *reinterpret_cast<uint32_t*>(brow + r) =
                        (uint32_t)n0 | ((uint32_t)n1 << 8) | ((uint32_t)n2 << 16) | ((uint32_t)n3 << 24);
                }
            }
        } else {
            for (uint32_t r = 0u; r < rank; ++r) {
                const float b_raw = valid_o ? __builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[r], 0) : 0.0f;
                float g = ge_b * b_raw;
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1) {
                    g += __shfl_down(g, off, 32);
                }
                if (lane == 0u) {
                    atomicAdd(&s_bt_e[r], g);
                }
                if (valid_o) {
                    brow[r] = ferrite_quant_e4m3_sr(b_raw - ge_step * s_down[r], rng, use_sr);
                }
            }
        }
    }
    }

    // Reduce MSE loss across workgroup.
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        local_loss += __shfl_down(local_loss, off, 32);
    }
    if (lane == 0u) {
        s_wave[wave] = local_loss;
    }
    __syncthreads();
    if (tid == 0u && loss_out != nullptr && out_f > 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            tot += s_wave[w];
        }
        *loss_out = 0.5f * tot / (float)out_f;
    }

    // Step 3: Vectorized 4-byte in-place FP8 update of A_rot[r, c].
    // In cosine-gated associative mode (`tau > 0`), A rows hold exact unit-norm
    // context keys so unrelated prompts stay strictly below `tau` (0 interference).
    if (gated_mode) {
        return;
    }
    const float inv_a_scale = (a_scale > 0.0f) ? (1.0f / a_scale) : 0.0f;
    const float lr_a_raw = lr * inv_a_scale;
    for (uint32_t r = wave; r < rank; r += 8u) {
        const float g_r = lr_a_raw * s_bt_e[r];
        uint8_t* __restrict__ arow = a_rot + (size_t)r * in_f;
        const bool a_vec4 = ((in_f & 3u) == 0u)
            && ((reinterpret_cast<uintptr_t>(arow) & 3u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_rot) & 15u) == 0u);
        if (a_vec4) {
            for (uint32_t q = lane; q < in_q; q += 32u) {
                const uint32_t c0 = q << 2;
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(arow + c0);
                const float4 xv = *reinterpret_cast<const float4*>(x_rot + c0);
                const uint8_t n0 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(a4, 0) - g_r * xv.x, rng, use_sr);
                const uint8_t n1 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(a4, 1) - g_r * xv.y, rng, use_sr);
                const uint8_t n2 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(a4, 2) - g_r * xv.z, rng, use_sr);
                const uint8_t n3 = ferrite_quant_e4m3_sr(__builtin_amdgcn_cvt_f32_fp8(a4, 3) - g_r * xv.w, rng, use_sr);
                *reinterpret_cast<uint32_t*>(arow + c0) =
                    (uint32_t)n0 | ((uint32_t)n1 << 8) | ((uint32_t)n2 << 16) | ((uint32_t)n3 << 24);
            }
        } else {
            for (uint32_t c = lane; c < in_f; c += 32u) {
                const float a_raw = __builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0);
                arow[c] = ferrite_quant_e4m3_sr(a_raw - g_r * x_rot[c], rng, use_sr);
            }
        }
    }
}

// ============================================================================
// Ferrite v0.3 Tier 2 — AQL-Resident Pre-LM-Head FP8 LoRA Side-Branch
// (`ferrite_lora_fp8_pre_lm_head_v1`, zero-spill, ~8.25 KiB LDS = 32 waves/CU).
//
// Runs directly inside precompiled HSA AQL PassTapes between `ExactFinalNorm`
// and `ExactLmHead`, modifying `[T, hidden]` int8 activations + per-128-group
// f32 scales IN-PLACE:
//   h' = h + scaling * (B_fp8 @ (A_fp8 @ h))
//
// Descriptor slot (`LIVE_TTT_DESC_SLOT`, 16 x u32):
//   desc[0]  a_off    (byte offset of A_fp8[rank, hidden] from side_base)
//   desc[1]  b_off    (byte offset of B_fp8[hidden, rank] from side_base)
//   desc[6]  scaling  (f32 bit pattern)
//   desc[7]  rank     (1..=64)
//   desc[8]  in_f     (== hidden)
//   desc[9]  out_f    (== hidden)
//   desc[12] a_scale  (f32 bit pattern)
//   desc[13] b_scale  (f32 bit pattern)
//   desc[14] flags    (bit 0 == 0 -> immediate no-op for bit-exact base parity)
//
// Updating A_fp8/B_fp8 via `ferrite_lora_fp8_ttt_update_v1` mutates VRAM
// in-place and flipping `desc[14]` takes effect on the very next token with
// ZERO AQL tape recompilations and ZERO steady-state allocations.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_fp8_pre_lm_head_v1(
    const uint32_t* __restrict__ desc,
    char* __restrict__ side_base,
    int8_t* __restrict__ norm_i8,
    float* __restrict__ norm_scales,
    uint32_t hidden,
    uint32_t n_tokens)
{
    if (desc == nullptr || side_base == nullptr || norm_i8 == nullptr || norm_scales == nullptr
        || n_tokens == 0u || blockIdx.x >= n_tokens) {
        return;
    }
    const uint32_t rank = desc[7];
    const uint32_t flags = desc[14];
    if (rank == 0u || rank > 64u || (flags & 1u) == 0u
        || hidden == 0u || hidden > 2048u || (hidden & 127u) != 0u) {
        return;
    }
    const uint32_t active_rows_raw = flags >> 16;
    const uint32_t active_rows = (active_rows_raw > 0u && active_rows_raw < rank) ? active_rows_raw : rank;
    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
    const float tau = __uint_as_float(desc[15]);
    const bool gated_mode = isfinite(tau) && (tau > 0.0f) && (tau < 0.99f);
    const float tau_hi = gated_mode ? fminf(tau + 0.03f, 0.99f) : 1.0f;
    const float inv_span = gated_mode ? (1.0f / fmaxf(tau_hi - tau, 1e-4f)) : 1.0f;
    if (!isfinite(scaling) || !isfinite(a_scale) || !isfinite(b_scale)) {
        return;
    }

    const uint8_t* __restrict__ a_fp8 = (const uint8_t*)(side_base + desc[0]);
    const uint8_t* __restrict__ b_fp8 = (const uint8_t*)(side_base + desc[1]);
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t groups = hidden >> 7;
    int8_t* __restrict__ x_i8_row = norm_i8 + (size_t)t * hidden;
    float* __restrict__ x_sc_row = norm_scales + (size_t)t * groups;

    __shared__ __align__(16) float s_x[2048];
    __shared__ float s_down[64];
    __shared__ float s_norm[8];
    __shared__ uint32_t s_any_hit;
    __shared__ uint32_t s_best_r;
    __shared__ float s_best_g;

    // Step 1: Dequantize norm_i8[t, 0..hidden] * norm_scales[t, g] into LDS s_x
    // while accumulating ||h||_2^2 for scale-invariant unit-hypersphere addressing.
    if (tid == 0u) {
        s_any_hit = 0u;
    }
    if (tid < rank) {
        s_down[tid] = 0.0f;
    }
    float local_norm_sq = 0.0f;
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const float v = (float)x_i8_row[c] * x_sc_row[c >> 7];
        s_x[c] = v;
        local_norm_sq = fmaf(v, v, local_norm_sq);
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        local_norm_sq += __shfl_down(local_norm_sq, off, 32);
    }
    if (lane == 0u) {
        s_norm[wave] = local_norm_sq;
    }
    __syncthreads();
    float tot_norm_sq = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        tot_norm_sq += s_norm[w];
    }
    const float inv_norm = rsqrtf(tot_norm_sq + 1e-12f);

    // Step 2: Cooperative Wave32 GEMV 1 — cosine-gated key match against active_rows.
    // Unrelated tokens with all similarities <= tau exit uniformly BEFORE touching
    // B_fp8, norm_i8, or norm_scales (bit-exact base model + zero DFlash2 impact).
    const float a_gain = a_scale * inv_norm;
    const uint32_t in_q16 = hidden >> 4;
    for (uint32_t r = wave; r < active_rows; r += 8u) {
        const uint8_t* __restrict__ arow = a_fp8 + (size_t)r * hidden;
        const bool vec16_ok = ((reinterpret_cast<uintptr_t>(arow) & 15u) == 0u);
        float acc = 0.0f;
        if (vec16_ok) {
            for (uint32_t q = lane; q < in_q16; q += 32u) {
                const uint32_t c0 = q << 4;
                const uint4 a16 = *reinterpret_cast<const uint4*>(arow + c0);
                const float4 x0 = *reinterpret_cast<const float4*>(s_x + c0);
                const float4 x1 = *reinterpret_cast<const float4*>(s_x + c0 + 4u);
                const float4 x2 = *reinterpret_cast<const float4*>(s_x + c0 + 8u);
                const float4 x3 = *reinterpret_cast<const float4*>(s_x + c0 + 12u);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 0), x0.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 1), x0.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 2), x0.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 3), x0.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 0), x1.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 1), x1.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 2), x1.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 3), x1.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 0), x2.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 1), x2.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 2), x2.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 3), x2.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 0), x3.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 1), x3.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 2), x3.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 3), x3.w, acc);
            }
        } else {
            for (uint32_t c = lane; c < hidden; c += 32u) {
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0), s_x[c], acc);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            acc += __shfl_down(acc, off, 32);
        }
        if (lane == 0u) {
            s_down[r] = acc * a_gain;
        }
    }
    __syncthreads();
    if (gated_mode) {
        if (tid == 0u) {
            uint32_t br = 0u;
            float bsim = -2.0f;
            for (uint32_t r = 0u; r < active_rows; ++r) {
                const float s = s_down[r];
                if (s > bsim) {
                    bsim = s;
                    br = r;
                }
            }
            if (bsim > tau) {
                s_best_r = br;
                s_best_g = (bsim >= tau_hi) ? 1.0f : ((bsim - tau) * inv_span);
                s_any_hit = 1u;
            } else {
                s_any_hit = 0u;
            }
        }
        __syncthreads();
        if (s_any_hit == 0u) {
            return;
        }
    }

    // Step 3: Cooperative Wave32 GEMV 2 + residual add + symmetric per-128-group
    // int8 requantization directly back into norm_i8 / norm_scales.
    const float out_gain = scaling * b_scale;
    const uint32_t br = gated_mode ? s_best_r : 0u;
    const float bg_out = gated_mode ? (out_gain * s_best_g) : 0.0f;
    const bool b_vec16 = ((rank & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(b_fp8) & 15u) == 0u);
    const bool b_vec4 = ((rank & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(b_fp8) & 3u) == 0u);
    for (uint32_t g = wave; g < groups; g += 8u) {
        const uint32_t c0 = (g << 7) + (lane << 2);
        float v0 = s_x[c0];
        float v1 = s_x[c0 + 1u];
        float v2 = s_x[c0 + 2u];
        float v3 = s_x[c0 + 3u];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint8_t* __restrict__ brow = b_fp8 + (size_t)(c0 + k) * rank;
            float d = 0.0f;
            if (gated_mode) {
                d = bg_out * __builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[br], 0);
            } else {
            float acc = 0.0f;
            if (b_vec16) {
                for (uint32_t j = 0u; j < rank; j += 16u) {
                    const uint4 b16 = *reinterpret_cast<const uint4*>(brow + j);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 0), s_down[j],       acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 1), s_down[j + 1u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 2), s_down[j + 2u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 3), s_down[j + 3u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 0), s_down[j + 4u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 1), s_down[j + 5u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 2), s_down[j + 6u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 3), s_down[j + 7u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 0), s_down[j + 8u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 1), s_down[j + 9u],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 2), s_down[j + 10u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 3), s_down[j + 11u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 0), s_down[j + 12u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 1), s_down[j + 13u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 2), s_down[j + 14u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 3), s_down[j + 15u], acc);
                }
            } else if (b_vec4) {
                for (uint32_t j = 0u; j < rank; j += 4u) {
                    const uint32_t b4 = *reinterpret_cast<const uint32_t*>(brow + j);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 0), s_down[j],      acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 1), s_down[j + 1u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 2), s_down[j + 2u], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 3), s_down[j + 3u], acc);
                }
            } else {
                for (uint32_t j = 0u; j < rank; ++j) {
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[j], 0), s_down[j], acc);
                }
            }
            d = out_gain * acc;
            }
            if (k == 0u) v0 += d;
            else if (k == 1u) v1 += d;
            else if (k == 2u) v2 += d;
            else v3 += d;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float new_scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) {
            x_sc_row[g] = new_scale;
        }
        const int32_t q0 = max(-127, min(127, __float2int_rn(v0 * inv_scale)));
        const int32_t q1 = max(-127, min(127, __float2int_rn(v1 * inv_scale)));
        const int32_t q2 = max(-127, min(127, __float2int_rn(v2 * inv_scale)));
        const int32_t q3 = max(-127, min(127, __float2int_rn(v3 * inv_scale)));
        const uint32_t packed =
            ((uint32_t)(uint8_t)(int8_t)q0)
            | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
            | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
            | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
        *reinterpret_cast<uint32_t*>(x_i8_row + c0) = packed;
    }
}

// ============================================================================
// VRAM-Resident AQL-Native Multi-Layer FP8 LoRA Side-Branch
// (`ferrite_lora_fp8_resident_v1`, zero-spill, ~17 KiB LDS).
//
// Eliminates all per-step host D2H/H2D roundtrips (`refill_lora_working_set`):
//   1. Reads FWHT-128-rotated `norm_i8` [T, in_f] + `norm_scales` [T, in_f/128]
//      directly from VRAM and dequantizes on-GPU into `s_x[4096]` LDS.
//   2. Reads each module's permanent VRAM-resident `A_rot_fp8` and `B_fp8` from
//      `side_base + desc[0]` / `side_base + desc[1]` (packed sequentially inside
//      the already-carved 35.09 MiB `lora_side_branch` plane, 0 extra VRAM).
//   3. Runs cooperative Wave32 128-bit FP8 GEMV 1 + GEMV 2 and folds directly
//      into `fold_base` (`qkv_bf16`, `qsa_k_bf16`, `qsa_v_bf16`, `hc_x_bf16`).
//
// Because zero host synchronization or per-step H2D is required, all 40 layers
// execute natively inside prewarmed HSA AQL PassTapes across prefill, decode,
// batched `C=4`, and DFlash2 speculative verify.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_fp8_resident_v1(
    const uint32_t* __restrict__ desc,
    const char* __restrict__ side_base,
    const int8_t* __restrict__ norm_i8,
    const float* __restrict__ norm_scales,
    uint32_t n_tokens)
{
    if (desc == nullptr || side_base == nullptr || norm_i8 == nullptr
        || norm_scales == nullptr || n_tokens == 0u) {
        return;
    }
    const uint32_t rank = desc[7];
    const uint32_t in_f = desc[8];
    const uint32_t out_f = desc[9];
    char* __restrict__ fold_base =
        (char*)(((uint64_t)desc[10] << 32) | (uint64_t)desc[3]);
    if (rank == 0u || in_f == 0u || in_f > 4096u || (in_f & 127u) != 0u
        || out_f == 0u || fold_base == nullptr) {
        return;
    }
    const uint32_t by = blockIdx.y;
    const uint32_t ny = gridDim.y;
    const uint32_t o_chunk = (((out_f + ny - 1u) / ny) + 31u) & ~31u;
    const uint32_t o_lo = by * o_chunk;
    const uint32_t o_hi = (o_lo + o_chunk < out_f) ? (o_lo + o_chunk) : out_f;
    if (o_lo >= out_f) {
        return;
    }

    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
    const uint8_t* __restrict__ a_rot = (const uint8_t*)(side_base + desc[0]);
    const uint8_t* __restrict__ b_rot = (const uint8_t*)(side_base + desc[1]);
    const uint32_t fold_pitch = desc[4];
    const uint32_t fold_f32 = desc[5];
    const uint32_t col_off = desc[11];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t groups = in_f >> 7;
    const float out_gain = scaling * b_scale;

    __shared__ __align__(16) float s_x[16][128];
    __shared__ float s_down[16][16];

    // Fast decode path (`n_tokens < 32`): 1 token per blockIdx.x, `ny = 8` CTAs/token
    // saturating all 64 CUs, zero `s_x` LDS staging, ONE single `__syncthreads()`!
    if (n_tokens < 32u) {
        const uint32_t t = blockIdx.x;
        if (t >= n_tokens) {
            return;
        }
        const int8_t* __restrict__ x_i8_row = norm_i8 + (size_t)t * in_f;
        const float* __restrict__ x_sc_row = norm_scales + (size_t)t * groups;
        const uint32_t in_q16 = in_f >> 4;
        float* __restrict__ down_flat = &s_down[0][0]; // 256 floats

        for (uint32_t base = 0u; base < rank; base += 256u) {
            const uint32_t cnt = (rank - base < 256u) ? (rank - base) : 256u;
            // Fuse rank pairs (r, r+8) so each 16-byte `norm_i8` load serves 2 rows in registers.
            uint32_t r = wave;
            for (; r + 8u < cnt; r += 16u) {
                const uint8_t* __restrict__ arow0 = a_rot + (size_t)(base + r) * in_f;
                const uint8_t* __restrict__ arow1 = a_rot + (size_t)(base + r + 8u) * in_f;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint32_t q = lane; q < in_q16; q += 32u) {
                    const uint32_t c0 = q << 4;
                    const float sc = x_sc_row[c0 >> 7];
                    const uint4 x16 = *reinterpret_cast<const uint4*>(x_i8_row + c0);
                    const uint4 a0 = *reinterpret_cast<const uint4*>(arow0 + c0);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(arow1 + c0);
                    float x0 = (float)(int8_t)(x16.x & 0xFFu) * sc;
                    float x1 = (float)(int8_t)((x16.x >> 8) & 0xFFu) * sc;
                    float x2 = (float)(int8_t)((x16.x >> 16) & 0xFFu) * sc;
                    float x3 = (float)(int8_t)((x16.x >> 24) & 0xFFu) * sc;
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.x, 0), x0, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.x, 0), x0, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.x, 1), x1, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.x, 1), x1, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.x, 2), x2, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.x, 2), x2, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.x, 3), x3, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.x, 3), x3, acc1);

                    x0 = (float)(int8_t)(x16.y & 0xFFu) * sc;
                    x1 = (float)(int8_t)((x16.y >> 8) & 0xFFu) * sc;
                    x2 = (float)(int8_t)((x16.y >> 16) & 0xFFu) * sc;
                    x3 = (float)(int8_t)((x16.y >> 24) & 0xFFu) * sc;
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.y, 0), x0, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.y, 0), x0, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.y, 1), x1, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.y, 1), x1, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.y, 2), x2, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.y, 2), x2, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.y, 3), x3, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.y, 3), x3, acc1);

                    x0 = (float)(int8_t)(x16.z & 0xFFu) * sc;
                    x1 = (float)(int8_t)((x16.z >> 8) & 0xFFu) * sc;
                    x2 = (float)(int8_t)((x16.z >> 16) & 0xFFu) * sc;
                    x3 = (float)(int8_t)((x16.z >> 24) & 0xFFu) * sc;
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.z, 0), x0, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.z, 0), x0, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.z, 1), x1, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.z, 1), x1, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.z, 2), x2, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.z, 2), x2, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.z, 3), x3, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.z, 3), x3, acc1);

                    x0 = (float)(int8_t)(x16.w & 0xFFu) * sc;
                    x1 = (float)(int8_t)((x16.w >> 8) & 0xFFu) * sc;
                    x2 = (float)(int8_t)((x16.w >> 16) & 0xFFu) * sc;
                    x3 = (float)(int8_t)((x16.w >> 24) & 0xFFu) * sc;
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.w, 0), x0, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.w, 0), x0, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.w, 1), x1, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.w, 1), x1, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.w, 2), x2, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.w, 2), x2, acc1);
                    acc0 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a0.w, 3), x3, acc0);
                    acc1 = fmaf(__builtin_amdgcn_cvt_f32_fp8(a1.w, 3), x3, acc1);
                }
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1) {
                    acc0 += __shfl_down(acc0, off, 32);
                    acc1 += __shfl_down(acc1, off, 32);
                }
                if (lane == 0u) {
                    down_flat[r] = acc0 * a_scale;
                    down_flat[r + 8u] = acc1 * a_scale;
                }
            }
            for (; r < cnt; r += 8u) {
                const uint8_t* __restrict__ arow = a_rot + (size_t)(base + r) * in_f;
                float acc = 0.0f;
                for (uint32_t q = lane; q < in_q16; q += 32u) {
                    const uint32_t c0 = q << 4;
                    const float sc = x_sc_row[c0 >> 7];
                    const uint4 x16 = *reinterpret_cast<const uint4*>(x_i8_row + c0);
                    const uint4 a16 = *reinterpret_cast<const uint4*>(arow + c0);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 0), (float)(int8_t)(x16.x & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 1), (float)(int8_t)((x16.x >> 8) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 2), (float)(int8_t)((x16.x >> 16) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 3), (float)(int8_t)((x16.x >> 24) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 0), (float)(int8_t)(x16.y & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 1), (float)(int8_t)((x16.y >> 8) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 2), (float)(int8_t)((x16.y >> 16) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 3), (float)(int8_t)((x16.y >> 24) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 0), (float)(int8_t)(x16.z & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 1), (float)(int8_t)((x16.z >> 8) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 2), (float)(int8_t)((x16.z >> 16) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 3), (float)(int8_t)((x16.z >> 24) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 0), (float)(int8_t)(x16.w & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 1), (float)(int8_t)((x16.w >> 8) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 2), (float)(int8_t)((x16.w >> 16) & 0xFFu) * sc, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 3), (float)(int8_t)((x16.w >> 24) & 0xFFu) * sc, acc);
                }
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1) {
                    acc += __shfl_down(acc, off, 32);
                }
                if (lane == 0u) {
                    down_flat[r] = acc * a_scale;
                }
            }
            __syncthreads();

            const bool b_vec16_rank = ((cnt & 15u) == 0u) && ((rank & 15u) == 0u)
                && ((reinterpret_cast<uintptr_t>(b_rot + base) & 15u) == 0u);
            for (uint32_t o = o_lo + tid; o < o_hi; o += 256u) {
                const uint32_t oc = col_off + o;
                const uint8_t* __restrict__ brow = b_rot + (size_t)o * rank + base;
                float acc = 0.0f;
                if (b_vec16_rank) {
                    for (uint32_t j = 0u; j < cnt; j += 16u) {
                        const uint4 b16 = *reinterpret_cast<const uint4*>(brow + j);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 0), down_flat[j],       acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 1), down_flat[j + 1u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 2), down_flat[j + 2u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 3), down_flat[j + 3u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 0), down_flat[j + 4u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 1), down_flat[j + 5u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 2), down_flat[j + 6u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 3), down_flat[j + 7u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 0), down_flat[j + 8u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 1), down_flat[j + 9u],  acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 2), down_flat[j + 10u], acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 3), down_flat[j + 11u], acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 0), down_flat[j + 12u], acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 1), down_flat[j + 13u], acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 2), down_flat[j + 14u], acc);
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 3), down_flat[j + 15u], acc);
                    }
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[j], 0), down_flat[j], acc);
                    }
                }
                const float scaled = out_gain * acc;
                if (fold_f32) {
                    float* __restrict__ frow = (float*)(fold_base + (size_t)t * fold_pitch * 4u);
                    frow[oc] += scaled;
                } else {
                    uint16_t* __restrict__ frow =
                        (uint16_t*)(fold_base + (size_t)t * fold_pitch * 2u);
                    frow[oc] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(frow[oc]) + scaled);
                }
            }
            if (base + 256u < rank) {
                __syncthreads();
            }
        }
        return;
    }

    // Wide prefill path (`n_tokens >= 32`): 16-token tiled K=128 LDS (`9 KiB` total),
    // reads each FP8 `A` and `B` weight ONCE across 16 tokens (`16x-64x` less VRAM BW).
    const uint32_t t0 = blockIdx.x * 16u;
    if (t0 >= n_tokens) {
        return;
    }
    const uint32_t bt = (n_tokens - t0 < 16u) ? (n_tokens - t0) : 16u;
    float4* __restrict__ sx4 = reinterpret_cast<float4*>(&s_x[0][0]);

    for (uint32_t r_base = 0u; r_base < rank; r_base += 16u) {
        const uint32_t cnt = (rank - r_base < 16u) ? (rank - r_base) : 16u;
        s_down[tid >> 4][tid & 15u] = 0.0f;
        __syncthreads();

        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t total_f4 = bt * 32u;
            for (uint32_t idx = tid; idx < total_f4; idx += 256u) {
                const uint32_t tk = idx >> 5;
                const uint32_t q = idx & 31u;
                const uint32_t tok = t0 + tk;
                const float sc = norm_scales[(size_t)tok * groups + g];
                const uint32_t c0 = (g << 7) | (q << 2);
                const uint32_t packed =
                    *reinterpret_cast<const uint32_t*>(norm_i8 + (size_t)tok * in_f + c0);
                float4 v;
                v.x = (float)(int8_t)(packed & 0xFFu) * sc;
                v.y = (float)(int8_t)((packed >> 8) & 0xFFu) * sc;
                v.z = (float)(int8_t)((packed >> 16) & 0xFFu) * sc;
                v.w = (float)(int8_t)((packed >> 24) & 0xFFu) * sc;
                sx4[idx] = v;
            }
            __syncthreads();

            for (uint32_t r = wave; r < cnt; r += 8u) {
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(
                    a_rot + (size_t)(r_base + r) * in_f + (g << 7) + (lane << 2));
                const float w0 = __builtin_amdgcn_cvt_f32_fp8(a4, 0);
                const float w1 = __builtin_amdgcn_cvt_f32_fp8(a4, 1);
                const float w2 = __builtin_amdgcn_cvt_f32_fp8(a4, 2);
                const float w3 = __builtin_amdgcn_cvt_f32_fp8(a4, 3);
                for (uint32_t tk = 0u; tk < bt; ++tk) {
                    const float4 xv = sx4[(tk << 5) | lane];
                    float acc = w0 * xv.x;
                    acc = fmaf(w1, xv.y, acc);
                    acc = fmaf(w2, xv.z, acc);
                    acc = fmaf(w3, xv.w, acc);
                    #pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1) {
                        acc += __shfl_down(acc, off, 32);
                    }
                    if (lane == 0u) {
                        s_down[tk][r] += acc;
                    }
                }
            }
            __syncthreads();
        }

        {
            const uint32_t tk = tid >> 4;
            const uint32_t r = tid & 15u;
            if (tk < bt && r < cnt) {
                s_down[tk][r] *= a_scale;
            }
        }
        __syncthreads();

        const bool b_vec16 = (cnt == 16u) && ((rank & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(b_rot + r_base) & 15u) == 0u);
        for (uint32_t o = o_lo + tid; o < o_hi; o += 256u) {
            const uint32_t oc = col_off + o;
            const uint8_t* __restrict__ brow = b_rot + (size_t)o * rank + r_base;
            if (b_vec16) {
                const uint4 b16 = *reinterpret_cast<const uint4*>(brow);
                for (uint32_t tk = 0u; tk < bt; ++tk) {
                    const float* d = &s_down[tk][0];
                    float acc = __builtin_amdgcn_cvt_f32_fp8(b16.x, 0) * d[0];
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 1), d[1],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 2), d[2],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.x, 3), d[3],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 0), d[4],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 1), d[5],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 2), d[6],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.y, 3), d[7],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 0), d[8],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 1), d[9],  acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 2), d[10], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.z, 3), d[11], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 0), d[12], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 1), d[13], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 2), d[14], acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b16.w, 3), d[15], acc);
                    const float scaled = out_gain * acc;
                    const uint32_t tok = t0 + tk;
                    if (fold_f32) {
                        float* __restrict__ frow = (float*)(fold_base + (size_t)tok * fold_pitch * 4u);
                        frow[oc] += scaled;
                    } else {
                        uint16_t* __restrict__ frow =
                            (uint16_t*)(fold_base + (size_t)tok * fold_pitch * 2u);
                        frow[oc] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(frow[oc]) + scaled);
                    }
                }
            } else {
                for (uint32_t tk = 0u; tk < bt; ++tk) {
                    const float* d = &s_down[tk][0];
                    float acc = 0.0f;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[j], 0), d[j], acc);
                    }
                    const float scaled = out_gain * acc;
                    const uint32_t tok = t0 + tk;
                    if (fold_f32) {
                        float* __restrict__ frow = (float*)(fold_base + (size_t)tok * fold_pitch * 4u);
                        frow[oc] += scaled;
                    } else {
                        uint16_t* __restrict__ frow =
                            (uint16_t*)(fold_base + (size_t)tok * fold_pitch * 2u);
                        frow[oc] = ferrite_f32_to_bf16(ferrite_bf16_to_f32(frow[oc]) + scaled);
                    }
                }
            }
        }
        if (r_base + 16u < rank) {
            __syncthreads();
        }
    }
}

// ============================================================================
// On-Card Multi-Layer Residual-Stream FP8 Micro-TTT (`ferrite_lora_fp8_resid_ttt_v1`)
// Zero-spill, ~8.5 KiB LDS, 100% HSA AQL-tape resident.
//
// Runs right after `ExactQsaOutProj` on top QSA layers (Layers 27, 31, 35, 39)
// BEFORE `ExactHcWriteResidual` folds `hc_x_bf16` [T, hidden] into `hc_stream`.
// Uses scale-invariant unit-L2 cosine-gated associative flat-top addressing:
//   - Immediate exit when `(desc[14] & 1) == 0` (bit-exact base model).
//   - Uniform workgroup early exit when all active cosine similarities <= tau
//     (zero B_fp8 read, zero hc_x_bf16 write, zero interference on 67K needles).
//   - When triggered, updates `hc_x_bf16` in-place so downstream transformer
//     layers (attention + MoE) propagate the learned shift end-to-end on-card
//     with zero PyTorch, zero backward pass, and zero second GPU.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_fp8_resid_ttt_v1(
    const uint32_t* __restrict__ desc,
    const char* __restrict__ side_base,
    uint16_t* __restrict__ hc_x_bf16,
    uint32_t hidden,
    uint32_t n_tokens)
{
    if (desc == nullptr || side_base == nullptr || hc_x_bf16 == nullptr
        || n_tokens == 0u || blockIdx.x >= n_tokens) {
        return;
    }
    const uint32_t rank = desc[7];
    const uint32_t flags = desc[14];
    if (rank == 0u || rank > 64u || (flags & 1u) == 0u
        || hidden == 0u || hidden > 2048u || (hidden & 127u) != 0u) {
        return;
    }
    const uint32_t active_rows_raw = flags >> 16;
    const uint32_t active_rows = (active_rows_raw > 0u && active_rows_raw < rank) ? active_rows_raw : rank;
    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
    const float tau = __uint_as_float(desc[15]);
    const bool gated_mode = isfinite(tau) && (tau > 0.0f) && (tau < 0.99f);
    const float tau_hi = gated_mode ? fminf(tau + 0.03f, 0.99f) : 1.0f;
    const float inv_span = gated_mode ? (1.0f / fmaxf(tau_hi - tau, 1e-4f)) : 1.0f;
    if (!isfinite(scaling) || !isfinite(a_scale) || !isfinite(b_scale) || fabsf(scaling) < 1e-7f) {
        return;
    }

    const uint8_t* __restrict__ a_fp8 = (const uint8_t*)(side_base + desc[0]);
    const uint8_t* __restrict__ b_fp8 = (const uint8_t*)(side_base + desc[1]);
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint16_t* __restrict__ row_bf16 = hc_x_bf16 + (size_t)t * hidden;

    __shared__ __align__(16) float s_x[2048];
    __shared__ float s_down[64];
    __shared__ float s_norm[8];
    __shared__ uint32_t s_any_hit;
    __shared__ uint32_t s_best_r;
    __shared__ float s_best_g;

    if (tid == 0u) {
        s_any_hit = 0u;
    }
    if (tid < rank) {
        s_down[tid] = 0.0f;
    }

    float local_norm_sq = 0.0f;
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const float v = ferrite_bf16_to_f32(row_bf16[c]);
        s_x[c] = v;
        local_norm_sq = fmaf(v, v, local_norm_sq);
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
        local_norm_sq += __shfl_down(local_norm_sq, off, 32);
    }
    if (lane == 0u) {
        s_norm[wave] = local_norm_sq;
    }
    __syncthreads();
    float tot_norm_sq = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        tot_norm_sq += s_norm[w];
    }
    const float inv_norm = rsqrtf(tot_norm_sq + 1e-12f);

    const float a_gain = a_scale * inv_norm;
    const uint32_t in_q16 = hidden >> 4;
    for (uint32_t r = wave; r < active_rows; r += 8u) {
        const uint8_t* __restrict__ arow = a_fp8 + (size_t)r * hidden;
        const bool vec16_ok = ((reinterpret_cast<uintptr_t>(arow) & 15u) == 0u);
        float acc = 0.0f;
        if (vec16_ok) {
            for (uint32_t q = lane; q < in_q16; q += 32u) {
                const uint32_t c0 = q << 4;
                const uint4 a16 = *reinterpret_cast<const uint4*>(arow + c0);
                const float4 x0 = *reinterpret_cast<const float4*>(s_x + c0);
                const float4 x1 = *reinterpret_cast<const float4*>(s_x + c0 + 4u);
                const float4 x2 = *reinterpret_cast<const float4*>(s_x + c0 + 8u);
                const float4 x3 = *reinterpret_cast<const float4*>(s_x + c0 + 12u);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 0), x0.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 1), x0.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 2), x0.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.x, 3), x0.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 0), x1.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 1), x1.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 2), x1.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.y, 3), x1.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 0), x2.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 1), x2.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 2), x2.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.z, 3), x2.w, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 0), x3.x, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 1), x3.y, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 2), x3.z, acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a16.w, 3), x3.w, acc);
            }
        } else {
            for (uint32_t c = lane; c < hidden; c += 32u) {
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0), s_x[c], acc);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            acc += __shfl_down(acc, off, 32);
        }
        if (lane == 0u) {
            const float sim = acc * a_gain;
            s_down[r] = sim;
            if (!gated_mode && fabsf(sim) > 1e-6f) {
                atomicOr(&s_any_hit, 1u);
            }
        }
    }
    __syncthreads();
    if (gated_mode) {
        if (tid == 0u) {
            uint32_t br = 0u;
            float bsim = -2.0f;
            for (uint32_t r = 0u; r < active_rows; ++r) {
                const float s = s_down[r];
                if (s > bsim) {
                    bsim = s;
                    br = r;
                }
            }
            if (bsim > tau) {
                s_best_r = br;
                s_best_g = (bsim >= tau_hi) ? 1.0f : ((bsim - tau) * inv_span);
                s_any_hit = 1u;
            } else {
                s_any_hit = 0u;
            }
        }
        __syncthreads();
    }
    if (s_any_hit == 0u) {
        return;
    }

    const float out_gain = scaling * b_scale;
    if (gated_mode) {
        const uint32_t br = s_best_r;
        const float bg_out = out_gain * s_best_g;
        for (uint32_t o = tid; o < hidden; o += 256u) {
            const uint8_t* __restrict__ brow = b_fp8 + (size_t)o * rank;
            const float d = bg_out * __builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[br], 0);
            row_bf16[o] = ferrite_f32_to_bf16(s_x[o] + d);
        }
        return;
    }
    const bool b_vec4 = ((active_rows & 3u) == 0u) && ((rank & 3u) == 0u);
    for (uint32_t o = tid; o < hidden; o += 256u) {
        const uint8_t* __restrict__ brow = b_fp8 + (size_t)o * rank;
        float acc = 0.0f;
        if (b_vec4 && ((reinterpret_cast<uintptr_t>(brow) & 3u) == 0u)) {
            for (uint32_t j = 0u; j < active_rows; j += 4u) {
                const uint32_t b4 = *reinterpret_cast<const uint32_t*>(brow + j);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 0), s_down[j], acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 1), s_down[j + 1u], acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 2), s_down[j + 2u], acc);
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(b4, 3), s_down[j + 3u], acc);
            }
        } else {
            for (uint32_t j = 0u; j < active_rows; ++j) {
                acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[j], 0), s_down[j], acc);
            }
        }
        row_bf16[o] = ferrite_f32_to_bf16(s_x[o] + out_gain * acc);
    }
}
