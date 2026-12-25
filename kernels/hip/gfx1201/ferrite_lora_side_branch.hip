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
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float* __restrict__ xrow = x_rot + (size_t)t * in_f;

    __shared__ float down[256];

    for (uint32_t base = 0u; base < rank; base += 256u) {
        const uint32_t cnt = (rank - base < 256u) ? (rank - base) : 256u;
        // Cooperative Wave32 GEMV 1: all 8 waves (256 threads) participate.
        // Wave `w` owns rows r = w, w+8, ... and all 32 lanes coalesce across `in_f`.
        const uint32_t in_q = in_f >> 2;
        for (uint32_t r = wave; r < cnt; r += 8u) {
            const uint8_t* __restrict__ arow = a_rot + (size_t)(base + r) * in_f;
            const bool vec4_ok = ((in_f & 3u) == 0u)
                && ((reinterpret_cast<uintptr_t>(arow) & 3u) == 0u)
                && ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u);
            float acc = 0.0f;
            if (vec4_ok) {
                for (uint32_t q = lane; q < in_q; q += 32u) {
                    const uint32_t c0 = q << 2;
                    const uint32_t a4 = *(const uint32_t*)(arow + c0);
                    const float4 xv = *(const float4*)(xrow + c0);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 0), xv.x, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 1), xv.y, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 2), xv.z, acc);
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8(a4, 3), xv.w, acc);
                }
            } else {
                for (uint32_t c = lane; c < in_f; c += 32u) {
                    acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0), xrow[c], acc);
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

        // GEMV 2 + fold into target plane (bf16 or f32) with vectorized 4-byte E4M3 loads.
        const float out_gain = scaling * b_scale;
        for (uint32_t o = threadIdx.x; o < out_f; o += 256u) {
            const uint32_t oc = col_off + o;
            const uint8_t* __restrict__ brow = b_rot + (size_t)o * rank + base;
            const bool b_vec4 = ((cnt & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(brow) & 3u) == 0u);
            float acc = 0.0f;
            if (b_vec4) {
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
        __syncthreads();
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
    const float scaling = __uint_as_float(desc[6]);
    const float a_scale = __uint_as_float(desc[12]);
    const float b_scale = __uint_as_float(desc[13]);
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

    // Step 1: Cooperative Wave32 forward down[r] = a_scale * dot(A_fp8[r, :], x_rot[:]).
    const uint32_t in_q = in_f >> 2;
    for (uint32_t r = wave; r < rank; r += 8u) {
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
    if (tid < rank) {
        s_bt_e[tid] = 0.0f;
    }
    __syncthreads();

    // Step 2: Forward B, residual e[o], loss, s_bt_e[r], and in-place FP8 B update.
    // Using LDS atomicAdd on s_bt_e[r] avoids any per-thread float[64] array -> 0 VGPR spills.
    const float out_gain = scaling * b_scale;
    const float inv_b_scale = (b_scale > 0.0f) ? (1.0f / b_scale) : 0.0f;
    const float lr_b_raw = lr * scaling * inv_b_scale;
    uint32_t rng = step_seed ^ (tid * 2654435761u + 0x9e3779b9u);
    if (rng == 0u) {
        rng = 0x6d2b79f5u;
    }

    float local_loss = 0.0f;
    for (uint32_t o = tid; o < out_f; o += 256u) {
        uint8_t* __restrict__ brow = b_rot + (size_t)o * rank;
        float acc = 0.0f;
        for (uint32_t r = 0u; r < rank; ++r) {
            acc = fmaf(__builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[r], 0), s_down[r], acc);
        }
        const float e = out_gain * acc - target_delta_rot[o];
        local_loss = fmaf(e, e, local_loss);
        const float ge_b = out_gain * e;
        const float ge_step = lr_b_raw * e;
        for (uint32_t r = 0u; r < rank; ++r) {
            const float b_raw = __builtin_amdgcn_cvt_f32_fp8((uint32_t)brow[r], 0);
            atomicAdd(&s_bt_e[r], ge_b * b_raw);
            const float b_new = b_raw - ge_step * s_down[r];
            brow[r] = ferrite_quant_e4m3_sr(b_new, rng, use_sr);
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

    // Step 3: In-place FP8 update of A_rot[r, c] using s_bt_e[r] * x_rot[c].
    const float inv_a_scale = (a_scale > 0.0f) ? (1.0f / a_scale) : 0.0f;
    const float lr_a_raw = lr * inv_a_scale;
    for (uint32_t r = wave; r < rank; r += 8u) {
        const float g_r = lr_a_raw * s_bt_e[r];
        uint8_t* __restrict__ arow = a_rot + (size_t)r * in_f;
        for (uint32_t c = lane; c < in_f; c += 32u) {
            const float a_raw = __builtin_amdgcn_cvt_f32_fp8((uint32_t)arow[c], 0);
            const float a_new = a_raw - g_r * x_rot[c];
            arow[c] = ferrite_quant_e4m3_sr(a_new, rng, use_sr);
        }
    }
}
