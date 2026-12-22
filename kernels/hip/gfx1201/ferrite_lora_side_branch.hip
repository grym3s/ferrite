#include "ferrite_common.h"

// Ferrite v0.3 Tier 2 — the on-device LoRA side branch (zero-spill).
//
// Two-GEMV apply over the FWHT-128-PRECOMPUTED A_rot / B_rot planes,
// matching `crates/ferrite-runtime/src/lora_apply.rs` exactly:
//   down  = A_rot @ x_rot          (GEMV 1, rank rows)
//   delta = scaling * (B_rot @ down) (GEMV 2, out_features rows)
// with the rotated delta accumulated into `out_delta` (the delta lands
// in the rotated plane exactly like the base weights it folds into).
//
// One workgroup per token (grid = [T, 1, 1], block 256). The rank
// dimension is tiled through a 256-float LDS buffer with UNIFORM
// barriers (the chunk-loop bounds depend only on `rank`, so every
// thread reaches every barrier — no divergence deadlock). Each output
// row is owned by exactly one thread (o = tid, tid + blockDim, ...),
// so the cross-chunk read-modify-write of `out_delta` is race-free.
//
// The per-module geometry rides a 8-word descriptor slot (indexed by
// the plan-tape step ordinal) inside the `lora_side_branch` scratch
// plane:
//   desc[0] a_rot_off   (f32 elements from the plane base)
//   desc[1] b_rot_off
//   desc[2] x_rot_off
//   desc[3] out_off
//   desc[4] scaling     (f32 bit pattern)
//   desc[5] rank
//   desc[6] in_features
//   desc[7] out_features
// A zero-filled descriptor (rank == 0) makes the kernel inert — the
// idle path never dispatches it at all (the plan tape carries no
// LoraSideBranch steps when no adapter is active).
extern "C" __global__ __launch_bounds__(256)
void ferrite_lora_side_branch_v1(
    const uint32_t* __restrict__ desc,
    float* __restrict__ side_base,
    uint32_t n_tokens)
{
    (void)n_tokens; // the grid covers the batch width (grid.x = T).
    const uint32_t rank = desc[5];
    if (rank == 0u) {
        return; // inert: zero-filled descriptor (no adapter uploaded).
    }
    const float scaling = __uint_as_float(desc[4]);
    const uint32_t in_f = desc[6];
    const uint32_t out_f = desc[7];
    const float* __restrict__ a_rot = side_base + desc[0];
    const float* __restrict__ b_rot = side_base + desc[1];
    const float* __restrict__ x_rot = side_base + desc[2];
    float* __restrict__ out_delta = side_base + desc[3];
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
        // GEMV 2: out_delta[t, o] += scaling * dot(B_rot[o, base..], down).
        for (uint32_t o = threadIdx.x; o < out_f; o += blockDim.x) {
            const float* __restrict__ brow = b_rot + o * rank + base;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < cnt; ++j) {
                acc += brow[j] * down[j];
            }
            out_delta[t * out_f + o] += scaling * acc;
        }
        __syncthreads();
    }
}