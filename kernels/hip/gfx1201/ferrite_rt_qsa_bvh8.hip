#include "ferrite_common.h"

// ============================================================================
// Module #2: RT-QSA — Direct-HIP RDNA 4 Hardware BVH8 Sparse Attention Indexer
// (`ferrite_rt_qsa_bvh8_select_top512_v1`, zero-spill, Wave32 gfx1201).
//
// Features:
// - Single-3D OR 6-D Dual-Orthogonal Hardware BVH8 (`Tree A [PCA 0..2] ∩
//   Tree B [PCA 3..5]`) in the EXACT same 62.6 KiB LDS budget (`0` extra LDS).
// - Parallel LIFO DFS stack (`stack[2048]`, `batch <= 128` -> max stack <= 1,408
//   even on 100% traversal of 655,360 tokens / 163,840 pages at R=1.00).
// - Zero-truncation buffered streaming Top-512 with 256-word zero-superblock
//   fast-skip and ONE unified score + 3-pass radix body (minimal VGPRs, 0 spills).
// ============================================================================

namespace {

constexpr uint32_t kRtQsaBudget       = 512u;
constexpr uint32_t kRtQsaHeadDim      = 128u;
constexpr uint32_t kRtQsaMaxPagesMask = 163840u; // 655,360 tokens / 4 slots
constexpr uint32_t kRtQsaSeenWords    = kRtQsaMaxPagesMask / 32u; // 5120 u32 = 20 KiB
constexpr uint32_t kRtQsaStackCap     = 2048u;   // 8 KiB LIFO DFS stack (batch<=128 -> <=1408 max)
constexpr uint32_t kRtQsaDfsBatch     = 128u;    // guarantees <= 1,408 stack peak on 655K 8-ary tree
constexpr uint32_t kRtQsaChunkCap     = 3584u;   // 512 carry + 96*32=3072 new = 3584 exact (62.6 KiB LDS!)
constexpr uint32_t kRtQsaWordChunk    = 96u;     // <= 3072 set bits per streaming chunk
constexpr uint32_t kRtQsaSinkPages    = 16u;     // always keep first 64 tokens
constexpr uint32_t kRtQsaLocalWindow  = 64u;     // always keep recent 256 tokens

typedef float        f32x3  __attribute__((ext_vector_type(3)));
typedef unsigned int u32x4  __attribute__((ext_vector_type(4)));
typedef unsigned int u32x10 __attribute__((ext_vector_type(10)));

struct __attribute__((packed)) Gfx12BoxChild {
    uint32_t dword0;
    uint32_t dword1;
    uint32_t dword2;
};

struct __attribute__((packed, aligned(128))) Gfx12BoxNode {
    uint32_t internal_base_id;
    uint32_t primitive_base_id;
    uint32_t parent_id;
    float    origin[3];
    uint32_t child_count_exponents;
    uint32_t obb_matrix_index;
    Gfx12BoxChild children[8];
};
static_assert(sizeof(Gfx12BoxNode) == 128, "Gfx12BoxNode must be 128 bytes");

__device__ __forceinline__ u32x4 rt_qsa_bvh8_desc() {
    const uint64_t bvh_size = 1ULL << 42;
    const uint32_t d0 = 0u;
    const uint32_t d1 = (1u << (52 - 32)) | (1u << (63 - 32));
    const uint32_t d2 = static_cast<uint32_t>((bvh_size - 1ULL) & 0xFFFFFFFFu);
    const uint32_t d3 = static_cast<uint32_t>((bvh_size - 1ULL) >> 32)
                      | (1u << (115 - 96)) // compressed_format_en (GFX12 BVH8)
                      | (1u << (117 - 96)) // wide_sort_en
                      | (1u << (118 - 96)) // instance_en
                      | (1u << (119 - 96)) // pointer_flags
                      | (1u << (120 - 96)) // triangle_return_mode
                      | (1u << 31);        // valid
    return u32x4{d0, d1, d2, d3};
}

__device__ __forceinline__ uint64_t rt_qsa_ptr_to_bvh_base(const void* ptr) {
    const uint64_t bvh_size = 1ULL << 42;
    return (reinterpret_cast<uint64_t>(ptr) >> 3) & ((bvh_size - 1ULL) << 3);
}

__device__ __forceinline__ uint32_t rt_qsa_score_to_key(float sc) {
    return (sc > 0.0f) ? __float_as_uint(sc) : 0u;
}

__device__ __forceinline__ float halfwave16_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float dot8_bf16_u4_f32(
    const uint4 qv,
    float k0, float k1, float k2, float k3,
    float k4, float k5, float k6, float k7
) {
    float acc = ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x & 0xFFFFu)) * k0;
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.x >> 16u)), k1, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y & 0xFFFFu)), k2, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.y >> 16u)), k3, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.z & 0xFFFFu)), k4, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.z >> 16u)), k5, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.w & 0xFFFFu)), k6, acc);
    acc = fmaf(ferrite_bf16_to_f32(static_cast<uint16_t>(qv.w >> 16u)), k7, acc);
    return acc;
}

__device__ __forceinline__ uint32_t rt_qsa_wave_prefix_u32(uint32_t x, uint32_t lane) {
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x111, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x112, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x114, 0xF, 0xF, true));
    x += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(x), 0x118, 0xF, 0xF, true));
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 15));
    return (lane >= 16u) ? (x + lo) : x;
}

__device__ __forceinline__ uint32_t rt_qsa_block_excl_scan_256(
    uint32_t v,
    uint32_t* s_ws,
    uint32_t& total
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t inc = rt_qsa_wave_prefix_u32(v, lane);
    if (lane == 31u) s_ws[wave] = inc;
    __syncthreads();
    if (wave == 0u) {
        const uint32_t w = (lane < 8u) ? s_ws[lane] : 0u;
        const uint32_t wi = rt_qsa_wave_prefix_u32(w, lane);
        if (lane < 8u) s_ws[lane] = wi - w;
        if (lane == 7u) s_ws[8] = wi;
    }
    __syncthreads();
    const uint32_t r = s_ws[wave] + inc - v;
    total = s_ws[8];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void rt_qsa_find_digit_2048_256t(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_ws,
    uint32_t& s_need,
    uint32_t& s_digit
) {
    const uint32_t need = s_need;
    const uint32_t b_hi = 2047u - tid * 8u;
    uint32_t c[8];
    uint32_t sum8 = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        c[k] = s_hist[b_hi - k];
        sum8 += c[k];
    }
    uint32_t total;
    const uint32_t above = rt_qsa_block_excl_scan_256(sum8, s_ws, total);
    if (sum8 != 0u && above < need && need <= above + sum8) {
        uint32_t run = above;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (c[k] != 0u && run < need && need <= run + c[k]) {
                s_digit = b_hi - k;
                s_need = need - run;
                break;
            }
            run += c[k];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void rt_qsa_find_digit_1024_256t(
    uint32_t tid,
    const uint32_t* s_hist,
    uint32_t* s_ws,
    uint32_t& s_need,
    uint32_t& s_digit
) {
    const uint32_t need = s_need;
    const uint32_t b_hi = 1023u - tid * 4u;
    uint32_t c[4];
    uint32_t sum4 = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        c[k] = s_hist[b_hi - k];
        sum4 += c[k];
    }
    uint32_t total;
    const uint32_t above = rt_qsa_block_excl_scan_256(sum4, s_ws, total);
    if (sum4 != 0u && above < need && need <= above + sum4) {
        uint32_t run = above;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (c[k] != 0u && run < need && need <= run + c[k]) {
                s_digit = b_hi - k;
                s_need = need - run;
                break;
            }
            run += c[k];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void rt_qsa_project_and_traverse_tree(
    uint32_t tid,
    uint32_t hw_id,
    uint32_t h_lane,
    const uint4 s_q[4][16],
    const Gfx12BoxNode* __restrict__ bvh,
    const uint32_t* __restrict__ leaf_to_page,
    const float* __restrict__ proj3_f32,
    uint32_t n_indexed_pages,
    uint32_t n_complete,
    float s_rays[5][3],
    uint32_t* s_stack,
    uint32_t& s_top,
    uint32_t* s_seen_dst
) {
    if (n_indexed_pages == 0u || bvh == nullptr || leaf_to_page == nullptr || proj3_f32 == nullptr) {
        return;
    }
    if (hw_id < 5u) {
        float a[8];
        if (hw_id == 0u) {
            const uint4 q0 = s_q[0][h_lane];
            const uint4 q1 = s_q[1][h_lane];
            const uint4 q2 = s_q[2][h_lane];
            const uint4 q3 = s_q[3][h_lane];
            a[0] = ferrite_bf16_to_f32(q0.x & 0xFFFFu) + ferrite_bf16_to_f32(q1.x & 0xFFFFu)
                 + ferrite_bf16_to_f32(q2.x & 0xFFFFu) + ferrite_bf16_to_f32(q3.x & 0xFFFFu);
            a[1] = ferrite_bf16_to_f32(q0.x >> 16u) + ferrite_bf16_to_f32(q1.x >> 16u)
                 + ferrite_bf16_to_f32(q2.x >> 16u) + ferrite_bf16_to_f32(q3.x >> 16u);
            a[2] = ferrite_bf16_to_f32(q0.y & 0xFFFFu) + ferrite_bf16_to_f32(q1.y & 0xFFFFu)
                 + ferrite_bf16_to_f32(q2.y & 0xFFFFu) + ferrite_bf16_to_f32(q3.y & 0xFFFFu);
            a[3] = ferrite_bf16_to_f32(q0.y >> 16u) + ferrite_bf16_to_f32(q1.y >> 16u)
                 + ferrite_bf16_to_f32(q2.y >> 16u) + ferrite_bf16_to_f32(q3.y >> 16u);
            a[4] = ferrite_bf16_to_f32(q0.z & 0xFFFFu) + ferrite_bf16_to_f32(q1.z & 0xFFFFu)
                 + ferrite_bf16_to_f32(q2.z & 0xFFFFu) + ferrite_bf16_to_f32(q3.z & 0xFFFFu);
            a[5] = ferrite_bf16_to_f32(q0.z >> 16u) + ferrite_bf16_to_f32(q1.z >> 16u)
                 + ferrite_bf16_to_f32(q2.z >> 16u) + ferrite_bf16_to_f32(q3.z >> 16u);
            a[6] = ferrite_bf16_to_f32(q0.w & 0xFFFFu) + ferrite_bf16_to_f32(q1.w & 0xFFFFu)
                 + ferrite_bf16_to_f32(q2.w & 0xFFFFu) + ferrite_bf16_to_f32(q3.w & 0xFFFFu);
            a[7] = ferrite_bf16_to_f32(q0.w >> 16u) + ferrite_bf16_to_f32(q1.w >> 16u)
                 + ferrite_bf16_to_f32(q2.w >> 16u) + ferrite_bf16_to_f32(q3.w >> 16u);
        } else {
            const uint4 qh = s_q[hw_id - 1u][h_lane];
            a[0] = ferrite_bf16_to_f32(qh.x & 0xFFFFu);
            a[1] = ferrite_bf16_to_f32(qh.x >> 16u);
            a[2] = ferrite_bf16_to_f32(qh.y & 0xFFFFu);
            a[3] = ferrite_bf16_to_f32(qh.y >> 16u);
            a[4] = ferrite_bf16_to_f32(qh.z & 0xFFFFu);
            a[5] = ferrite_bf16_to_f32(qh.z >> 16u);
            a[6] = ferrite_bf16_to_f32(qh.w & 0xFFFFu);
            a[7] = ferrite_bf16_to_f32(qh.w >> 16u);
        }
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        const float* p0 = proj3_f32 + 0u   + h_lane * 8u;
        const float* p1 = proj3_f32 + 128u + h_lane * 8u;
        const float* p2 = proj3_f32 + 256u + h_lane * 8u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            rx = fmaf(a[k], p0[k], rx);
            ry = fmaf(a[k], p1[k], ry);
            rz = fmaf(a[k], p2[k], rz);
        }
        rx = halfwave16_reduce_sum(rx);
        ry = halfwave16_reduce_sum(ry);
        rz = halfwave16_reduce_sum(rz);
        if (h_lane == 0u) {
            const float inv = rsqrtf(rx * rx + ry * ry + rz * rz + 1e-12f);
            s_rays[hw_id][0] = rx * inv;
            s_rays[hw_id][1] = ry * inv;
            s_rays[hw_id][2] = rz * inv;
        }
    }
    __syncthreads();

    const uint64_t bvh_base = rt_qsa_ptr_to_bvh_base(bvh);
    const u32x4 desc = rt_qsa_bvh8_desc();
    const f32x3 dir = {1.0f, 1e-6f, 1e-6f};
    const float t_max = 1e-5f;

    uint32_t cast_mask = 1u;
    for (uint32_t r = 1u; r < 5u; ++r) {
        const float ox = s_rays[r][0], oy = s_rays[r][1], oz = s_rays[r][2];
        bool covered = false;
        for (uint32_t prev = 0u; prev < r; ++prev) {
            if (((cast_mask >> prev) & 1u) == 0u) continue;
            const float dp = ox * s_rays[prev][0] + oy * s_rays[prev][1] + oz * s_rays[prev][2];
            if (dp > 0.70f) {
                covered = true;
                break;
            }
        }
        if (!covered) cast_mask |= (1u << r);
    }

    // Uniform-Ray Cooperative `batch=128` BVH8 LIFO DFS: keeping `orig`/`dir` uniform
    // across all 32 lanes of each Wave32 avoids hardware ray-box divergence on RDNA 4!
    for (uint32_t r = 0u; r < 5u; ++r) {
        if (((cast_mask >> r) & 1u) == 0u) continue;
        const f32x3 orig = {s_rays[r][0], s_rays[r][1], s_rays[r][2]};
        if (tid == 0u) {
            s_stack[0] = 5u;
            s_top = 1u;
        }
        __syncthreads();

        while (true) {
            const uint32_t top = s_top;
            if (top == 0u) break;
            const uint32_t batch = (top < kRtQsaDfsBatch) ? top : kRtQsaDfsBatch;
            const uint32_t base = top - batch;
            const uint32_t my_node = (tid < batch)
                ? s_stack[base + tid]
                : 0xFFFFFFFFu;
            __syncthreads();
            if (tid == 0u) s_top = base;
            __syncthreads();

            if (my_node != 0xFFFFFFFFu) {
                f32x3 out_o = orig;
                f32x3 out_d = dir;
                const u32x10 res = __builtin_amdgcn_image_bvh8_intersect_ray(
                    bvh_base, t_max, static_cast<unsigned char>(0xFFu),
                    orig, dir, my_node, desc, &out_o, &out_d);

                uint32_t int_nodes[8];
                uint32_t n_int = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t cid = res[i];
                    if (cid == 0xFFFFFFFFu) continue;
                    if ((cid & 7u) == 5u) {
                        int_nodes[n_int++] = cid;
                    } else {
                        const uint32_t leaf_idx = cid >> 4;
                        if (leaf_idx < n_indexed_pages) {
                            const uint32_t page_id = leaf_to_page[leaf_idx];
                            if (page_id < n_complete) {
                                atomicOr(&s_seen_dst[page_id >> 5], 1u << (page_id & 31u));
                            }
                        }
                    }
                }
                if (n_int > 0u) {
                    const uint32_t pos_s = atomicAdd(&s_top, n_int);
                    for (uint32_t k = 0u; k < n_int; ++k) {
                        if (pos_s + k < kRtQsaStackCap) {
                            s_stack[pos_s + k] = int_nodes[k];
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0u && s_top > kRtQsaStackCap) {
                s_top = kRtQsaStackCap;
            }
            __syncthreads();
        }
    }
}

} // namespace

// Grid: (tok_per_seq, C, 1), Block: 256 (16 half-waves of 16 lanes).
// Optional 6-D dual-orthogonal mode: pass non-null `bvh_b`, `leaf_to_page_b`, `proj3_b_f32`
// (orthogonal PCA dims 3..5) to intersect `Tree A ∩ Tree B` with zero extra LDS bytes.
extern "C" __global__ __launch_bounds__(256, 1)
void ferrite_rt_qsa_bvh8_select_top512_v1(
    const Gfx12BoxNode* __restrict__ bvh,         // [n_nodes_a] 128B GFX12 BVH8 tree A (PCA 0..2)
    const uint32_t* __restrict__ leaf_to_page,    // [n_indexed_pages] leaf_idx -> logical page (A)
    const float* __restrict__ proj3_f32,          // [3, 128] unit-sphere 3D subspace basis (A)
    const uint16_t* __restrict__ q_bf16,          // [C * tok_per_seq, 4, 128]
    const uint16_t* __restrict__ blk_k_bf16,      // [pool_pages, 128]
    const uint32_t* __restrict__ positions,       // [C * tok_per_seq]
    const uint32_t* __restrict__ page_table,      // optional [carved_ns, pt_stride]
    const StepControlSlot* __restrict__ ctrl,     // optional slot map in ctrl->flags
    int32_t* __restrict__ selected_pages,         // [C * tok_per_seq, 512]
    uint32_t* __restrict__ num_sel_pages,         // [C * tok_per_seq]
    uint32_t* __restrict__ debug_cand_counts,     // optional [C * tok_per_seq]
    uint32_t pt_stride,
    uint32_t n_indexed_pages,
    uint32_t tok_per_seq,
    const Gfx12BoxNode* __restrict__ bvh_b,       // optional [n_nodes_b] tree B (PCA 3..5)
    const uint32_t* __restrict__ leaf_to_page_b,  // optional [n_indexed_pages] (B)
    const float* __restrict__ proj3_b_f32         // optional [3, 128] subspace basis (B)
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t hw_id = tid >> 4;
    const uint32_t h_lane = tid & 15u;
    const uint32_t batch_idx = __builtin_amdgcn_readfirstlane(ferrite_block_y());
    const uint32_t tok_local = blockIdx.x;
    if (tok_per_seq == 0u || tok_local >= tok_per_seq
        || q_bf16 == nullptr || blk_k_bf16 == nullptr || positions == nullptr
        || selected_pages == nullptr || num_sel_pages == nullptr) {
        return;
    }

    const uint64_t tok = static_cast<uint64_t>(batch_idx) * tok_per_seq + tok_local;
    const uint32_t pos = __builtin_amdgcn_readfirstlane(positions[tok]);
    const uint32_t total_pages = (pos >> 2) + 1u;
    const uint32_t n_complete_raw = (pos + 1u) >> 2;
    const uint32_t n_complete = (n_complete_raw < kRtQsaMaxPagesMask)
        ? n_complete_raw
        : kRtQsaMaxPagesMask;
    int32_t* dst = selected_pages + tok * kRtQsaBudget;

    if (total_pages <= kRtQsaBudget) {
        for (uint32_t p = tid; p < total_pages; p += 256u) {
            dst[p] = static_cast<int32_t>(p);
        }
        if (tid == 0u) {
            num_sel_pages[tok] = total_pages;
            if (debug_cand_counts != nullptr) debug_cand_counts[tok] = n_complete;
        }
        return;
    }

    const bool has_tail = ((pos & 3u) != 3u);
    const uint32_t keep = has_tail ? (kRtQsaBudget - 1u) : kRtQsaBudget;
    const uint32_t slot = (page_table != nullptr && ctrl != nullptr)
        ? __builtin_amdgcn_readfirstlane(ferrite_ctrl_slot_id(ctrl, batch_idx))
        : batch_idx;
    const uint32_t* __restrict__ pt = (page_table != nullptr)
        ? (page_table + static_cast<uint64_t>(slot) * pt_stride)
        : nullptr;

    // Phase-reused static LDS (~62.6 KiB <= 64 KiB CU limit, 0 spills, ZERO truncation).
    // `u_lds.bvh` (28 KiB) aliases `u_lds.sel` (40 KiB) across strict phase barriers.
    __shared__ alignas(16) uint4 s_q[4][16];      //  1 KiB: 4 heads x 128 BF16
    __shared__ float    s_rays[5][3];             // ray 0 = merged q_sum; rays 1..4 = per-head
    __shared__ uint32_t s_seen[kRtQsaSeenWords];  // 20 KiB: persistent deduplicated hit bitmap
    __shared__ uint32_t s_ws[16];
    __shared__ uint32_t s_top;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_digit;
    __shared__ union {
        struct {
            uint32_t stack[kRtQsaStackCap];       //  8 KiB LIFO DFS stack
            uint32_t seen_b[kRtQsaSeenWords];     // 20 KiB Tree-B bitmap (6-D intersection!)
        } bvh;
        struct {
            uint32_t cands[kRtQsaChunkCap];       // 14 KiB (0..n_carry + new chunk <= 3584)
            uint32_t keys[kRtQsaChunkCap];        // 14 KiB
            uint32_t hist[2048];                  //  8 KiB
            uint32_t top_cands[kRtQsaBudget];     //  2 KiB
            uint32_t top_keys[kRtQsaBudget];      //  2 KiB
        } sel;
    } u_lds;

    if (tid < 64u) {
        const uint32_t h = tid >> 4;
        const uint32_t c = tid & 15u;
        s_q[h][c] = *reinterpret_cast<const uint4*>(
            q_bf16 + tok * 512u + h * 128u + c * 8u);
    }
    const uint32_t n_words = (n_complete + 31u) >> 5;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        s_seen[w] = 0u;
    }
    __syncthreads();

    // Step 2A: Traverse primary 3-D Hardware BVH8 (PCA dims 0..2) into `s_seen`.
    rt_qsa_project_and_traverse_tree(
        tid, hw_id, h_lane, s_q, bvh, leaf_to_page, proj3_f32,
        n_indexed_pages, n_complete, s_rays, u_lds.bvh.stack, s_top, s_seen);

    // Step 2B (optional 6-D Dual-Orthogonal Mode): traverse orthogonal Tree B (PCA dims 3..5)
    // into `u_lds.bvh.seen_b` and intersect `s_seen &= seen_b` before adding sinks/local window.
    if (bvh_b != nullptr && leaf_to_page_b != nullptr && proj3_b_f32 != nullptr && n_indexed_pages > 0u) {
        for (uint32_t w = tid; w < n_words; w += 256u) {
            u_lds.bvh.seen_b[w] = 0u;
        }
        __syncthreads();
        rt_qsa_project_and_traverse_tree(
            tid, hw_id, h_lane, s_q, bvh_b, leaf_to_page_b, proj3_b_f32,
            n_indexed_pages, n_complete, s_rays, u_lds.bvh.stack, s_top, u_lds.bvh.seen_b);
        for (uint32_t w = tid; w < n_words; w += 256u) {
            s_seen[w] &= u_lds.bvh.seen_b[w];
        }
        __syncthreads();
    }

    // Always retain attention sinks (0..16), local sliding window (64 pages),
    // and any newly appended unindexed tail pages `[n_indexed_pages .. n_complete)`
    // so multi-turn follow-ups stay exact without rebuilding the BVH8 every turn.
    if (tid < kRtQsaSinkPages && tid < n_complete) {
        atomicOr(&s_seen[tid >> 5], 1u << (tid & 31u));
    }
    if (tid < kRtQsaLocalWindow) {
        const uint32_t loc_base = (n_complete > kRtQsaLocalWindow) ? (n_complete - kRtQsaLocalWindow) : 0u;
        const uint32_t p = loc_base + tid;
        if (p < n_complete) {
            atomicOr(&s_seen[p >> 5], 1u << (p & 31u));
        }
    }
    if (n_indexed_pages > 0u && n_complete > n_indexed_pages) {
        for (uint32_t p = n_indexed_pages + tid; p < n_complete; p += 256u) {
            atomicOr(&s_seen[p >> 5], 1u << (p & 31u));
        }
    }
    __syncthreads();

    // Step 3: Exact deduplicated hit count across `s_seen`.
    const uint32_t wpt = (n_words + 255u) >> 8;
    const uint32_t w_lo = tid * wpt;
    const uint32_t w_hi = min(w_lo + wpt, n_words);
    uint32_t my_tot = 0u;
    for (uint32_t w = w_lo; w < w_hi; ++w) {
        my_tot += __popc(s_seen[w]);
    }
    uint32_t tot_cand = 0u;
    uint32_t fast_out_pos = rt_qsa_block_excl_scan_256(my_tot, s_ws, tot_cand);
    if (tid == 0u && debug_cand_counts != nullptr) {
        debug_cand_counts[tok] = tot_cand;
    }

    if (tot_cand <= keep) {
        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t mask = s_seen[w];
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                mask &= (mask - 1u);
                dst[fast_out_pos++] = static_cast<int32_t>((w << 5) | bit);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t out_n = tot_cand;
            if (has_tail && out_n < kRtQsaBudget) {
                dst[out_n++] = static_cast<int32_t>(pos >> 2);
            }
            num_sel_pages[tok] = out_n;
        }
        return;
    }

    // Steps 4 & 5: Unified single-body scoring + 3-pass in-LDS radix Top-`keep`
    // (one code body keeps VGPRs low; 256-word zero-superblock skip accelerates 640K).
    const uint4 q0_u4 = s_q[0][h_lane];
    const uint4 q1_u4 = s_q[1][h_lane];
    const uint4 q2_u4 = s_q[2][h_lane];
    const uint4 q3_u4 = s_q[3][h_lane];
    constexpr float inv_sqrt_d = 0.08838834764831844f;

    auto score_one = [&](uint32_t ci, uint4 kv, bool valid) {
        const float k0 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x & 0xFFFFu));
        const float k1 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.x >> 16u));
        const float k2 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y & 0xFFFFu));
        const float k3 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.y >> 16u));
        const float k4 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.z & 0xFFFFu));
        const float k5 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.z >> 16u));
        const float k6 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.w & 0xFFFFu));
        const float k7 = ferrite_bf16_to_f32(static_cast<uint16_t>(kv.w >> 16u));

        const float d0 = halfwave16_reduce_sum(dot8_bf16_u4_f32(q0_u4, k0, k1, k2, k3, k4, k5, k6, k7));
        const float d1 = halfwave16_reduce_sum(dot8_bf16_u4_f32(q1_u4, k0, k1, k2, k3, k4, k5, k6, k7));
        const float d2 = halfwave16_reduce_sum(dot8_bf16_u4_f32(q2_u4, k0, k1, k2, k3, k4, k5, k6, k7));
        const float d3 = halfwave16_reduce_sum(dot8_bf16_u4_f32(q3_u4, k0, k1, k2, k3, k4, k5, k6, k7));
        if (h_lane == 0u) {
            const float sc = valid
                ? ((fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_sqrt_d)
                : -1e30f;
            u_lds.sel.keys[ci] = rt_qsa_score_to_key(sc) + 1u;
        }
    };

    auto fetch_k = [&](uint32_t ci, bool& valid_out) -> uint4 {
        const uint32_t blk = u_lds.sel.cands[ci];
        uint32_t phys_blk = blk;
        bool valid = true;
        if (pt != nullptr) {
            const uint32_t raw = (blk < pt_stride) ? pt[blk] : 0xFFFFFFFFu;
            valid = (raw != 0xFFFFFFFFu);
            phys_blk = valid ? raw : 0u;
        }
        valid_out = valid;
        return *reinterpret_cast<const uint4*>(
            blk_k_bf16 + static_cast<uint64_t>(phys_blk) * kRtQsaHeadDim + h_lane * 8u);
    };

    uint32_t n_carry = 0u;
    uint32_t n_buf = 0u;
    uint32_t w_base = 0u;
    if (tot_cand <= kRtQsaChunkCap) {
        uint32_t c_pos = fast_out_pos;
        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t mask = s_seen[w];
            while (mask != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                mask &= (mask - 1u);
                u_lds.sel.cands[c_pos++] = (w << 5) | bit;
            }
        }
        __syncthreads();
        n_buf = tot_cand;
        w_base = n_words;
    }

    uint32_t final_out_n = 0u;
    while (true) {
        while (w_base < n_words) {
            // Skip 256-word (8,192-page) empty swaths in one block scan.
            if ((w_base & 255u) == 0u && (w_base + 256u) <= n_words) {
                uint32_t sb_nz = 0u;
                rt_qsa_block_excl_scan_256((s_seen[w_base + tid] != 0u) ? 1u : 0u, s_ws, sb_nz);
                if (sb_nz == 0u) {
                    w_base += 256u;
                    continue;
                }
            }
            const uint32_t w_end = min(w_base + kRtQsaWordChunk, n_words);
            const uint32_t w_cnt = w_end - w_base;
            const uint32_t w_word = (tid < w_cnt) ? s_seen[w_base + tid] : 0u;
            uint32_t chunk_new = 0u;
            uint32_t c_pos = rt_qsa_block_excl_scan_256(__popc(w_word), s_ws, chunk_new);
            if (chunk_new == 0u) {
                w_base = w_end;
                continue;
            }
            if (n_buf + chunk_new > kRtQsaChunkCap) {
                break;
            }
            if (tid < w_cnt) {
                uint32_t mask = w_word;
                const uint32_t page_base = (w_base + tid) << 5;
                while (mask != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                    mask &= (mask - 1u);
                    u_lds.sel.cands[n_buf + c_pos] = page_base | bit;
                    ++c_pos;
                }
            }
            __syncthreads();
            n_buf += chunk_new;
            w_base = w_end;
        }

        const bool is_final = (w_base >= n_words);

        // Score ONLY newly added candidates `[n_carry .. n_buf)`.
        if (n_buf > n_carry) {
            uint32_t ci = n_carry + hw_id;
            for (; ci + 16u < n_buf; ci += 32u) {
                bool v0 = true, v1 = true;
                const uint4 kv0 = fetch_k(ci, v0);
                const uint4 kv1 = fetch_k(ci + 16u, v1);
                score_one(ci, kv0, v0);
                score_one(ci + 16u, kv1, v1);
            }
            if (ci < n_buf) {
                bool v0 = true;
                const uint4 kv0 = fetch_k(ci, v0);
                score_one(ci, kv0, v0);
            }
            __syncthreads();
        }

        if (n_buf <= keep) {
            if (is_final) {
                for (uint32_t i = tid; i < n_buf; i += 256u) {
                    dst[i] = static_cast<int32_t>(u_lds.sel.cands[i]);
                }
                __syncthreads();
                final_out_n = n_buf;
                break;
            }
            n_carry = n_buf;
            continue;
        }

        // Exact 3-pass (11/10/10-bit) in-LDS radix Top-`keep` selection over `0..n_buf`
        // with Pass-1 & Pass-2 exact-cut early exits (skips 8 barriers when Pass 1 resolves!).
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            u_lds.sel.hist[tid + k * 256u] = 0u;
        }
        if (tid == 0u) s_need = keep;
        __syncthreads();

        for (uint32_t i = tid; i < n_buf; i += 256u) {
            atomicAdd(&u_lds.sel.hist[u_lds.sel.keys[i] >> 20], 1u);
        }
        __syncthreads();
        rt_qsa_find_digit_2048_256t(tid, u_lds.sel.hist, s_ws, s_need, s_digit);
        const uint32_t d1 = s_digit;

        uint32_t thresh;
        uint32_t eq_budget;
        if (u_lds.sel.hist[d1] == s_need) {
            thresh = d1 << 20;
            eq_budget = keep;
        } else {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                u_lds.sel.hist[tid + k * 256u] = 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < n_buf; i += 256u) {
                const uint32_t key = u_lds.sel.keys[i];
                if ((key >> 20) == d1) {
                    atomicAdd(&u_lds.sel.hist[(key >> 10) & 1023u], 1u);
                }
            }
            __syncthreads();
            rt_qsa_find_digit_1024_256t(tid, u_lds.sel.hist, s_ws, s_need, s_digit);
            const uint32_t d2 = s_digit;
            const uint32_t pfx12 = (d1 << 10) | d2;

            if (u_lds.sel.hist[d2] == s_need) {
                thresh = (d1 << 20) | (d2 << 10);
                eq_budget = keep;
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    u_lds.sel.hist[tid + k * 256u] = 0u;
                }
                __syncthreads();

                for (uint32_t i = tid; i < n_buf; i += 256u) {
                    const uint32_t key = u_lds.sel.keys[i];
                    if ((key >> 10) == pfx12) {
                        atomicAdd(&u_lds.sel.hist[key & 1023u], 1u);
                    }
                }
                __syncthreads();
                rt_qsa_find_digit_1024_256t(tid, u_lds.sel.hist, s_ws, s_need, s_digit);
                thresh = (d1 << 20) | (d2 << 10) | s_digit;
                eq_budget = s_need;
            }
        }

        uint32_t out_base = 0u;
        uint32_t eq_emitted = 0u;
        for (uint32_t base = 0u; base < n_buf; base += 256u) {
            const uint32_t idx = base + tid;
            const bool in_b = (idx < n_buf);
            const uint32_t key = in_b ? u_lds.sel.keys[idx] : 0u;
            const bool is_gt = in_b && (key > thresh);
            const bool is_eq = in_b && (key == thresh);

            uint32_t eq_chunk = 0u;
            const uint32_t eq_rank = rt_qsa_block_excl_scan_256(is_eq ? 1u : 0u, s_ws, eq_chunk);
            const bool take = is_gt || (is_eq && (eq_emitted + eq_rank < eq_budget));

            uint32_t take_chunk = 0u;
            const uint32_t out_rank = rt_qsa_block_excl_scan_256(take ? 1u : 0u, s_ws, take_chunk);
            if (take && (out_base + out_rank < keep)) {
                if (is_final) {
                    dst[out_base + out_rank] = static_cast<int32_t>(u_lds.sel.cands[idx]);
                } else {
                    u_lds.sel.top_cands[out_base + out_rank] = u_lds.sel.cands[idx];
                    u_lds.sel.top_keys[out_base + out_rank] = key;
                }
            }
            out_base += take_chunk;
            eq_emitted += eq_chunk;
        }
        __syncthreads();

        const uint32_t kept = (out_base < keep) ? out_base : keep;
        if (is_final) {
            final_out_n = kept;
            break;
        }
        for (uint32_t i = tid; i < kept; i += 256u) {
            u_lds.sel.cands[i] = u_lds.sel.top_cands[i];
            u_lds.sel.keys[i] = u_lds.sel.top_keys[i];
        }
        __syncthreads();
        n_carry = kept;
        n_buf = kept;
    }

    if (tid == 0u) {
        uint32_t out_n = final_out_n;
        if (has_tail && out_n < kRtQsaBudget) {
            dst[out_n++] = static_cast<int32_t>(pos >> 2);
        }
        num_sel_pages[tok] = out_n;
    }
}
