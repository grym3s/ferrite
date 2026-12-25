#include "ferrite_common.h"

// Module #4B: Autonomous GPU Hardware-Doorbell Self-Enqueuing HSA AQL Graph (gfx1201)
//
// Proves and implements CU-side AQL packet construction + direct hardware Command
// Processor doorbell ring on RDNA 4 (`gfx1201`) with zero CPU involvement between
// dynamic MoE layers and autonomous token-level early exit.
//
// Three zero-spill, 0-LDS kernels:
// 1. `ferrite_aql_moe_expert_worker_v1` (64 threads):
//    Reads hardware `grid_size_x` directly from `__builtin_amdgcn_dispatch_ptr()`
//    (zero dependency on hidden kernargs) and accumulates per-expert work in GDDR6.
// 2. `ferrite_aql_moe_router_cpu_v1` (32 threads):
//    BEFORE baseline router: computes dynamic active expert IDs & dynamic workgroup
//    counts from previous layer's GDDR6 state and publishes plan to host mailbox.
// 3. `ferrite_aql_moe_router_autonomous_v1` (32 threads):
//    AFTER autonomous router: all 32 lanes of ONE Wave32 emit 32 concurrent
//    dynamic-grid expert AQL packets in parallel into the live AQL ring, emit slot
//    +32 as either Layer `L+1`'s router (chaining across all 40 layers!) OR a 0-dep
//    `BARRIER_AND(final_completion_signal)` on early exit / completion, advance
//    `write_dispatch_id`, and ring `hardware_doorbell_ptr` MMIO directly from the CU.
//
// Zero-spill compliance (ADR 0003): 0 B private segment, 0 B LDS, 0 spills.

struct alignas(64) FerriteAqlDispatchPacket {
    uint32_t full_header;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_seg_size;
    uint32_t group_seg_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
};

struct FerriteAqlExpertPlan {
    uint32_t expert_id;
    uint32_t dyn_wgs;
};

struct FerriteAqlExpertKernarg {
    uint64_t gddr_expert_out_ptr;
    uint64_t seed;
    uint32_t layer;
    uint32_t slot_id;
    uint32_t expert_id;
    uint32_t pad0;
};

static constexpr uint32_t AQL_PKT_TYPE_KERNEL_DISPATCH = 2u;
static constexpr uint32_t AQL_PKT_TYPE_BARRIER_AND     = 3u;
static constexpr uint32_t AQL_PKT_BARRIER_BIT          = (1u << 8);
static constexpr uint32_t AQL_PKT_ACQ_AGENT            = (1u << 9);
static constexpr uint32_t AQL_PKT_REL_AGENT            = (1u << 11);
static constexpr uint32_t AQL_PKT_REL_SYSTEM           = (2u << 11);
static constexpr uint32_t AQL_PKT_SETUP_1D             = (1u << 16);

static constexpr uint32_t AQL_FULL_HDR_KERNEL_1D_BARRIER_AGENT =
    AQL_PKT_TYPE_KERNEL_DISPATCH | AQL_PKT_BARRIER_BIT | AQL_PKT_ACQ_AGENT | AQL_PKT_REL_AGENT | AQL_PKT_SETUP_1D;
static constexpr uint32_t AQL_FULL_HDR_KERNEL_1D_CONC_AGENT =
    AQL_PKT_TYPE_KERNEL_DISPATCH | AQL_PKT_ACQ_AGENT | AQL_PKT_REL_AGENT | AQL_PKT_SETUP_1D;
static constexpr uint32_t AQL_FULL_HDR_BARRIER_SYS =
    AQL_PKT_TYPE_BARRIER_AND | AQL_PKT_BARRIER_BIT | AQL_PKT_ACQ_AGENT | AQL_PKT_REL_SYSTEM;

__device__ __forceinline__ uint64_t aql_wave_work(
    uint32_t gid, uint32_t tag, uint32_t hw_grid_x, uint64_t seed)
{
    uint64_t v = (static_cast<uint64_t>(gid + 1u) * 0x9e3779b97f4a7c15ULL)
               ^ (static_cast<uint64_t>(tag + 1u) << 32)
               ^ static_cast<uint64_t>(hw_grid_x)
               ^ seed;
    v ^= (v >> 33);
    v *= 0xff51afd7ed558ccdULL;
    v ^= (v >> 33);

    uint64_t sum = v;
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
        uint32_t hi = static_cast<uint32_t>(sum >> 32);
        lo = __shfl_xor(lo, off, 32);
        hi = __shfl_xor(hi, off, 32);
        sum += (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }
    return sum;
}

__device__ __forceinline__ void emit_aql_pkt_sys(
    uint64_t ring_base_addr,
    uint32_t ring_mask,
    uint64_t slot_idx,
    uint32_t hdr,
    uint32_t wg_x,
    uint32_t grid_x,
    uint64_t kernel_obj,
    uint64_t kernarg_addr,
    uint64_t comp_sig)
{
    uint64_t* pkt_q = reinterpret_cast<uint64_t*>(
        ring_base_addr + ((slot_idx & static_cast<uint64_t>(ring_mask)) << 6));
    uint32_t* pkt_d = reinterpret_cast<uint32_t*>(pkt_q);

    const bool is_barrier = (hdr == AQL_FULL_HDR_BARRIER_SYS);
    const uint32_t w1 = is_barrier ? 0u : (wg_x | (1u << 16));
    const uint64_t q1 = is_barrier ? 0ULL : (1ULL | (static_cast<uint64_t>(grid_x) << 32));
    const uint64_t q2 = is_barrier ? 0ULL : (1ULL | (1ULL << 32));
    const uint64_t q4 = is_barrier ? 0ULL : kernel_obj;
    const uint64_t q5 = is_barrier ? 0ULL : kernarg_addr;

    __scoped_atomic_store_n(&pkt_d[1], w1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[1], q1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[2], q2, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[3], 0ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[4], q4, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[5], q5, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[6], 0ULL, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_q[7], comp_sig, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __scoped_atomic_store_n(&pkt_d[0], hdr, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

extern "C" __global__ __launch_bounds__(64)
void ferrite_aql_moe_expert_worker_v1(
    uint64_t* gddr_expert_out,
    uint64_t seed,
    uint32_t layer,
    uint32_t slot_id,
    uint32_t expert_id
) {
    const uint32_t wg  = __builtin_amdgcn_workgroup_id_x();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const FerriteAqlDispatchPacket* pkt =
        reinterpret_cast<const FerriteAqlDispatchPacket*>(__builtin_amdgcn_dispatch_ptr());
    const uint32_t hw_grid_x = pkt->grid_size_x;

    const uint64_t sum = aql_wave_work(
        wg * 64u + tid, (layer << 16) | (slot_id << 8) | expert_id, hw_grid_x, seed);
    if ((tid & 31u) == 0u) {
        __scoped_atomic_fetch_add(
            &gddr_expert_out[layer * 32u + slot_id], sum, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_aql_moe_router_cpu_v1(
    FerriteAqlExpertPlan* host_plan_out,
    uint64_t* host_meta_out,
    uint64_t* gddr_expert_out,
    const uint64_t* initial_seed_ptr,
    uint32_t layer,
    uint32_t num_active_experts,
    uint32_t early_exit_layers
) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (num_active_experts == 0u || num_active_experts > 32u
        || host_plan_out == nullptr || host_meta_out == nullptr
        || gddr_expert_out == nullptr || initial_seed_ptr == nullptr) {
        return;
    }
    const uint64_t prev_mix = (layer == 0u)
        ? initial_seed_ptr[0]
        : (gddr_expert_out[(layer - 1u) * 32u + 0u]
            ^ gddr_expert_out[(layer - 1u) * 32u + (num_active_experts - 1u)]);

    if (tid == 0u) {
        host_meta_out[0] = (layer >= early_exit_layers) ? 1ULL : 0ULL;
        host_meta_out[1] = prev_mix;
    }
    if (layer >= early_exit_layers) return;

    if (tid < num_active_experts) {
        uint64_t z = prev_mix + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>((layer << 6) + tid + 1u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        gddr_expert_out[layer * 32u + tid] = 0ULL;
        host_plan_out[tid].expert_id = static_cast<uint32_t>(z & 255ULL);
        host_plan_out[tid].dyn_wgs   = 1u + static_cast<uint32_t>((z >> 8) & 7ULL);
    }
}

extern "C" __global__ __launch_bounds__(32)
void ferrite_aql_moe_router_autonomous_v1(
    uint64_t ring_base_addr,
    uint32_t ring_mask,
    uint64_t* write_dispatch_id_ptr,
    uint64_t* doorbell_mmio_ptr,
    uint64_t self_router_object,
    uint64_t router_kernargs_base,
    uint64_t expert_kernel_object,
    uint64_t expert_kernargs_base,
    uint64_t final_completion_signal,
    uint64_t* gddr_expert_out,
    const uint64_t* initial_seed_ptr,
    uint32_t layer,
    uint32_t num_active_experts,
    uint32_t max_layers,
    uint32_t early_exit_layers
) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    if (num_active_experts == 0u || num_active_experts > 32u
        || write_dispatch_id_ptr == nullptr || doorbell_mmio_ptr == nullptr
        || gddr_expert_out == nullptr || initial_seed_ptr == nullptr) {
        return;
    }
    if (layer >= max_layers || layer >= early_exit_layers) {
        if (tid == 0u) {
            const uint64_t slot = __scoped_atomic_load_n(
                write_dispatch_id_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(
                write_dispatch_id_ptr, slot + 1ULL, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            emit_aql_pkt_sys(
                ring_base_addr, ring_mask, slot,
                AQL_FULL_HDR_BARRIER_SYS, 0u, 0u, 0ULL, 0ULL, final_completion_signal);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(doorbell_mmio_ptr, slot, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    const uint64_t prev_mix = (layer == 0u)
        ? initial_seed_ptr[0]
        : (gddr_expert_out[(layer - 1u) * 32u + 0u]
            ^ gddr_expert_out[(layer - 1u) * 32u + (num_active_experts - 1u)]);

    uint64_t base_idx = 0ULL;
    if (tid == 0u) {
        base_idx = __scoped_atomic_load_n(write_dispatch_id_ptr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(
            write_dispatch_id_ptr, base_idx + static_cast<uint64_t>(num_active_experts + 1u),
            __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    const uint32_t lo = __shfl(static_cast<uint32_t>(base_idx & 0xFFFFFFFFULL), 0, 32);
    const uint32_t hi = __shfl(static_cast<uint32_t>(base_idx >> 32), 0, 32);
    base_idx = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);

    if (tid < num_active_experts) {
        uint64_t z = prev_mix + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>((layer << 6) + tid + 1u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        const uint32_t expert_id = static_cast<uint32_t>(z & 255ULL);
        const uint32_t dyn_wgs   = 1u + static_cast<uint32_t>((z >> 8) & 7ULL);

        gddr_expert_out[layer * 32u + tid] = 0ULL;

        const uint64_t ka_addr = expert_kernargs_base + (static_cast<uint64_t>(layer * 32u + tid) << 6);
        auto* ka = reinterpret_cast<FerriteAqlExpertKernarg*>(ka_addr);
        ka->gddr_expert_out_ptr = reinterpret_cast<uint64_t>(gddr_expert_out);
        ka->seed                = prev_mix;
        ka->layer               = layer;
        ka->slot_id             = tid;
        ka->expert_id           = expert_id;
        ka->pad0                = 0u;

        const uint32_t hdr = (tid == 0u)
            ? AQL_FULL_HDR_KERNEL_1D_BARRIER_AGENT
            : AQL_FULL_HDR_KERNEL_1D_CONC_AGENT;

        emit_aql_pkt_sys(
            ring_base_addr, ring_mask, base_idx + static_cast<uint64_t>(tid),
            hdr, 64u, dyn_wgs * 64u, expert_kernel_object, ka_addr, 0ULL);
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    if (tid == 0u) {
        const uint64_t next_slot = base_idx + static_cast<uint64_t>(num_active_experts);
        const uint32_t next_layer = layer + 1u;
        if (next_layer < max_layers && next_layer < early_exit_layers) {
            const uint64_t next_rka = router_kernargs_base + (static_cast<uint64_t>(next_layer) << 8);
            emit_aql_pkt_sys(
                ring_base_addr, ring_mask, next_slot,
                AQL_FULL_HDR_KERNEL_1D_BARRIER_AGENT, 32u, 32u,
                self_router_object, next_rka, 0ULL);
        } else {
            emit_aql_pkt_sys(
                ring_base_addr, ring_mask, next_slot,
                AQL_FULL_HDR_BARRIER_SYS, 0u, 0u,
                0ULL, 0ULL, final_completion_signal);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(doorbell_mmio_ptr, next_slot, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}
