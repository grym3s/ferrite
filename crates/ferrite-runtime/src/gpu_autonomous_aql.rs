//! Module #4B: Autonomous GPU Hardware-Doorbell Self-Enqueuing HSA AQL Graph
//! (`gfx1201` CU-written AQL packets + direct `hardware_doorbell_ptr` MMIO ring).
//!
//! Eliminates CPU-GPU synchronization roundtrips across dynamic MoE routing and
//! token-level adaptive early exit:
//! - One Wave32 (`ferrite_aql_moe_router_autonomous_v1`) computes all 32 active
//!   experts and their dynamic workgroup counts in parallel, emits 32 concurrent
//!   `HSA_PACKET_TYPE_KERNEL_DISPATCH` packets straight into the live AQL ring,
//!   chains slot `+32` directly into Layer `L+1` (or emits a 0-dep `BARRIER_AND`
//!   carrying `completion_signal` on early exit / final layer), advances
//!   `amd_queue_v2_t::write_dispatch_id`, and rings `hardware_doorbell_ptr` MMIO
//!   directly from the CU.
//!
//! Opt-in via `FERRITE_GPU_AQL_SELF_ENQUEUE=1` (default `false` — `0 B` overhead when off).

/// HSACO entry points in `ferrite_gpu_autonomous_aql.hip`.
pub const AQL_MOE_EXPERT_WORKER_KERNEL: &str = "ferrite_aql_moe_expert_worker_v1";
pub const AQL_MOE_ROUTER_CPU_KERNEL: &str = "ferrite_aql_moe_router_cpu_v1";
pub const AQL_MOE_ROUTER_AUTONOMOUS_KERNEL: &str = "ferrite_aql_moe_router_autonomous_v1";
pub const AQL_MOE_MEGA_WORKER_KERNEL: &str = "ferrite_aql_moe_mega_worker_v1";
pub const AQL_MOE_ROUTER_MEGA_KERNEL: &str = "ferrite_aql_moe_router_mega_v1";

/// Read `FERRITE_GPU_AQL_SELF_ENQUEUE` opt-in flag (default `false`).
pub fn gpu_aql_self_enqueue_enabled_from_env() -> bool {
    std::env::var("FERRITE_GPU_AQL_SELF_ENQUEUE")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Host mailbox entry written by `ferrite_aql_moe_router_cpu_v1` (BEFORE baseline).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AqlExpertPlan {
    pub expert_id: u32,
    pub dyn_wgs: u32,
}

/// Exact explicit kernarg layout for `ferrite_aql_moe_expert_worker_v1` (28 B active, 32 B aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct AqlExpertWorkerArgs {
    pub gddr_expert_out_ptr: u64,
    pub seed: u64,
    pub layer: u32,
    pub slot_id: u32,
    pub expert_id: u32,
    pub _pad0: u32,
}

/// Exact explicit kernarg layout for `ferrite_aql_moe_router_cpu_v1` (44 B active, 48 B aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct AqlMoeRouterCpuArgs {
    pub host_plan_out_ptr: u64,
    pub host_meta_out_ptr: u64,
    pub gddr_expert_out_ptr: u64,
    pub initial_seed_ptr: u64,
    pub layer: u32,
    pub num_active_experts: u32,
    pub early_exit_layers: u32,
    pub _pad0: u32,
}

/// Exact explicit kernarg layout for `ferrite_aql_moe_router_autonomous_v1` (104 B active, 112 B aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct AqlMoeRouterAutoArgs {
    pub ring_base_addr: u64,
    pub ring_mask: u32,
    pub _pad0: u32,
    pub write_dispatch_id_ptr: u64,
    pub doorbell_mmio_ptr: u64,
    pub self_router_object: u64,
    pub router_kernargs_base: u64,
    pub expert_kernel_object: u64,
    pub expert_kernargs_base: u64,
    pub final_completion_signal: u64,
    pub gddr_expert_out_ptr: u64,
    pub initial_seed_ptr: u64,
    pub layer: u32,
    pub num_active_experts: u32,
    pub max_layers: u32,
    pub early_exit_layers: u32,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<AqlExpertPlan>() == 8);
    assert!(size_of::<AqlExpertWorkerArgs>() == 32);
    assert!(offset_of!(AqlExpertWorkerArgs, expert_id) == 24);
    assert!(size_of::<AqlMoeRouterCpuArgs>() == 48);
    assert!(offset_of!(AqlMoeRouterCpuArgs, early_exit_layers) == 40);
    assert!(size_of::<AqlMoeRouterAutoArgs>() == 112);
    assert!(offset_of!(AqlMoeRouterAutoArgs, write_dispatch_id_ptr) == 16);
    assert!(offset_of!(AqlMoeRouterAutoArgs, early_exit_layers) == 100);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernarg_layouts_match_hip_abi_sizes() {
        assert_eq!(std::mem::size_of::<AqlExpertWorkerArgs>(), 32);
        assert_eq!(std::mem::size_of::<AqlMoeRouterCpuArgs>(), 48);
        assert_eq!(std::mem::size_of::<AqlMoeRouterAutoArgs>(), 112);
        assert_eq!(std::mem::offset_of!(AqlMoeRouterAutoArgs, layer), 88);
    }
}
