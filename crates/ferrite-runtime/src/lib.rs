//! Runtime planner for `Qwen4-35B-A3B` IQ4R-V4 + DFlash2 on R9700 (`gfx1201`).
//!
//! Enforces the R9700 discrete VRAM budget (100% resident MoE experts, 0 PCIe expert spill,
//! PLE n-gram table pinned in host RAM with DFlash2 prefetch) and adaptive DFlash2 windowing.

use ferrite_hal::R9700_PROFILE;
use ferrite_kv::{KvDtype, QsaKvGeometry};
use ferrite_weights::RadSummary;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct VramBudgetPlan {
    pub total_vram_bytes: u64,
    pub headroom_bytes: u64,
    pub fixed_overhead_bytes: u64,
    pub resident_weights_bytes: u64,
    pub host_ram_ple_bytes: u64,
    pub elastic_kv_bytes: u64,
    pub max_kv_tokens_i8: u64,
    pub max_kv_tokens_i4r: u64,
    pub zero_spilled_experts: bool,
}

/// Solve the discrete 32 GiB R9700 VRAM budget from a parsed `.rad` container summary.
pub fn solve_r9700_budget(
    summary: &RadSummary,
    headroom_mib: u64,
    arena_and_queues_mib: u64,
) -> VramBudgetPlan {
    let total = R9700_PROFILE.vram_bytes;
    let headroom = headroom_mib * 1024 * 1024;
    let fixed_overhead = arena_and_queues_mib * 1024 * 1024;
    let resident_weights = summary.vram_resident_bytes;
    let used = headroom
        .saturating_add(fixed_overhead)
        .saturating_add(resident_weights);
    let elastic = total.saturating_sub(used);

    let max_i8 = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8).max_tokens_for_bytes(elastic);
    let max_i4r = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I4R).max_tokens_for_bytes(elastic);

    VramBudgetPlan {
        total_vram_bytes: total,
        headroom_bytes: headroom,
        fixed_overhead_bytes: fixed_overhead,
        resident_weights_bytes: resident_weights,
        host_ram_ple_bytes: summary.cpu_mmap_bytes,
        elastic_kv_bytes: elastic,
        max_kv_tokens_i8: max_i8,
        max_kv_tokens_i4r: max_i4r,
        zero_spilled_experts: elastic > 0,
    }
}

/// Wall-clock-driven adaptive DFlash2 verification window controller.
/// Optimizes `expected_committed / verify_ms(D)` (never raw acceptance rate — learned from
/// multi-load sweep where higher acceptance regressed pooled tok/s).
#[derive(Clone, Debug)]
pub struct DFlash2AdaptiveWindow {
    pub max_draft: usize,
    pub active_window: usize,
    hold_remaining: usize,
    ewma_accept: [f32; 16],
}

impl DFlash2AdaptiveWindow {
    pub fn new(max_draft: usize) -> Self {
        let clamped = max_draft.clamp(1, 15);
        Self {
            max_draft: clamped,
            active_window: clamped,
            hold_remaining: 0,
            ewma_accept: [0.85; 16],
        }
    }

    /// Observe `accepted` out of `proposed` drafted tokens and update `active_window` with
    /// hysteresis (`hold = 8`) to avoid AQL tape flapping.
    pub fn observe(&mut self, proposed: usize, accepted: usize, cost_per_row_ratio: f32) -> usize {
        let alpha = 0.08_f32;
        for i in 0..proposed.min(self.max_draft) {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            self.ewma_accept[i] = (1.0 - alpha) * self.ewma_accept[i] + alpha * hit;
        }
        if self.hold_remaining > 0 {
            self.hold_remaining -= 1;
            return self.active_window;
        }
        let mut best_d = 1usize;
        let mut best_score = 0.0_f32;
        let mut survival = 1.0_f32;
        let mut expected_commits = 1.0_f32; // always commit >= 1 target token
        for d in 1..=self.max_draft {
            survival *= self.ewma_accept[d - 1];
            expected_commits += survival;
            let step_cost = 1.0 + (d as f32) * cost_per_row_ratio;
            let score = expected_commits / step_cost;
            if score > best_score * 1.02 {
                best_score = score;
                best_d = d;
            }
        }
        if best_d != self.active_window {
            self.active_window = best_d;
            self.hold_remaining = 8;
        }
        self.active_window
    }
}

// Wave 2 Slice C: model config + decode graph plan. Declared at the end of
// the file on purpose — `map/objects/vram-budget-plan.md` cites the line
// numbers above, and the crate boundary rules forbid editing `map/` here.
pub mod forward_plan;
pub mod model;

// Wave 3 Slice A: engine runner (scheduler, grammar mask, engine + backends).
pub mod engine;
pub mod grammar;
pub mod scheduler;

// Wave 4 Slice A: live gfx1201 backend (25-kernel loader, chunked VRAM
// uploader, fail-stop execution over the frozen arena).
pub mod gfx1201_backend;

// Wave 5 Slice B: resolved VRAM weight bindings (40 trunk layers +
// embedding + LM head + DFlash2) and the pre-freeze activation scratch
// layout carved by the live backend.
pub mod layer_bindings;
pub mod lm_head_i8p;

// Wave 19: CPU bounds audit of both live GPU tapes over the real `.rad`.
pub mod bounds_audit;

// Wave 6 Slice B: zero-alloc 16-node branching DFlash2 tree verification
// (tree-structured speculative verification past the flat block=8 /
// depth=7 chain ceiling) + the exact 16x16 causal ancestor bitmask.
pub mod dflash2_tree;
// Wave 28B — exact 5-layer DFlash2 block-drafter runner (live gfx1201).
pub mod dflash2_runner;
// Wave 75A — reduced 24K + 1K dynamic context draft vocabulary.
pub mod draft_vocab;

// Wave 23B: exact Layer-1 PLE N-gram engine — zero-copy CPU mmap math over
// the blk.1.ple_* planes.
pub mod ple_exact;

pub use dflash2_tree::{
    AncestorMask, DFlash2Tree, TreeAcceptanceEstimator, TreeVerifyMode, TreeVerifyOutcome, TreeNode,
    MAX_TREE_NODES,
};
pub use engine::{
    DryRunBackend, EngineConfig, EngineError, ExecutionBackend, Gfx1201AqlBackend, FerriteEngine, StepOutcome,
};
pub use forward_plan::{DecodeGraphPlan, DispatchCounts, KernelStep, PlanPhase};
pub use gfx1201_backend::{
    Gfx1201LiveBackend, LiveTttFp8Status, LoadedKernelTable, PleSeam, QsaKvPrefixBackup,
    RecurrentCheckpoint,
};
pub use layer_bindings::{
    ActivationScratchLayout, BindingsError, DflashLayerAddrs, LayerWeightAddrs, ModelWeightBindings,
    PleWeightAddrs, ScratchCarver,
};
pub use grammar::{GrammarMask, JsonGrammarState, QWEN4_VOCAB_SIZE, QWEN4_VOCAB_WORDS};
pub use model::{CpuRefLayerOut, LayerKind, Qwen4ModelConfig, cpu_ref_layer_step};
pub use ple_exact::{prefault_plane, PleExact, PleNgramGatherer, PleState, PrefaultReport};
pub use scheduler::{
    ContinuousBatchScheduler, DecodeRow, PrefillRow, PriorityBand, RequestId, RequestPhase,
    SchedulerConfig, StepBatch,
};

// Wave 8 Slice C: speculative verification mode + engine stats (appended at
// the end of the exports on purpose — existing export line numbers stay).
pub use engine::{EngineStats, SpeculativeMode};

// Wave 75C: CPU suffix/n-gram side drafter + online draft policy
// (pure-Rust port of Basalt's spec/suffix_drafter + spec/draft_policy, MIT).
pub mod draft_policy;
pub mod suffix_drafter;

pub use draft_policy::{DraftPolicy, Pick as DraftPick};
pub use suffix_drafter::SuffixDrafter;

// Ferrite v0.3 Tier 2: runtime LoRA loading + hot-swap over the frozen
// base weights — safetensors adapter parse/validate, the FWHT-128
// side-branch math, and the hot-swap state machine + plan extension.
pub mod lora;
pub mod lora_apply;
pub mod lora_fp8_ttt;
pub mod lora_runtime;
pub mod lora_safetensors;

pub use lora::{LoraAdapter, LoraError, LoraMatrix, LoraModule};
pub use lora_apply::{
    LoraVramFootprint, RotatedSideBranch, apply_reference, apply_side_branch,
    precompute_side_branch, rotate_128_groups,
};
pub use lora_fp8_ttt::{
    DEFAULT_LORA_TTT_HEADROOM, FP8_E4M3_MAX, LIVE_TTT_RESID_LAYERS, LORA_FP8_PRE_LM_HEAD_KERNEL,
    LORA_FP8_RESID_TTT_KERNEL, LORA_FP8_RESIDENT_KERNEL, LORA_FP8_SIDE_BRANCH_KERNEL,
    LORA_FP8_TTT_UPDATE_KERNEL, RotatedFp8SideBranch, apply_fp8_side_branch, e4m3_to_f32,
    f32_to_e4m3_rtn, lora_fp8_enabled_from_env, lora_live_multilayer_enabled_from_env,
    lora_live_ttt_enabled_from_env, lora_live_ttt_path_from_env, lora_ttt_headroom_from_env,
    quantize_matrix_e4m3,
};
pub use lora_runtime::{LORA_SIDE_BRANCH_KERNEL, LoraRuntime};
pub use lora_safetensors::{SafetensorsFile, SafetensorsTensor, StDtype, StError};

// Module #2: Direct-HIP RDNA 4 hardware BVH8 sparse attention block indexer.
pub mod rt_qsa_bvh8;
pub use rt_qsa_bvh8::{
    DEFAULT_RT_QSA_BOX_RADIUS, Gfx12BoxChild, Gfx12BoxNode, RT_QSA_BVH8_SELECT_KERNEL,
    RtQsaBvh8Index, rt_qsa_bvh8_6d_enabled_from_env, rt_qsa_bvh8_enabled_from_env,
    rt_qsa_bvh8_radius_from_env,
};

// Module #4A: Native RDNA 4 2:4 structured-sparse SWMMAC FP8 & INT4 GEMM.
pub mod swmmac_24;
pub use swmmac_24::{
    PackedSwmmac24Fp8Weights, PackedSwmmac24Iu4Weights, SWMMAC_24_FP8_GEMM_BF16_KERNEL,
    SWMMAC_24_FP8_GEMM_KERNEL, SWMMAC_24_IU4_GEMM_BF16_KERNEL, SWMMAC_24_IU4_GEMM_KERNEL,
    Swmmac24Mode, pack_dense_fp8_frag_order, pack_dense_i4_activations, prune_and_pack_24_fp8,
    prune_and_pack_24_iu4, reference_gemm_fp8_128k, reference_gemm_fp8_i8act_bf16_128k,
    reference_gemm_iu4_128k, reference_gemm_iu4_i8act_bf16_128k, swmmac_24_mode_from_env,
};

// Module #3: Zero-PCIe-wall activation-shipped hybrid R9700 <-> Zen 5 MoE.
pub mod hybrid_moe_zen5;
pub use hybrid_moe_zen5::{
    HYBRID_EXPERT_BYTES, HYBRID_LUT4, HYBRID_MOE_H, HYBRID_MOE_I, HYBRID_MOE_LUT4_DOWN_KERNEL,
    HYBRID_MOE_LUT4_GATE_UP_KERNEL, HYBRID_MOE_SHIP_ACT_KERNEL, HYBRID_MOE_WAIT_FOLD_KERNEL,
    HYBRID_W_DOWN_BYTES, HYBRID_W_GATE_BYTES, HYBRID_W_UP_BYTES, HybridMailbox,
    Zen5HybridMoeServer, eval_cold_expert_single, hybrid_moe_zen5_enabled_from_env, lut4_dot_fast,
    lut4_dot_scalar, movdir64b_copy,
};

// Module #3B: Dual-node 30.9 Gbps TB4 activation-shipped cold MoE fabric.
pub mod hybrid_moe_tb4;
pub use hybrid_moe_tb4::{
    AdaptiveZen5MoePool, TB4_MOE_DEFAULT_ADDR, TB4_MOE_UDP_DEFAULT_ADDR, Tb4ColdMoeClient,
    Tb4ColdMoeUdpClient, fill_deterministic_expert_pool, serve_tb4_cold_moe_udp_worker,
    serve_tb4_cold_moe_worker,
};

// Module #4B: Autonomous GPU hardware-doorbell self-enqueuing HSA AQL graph.
pub mod gpu_autonomous_aql;
pub use gpu_autonomous_aql::{
    AQL_MOE_EXPERT_WORKER_KERNEL, AQL_MOE_MEGA_WORKER_KERNEL, AQL_MOE_ROUTER_AUTONOMOUS_KERNEL,
    AQL_MOE_ROUTER_CPU_KERNEL, AQL_MOE_ROUTER_MEGA_KERNEL, AqlExpertPlan, AqlExpertWorkerArgs,
    AqlMoeRouterAutoArgs, AqlMoeRouterCpuArgs, gpu_aql_self_enqueue_enabled_from_env,
};

// Live backend RAII states wiring all 5 novel AMD silicon modules into Gfx1201LiveBackend.
pub mod novel_silicon_state;
pub use novel_silicon_state::{
    GpuAutonomousAqlDeviceState, HybridMoeZen5DeviceState, RtQsaBvh8DeviceLayer,
    Swmmac24DeviceLayer, Swmmac24ProjKind, Xdna2HippocampusDeviceState,
};
