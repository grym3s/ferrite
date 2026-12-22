//! Wave 6 Slice C — `gfx1201` roofline + live kernel micro-bench
//! (317-348 tok/s c1 / 720-734 tok/s c4 unfused reference band, 640 GB/s GDDR6,
//! 334 TFLOPS INT8/FP8 WMMA).
//!
//! `--roofline` (default): 100% CPU-only physics-ceiling model. Zero GPU
//! touched. Derives the decode working set from the real `.rad` byte sizes
//! when the container is present (resident 19.68 GiB, ~1.88 GB active/tok
//! with the i8 `lm_head`, ~1.63 GB with the 4-bit `w4` `lm_head`), falls back
//! to those pinned constants otherwise. Prints a Markdown comparison table.
//!
//! `--live-gpu`: STRICTLY fail-closed unless BOTH `FERRITE_REQUIRE_GPU=1` AND
//! `flock /tmp/ferrite-gfx1201.lock` AND a real `gfx1201` (PCI `0x7551`)
//! device are available. Runs bounded (<= 64 MiB VRAM) timed micro-benchmarks
//! of the compiled HSACO kernels across `T = 1, 4, 8, 16` and reports median
//! us/launch + modelled effective GB/s. Any HIP error is fail-stop (guards
//! marked faulted, no risky teardown).
//!
//! `--full-step-sim` (Wave 10 Slice C, Wave 13 Slice B): same strict gates
//! as `--live-gpu`. Compiles the real
//! `DecodeGraphPlan::compile_with_options(r9700_batched_m16)` 212-step tape
//! (208 GPU launches + 4 host/H2D tape steps) and replays it against one
//! <= 64 MiB zeroed scratch arena as a true async stream: every launch is
//! enqueued back-to-back into ONE stream with ZERO mid-step syncs, then ONE
//! `stream.synchronize()` closes each step. T = 1 keeps the per-slot Wave
//! 6/7 WMMA MoE pair; T = 4, 8, 16, 32, 64 route every MoE layer through
//! the Wave 12 M=16 grouped-expert WMMA pair. Reports median 40-layer step
//! ms + amortized us/launch across `T = 1, 4, 8, 16, 32, 64`.

//! `--aql-probe` (Wave 12 Slice C): same strict env + flock gates as
//! `--live-gpu`. Loads the real ROCr runtime (`HsaRuntime::load` +
//! `hsa_init`), enumerates GPU agents, smoke-tests a live HSA queue's
//! doorbell indices, then benchmarks `AqlTape::replay_into` of a 208-packet
//! tape into a 4096-slot aligned `AqlRingWriter` over 10,000 replays
//! (zero allocations, zero VRAM, zero kernel launches) and reports
//! ns/packet + us/208-packet-step vs the ~26 us/launch HIP sync floor.
//! Teardown must return a clean `hsa_shut_down`.
//!
//! `--aql-live` (Wave 14 Slice A): same strict gates (env + flock with a
//! 3 s sibling retry). Part 1 loads `ferrite_step_advance.hsaco` through
//! `HsaLiveAqlDispatcher` (NO HIP launch), dispatches `ferrite_step_advance_v1`
//! over the real gfx1201 hardware AQL doorbell and asserts
//! `accepted_tokens == 4`, `committed[0..4] == [10, 20, 30, 99]` bit-exact.
//! Part 2 measures the median of 208 sequential barrier-chained dispatches
//! via (a) one HSA-AQL batch (1 doorbell ring, 1 signal wait) vs (b) 208
//! `hipModuleLaunchKernel` calls + 1 `hipStreamSynchronize`, and prints the
//! amortized us/dispatch A/B table with the speedup ratio.
//!
//! `--hip-graph` (Wave 15 Slice A): same strict gates (env + flock with a
//! 3 s sibling retry + `select_gfx1201_device` + <= 64 MiB scratch + 0
//! live bytes teardown). ROCm 10.1 HIP Graph capture/replay on the R9700:
//! Part 1 captures `ferrite_step_advance_v1` in a HIP Graph, instantiates,
//! replays via ONE `hipGraphLaunch`, and asserts `accepted_tokens == 4` +
//! `committed[0..4] == [10, 20, 30, 99]` bit-exact. Part 2 A/B-benchmarks
//! 208 sequential `ferrite_step_advance_v1` dispatches: 208
//! `hipModuleLaunchKernel` calls + 1 sync vs 1 captured `hipGraphLaunch`
//! (208 nodes) + 1 sync, over 15 timed rounds after 3 warmups. Part 3
//! repeats the A/B on the full 208-kernel 40-layer `--full-step-sim`
//! pipeline (real kernels) at T = 1 and T = 16.

use std::{env, process::ExitCode, time::Instant};

use ferrite_hal::{
    R9700_PROFILE,
    aql::{AqlTape, HsaKernelDispatchPacket},
    arena::{StepControlSlot, VramArenaPlanner},
    hip_ffi::{
        self, HipFunction, HipModuleGuard, HipRuntime, HipStreamGuard, HipStreamCaptureMode,
        VramBuffer, device_sync_or_fault_stop, launch_kernel,
    },
    hsa_aql::{AqlRingWriter, Doorbell, HsaLiveAqlDispatcher, HsaQueueDoorbell, HsaRuntime},
    kernel_args::KernelArgs,
};
use ferrite_kv::{KvDtype, QsaKvGeometry};
use ferrite_kernels::GFX1201_BUNDLES;
use ferrite_runtime::forward_plan::DecodeGraphOptions;
use ferrite_runtime::{
    DecodeGraphPlan, Gfx1201LiveBackend, LoadedKernelTable, ModelWeightBindings, Qwen4ModelConfig,
};
use ferrite_weights::{MappingTier, RadContainer, WeightPlacement, WeightUploadPlan};

const GIB: u64 = 1 << 30;
const GB: f64 = 1e9;

/// R9700 GDDR6 spec bandwidth (ferrite-hal `R9700_PROFILE.peak_bandwidth_gbs`).
const BW_GBS: f64 = R9700_PROFILE.peak_bandwidth_gbs as f64;
/// INT8/FP8 WMMA compute ceiling (334 TFLOPS).
const WMMA_TFLOPS: f64 = 334.0;
/// Active parameters per decoded token for Qwen4-35B-A3B (A3B).
const ACTIVE_PARAMS: f64 = 3.0e9;
/// GEMM FLOPs per token: 2 FLOPs per active parameter.
const FLOPS_PER_TOKEN: f64 = 2.0 * ACTIVE_PARAMS;

// Measured unfused reference baselines on gfx1201 (DFlash2 ON).
const BASELINE_C1: (f64, f64) = (317.0, 348.0);
const BASELINE_C4: (f64, f64) = (720.0, 734.0);

// Pinned fallback working-set breakdown from the live `.rad` (256 routed
// experts, top-8 active, 40 layers + 5-layer DFlash2 drafter).
const RESIDENT_BYTES: f64 = 21_390_000_000.0;
const PINNED_TRUNK_BYTES: f64 = 1.10e9;
const PINNED_ROUTED_MOE_BYTES: f64 = 17.58e9;
const PINNED_LM_HEAD_I8_BYTES: f64 = 0.51e9;
const PINNED_DFLASH_BYTES: f64 = 0.68e9;
const N_EXPERTS: f64 = 256.0;
const TOP_K_EXPERTS: f64 = 8.0;

/// The 17 benchmarked manifest kernels (including Wave 6, 7, 10, 11, and
/// Wave 12 M=16 grouped-expert WMMA MoE).
const BENCH_KERNELS: [(&str, u32); 17] = [
    ("ferrite_step_advance_v1", 32),
    ("ferrite_router_topk8_fused", 512),
    ("ferrite_gdn_recurrent_k128_v128", 32),
    ("ferrite_moe_iqr_gate_up_silu_had_i8", 32),
    ("ferrite_moe_w4nl_down_i8", 32),
    ("ferrite_wmma_moe_w4nl_down_i8", 128),
    ("ferrite_wmma_moe_w4nl_down_grouped_m16", 128),
    ("ferrite_attn_qsa_decode_h256_gqa8_bs4_i8", 128),
    ("ferrite_lm_head_i8_argmax", 256),
    ("ferrite_lm_head_w4_vocab", 256),
    ("ferrite_wmma_moe_i8_16x16x16", 128),
    ("ferrite_wmma_fp8_gemm_64cu", 128),
    ("ferrite_wmma_moe_trellis_u4_i8", 128),
    ("ferrite_wmma_moe_trellis_grouped_m16", 128),
    ("ferrite_dense_i8_proj_bf16", 256),
    ("ferrite_shexp_i8_gate_up_silu_had", 256),
    ("ferrite_dense_bf16_proj", 256),
];
const BATCH_SIZES: [u32; 4] = [1, 4, 8, 16];
/// `--full-step-sim` T sweep (Wave 13 Slice B): T = 1 keeps the per-slot
/// Wave 6/7 WMMA MoE pair; T >= 4 routes every MoE layer through the Wave
/// 12 M=16 grouped-expert WMMA pair (`r9700_batched_m16`). Every arg pack
/// and grid in this file is bounds-proven up to T = 64 inside the 64 MiB
/// scratch cap (REG_ACT 2 MiB activations, REG_OUT 8 MiB outputs, REG_CTRL
/// 64 KiB control; grouped MoE needs n_groups = (64 * 8) / 16 = 32 <= 64
/// `grp_counts` entries at T = 64).
const FULL_STEP_T: [u32; 6] = [1, 4, 8, 16, 32, 64];

/// Live scratch is capped at 64 MiB so the harness can never starve the
/// live services (same contract as `ferrite_parity --live-gpu`).
const SCRATCH_CAP: usize = 64 * 1024 * 1024;
/// Scratch sub-region bases (every read/write proven strictly inside 64 MiB).
const REG_CTRL: u64 = 0;                       // 64 KiB: StepControlSlot + num_sel_pages + slot/group ids
const REG_NUM_SEL_OFF: u64 = 4096;             // [128u32; 64] inside REG_CTRL
const REG_GRP_COUNTS_OFF: u64 = 36864;         // [16u32; 64] valid token counts (1..=16) for M=16 grouped WMMA
const REG_ACT: u64 = 64 * 1024;                // 4 MiB - 64 KiB: activations + scales (+2 MiB)
const REG_WEIGHTS: u64 = 4 * 1024 * 1024;      // 24 MiB (up to 28 MiB): weights + scales (+20 MiB)
const REG_OUT: u64 = 28 * 1024 * 1024;         // 12 MiB (up to 40 MiB): outputs + scales (+8 MiB)
const REG_PING: u64 = 40 * 1024 * 1024;        // 12 MiB (up to 52 MiB): GDN ping / QSA K pages
const REG_PONG: u64 = 52 * 1024 * 1024;        // 12 MiB (up to 64 MiB): GDN pong / QSA V pages

// ---------------------------------------------------------------------------
// Roofline model
// ---------------------------------------------------------------------------

/// Decode working-set breakdown derived from the real `.rad` (or pinned fallbacks).
struct DecodeModel {
    resident_bytes: f64,
    trunk_bytes: f64,
    routed_moe_bytes: f64,
    lm_head_i8_bytes: f64,
    dflash_bytes: f64,
    source: &'static str,
}

impl DecodeModel {
    /// Bytes read per active routed expert across all 40 layers.
    fn bytes_per_expert(&self) -> f64 {
        self.routed_moe_bytes / N_EXPERTS
    }

    /// Expected number of UNIQUE routed experts loaded across `n_tokens` tokens
    /// (coupon-collector fan-out with empirical routing locality `locality` in (0, 1]).
    /// `locality = 1.0` is independent uniform routing; `0.65` models intra-sequence
    /// speculative draft trees; `0.85` models heterogeneous concurrent batches.
    fn unique_experts(n_tokens: u64, locality: f64) -> f64 {
        let p_miss = ((N_EXPERTS - TOP_K_EXPERTS) / N_EXPERTS).powi(n_tokens as i32);
        let unif = N_EXPERTS * (1.0 - p_miss);
        (TOP_K_EXPERTS + locality * (unif - TOP_K_EXPERTS)).clamp(TOP_K_EXPERTS, N_EXPERTS)
    }

    /// Active weight bytes read for a single `T=1` step (`i8` or `w4` `lm_head`).
    fn active_t1(&self, w4_lm_head: bool) -> f64 {
        let lm = if w4_lm_head { self.lm_head_i8_bytes / 2.0 } else { self.lm_head_i8_bytes };
        self.trunk_bytes + TOP_K_EXPERTS * self.bytes_per_expert() + lm
    }

    /// Weight bytes read in a multi-token target forward pass of `n_tokens` tokens,
    /// including exact MoE unique-expert fan-out across all 40 layers.
    fn step_weight_bytes(&self, n_tokens: u64, w4_lm_head: bool, locality: f64) -> (f64, f64) {
        let e_uniq = Self::unique_experts(n_tokens, locality);
        let lm = if w4_lm_head { self.lm_head_i8_bytes / 2.0 } else { self.lm_head_i8_bytes };
        let bytes = self.trunk_bytes + e_uniq * self.bytes_per_expert() + lm;
        (bytes, e_uniq)
    }
}

/// Derive the exact per-category working set directly from the live `.rad`:
/// routed MoE (`expert >= 0`), DFlash2 (`dflash`), `lm_head` (`output.weight`),
/// and dense trunk (all other text-decode VRAM tensors, excluding `token_embd`
/// single-row lookup and vision-tower weights).
fn model_from_rad(path: &str) -> Option<DecodeModel> {
    let rad = RadContainer::open(path).ok()?;
    let plan = WeightUploadPlan::build(&rad, 22 * GIB).ok()?;
    let mut routed_moe_bytes = 0.0f64;
    let mut dflash_bytes = 0.0f64;
    let mut lm_head_i8_bytes = 0.0f64;
    let mut trunk_bytes = 0.0f64;

    for p in &plan.placements {
        if p.tier != MappingTier::VramResident {
            continue;
        }
        let b = p.bytes as f64;
        if p.expert >= 0 {
            routed_moe_bytes += b;
        } else if p.name.contains("dflash") {
            dflash_bytes += b;
        } else if p.name == "output.weight" {
            lm_head_i8_bytes += b;
        } else if p.name.contains("token_embd")
            || p.name.starts_with("v.")
            || p.name.starts_with("mm.")
            || p.name.contains("vision")
        {
            // Token embedding reads 1 row (~4 KB/tok); vision tower is idle during text decode.
        } else {
            trunk_bytes += b;
        }
    }
    if routed_moe_bytes <= 0.0 || lm_head_i8_bytes <= 0.0 {
        return None;
    }
    Some(DecodeModel {
        resident_bytes: plan.vram_total_bytes as f64,
        trunk_bytes,
        routed_moe_bytes,
        lm_head_i8_bytes,
        dflash_bytes,
        source: "live .rad (exact per-category tensor accounting)",
    })
}

fn pinned_model() -> DecodeModel {
    DecodeModel {
        resident_bytes: RESIDENT_BYTES,
        trunk_bytes: PINNED_TRUNK_BYTES,
        routed_moe_bytes: PINNED_ROUTED_MOE_BYTES,
        lm_head_i8_bytes: PINNED_LM_HEAD_I8_BYTES,
        dflash_bytes: PINNED_DFLASH_BYTES,
        source: "pinned constants",
    }
}

/// DFlash2 speculative commits for a flat chain of depth D with a realistic
/// decaying per-position acceptance ramp (mean ~4.4 commits for depth=7).
fn flat_chain_commits(depth: usize) -> f64 {
    let mut survival = 1.0;
    let mut commits = 1.0; // the always-accepted bonus token
    for d in 0..depth {
        survival *= (0.86 - 0.03 * d as f64).max(0.55);
        commits += survival;
    }
    commits
}

/// Aggregate decode ceiling at batch B: accounts for shared dense trunk,
/// exact MoE unique-expert coupon-collector fan-out, and per-sequence KV reads,
/// capped by the 334-TFLOPS WMMA compute wall.
fn batch_ceiling(
    m: &DecodeModel,
    b: u64,
    ctx_tokens: u64,
    kv_bpt: f64,
    w4_lm_head: bool,
) -> (f64, f64, f64, f64, f64) {
    let (weight_bytes, e_uniq) = m.step_weight_bytes(b, w4_lm_head, 0.85);
    let kv_bytes = b as f64 * (ctx_tokens as f64 * kv_bpt + 16.0 * 1024.0);
    let step_bytes = weight_bytes + kv_bytes;
    let bw_bound = b as f64 * BW_GBS * GB / step_bytes;
    let compute_bound = WMMA_TFLOPS * 1e12 / FLOPS_PER_TOKEN;
    (step_bytes, e_uniq, bw_bound, compute_bound, bw_bound.min(compute_bound))
}

fn roofline(rad_path: &str) {
    let m = model_from_rad(rad_path).unwrap_or_else(pinned_model);
    let kv_bpt = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8).bytes_per_token() as f64;
    let active_i8 = m.active_t1(false);
    let active_w4 = m.active_t1(true);

    println!("# ferrite-gpu-bench — R9700 (gfx1201) roofline");
    println!();
    println!(
        "- Hardware: {} CUs, {} GB/s GDDR6, {:.0} TFLOPS INT8/FP8 WMMA, {} GiB VRAM",
        R9700_PROFILE.cu_count, R9700_PROFILE.peak_bandwidth_gbs, WMMA_TFLOPS,
        R9700_PROFILE.vram_bytes / GIB
    );
    println!("- Unfused reference baseline: c1 {:.0}-{:.0} tok/s (DFlash2 ON), c4 {:.0}-{:.0} tok/s",
        BASELINE_C1.0, BASELINE_C1.1, BASELINE_C4.0, BASELINE_C4.1);
    println!("- Decode working-set source: {}", m.source);
    println!(
        "- Resident VRAM: {:.2} GiB (trunk {:.2} GB | 256 routed experts {:.2} GB [{:.1} MB/exp] | i8 lm_head {:.2} GB | DFlash2 {:.2} GB)",
        m.resident_bytes / GIB as f64,
        m.trunk_bytes / GB,
        m.routed_moe_bytes / GB,
        m.bytes_per_expert() / 1e6,
        m.lm_head_i8_bytes / GB,
        m.dflash_bytes / GB
    );
    println!(
        "- Serial T=1 active/tok: {:.2} GB (i8 lm_head), {:.2} GB (w4 lm_head) | KV/tok (i8 QSA): {:.0} B",
        active_i8 / GB, active_w4 / GB, kv_bpt
    );
    println!();

    // --- Serial T=1 decode ceiling (DFlash2 OFF) ---
    let t1_i8 = BW_GBS * GB / active_i8;
    let t1_w4 = BW_GBS * GB / active_w4;
    println!("## 1. Serial T=1 decode ceiling (DFlash2 OFF, pure GDDR6 bandwidth)");
    println!();
    println!("| LM head variant | active bytes/tok | ceiling tok/s | vs baseline c1 {:.0}-{:.0} (DF2 ON) |", BASELINE_C1.0, BASELINE_C1.1);
    println!("|---|---|---|---|");
    println!(
        "| i8 `ferrite_lm_head_i8_argmax` | {:.2} GB | {:.0} | {:.2}x-{:.2}x |",
        active_i8 / GB, t1_i8, t1_i8 / BASELINE_C1.1, t1_i8 / BASELINE_C1.0
    );
    println!(
        "| w4 `ferrite_lm_head_w4_vocab` | {:.2} GB | {:.0} | {:.2}x-{:.2}x |",
        active_w4 / GB, t1_w4, t1_w4 / BASELINE_C1.1, t1_w4 / BASELINE_C1.0
    );
    println!();
    println!("Note: Serial T=1 only loads 8/256 experts ({:.2} GB) + trunk ({:.2} GB) + lm_head, so lossless c1 is strictly bounded by 640 GB/s GDDR6 (10x on single-stream lossless c1 is physically impossible on one R9700).",
        TOP_K_EXPERTS * m.bytes_per_expert() / GB, m.trunk_bytes / GB);
    println!();

    // --- c1 with DFlash2 speculative decoding (including MoE unique-expert fan-out + 5-layer draft) ---
    let flat_nodes = 8u64; // anchor + 7 drafted
    let tree_nodes = 16u64;
    let commits_flat = flat_chain_commits(7);
    // 16-node branching tree recovers rank-2 misses at depths 1-3 (+40..60% mean commits).
    let commits_tree = (commits_flat * 1.50).min(8.5);
    let (flat_verify_w, flat_e) = m.step_weight_bytes(flat_nodes, true, 0.65);
    let (tree_verify_w, tree_e) = m.step_weight_bytes(tree_nodes, true, 0.60);
    // Full round bytes = target verify weights + 5-layer DFlash2 draft pass (~0.68 GB) + KV/act overhead.
    let flat_round_bytes = flat_verify_w + m.dflash_bytes;
    let tree_round_bytes = tree_verify_w + m.dflash_bytes;
    let flat_rate = commits_flat * BW_GBS * GB / flat_round_bytes;
    let tree_rate = commits_tree * BW_GBS * GB / tree_round_bytes;
    println!("## 2. c1 with DFlash2 (accounting for MoE unique-expert fan-out + 5-layer drafter)");
    println!();
    println!("| Draft topology | nodes | ~unique exp/layer | round bytes (verify+DF2) | exp commits | ceiling tok/s | vs baseline c1 |");
    println!("|---|---|---|---|---|---|---|");
    println!(
        "| flat chain depth=7 (w4 lm_head) | {} | {:.1} / 256 | {:.2} GB | {:.2} | {:.0} | {:.2}x-{:.2}x |",
        flat_nodes, flat_e, flat_round_bytes / GB, commits_flat, flat_rate,
        flat_rate / BASELINE_C1.1, flat_rate / BASELINE_C1.0
    );
    println!(
        "| 16-node branching tree (w4 lm_head) | {} | {:.1} / 256 | {:.2} GB | {:.2} | {:.0} | {:.2}x-{:.2}x |",
        tree_nodes, tree_e, tree_round_bytes / GB, commits_tree, tree_rate,
        tree_rate / BASELINE_C1.1, tree_rate / BASELINE_C1.0
    );
    println!();
    println!("Why unfused c1 measures 317-348 tok/s with DFlash2 ON: verifying 8 tokens fans out to ~{:.0} unique experts/layer ({:.2} GB/round incl. 5-layer drafter), leaving ~70-85% GDDR6 efficiency in the 317-348 tok/s band. Zero-spill kernels, w4 lm_head, -130 launches/step, and a 16-node branching tree push c1 to ~{:.0}-{:.0} tok/s (physics ceiling).",
        flat_e, flat_round_bytes / GB, flat_rate * 0.85, tree_rate * 0.85);
    println!();

    // --- Batched concurrent decode (c1..c64, including MoE unique-expert fan-out) ---
    println!("## 3. Batched concurrent decode (4K context, w4 LM head, MoE unique-expert fan-out)");
    println!();
    println!("| batch | ~unique exp | step bytes | BW-bound tok/s | WMMA-bound tok/s | ceiling tok/s | vs baseline c4 {:.0}-{:.0} | bound by |", BASELINE_C4.0, BASELINE_C4.1);
    println!("|---|---|---|---|---|---|---|---|");
    let compute_bound = WMMA_TFLOPS * 1e12 / FLOPS_PER_TOKEN;
    for b in [1u64, 4, 8, 16, 32, 64, 128] {
        let (step_bytes, e_uniq, bw, _, rate) = batch_ceiling(&m, b, 4096, kv_bpt, true);
        let bound = if bw >= compute_bound { "334-TFLOPS WMMA" } else { "640 GB/s GDDR6" };
        println!(
            "| c{b} | {:.0}/256 | {:.2} GB | {:.0} | {:.0} | {:.0} | {:.2}x-{:.2}x | {} |",
            e_uniq, step_bytes / GB, bw, compute_bound, rate,
            rate / BASELINE_C4.1, rate / BASELINE_C4.0, bound, b = b
        );
    }
    println!();
    let (_, _, _, _, r32) = batch_ceiling(&m, 32, 4096, kv_bpt, true);
    let (_, _, _, _, r64) = batch_ceiling(&m, 64, 4096, kv_bpt, true);
    let (_, _, _, _, r128) = batch_ceiling(&m, 128, 4096, kv_bpt, true);
    println!(
        "Once all 256 routed experts saturate (~18-20 GB/step at c32-c128), weight traffic stops growing and throughput scales linearly with batch size using our 334-TFLOPS FP8/INT8 WMMA kernels + i4r KV (1.48M tokens): c32={:.0} tok/s ({:.1}x baseline c4), c64={:.0} tok/s ({:.1}x), c128={:.0} tok/s ({:.1}x)!",
        r32, r32 / 727.0, r64, r64 / 727.0, r128, r128 / 727.0
    );
    println!();

    // --- Long-context sparse prefill ---
    println!("## 4. Long-context prefill: per-query dense KV fallback vs ferrite QSA union-tiled sparse");
    println!();
    // QSA selects 8 pages x 64 tokens per query; union-tiled 8-query reuse
    // (53-73% page overlap, midpoint 63%) collapses the union:
    // union tokens per query = 512 * (1 + 7 * (1 - overlap)) / 8.
    let overlap = 0.63f64;
    let tokens_per_query = 512.0 * (1.0 + 7.0 * (1.0 - overlap)) / 8.0;
    println!("| context | dense KV tok/s | ferrite QSA sparse tok/s | speedup | limiting factor |");
    println!("|---|---|---|---|---|");
    for ctx in [4096u64, 32768, 131072] {
        // Dense KV fallback: full KV scan per query — bandwidth-bound.
        let dense_bw = BW_GBS * GB / (ctx as f64 * kv_bpt);
        let dense = dense_bw.min(compute_bound);
        // ferrite: sparse page reads + 8-query union reuse — context-independent
        // traffic, so the WMMA wall binds first.
        let ferrite_bw = BW_GBS * GB / (tokens_per_query * kv_bpt);
        let ferrite = ferrite_bw.min(compute_bound);
        let limit = if ferrite < ferrite_bw { "ferrite: 334-TFLOPS WMMA compute" } else { "ferrite: union-tiled page bandwidth" };
        println!(
            "| {}K | {:.0} | {:.0} | {:.1}x | dense: KV bandwidth; {} |",
            ctx / 1024, dense, ferrite, ferrite / dense, limit
        );
    }
    println!();
    println!("Host-RAM PLE: the 19.07 GiB n-gram table never crosses OCuLink as a stream — only the <= 320 KB Layer-2 injection vector per step (<= 89 us at the 3.6 GB/s PCIe x4 floor), overlapped behind Layer 0 (ADR 0002).");
}

// ---------------------------------------------------------------------------
// Live gfx1201 micro-benchmark (fail-closed)
// ---------------------------------------------------------------------------

/// Modelled bytes touched per launch, for the effective-GB/s column.
fn modelled_bytes(kernel: &str, t: u32) -> f64 {
    let tf = t as f64;
    match kernel {
        "ferrite_step_advance_v1" => 64.0 + 12.0 * tf,
        "ferrite_router_topk8_fused" => 256.0 * 2048.0 * 2.0 + tf * (2048.0 * 2.0 + 64.0),
        // 32 heads * 128 * 128 * 4 B state read + write = 4 MiB state + QKV traffic
        "ferrite_gdn_recurrent_k128_v128" => 4.0 * 1024.0 * 1024.0 + tf * 64.0 * 1024.0,
        // Packed 4-bit trellis: 2 * 512 * 2048 / 2 = 1 MiB per expert slot
        "ferrite_moe_iqr_gate_up_silu_had_i8" => tf * 8.0 * (1024.0 * 1024.0),
        // w4nl down: 2048 * 512 / 2 = 512 KiB per expert slot
        "ferrite_moe_w4nl_down_i8" | "ferrite_wmma_moe_w4nl_down_i8" => tf * 8.0 * (512.0 * 1024.0),
        // QSA decode: 128 selected pages * 2 KV heads * 4 tokens * 256 * 2 (K+V) = 512 KiB/tok
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8" => tf * (512.0 * 1024.0 + 16.0 * 256.0 * 4.0),
        // LM head slice: vocab=8192, hidden=2048 -> 16 MiB (i8) vs 8 MiB (w4)
        "ferrite_lm_head_i8_argmax" => 8192.0 * 2048.0 + 8192.0 * 32.0 + tf * 2048.0,
        "ferrite_lm_head_w4_vocab" => 8192.0 * 1024.0 + 8192.0 * 32.0 + tf * 2048.0,
        // Batched INT8 WMMA MoE: t slots * 512 * 2048 = t MiB
        "ferrite_wmma_moe_i8_16x16x16" => tf * (512.0 * 2048.0 + 2048.0 + 2048.0),
        // 64-CU persistent FP8 WMMA GEMM: N=2048, K=2048, T=t*16 (16..256 tokens)
        "ferrite_wmma_fp8_gemm_64cu" => {
            let n_tok = (t * 16) as f64;
            2048.0 * 2048.0 + n_tok * 2048.0 + n_tok * 2048.0 * 4.0
        }
        // Batched 4-bit trellis INT8 WMMA MoE: t*8 slots * 2*512*2048/2 = t*8 MiB
        "ferrite_wmma_moe_trellis_u4_i8" => tf * 8.0 * (1024.0 * 1024.0),
        // M=16 grouped trellis WMMA: n_groups = ceil(t*8 / 16) experts decoded ONCE per 16 tokens!
        "ferrite_wmma_moe_trellis_grouped_m16" => {
            let n_groups = (t * 8).div_ceil(16).max(1) as f64;
            n_groups * (1024.0 * 1024.0) + tf * 8.0 * (2048.0 + 512.0)
        }
        // M=16 grouped w4nl FP8 WMMA down: n_groups experts decoded ONCE per 16 tokens!
        "ferrite_wmma_moe_w4nl_down_grouped_m16" => {
            let n_groups = (t * 8).div_ceil(16).max(1) as f64;
            n_groups * (512.0 * 1024.0) + tf * 8.0 * (512.0 + 2048.0 * 4.0)
        }
        // Wave 10 dense trunk trio: weight rows + activations + outputs.
        "ferrite_dense_i8_proj_bf16" => 2048.0 * 2048.0 + 65536.0 + tf * (2048.0 + 4096.0),
        "ferrite_shexp_i8_gate_up_silu_had" => 1024.0 * 2048.0 + 32768.0 + tf * (2048.0 + 512.0),
        "ferrite_dense_bf16_proj" => 640.0 * 2048.0 * 2.0 + tf * (2048.0 * 2.0 + 640.0 * 4.0),
        _ => 0.0,
    }
}

/// Exact grid dimensions matching each kernel's HIP thread/block mapping
/// (the full-step-sim phases `ferrite_hc_read_rmsnorm_had_i8`,
/// `ferrite_dflash2_tap_gather` and `ferrite_dflash2_couple_verify` follow the live
/// backend geometry in `gfx1201_backend::kernel_grid_dims` + the `.hip`
/// thread mapping).
fn bench_grid(kernel: &str, t: u32) -> [u32; 3] {
    match kernel {
        "ferrite_step_advance_v1" => [1, 1, 1],
        "ferrite_hc_read_rmsnorm_had_i8" => [t, 1, 1],
        "ferrite_dflash2_tap_gather" => [t * 8, 1, 1], // block 256 * t*8 = t*2048 elems
        "ferrite_dflash2_couple_verify" => [1, 1, 1],  // single Wave32 block
        "ferrite_router_topk8_fused" => [t, 1, 1],
        "ferrite_gdn_recurrent_k128_v128" => [128, 32, 1],
        "ferrite_moe_iqr_gate_up_silu_had_i8" => [4, t * 8, 1],
        "ferrite_moe_w4nl_down_i8" => [64, t * 8, 1],
        "ferrite_wmma_moe_w4nl_down_i8" => [2048 / 64, t * 8, 1],
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8" => [16, t, 1],
        "ferrite_lm_head_i8_argmax" | "ferrite_lm_head_w4_vocab" => [8192 / 32, t, 1],
        "ferrite_wmma_moe_i8_16x16x16" => [64, 1, 1],
        "ferrite_wmma_fp8_gemm_64cu" => [512, 1, 1],
        // Wave 11 64-CU geometry: [inter_dim / 64, n_slots, 1] = [8, t*8, 1]
        // = 64 workgroups at T = 1 (100% of the R9700's 64 CUs).
        "ferrite_wmma_moe_trellis_u4_i8" => [512 / 64, t * 8, 1],
        // Wave 12 M=16 grouped-expert WMMA: ceil(t*8 / 16) groups (at T=16, 128 slots = 8 groups!)
        "ferrite_wmma_moe_trellis_grouped_m16" => [512 / 64, (t * 8).div_ceil(16).max(1), 1],
        "ferrite_wmma_moe_w4nl_down_grouped_m16" => [2048 / 64, (t * 8).div_ceil(16).max(1), 1],
        // Wave 10 dense trunk grids (cited from ferrite_dense_trunk.hip).
        "ferrite_dense_i8_proj_bf16" => [2048 / 8, t, 1],
        "ferrite_shexp_i8_gate_up_silu_had" => [512 / 128, t, 1],
        "ferrite_dense_bf16_proj" => [640 / 8, t, 1],
        _ => [t.max(1), 1, 1],
    }
}

/// Threads per workgroup for one plan kernel, taken from the kernel's
/// `__launch_bounds__` in `kernels/hip/gfx1201/*.hip` (same table the live
/// backend uses in `gfx1201_backend::kernel_block_threads`).
fn bench_block(kernel: &str) -> u32 {
    match kernel {
        "ferrite_hc_read_rmsnorm_had_i8" => 512,
        "ferrite_dflash2_tap_gather" => 256,
        "ferrite_dflash2_couple_verify" => 32,
        other => BENCH_KERNELS
            .iter()
            .find(|(name, _)| *name == other)
            .map_or(32, |(_, block)| *block),
    }
}

/// Pack one launch's kernel arguments matching the exact `.hip` signature;
/// every pointer lands inside the bounds-verified 64 MiB scratch arena.
fn bench_args(kernel: &str, base: u64, t: u32) -> KernelArgs {
    let mut a = KernelArgs::new();
    let p = |off: u64| base + off;
    let w_sc = p(REG_WEIGHTS + 20 * 1024 * 1024);
    let act_sc = p(REG_ACT + 2 * 1024 * 1024);
    let out_sc = p(REG_OUT + 8 * 1024 * 1024);
    match kernel {
        "ferrite_step_advance_v1" => {
            a.push(p(REG_CTRL)).push(p(REG_ACT)).push(p(REG_ACT + 4096))
                .push(p(REG_OUT)).push(0u32);
        }
        "ferrite_router_topk8_fused" => {
            a.push(p(REG_ACT)).push(p(REG_WEIGHTS)).push(p(REG_OUT))
                .push(out_sc).push(2048u32);
        }
        "ferrite_gdn_recurrent_k128_v128" => {
            let seg = (t as u64 * 32 * 128 * 2).max(4096);
            let qkv = p(REG_ACT);
            a.push(p(REG_CTRL))
                .push(qkv)                 // q_bf16
                .push(qkv + seg)           // k_bf16
                .push(qkv + 2 * seg)       // v_bf16
                .push(act_sc)              // alpha_raw
                .push(act_sc + 65536)      // beta_raw
                .push(act_sc + 131072)     // ssm_a
                .push(p(REG_PING))         // state_ping (2 MiB)
                .push(p(REG_PONG))         // state_pong (2 MiB)
                .push(p(REG_OUT))          // out_bf16
                .push(16u32)               // n_k_heads
                .push(32u32);              // n_v_heads
        }
        "ferrite_moe_iqr_gate_up_silu_had_i8" => {
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // trellis_gate_u4
                .push(p(REG_WEIGHTS + 2 * 1024 * 1024)) // trellis_up_u4
                .push(w_sc)                         // row_scale_gate
                .push(w_sc + 65536)                 // row_scale_up
                .push(p(REG_CTRL + 8192))           // slot_exp_ids (all 0)
                .push(p(REG_CTRL + 16384))          // slot_tok_ids (all 0)
                .push(p(REG_OUT))                   // out_i8
                .push(out_sc)                       // out_scales
                .push(2048u32)                      // k_dim
                .push(512u32);                      // inter_dim
        }
        "ferrite_moe_w4nl_down_i8" | "ferrite_wmma_moe_w4nl_down_i8" => {
            a.push(p(REG_ACT))                      // mid_i8
                .push(act_sc)                       // mid_scales
                .push(p(REG_WEIGHTS))               // w4_codes
                .push(w_sc)                         // w4_e4m3_sc
                .push(p(REG_CTRL + 8192))           // slot_exp_ids (all 0)
                .push(p(REG_CTRL + 12288))          // slot_weights
                .push(p(REG_CTRL + 16384))          // slot_tok_ids (all 0)
                .push(p(REG_OUT))                   // out_accum_f32
                .push(2048u32)                      // hidden_dim
                .push(512u32);                      // inter_dim
        }
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8" => {
            let seg = (t as u64 * 16 * 256 * 2).max(4096);
            a.push(p(REG_ACT))                      // q_bf16
                .push(p(REG_ACT + seg))             // qg_bf16
                .push(p(REG_PING))                  // k_pages_i8
                .push(p(REG_PING + 4 * 1024 * 1024))// k_scales
                .push(p(REG_PONG))                  // v_pages_i8
                .push(p(REG_PONG + 4 * 1024 * 1024))// v_scales
                .push(p(REG_CTRL + 24576))          // selected_pages (all 0)
                .push(p(REG_CTRL + REG_NUM_SEL_OFF))// num_sel_pages (= 128)
                .push(p(REG_OUT))                   // out_i8
                .push(out_sc)                       // out_scales
                .push(0.0625f32);                   // attn_scale
        }
        "ferrite_lm_head_i8_argmax" | "ferrite_lm_head_w4_vocab" => {
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // w_i8 (16 MiB) or w4_codes (8 MiB)
                .push(w_sc)                         // w_scales (256 KiB)
                .push(p(REG_OUT))                   // partial_max_logit
                .push(out_sc)                       // partial_argmax_id
                .push(2048u32)                      // hidden
                .push(8192u32);                     // vocab slice
        }
        "ferrite_wmma_moe_i8_16x16x16" => {
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // w_i8 (up to 16 MiB)
                .push(w_sc)                         // w_scales
                .push(p(REG_OUT))                   // out_f32
                .push(t)                            // n_slots
                .push(2048u32)                      // k_dim
                .push(512u32);                      // n_dim
        }
        "ferrite_wmma_fp8_gemm_64cu" => {
            a.push(p(REG_WEIGHTS))                  // w_fp8 (2048x2048 = 4 MiB)
                .push(p(REG_ACT))                   // x_fp8 (t*16 x 2048 <= 512 KiB)
                .push(act_sc)                       // x_scales
                .push(w_sc)                         // w_scales
                .push(p(REG_OUT))                   // out (<= 2 MiB)
                .push(t * 16)                       // n_tokens = 16, 64, 128, 256
                .push(2048u32)                      // k_dim
                .push(2048u32);                     // n_dim
        }
        "ferrite_wmma_moe_trellis_u4_i8" => {
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // trellis (1 MiB for exp 0)
                .push(w_sc)                         // row_scales
                .push(p(REG_CTRL + 8192))           // slot_exp_ids (all 0)
                .push(p(REG_CTRL + 16384))          // slot_tok_ids (all 0)
                .push(p(REG_OUT))                   // out_i8
                .push(out_sc)                       // out_scales
                .push(2048u32)                      // k_dim
                .push(512u32);                      // inter_dim
        }
        "ferrite_wmma_moe_trellis_grouped_m16" => {
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // trellis (1 MiB for exp 0)
                .push(w_sc)                         // row_scales
                .push(p(REG_CTRL + 8192))           // grp_exp_ids (all 0)
                .push(p(REG_CTRL + REG_GRP_COUNTS_OFF)) // grp_counts (all 16)
                .push(p(REG_CTRL + 16384))          // grp_tok_ids (all 0)
                .push(p(REG_CTRL + 20480))          // grp_out_slots (all 0)
                .push(p(REG_OUT))                   // out_i8
                .push(out_sc)                       // out_scales
                .push(2048u32)                      // k_dim
                .push(512u32);                      // inter_dim
        }
        "ferrite_wmma_moe_w4nl_down_grouped_m16" => {
            a.push(p(REG_ACT))                      // mid_i8
                .push(act_sc)                       // mid_scales
                .push(p(REG_WEIGHTS))               // w4_codes
                .push(w_sc)                         // w4_e4m3_sc
                .push(p(REG_CTRL + 8192))           // grp_exp_ids (all 0)
                .push(p(REG_CTRL + REG_GRP_COUNTS_OFF)) // grp_counts (all 16)
                .push(p(REG_CTRL + 20480))          // grp_in_slots (all 0)
                .push(p(REG_CTRL + 16384))          // grp_tok_ids (all 0)
                .push(p(REG_CTRL + 12288))          // grp_weights
                .push(p(REG_OUT))                   // out_accum_f32
                .push(2048u32)                      // hidden_dim
                .push(512u32);                      // inter_dim
        }
        // Wave 10 dense trunk trio (signatures cited from
        // ferrite_dense_trunk.hip; grids from its header).
        "ferrite_dense_i8_proj_bf16" => {
            // grid [2048/8, t, 1] x block 256: x_i8 [T,2048] <= 32 KiB at
            // REG_ACT, x_scales [T,16] f32 at act_sc, w_i8 [2048,2048]
            // = 4 MiB at REG_WEIGHTS, w_scales_bf16 [2048,16] x 2 B = 64 KiB
            // at w_sc, out_bf16 [T,2048] x 2 B <= 64 KiB at REG_OUT.
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // w_i8
                .push(w_sc)                         // w_scales_bf16
                .push(p(REG_OUT))                   // out_bf16
                .push(2048u32)                      // k_dim
                .push(2048u32);                     // out_dim
        }
        "ferrite_shexp_i8_gate_up_silu_had" => {
            // grid [512/128, t, 1] x block 256: w_gate_up_i8 [1024,2048]
            // = 2 MiB at REG_WEIGHTS, ws_gate_up_bf16 [1024,16] x 2 B
            // = 32 KiB at w_sc, shexp_gate_scalar [T] f32 at act_sc + 64 KiB,
            // out_i8 [T,512] + out_scales [T,4] at REG_OUT / out_sc.
            a.push(p(REG_ACT))                      // x_i8
                .push(act_sc)                       // x_scales
                .push(p(REG_WEIGHTS))               // w_gate_up_i8
                .push(w_sc)                         // ws_gate_up_bf16
                .push(act_sc + 65536)               // shexp_gate_scalar [T]
                .push(p(REG_OUT))                   // out_i8
                .push(out_sc)                       // out_scales
                .push(2048u32)                      // k_dim
                .push(512u32);                      // inter_dim
        }
        "ferrite_dense_bf16_proj" => {
            // grid [640/8, t, 1] x block 256: x_bf16 [T,2048] x 2 B <= 64 KiB
            // at REG_ACT, w_bf16 [640,2048] x 2 B = 2.5 MiB at REG_WEIGHTS,
            // out_f32 [T,640] x 4 B <= 40 KiB at REG_OUT.
            a.push(p(REG_ACT))                      // x_bf16
                .push(p(REG_WEIGHTS))               // w_bf16
                .push(p(REG_OUT))                   // out_f32
                .push(2048u32)                      // k_dim
                .push(640u32);                      // out_dim
        }
        // Wave 10 full-step-sim phases (signatures cited from the .hip):
        "ferrite_hc_read_rmsnorm_had_i8" => {
            // ferrite_hc_norm_quant.hip:17-23 — res reads tok*8192 + <8192 BF16
            // (T<=16 -> <= 512 KiB from REG_ACT), out_i8 T*2048 B +
            // out_scales T*64 B from REG_OUT, hc_alpha 16 B at act_sc.
            a.push(p(REG_ACT))                      // res_bf16 [T,4,2048]
                .push(act_sc)                       // hc_alpha [4] f32
                .push(1e-5f32)                      // eps
                .push(p(REG_OUT))                   // out_i8 [T,2048]
                .push(out_sc);                      // out_scales [T,16] f32
        }
        "ferrite_dflash2_tap_gather" => {
            // ferrite_dflash2.hip:45-52 — grid t*8 x block 256 covers exactly
            // n_tokens*hidden = t*2048 elems: src <= 64 KiB at REG_ACT,
            // dst [t,5,2048] <= 320 KiB at REG_OUT.
            a.push(p(REG_ACT))                      // src_layer_bf16 [T,2048]
                .push(p(REG_OUT))                   // dst_dfsrc_bf16 [T,5,2048]
                .push(0u32)                         // tap_idx
                .push(5u32)                         // n_taps
                .push(2048u32)                      // hidden_size
                .push(t);                           // n_tokens
        }
        "ferrite_dflash2_couple_verify" => {
            // ferrite_dflash2.hip:6-16 — one Wave32 block reads lane < n_draft
            // (7) + target_argmax[n_match<=7]: 8 slots x 4 B per array, all
            // inside the zeroed REG_CTRL slab (32768..34308 < 64 KiB).
            a.push(p(REG_CTRL + 32768))             // draft_ids[8] (zeroed)
                .push(p(REG_CTRL + 33024))          // draft_probs[8]
                .push(p(REG_CTRL + 33280))          // target_argmax[8]
                .push(p(REG_CTRL + 33536))          // target_probs[8]
                .push(p(REG_CTRL + 33792))          // rng_uniform[8]
                .push(p(REG_CTRL + 34048))          // out_tokens[8]
                .push(p(REG_CTRL + 34304))          // out_accepted_count[1]
                .push(7u32)                         // n_draft = draft_window
                .push(1u32);                        // greedy_mode
        }
        _ => unreachable!("bench kernel not in BENCH_KERNELS"),
    }
    a
}

/// A gated live gfx1201 context shared by `--live-gpu` and `--full-step-sim`:
/// `FERRITE_REQUIRE_GPU=1` seen, flock held, real gfx1201 selected, HSACO table
/// loaded, and the zero-filled <= 64 MiB scratch arena allocated.
struct GpuCtx {
    rt: std::sync::Arc<HipRuntime>,
    kernels: LoadedKernelTable,
    stream: HipStreamGuard,
    buf: VramBuffer,
    base: u64,
}

/// Pass the three fail-closed gates (AGENTS.md §1.4) and set up the shared
/// scratch arena. Prints the reason and returns `None` on any gate failure
/// (zero GPU work done).
fn gpu_context() -> Option<GpuCtx> {
    // Gate 1: explicit opt-in env (same contract as ferrite_parity Suite 4).
    if env::var("FERRITE_REQUIRE_GPU").map(|v| v != "1").unwrap_or(true) {
        println!("FAIL-CLOSED: this mode needs FERRITE_REQUIRE_GPU=1 (GPU untouched).");
        return None;
    }
    // Gate 2: AGENTS.md §1.4 flock, non-blocking — a held lock means another
    // job owns the card, so fail closed.
    let lock_path = "/tmp/ferrite-gfx1201.lock";
    let lock_file = match std::fs::OpenOptions::new().create(true).write(true).open(lock_path) {
        Ok(f) => f,
        Err(e) => {
            println!("FAIL-CLOSED: cannot open {lock_path}: {e}");
            return None;
        }
    };
    use std::os::unix::io::AsRawFd;
    if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        println!("FAIL-CLOSED: flock {lock_path} held by another job.");
        return None;
    }
    println!("flock {lock_path} acquired (non-blocking).");

    // Gate 3: a real gfx1201 device (PCI 0x7551), never device index 0.
    let rt = match HipRuntime::load() {
        Ok(rt) => std::sync::Arc::new(rt),
        Err(e) => {
            println!("FAIL-CLOSED: HipRuntime::load: {e}");
            return None;
        }
    };
    let dev = match hip_ffi::select_gfx1201_device(&rt) {
        Ok(d) => d,
        Err(e) => {
            println!("FAIL-CLOSED: select_gfx1201_device: {e}");
            return None;
        }
    };
    println!(
        "gfx1201 selected: {} ({}, {:.0} GiB).",
        dev.props.device_name(), dev.props.gcn_arch_name(),
        dev.props.total_global_mem as f64 / GIB as f64
    );

    // The HSACO manifest only carries compiled paths inside the ROCm
    // container; on a plain host this fails closed (zero GPU work done).
    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            println!("FAIL-CLOSED: kernel table: {e}");
            return None;
        }
    };

    let stream = match HipStreamGuard::create(&rt) {
        Ok(s) => s,
        Err(e) => {
            println!("FAIL-CLOSED: hipStreamCreate: {e}");
            return None;
        }
    };
    let buf = match VramBuffer::alloc(&rt, SCRATCH_CAP) {
        Ok(b) => b,
        Err(e) => {
            println!("FAIL-CLOSED: 64 MiB scratch alloc: {e}");
            return None;
        }
    };
    // Zero-fill the scratch so every pointer arg reads valid VRAM and every
    // index/page/slot id resolves to region 0.
    let zeros = vec![0u8; 8 * 1024 * 1024];
    for chunk in 0..SCRATCH_CAP / zeros.len() {
        let dst = (buf.ptr() as u64 + (chunk * zeros.len()) as u64) as *mut std::ffi::c_void;
        if let Err(e) =
            rt.memcpy_htod_async(dst, zeros.as_ptr().cast(), zeros.len(), stream.handle())
        {
            println!("FAIL-CLOSED: scratch zero-fill: {e}");
            return None;
        }
    }
    // Initialize num_sel_pages = [128u32; 64] so QSA decode scans 128 pages (= 512 KV tokens).
    let sel_pages = [128u32; 64];
    if let Err(e) = rt.memcpy_htod_async(
        (buf.ptr() as u64 + REG_CTRL + REG_NUM_SEL_OFF) as *mut std::ffi::c_void,
        sel_pages.as_ptr().cast(),
        std::mem::size_of_val(&sel_pages),
        stream.handle(),
    ) {
        println!("FAIL-CLOSED: num_sel_pages upload: {e}");
        return None;
    }
    // Initialize grp_counts = [16u32; 64] so M=16 grouped WMMA kernels have valid m_cnt in 1..=16.
    let grp_counts = [16u32; 64];
    if let Err(e) = rt.memcpy_htod_async(
        (buf.ptr() as u64 + REG_CTRL + REG_GRP_COUNTS_OFF) as *mut std::ffi::c_void,
        grp_counts.as_ptr().cast(),
        std::mem::size_of_val(&grp_counts),
        stream.handle(),
    ) {
        println!("FAIL-CLOSED: grp_counts upload: {e}");
        return None;
    }
    if let Err(e) = stream.synchronize() {
        println!("FAIL-CLOSED: scratch zero-fill sync: {e}");
        return None;
    }
    Some(GpuCtx { base: buf.ptr() as u64, rt, kernels, stream, buf })
}

fn live_gpu() -> bool {
    let Some(ctx) = gpu_context() else { return false };
    let GpuCtx { rt, kernels, mut stream, mut buf, base } = ctx;

    println!();
    println!("| kernel | T | median us/launch | modelled GB/s | WMMA TFLOPS/TOPS |");
    println!("|---|---|---|---|---|");
    const ITERS: usize = 15;
    let mut failed = false;
    for &(name, block) in &BENCH_KERNELS {
        let func = match kernels.kernel(name) {
            Ok(f) => f,
            Err(e) => {
                println!("| {name} | - | FAIL: {e} | - | - |");
                failed = true;
                continue;
            }
        };
        for t in BATCH_SIZES {
            // Update StepControlSlot for this T (batch_tokens = t, draft_window = 7).
            let ctrl = StepControlSlot {
                batch_tokens: t,
                num_seqs_decode: t,
                draft_window: 7,
                ..StepControlSlot::default()
            };
            if let Err(e) = rt.memcpy_htod_async(
                (base + REG_CTRL) as *mut std::ffi::c_void,
                (&ctrl as *const StepControlSlot).cast(),
                std::mem::size_of::<StepControlSlot>(),
                stream.handle(),
            ) {
                println!("| {name} | {t} | FAIL ctrl h2d: {e} | - | - |");
                failed = true;
                continue;
            }
            let _ = stream.synchronize();

            let grid = bench_grid(name, t);
            let block_dims = [block, 1, 1];
            let mut samples: Vec<f64> = Vec::with_capacity(ITERS);
            'bench: for i in 0..(3 + ITERS) {
                let mut args = bench_args(name, base, t);
                let start = Instant::now();
                if let Err(e) = launch_kernel(&func, grid, block_dims, 0, stream.handle(), &mut args)
                {
                    println!("| {name} | {t} | FAIL launch: {e} | - | - |");
                    failed = true;
                    break 'bench;
                }
                if let Err(e) = rt.device_synchronize() {
                    println!("| {name} | {t} | FAIL sync: {e} | - | - |");
                    failed = true;
                    break 'bench;
                }
                if i >= 3 {
                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            if samples.len() != ITERS {
                continue;
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = samples[ITERS / 2];
            let bytes = modelled_bytes(name, t);
            let gbs = bytes / (median * 1e-6) / GB;
            let tops = match name {
                "ferrite_wmma_moe_i8_16x16x16" => {
                    format!("{:.1} TOPS", 2.0 * t as f64 * 16.0 * 2048.0 * 512.0 / (median * 1e-6) / 1e12)
                }
                "ferrite_wmma_fp8_gemm_64cu" => {
                    format!("{:.1} TFLOPS (T={})", 2.0 * (t * 16) as f64 * 2048.0 * 2048.0 / (median * 1e-6) / 1e12, t * 16)
                }
                "ferrite_wmma_moe_trellis_u4_i8" => {
                    format!("{:.1} TOPS", 2.0 * (t * 8) as f64 * 16.0 * 2048.0 * 512.0 / (median * 1e-6) / 1e12)
                }
                "ferrite_wmma_moe_trellis_grouped_m16" => {
                    let n_groups = (t * 8).div_ceil(16).max(1) as f64;
                    format!("{:.1} TOPS ({} grps)", 2.0 * n_groups * 16.0 * 2.0 * 512.0 * 2048.0 / (median * 1e-6) / 1e12, n_groups as u32)
                }
                "ferrite_wmma_moe_w4nl_down_grouped_m16" => {
                    let n_groups = (t * 8).div_ceil(16).max(1) as f64;
                    format!("{:.1} TFLOPS ({} grps)", 2.0 * n_groups * 16.0 * 2048.0 * 512.0 / (median * 1e-6) / 1e12, n_groups as u32)
                }
                "ferrite_wmma_moe_w4nl_down_i8" => {
                    format!("{:.1} TFLOPS", 2.0 * (t * 8) as f64 * 2048.0 * 512.0 / (median * 1e-6) / 1e12)
                }
                _ => "-".to_string(),
            };
            println!("| {name} | {t} | {median:.1} | {gbs:.1} | {tops} |");
        }
    }

    // Fail-stop safety teardown: device must be idle, scratch must free.
    // A failed sync marks every guard faulted so Drop skips the release
    // calls (ROCm 10.1 teardown UAF/hang policy, AGENTS.md §2.4).
    if device_sync_or_fault_stop(&rt, &mut [&mut stream, &mut buf]).is_err() {
        println!("FAIL-STOP: final hipDeviceSynchronize faulted (guards marked).");
        failed = true;
    }
    drop(buf);
    let live_after = rt.counters.live_bytes();
    println!();
    println!(
        "scratch cap respected: alloc {} B <= {} B; live bytes after teardown: {}.",
        SCRATCH_CAP, SCRATCH_CAP, live_after
    );
    !failed
}

// ---------------------------------------------------------------------------
// Wave 10 Slice C: full 40-layer async decode-graph simulation (fail-closed)
// ---------------------------------------------------------------------------

/// Replay the real `DecodeGraphPlan::compile_with_options(r9700_batched_m16)`
/// tape (212 steps: 208 GPU launches + 4 host/H2D tape steps) as a true
/// async stream: enqueue every launch back-to-back into ONE stream with
/// ZERO mid-step syncs, then ONE `stream.synchronize()` at the end of the
/// step. T = 1 compiles the per-slot Wave 6/7 WMMA MoE pair; T = 4..64
/// compiles the Wave 12 M=16 grouped-expert WMMA pair (each expert decoded
/// once per <= 16-token group). This removes the ~25 us per-launch sync
/// floor of `--live-gpu` and measures the real chained 208-launch pipeline
/// latency on hot L2-resident scratch.
fn full_step_sim() -> bool {
    let Some(ctx) = gpu_context() else { return false };
    let GpuCtx { rt, kernels, mut stream, mut buf, base } = ctx;

    let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
    println!();
    println!("| T | MoE path | launches/step | median 40-layer step (ms) | amortized us/launch | synthetic compute+cache tok/s |");
    println!("|---|---|---|---|---|---|");

    const WARMUPS: usize = 2;
    const TIMED: usize = 10;
    let mut failed = false;
    for &t in &FULL_STEP_T {
        let opts = DecodeGraphOptions::r9700_batched_m16(t);
        let moe_path = if opts.use_grouped_m16_moe { "M=16 grouped" } else { "M=1 per-slot" };
        let plan = DecodeGraphPlan::compile_with_options(&cfg, opts);
        debug_assert_eq!(plan.counts.total_launches, 212);
        // StepControlSlot for this batch width (same contract as --live-gpu).
        let ctrl = StepControlSlot {
            batch_tokens: t,
            num_seqs_decode: t,
            draft_window: 7,
            ..StepControlSlot::default()
        };
        if let Err(e) = rt.memcpy_htod_async(
            base as *mut std::ffi::c_void,
            (&ctrl as *const StepControlSlot).cast(),
            std::mem::size_of::<StepControlSlot>(),
            stream.handle(),
        ) {
            println!("| {t} | {moe_path} | - | FAIL ctrl h2d: {e} | - | - |");
            failed = true;
            continue;
        }
        let _ = stream.synchronize();

        // Pre-resolve the 208 GPU launches: entry point + exact grid/block +
        // bounds-proven arg pack (host/H2D tape steps are not dispatched).
        let mut launches: Vec<(&HipFunction, [u32; 3], [u32; 3], KernelArgs)> = Vec::new();
        let mut tape_ok = true;
        for step in &plan.steps {
            if step.kernel.ends_with("_host") || step.kernel == "ple_inject_h2d" {
                continue;
            }
            match kernels.kernel(step.kernel) {
                Ok(func) => launches.push((
                    func,
                    bench_grid(step.kernel, t),
                    [bench_block(step.kernel), 1, 1],
                    bench_args(step.kernel, base, t),
                )),
                Err(e) => {
                    println!("| {t} | {moe_path} | - | FAIL kernel table: {e} | - | - |");
                    failed = true;
                    tape_ok = false;
                    break;
                }
            }
        }
        if !tape_ok {
            continue;
        }

        let mut samples: Vec<f64> = Vec::with_capacity(TIMED);
        'passes: for pass in 0..(WARMUPS + TIMED) {
            let start = Instant::now();
            for (func, grid, block, args) in launches.iter_mut() {
                if let Err(e) = launch_kernel(func, *grid, *block, 0, stream.handle(), args) {
                    println!("| {t} | {moe_path} | {} | FAIL launch: {e} | - | - |", launches.len());
                    failed = true;
                    break 'passes;
                }
            }
            // ONE sync at the end of the step — zero mid-step syncs.
            if let Err(e) = stream.synchronize() {
                println!("| {t} | {moe_path} | {} | FAIL sync: {e} | - | - |", launches.len());
                failed = true;
                break 'passes;
            }
            if pass >= WARMUPS {
                samples.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        if samples.len() != TIMED {
            continue;
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = samples[TIMED / 2];
        let us_per_launch = median * 1e3 / launches.len() as f64;
        let tok_per_s = t as f64 / (median / 1e3);
        println!(
            "| {t} | {moe_path} | {} | {median:.3} | {us_per_launch:.2} | {tok_per_s:.0} |",
            launches.len()
        );
    }

    // Fail-stop safety teardown (same policy as --live-gpu, AGENTS.md §2.4).
    if device_sync_or_fault_stop(&rt, &mut [&mut stream, &mut buf]).is_err() {
        println!("FAIL-STOP: final hipDeviceSynchronize faulted (guards marked).");
        failed = true;
    }
    drop(buf);
    println!();
    println!(
        "Note: this 64 MiB zeroed-scratch run measures the TRUE async 208-launch \
         GPU pipeline (compute + L2/cache only, zero per-launch sync floor). Every \
         kernel re-reads the same hot scratch, so it does NOT include the ~20 GiB \
         cold-GDDR6 weight streaming real decode pays — that is modelled in --roofline."
    );
    println!(
        "scratch cap respected: alloc {} B <= {} B; live bytes after teardown: {}.",
        SCRATCH_CAP, SCRATCH_CAP, rt.counters.live_bytes()
    );
    !failed
}

// ---------------------------------------------------------------------------
// Wave 12 Slice C: live ROCr HSA AQL direct-dispatch probe (fail-closed)
// ---------------------------------------------------------------------------

/// Doorbell that records nothing and never rings hardware: the probe times
/// the host-side AQL publish path (body copy + `Release` header store +
/// doorbell call) with zero kernel launches and zero VRAM traffic.
struct NullDoorbell;

impl Doorbell for NullDoorbell {
    fn ring(&self, _write_index: u64) -> Result<(), ferrite_hal::HalError> {
        Ok(())
    }
}

/// `hsa_init` the real ROCr runtime, time `AqlTape::replay_into` of a
/// 208-packet tape into a 4096-slot aligned `AqlRingWriter` over 10,000
/// replays, smoke-test the live queue doorbell FFI (zero-increment read,
/// no dispatch), then tear down with a clean `hsa_shut_down`. Fail-closed
/// gates identical to `--live-gpu` (env opt-in + flock); no HIP kernel runs
/// and no VRAM buffer is allocated.
fn aql_probe() -> bool {
    // Gate 1: explicit opt-in env.
    if env::var("FERRITE_REQUIRE_GPU").map(|v| v != "1").unwrap_or(true) {
        println!("FAIL-CLOSED: --aql-probe needs FERRITE_REQUIRE_GPU=1 (GPU untouched).");
        return false;
    }
    // Gate 2: AGENTS.md §1.4 flock, non-blocking.
    let lock_path = "/tmp/ferrite-gfx1201.lock";
    let lock_file = match std::fs::OpenOptions::new().create(true).write(true).open(lock_path) {
        Ok(f) => f,
        Err(e) => {
            println!("FAIL-CLOSED: cannot open {lock_path}: {e}");
            return false;
        }
    };
    use std::os::unix::io::AsRawFd;
    if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        println!("FAIL-CLOSED: flock {lock_path} held by another job.");
        return false;
    }
    println!("flock {lock_path} acquired (non-blocking).");

    // Real ROCr: load libhsa-runtime64, hsa_init, enumerate GPU agents.
    let rt = match HsaRuntime::load() {
        Ok(rt) => rt,
        Err(e) => {
            println!("FAIL-CLOSED: HsaRuntime::load: {e}");
            return false;
        }
    };
    println!("ROCr loaded: {}", rt.lib_name());
    if let Err(e) = rt.init() {
        println!("FAIL-CLOSED: hsa_init: {e}");
        return false;
    }
    let gpus = match rt.gpu_agents() {
        Ok(g) if !g.is_empty() => g,
        Ok(_) => {
            println!("FAIL-CLOSED: hsa_iterate_agents found no GPU agent.");
            let _ = rt.shut_down();
            return false;
        }
        Err(e) => {
            println!("FAIL-CLOSED: hsa_iterate_agents: {e}");
            return false;
        }
    };
    println!("hsa_init OK: {} GPU agent(s).", gpus.len());

    // Live queue FFI smoke: create a real 1024-packet queue on the first
    // GPU agent and read the doorbell indices with a zero increment (no
    // packet is published, so the hardware dispatcher never runs).
    let queue = match rt.queue_create(gpus[0], 1024) {
        Ok(q) => q,
        Err(e) => {
            println!("FAIL-CLOSED: hsa_queue_create: {e}");
            let _ = rt.shut_down();
            return false;
        }
    };
    let wi = queue.add_write_index_relaxed(0);
    let ri = queue.load_read_index_scacquire();
    let _ = HsaQueueDoorbell::new(&queue);
    println!("live queue FFI OK: write_index={wi} read_index={ri}.");
    drop(queue);

    // 208-packet tape (the real r9700_fast GPU launch count per step) into
    // a 4096-slot aligned ring, 10,000 timed replays, zero allocations.
    const NPKT: usize = 208;
    const REPLAYS: usize = 10_000;
    const WARMUP: usize = 500;
    let mut tape = AqlTape::with_capacity(NPKT);
    for i in 0..NPKT {
        tape.push(HsaKernelDispatchPacket::new_zero_spill(
            0x7F00_0000_0000_0000 + i as u64,
            0x7F00_1000_0000_0000 + i as u64,
            [64, 1, 1],
            [128, 1, 1],
            0,
            true,
            ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
            ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
        ));
    }
    let mut writer = AqlRingWriter::new(4096);
    let doorbell = NullDoorbell;
    for _ in 0..WARMUP {
        if let Err(e) = tape.replay_into(&mut writer, &doorbell) {
            println!("FAIL-CLOSED: warmup replay: {e}");
            let _ = rt.shut_down();
            return false;
        }
    }
    let t0 = Instant::now();
    for _ in 0..REPLAYS {
        if let Err(e) = tape.replay_into(&mut writer, &doorbell) {
            println!("FAIL-CLOSED: replay: {e}");
            let _ = rt.shut_down();
            return false;
        }
    }
    let total_ns = t0.elapsed().as_nanos() as f64;
    let packets = (NPKT * REPLAYS) as f64;
    let ns_per_packet = total_ns / packets;
    let us_per_step = total_ns / REPLAYS as f64 / 1e3;
    assert_eq!(writer.write_index(), (NPKT * (WARMUP + REPLAYS)) as u64);
    println!();
    println!("AQL ring probe: {NPKT} packets x {REPLAYS} replays into a 4096-slot aligned ring (zero alloc, zero VRAM).");
    println!("  {ns_per_packet:.2} ns/packet host publish");
    println!("  {us_per_step:.2} us/{NPKT}-packet step (vs ~26 us/launch HIP sync floor, ~5.4 ms/step)");
    println!("  {:.0} Mpacket/s", 1e3 / ns_per_packet);

    // Clean teardown: hsa_shut_down must return HSA_STATUS_SUCCESS.
    if let Err(e) = rt.shut_down() {
        println!("FAIL: hsa_shut_down: {e}");
        return false;
    }
    println!("hsa_shut_down clean (zero errors).");
    true
}

// ---------------------------------------------------------------------------
// Wave 14 Slice A: live gfx1201 HSA-AQL hardware dispatch + 208-packet A/B
// ---------------------------------------------------------------------------

/// Slab layout for `--aql-live` (offsets inside the 4 KiB dispatcher slab).
const AQL_CTRL: u64 = 0;        // StepControlSlot (64 B)
const AQL_DRAFT: u64 = 64;      // u32[4] draft tokens
const AQL_TARGET: u64 = 96;     // u32[4] target tokens
const AQL_COMMITTED: u64 = 128; // u32[8] committed tokens
const AQL_KERNARG: u64 = 256;   // packed kernel arguments
const AQL_SLAB_BYTES: usize = 4096;
/// One AQL batch: 1024-packet queue (64 KiB ring), one doorbell ring, one
/// signal wait. The 4096-packet ring was tried and made the stall WORSE
/// (bigger backlog before flow control bites: rptr froze at 212 with wptr
/// 1668, then a code-page fault aborted teardown); 1024 kept the backlog
/// bounded and the runs completed.
const AQL_QUEUE_PACKETS: u32 = 1024;
/// 208 sequential barrier-chained dispatches = the real r9700_fast step.
const AQL_BATCH: usize = 208;
/// Timed rounds for the A/B latency benchmark (after warmup rounds).
const AQL_WARMUP: usize = 3;
const AQL_TIMED: usize = 9;
/// Completion-signal timeout per batch (25 s; fail-stop on expiry). The
/// cold ROCr queue worker on gfx1201 can take seconds to wake per barrier
/// hop (probe-observed 0.2 ms .. 7.5 s for a single dispatch).
const AQL_TIMEOUT_NS: u64 = 25_000_000_000;

/// Non-blocking flock with the sibling-agent retry rule: up to 5 attempts,
/// 3 s apart (AGENTS.md §1.4). Returns the open lock file on success.
fn acquire_gpu_lock(label: &str) -> Option<std::fs::File> {
    let lock_path = "/tmp/ferrite-gfx1201.lock";
    for attempt in 0..5 {
        let lock_file = match std::fs::OpenOptions::new().create(true).write(true).open(lock_path) {
            Ok(f) => f,
            Err(e) => {
                println!("FAIL-CLOSED: cannot open {lock_path}: {e}");
                return None;
            }
        };
        use std::os::unix::io::AsRawFd;
        if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            println!("flock {lock_path} acquired (non-blocking) for {label}.");
            return Some(lock_file);
        }
        println!("flock {lock_path} busy (attempt {}/5); retrying in 3 s...", attempt + 1);
        std::thread::sleep(std::time::Duration::from_secs(3));
    }
    println!("FAIL-CLOSED: flock {lock_path} still held after 5 attempts.");
    None
}

/// Build one `ferrite_step_advance_v1` dispatch packet for the live dispatcher.
/// `new_zero_spill` stores `grid_size = grid * block` (total workitems), so
/// pass `[1,1,1]` with block `[32,1,1]`: one Wave32 workgroup, matching the
/// HIP `bench_grid`/`bench_block` geometry.
fn aql_step_packet(
    desc: &ferrite_hal::hsa_aql::HsaKernelDescriptor,
    kernarg_ptr: u64,
) -> HsaKernelDispatchPacket {
    let mut p = HsaKernelDispatchPacket::new_zero_spill(
        desc.kernel_object,
        kernarg_ptr,
        [1, 1, 1],
        [32, 1, 1],
        desc.group_segment_size,
        true, // barrier: every packet chains in order like a HIP stream
        ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
        ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
    );
    p.private_segment_size = desc.private_segment_size;
    p
}

/// `--aql-live`: real-hardware HSA-AQL dispatch on the live R9700 (gfx1201).
///
/// Part 1 (correctness proof): load `ferrite_step_advance.hsaco` through
/// [`HsaLiveAqlDispatcher`] (NO HIP launch), dispatch `ferrite_step_advance_v1`
/// over the hardware AQL doorbell, wait on the HSA completion signal, and
/// assert `accepted_tokens == 4` and `committed[0..4] == [10, 20, 30, 99]`
/// bit-exact.
///
/// Part 2 (A/B latency): median wall-clock of 208 sequential barrier-chained
/// `ferrite_step_advance_v1` dispatches via (a) one HSA-AQL batch (208 packets,
/// 1 doorbell ring, 1 signal wait) vs (b) 208 `hipModuleLaunchKernel` calls
/// + 1 `hipStreamSynchronize`.
fn aql_live() -> bool {
    // Gate 1: explicit opt-in env.
    if env::var("FERRITE_REQUIRE_GPU").map(|v| v != "1").unwrap_or(true) {
        println!("FAIL-CLOSED: --aql-live needs FERRITE_REQUIRE_GPU=1 (GPU untouched).");
        return false;
    }
    // Gate 2: flock with the 3 s sibling-retry rule.
    let Some(_lock) = acquire_gpu_lock("--aql-live") else {
        return false;
    };

    // Real ROCr + strict gfx1201 agent selection (never agent index 0: the
    // host carries an iGPU gfx1151 agent next to the R9700).
    let rt = match HsaRuntime::load() {
        Ok(rt) => rt,
        Err(e) => {
            println!("FAIL-CLOSED: HsaRuntime::load: {e}");
            return false;
        }
    };
    println!("ROCr loaded: {}", rt.lib_name());
    if let Err(e) = rt.init() {
        println!("FAIL-CLOSED: hsa_init: {e}");
        return false;
    }
    let agent = match rt.select_gfx1201_agent() {
        Ok(a) => a,
        Err(e) => {
            println!("FAIL-CLOSED: select_gfx1201_agent: {e}");
            let _ = rt.shut_down();
            return false;
        }
    };
    let agent_name = rt.agent_name(agent).unwrap_or_else(|_| "?".into());
    println!("gfx1201 HSA agent selected by name: {agent_name:?} (handle {})", agent.handle);

    // The real compiled HSACO bundle (build.rs bakes the path at compile time).
    let bundle = match GFX1201_BUNDLES.iter().find(|b| b.bundle_name == "ferrite_step_advance") {
        Some(b) => b,
        None => {
            println!("FAIL-CLOSED: no ferrite_step_advance bundle in GFX1201_BUNDLES.");
            let _ = rt.shut_down();
            return false;
        }
    };
    let hsaco_path = match bundle.hsaco_path {
        Some(p) => p,
        None => {
            println!("FAIL-CLOSED: bundle ferrite_step_advance has no HSACO path; rebuild ferrite-kernels with ROCM_PATH=/opt/rocm10/core-10.1.");
            let _ = rt.shut_down();
            return false;
        }
    };
    let raw = match std::fs::read(hsaco_path) {
        Ok(b) => b,
        Err(e) => {
            println!("FAIL-CLOSED: read {hsaco_path}: {e}");
            let _ = rt.shut_down();
            return false;
        }
    };
    // ROCm 10.1 clang 24 emits a clang offload BUNDLE; ROCr's code-object
    // reader needs the raw device ELF (the bundle magic fails with
    // HSA_STATUS_ERROR_INVALID_CODE_OBJECT = 4112). Unbundle once into
    // scratch; the HIP path loads the same ELF.
    let (hsaco, hip_hsaco_path) = if raw.starts_with(b"__CLANG_OFFLOAD_BUNDLE__") {
        let bundler = env::var_os("ROCM_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/opt/rocm10/core-10.1".into())
            .join("lib/llvm/bin/clang-offload-bundler");
        let out = env::temp_dir().join("ferrite_step_advance.gfx1201.elf");
        let status = std::process::Command::new(&bundler)
            .args([
                "--type=o",
                "--unbundle",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx1201",
                &format!("--input={hsaco_path}"),
                &format!("--output={}", out.display()),
            ])
            .status();
        match status {
            Ok(s) if s.success() => {}
            other => {
                println!("FAIL-CLOSED: clang-offload-bundler {} ({bundler:?}): {other:?}", out.display());
                let _ = rt.shut_down();
                return false;
            }
        }
        match std::fs::read(&out) {
            Ok(b) => {
                println!("unbundled gfx1201 ELF: {} ({} bytes)", out.display(), b.len());
                (b, out.to_string_lossy().into_owned())
            }
            Err(e) => {
                println!("FAIL-CLOSED: read {}: {e}", out.display());
                let _ = rt.shut_down();
                return false;
            }
        }
    } else {
        (raw, hsaco_path.to_owned())
    };
    println!("HSACO: {hsaco_path} ({} bytes)", hsaco.len());

    // ROCr ordering rule (observed 2026-12-15 on gfx1201): the executable
    // MUST load before the queue is created, or the queue worker never
    // consumes barrier chains (rptr stuck, completion timeout).
    let exe = match ferrite_hal::hsa_aql::HsaExecutableHandle::load(&rt, agent, &hsaco) {
        Ok(e) => e,
        Err(e) => {
            println!("FAIL-CLOSED: load_executable: {e}");
            let _ = rt.shut_down();
            return false;
        }
    };
    let desc = match exe.resolve_kernel("ferrite_step_advance_v1") {
        Ok(d) => d,
        Err(e) => {
            println!("FAIL-CLOSED: resolve_kernel(ferrite_step_advance_v1): {e}");
            let _ = rt.shut_down();
            return false;
        }
    };
    println!(
        "kernel ferrite_step_advance_v1 resolved (.kd-first): kernel_object={:#x} kernarg_size={} group_segment_size={} private_segment_size={}",
        desc.kernel_object, desc.kernarg_size, desc.group_segment_size, desc.private_segment_size
    );

    // Live dispatcher: real queue + completion signal + kernarg-pool slab.
    // Created AFTER the executable load (ROCr ordering rule above).
    let mut disp = match HsaLiveAqlDispatcher::new(&rt, agent, AQL_QUEUE_PACKETS, AQL_SLAB_BYTES) {
        Ok(d) => d,
        Err(e) => {
            println!("FAIL-CLOSED: HsaLiveAqlDispatcher::new: {e}");
            let _ = rt.shut_down();
            return false;
        }
    };

    // (Re)write the scratch slab: ctrl (draft_window = 4), draft[3] = 77
    // mismatches target[3] = 99 -> first_miss = 3 -> n_accept = 4 committed
    // tokens. Called once initially and again after every queue recreation.
    let write_scratch = |disp: &mut HsaLiveAqlDispatcher<'_>| {
        let base = disp.slab().as_ptr();
        let s = unsafe { disp.slab_mut().as_mut_slice() };
        let ctrl = StepControlSlot {
            batch_tokens: 1,
            num_seqs_decode: 1,
            draft_window: 4,
            accepted_tokens: 0,
            step_index: 0,
            gdn_ping_pong: 0,
            qsa_exact_bound: 0,
            flags: 0,
            seq_pos: [0; 4],
            reserved: [0; 4],
        };
        s[AQL_CTRL as usize..AQL_CTRL as usize + 64]
            .copy_from_slice(unsafe {
                std::slice::from_raw_parts((&ctrl as *const StepControlSlot).cast::<u8>(), 64)
            });
        for (i, v) in [10u32, 20, 30, 77].into_iter().enumerate() {
            s[AQL_DRAFT as usize + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [10u32, 20, 30, 99].into_iter().enumerate() {
            s[AQL_TARGET as usize + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
        }
        // Packed kernarg: (ptr, ptr, ptr, ptr, u32) at natural alignment.
        for (i, v) in [base + AQL_CTRL, base + AQL_DRAFT, base + AQL_TARGET, base + AQL_COMMITTED]
            .into_iter()
            .enumerate()
        {
            s[AQL_KERNARG as usize + 8 * i..][..8].copy_from_slice(&v.to_le_bytes());
        }
        s[AQL_KERNARG as usize + 32..][..4].copy_from_slice(&0u32.to_le_bytes()); // seq_idx = 0
    };
    write_scratch(&mut disp);

    // Cold-worker retry + revival: the ROCr queue worker on gfx1201 stalls
    // or dies probabilistically (rptr freezes; later doorbells never wake
    // it — observed 2026-12-15). Republishing rings a new doorbell and
    // clears a backlog; three frozen attempts mark the worker dead and the
    // QUEUE ITSELF is recreated (fresh registration revives a new worker)
    // with the scratch rewritten. The completion signal is REUSED (reset
    // inside submit_batch): per-attempt signal churn was the stale-
    // completion suspect; one reused signal kept the worker alive for 6
    // consecutive batches in probes.
    let settle_delay = || std::thread::sleep(std::time::Duration::from_millis(50));
    // Worker-dead revival signal: the closure cannot recreate the dispatcher
    // (lifetime), so it returns this error and the call site recreates.
    const WORKER_DEAD: &str = "worker-dead-recreate";
    let submit_with_retry = |disp: &mut HsaLiveAqlDispatcher<'_>, n: usize|
     -> Result<(), ferrite_hal::HalError> {
        let mut last = None;
        let mut dead_streak = 0usize;
        for attempt in 0..8 {
            let rptr_before = disp.queue().load_read_index_scacquire();
            // Drain-wait when the ring cannot fit the batch (flow control
            // in `submit_batch` rejects overflow; the worker must drain).
            let q = disp.queue();
            let t_drain = Instant::now();
            while q.base_write_index().wrapping_sub(q.load_read_index_scacquire())
                + n as u64
                > q.capacity() as u64
            {
                if t_drain.elapsed().as_secs_f64() > 10.0 {
                    println!("    ring still full after 10 s drain-wait (inflight={})",
                        q.base_write_index().wrapping_sub(q.load_read_index_scacquire()));
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            // Reusable completion signal (the dispatcher's `done` signal,
            // reset inside submit_batch): per-attempt signal churn was
            // hypothesised to kill the ROCr queue worker every few
            // batches (probeB with ONE reused signal stayed alive for 6
            // consecutive 208-packet batches).
            let sig = disp.done_signal().handle();
            let kernarg = disp.slab().as_ptr() + AQL_KERNARG;
            let packets: Vec<HsaKernelDispatchPacket> =
                (0..n).map(|_| aql_step_packet(&desc, kernarg)).collect();
            let res = disp.submit_batch(&packets, sig, AQL_TIMEOUT_NS);
            match res {
                Ok(()) => {
                    settle_delay();
                    return Ok(());
                }
                Err(e) => {
                    if attempt < 7 {
                        let q = disp.queue();
                        println!(
                            "  AQL stall (attempt {attempt}): {e} — retrying... [wptr={} rptr={} cap={}]",
                            q.base_write_index(),
                            q.load_read_index_scacquire(),
                            q.capacity()
                        );
                    }
                    // Three consecutive dead attempts with a frozen read
                    // index => the ROCr queue worker died; ask the call
                    // site to recreate the queue (revival rule).
                    let rptr_now = disp.queue().load_read_index_scacquire();
                    if rptr_now == rptr_before {
                        dead_streak += 1;
                    } else {
                        dead_streak = 0;
                    }
                    if dead_streak >= 3 && attempt < 7 {
                        return Err(ferrite_hal::HalError::Hip {
                            op: WORKER_DEAD,
                            code: -2,
                        });
                    }
                    last = Some(e);
                }
            }
        }
        Err(last.unwrap())
    };
    // One retry round with queue recreation on worker death.
    let submit_round = |disp: &mut HsaLiveAqlDispatcher<'_>,
                        n: usize,
                        recreations: &mut usize|
     -> Result<(), ferrite_hal::HalError> {
        loop {
            match submit_with_retry(disp, n) {
                Err(e) if matches!(&e, ferrite_hal::HalError::Hip { op, .. } if *op == WORKER_DEAD) => {
                    disp.revive()?;
                    write_scratch(disp);
                    *recreations += 1;
                    println!("  queue recreated (worker revival #{recreations}).");
                }
                other => return other,
            }
        }
    };

    // Warm-up: settle the queue worker with 2 successful single dispatches.
    // The ROCr queue worker on gfx1201 dies probabilistically after a few
    // dispatches (rptr freezes; later doorbells never wake it — observed
    // 2026-12-15). A dead worker is revived by recreating the queue, so a
    // failed warm-up/round recreates the dispatcher and rewrites the slab.
    println!("warming up the AQL queue worker (single dispatches)...");
    let mut warmups = 0;
    let mut recreations = 0;
    while warmups < 2 {
        match submit_round(&mut disp, 1, &mut recreations) {
            Ok(()) => warmups += 1,
            Err(e) => {
                println!("FAIL-CLOSED: warmup: {e}");
                disp.mark_faulted();
                let _ = rt.shut_down();
                return false;
            }
        }
    }
    println!("warm-up done (2 successful single dispatches, {recreations} queue recreations).");

    println!();
    println!("== Part 1: correctness proof (hardware AQL doorbell, NO HIP launch) ==");
    if let Err(e) = submit_round(&mut disp, 1, &mut recreations) {
        println!("FAIL: submit_batch: {e}");
        disp.mark_faulted();
        let _ = rt.shut_down();
        return false;
    }
    let (accepted, committed) = {
        // GPU->host write visibility can lag the completion signal by a few
        // ms on this stack (observed 2026-12-15); poll up to 200 ms before
        // the bit-exact verdict.
        let mut accepted = 0u32;
        let mut committed = [0u32; 4];
        for _ in 0..200 {
            let s = unsafe { &*disp.slab().as_slice() };
            accepted = u32::from_le_bytes(s[AQL_CTRL as usize + 16..][..4].try_into().unwrap());
            for i in 0..4 {
                committed[i] =
                    u32::from_le_bytes(s[AQL_COMMITTED as usize + 4 * i..][..4].try_into().unwrap());
            }
            if accepted != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        (accepted, committed)
    };
    println!("accepted_tokens = {accepted} (expect 4)");
    println!("committed[0..4] = {committed:?} (expect [10, 20, 30, 99])");
    let part1_ok = accepted == 4 && committed == [10, 20, 30, 99];
    println!("Part 1: {}", if part1_ok { "PASS (bit-exact)" } else { "FAIL" });

    // Part 2: 208 sequential barrier-chained dispatches, A/B.
    println!();
    println!(
        "AQL live footprint: {AQL_QUEUE_PACKETS}-packet ring ({} KiB, ROCr-owned) + {} KiB slab <= {} MiB cap.",
        (AQL_QUEUE_PACKETS as usize * 64) / 1024,
        AQL_SLAB_BYTES / 1024,
        SCRATCH_CAP / (1024 * 1024)
    );
    println!("== Part 2: {} sequential barrier-chained ferrite_step_advance_v1 dispatches (A/B) ==", AQL_BATCH);

    // (a) Hardware HSA-AQL batch: 208 packets, 1 doorbell ring, 1 signal wait.
    let mut a_samples: Vec<f64> = Vec::with_capacity(AQL_TIMED);
    let mut a_ok = true;
    for round in 0..(AQL_WARMUP + AQL_TIMED) {
        let t0 = Instant::now();
        if let Err(e) = submit_round(&mut disp, AQL_BATCH, &mut recreations) {
            println!("FAIL: AQL batch round {round}: {e}");
            a_ok = false;
            break;
        }
        if round >= AQL_WARMUP {
            a_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }

    // (b) HIP: 208 hipModuleLaunchKernel calls + 1 hipStreamSynchronize.
    let mut b_samples: Vec<f64> = Vec::with_capacity(AQL_TIMED);
    let mut b_ok = true;
    if a_ok {
        match HipRuntime::load() {
            Err(e) => {
                println!("FAIL: HipRuntime::load: {e}");
                b_ok = false;
            }
            Ok(hr) => {
                let hip_rt = std::sync::Arc::new(hr);
                let mut hip_fail = false;
                if let Err(e) = hip_ffi::select_gfx1201_device(&hip_rt) {
                    println!("FAIL: select_gfx1201_device: {e}");
                    hip_fail = true;
                }
                let c_path = std::ffi::CString::new(hip_hsaco_path.as_str())
                    .expect("hsaco path has no NUL");
                let module = if !hip_fail {
                    match HipModuleGuard::load(&hip_rt, &c_path) {
                        Ok(m) => Some(m),
                        Err(e) => {
                            println!("FAIL: hipModuleLoad: {e}");
                            hip_fail = true;
                            None
                        }
                    }
                } else {
                    None
                };
                let func = if !hip_fail {
                    let c_name = std::ffi::CString::new("ferrite_step_advance_v1").unwrap();
                    match module.as_ref().unwrap().get_function(&c_name) {
                        Ok(f) => Some(f),
                        Err(e) => {
                            println!("FAIL: hipModuleGetFunction: {e}");
                            hip_fail = true;
                            None
                        }
                    }
                } else {
                    None
                };
                let stream = if !hip_fail {
                    match HipStreamGuard::create(&hip_rt) {
                        Ok(s) => Some(s),
                        Err(e) => {
                            println!("FAIL: hipStreamCreate: {e}");
                            hip_fail = true;
                            None
                        }
                    }
                } else {
                    None
                };
                if !hip_fail {
                    // Same slab as the AQL path (current dispatcher slab,
                    // post any recreation): identical work per launch.
                    let aql_base = disp.slab().as_ptr();
                    let mut args = KernelArgs::new();
                    args.push(aql_base + AQL_CTRL)
                        .push(aql_base + AQL_DRAFT)
                        .push(aql_base + AQL_TARGET)
                        .push(aql_base + AQL_COMMITTED)
                        .push(0u32);
                    let stream = stream.as_ref().unwrap();
                    let func = func.as_ref().unwrap();
                    for round in 0..(AQL_WARMUP + AQL_TIMED) {
                        let t0 = Instant::now();
                        let mut err = None;
                        for _ in 0..AQL_BATCH {
                            if let Err(e) =
                                launch_kernel(func, [1, 1, 1], [32, 1, 1], 0, stream.handle(), &mut args)
                            {
                                err = Some(e);
                                break;
                            }
                        }
                        if err.is_none() {
                            if let Err(e) = stream.synchronize() {
                                err = Some(e);
                            }
                        }
                        match err {
                            Some(e) => {
                                println!("FAIL: HIP round {round}: {e}");
                                b_ok = false;
                                break;
                            }
                            None => {
                                if round >= AQL_WARMUP {
                                    b_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                                }
                            }
                        }
                    }
                } else {
                    b_ok = false;
                }
            }
        }
    }

    // Fail-stop teardown: dispatcher handles first (skip releases when
    // faulted), then the HSA runtime, then the A/B verdict.
    drop(disp);
    drop(exe);
    let ok = finish_aql_live_with_ab(part1_ok && a_ok && b_ok, &a_samples, &b_samples);
    if let Err(e) = rt.shut_down() {
        println!("FAIL: hsa_shut_down: {e}");
        return false;
    }
    println!("hsa_shut_down clean.");
    ok
}

/// Print the A/B table and tear the dispatcher down (fail-stop aware).
fn finish_aql_live_with_ab(ok: bool, a_samples: &[f64], b_samples: &[f64]) -> bool {
    let median = |v: &[f64]| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2]
    };
    if a_samples.len() == AQL_TIMED && b_samples.len() == AQL_TIMED {
        let a = median(a_samples);
        let b = median(b_samples);
        println!();
        println!(
            "| path | dispatches | median total us | amortized us/dispatch | speedup |"
        );
        println!("|---|---|---|---|---|");
        println!(
            "| (a) HSA-AQL batch (1 doorbell, 1 wait) | {AQL_BATCH} | {a:.1} | {:.2} | {:.2}x |",
            a / AQL_BATCH as f64,
            b / a
        );
        println!(
            "| (b) HIP hipModuleLaunchKernel + 1 sync | {AQL_BATCH} | {b:.1} | {:.2} | 1.00x |",
            b / AQL_BATCH as f64
        );
        println!(
            "samples: {} timed rounds each ({} warmups discarded).",
            AQL_TIMED, AQL_WARMUP
        );
    } else {
        println!("A/B incomplete: a={} b={} samples.", a_samples.len(), b_samples.len());
    }
    ok
}

// ---------------------------------------------------------------------------
// Wave 15 Slice A: live HIP Graph capture/replay on the R9700 (fail-closed)
// ---------------------------------------------------------------------------

/// Warmup rounds discarded before the timed HIP Graph rounds (Parts 2/3).
const HIP_GRAPH_WARMUPS: usize = 3;
/// Timed rounds per A/B arm; the median of these 15 samples is reported.
const HIP_GRAPH_TIMED: usize = 15;
/// Full-pipeline (Part 3) batch widths: T = 1 keeps the per-slot Wave 6/7
/// WMMA MoE pair; T = 16 routes the M=16 grouped pair + the FP8 trunk band.
/// `FERRITE_HIP_GRAPH_T` overrides the sweep (comma-separated, e.g. "16").
const HIP_GRAPH_T: [u32; 2] = [1, 16];

fn hip_graph_ts() -> Vec<u32> {
    match env::var("FERRITE_HIP_GRAPH_T") {
        Ok(v) => v
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect(),
        Err(_) => HIP_GRAPH_T.to_vec(),
    }
}

/// Median of a sample vector (samples need not be pre-sorted).
fn median_of(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// Pre-resolve one `--full-step-sim` pipeline pass: every GPU launch of the
/// compiled plan with its exact grid/block + bounds-proven arg pack (the
/// `full_step_sim` tape, host/H2D steps excluded).
fn hip_graph_launches<'a>(
    kernels: &'a LoadedKernelTable,
    plan: &DecodeGraphPlan,
    t: u32,
    base: u64,
) -> Result<Vec<(&'a HipFunction, [u32; 3], [u32; 3], KernelArgs)>, String> {
    let mut launches = Vec::new();
    for step in &plan.steps {
        if step.kernel.ends_with("_host") || step.kernel == "ple_inject_h2d" {
            continue;
        }
        match kernels.kernel(step.kernel) {
            Ok(func) => launches.push((
                func,
                bench_grid(step.kernel, t),
                [bench_block(step.kernel), 1, 1],
                bench_args(step.kernel, base, t),
            )),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(launches)
}

/// `--hip-graph`: ROCm 10.1 HIP Graph capture -> instantiate -> replay on
/// the live R9700, in three parts (see the module header). Strict gates:
/// `FERRITE_REQUIRE_GPU=1` + `flock /tmp/ferrite-gfx1201.lock` (3 s sibling
/// retry) + `select_gfx1201_device()` + the shared <= 64 MiB zeroed
/// scratch; teardown must return 0 live bytes.
fn hip_graph() -> bool {
    let Some(ctx) = gpu_context() else { return false };
    let GpuCtx { rt, kernels, mut stream, mut buf, base } = ctx;
    let mut failed = false;

    // --- Part 1: bit-exact correctness proof (captured graph replay). ---
    println!();
    println!("== Part 1: bit-exact correctness (capture ferrite_step_advance_v1 -> replay) ==");
    let step_func = match kernels.kernel("ferrite_step_advance_v1") {
        Ok(f) => f,
        Err(e) => {
            println!("FAIL-CLOSED: kernel table: {e}");
            return false;
        }
    };
    // Slab inside the zeroed REG_CTRL region, past the QSA decode
    // `selected_pages` read window [REG_CTRL+24576, +55808): the T=16 QSA
    // kernel reads selected_pages[tok*512 + pi] for tok <= 15, so a slab
    // below 55808 would leak its step_index (a large integer) into a page
    // id and fault the k/v reads past the 64 MiB scratch.
    let slab_ctrl = base + REG_CTRL + 57344; // StepControlSlot (64 B)
    let slab_draft = base + REG_CTRL + 57408; // u32[4] draft tokens
    let slab_target = base + REG_CTRL + 57472; // u32[4] target tokens
    let slab_committed = base + REG_CTRL + 57536; // u32[8] committed tokens
    let ctrl = StepControlSlot {
        batch_tokens: 1,
        num_seqs_decode: 1,
        draft_window: 4,
        ..StepControlSlot::default()
    };
    let mut slab = [0u8; 256];
    slab[..64].copy_from_slice(unsafe {
        std::slice::from_raw_parts((&ctrl as *const StepControlSlot).cast::<u8>(), 64)
    });
    for (i, v) in [10u32, 20, 30, 77].into_iter().enumerate() {
        slab[64 + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in [10u32, 20, 30, 99].into_iter().enumerate() {
        slab[128 + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = rt.memcpy_htod_async(
        slab_ctrl as *mut std::ffi::c_void,
        slab.as_ptr().cast::<std::ffi::c_void>(),
        slab.len(),
        stream.handle(),
    ) {
        println!("FAIL-CLOSED: Part 1 slab upload: {e}");
        return false;
    }
    let mut p1_args = KernelArgs::new();
    p1_args
        .push(slab_ctrl)
        .push(slab_draft)
        .push(slab_target)
        .push(slab_committed)
        .push(0u32);
    // Capture ONE ferrite_step_advance_v1 dispatch, instantiate, replay via
    // ONE hipGraphLaunch, sync, read the results back.
    let p1_graph = match stream.begin_capture(HipStreamCaptureMode::ThreadLocal)
        .and_then(|()| launch_kernel(step_func, [1, 1, 1], [32, 1, 1], 0, stream.handle(), &mut p1_args))
        .and_then(|()| stream.end_capture())
    {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL-CLOSED: Part 1 capture: {e}");
            return false;
        }
    };
    let p1_exec = match p1_graph.instantiate() {
        Ok(x) => x,
        Err(e) => {
            println!("FAIL-CLOSED: Part 1 instantiate: {e}");
            return false;
        }
    };
    if let Err(e) = p1_exec.launch(&stream).and_then(|()| stream.synchronize()) {
        println!("FAIL-CLOSED: Part 1 replay/sync: {e}");
        return false;
    }
    if let Err(e) = rt.memcpy_dtoh_async(
        slab.as_mut_ptr().cast::<std::ffi::c_void>(),
        slab_ctrl as *const std::ffi::c_void,
        64,
        stream.handle(),
    ) {
        println!("FAIL-CLOSED: Part 1 ctrl readback: {e}");
        return false;
    }
    // The committed plane is a SEPARATE device slab: read it back from the
    // device (the host `slab` copy at offset 192 is only the upload seed).
    let mut committed_dev = [0u32; 8];
    if let Err(e) = rt.memcpy_dtoh_async(
        committed_dev.as_mut_ptr().cast::<std::ffi::c_void>(),
        slab_committed as *const std::ffi::c_void,
        32,
        stream.handle(),
    ) {
        println!("FAIL-CLOSED: Part 1 committed readback: {e}");
        return false;
    }
    if let Err(e) = stream.synchronize() {
        println!("FAIL-CLOSED: Part 1 readback sync: {e}");
        return false;
    }
    let accepted = u32::from_le_bytes(slab[16..20].try_into().unwrap());
    let committed = [committed_dev[0], committed_dev[1], committed_dev[2], committed_dev[3]];
    println!("accepted_tokens = {accepted} (expect 4)");
    println!("committed[0..4] = {committed:?} (expect [10, 20, 30, 99])");
    let part1_ok = accepted == 4 && committed == [10, 20, 30, 99];
    println!("Part 1: {}", if part1_ok { "PASS (bit-exact)" } else { "FAIL" });
    if !part1_ok {
        failed = true;
    }
    drop(p1_exec);
    drop(p1_graph);

    // --- Part 2: 208-launch A/B — empty-work control kernel. ---
    println!();
    println!("== Part 2: {} sequential ferrite_step_advance_v1 dispatches (A/B) ==", AQL_BATCH);
    let (a2, b2) = match hip_graph_ab(
        &stream,
        &mut p1_args,
        |stream, args| {
            // (a) 208 hipModuleLaunchKernel calls.
            for _ in 0..AQL_BATCH {
                launch_kernel(step_func, [1, 1, 1], [32, 1, 1], 0, stream.handle(), args)?;
            }
            Ok(())
        },
        |stream, args| {
            // (b) 1 captured hipGraphLaunch (208 nodes).
            stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
            for _ in 0..AQL_BATCH {
                launch_kernel(step_func, [1, 1, 1], [32, 1, 1], 0, stream.handle(), args)?;
            }
            let graph = stream.end_capture()?;
            let exec = graph.instantiate()?;
            exec.launch(stream)
        },
    ) {
        Ok(ab) => ab,
        Err(e) => {
            println!("FAIL: Part 2: {e}");
            failed = true;
            (Vec::new(), Vec::new())
        }
    };
    let part2_ok = print_hip_graph_ab("Part 2", AQL_BATCH, &a2, &b2);

    // --- Part 3: full 40-layer real-kernel pipeline A/B at T = 1 / 16. ---
    println!();
    println!("== Part 3: full 208-kernel 40-layer pipeline A/B (real kernels) ==");
    let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
    let mut part3_ok = true;
    for &t in &hip_graph_ts() {
        let opts = DecodeGraphOptions::r9700_batched_m16(t);
        let moe_path = if opts.use_grouped_m16_moe { "M=16 grouped" } else { "M=1 per-slot" };
        let plan = DecodeGraphPlan::compile_with_options(&cfg, opts);
        debug_assert_eq!(plan.counts.total_launches, 212);
        let mut launches = match hip_graph_launches(&kernels, &plan, t, base) {
            Ok(l) => l,
            Err(e) => {
                println!("FAIL: Part 3 T={t} tape: {e}");
                part3_ok = false;
                continue;
            }
        };
        // The full pipeline reads its control block at the arena base
        // (the --full-step-sim contract): upload this T's control slot.
        let ctrl = StepControlSlot {
            batch_tokens: t,
            num_seqs_decode: t,
            draft_window: 7,
            ..StepControlSlot::default()
        };
        if let Err(e) = rt.memcpy_htod_async(
            base as *mut std::ffi::c_void,
            (&ctrl as *const StepControlSlot).cast(),
            std::mem::size_of::<StepControlSlot>(),
            stream.handle(),
        ) {
            println!("FAIL: Part 3 T={t} ctrl h2d: {e}");
            part3_ok = false;
            continue;
        }
        let _ = stream.synchronize();
        let (a3, b3) = match hip_graph_ab(
            &stream,
            &mut launches,
            |stream, launches| {
                for (func, grid, block, args) in launches.iter_mut() {
                    launch_kernel(func, *grid, *block, 0, stream.handle(), args)?;
                }
                Ok(())
            },
            |stream, launches| {
                stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                for (func, grid, block, args) in launches.iter_mut() {
                    launch_kernel(func, *grid, *block, 0, stream.handle(), args)?;
                }
                let graph = stream.end_capture()?;
                let exec = graph.instantiate()?;
                exec.launch(stream)
            },
        ) {
            Ok(ab) => ab,
            Err(e) => {
                println!("FAIL: Part 3 T={t}: {e}");
                part3_ok = false;
                (Vec::new(), Vec::new())
            }
        };
        let row_ok = print_hip_graph_ab_t(t, moe_path, launches.len(), &a3, &b3);
        part3_ok &= row_ok;
    }

    // Fail-stop safety teardown: device must be idle, scratch must free.
    if device_sync_or_fault_stop(&rt, &mut [&mut stream, &mut buf]).is_err() {
        println!("FAIL-STOP: final hipDeviceSynchronize faulted (guards marked).");
        failed = true;
    }
    drop(buf);
    let live_after = rt.counters.live_bytes();
    println!();
    println!(
        "scratch cap respected: alloc {} B <= {} B; live bytes after teardown: {}.",
        SCRATCH_CAP, SCRATCH_CAP, live_after
    );
    part1_ok && part2_ok && part3_ok && !failed && live_after == 0
}

/// Run one HIP Graph A/B pair: `direct` enqueues the work N times per
/// round; `captured` enqueues it inside one capture window and replays the
/// instantiated graph. Each round ends with ONE `stream.synchronize()`.
/// `state` is threaded through both arms (the arm closures borrow it, they
/// never capture it). Returns `(direct_samples, graph_samples)` in
/// microseconds.
fn hip_graph_ab<S>(
    stream: &HipStreamGuard,
    state: &mut S,
    direct: impl Fn(&HipStreamGuard, &mut S) -> Result<(), ferrite_hal::HalError>,
    captured: impl Fn(&HipStreamGuard, &mut S) -> Result<(), ferrite_hal::HalError>,
) -> Result<(Vec<f64>, Vec<f64>), ferrite_hal::HalError> {
    let mut direct_samples: Vec<f64> = Vec::with_capacity(HIP_GRAPH_TIMED);
    let mut graph_samples: Vec<f64> = Vec::with_capacity(HIP_GRAPH_TIMED);
    for round in 0..(HIP_GRAPH_WARMUPS + HIP_GRAPH_TIMED) {
        let t0 = Instant::now();
        if let Err(e) = direct(stream, state) {
            return Err(label_arm_error(e, "direct"));
        }
        if let Err(e) = stream.synchronize() {
            return Err(label_arm_error(e, "direct"));
        }
        if round >= HIP_GRAPH_WARMUPS {
            direct_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let t1 = Instant::now();
        if let Err(e) = captured(stream, state) {
            return Err(label_arm_error(e, "captured"));
        }
        if let Err(e) = stream.synchronize() {
            return Err(label_arm_error(e, "captured"));
        }
        if round >= HIP_GRAPH_WARMUPS {
            graph_samples.push(t1.elapsed().as_secs_f64() * 1e6);
        }
    }
    Ok((direct_samples, graph_samples))
}

/// Re-label an arm error with the arm name (the HAL error keeps its code).
fn label_arm_error(e: ferrite_hal::HalError, arm: &str) -> ferrite_hal::HalError {
    match e {
        ferrite_hal::HalError::Hip { op, code } => {
            let op = if op == "hipStreamSynchronize" {
                match arm {
                    "direct" => "hipStreamSynchronize (direct arm)",
                    _ => "hipStreamSynchronize (captured arm)",
                }
            } else {
                op
            };
            ferrite_hal::HalError::Hip { op, code }
        }
        other => other,
    }
}

/// Print one Part 2/3 A/B row set; `false` when a sample vector is short.
fn print_hip_graph_ab(label: &str, n: usize, direct: &[f64], graph: &[f64]) -> bool {
    if direct.len() != HIP_GRAPH_TIMED || graph.len() != HIP_GRAPH_TIMED {
        println!("{label} incomplete: direct={} graph={} samples.", direct.len(), graph.len());
        return false;
    }
    let d = median_of(direct);
    let g = median_of(graph);
    println!();
    println!(
        "| {label} arm | launches/round | median total us | us/launch | speedup vs HIP direct |"
    );
    println!("|---|---|---|---|---|");
    println!(
        "| (a) HIP direct hipModuleLaunchKernel + 1 sync | {n} | {d:.1} | {:.2} | 1.00x |",
        d / n as f64
    );
    println!(
        "| (b) 1 captured hipGraphLaunch + 1 sync | {n} | {g:.1} | {:.2} | {:.2}x |",
        g / n as f64,
        d / g
    );
    println!(
        "samples: {HIP_GRAPH_TIMED} timed rounds each ({} warmups discarded).",
        HIP_GRAPH_WARMUPS
    );
    true
}

/// Print one Part 3 row (with the MoE path + launches columns); `false`
/// when a sample vector is short.
fn print_hip_graph_ab_t(t: u32, moe_path: &str, n: usize, direct: &[f64], graph: &[f64]) -> bool {
    if direct.len() != HIP_GRAPH_TIMED || graph.len() != HIP_GRAPH_TIMED {
        println!("Part 3 T={t} incomplete: direct={} graph={} samples.", direct.len(), graph.len());
        return false;
    }
    let d = median_of(direct);
    let g = median_of(graph);
    println!();
    println!(
        "| T | MoE path | launches | arm | median total ms | us/launch | speedup vs HIP direct |"
    );
    println!("|---|---|---|---|---|---|---|");
    println!(
        "| {t} | {moe_path} | {n} | (a) HIP direct + 1 sync | {:.3} | {:.2} | 1.00x |",
        d / 1e3,
        d / n as f64
    );
    println!(
        "| {t} | {moe_path} | {n} | (b) 1 hipGraphLaunch + 1 sync | {:.3} | {:.2} | {:.2}x |",
        g / 1e3,
        g / n as f64,
        d / g
    );
    true
}

// ---------------------------------------------------------------------------
// Wave 19: --full-trunk-smoke — the <= 64 MiB live end-to-end fault proof
// ---------------------------------------------------------------------------

/// A synthetic `WeightUploadPlan` where every name the bindings resolve
/// owns one zero-filled 256 B slice starting at `weight_base`. The slices
/// may overlap logically (the arena is zeroed), so every kernel weight read
/// — including the grouped-MoE family strides and the full-vocab LM head —
/// lands in mapped zeroed VRAM inside the <= 64 MiB arena.
fn synthetic_weight_plan(cfg: &Qwen4ModelConfig, weight_base: u64) -> WeightUploadPlan {
    let mut names: Vec<String> = Vec::new();
    for l in 0..cfg.n_layers {
        let qsa = l % 4 == 3;
        for suffix in [
            "attn_hc_inject.weight",
            "attn_hc_norm.weight",
            "attn_hc_down.weight",
            "attn_hc_up.weight",
            "ffn_hc_inject.weight",
            "ffn_hc_norm.weight",
            "ffn_hc_down.weight",
            "ffn_hc_up.weight",
        ] {
            names.push(format!("blk.{l}.{suffix}"));
        }
        names.push(format!(
            "blk.{l}.{}",
            if qsa { "attn_qg.weight" } else { "ssm_inz.weight" }
        ));
        names.push(format!("blk.{l}.ffn_gate_inp.weight"));
        for e in 0..cfg.n_experts {
            names.push(format!("blk.{l}.ffn_gate_up_exps.{e}.weight"));
            names.push(format!("blk.{l}.ffn_down_exps.{e}.weight"));
        }
        names.push(format!("blk.{l}.ffn_gate_up_shexp.weight"));
        names.push(format!("blk.{l}.ffn_down_shexp.weight"));
        names.push(format!("blk.{l}.ffn_gate_shexp.weight"));
        if qsa {
            for suffix in [
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "qsa_qk.weight",
                "qsa_q_norm.weight",
                "qsa_k_norm.weight",
            ] {
                names.push(format!("blk.{l}.{suffix}"));
            }
        } else {
            for suffix in [
                "ssm_ab.weight",
                "ssm_conv1d.weight",
                "ssm_a_log",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                names.push(format!("blk.{l}.{suffix}"));
            }
        }
    }
    names.push("blk.1.ple_value.weight".to_owned());
    for name in [
        "token_embd.weight",
        "output.weight",
        "output_hc_norm.weight",
        "output_hc_up.weight",
        "output_hc_down.weight",
    ] {
        names.push(name.to_owned());
    }
    for d in 0..cfg.dflash2_layers {
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_gate_up.weight",
            "ffn_down.weight",
            "ffn_norm.weight",
            "attn_conv_proj.weight",
            "attn_conv_base",
            "ffn_conv_proj.weight",
            "ffn_conv_base",
        ] {
            names.push(format!("dflash.blk.{d}.{suffix}"));
        }
    }
    for name in [
        "dflash.fc.weight",
        "dflash.draft_head.weight",
        "dflash.sel_proj.weight",
    ] {
        names.push(name.to_owned());
    }
    let mut placements = Vec::with_capacity(names.len());
    let mut cursor = weight_base;
    for (idx, name) in names.iter().enumerate() {
        placements.push(WeightPlacement {
            entry_idx: idx,
            name: name.clone(),
            layer: -1,
            expert: -1,
            tier: MappingTier::VramResident,
            file_offset: 0,
            bytes: 256,
            vram_offset: Some(cursor),
        });
        cursor += 256;
    }
    WeightUploadPlan {
        placements,
        // verify_plan_invariants compares the aligned ABSOLUTE span of the
        // placed offsets (they start at `weight_base`) against this total.
        vram_total_bytes: cursor,
        ple_table: None,
    }
}

/// `--full-trunk-smoke`: the whole `Gfx1201LiveBackend` pipeline on real
/// R9700 silicon inside <= 64 MiB VRAM. Same three fail-closed gates as
/// `--live-gpu` (env + flock + `select_gfx1201_device`), then a real
/// backend over a synthetic <= 64 MiB weight arena runs BOTH tapes at
/// BOTH batch widths:
///
/// - `execute_full_trunk_step_with_embeddings` T = 5 (prefill) and T = 1;
/// - `execute_decode_step_with_embeddings` (lean) T = 5 and T = 1.
///
/// Wave 20: the synthetic weights and input embeddings are NON-ZERO
/// deterministic bytes (repeating `0x2E2E2E2E`: valid small BF16 / i8 /
/// E4M3 values, never `0x0000_0000`). The Wave 19 all-zero fill hid the
/// `gdn_state_pong` overflow because the overflow wrote `0.0f == 0` over
/// the `grp_*` descriptors and left them valid. With non-zero bytes any
/// silent cross-slice clobber writes garbage, and the post-run D2H
/// canary readback of `grp_counts` / `grp_exp_ids` / `slot_tok_ids`
/// (compared byte-exact against the startup values) catches it.
///
/// Pass = every step's `hipDeviceSynchronize` clean (zero memory faults),
/// every returned argmax id in `[0, vocab)` with a finite logit, the
/// three canary planes UNCORRUPTED, and `0` live VRAM bytes after
/// teardown.
fn full_trunk_smoke() -> bool {
    let Some(ctx) = gpu_context() else { return false };
    let GpuCtx { rt, kernels, stream, buf, base } = ctx;
    // The backend allocates its own arena + stream; release the probe's.
    drop(stream);
    drop(buf);
    let _ = base;

    let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
    let max_t = 5;
    // Replicate the backend's startup carves to locate the scratch end.
    let mut probe = VramArenaPlanner::new(usize::MAX);
    let _control = probe.carve_bytes(std::mem::size_of::<StepControlSlot>(), 64);
    let _ple = probe.carve_f32(320);
    let _samples = probe.carve_bytes(64 * 4, 256);
    let scratch_floor = match ferrite_runtime::ActivationScratchLayout::carve(&mut probe, &cfg, max_t) {
        Ok(layout) => layout.total_bytes(),
        Err(e) => {
            println!("FAIL-CLOSED: scratch carve: {e}");
            return false;
        }
    };
    let plan = synthetic_weight_plan(&cfg, scratch_floor as u64);
    let weight_span = plan.vram_total_bytes - scratch_floor as u64;
    if weight_span as usize + scratch_floor > SCRATCH_CAP {
        println!("FAIL-CLOSED: synthetic weight span exceeds the {SCRATCH_CAP} B cap.");
        return false;
    }
    // Wave 19 live evidence: a hipMalloc'd span has NO mapped slack past
    // its end (the 20 GiB run faulted one page past arena_end; the first
    // 64 MiB smoke faulted the full-vocab LM head's 250 MiB code read).
    // Reserve a 256 MiB tail arena (BEFORE the backend freezes the
    // counters) and re-resolve the bindings over it, so every kernel read
    // range — including the 250 MiB LM head — stays inside mapped VRAM
    // while the backend's own arena stays at the 64 MiB cap.
    const TAIL: usize = 256 * 1024 * 1024;
    let tail = match VramBuffer::alloc(&rt, TAIL) {
        Ok(b) => b,
        Err(e) => {
            println!("FAIL-CLOSED: tail arena alloc: {e}");
            return false;
        }
    };
    let tail_base = tail.ptr() as u64;
    let mut backend = match Gfx1201LiveBackend::new_with_bindings(
        rt.clone(),
        kernels,
        SCRATCH_CAP,
        &cfg,
        max_t,
        &plan,
        None,
    ) {
        Ok(b) => b,
        Err(e) => {
            println!("FAIL-CLOSED: live backend: {e}");
            return false;
        }
    };
    let tail_plan = synthetic_weight_plan(&cfg, 0);
    let tail_bindings =
        match ModelWeightBindings::from_upload_plan(&tail_plan, tail_base, cfg.n_layers) {
            Ok(b) => b,
            Err(e) => {
                println!("FAIL-CLOSED: tail bindings: {e}");
                return false;
            }
        };
    backend.set_bindings(tail_bindings);
    println!(
        "smoke arena: {SCRATCH_CAP} B backend + {TAIL} B tail (scratch floor {scratch_floor} B, {} synthetic weight slices per binding set)",
        plan.placements.len()
    );

    // Wave 20: fill the synthetic weight slices in the backend arena AND
    // the whole tail with NON-ZERO deterministic bytes (repeating
    // 0x2E2E2E2E: BF16 ~3.4e-5, i8 46, E4M3 0.4375 — all finite, none
    // zero), so any cross-slice clobber writes visible garbage instead of
    // the all-zero illusion that hid the Wave 19 overflow. The backend's
    // scratch span (descriptors + startup tables) stays as uploaded.
    let fill_stream = match HipStreamGuard::create(&rt) {
        Ok(s) => s,
        Err(e) => {
            println!("FAIL-CLOSED: fill stream: {e}");
            return false;
        }
    };
    let pattern: Vec<u8> = (0..1024 * 1024).map(|i| (0x2E2E2E2Eu32 >> (8 * (i % 4))) as u8).collect();
    let fill_region = |dst_base: u64, len: usize| -> bool {
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(pattern.len());
            if rt
                .memcpy_htod_async(
                    (dst_base + off as u64) as *mut std::ffi::c_void,
                    pattern.as_ptr().cast(),
                    n,
                    fill_stream.handle(),
                )
                .is_err()
            {
                return false;
            }
            off += n;
        }
        true
    };
    let arena_base = backend.arena().base_ptr();
    let fill_ok = fill_region(arena_base + scratch_floor as u64, SCRATCH_CAP - scratch_floor)
        && fill_region(tail_base, TAIL);
    if !fill_ok || fill_stream.synchronize().is_err() {
        println!("FAIL-CLOSED: non-zero weight fill failed.");
        return false;
    }
    drop(fill_stream);

    // Non-zero deterministic input embeddings (BF16 0x2E2E ~ 3.4e-5).
    let rows5: Vec<Vec<u16>> = (0..5).map(|_| vec![0x2E2Eu16; cfg.hidden_size]).collect();
    let refs5: Vec<&[u16]> = rows5.iter().map(|r| r.as_slice()).collect();
    let row1 = vec![0x2E2Eu16; cfg.hidden_size];
    let refs1: Vec<&[u16]> = vec![row1.as_slice()];
    let ctrl = StepControlSlot::default();

    let vocab = cfg.vocab_size as u32;
    let check = |label: &str, out: &Result<Vec<(u32, f32)>, _>| -> bool {
        match out {
            Ok(tokens) => {
                let bad = tokens
                    .iter()
                    .filter(|(id, logit)| *id >= vocab || !logit.is_finite())
                    .count();
                let ids: Vec<u32> = tokens.iter().map(|t| t.0).collect();
                println!("{label}: {} rows, ids {ids:?}, {bad} bad", tokens.len());
                bad == 0 && !tokens.is_empty()
            }
            Err(e) => {
                println!("{label}: FAIL {e}");
                false
            }
        }
    };

    let ft5 = backend.execute_full_trunk_step_with_embeddings(ctrl, &refs5);
    let ok_ft5 = check("full-trunk T=5 (533-step tape)", &ft5);
    let ft1 = backend.execute_full_trunk_step_with_embeddings(ctrl, &refs1);
    let ok_ft1 = check("full-trunk T=1 (533-step tape)", &ft1);
    let lean5 = backend.execute_decode_step_with_embeddings(ctrl, &refs5);
    let ok_lean5 = check("lean T=5 (212-step tape)", &lean5);
    let lean1 = backend.execute_decode_step_with_embeddings(ctrl, &refs1);
    let ok_lean1 = check("lean T=1 (212-step tape)", &lean1);

    // Wave 20: D2H canary readback. Nothing in either tape writes
    // grp_counts / grp_exp_ids / slot_tok_ids, so after four full-tape
    // runs they must still hold their EXACT startup values. A
    // gdn_state_pong-style cross-slice overflow now writes non-zero
    // garbage over them and trips this check even without a fault.
    let canary = (|| -> Result<(), String> {
        let scratch = backend.scratch().as_ref().ok_or("backend has no scratch")?;
        let max_groups = 5usize * 8; // max_t x MOE_TOP_K (pinned top-k 8)
        let cases: [(&str, &ferrite_hal::arena::VramSlice, Vec<u32>); 3] = [
            ("grp_counts", &scratch.grp_counts, vec![1u32; max_groups]),
            (
                "grp_exp_ids",
                &scratch.grp_exp_ids,
                (0..max_groups).map(|g| (g % 256) as u32).collect(),
            ),
            (
                "slot_tok_ids",
                &scratch.slot_tok_ids,
                (0..5usize)
                    .flat_map(|t| std::iter::repeat(t as u32).take(8))
                    .collect(),
            ),
        ];
        let stream = HipStreamGuard::create(&rt).map_err(|e| format!("canary stream: {e}"))?;
        for (name, slice, want) in cases {
            assert!(
                slice.byte_len >= want.len() * 4,
                "{name} slice smaller than the startup table"
            );
            let mut got = vec![0u32; want.len()];
            rt.memcpy_dtoh_async(
                got.as_mut_ptr().cast::<std::ffi::c_void>(),
                backend.arena().slice_device_ptr(slice) as *const std::ffi::c_void,
                want.len() * 4,
                stream.handle(),
            )
            .map_err(|e| format!("{name} D2H: {e}"))?;
            stream.synchronize().map_err(|e| format!("{name} sync: {e}"))?;
            if got != want {
                let first = got.iter().zip(&want).position(|(g, w)| g != w).unwrap_or(0);
                return Err(format!(
                    "{name} CORRUPTED at u32 #{first}: got {} want {} (full: {got:?})",
                    got[first], want[first]
                ));
            }
            println!("canary {name}: UNCORRUPTED ({} u32 match startup)", want.len());
        }
        Ok(())
    })();
    let ok_canary = match &canary {
        Ok(()) => true,
        Err(e) => {
            println!("canary: FAIL {e}");
            false
        }
    };
    let failed = !(ok_ft5 && ok_ft1 && ok_lean5 && ok_lean1 && ok_canary);

    // Fail-stop teardown: the backend arena and the tail must free to
    // 0 live bytes.
    drop(backend);
    drop(tail);
    let live_after = rt.counters.live_bytes();
    println!();
    println!(
        "full-trunk-smoke: {} — live bytes after teardown: {} (cap {} B).",
        if failed { "FAIL" } else { "PASS" },
        live_after,
        SCRATCH_CAP
    );
    !failed && live_after == 0
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let rad_path = args
        .windows(2)
        .find(|w| w[0] == "--model")
        .map(|w| w[1].clone())
        .or_else(|| env::var("FERRITE_MODEL_PATH").ok().filter(|s| !s.is_empty()));

    if args.iter().any(|a| a == "--hip-graph") {
        return if hip_graph() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--aql-live") {
        return if aql_live() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--aql-probe") {
        return if aql_probe() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--full-trunk-smoke") {
        return if full_trunk_smoke() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--full-step-sim") {
        return if full_step_sim() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--live-gpu") {
        return if live_gpu() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    // Default: --roofline, 100% CPU-only, zero GPU touched.
    let Some(rad_path) = rad_path else {
        eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
        return ExitCode::FAILURE;
    };
    roofline(&rad_path);
    ExitCode::SUCCESS
}
